"""The one typed settings file every router probe reads.

Every private fact a probe needs (where the router listens, which secret
authenticates the probe, which SSM parameter holds the metrics database, the
bucket and prefixes its records go to) is a field here, read from the
operator's YAML. Nothing in this package carries a default for any of them.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from krepis.host_cli import section
from krepis.llm_usage.settings import Relation

#: An https origin with no path: the router's authenticated edge.
Origin = Annotated[str, StringConstraints(pattern=r"^https://[a-z0-9]([a-z0-9.-]*[a-z0-9])?(:\d{1,5})?$")]
#: A secret NAME (never a value), as :func:`krepis.secrets.get_secret` takes it.
SecretName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_]{1,128}$")]
#: An SSM parameter path.
Parameter = Annotated[str, StringConstraints(pattern=r"^/?[A-Za-z0-9_./-]+$")]
#: An object-store key prefix with no leading or trailing slash.
Prefix = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.=-]+(/[A-Za-z0-9_.=-]+)*$")]
AgentId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9._-]{0,80}$")]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class NativeLane(_Strict):
    """A subscription lane reachable only through a native router socket."""

    agent_id: AgentId
    #: Directory holding the installed native router client package.
    client_root: Path
    #: ``package.module:Class`` of that client, importable from ``client_root``.
    client: Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*$")]
    socket: Path


class RouterProbeSettings(_Strict):
    region: Annotated[str, StringConstraints(pattern=r"^[a-z]{2}(-[a-z]+)+-\d$")]
    #: Declared, never inferred: which reachability facts of the registry this host
    #: is accountable for.
    exec_context: str
    registry_path: Path
    router_url: Origin
    router_credential_secret: SecretName
    metrics_dsn_parameter: Parameter
    #: Existing table that ``krepis.router_calls`` fills, in that database.
    router_calls_table: Relation
    results_bucket: Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$")]
    funded_depth_prefix: Prefix
    #: How many providers must serve each group. An operator with one provider by choice says so with 1.
    group_providers: int = Field(default=2, ge=1)
    #: Whether this host can call a provider without the router, as the registry's direct routes say.
    #: Where nothing serves those addresses, every group must refuse while the router is down.
    direct_routes: bool = True
    spend_export_prefix: Prefix
    #: State kept between runs. The host provides, mode 0755, each owned by the
    #: user that writes it: ``requests`` (prepare and publish), ``results`` (root
    #: or publish), ``results/<lane>`` (that lane) and ``spend`` (export). One
    #: step's user reads another's file, so units keep the default umask 0022.
    state_dir: Path
    request_timeout_s: float = Field(gt=0, le=600)
    #: Console page an alert links to; omitted means alerts carry the record URI only.
    details_url: Optional[str] = None
    #: Subscription CLI lanes probed under their own identity: agent id -> flags
    #: inserted after ``exec`` in the router's argv.
    cli_lanes: dict[AgentId, tuple[str, ...]] = Field(default_factory=dict)
    #: Registry agent and native targets deliberately not probed here, with the
    #: reason put on the record. One that is neither here nor a lane is unmeasured.
    skipped_lanes: dict[AgentId, str] = Field(default_factory=dict)
    native_lane: Optional[NativeLane] = None

    @field_validator("exec_context")
    @classmethod
    def _known_context(cls, value: str) -> str:
        from krepis.router import EXEC_CONTEXTS

        if value not in EXEC_CONTEXTS:
            raise ValueError(f"exec_context must be one of {list(EXEC_CONTEXTS)}")
        return value

    @property
    def lanes(self) -> list[str]:
        """Every lane this host runs."""
        return [*self.cli_lanes, *([self.native_lane.agent_id] if self.native_lane else [])]

    @model_validator(mode="after")
    def _one_role_per_lane(self) -> RouterProbeSettings:
        lanes = [*self.lanes, *self.skipped_lanes]
        if len(set(lanes)) != len(lanes):
            raise ValueError("an agent id may be a cli lane, the native lane or skipped, not two of them")
        return self

    @classmethod
    def load(cls, path: Path) -> RouterProbeSettings:
        return cls.model_validate(section(path, "router_probes"))

    def export_router_env(self) -> None:
        """Point :mod:`krepis.router` and :mod:`krepis.llm` at this deployment.

        They read these from the environment; the settings file stays the one
        home of each value and the environment is derived from it.
        """
        os.environ.update({
            "KREPIS_EXEC_CONTEXT": self.exec_context,
            "KREPIS_LITELLM_PROXY_URL": self.router_url,
            "KREPIS_ROUTER_CREDENTIAL_SECRET": self.router_credential_secret,
            "LLM_MODEL_REGISTRY_PATH": str(self.registry_path),
            "AWS_REGION": self.region,
        })
