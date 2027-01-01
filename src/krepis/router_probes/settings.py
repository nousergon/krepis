"""The typed settings the spend export reads.

Every private fact it needs (which SSM parameter holds the metrics database, the
bucket and prefix its export goes to) is a field here, read from the
operator's YAML. Nothing in this package carries a default for any of them.
"""
from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
)

from krepis.host_cli import section
from krepis.llm_usage.settings import Relation

#: An https origin with no path: the address of :mod:`krepis.model_check`.
Origin = Annotated[str, StringConstraints(pattern=r"^https://[a-z0-9]([a-z0-9.-]*[a-z0-9])?(:\d{1,5})?$")]
#: An SSM parameter path.
Parameter = Annotated[str, StringConstraints(pattern=r"^/?[A-Za-z0-9_./-]+$")]
#: An object-store key prefix with no leading or trailing slash.
Prefix = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.=-]+(/[A-Za-z0-9_.=-]+)*$")]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RouterProbeSettings(_Strict):
    region: Annotated[str, StringConstraints(pattern=r"^[a-z]{2}(-[a-z]+)+-\d$")]
    #: Declared, never inferred: where this host runs. It names the run.
    exec_context: str
    registry_path: Path
    metrics_dsn_parameter: Parameter
    #: Existing table that ``krepis.router_calls`` fills, in that database.
    router_calls_table: Relation
    results_bucket: Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$")]
    spend_export_prefix: Prefix
    #: State kept between runs. The host provides its folder ``spend``, mode 0755, owned by the export's user.
    state_dir: Path
    #: Console page an alert links to; omitted means alerts carry the record URI only.
    details_url: Optional[str] = None
    #: The consumer whose calls the spend export counts in probe_calls and leaves out of caller traffic.
    probe_consumer: Optional[str] = None
    #: Answered calls above the cache minimum before a consumer and model with no cached tokens is a finding.
    uncached_calls: int = Field(default=20, ge=1)

    @field_validator("exec_context")
    @classmethod
    def _known_context(cls, value: str) -> str:
        from krepis.router import EXEC_CONTEXTS

        if value not in EXEC_CONTEXTS:
            raise ValueError(f"exec_context must be one of {list(EXEC_CONTEXTS)}")
        return value

    @classmethod
    def load(cls, path: Path) -> RouterProbeSettings:
        return cls.model_validate(section(path, "router_probes"))
