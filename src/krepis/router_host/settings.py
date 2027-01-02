"""Typed inputs for rendering and running the LiteLLM router host."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import (
    BeforeValidator,
    Field,
    IPvAnyAddress,
    PositiveInt,
    StringConstraints,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from krepis.agent_slot.settings import LocalDsn, StrictModel, UnitPath
from krepis.host_units import Deploy
from krepis.model_registry import Host
from krepis.plan_meter import CHATGPT_PLAN, CLAUDE_PLAN, PLANS
from krepis.strict_config import Filled, yaml_document

#: An SSM parameter NAME. The value is resolved at start and never stored.
ParameterName = Annotated[str, StringConstraints(pattern=r"^/[A-Za-z0-9_.\-/]+$")]
AwsName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_./-]*$")]
EnvName = Annotated[str, StringConstraints(pattern=r"^[A-Z_][A-Z0-9_]{0,127}$")]
FileName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-][A-Za-z0-9_.-]*$")]
#: The variable that tells request_scan which router keys may use which plan.
PLAN_CALLERS = "KREPIS_PLAN_CALLERS"
#: The variable that gives request_scan the setting `plan_usage`.
PLAN_USAGE = "KREPIS_PLAN_USAGE"
#: The response header that carries the plans' standing on GET /v1/models.
PLAN_USAGE_HEADER = "krepis-plan-usage"
#: Names serve sets itself; a static entry must not shadow them.
RESERVED_ENV = frozenset({"HOME", "PATH", "AWS_DEFAULT_REGION", "LITELLM_MASTER_KEY", "DATABASE_URL",
                          "LITELLM_MIGRATION_DIR", "DISABLE_SCHEMA_UPDATE", "KREPIS_ROUTER_FOLDER",
                          "USE_V2_MIGRATION_RESOLVER", "INVOCATION_ID", PLAN_CALLERS, PLAN_USAGE,
                          "PRISMA_BINARY_CACHE_DIR", "PRISMA_NODEENV_CACHE_DIR"})
#: Starts the name of every variable that holds a provider's key. Not the provider's usual name: with
#: OPENAI_API_KEY set, litellm would also serve its pass-through routes on that key, past the registry.
UPSTREAM_KEY = "KREPIS_UPSTREAM_KEY_"

#: Starts the name by which litellm asks for AWS's proof of this host's identity. The provider's address follows, for which AWS
#: makes it out.
AWS_PROOF = "oidc/aws/"

Seconds = Annotated[PositiveInt, Field(strict=True)]


def _text(value: object) -> str:
    if not isinstance(value, str):  # the number 0 would be read as every address of the host
        raise ValueError("an address is written as text")  # noqa: TRY004 - pydantic reports a ValueError
    return value


class Secrets(StrictModel):
    master_key: ParameterName = Field(description="SSM name of LITELLM_MASTER_KEY.")
    database_url: Annotated[ParameterName | None, Filled] = Field(
        default=None, description="SSM name of the virtual-key store DSN; without it or local_database it runs keyless."
    )


class LocalDatabase(StrictModel):
    """The virtual-key store in a PostgreSQL server on this host."""

    dsn: LocalDsn
    unit: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]*\.service$")] = Field(
        description="The server's systemd unit, which the router's unit starts first.")


class Budget(StrictModel):
    """litellm sends nothing more to the provider once its answers have cost *usd* in the period. It adds up
    a cost when the answer is complete, so calls under way can go past the limit. It keeps the sum in
    memory: a restart of the router starts it again from zero. The provider's own limit is the hard one."""

    usd: Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]
    per: Annotated[str, StringConstraints(pattern=r"^[1-9][0-9]*(h|d|mo)$")] = Field(
        description="Hours, days or months, from the start of the router or the first answer after the last period.")


FederationId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+$")]


class Federation(StrictModel):
    """The ids that Anthropic's console shows for the rule that trusts this host's AWS role. None is a secret. The names
    are those of litellm's own settings."""

    anthropic_federation_rule_id: FederationId
    anthropic_organization_id: FederationId
    anthropic_service_account_id: FederationId
    anthropic_federation_workspace_id: FederationId

    def litellm_params(self, address: str) -> dict[str, str]:
        return {**self.model_dump(), "anthropic_identity_token": f"{AWS_PROOF}{address}"}


class Upstream(StrictModel):
    """A provider that litellm calls itself, instead of the egress proxy."""

    address: Annotated[str, StringConstraints(
        pattern=r"^(https://[a-z0-9.-]+|http://127\.0\.0\.1)(:[0-9]+)?(/[A-Za-z0-9_.-]+)*$")] = Field(
        description="What litellm calls, with any path that the proxy put before litellm's own.")
    key: Annotated[ParameterName | None, Filled] = Field(default=None, description="SSM name of the provider's key.")
    federation: Annotated[Federation | None, Filled] = Field(
        default=None, description="In place of key, for Anthropic: the router proves the AWS role of its host, and no key is stored."
        " The rule at Anthropic must name the address above as its audience.")
    budget: Budget | None = Field(default=None, description="One limit for all models of the host.")

    @model_validator(mode="after")
    def _one_sign_in(self) -> Upstream:
        if (self.key is None) == (self.federation is None):
            raise PydanticCustomError("not_one_sign_in", "an upstream has a key or a federation, and not both")
        return self


class Inputs(StrictModel):
    """Files beside this one that the proxy config is generated from. A release owns its own copies."""

    registry: FileName
    provider_rpm: FileName
    proxy_settings: FileName


class Listen(StrictModel):
    host: Annotated[IPvAnyAddress, BeforeValidator(_text)]
    port: Annotated[int, Field(strict=True, ge=1, le=65535)]


class PlanUsage(StrictModel):
    """Where to read how much of each subscription is used, and how much may be. See plan_line."""

    limits: UnitPath = Field(description="A TOML file whose table [x-usage-line] holds `percent` and `hours`: no new work"
                             " starts above a straight line to that percentage, that many hours after the plan's week began.")
    meters: dict[str, UnitPath] = Field(
        min_length=1, description="By plan, the settings of its meter: a YAML file whose `record` is the object that it writes.")


class Router(StrictModel):
    user: Annotated[str, StringConstraints(pattern=r"^[a-z_][a-z0-9_-]{0,31}$")]
    path: tuple[UnitPath, ...] = Field(min_length=1, description="PATH after the release's own bin.")
    venv: UnitPath = Field(description="The active release's environment, which holds krepis and litellm.")
    region: Annotated[str, StringConstraints(pattern=r"^[a-z0-9-]+$")]
    listen: Listen
    secrets: Secrets
    local_database: Annotated[LocalDatabase | None, Filled] = Field(
        default=None, description="In place of secrets.database_url.")
    inputs: Inputs
    scan_requests: Annotated[bool, Field(strict=True)] = Field(
        default=True, description="Redact secrets from each request, and serve only routes that can be scanned."
        " Needs gitleaks in path. Without it litellm serves all its own routes to every key.")
    upstreams: dict[Host, Upstream] = Field(
        default_factory=dict, description="By a row's upstream_host. A host not named here goes through the egress proxy.")
    claude_plan_callers: tuple[Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+$")], ...] = Field(
        default=(), description="Names of the router keys whose Claude Code may pass its own Claude plan sign-in"
        " through /anthropic. Only they see the models of the plan in the model list. Nobody may while this is empty.")
    chatgpt_plan_callers: tuple[Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]+$")], ...] = Field(
        default=(), description="Names of the router keys that see the models of a ChatGPT plan in the model list."
        " Codex's own route is open to each key that brings a ChatGPT sign-in, with or without this.")
    plan_usage: Annotated[PlanUsage | None, Filled] = Field(
        default=None, description="Without it the model list says nothing about the use of a plan, and no plan has a line.")
    environment: dict[EnvName, str] = Field(default_factory=dict, description="Static env for litellm.")

    @field_validator("environment")
    @classmethod
    def _no_reserved(cls, value: dict[str, str]) -> dict[str, str]:
        shadowed = sorted(name for name in value if name in RESERVED_ENV or name.startswith(UPSTREAM_KEY))
        if shadowed:
            raise ValueError(f"environment may not set {', '.join(shadowed)}; serve sets them")
        return value

    @property
    def plan_callers(self) -> dict[str, tuple[str, ...]]:
        """By plan, for each that somebody may use."""
        callers = {CLAUDE_PLAN: self.claude_plan_callers, CHATGPT_PLAN: self.chatgpt_plan_callers}
        return {plan: names for plan, names in callers.items() if names}

    @property
    def has_key_store(self) -> bool:
        return self.local_database is not None or self.secrets.database_url is not None

    @model_validator(mode="after")
    def _one_key_store(self) -> Router:
        if self.local_database and self.secrets.database_url:
            raise PydanticCustomError("two_key_stores", "set secrets.database_url or local_database, not both")
        return self

    @model_validator(mode="after")
    def _upstreams_are_scanned(self) -> Router:
        if self.upstreams and not self.scan_requests:
            raise PydanticCustomError("upstreams_need_scan_requests", "upstreams needs scan_requests: true")
        return self

    @model_validator(mode="after")
    def _the_plan_is_scanned_and_pays(self) -> Router:
        if self.plan_callers and not self.scan_requests:
            raise PydanticCustomError("plan_needs_scan_requests", "a plan's callers need scan_requests: true")
        if self.plan_usage and not self.scan_requests:
            raise PydanticCustomError("plan_usage_needs_scan_requests", "plan_usage needs scan_requests: true")
        if self.plan_usage and not self.plan_usage.meters.keys() <= PLANS.keys():
            raise PydanticCustomError("plan_usage_names_no_plan", "plan_usage.meters has a name that is no plan's")
        # litellm would put a key of its own in place of the caller's sign-in, or send that sign-in elsewhere.
        # Such a key would also win over a federation.
        federated = any(upstream.federation for upstream in self.upstreams.values())
        if (self.claude_plan_callers or federated) and any(name.startswith("ANTHROPIC_") for name in self.environment):
            raise PydanticCustomError("claude_plan_and_anthropic", "claude_plan_callers and a federation exclude ANTHROPIC_ variables")
        return self


class RestartMetric(StrictModel):
    aws: UnitPath
    namespace: AwsName
    name: AwsName
    dimensions: dict[AwsName, AwsName] = Field(
        default_factory=dict, description="All that the metric is sent with: an alarm matches the exact set.")


class Systemd(StrictModel):
    config_path: UnitPath = Field(description="This file in the active release.")
    restart_s: Seconds = 10
    timeout_start_s: Seconds = Field(default=600, description="Until litellm listens.")
    timeout_stop_s: Seconds = Field(default=300, description="How long a stop may drain before litellm is killed.")
    restart_metric: Annotated[RestartMetric | None, Filled] = None


class Deployment(StrictModel):
    deploy: Deploy
    router: Router
    systemd: Systemd

    @classmethod
    def load(cls, path: Path) -> Deployment:
        return cls.model_validate(yaml_document(path.read_text(encoding="utf-8")))
