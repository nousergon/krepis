"""Validate model registry structure and fallback availability.

Pass --registry, --callsites, --ports and --inputs for validation. The
version-1 JSON or YAML input file has `schema_version: 1`, `model` and
`callsite` mappings. The model mapping requires instance (string),
required_proxy_hosts and conditional_proxy_hosts (lists of hostnames),
disjoint_groups (two distinct group names), api_only_groups (list of group
names) and minimum_capability_depth (positive integer). The port registry's
services list identifies active listeners. Capability requirements and
retirement status come from the callsite registry. Model exceptions remain
in the model registry. --json-schema prints the registry schema on its own.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timezone
from importlib.resources import files
from pathlib import Path
from typing import (
    Annotated,
    Generic,
    Literal,
    NamedTuple,
    NoReturn,
    TypeVar,
    Union,
    cast,
)
from urllib.parse import urlsplit

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    WithJsonSchema,
    field_validator,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema
from yaml.nodes import MappingNode, ScalarNode

from . import model_registry, thinking
from ._registry_validation_inputs import (
    ModelInputs,
    RegistryLoader,
    read_document,
    read_inputs,
)
from .cache_minimums import cache_minimum
from .llm_config import PROVIDER_REGISTRY  # pyright: ignore[reportUnknownVariableType]  # Only its provider keys are used.
from .router import EXEC_CONTEXT_EC2, EXEC_CONTEXTS, WIRE_FORMATS

Status = Literal["active", "deprecated", "unavailable"]
Route = Literal["egress_proxy", "openrouter", "direct"]


class Capabilities(BaseModel):
    """Per-model feature flags. Adapters branch on these and nothing else.

    ``extra="allow"`` deliberately: a new capability dimension should be
    addable in the PR that first needs it without this validator rejecting
    every other entry in the meantime.
    """

    model_config = ConfigDict(extra="allow")

    web_search: bool = False
    tool_choice: bool = False
    prompt_caching: bool = False
    automatic_prefix_caching: bool = False
    batches: bool = False

    cache_min_tokens: int | None = Field(default=None, gt=0)
    cache_ttl_seconds: int | None = Field(default=None, gt=0)

    cache_min_tokens_source: Literal["measured", "published", "unmeasured"] | None = (
        None
    )


class Thinking(BaseModel):
    """One model's thinking levels.

    ``levels`` is ordered; ``default`` is what the model does when no level is
    sent; ``params`` maps EVERY level to the top-level request-body fields it
    sends on ``wire``; ``source`` is the provider page the mapping was read
    from. ``krepis.thinking.select`` is the one translation that reads it.
    ``default`` and ``unknown`` are reserved: every caller may pass
    ``default`` (send nothing), and ``unknown`` is the whole-field value for
    a model whose mapping nobody has confirmed.
    """

    model_config = ConfigDict(extra="forbid")

    wire: Literal["openai", "anthropic"]
    default: str = Field(min_length=1)
    levels: list[str] = Field(min_length=1)
    params: dict[str, dict[str, JsonValue]]
    source: str = Field(pattern=r"^https://")

    @model_validator(mode="after")
    def _levels_are_closed(self) -> Thinking:
        thinking.parse(self.model_dump(), owner="thinking")
        return self


class ModelEntry(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    execution_transport: Literal["api"] = "api"
    native: None = None
    route: Route
    model: str = Field(min_length=1)
    status: Status
    capabilities: Capabilities = Field(default_factory=Capabilities)

    api_base: str | None = None
    upstream_host: str | None = None

    api_key_env: str | None = None

    reachable_from: list[str] | None = None
    endpoints: dict[str, str] | None = None

    cost_per_1m_input: float | None = Field(default=None, ge=0.0)
    cost_per_1m_output: float | None = Field(default=None, ge=0.0)
    cost_per_1m_cache_read: float | None = Field(default=None, ge=0.0)
    max_context_tokens: int | None = Field(default=None, gt=0)
    max_output_tokens: int | None = Field(default=None, gt=0)

    chaos_probe: bool = False

    thinking: Thinking | Literal["unknown"] | None = None
    params: dict[str, JsonValue] | None = None
    group: str | None = None
    group_role: str | None = None


def _native_metadata_schema() -> dict[str, JsonValue]:
    """Use the released wire contract; inline local refs for Pydantic export."""
    schema = cast(
        dict[str, JsonValue],
        json.loads(files("krepis").joinpath("native_entry_schema.json").read_text()),
    )
    definitions = cast(dict[str, JsonValue], schema.pop("$defs"))

    def inline(value: JsonValue) -> JsonValue:
        if isinstance(value, dict):
            if "$ref" in value:
                return inline(
                    definitions[cast(str, value["$ref"]).removeprefix("#/$defs/")]
                )
            return {key: inline(item) for key, item in value.items()}
        if isinstance(value, list):
            return [inline(item) for item in value]
        return value

    return cast(dict[str, JsonValue], inline(schema))


_NATIVE_SCHEMA = _native_metadata_schema()


class NativeModelEntry(BaseModel):
    """Subscription execution metadata is not an API price/credential card.

    References are provenance, not proof: only the operated service may
    authorize execution after verifying the referenced qualification evidence.
    """

    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(min_length=1, max_length=512, pattern=r"\S")
    name: str = Field(min_length=1, max_length=512, pattern=r"\S")
    provider: str = Field(min_length=1, max_length=512, pattern=r"\S")
    model: str = Field(min_length=1, max_length=512, pattern=r"\S")
    status: Status
    execution_transport: Literal["native"]
    native: Annotated[dict[str, JsonValue], WithJsonSchema(_NATIVE_SCHEMA)]

    @field_validator("native")
    @classmethod
    def validate_native(cls, value: dict[str, JsonValue]) -> dict[str, JsonValue]:
        try:
            from jsonschema.exceptions import ValidationError as SchemaError
            from jsonschema.validators import validate as validate_schema
        except ImportError as exc:
            raise ValueError("native validation requires krepis[registry]") from exc
        if type(value.get("schema_version")) is not int:
            raise ValueError("native schema_version must be integer 1")
        try:
            validate_schema(instance=value, schema=_NATIVE_SCHEMA)
        except SchemaError as exc:
            raise ValueError("invalid native metadata: " + exc.message) from exc
        return value


_Entry = TypeVar("_Entry", bound=Union[ModelEntry, NativeModelEntry])


class _RegistryBase(BaseModel, Generic[_Entry]):
    model_config = ConfigDict(extra="allow")

    schema_version: int
    models: list[_Entry] = Field(min_length=1)
    model_groups: dict[str, list[str]] = Field(min_length=1)


class Registry(_RegistryBase[Union[ModelEntry, NativeModelEntry]]):
    pass


class NativeRegistry(BaseModel):
    """Versioned namespace outside legacy API readers' group and row indexes."""

    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal[1]
    models: list[NativeModelEntry] = Field(min_length=1)
    model_groups: dict[str, list[str]] = Field(min_length=1)

    @field_validator("schema_version", mode="before")
    @classmethod
    def strict_version(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("native registry schema_version must be integer 1")
        return value


class AgentRunsVia(BaseModel):
    """How to run the CLI non-interactively. A command, never a credential."""

    model_config = ConfigDict(extra="forbid", strict=True)
    argv: list[Annotated[str, Field(min_length=1, max_length=512, pattern=r"\S")]] = (
        Field(min_length=1)
    )
    prompt: Literal["stdin", "arg"]


class AgentEntry(BaseModel):
    """An agent CLI run on a subscription.

    ``credential_type`` names the KIND of sign-in the CLI uses. The row never
    carries a credential value, an SSM name or a path to a credential file.
    """

    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(min_length=1, max_length=512, pattern=r"^[a-z0-9][a-z0-9.-]*$")
    name: str = Field(min_length=1, max_length=512, pattern=r"\S")
    kind: Literal["agent"]
    family: Literal["openai", "anthropic", "xai"]
    provider: Literal["openai", "anthropic", "cursor"]
    status: Status | Literal["pending"]
    billing: Literal["subscription"]
    credential_type: Literal[
        "chatgpt_subscription_login",
        "claude_subscription_login",
        "cursor_subscription_login",
    ]
    runs_via: AgentRunsVia


class AgentRegistry(BaseModel):
    """Agent CLIs by id, and agent groups. Outside every API and native index."""

    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal[1]
    agents: list[AgentEntry] = Field(min_length=1)
    agent_groups: dict[str, list[str]] = Field(min_length=1)
    plans: dict[str, str] = Field(default_factory=dict)


class CanonicalRegistry(_RegistryBase[ModelEntry]):
    native_registry: NativeRegistry | SkipJsonSchema[None] = None
    agent_registry: AgentRegistry | SkipJsonSchema[None] = None

    @field_validator("agent_registry", mode="before")
    @classmethod
    def require_agent_namespace(cls, value: object) -> object:
        if value is None:
            raise ValueError("agent_registry must be a mapping when present")
        return value

    def check_agents(self, complete: Registry) -> None:
        """Agent names are unique and disjoint from every API/native name."""
        agents = self.agent_registry
        if agents is None:
            return
        runtime = model_registry.Registry(
            Path(),
            {
                "models": [row.model_dump() for row in complete.models],
                "model_groups": complete.model_groups,
                "agent_registry": agents.model_dump(),
            },
        )
        validated = model_registry.load_agents(runtime)
        for group, members in validated.groups.items():
            if not any(validated.agents[mid]["status"] == "active" for mid in members):
                raise ValueError(f"agent group {group!r} has no active member")

    @field_validator("native_registry", mode="before")
    @classmethod
    def require_namespace(cls, value: object) -> object:
        if value is None:
            raise ValueError("native_registry must be a mapping when present")
        return value

    def combined(self) -> Registry:
        native = self.native_registry
        groups = dict(self.model_groups)
        rows: list[ModelEntry | NativeModelEntry] = list(self.models)
        if native is not None:
            api_names = set(groups) | {row.id for row in self.models}
            native_ids = {row.id for row in native.models}
            overlap = api_names & (set(native.model_groups) | native_ids)
            if overlap:
                raise ValueError(
                    f"API and native namespace identities overlap: {sorted(overlap)}"
                )
            for group, members in native.model_groups.items():
                if (
                    not members
                    or len(set(members)) != len(members)
                    or not native_ids.issuperset(members)
                ):
                    raise ValueError(
                        f"native group {group!r} requires unique members from its namespace"
                    )
            for group, members in groups.items():
                if not native_ids.isdisjoint(members):
                    raise ValueError(f"group {group!r} mixes API and native namespaces")
            groups.update(native.model_groups)
            rows.extend(native.models)
        return Registry(
            schema_version=self.schema_version,
            models=rows,
            model_groups=groups,
            **(self.model_extra or {}),
        )


@dataclass(frozen=True)
class _ApiRegistry:
    models: list[ModelEntry]
    model_groups: dict[str, list[str]]


class DisjointnessExemption(NamedTuple):
    """A dated exception for an exact provider and model pair."""

    provider: str
    model: str
    expires: date


def _as_date(value: object) -> date | None:
    if isinstance(value, datetime):
        return None
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            return None
    return None


def parse_disjointness_exemptions(
    registry: Mapping[str, object],
    groups: tuple[str, str],
    errors: list[str],
) -> list[DisjointnessExemption]:
    """Accept only documented, date-bounded exemptions for the selected groups."""
    entries = registry.get("group_disjointness_exemptions")
    if entries is None:
        return []
    if not isinstance(entries, list):
        errors.append("group_disjointness_exemptions must be a list")
        return []

    exemptions: list[DisjointnessExemption] = []
    for index, entry in enumerate(cast("list[object]", entries)):
        where = f"group_disjointness_exemptions[{index}]"
        if not isinstance(entry, dict):
            errors.append(f"{where} must be a mapping")
            continue
        row = cast("dict[str, object]", entry)
        bad = [
            key
            for key in ("provider", "model", "ruled_by", "reason")
            if not isinstance(row.get(key), str) or not cast(str, row[key]).strip()
        ]
        declared_groups = row.get("groups")
        if not isinstance(declared_groups, list) or sorted(
            map(str, cast("list[object]", declared_groups))
        ) != sorted(groups):
            bad.append(f"groups (must contain exactly {sorted(groups)})")
        ruled = _as_date(row.get("ruled"))
        expires = _as_date(row.get("expires"))
        if ruled is None:
            bad.append("ruled (YYYY-MM-DD)")
        if expires is None:
            bad.append("expires (YYYY-MM-DD)")
        if bad:
            errors.append(f"{where}: missing or invalid field(s): {', '.join(bad)}")
            continue

        ruled, expires = cast(date, ruled), cast(date, expires)
        if expires < ruled:
            errors.append(f"{where}: expires {expires} precedes ruled {ruled}")
            continue
        exemptions.append(
            DisjointnessExemption(
                cast(str, row["provider"]), cast(str, row["model"]), expires
            )
        )
    return exemptions


def _fail(errors: list[str]) -> NoReturn:
    print("LLM_MODEL_REGISTRY.yaml validation FAILED:", file=sys.stderr)
    for error in errors:
        print(f"   - {error}", file=sys.stderr)
    raise SystemExit(1)


def _check_cache_minimums(entries: list[ModelEntry], errors: list[str]) -> None:
    for entry in entries:
        published = cache_minimum(entry.model)
        declared = entry.capabilities.cache_min_tokens
        if published is not None and declared != published:
            errors.append(
                f"{entry.id}: capabilities.cache_min_tokens={declared} disagrees with "
                f"krepis.cache_minimums={published} for model {entry.model!r}."
            )


def _check_credentials(entries: list[ModelEntry], errors: list[str]) -> None:
    for entry in entries:
        if entry.provider in PROVIDER_REGISTRY:
            continue
        if not entry.api_key_env:
            errors.append(
                f"{entry.id}: provider={entry.provider!r} requires api_key_env"
            )
            continue
        expected = model_registry.api_key_env(
            {"route": entry.route, "provider": entry.provider}
        )
        if entry.api_key_env != expected:
            errors.append(
                f"{entry.id}: api_key_env={entry.api_key_env!r} disagrees with "
                f"krepis.model_registry.api_key_env()={expected!r}"
            )


class _PortService(BaseModel):
    status: str
    port: int | None = Field(default=None, ge=1, le=65535)

    @model_validator(mode="after")
    def active_port(self) -> _PortService:
        if self.status == "active" and self.port is None:
            raise ValueError("an active service requires a port")
        return self


class _PortRegistry(BaseModel):
    services: list[_PortService]


def _check_registered_ports(
    entries: list[ModelEntry],
    errors: list[str],
    ports: set[int],
    instance: str,
) -> None:
    for entry in entries:
        if entry.status != "active" or EXEC_CONTEXT_EC2 not in (
            entry.reachable_from or []
        ):
            continue
        for wire, url in (entry.endpoints or {}).items():
            try:
                endpoint = urlsplit(url)
                port = endpoint.port
            except ValueError as exc:
                errors.append(f"{entry.id}: invalid endpoints.{wire}={url!r}: {exc}")
                continue
            if (
                endpoint.hostname in {"localhost", "127.0.0.1", "::1"}
                and port not in ports
            ):
                errors.append(
                    f"{entry.id}: endpoints.{wire}={url!r} has no active port "
                    f"{port} registered for {instance!r}"
                )


class _CallsiteRequirement(BaseModel):
    status: str = "active"
    model_group: str | None = None
    requires_forced_tool_call: bool = False
    requires_streaming: bool = False
    requires_batches: bool = False


class _Callsites(BaseModel):
    callsites: list[_CallsiteRequirement]


_CAPABILITY_FLAGS = {
    "tool_choice": "requires_forced_tool_call",
    "streaming": "requires_streaming",
    "batches": "requires_batches",
}


def _consumer_groups(callsites: _Callsites) -> dict[str, set[str]]:
    groups = {cap: set[str]() for cap in _CAPABILITY_FLAGS}
    for row in callsites.callsites:
        if row.status == "retired" or row.model_group in (None, "", "none"):
            continue
        for capability, flag in _CAPABILITY_FLAGS.items():
            if getattr(row, flag):
                groups[capability].add(row.model_group)
    return groups


def _check_group_servability(
    reg: _ApiRegistry,
    errors: list[str],
    inputs: ModelInputs,
    forced_tool_groups: set[str],
) -> None:
    required_hosts, conditional_hosts = (
        inputs.required_proxy_hosts,
        inputs.conditional_proxy_hosts,
    )
    declared_hosts = required_hosts | conditional_hosts
    by_id = {m.id: m for m in reg.models}
    member_of_group = {mid for ids in reg.model_groups.values() for mid in ids}

    def _unservable(entry: ModelEntry) -> str | None:
        """Why this entry cannot be served from the box, or None."""
        if entry.route != "egress_proxy":
            return None
        host = entry.upstream_host
        if host and host not in declared_hosts:
            return (
                f"upstream_host {host!r} is not in the configured egress "
                f"proxy route table ({sorted(declared_hosts)}) — every request to it "
                f"is refused with `unknown upstream host {host!r}`"
            )
        return None

    for entry in reg.models:
        reason = _unservable(entry)
        if reason is None or entry.status != "active":
            continue
        if entry.id in member_of_group:
            errors.append(
                f"{entry.id}: status: active and a member of a model group, but "
                f"{reason}. It has never been servable through the router and "
                "counts toward that group's provider diversity anyway "
                "(invariants 9/9b see the declaration, not the refusal). Either "
                "re-point it at a configured upstream, or mark it "
                "`status: unavailable` with a dated reason and a retest "
                "predicate so a dead row stops reading as "
                "redundancy."
            )
        else:
            print(
                f"WARNING: {entry.id} is status: active and {reason}. It is in "
                "no model group, so it inflates no chain's diversity, but it is "
                "emitted into the generated model_list and a caller addressing "
                "it by name gets a hard refusal.",
                file=sys.stderr,
            )

    for group, member_ids in reg.model_groups.items():
        servable: list[str] = []
        tool_capable: list[str] = []
        unservable: list[str] = []
        candidates: list[str] = []
        for mid in member_ids:
            entry = by_id.get(mid)
            if entry is None:
                continue
            if entry.status != "active":
                unservable.append(f"{mid} (status: {entry.status})")
                continue
            reason = _unservable(entry)
            if reason is not None:
                unservable.append(f"{mid} ({reason})")
                continue
            candidates.append(mid)
            if (
                entry.route == "egress_proxy"
                and entry.upstream_host in conditional_hosts
            ):
                unservable.append(
                    f"{mid} (conditional proxy route {entry.upstream_host!r})"
                )
                continue
            servable.append(mid)
            if entry.capabilities.tool_choice:
                tool_capable.append(mid)

        print(
            f"NOTE: group {group!r} servable-entry count = {len(servable)} "
            f"{sorted(servable)}; forced-tool-call-capable = "
            f"{len(tool_capable)} {sorted(tool_capable)}"
            + (f"; NOT servable: {unservable}" if unservable else ""),
            file=sys.stderr,
        )

        if not servable:
            errors.append(
                f"group {group!r} has ZERO servable entries without relying "
                f"on conditional proxy routes: {unservable}."
            )
        elif len(candidates) > 1 and servable == candidates[:1]:
            errors.append(
                f"group {group!r} has no viable fallback without relying on "
                f"conditional proxy routes: {candidates[1:]}."
            )
        if group in forced_tool_groups and not tool_capable:
            errors.append(
                f"group {group!r} has ZERO servable entries declaring "
                f"capabilities.tool_choice, and LLM_CALLSITE_REGISTRY.yaml "
                f"names at least one live call site on this group with "
                f"requires_forced_tool_call: true. Servable members are "
                f"{sorted(servable)}"
                + (f"; not servable at all: {unservable}" if unservable else "")
                + ". Add a member that can serve a forced tool call, or move "
                "the call site to a group that can."
            )


def _check_capability_scoped_depth(
    reg: _ApiRegistry,
    errors: list[str],
    derived: model_registry.Registry,
    declared: dict[str, set[str]],
    minimum_depth: int,
) -> None:
    by_id = {m.id: m for m in reg.models}
    unmapped = [c for c in model_registry.ROUTABLE_CAPABILITIES if c not in declared]
    if unmapped:
        errors.append(
            f"invariant 20 has no call-site flag for routable capability "
            f"{sorted(unmapped)}. krepis filters chains on it at resolve time, "
            "so a group can lose its last capable member with every check "
            "green. Add a row to _CAPABILITY_FLAGS and the flag to "
            "the consumers that need it."
        )

    for capability in model_registry.ROUTABLE_CAPABILITIES:
        consumers = declared.get(capability, set())
        for group in reg.model_groups:
            chain = derived.live_group_ids(group, requires=(capability,))
            providers = sorted({by_id[mid].provider for mid in chain if mid in by_id})
            print(
                f"NOTE: group {group!r} {capability}-capable chain depth = "
                f"{len(chain)} {chain}; providers = {len(providers)} {providers}"
                + (
                    "  [a consumer declares this requirement]"
                    if group in consumers
                    else ""
                ),
                file=sys.stderr,
            )

            if group not in consumers:
                continue
            if not chain:
                fleet_serves_it = any(
                    derived.live_group_ids(g, requires=(capability,))
                    for g in reg.model_groups
                )
                if not fleet_serves_it:
                    print(
                        f"NOTE: no model group in the fleet can route "
                        f"capabilities.{capability}, and a live consumer "
                        f"of group {group!r} declares requires_{capability}. "
                        f"Resolve will fail at call time until a "
                        f"{capability}-capable route is added.",
                        file=sys.stderr,
                    )
                    continue
                errors.append(
                    f"group {group!r} resolves to NOTHING for a consumer that "
                    f"requires capabilities.{capability}. A live call site in "
                    "the callsite registry declares it on this group, so "
                    "every one of its calls fails at resolve time, before a "
                    "token is billed and with no fallback that can help."
                )
            elif len(chain) < minimum_depth:
                errors.append(
                    f"group {group!r} has a {capability}-capable chain of "
                    f"DEPTH {len(chain)} ({chain}) and a live call site "
                    f"declares that requirement. A chain of one has nothing to "
                    "fall back to: the single arm going slow or dark is a full "
                    "outage for that consumer, and it resolves and reports as "
                    "healthy the whole time. Give the group a second member "
                    f"declaring capabilities.{capability}: true — MEASURED "
                    "through its own route, never assumed, because a false "
                    "declaration turns a named resolve-time miss into a raise "
                    "inside a paid call."
                )
            elif len(providers) < 2:
                print(
                    f"WARNING: group {group!r} serves every {capability} "
                    f"request from ONE provider ({providers}). A same-provider "
                    "chain is zero redundancy against a provider-wide event, "
                    "and this is the path a declared consumer depends on.",
                    file=sys.stderr,
                )


def validate(
    path: Path,
    *,
    inputs: ModelInputs,
    callsites: Path,
    ports: Path,
    api_output: Path | None = None,
) -> Registry:
    """Validate one registry snapshot and its required consumer inputs."""
    try:
        content = path.read_bytes()
        raw = read_document(path, content=content)
        usages = _Callsites.model_validate(read_document(callsites))
        listeners = _PortRegistry.model_validate(read_document(ports))
    except (OSError, ValueError) as exc:
        _fail([str(exc)])

    try:
        canonical = CanonicalRegistry.model_validate(raw)
        complete_registry = canonical.combined()
        canonical.check_agents(complete_registry)
    except ValidationError as exc:
        _fail(
            [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
        )
    except ValueError as exc:
        _fail([str(exc)])

    errors: list[str] = []
    seen: set[str] = set()
    for entry in complete_registry.models:
        if entry.id in seen:
            errors.append(f"duplicate model id {entry.id!r}")
        seen.add(entry.id)
    native = canonical.native_registry
    if native is not None:
        by_native_id = {entry.id: entry for entry in native.models}
        for group, ids in native.model_groups.items():
            if not group.strip() or len(group) > 512:
                errors.append("native group must be a bounded nonblank identity")
            if group in inputs.api_only_groups:
                errors.append(
                    f"group {group!r} is an API capability class; native requires a separate group"
                )
            for mid in ids:
                if by_native_id[mid].status == "deprecated":
                    errors.append(f"group {group!r} contains deprecated model {mid!r}")
            live = [
                by_native_id[mid] for mid in ids if by_native_id[mid].status == "active"
            ]
            processors = {
                processor
                for entry in live
                for processor in cast("list[str]", entry.native["processors"])
            }
            print(
                f"NOTE: native group {group!r}: {len(live)} active candidate(s), "
                f"processors={sorted(processors)}; qualification NOT evaluated. "
                "Limited availability; no API fallback is authorized.",
                file=sys.stderr,
            )
    reg = _ApiRegistry(canonical.models, canonical.model_groups)
    by_id: dict[str, ModelEntry] = {}

    raw_caps = {
        entry.id: entry.capabilities.model_fields_set for entry in canonical.models
    }

    for entry in reg.models:
        if entry.id in by_id:
            continue
        by_id[entry.id] = entry

        if entry.route == "egress_proxy":
            if not entry.api_base:
                errors.append(f"{entry.id}: route=egress_proxy requires api_base")
            if not entry.upstream_host:
                errors.append(
                    f"{entry.id}: route=egress_proxy requires upstream_host "
                    "(the multi-tenant proxy routes by X-Upstream-Host)"
                )

        if entry.reachable_from is None:
            errors.append(
                f"{entry.id}: missing reachable_from — every route-bearing entry must declare which "
                f"execution contexts its endpoint resolves from. Valid "
                f"values: {sorted(EXEC_CONTEXTS)}"
            )
        else:
            if not entry.reachable_from:
                errors.append(
                    f"{entry.id}: reachable_from is empty — an entry "
                    "reachable from nowhere is a dead row, not a fallback. "
                    "Remove it from every group, or declare where it works."
                )
            for ctx in entry.reachable_from:
                if ctx not in EXEC_CONTEXTS:
                    errors.append(
                        f"{entry.id}: unknown execution context {ctx!r} in "
                        f"reachable_from. Valid: "
                        f"{sorted(EXEC_CONTEXTS)}"
                    )

        if entry.endpoints is None:
            errors.append(
                f"{entry.id}: missing endpoints — declare the base URL per "
                f"wire format ({sorted(WIRE_FORMATS)}). Absent, krepis falls "
                "back to a default endpoint."
            )
        else:
            if not entry.endpoints:
                errors.append(f"{entry.id}: endpoints is empty")
            for fmt, url in entry.endpoints.items():
                if fmt not in WIRE_FORMATS:
                    errors.append(
                        f"{entry.id}: unknown wire format {fmt!r} in "
                        f"endpoints. Valid: {sorted(WIRE_FORMATS)}"
                    )
                elif not url:
                    errors.append(
                        f"{entry.id}: endpoints.{fmt} is empty. An empty base "
                        "URL silently targets the provider SDK default, which "
                        "may route outside the configured endpoints."
                    )

            if entry.api_base and entry.endpoints.get("openai") not in (
                None,
                entry.api_base,
            ):
                errors.append(
                    f"{entry.id}: api_base ({entry.api_base!r}) disagrees "
                    f"with endpoints.openai "
                    f"({entry.endpoints.get('openai')!r}) — these are the "
                    "same fact spelled two ways; consumers split by which "
                    "one they read"
                )

        caps = entry.capabilities
        if caps.prompt_caching and caps.automatic_prefix_caching:
            errors.append(
                f"{entry.id}: prompt_caching AND automatic_prefix_caching are "
                "both true — these are mutually exclusive mechanisms with "
                "opposite client obligations (explicit cache_control markers "
                "vs. transparent server-side prefix caching). Declaring both "
                "makes an adapter emit markers at a provider that ignores or "
                "rejects them."
            )

        if entry.cost_per_1m_cache_read is not None and not (
            caps.prompt_caching or caps.automatic_prefix_caching
        ):
            errors.append(
                f"{entry.id}: has cost_per_1m_cache_read="
                f"{entry.cost_per_1m_cache_read} but declares neither "
                "prompt_caching nor automatic_prefix_caching — a provider "
                "that publishes a cache-read rate is caching. Consumers read "
                "an undeclared mechanism as 'no caching' and price the route "
                "at its uncached rate."
            )

        if caps.prompt_caching and caps.cache_min_tokens is None:
            errors.append(
                f"{entry.id}: prompt_caching=true but cache_min_tokens is "
                "null — an explicit-breakpoint model must declare its minimum "
                "cacheable prefix. Below it a marker silently caches nothing "
                "and wastes one of four breakpoint slots, and the minima are "
                "non-monotonic across model generations so it cannot be "
                "inferred from tier or recency."
            )

        if caps.automatic_prefix_caching:
            source = caps.cache_min_tokens_source
            if caps.cache_min_tokens is None and source is None:
                errors.append(
                    f"{entry.id}: automatic_prefix_caching=true but "
                    "cache_min_tokens is a BARE null with no "
                    "cache_min_tokens_source — this is the exact shape that "
                    "can produce false canary failures. Declare "
                    "cache_min_tokens_source: unmeasured if this model has "
                    "not been measured, or measure it (ten back-to-back "
                    "identical calls through the live router) and declare "
                    "both fields."
                )
            elif source == "unmeasured" and caps.cache_min_tokens is not None:
                errors.append(
                    f"{entry.id}: cache_min_tokens_source=unmeasured but "
                    f"cache_min_tokens={caps.cache_min_tokens} is non-null — "
                    "a number attached to an admittedly-unmeasured source is "
                    "worse than no number at all, because a consumer has no "
                    "way to tell it apart from a real measurement. Either "
                    "measure it and change the source to 'measured', or set "
                    "cache_min_tokens back to null."
                )
            elif source in ("measured", "published") and caps.cache_min_tokens is None:
                errors.append(
                    f"{entry.id}: cache_min_tokens_source={source!r} but "
                    "cache_min_tokens is null — a measured or published "
                    "source must carry the value it measured or published."
                )

        if entry.status == "active":
            declared = raw_caps[entry.id]
            for field in ("cache_min_tokens", "cache_ttl_seconds"):
                if field not in declared:
                    errors.append(
                        f"{entry.id}: status=active but capabilities.{field} "
                        "is absent — declare it explicitly (null is a valid "
                        "value meaning the provider publishes none; absence "
                        "is indistinguishable from nobody having checked)"
                    )

        if entry.status == "active":
            for field in ("cost_per_1m_input", "cost_per_1m_output"):
                if getattr(entry, field) is None:
                    errors.append(
                        f"{entry.id}: status=active but {field} is missing — "
                        "cost code fails loud on an unpriced model, so this "
                        "breaks telemetry exactly when a fallback engages"
                    )

        if entry.status == "active":
            for field in ("max_context_tokens", "max_output_tokens"):
                if getattr(entry, field) is None:
                    errors.append(
                        f"{entry.id}: status=active but {field} is null — "
                        "no caller can compute context occupancy, budget "
                        "prompt size, or reserve response headroom. Every "
                        "live model has a real window; null is always a "
                        "data gap, never a deliberate assertion."
                    )

        if entry.max_output_tokens is not None:
            _default = (entry.params or {}).get("max_tokens")
            if isinstance(_default, int) and _default > entry.max_output_tokens:
                errors.append(
                    f"{entry.id}: params.max_tokens={_default} exceeds the "
                    f"provider ceiling max_output_tokens="
                    f"{entry.max_output_tokens}. The provider refuses this "
                    "request at CALL time, so nothing surfaces it until the "
                    "model is serving — and for a fallback row that is during "
                    "a degradation. Lower the default, or correct the ceiling "
                    "if upstream actually moved it."
                )

    for _ctx in EXEC_CONTEXTS:
        if any(tok in _ctx for tok in ("vpc", "subnet", "sg", "peering")):
            errors.append(
                f"execution context {_ctx!r} names a network attachment, not a "
                "place code runs. Reaching the "
                "router may not depend on network position, and a context name "
                "that asserts one invites the fix it forbids."
            )

    _check_cache_minimums(reg.models, errors)
    _check_credentials(reg.models, errors)
    active_ports = {
        row.port
        for row in listeners.services
        if row.status == "active" and row.port is not None
    }
    _check_registered_ports(reg.models, errors, active_ports, inputs.instance)
    declared = _consumer_groups(usages)
    _check_group_servability(reg, errors, inputs, declared["tool_choice"])
    _check_capability_scoped_depth(
        reg,
        errors,
        model_registry.Registry(path, raw),
        declared,
        inputs.minimum_capability_depth,
    )

    for group, member_ids in reg.model_groups.items():
        if not member_ids:
            errors.append(f"group {group!r} is empty")
            continue

        declared_primaries = [
            m.id for m in reg.models if m.group == group and m.group_role == "primary"
        ]
        if declared_primaries and member_ids[0] not in declared_primaries:
            errors.append(
                f"group {group!r} has two disagreeing primaries: "
                f"model_groups[{group!r}][0] is {member_ids[0]!r} (what krepis "
                f"resolves) but {declared_primaries!r} claim "
                f"group_role: primary. Fix the group_role field — NOT the "
                f"model_groups ordering, which is live routing "
                f"."
            )

        providers: set[str] = set()
        funded_providers: set[str] = set()
        unavailable_members: list[str] = []
        for mid in member_ids:
            entry = by_id.get(mid)

            if entry is None:
                errors.append(f"group {group!r} references unknown model id {mid!r}")
                continue

            if entry.status == "deprecated":
                errors.append(
                    f"group {group!r} contains deprecated model {mid!r} — a "
                    "deprecated entry in a live fallback chain is a latent "
                    "outage; remove it from the group in the same PR that "
                    "deprecates it"
                )
            providers.add(entry.provider)
            if entry.status == "unavailable":
                unavailable_members.append(mid)
            else:
                funded_providers.add(entry.provider)

        if len(funded_providers) < 2:
            if len(providers) >= 2 and unavailable_members:
                print(
                    f"WARNING: group {group!r} has only "
                    f"{len(funded_providers)} SERVABLE provider(s) "
                    f"({sorted(funded_providers)}) — declared redundancy is "
                    f"parked on unavailable member(s) "
                    f"{sorted(unavailable_members)}; see each entry's retest "
                    "note.",
                    file=sys.stderr,
                )
            else:
                errors.append(
                    f"group {group!r} spans only {len(providers)} provider(s) "
                    f"({sorted(providers)}) — a fallback chain sharing one upstream "
                    "gives zero redundancy against that provider rate-limiting or "
                    "going down, which is the failure that actually happens"
                )

        for ctx in EXEC_CONTEXTS:
            ctx_providers = {
                by_id[mid].provider
                for mid in member_ids
                if mid in by_id
                and by_id[mid].status == "active"
                and ctx in (by_id[mid].reachable_from or [])
            }

            ctx_declared = {
                by_id[mid].provider
                for mid in member_ids
                if mid in by_id
                and by_id[mid].status != "deprecated"
                and ctx in (by_id[mid].reachable_from or [])
            }
            if len(ctx_providers) == 0:
                print(
                    f"NOTE: group {group!r} has no directly-reachable entry "
                    f"from {ctx!r} — proxy-only by design. The LiteLLM proxy "
                    f"is the single path there, so its unavailability is an "
                    f"single point of failure.",
                    file=sys.stderr,
                )
            elif len(ctx_providers) == 1:
                if len(ctx_declared) >= 2:
                    print(
                        f"WARNING: group {group!r} has one SERVABLE provider "
                        f"({sorted(ctx_providers)}) from execution context "
                        f"{ctx!r} — declared redundancy there is parked on "
                        f"unavailable member(s) {sorted(unavailable_members)}; "
                        "see each entry's retest note.",
                        file=sys.stderr,
                    )
                else:
                    errors.append(
                        f"group {group!r} spans only one provider "
                        f"({sorted(ctx_providers)}) from execution context "
                        f"{ctx!r} — the whole-chain count passes invariant 9 while "
                        "a caller in that context has no redundancy at all. Add a "
                        "second provider reachable from there, or remove the lone "
                        "entry so the group is honestly proxy-only in that context"
                    )

    first_group, second_group = inputs.disjoint_groups
    high_ids = set(reg.model_groups.get(first_group, []))
    ultra_ids = set(reg.model_groups.get(second_group, []))
    shared = high_ids & ultra_ids
    if shared:
        errors.append(
            f"model(s) {sorted(shared)} appear in both {first_group!r} and {second_group!r} groups"
        )

    def _pair_map(group: str) -> dict[tuple[str, str], list[str]]:
        out: dict[tuple[str, str], list[str]] = {}
        for mid in reg.model_groups.get(group, []):
            if mid in by_id and mid not in shared:
                e = by_id[mid]
                out.setdefault((e.provider, e.model), []).append(mid)
        return out

    high_pairs = _pair_map(first_group)
    ultra_pairs = _pair_map(second_group)
    colliding_pairs = sorted(set(high_pairs) & set(ultra_pairs))
    exemptions = parse_disjointness_exemptions(raw, inputs.disjoint_groups, errors)
    today = datetime.now(timezone.utc).date()
    for pair in colliding_pairs:
        match = [x for x in exemptions if (x.provider, x.model) == pair]
        live = [x for x in match if today <= x.expires]
        if live:
            continue
        expired = [x for x in match if x.expires < today]
        hint = (
            f" An exemption for this exact pair EXPIRED {expired[0].expires} "
            "(re-examine it and re-date it, or clear the collision)."
            if expired
            else " To waive it, add a dated `group_disjointness_exemptions` entry "
            "naming exactly this pair with ruled_by/ruled/reason/expires — "
            "or change group membership to resolve the collision."
        )
        errors.append(
            f"{first_group} {sorted(high_pairs[pair])!r} and {second_group} "
            f"{sorted(ultra_pairs[pair])!r} resolve to the same "
            f"(provider, model) pair {pair!r} — a model grading its own "
            "output is silent self-dealing, reached through "
            "differently-named entry ids." + hint
        )

    def _upstream_identity(model_field: str) -> str:
        return model_field.strip().rsplit("/", 1)[-1].lower()

    flagged_identities = {_upstream_identity(m) for _, m in colliding_pairs}
    high_identity: dict[str, list[str]] = {}
    for mid in high_ids:
        if mid in by_id:
            high_identity.setdefault(_upstream_identity(by_id[mid].model), []).append(
                mid
            )
    ultra_identity: dict[str, list[str]] = {}
    for mid in ultra_ids:
        if mid in by_id:
            ultra_identity.setdefault(_upstream_identity(by_id[mid].model), []).append(
                mid
            )
    shared_identity = (set(high_identity) & set(ultra_identity)) - flagged_identities
    if shared_identity:
        collisions = [
            f"{sorted(high_identity[ident])!r} ({first_group}) and "
            f"{sorted(ultra_identity[ident])!r} ({second_group}) both serve {ident!r}"
            for ident in sorted(shared_identity)
        ]
        message = (
            f"{first_group} and {second_group} contain differently-routed entries that resolve "
            "to the same upstream model name — possible self-dealing "
            "through a different provider: "
            + "; ".join(collisions)
            + ". Change group membership to keep the upstream model identities disjoint."
        )
        print(f"WARNING (non-blocking): {message}", file=sys.stderr)

    for group, member_ids in reg.model_groups.items():
        flags = {mid: by_id[mid].chaos_probe for mid in member_ids if mid in by_id}
        if flags and len(set(flags.values())) > 1:
            broken = sorted(mid for mid, f in flags.items() if f)
            ordinary = sorted(mid for mid, f in flags.items() if not f)
            errors.append(
                f"group {group!r} mixes chaos_probe entries ({broken}) with "
                f"ordinary entries ({ordinary}) — a model_groups chain may "
                "never mix the two (invariant 21). A chaos_probe member in a "
                "real chain silently degrades that group into a guaranteed "
                "failure; a real model in a chaos_probe group makes it "
                "intermittently serve, defeating fault injection's need for "
                "an always-fails class. Move the entry to a group whose "
                "chaos_probe value it shares."
            )

    for entry in reg.models:
        if entry.status == "active" and entry.thinking is None:
            errors.append(
                f"model {entry.id!r} is active but declares no `thinking` "
                "(invariant 22). Declare its levels from the provider's own "
                "docs, or `thinking: unknown` — never a guess."
            )

    if errors:
        _fail(errors)

    if api_output is not None:
        api_output.write_bytes(_project_api_registry(content, raw))

    print(
        f"LLM_MODEL_REGISTRY.yaml OK — {len(complete_registry.models)} models, "
        f"{len(complete_registry.model_groups)} groups; structural validation only."
    )
    return complete_registry


def _project_api_registry(content: bytes, doc: dict[str, object]) -> bytes:
    """Strip the agent and native sections, retaining the original API bytes when possible."""
    text = content.decode("utf-8")
    excluded = {"native_registry", "agent_registry"}
    if excluded.isdisjoint(doc):
        return content
    expected = {key: value for key, value in doc.items() if key not in excluded}
    node = cast("MappingNode | None", yaml.compose(text, Loader=RegistryLoader))  # pyright: ignore[reportUnknownMemberType]  # PyYAML omits the return type.
    if isinstance(node, MappingNode) and not node.flow_style:
        private_positions = [
            index
            for index, (key, _) in enumerate(node.value)
            if isinstance(key, ScalarNode) and key.value in excluded
        ]
        first_private = len(node.value) - len(excluded & doc.keys())
        if private_positions == list(range(first_private, len(node.value))):
            first = node.value[first_private][0]
            index = first.start_mark.index
            if first.start_mark.column == 0 and text.startswith(
                f"{first.value}:", index
            ):
                return text[:index].encode("utf-8")
    return yaml.safe_dump(expected, sort_keys=False, allow_unicode=True).encode("utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a model registry.")
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--callsites", type=Path)
    parser.add_argument("--ports", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--json-schema", action="store_true")
    parser.add_argument("--api-output", type=Path)
    args = parser.parse_args(argv)
    if args.json_schema:
        json.dump(CanonicalRegistry.model_json_schema(), sys.stdout, indent=2)
        print()
        return
    for option in ("registry", "callsites", "ports", "inputs"):
        if getattr(args, option) is None:
            parser.error(f"--{option} is required for validation")
    path = cast(Path, args.registry)
    try:
        inputs = read_inputs(cast(Path, args.inputs), "model", ModelInputs)
        validate(
            path,
            inputs=inputs,
            callsites=cast(Path, args.callsites),
            ports=cast(Path, args.ports),
            api_output=cast("Path | None", args.api_output),
        )
    except (ValueError, OSError) as exc:
        _fail([str(exc)])


if __name__ == "__main__":
    main()
