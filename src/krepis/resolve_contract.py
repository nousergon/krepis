"""The answer of the router's ``resolve`` command, as a model.

``resolve_schema.json`` is generated from this module by
``scripts/gen_resolve_schema.py``; do not edit it by hand. A test fails when the two
differ. Class docstrings and field descriptions are part of the schema, so a change to
them needs a new render.

Consumers in other repositories read this contract. To rename a field, add the new one
as optional, emit both for one release, move the consumers, then remove the old one and
raise :data:`krepis.router.RESOLVE_SCHEMA_VERSION`.

Nothing is validated at resolve time: the router builds plain dicts, and the tests check
those dicts against the schema.
"""

from __future__ import annotations

import json
from typing import Dict, List, Literal, Optional, Tuple, Union, get_args

from pydantic import BaseModel, ConfigDict, Field
from pydantic.json_schema import JsonSchemaValue

from .router import EXEC_CONTEXTS, RESOLVE_SCHEMA_VERSION, WIRE_FORMATS

__all__ = [
    "ResolveCapabilities",
    "ResolveCachePricing",
    "ResolveContract",
    "SkippedEntry",
    "SCHEMA_ID",
    "render_resolve_schema",
    "resolve_json_schema",
]

#: ``$id`` of the schema. It has the version, so that a consumer can pin one.
SCHEMA_ID = (
    f"https://nousergon.dev/schemas/krepis-router-resolve-v{RESOLVE_SCHEMA_VERSION}.json"
)

#: Routes that a resolution can name. The registry's ``route`` field decides.
ResolveRoute = Literal["litellm_proxy", "egress_proxy", "openrouter", "direct"]
RESOLVE_ROUTES: Tuple[ResolveRoute, ...] = get_args(ResolveRoute)

#: What kind of name ``model`` and ``deployment_id`` carry.
WireAddressing = Literal["group", "capability_group", "deployment"]
WIRE_ADDRESSING: Tuple[WireAddressing, ...] = get_args(WireAddressing)

#: Which credential the caller must present. Keep in step with the table of secret
#: names in :mod:`krepis.router`.
AuthTokenType = Literal[
    "placeholder",
    "openrouter_key",
    "litellm_master_key",
    "direct_api_key",
]
AUTH_TOKEN_TYPES: Tuple[AuthTokenType, ...] = get_args(AuthTokenType)


class ResolveCapabilities(BaseModel):
    """Per-model feature flags as declared in the registry."""

    model_config = ConfigDict(extra="allow")

    web_search: Optional[bool] = None
    tool_choice: Optional[bool] = None
    prompt_caching: Optional[bool] = None
    automatic_prefix_caching: Optional[bool] = None
    batches: Optional[bool] = None
    streaming: Optional[bool] = None


class ResolveLongPrompt(BaseModel):
    """The rates of a whole call whose prompt is longer than ``above_tokens``, in USD per 1M tokens."""

    model_config = ConfigDict(extra="allow")

    above_tokens: int
    cost_per_1m_input: float
    cost_per_1m_output: float
    cost_per_1m_cache_read: Optional[float] = None
    cost_per_1m_cache_write: Optional[float] = None


class ResolveCachePricing(BaseModel):
    """Price card for the resolved entry, in USD per 1M tokens."""

    model_config = ConfigDict(extra="allow")

    cost_per_1m_input: Optional[float] = None
    cost_per_1m_output: Optional[float] = None
    cost_per_1m_cache_read: Optional[float] = None
    cost_per_1m_cache_write: Optional[float] = None
    long_prompt: Optional[ResolveLongPrompt] = None


class SkippedEntry(BaseModel):
    """One registry entry the resolver did not use, and why."""

    model_config = ConfigDict(extra="allow")

    registry_id: Optional[str] = None
    provider: Optional[str] = None
    reason: Optional[str] = None


class ResolveContract(BaseModel):
    """The routing decision returned by ``krepis.router.resolve_group_structured()``
    and printed by ``python3 -m krepis.router resolve <group> --json``.

    This is a CROSS-REPO CONTRACT: consumers live in alpha-engine-config (groom
    driver, groom_run.sh, disposition audit, reviewed-merge sweep) and
    claude-code-config (the clauder wrapper). Evolve it ADDITIVELY -- emit a new
    field alongside the old for one release, migrate consumers, then remove. A
    same-commit rename has broken every consumer twice
    (alpha-engine-config-I4453, and the resolve-group->resolve CLI rename before
    it).
    """

    # Open on purpose: a consumer with an older copy must accept fields that a newer
    # producer adds.
    model_config = ConfigDict(
        extra="allow",
        json_schema_extra={
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": SCHEMA_ID,
            "title": "krepis.router resolve contract",
        },
    )

    schema_version: int = Field(
        ge=RESOLVE_SCHEMA_VERSION,
        description=(
            "Contract version. Consumers MUST branch on this rather than "
            "probing for fields."
        ),
    )
    model: str = Field(
        description=(
            "Model identifier to send on the wire. On the litellm_proxy route "
            "from resolve_group_structured() this is a MODEL GROUP -- the bare "
            "group name, or '{group}-cap-{sorted capabilities}' when the caller "
            "declared `requires` -- because a fallback chain is declared on a "
            "group and addressing a concrete deployment silently opts out of it "
            "(alpha-engine-config-I10399, reversing config-I6727). From "
            "resolve_model_structured() it is the registry entry id, which is a "
            "deliberate pin with no chain. Otherwise the concrete registry model "
            "string."
        ),
    )
    display_name: str = Field(
        description=(
            "Human-readable label, e.g. 'deepseek-v4-pro (high)'. Display only "
            "-- never parse."
        ),
    )
    provider: str = Field(
        description=(
            "Upstream provider, or 'litellm' when the central router is serving."
        ),
    )
    route: ResolveRoute = Field(
        description="Which transport serves this group.",
    )
    api_base_url: str = Field(
        description=(
            "Base URL the client must target. Empty string means the provider "
            "SDK default (only valid for route=direct). Consumers MUST fail "
            "closed rather than treating a missing value as empty -- an empty "
            "base URL silently targets api.anthropic.com."
        ),
    )
    anthropic_base_url: Optional[str] = Field(
        default=None,
        deprecated=True,
        description=(
            "DEPRECATED alias for api_base_url, emitted through schema_version 2 "
            "only so unmigrated consumers keep working. Removed at "
            "schema_version 3. Do not add new reads."
        ),
    )
    deployment_id: str = Field(
        description=(
            "The model identifier to send on the wire (bare name for "
            "egress_proxy, full slug for openrouter; on litellm_proxy a MODEL "
            "GROUP for a group resolution -- see `model` -- or the registry "
            "entry id for a single-model resolution). Kept as an alias of "
            "`model` for consumers that read this key."
        ),
    )
    wire_addressing: Optional[WireAddressing] = Field(
        default=None,
        description=(
            "What KIND of name `model`/`deployment_id` is. 'group' and "
            "'capability_group' are names LiteLLM applies a fallback chain to; "
            "'deployment' addresses one concrete entry and has no chain. A "
            "consumer or auditor can tell the two apart without pattern-matching "
            "the string (alpha-engine-config-I10399). Absent from producers "
            "older than that fix."
        ),
    )
    auth_token_type: AuthTokenType = Field(
        description=(
            "Which credential the caller must present. 'placeholder' means the "
            "egress proxy injects the real key."
        ),
    )
    group: str = Field(
        description=(
            "The model group that was resolved (low|med|high|ultra). EMPTY "
            "STRING on a single-model resolution whose id is not a member of any "
            "model_groups chain -- several entries carry a vestigial top-level "
            "`group` field the registry itself does not read, and reporting it "
            "would claim a membership the registry denies."
        ),
    )
    registry_id: str = Field(
        description=(
            "Registry entry id that served this resolution, or "
            "'litellm:group:<group>' for a group resolution on the router edge "
            "(which names no entry -- see primary_registry_id). A single-model "
            "resolution always names the real entry."
        ),
    )
    primary_model: Optional[str] = Field(
        default=None,
        description=(
            "The group's declared primary model. Present on the litellm_proxy "
            "route; the model actually served may differ if the proxy fell back. "
            "On a single-model resolution there is no chain, so this is the "
            "pinned entry's own upstream model string and cannot differ from "
            "what served."
        ),
    )
    primary_registry_id: Optional[str] = Field(
        default=None,
        description=(
            "Registry id of the group's declared primary; on a single-model "
            "resolution, the pinned entry's own id."
        ),
    )
    upstream_host: Optional[str] = Field(
        default=None,
        description=(
            "Host a multi-tenant egress proxy forwards to, sent as "
            "X-Upstream-Host. Present on a direct route only."
        ),
    )
    capabilities: ResolveCapabilities = Field(
        description="Per-model feature flags as declared in the registry.",
    )
    params: Dict[str, object] = Field(
        description=(
            "Model params from the registry (max_tokens, reasoning, "
            "structured_outputs)."
        ),
    )
    thinking_levels: Optional[Union[Dict[str, object], Literal["unknown"]]] = Field(
        default=None,
        description=(
            "The thinking levels the resolved MODEL declares (krepis.thinking): "
            "{wire, default, levels, params, source}, where params maps each "
            "level to the request-body fields it sends; or 'unknown' when the "
            "mapping is unconfirmed and only 'default' may be passed. Absent on a "
            "group answer: levels are per model. Additive field."
        ),
    )
    thinking: Optional[Dict[str, object]] = Field(
        default=None,
        description=(
            "The chosen thinking level, {level, params}: merge params into the "
            "request body. With no level requested, the router's default "
            "(medium, or the declared level nearest it); empty params for "
            "'default', the provider's own. Set by resolve_target "
            "and resolve_model_structured. Additive field."
        ),
    )
    cache_pricing: Optional[ResolveCachePricing] = Field(
        default=None,
        description="Price card for the resolved entry, in USD per 1M tokens.",
    )
    supports_prompt_caching: Optional[bool] = Field(
        default=None,
        description=(
            "True only for explicit cache_control breakpoints. Automatic prefix "
            "caching needs no client markers."
        ),
    )
    automatic_prefix_caching: Optional[bool] = Field(
        default=None,
        description="Server-side transparent prefix caching.",
    )
    supports_automatic_prefix_caching: Optional[bool] = Field(
        default=None,
        deprecated=True,
        description=(
            "Per-entry form of automatic_prefix_caching, emitted on the "
            "per-provider route."
        ),
    )
    skipped_entries: Optional[List[SkippedEntry]] = Field(
        default=None,
        description=(
            "Registry entries skipped during resolution, with the reason. "
            "R12/R29: a consumer that discards this cannot tell a fallback from a "
            "primary, and a resolution that dropped the group's declared primary "
            "logs identically to one that did not. Reasons distinguish 'not "
            "reachable from execution context X', 'no <wire>-wire endpoint "
            "declared', 'egress proxy not reachable' and the deprecated "
            "exclude_route constraint."
        ),
    )
    exec_context: Optional[Literal[EXEC_CONTEXTS]] = Field(  # type: ignore[valid-type]
        default=None,
        description=(
            "The execution context this resolution was performed for "
            "(model-router-policy R29). DECLARED by the caller, never inferred by "
            "the resolver. Entries the registry does not mark reachable_from this "
            "context are filtered out and recorded in skipped_entries. Added at "
            "schema_version 2 as an additive field; consumers predating it ignore "
            "it safely. The enum is rendered from krepis.router.EXEC_CONTEXTS, so "
            "a context added there cannot be missing here."
        ),
    )
    wire: Optional[Literal[WIRE_FORMATS]] = Field(  # type: ignore[valid-type]
        default=None,
        description=(
            "The wire format api_base_url speaks. 'anthropic' is the Claude CLI's "
            "Messages format (the default); 'openai' is the OpenAI-compatible "
            "format programmatic callers on the openai transport use. The same "
            "provider is often reachable at both on different ports, so a "
            "consumer MUST NOT assume api_base_url matches its own transport "
            "without checking this field. Added at schema_version 2 as an "
            "additive field."
        ),
    )


def resolve_json_schema() -> JsonSchemaValue:
    """The JSON Schema for :class:`ResolveContract`, as a dict."""
    return ResolveContract.model_json_schema()


def render_resolve_schema() -> str:
    """Return the exact text of ``resolve_schema.json``.

    The generator script and the test both call it, so that they format alike.
    """
    return json.dumps(resolve_json_schema(), indent=2) + "\n"
