"""The single derivation of ``LLM_MODEL_REGISTRY.yaml`` (model-router-policy R6/R6a).

``model-router-policy.md`` §3.2 R6 requires that "whatever code turns the
registry into an in-process router and into a proxy config MUST be the same
code. Two independent mappings of the same registry will drift, and the drift
is invisible until it is a production incident."

Two mappings existed anyway, from the policy's adoption until 2026-08-12:
:func:`krepis.router._parse_registry` and ``alpha-engine-config``'s
``scripts/generate_litellm_proxy_config.py``. The generator did not import
krepis; it said in its own docstring that it reproduced krepis's behaviour and
kept step by hand. **All three divergences that accumulated ran the same way —
the proxy was correct and the in-process router was not:**

===  =========================  ==========================  ===============================
 #   Fact                       In-process router           Proxy generator
===  =========================  ==========================  ===============================
 1   Status filter              none                        excludes deprecated+unavailable
 2   Prefix and credential      branched on ``provider``    branches on ``route``
 3   ``tpm`` below the floor    passed through              clamped to the floor
===  =========================  ==========================  ===============================

Measured against the live registry on 2026-08-12, divergence 1 alone made five
``status: unavailable`` deployments reachable in-process — ``low-gpt-oss-120b``,
``med-qwen3-max``, ``med-deepseek-v4-flash-openrouter-max``, ``high-qwen3-max``
and ``high-deepseek-v4-pro-openrouter-max`` — while the proxy correctly excluded
every one. That is R4 ("a deprecated or forbidden model MUST NOT be reachable at
runtime") violated on one of the two paths, which is exactly the failure R6
predicts and exactly the shape nothing could see.

This module is where that stops. It owns every fact derivable from the
registry: discovery, parsing, status filtering, group ordering, and the
per-deployment litellm parameters. Its consumers own **only their own naming and
serialisation**, which legitimately differ:

* :mod:`krepis.router` builds an in-process :class:`litellm.Router` in which
  every group member is named ``{group}-{mid}``.
* The proxy generator emits every live model under its own id *as well as*
  qualified primaries, because the proxy serves callers krepis does not own.

That seam is the point: the topologies differ on purpose, the *facts* do not.
A consumer that reads ``LLM_MODEL_REGISTRY.yaml`` itself has re-forked the
derivation regardless of how thin its parse looks, and R6a's fork-detection
check exists to fail the pull request that does it.

Credential representation is the one derived fact whose shape is per-consumer,
so it is a parameter rather than a branch: an in-process router needs the key's
**value**, while a proxy config needs litellm's ``os.environ/NAME``
**reference** that the proxy resolves at call time. See :class:`ApiKeyStyle`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import date, datetime
import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import (
    TYPE_CHECKING, Annotated, Any, Dict, Iterator, List, Literal, Optional, Tuple, Union, cast, get_args,
)
from urllib.parse import urlsplit

from pydantic import (
    AfterValidator, BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, ValidationError, model_validator,
)
from pydantic_core import PydanticCustomError

from krepis import thinking as _thinking

if TYPE_CHECKING:
    from typing_extensions import LiteralString

logger = logging.getLogger(__name__)

#: A mapping parsed from the registry YAML (the document or one of its rows).
#: Its values are whatever the YAML holds; nothing narrower is known statically.
RegistryMapping = Dict[str, Any]
# Public ``entry`` parameters take ``Any``: strict consumers (alpha-engine-config
# scripts/generate_litellm_proxy_config.py and others) pass bare ``dict`` rows parsed
# from YAML, and a ``Dict[str, Any]`` parameter turns each call into a new
# reportUnknownArgumentType error in their CI (krepis#309 lesson).
RegistryEntryArg = Any  # pyright: ignore[reportExplicitAny]

#: Every value a row's ``status`` may take, in any section of the registry.
Status = Literal["active", "deprecated", "unavailable", "pending"]
#: How a request reaches the model. Decides the wire format and the credential.
Route = Literal["egress_proxy", "openrouter", "direct"]
#: Where a caller runs (``krepis.router.EXEC_CONTEXTS`` is this list).
ExecContext = Literal["laptop", "ec2", "lambda", "ci"]

#: Statuses excluded from every generated surface.
#:
#: ``deprecated`` is the permanent exit. ``unavailable`` is the
#: funded-depth-honesty state (alpha-engine-config-I6561): the entry stays in
#: the registry as the record of what exists, but a member that cannot serve —
#: an unfunded provider account, a 404ing route — must not be emitted as
#: reachable depth. Flip back to ``active`` when the entry's own retest note
#: says so.
#:
#: ``pending`` is a row declared before it is proven: named in the registry
#: (an agent CLI awaiting its first headless probe, for example) but not
#: reachable until that proof flips it to ``active``.
#:
#: Model-router-policy R4 makes this the derivation layer's job specifically:
#: deprecated rows MAY remain in the registry as documentation, and it is
#: derivation that must filter them out.
EXCLUDED_STATUSES: "frozenset[str]" = frozenset(get_args(Status)) - {"active"}

#: Placeholder credential for any route whose real key lives in the egress
#: proxy (model-router-policy R25 key isolation: the router process holds a
#: placeholder only, and an unusable key present in the process is a standing
#: liability with no upside).
EGRESS_PLACEHOLDER_ENV = "EGRESS_PROXY_PLACEHOLDER"

#: Value used when :data:`EGRESS_PLACEHOLDER_ENV` is unset. litellm requires a
#: non-empty ``api_key`` to construct a client at all, so an empty string here
#: fails the deployment at build time rather than at the (correctly ignored)
#: credential check — the proxy holds the real key. Matches the default the
#: proxy shim exports, deliberately: two different placeholders would make a
#: config diff look meaningful when it is not.
EGRESS_PLACEHOLDER_DEFAULT = "unused-placeholder-see-key-isolation-config3007"  # noqa: S105 — not a credential

#: How a consumer wants credentials rendered.
#:
#: ``"value"`` resolves the environment variable now — what an in-process
#: :class:`litellm.Router` needs. ``"reference"`` emits litellm's
#: ``os.environ/NAME`` indirection — what a proxy config needs, so the running
#: proxy resolves it at call time rather than baking a secret into a file on
#: disk.
API_KEY_STYLES = ("value", "reference")

#: Smallest ``tpm`` a deployment may carry and still be routable. See
#: :func:`declared_tpm` for why a sub-floor value is clamped rather than
#: honoured, and why no default is invented for an undeclared one.
MIN_ADMISSIBLE_TPM = 1_000_000

#: Capabilities a CONSUMER may require of a group at resolve time.
#:
#: A group is a capability tier, not a call shape. Two members of one tier can
#: differ on whether they will accept a given request at all — `low`'s primary
#: (`deepseek-v4-flash-low`) refuses a forced `tool_choice` outright while
#: thinking mode is on, and `glm-4.7-flash` accepts it (both measured
#: 2026-08-20, alpha-engine-config-I7897). The registry has recorded that
#: difference in `capabilities.tool_choice` since the schema was written; what
#: did not exist was any way for the difference to reach ROUTING. It did not,
#: and the eval judge addressed `low`, got the member the registry itself says
#: cannot serve a forced tool call, and took a permanent 400 on every attempt
#: (alpha-engine-config-I7904).
#:
#: Listed here rather than derived from the union of `capabilities` keys on
#: purpose: `prompt_caching` / `cache_min_tokens` / `automatic_prefix_caching`
#: are COST facts a consumer reads off the resolved route. Only a flag that
#: decides whether a request is ACCEPTED belongs here — requiring anything
#: else would silently narrow a chain for a preference rather than a contract.
#: `streaming` joined it 2026-08-25 (alpha-engine-config-I8164) and passes the
#: same test: a route that cannot stream does not serve a streamed request more
#: slowly, it does not serve it at all, so the flag decides ACCEPTANCE. It is
#: also the one call shape whose absence cannot be discovered from a successful
#: response — a client that fell back to a non-streaming request would get a
#: valid completion and the original request-deadline failure envelope back.
#:
#: `batches` joined 2026-08-29 (alpha-engine-config-I9308). It was deliberately
#: LEFT OUT above on the reasoning that it "names a different API surface
#: entirely" — but that framing described the wrong axis. A batch submission
#: either is accepted by a route (an async fan-out endpoint exists there) or
#: it is not; a route that cannot serve one does not serve it more slowly or
#: more expensively, exactly the acceptance test `streaming` already passes.
#: The prior exclusion is also what let six `LLM_MODEL_REGISTRY.yaml` rows
#: declare `capabilities.batches: true` on OpenRouter routes that expose no
#: Message Batches endpoint at all — a lie about the MODEL rather than the
#: ROUTE — sit unnoticed for weeks, because nothing at resolve time ever
#: consulted the flag (alpha-engine-config-I9263/I9308). Those six rows are
#: corrected to `false` in the same change that adds this entry. Until a
#: route somewhere declares `batches: true` truthfully, a group required to
#: serve it resolves to zero live members and
#: :class:`CapabilityUnavailableError` fires at resolve time (R20 fail
#: closed) — a registry gap, honestly reported, not a `ValueError` saying the
#: flag itself is unknown.
ROUTABLE_CAPABILITIES = ("tool_choice", "streaming", "batches")

# Registry key, canonical price-card key, LiteLLM key.
LITELLM_CACHE_READ_PRICE_FIELDS = (
    "cost_per_1m_cache_read", "cache_read_per_1m", "cache_read_input_token_cost"
)
LITELLM_PRICE_FIELDS = (
    ("cost_per_1m_input", "input_per_1m", "input_cost_per_token"),
    ("cost_per_1m_output", "output_per_1m", "output_cost_per_token"),
    LITELLM_CACHE_READ_PRICE_FIELDS,
)
#: Registry key -> LiteLLM key, for every rate a row can state. ``long_prompt`` repeats these keys.
LITELLM_RATE_KEYS = {
    **{ours: litellm for ours, _, litellm in LITELLM_PRICE_FIELDS},
    "cost_per_1m_cache_write": "cache_creation_input_token_cost",
}
#: What a resolved answer carries as ``cache_pricing``.
ROW_PRICE_KEYS = (*LITELLM_RATE_KEYS, "long_prompt")


def litellm_prices(entry: Mapping[str, object]) -> Dict[str, float]:
    """The row's rates as LiteLLM's per-token settings, a long prompt's under LiteLLM's own names for them."""
    long_prompt = cast("Mapping[str, object]", entry.get("long_prompt") or {})
    suffix = f"_above_{cast(int, long_prompt['above_tokens']) // 1000}k_tokens" if long_prompt else ""
    return {
        litellm + end: float(cast(float, rates[ours])) / 1_000_000.0
        for rates, end in ((entry, ""), (long_prompt, suffix))
        for ours, litellm in LITELLM_RATE_KEYS.items()
        if rates.get(ours) is not None
    }


class RegistryNotFoundError(FileNotFoundError):
    """Raised when no registry file can be located.

    Its own type because fail-closed (model-router-policy R20) is the required
    behaviour and callers must be able to distinguish "no registry" from any
    other ``FileNotFoundError`` raised while reading one.
    """


class CapabilityUnavailableError(RuntimeError):
    """No live member of a group declares a capability the caller requires.

    Raised at RESOLVE time, before any request is built. Fail-closed (R20) is
    the required behaviour: the alternative is to hand back a deployment the
    registry itself says cannot accept the call, which is a permanent 400 the
    caller then re-reads as an availability problem.

    Carries the rejected members and the reason each was rejected, because the
    surfaced error is frequently the only artifact a weekly unattended caller
    leaves behind.
    """

    def __init__(self, group: str, capability: str, rejected: List[Tuple[str, str]]) -> None:
        self.group = group
        self.capability = capability
        self.rejected = rejected
        detail = "; ".join(f"{mid}: {why}" for mid, why in rejected) or "the group has no live members at all"
        super().__init__(
            f"model group {group!r} has no live member declaring "
            f"capabilities.{capability} — {detail}. This is a REGISTRY gap, not "
            f"an availability event: no retry and no fallback can satisfy it. "
            f"Add a member that declares capabilities.{capability}: true, or "
            f"move the call site to a group that has one."
        )


def find_registry(explicit: Optional[Path] = None) -> Path:
    """Locate ``LLM_MODEL_REGISTRY.yaml``. Fails closed.

    Order: *explicit* argument, then ``$LLM_MODEL_REGISTRY_PATH``, and nothing
    else. There is deliberately no search of the working directory or of any
    folder above it: such a walk took whichever model list it met first, which
    could be one in a leftover checkout of a repository about to be frozen, and
    the program then ran on an old list of models and said nothing.

    There is exactly ONE source of truth (R1), so a miss raises rather than
    falling back to any built-in list. A hardcoded model list reachable when
    discovery fails is a per-consumer copy of the registry, which is the thing
    R1 forbids.
    """
    if explicit is not None:
        p = Path(explicit)
        if p.is_file():
            return p
        raise RegistryNotFoundError(f"registry path {p} does not exist")

    env_path = os.environ.get("LLM_MODEL_REGISTRY_PATH")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
        raise RegistryNotFoundError(
            "LLM_MODEL_REGISTRY_PATH=%s but that file does not exist" % env_path
        )

    raise RegistryNotFoundError(
        "no registry configured — set LLM_MODEL_REGISTRY_PATH to the registry "
        "file to use. Nothing is searched for: a file found by walking up from "
        "the working directory may belong to a leftover checkout, and running "
        "on an old model list is worse than failing here."
    )


def entry_declares_capability(entry: RegistryEntryArg, capability: str) -> bool:  # pyright: ignore[reportExplicitAny]  # see RegistryEntryArg
    """True only when *entry* declares *capability* as literal ``True``.

    Absence is NOT capability. An undeclared flag means nobody measured it, and
    treating "unknown" as "supported" is how a group ends up routing a forced
    tool call at a model that refuses one. The registry schema requires the
    flag on every entry; a row missing it is a registry defect the validator
    catches, and until it does, this returns False and the member is skipped
    with a stated reason rather than gambled on.
    """
    capabilities: RegistryMapping = entry.get("capabilities") or {}
    return capabilities.get(capability) is True


def entry_reachable_from(entry: RegistryEntryArg, exec_context: str) -> bool:  # pyright: ignore[reportExplicitAny]  # see RegistryEntryArg
    """Whether *entry* declares itself reachable from *exec_context* (R28).

    An entry with no ``reachable_from`` key is **not** reachable from anywhere.

    This branch used to be permissive — an undeclared entry was treated as
    reachable from every context, with a warning — as the R19
    additive-then-remove migration position, to be removed "once the validator
    is enforcing."  The validator has been enforcing since #6203
    (``scripts/validate_llm_model_registry.py`` fails a pull request on a
    route-bearing row with no ``reachable_from``, asserted by
    ``test_missing_reachable_from_fails``), so this is that removal.

    It is not bookkeeping.  On 2026-08-03 the copy of the registry the Director
    Lambda actually reads — an S3 object published by hand, one day behind the
    repo — still had no ``reachable_from`` on the ``ultra`` chain.  The
    permissive branch read that silence as universal reachability and served
    ``glm-5.2`` at ``openrouter.ai`` from a Lambda, DLP-unscanned, while logging
    a healthy route (alpha-engine-config-I6183, model-router-policy R26).  A
    default that turns *absence of a declaration* into *permission* converts a
    stale artifact into a policy breach, silently, which is what R20 (fail
    closed) forbids.

    A skipped entry is recorded in ``skipped_entries`` with the reason naming
    the missing declaration, so this surfaces as a diagnosable resolution
    failure rather than an unexplained one — and, per R20, resolution raises
    only when nothing in the chain can serve.

    Public since ``alpha-engine-config-I10349`` — the single implementation of
    this predicate now has one public name, so a second package (``crucible``)
    needing it does not have to choose between importing a private symbol or
    re-deriving the rule. ``krepis.router._entry_reachable_from`` is a thin
    alias kept for existing in-module callers.
    """
    declared = entry.get("reachable_from")
    if declared is None:
        logger.error(
            "Registry entry %r declares no reachable_from and is therefore "
            "UNREACHABLE from every context. model-router-policy R28 makes the "
            "field required and the registry validator enforces it, so this "
            "entry came from a registry copy that is stale or hand-written. "
            "Fix the registry — do not read the omission as permission.",
            entry.get("id", "<unknown>"),
        )
        return False
    return exec_context in declared


def entry_transport(entry: RegistryEntryArg) -> str:  # pyright: ignore[reportExplicitAny]
    """Return the declared transport; legacy entries remain API."""
    transport = entry.get("execution_transport", "api")
    if not isinstance(transport, str) or transport not in ("api", "native"):
        raise ValueError(f"invalid execution transport: {transport!r}")
    return transport


def require_api_entry(entry: RegistryEntryArg) -> None:  # pyright: ignore[reportExplicitAny]
    """Refuse native metadata before API credentials or deployments are derived."""
    if entry_transport(entry) != "api":
        raise ValueError("native execution transport cannot be used as an API deployment")


def _snapshot_value(value: object) -> object:
    """Type-tag YAML values so dates cannot collide with strings or mappings."""
    if value is None:
        return ["null"]
    if type(value) in (bool, int, float, str):
        return [type(value).__name__, value]
    if type(value) is datetime:
        return ["datetime", value.isoformat()]
    if type(value) is date:
        return ["date", value.isoformat()]
    if isinstance(value, list):
        return ["list", [_snapshot_value(item) for item in cast(List[object], value)]]
    if isinstance(value, dict):
        mapping = cast(Dict[object, object], value)
        if any(not isinstance(key, str) for key in mapping):
            raise ValueError("registry snapshot keys must be strings")
        entries = cast(Dict[str, object], mapping)
        return ["mapping", [[key, _snapshot_value(entries[key])] for key in sorted(entries)]]
    raise ValueError("unsupported registry snapshot value")


class Registry:
    """A parsed registry: the derivation's shared intermediate representation.

    Holds the raw document plus the two views every consumer needs — the live
    model index and, per group, its live members in declared order. Consumers
    render from this; none of them re-reads the file.
    """

    def __init__(self, path: Path, doc: RegistryMapping) -> None:
        self.path = path
        self.doc = doc
        rows: List[RegistryMapping] = doc.get("models") or []
        for row in rows:
            entry_transport(row)
        self.models: Dict[str, RegistryMapping] = {
            m["id"]: m for m in rows if "id" in m
        }
        self.groups: Dict[str, List[str]] = dict(doc.get("model_groups") or {})

    def ruled_rows(self) -> Dict[str, HostRule]:
        """The live rows on a host that has a rule, by id. Refuses a registry that breaks one."""
        try:
            rules = _HOST_RULES.validate_python(self.doc.get("host_rules") or {})
        except ValidationError as error:
            raise ValueError("host_rules is not as its schema says") from error
        if problems := _host_rule_problems(list(self.models.values()), self.groups, rules):
            raise ValueError("; ".join(problems))
        return {mid: rule for rule in rules.values() for mid in rule.instead_of.values()}

    def snapshot_revision(self) -> str:
        """Versioned digest of the loaded snapshot, including YAML timestamps.

        Mapping order is immaterial; sequence order and scalar types matter.
        Unsupported values and nonfinite numbers fail closed. This is a content
        identity, not proof of qualification or authorization. Changing from an
        older digest algorithm invalidates its qualification references.
        """
        raw = json.dumps(["krepis.registry.snapshot.v1", _snapshot_value(self.doc)],
                         separators=(",", ":"), allow_nan=False, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @property
    def live_models(self) -> Dict[str, RegistryMapping]:
        """API models whose ``status`` is not in :data:`EXCLUDED_STATUSES`.

        A row with no ``status`` counts as live: the field is optional in the
        registry schema, and treating its absence as excluded would silently
        empty the config the first time somebody omitted it.
        """
        return self.live_models_for("api")

    def live_models_for(self, transport: str) -> Dict[str, RegistryMapping]:
        """Live models for an explicitly selected execution transport."""
        entry_transport({"execution_transport": transport})
        return {
            mid: entry
            for mid, entry in self.models.items()
            if entry.get("status") not in EXCLUDED_STATUSES
            and entry_transport(entry) == transport
            and entry.get("native_egress") is not True
        }

    def live_group_ids(
        self, group: str, *, requires: Tuple[str, ...] = (), transport: str = "api"
    ) -> List[str]:
        """Live members of *group*, in declared order, with each drop logged.

        Filtering happens BEFORE the caller enumerates, never inside its loop.
        Filtering inside the loop keys "is this the primary?" off ``i == 0`` of
        the RAW list, so a group whose first member is deprecated generates no
        alias at all and ``completion(model="low")`` fails with "model not
        found" — a worse outcome than the dead member the filter exists to
        remove.

        *transport* defaults to API; native selection must be explicit.

        *requires* narrows further to members declaring EVERY named capability
        (:data:`ROUTABLE_CAPABILITIES`). Status and capability are two different
        rejections and are logged as two different reasons: a member excluded
        for status may come back, a member excluded for capability never will
        for this call shape.

        An empty answer is a WARNING only when nothing was required. A
        capability-scoped enumeration is what the config generator asks of every
        group for every capability, and leaving out a group that lacks one is
        the normal answer — seven such warnings at every start are not seven
        findings, they are noise that hides the real one. An empty answer with
        no *requires*, a group with no live member at all, stays a WARNING that
        names the group. The return value is the same either way, and
        :class:`CapabilityUnavailableError` still refuses the resolve at the
        caller.
        """
        live: List[str] = []
        for mid, _reason in self._group_members(group, requires=requires, transport=transport):
            if _reason is None:
                live.append(mid)
        if not live:
            log_empty = logger.warning if not requires else logger.debug
            log_empty(
                "group %r has no live members%s — no alias will be generated",
                group,
                f" declaring {list(requires)}" if requires else "",
            )
        return live

    def _group_members(
        self, group: str, *, requires: Tuple[str, ...] = (), transport: str = "api"
    ) -> Iterator[Tuple[str, Optional[str]]]:
        """Yield ``(member_id, rejection_reason_or_None)`` in declared order."""
        entry_transport({"execution_transport": transport})
        for mid in self.groups.get(group, []):
            entry = self.models.get(mid)
            if entry is None:
                logger.warning(
                    "model %r referenced in group %r is not in the models list", mid, group
                )
                yield mid, "not present in the models list"
                continue
            if entry_transport(entry) != transport:
                yield mid, f"execution transport is {entry_transport(entry)!r}, requested {transport!r}"
                continue
            if entry.get("native_egress") is True:
                yield mid, "native egress requires explicit named resolution"
                continue
            status = entry.get("status")
            if status in EXCLUDED_STATUSES:
                logger.info(
                    "model %r in group %r is status=%s — excluded from derivation",
                    mid, group, status,
                )
                yield mid, f"status is {status!r}"
                continue
            missing = [cap for cap in requires if not entry_declares_capability(entry, cap)]
            if missing:
                logger.info(
                    "model %r in group %r does not declare %s — excluded from a "
                    "capability-scoped derivation",
                    mid, group, missing,
                )
                yield mid, (
                    "does not declare "
                    + ", ".join(f"capabilities.{c}: true" for c in missing)
                )
                continue
            yield mid, None

    def capability_rejections(
        self, group: str, *, requires: Tuple[str, ...] = (), transport: str = "api"
    ) -> List[Tuple[str, str]]:
        """Every member of *group* that was rejected, with the reason."""
        return [
            (mid, reason)
            for mid, reason in self._group_members(group, requires=requires, transport=transport)
            if reason is not None
        ]

    def iter_live_groups(
        self, *, requires: Tuple[str, ...] = (), transport: str = "api"
    ) -> Iterator[Tuple[str, List[str]]]:
        """Yield ``(group, live_member_ids)`` for every group with a live member."""
        entry_transport({"execution_transport": transport})
        for group in self.groups:
            live = self.live_group_ids(group, requires=requires, transport=transport)
            if live:
                yield group, live


def load_registry(path: Optional[Path] = None) -> Registry:
    """Read and parse the registry. The ONLY place its YAML is loaded."""
    from krepis.strict_config import yaml_document

    resolved = path if path is not None else find_registry()
    with open(resolved) as fh:
        doc = yaml_document(fh.read())
    if not isinstance(doc, dict):
        raise ValueError(
            "registry at %s did not parse to a mapping (got %s)" % (resolved, type(doc).__name__)
        )
    return Registry(resolved, cast("RegistryMapping", doc))


# ── The registry's schema ────────────────────────────────────────────────
#
# Every field the registry may carry, declared once. The publisher
# (:mod:`krepis.publish_llm_model_registry`) parses the whole file through
# :class:`ModelRegistryDocument`, so a misspelled, renamed or unknown field
# stops it. :func:`load_registry` stays tolerant on purpose: a consumer pinned
# to an older krepis must keep routing when a newer registry adds a field.


def refused(rule: str) -> PydanticCustomError:
    """A broken rule in our own words. They are the error's type, which is what
    :func:`krepis.safe_errors.invalid_fields` prints, so they quote no input."""
    kind: LiteralString = cast("LiteralString", rule)
    return PydanticCustomError(kind, "{rule}", {"rule": rule})


class Strict(BaseModel):
    """No unknown field, no coercion, no input value in an error."""

    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, hide_input_in_errors=True
    )


def _url(value: str) -> str:
    try:
        parts = urlsplit(value)
        valid = parts.scheme in ("http", "https") and bool(parts.hostname) and parts.port != 0 and not re.search(r"\s", value)
    except ValueError:  # its text quotes the URL
        valid = False
    if not valid:
        raise refused("expected an absolute http or https URL")
    return value


#: One line with no surrounding blanks: an id, a name or a hostname.
Name = Annotated[str, Field(max_length=512, pattern=r"^\S(.*\S)?$")]
#: Any text that is not blank.
Text = Annotated[str, Field(pattern=r"\S")]
Url = Annotated[str, AfterValidator(_url)]
#: A bare hostname, in the one spelling that two rows can be compared by.
Host = Annotated[str, Field(pattern=r"^[a-z0-9-]+(\.[a-z0-9-]+)+$")]
#: The integer 1; ``true`` and ``1.0`` are refused.
SchemaVersion = Annotated[int, Field(ge=1, le=1)]
_Count = Annotated[int, Field(gt=0)]
_Price = Annotated[float, Field(ge=0)]
_Members = Annotated[List[Name], Field(min_length=1)]
#: The provider facts a row declares that an upstream catalogue also publishes.
UpstreamField = Literal[
    "cost_per_1m_input", "cost_per_1m_output", "cost_per_1m_cache_read",
    "max_context_tokens", "max_output_tokens",
]


class Capabilities(Strict):
    """What the route accepts. Adapters branch on these and nothing else."""

    web_search: bool
    tool_choice: bool
    prompt_caching: bool
    automatic_prefix_caching: bool
    batches: bool
    streaming: Optional[bool] = None
    cache_min_tokens: Optional[_Count] = None
    cache_min_tokens_source: Optional[Literal["measured", "published", "unmeasured"]] = None
    cache_ttl_seconds: Optional[_Count] = None


class Reasoning(Strict):
    enabled: Optional[bool] = None
    exclude: Optional[bool] = None
    effort: Optional[Name] = None


class ThinkingSwitch(Strict):
    type: Name


class RequestParams(Strict):
    max_tokens: _Count
    structured_outputs: Optional[bool] = None
    reasoning: Optional[Reasoning] = None
    thinking: Optional[ThinkingSwitch] = None
    cache_control: Optional[bool] = None
    #: False: the provider keeps no copy of a Responses call. Only for a ``responses/`` model.
    store: Optional[Literal[False]] = None


class ThinkingLevels(Strict):
    wire: Literal["openai", "anthropic"]
    default: Name
    levels: List[Name]
    params: Dict[Name, Dict[str, JsonValue]]
    source: Url

    @model_validator(mode="after")
    def _levels_are_closed(self) -> "ThinkingLevels":
        try:
            _ = _thinking.parse(self.model_dump())
        except _thinking.ThinkingLevelError as exc:
            raise refused("default, levels and params disagree") from exc
        return self


class LongPrompt(Strict):
    """The rates of a whole call whose prompt is longer than ``above_tokens``."""

    #: The thresholds that LiteLLM has settings for; it ignores any other without an error.
    above_tokens: Literal[100_000, 200_000, 272_000]
    cost_per_1m_input: _Price
    cost_per_1m_output: _Price
    cost_per_1m_cache_read: Optional[_Price] = None
    cost_per_1m_cache_write: Optional[_Price] = None


class ModelRow(Strict):
    """One API deployment."""

    id: Name
    name: Name
    provider: Name
    route: Route
    model: Name
    status: Status
    reachable_from: List[ExecContext] = Field(min_length=1)
    #: Base URL per wire. Never blank: readers go by the key, and a client given
    #: an empty URL calls its default address, past the egress proxy.
    endpoints: Dict[Literal["openai", "anthropic"], Url] = Field(min_length=1)
    params: RequestParams
    capabilities: Capabilities
    execution_transport: Optional[Literal["api"]] = None
    native_egress: Optional[bool] = None
    chaos_probe: Optional[bool] = None
    api_key_env: Optional[Name] = None
    api_base: Optional[Url] = None
    upstream_host: Optional[Host] = None
    openrouter_provider_pinning: Optional[Dict[str, JsonValue]] = None
    rpm: Optional[_Count] = None
    tpm: Optional[_Count] = None
    cost_per_1m_input: Optional[_Price] = None
    cost_per_1m_output: Optional[_Price] = None
    cost_per_1m_cache_read: Optional[_Price] = None
    #: Only where the provider bills a cache write at its own rate; without it, a write costs the input rate.
    cost_per_1m_cache_write: Optional[_Price] = None
    long_prompt: Optional[LongPrompt] = None
    max_context_tokens: Optional[_Count] = None
    max_output_tokens: Optional[_Count] = None
    #: Field -> why ours deliberately differs from, or is missing in, upstream.
    pricing_overrides: Dict[UpstreamField, Text] = Field(default_factory=dict)
    thinking: Optional[Union[Literal["unknown"], ThinkingLevels]] = None
    group: Optional[Name] = None
    group_role: Optional[Literal["primary", "fallback"]] = None
    excluded_from_group: Optional[Name] = None
    excluded_from_group_reason: Optional[Text] = None
    notes: Optional[Text] = None

    @model_validator(mode="after")
    def _long_prompt_prices_what_the_row_prices(self) -> "ModelRow":
        if self.long_prompt and any(
            (getattr(self, key) is None) != (getattr(self.long_prompt, key) is None) for key in LITELLM_RATE_KEYS
        ):
            raise refused("long_prompt must state exactly the rates that the row states")
        return self


class HostRule(Strict):
    """What may be sent to one provider's host. Without a rule a host takes any row and any work."""

    #: The provider's names of the only models that a row on this host may have.
    models: List[Name] = Field(min_length=1)
    #: The only kind of work, as the caller states it. A call that states none is private.
    work: Literal["public"]
    #: The apps, by their router key's name, whose statement counts.
    apps: List[Name] = Field(min_length=1)
    #: The row or group that a caller asks for -> the row on this host that answers when the work is this kind.
    instead_of: Dict[Name, Name] = Field(min_length=1)
    reason: Text
    ruled_by: Name
    ruled: date


_HOST_RULES: TypeAdapter[Dict[str, HostRule]] = TypeAdapter(Dict[Host, HostRule])


class DisjointnessExemption(Strict):
    """A dated exception for one exact provider and model pair."""

    groups: List[Name] = Field(min_length=2, max_length=2)
    provider: Name
    model: Name
    ruled_by: Name
    ruled: date
    expires: date
    reason: Text

    @model_validator(mode="after")
    def _dates_are_ordered(self) -> "DisjointnessExemption":
        if self.expires < self.ruled:
            raise refused("expires precedes ruled")
        return self


class BalanceApi(Strict):
    available: bool
    reason: Optional[Text] = None
    endpoint: Optional[Url] = None
    method: Optional[Literal["GET", "POST"]] = None
    auth: Optional[Name] = None
    headroom_field: Optional[Name] = None
    notes: Optional[Text] = None


class ProviderBilling(Strict):
    billing_model: Name
    balance_api: BalanceApi
    ssm_key: Name
    dashboard: Url
    manual_check_required: Optional[bool] = None
    typical_weekly_usd: Optional[_Price] = None
    headroom_floor_multiple: Optional[_Price] = None
    headroom_floor_usd_fallback: Optional[_Price] = None


class NativeMetadata(Strict):
    """The released wire contract, ``native_entry_schema.json``."""

    schema_version: SchemaVersion
    adapter_id: Name
    processors: _Members
    execution_class: Name
    billing: Name
    qualification_ref: Name
    deployment_ref: Name
    served_models: _Members

    @model_validator(mode="after")
    def _lists_are_sets(self) -> "NativeMetadata":
        if _repeated(self.processors) or _repeated(self.served_models):
            raise refused("processors and served_models must not repeat a value")
        return self


class NativeRow(Strict):
    """A subscription execution target: no API price, credential or endpoint."""

    id: Name
    name: Name
    provider: Name
    model: Name
    status: Status
    execution_transport: Literal["native"]
    native: NativeMetadata
    router_qualified: Optional[bool] = None


class NativeRegistryDocument(Strict):
    """A namespace apart from the API readers' rows and groups."""

    schema_version: SchemaVersion
    models: List[NativeRow] = Field(min_length=1)
    model_groups: Dict[Name, _Members] = Field(min_length=1)


# ── Agent CLIs (top-level ``agent_registry``) ────────────────────────────
#
# An agent row names a command-line agent run on a subscription (for example
# a vendor's coding CLI), not an API deployment. It carries how to invoke the
# CLI and which KIND of credential it signs in with, never a credential value
# or a path to one. It lives in its own namespace so no API derivation (proxy
# config, groups, AppConfig publication) and no native content route's
# snapshot ever sees it. Parsed only on request: a malformed agent section
# fails agent resolution, never an API resolve.

#: Agent row fields copied into a resolve answer (all but id, kind, status, runs_via).
AGENT_ANSWER_FIELDS = ("name", "family", "provider", "billing", "credential_type")


class AgentRunsVia(Strict):
    """How to run the CLI non-interactively. A command, never a credential.

    ``stdin`` writes the prompt to the CLI's standard input. ``arg`` appends it
    as the final argv item, for a CLI whose headless mode takes it only there:
    it is then visible in the host's process list and bounded by the OS
    argument-length limit, so prefer ``stdin`` wherever the CLI supports it.
    """

    argv: List[Text] = Field(min_length=1)
    prompt: Literal["stdin", "arg"]


class AgentEntry(Strict):
    id: Name
    name: Name
    kind: Literal["agent"]
    family: Name
    provider: Name
    status: Status
    billing: Name
    credential_type: Name
    runs_via: AgentRunsVia


class AgentRegistryDocument(Strict):
    schema_version: SchemaVersion
    agents: List[AgentEntry] = Field(min_length=1)
    agent_groups: Dict[Name, Annotated[List[Name], Field(min_length=1)]]
    plans: Dict[Name, Name] = Field(default_factory=dict)


class AgentRegistry:
    """Agent rows by id and agent groups (declared order), validated on load."""

    def __init__(self, section: object, api: Registry) -> None:
        body = AgentRegistryDocument.model_validate(section)
        self.agents: Dict[str, RegistryMapping] = {row.id: row.model_dump() for row in body.agents}
        self.groups: Dict[str, List[str]] = dict(body.agent_groups)
        #: Plan name (what is paid for) -> the agent or API name that serves it.
        self.plans: Dict[str, str] = dict(body.plans)
        if len(self.agents) != len(body.agents):
            raise refused("agent registry: duplicate agent id")
        for index, ids in enumerate(self.groups.values()):
            if _repeated(ids) or not set(ids) <= set(self.agents):
                raise refused(f"agent registry: agent_groups <{index}> needs unique known agent ids")
        api_names = set(api.models) | set(api.groups)
        own_names = set(self.agents) | set(self.groups)
        if api_names & own_names:
            raise refused("agent registry: a name is also used by API models or groups")
        names = api_names | own_names
        for index, (plan, target) in enumerate(self.plans.items()):
            if target not in names:
                raise refused(f"agent registry: plans <{index}> names an unknown target")
            if plan != target and plan in names:
                raise refused(f"agent registry: plans <{index}> is already another registry name")


def load_agents(registry: Registry) -> AgentRegistry:
    """Parse the ``agent_registry`` section of an already-loaded registry."""
    if "agent_registry" not in registry.doc:
        raise ValueError(f"registry at {registry.path} declares no agent_registry")
    return AgentRegistry(registry.doc["agent_registry"], registry)


class ModelRegistryDocument(Strict):
    """The whole registry file, with every cross-reference resolved."""

    schema_version: SchemaVersion
    models: List[ModelRow] = Field(min_length=1)
    model_groups: Dict[Name, _Members] = Field(min_length=1)
    host_rules: Dict[Host, HostRule] = Field(default_factory=dict)
    group_disjointness_exemptions: List[DisjointnessExemption] = Field(default_factory=list)
    provider_billing: Dict[Name, ProviderBilling] = Field(default_factory=dict)
    # Required: a private section that is missing may stand under another name.
    native_registry: NativeRegistryDocument
    agent_registry: AgentRegistryDocument

    @model_validator(mode="after")
    def _references_resolve(self) -> "ModelRegistryDocument":
        problems = _membership_problems(self.models, self.model_groups)
        by_id = {row.id: row for row in self.models}
        problems += _host_rule_problems([row.model_dump() for row in self.models], self.model_groups, self.host_rules)
        for index, exemption in enumerate(self.group_disjointness_exemptions):
            if not set(exemption.groups) <= set(self.model_groups):
                problems.append(f"group_disjointness_exemptions.{index} names an unknown group")
        if not set(self.provider_billing) <= {row.provider for row in self.models}:
            problems.append("provider_billing names a provider that no model row has")
        native_ids = [row.id for row in self.native_registry.models]
        native_groups = self.native_registry.model_groups
        if _repeated(native_ids):
            problems.append("native_registry declares an id twice")
        if (set(by_id) | set(self.model_groups)) & (set(native_ids) | set(native_groups)):
            problems.append("an API and a native name are the same")
        for index, members in enumerate(native_groups.values()):
            if _repeated(members) or not set(members) <= set(native_ids):
                problems.append(f"native_registry.model_groups <{index}> needs unique members from its own rows")
        # Against the API names alone, as the router loads it: a plan cannot reach a native name.
        agents = AgentRegistry(self.agent_registry, Registry(Path(), {
            "models": [{"id": name} for name in by_id], "model_groups": self.model_groups,
        }))
        if {*agents.agents, *agents.groups, *agents.plans} & {*native_ids, *native_groups}:
            problems.append("an agent and a native name are the same")
        if problems:
            raise refused("; ".join(problems))
        return self


def _hosts(row: RegistryEntryArg) -> set[str]:
    """Every host that a client of *row* may be sent to."""
    urls = [row.get("api_base"), *cast("Mapping[str, object]", row.get("endpoints") or {}).values()]
    return {str(row.get("upstream_host") or "").lower(), *(urlsplit(str(url)).hostname or "" for url in urls if url)}


def _host_rule_problems(rows: Sequence[RegistryEntryArg], groups: Mapping[str, Sequence[str]],
                        rules: Mapping[str, HostRule]) -> List[str]:
    live = {str(row["id"]): row for row in rows if row.get("status") not in EXCLUDED_STATUSES}
    listed = {mid for members in groups.values() for mid in members}
    problems: List[str] = []
    for index, (host, rule) in enumerate(rules.items()):
        ruled = {mid: row for mid, row in live.items() if host in _hosts(row)}
        if not {row.get("model") for row in ruled.values()} <= set(rule.models):
            problems.append(f"host_rules <{index}>: a row on the host has a model that the rule does not allow")
        if listed & set(ruled):
            # A group's members stand in for each other whatever the work is.
            problems.append(f"host_rules <{index}>: a row on the host is in a model group")
        if set(rule.instead_of.values()) != set(ruled) or not set(rule.instead_of) <= (set(live) - set(ruled)) | set(groups):
            problems.append(f"host_rules <{index}>: instead_of must lead from groups or rows on other hosts to every row on the host")
    return problems


def _repeated(values: Iterable[str]) -> List[str]:
    return [value for value, count in Counter(values).items() if count > 1]


def _membership_problems(rows: List[ModelRow], groups: Dict[str, List[str]]) -> List[str]:
    """``model_groups`` alone says which rows a group has, in fallback order.

    What a row repeats of it is read by nothing and optional, but must agree: a
    group the row names lists it, and a row that says it was left out is in no
    list. Problems name places only: ``<n>`` is the nth key of a mapping,
    counted from 0.
    """
    by_id = {row.id: row for row in rows}
    listed = {mid for members in groups.values() for mid in members}
    problems = [
        f"models.{index} repeats an id" for index, row in enumerate(rows) if by_id[row.id] is not row]
    for number, members in enumerate(groups.values()):
        where = f"model_groups <{number}>"
        if _repeated(members):
            problems.append(f"{where} lists a model twice")
        problems += [
            f"{where}.{index} is an unknown model" for index, mid in enumerate(members) if mid not in by_id
        ]
    for index, row in enumerate(rows):
        if row.group is not None and row.id not in groups.get(row.group, []):
            problems.append(f"models.{index} declares a group that does not list it")
        if (row.group is None) != (row.group_role is None):
            problems.append(f"models.{index} needs both group and group_role, or neither")
        if (row.excluded_from_group is None) != (row.excluded_from_group_reason is None):
            problems.append(f"models.{index} needs both excluded_from_group and its reason, or neither")
        if row.excluded_from_group is not None:
            if row.excluded_from_group not in groups:
                problems.append(f"models.{index} is excluded from an unknown group")
            if row.group is not None or row.id in listed:
                problems.append(f"models.{index} is excluded from its group and also a member")
    return problems


# ── Per-entry derived facts ──────────────────────────────────────────────
#
# ROUTE decides the wire format and the credential; PROVIDER only says whose
# model it is. Both helpers below branch on `route` FIRST for that reason.
#
# They used to branch on `provider` alone in one of the two forked
# derivations, which was correct only because every openrouter row also
# carried provider: openrouter. A row with provider: anthropic +
# route: openrouter — the shape you get by moving an existing direct entry
# onto the aggregator — produced `anthropic/anthropic/claude-opus-5` against
# ANTHROPIC_API_KEY: a doubled prefix and the wrong credential, i.e. a 401 on
# a model the picker offers. Caught 2026-07-29 doing exactly that move, fixed
# in the generator, and never carried across to krepis — divergence 2 in this
# module's header.

def egress_wire(entry: RegistryEntryArg) -> str:  # pyright: ignore[reportExplicitAny]  # see RegistryEntryArg
    """The wire an egress_proxy entry's deployment speaks: ``anthropic`` when its declared
    ``endpoints`` name the Anthropic wire and not the OpenAI one, else ``openai``."""
    endpoints = entry.get("endpoints")
    declared: set[str] = ({str(k) for k in cast("dict[object, object]", endpoints)}
                          if isinstance(endpoints, dict) else set())
    return "anthropic" if "anthropic" in declared and "openai" not in declared else "openai"


def litellm_model(entry: RegistryEntryArg) -> str:  # pyright: ignore[reportExplicitAny]  # see RegistryEntryArg
    """Build the litellm model string: ``openai/deepseek-v4-flash`` etc."""
    require_api_entry(entry)
    route = entry.get("route", "")
    provider = entry.get("provider", "")
    model = entry.get("model", "")

    if route == "openrouter":
        # The vendor is already encoded in the slug (anthropic/claude-opus-5).
        return "openrouter/%s" % model
    if route == "egress_proxy":
        # The proxy speaks whatever wire the entry declares. An entry whose only declared
        # endpoint is the Anthropic Messages wire (a metered Messages boundary behind the
        # egress proxy) is an `anthropic/` deployment, so the router posts /v1/messages to it;
        # every other egress entry is OpenAI chat (the pre-`endpoints` default).
        return "%s/%s" % (egress_wire(entry), model)
    # route: direct — the wire format is the provider's own API.
    if provider == "anthropic":
        return "anthropic/%s" % model
    return "openai/%s" % model


def api_key_env(entry: RegistryEntryArg) -> str:  # pyright: ignore[reportExplicitAny]  # see RegistryEntryArg
    """Name of the environment variable holding this entry's credential."""
    require_api_entry(entry)
    route = entry.get("route", "")
    provider = entry.get("provider", "")

    if route == "openrouter":
        return "OPENROUTER_API_KEY"
    if route == "egress_proxy":
        # The egress proxy holds the real key and ignores this placeholder (R25).
        return EGRESS_PLACEHOLDER_ENV
    if provider == "anthropic":
        # Only reachable via route: direct. The proxy shim deliberately does NOT
        # resolve ANTHROPIC_API_KEY (config-I4456, model-router-policy R25) — so a
        # direct-route Anthropic entry will 401 until that ruling changes.
        return "ANTHROPIC_API_KEY"
    return EGRESS_PLACEHOLDER_ENV


def api_key_for(entry: RegistryEntryArg, style: str = "value", overrides: Optional[Dict[str, str]] = None) -> str:  # pyright: ignore[reportExplicitAny]  # see RegistryEntryArg
    """Render this entry's credential in the shape *style* asks for.

    ``overrides`` lets a caller supply a key it already holds (the in-process
    router is constructed with an OpenRouter key resolved from SSM) without
    reaching for the environment. It applies to ``value`` style only —
    a reference is a name, and substituting a secret for it would write the
    secret into the generated config file.
    """
    if style not in API_KEY_STYLES:
        raise ValueError("api key style must be one of %r, got %r" % (API_KEY_STYLES, style))
    name = api_key_env(entry)
    if style == "reference":
        return "os.environ/%s" % name
    if overrides and name in overrides and overrides[name]:
        return overrides[name]
    default = EGRESS_PLACEHOLDER_DEFAULT if name == EGRESS_PLACEHOLDER_ENV else ""
    return os.environ.get(name) or default


def extra_body(entry: RegistryEntryArg) -> Optional[RegistryMapping]:  # pyright: ignore[reportExplicitAny]  # see RegistryEntryArg
    """Extract ``params.reasoning``, ``thinking``, ``store`` and OpenRouter provider
    pinning into litellm's ``extra_body``, or None.

    The string ``"null"`` is treated as absent: it is what a YAML author writes
    meaning "no reasoning", and forwarding it verbatim sends the literal four
    characters upstream as a reasoning directive.

    ``openrouter_provider_pinning`` (config#4532) is honoured only for an
    entry whose upstream is actually OpenRouter — OpenRouter requests without
    a pinned provider reselect the upstream per request, which invalidates
    prefix caches. When set, the generated config injects
    ``extra_body.provider`` so every request to this entry targets the same
    (set of) upstream provider(s).

    An entry reaches OpenRouter one of two ways: ``route: openrouter``
    (direct, real key in-process), or ``route: egress_proxy`` with
    ``upstream_host: openrouter.ai`` (proxied — the R25/R26-conformant
    shape, alpha-engine-config-I6286). Both must honour pinning; neither is
    ``provider``, which names the underlying model vendor (e.g.
    ``anthropic``) and is a different field from the routing path.
    """
    result: RegistryMapping = {}
    params: RegistryMapping = entry.get("params") or {}
    reasoning = params.get("reasoning")
    if reasoning and reasoning != "null":
        result["reasoning"] = reasoning
    # `thinking` is a SEPARATE upstream control from `reasoning`, not a synonym,
    # and the difference decides whether a forced tool call is accepted at all.
    # Measured against api.deepseek.com through the egress proxy, 2026-08-21,
    # `deepseek-v4-flash` + forced `tool_choice`:
    #
    #   no thinking field            -> 400 Thinking mode does not support this tool_choice
    #   reasoning: {exclude: true}   -> 400 (identical)
    #   thinking: {type: disabled}   -> 200 with tool_calls
    #
    # `reasoning` asks the provider not to BILL or RETURN a reasoning trace;
    # `thinking` turns the mode off. Only the second one changes what the
    # request is allowed to contain. Until this passthrough existed the
    # registry could not express the one setting that works, which is why the
    # group's answer to a tool-calling consumer had to be a different vendor
    # (alpha-engine-config-I7897) rather than a different parameter
    # (alpha-engine-config-I7904).
    thinking = params.get("thinking")
    if thinking and thinking != "null":
        result["thinking"] = thinking
    # A caller may send a whole answer back, with the id of a reasoning item the provider did
    # not keep: a 404 unless the item also carries its encrypted content.
    if params.get("store") is False:
        result.update(store=False, include=["reasoning.encrypted_content"])
    targets_openrouter = (
        entry.get("route") == "openrouter"
        or entry.get("upstream_host") == "openrouter.ai"
    )
    if targets_openrouter:
        provider_pinning = entry.get("openrouter_provider_pinning")
        if provider_pinning and isinstance(provider_pinning, dict):
            result["provider"] = provider_pinning
    return result or None


def deployment_params(
    entry: RegistryMapping,
    *,
    api_key_style: str = "value",
    api_key_overrides: Optional[Dict[str, str]] = None,
) -> RegistryMapping:
    """The litellm params every consumer derives identically from one entry.

    Covers model string, credential, ``api_base`` and the multi-tenant egress
    proxy's ``X-Upstream-Host`` header, ``max_tokens`` and ``extra_body``.

    Deliberately NOT covered, because they are rendering choices rather than
    registry facts: ``rpm``/``tpm`` defaults and floors, and the per-deployment
    HTTP ``timeout``. Those belong to whichever surface is being emitted, and a
    consumer that needs the registry's own declared values reads them off
    *entry* (see :func:`declared_tpm`).
    """
    params: RegistryMapping = {
        "model": litellm_model(entry),
        "api_key": api_key_for(entry, style=api_key_style, overrides=api_key_overrides),
    }

    if entry.get("route") == "egress_proxy":
        api_base = entry.get("api_base")
        if api_base:
            params["api_base"] = api_base
        else:
            # Fail loud rather than emitting a deployment that cannot reach
            # anything: an egress_proxy entry without a base URL is a registry
            # defect the R2 validator is supposed to catch.
            logger.warning(
                "egress_proxy entry %r has no api_base — requests will fail without a base URL",
                entry.get("id", entry.get("model", "<unknown>")),
            )

    upstream_host = entry.get("upstream_host")
    if upstream_host:
        params.setdefault("extra_headers", {})["X-Upstream-Host"] = upstream_host

    entry_params: RegistryMapping = entry.get("params") or {}
    if "max_tokens" in entry_params:
        params["max_tokens"] = entry_params["max_tokens"]

    eb = extra_body(entry)
    if eb:
        params["extra_body"] = eb

    return params


def declared_tpm(entry: RegistryEntryArg, floor: int) -> Optional[int]:  # pyright: ignore[reportExplicitAny]  # see RegistryEntryArg
    """The entry's ``tpm``, raised to *floor*, or None when undeclared.

    ``tpm`` reads as a per-minute budget. Under ``routing_strategy:
    usage-based-routing`` it is not one — litellm applies it as a PER-REQUEST
    ADMISSION GATE (``lowest_tpm_rpm.py``: ``if item_tpm + input_tokens >
    _deployment_tpm: continue``). Any deployment whose tpm is smaller than a
    single prompt is skipped, the selector returns None, and the group raises
    ``RouterRateLimitError: No deployments available … cooldown_list=[]``.
    Nothing is cooling down and nothing recovers, because the next request is
    the same size (alpha-engine-config-I5846).

    Clamping rather than raising is deliberate: a hard failure aborts config
    generation, and the proxy shim's degraded path then serves the
    last-known-good config — which is precisely the config carrying the
    unroutable tpm. The loud surface for a bad value is CI, which blocks it
    before it can be generated; at runtime the safe move is to route.

    Undeclared stays undeclared. A default invented here encodes no real
    provider limit while silently capping usable context, which is how the
    whole ``ultra`` chain became unroutable against a 76k-token prompt.
    """
    tpm = entry.get("tpm")
    if tpm is None:
        return None
    if tpm < floor:
        logger.warning(
            "model %r declares tpm=%s, below the %s admissible floor — a single prompt "
            "larger than this makes the deployment permanently unroutable under "
            "usage-based-routing. Raising to the floor.",
            entry.get("id"), tpm, floor,
        )
        return floor
    return tpm
