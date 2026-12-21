"""Validate and audit a callsite registry.

Pass --registry, --model-registry, --necessity-baseline and --inputs. The
version-1 JSON or YAML input file has `schema_version: 1`, `model` and
`callsite` mappings. The callsite mapping requires primary_repository
(name), repository_roots (repo -> path), delegated_registries (repo ->
manifest path), grandfathered_ids (repo -> {callsite id: rationale}),
openrouter_exempt_repositories, extra_providers, custodial_hosts,
proxy_reachable_hosts and target_required_hosts (lists of names), and
compelled_enabled (boolean). Paths resolve relative to the input file.
Use empty maps or lists to expressly declare no entries.

The callsite registry remains the source of retired rows, policy rationales
and execution targets. Model identifiers and groups come from the model
registry. The necessity baseline is a separate version-1 YAML mapping with
generated_from (registry filename) and unrecorded_ids (list of IDs).
--drift checks file paths and emitted IDs, --presence reports undeclared
client use, and --write-necessity-baseline bootstraps an explicit baseline.
"""

from __future__ import annotations

import argparse
import ast
import datetime as _dt
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn, Optional, Union, cast

import yaml
from pydantic import BaseModel, ConfigDict, field_validator

from ._registry_check_inputs import (
    CheckResult, Findings, InputError, MembershipRegistryInput, ModelRow, Name, load_input,
    read_file, read_source, run_check, walk_files,
)
from ._registry_validation_inputs import CallsiteInputs, read_inputs
from .llm_trace import CAPTURE_FULL, CAPTURE_HASH_ONLY
from .model_registry import Registry, entry_transport

_Callsite = dict[str, object]

ANTHROPIC_CLIENT_NAMES = ("ChatAnthropic", "anthropic.Anthropic", "AsyncAnthropic")

OPENROUTER_CARVEOUT_REQUIRED_KEYS = frozenset({"reason", "tracking_issue", "reexam"})
ALLOWED_TRANSPORTS = frozenset(
    {
        "langchain",
        "openai_sdk",
        "claude_cli",
        "opencode_sdk",
        "krepis_llm",
        "anthropic_sdk",
        "none",
        # `krepis_router` is distinct from `krepis_llm` and the distinction is
        # load-bearing, not cosmetic: a krepis_llm call site holds a ModelSpec it
        # built itself, so its provider/model/endpoint are code facts recorded in
        # this row. A krepis_router call site declares a GROUP and an execution
        # context and receives all three from the registry, so pinning literals
        # here is what makes the row go stale (model-router-policy §2 layer 5).
        # Rows with this transport carry the group in `model` and `litellm` in
        "krepis_router",
        # The `cursor-agent` CLI harness. Named
        # rather than borrowing `openai_sdk` as "closest": no SDK is involved.
        "cursor_cli",
    }
)
ALLOWED_CONTEXT_MECHANISMS = frozenset(
    {
        "claude_code_auto",
        "shared_loader",
        "prompt_template",
        "hardcoded_inline",
        "none",
    }
)
class _CallsiteRowInput(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    id: Name
    repo: Name
    file: Name
    function: Name
    provider: Name
    model: Name
    transport: Name
    model_group: Name
    context_delivery: dict[str, object]
    status: Name


CONTEXT_DELIVERY_REQUIRED_KEYS = frozenset(
    {
        "mechanism",
        "source",
        "summary",
    }
)
CACHE_REQUIRED_KEYS = frozenset(
    {
        "bucket",
        "hit_rate_floor",
        "floor_status",
        "ttl",
        "why",
    }
)
ALLOWED_CACHE_BUCKETS = frozenset({1, 2, 3, "n/a"})
PREFIX_REPEATING_BUCKETS = frozenset({1, 2})
ALLOWED_FLOOR_STATUS = frozenset(
    {
        "measured",
        "pending_measurement",
        "not_applicable",
    }
)
ALLOWED_CACHE_TTL = frozenset({"5m", "1h", "harness", "n/a"})
ALLOWED_CALLSITE_STATUS = frozenset({"active", "retired", "pending"})
PIN_REQUIRED_COMPANIONS = ("pin_reason", "unpin_trigger")
ALLOWED_NECESSITY_STATUS = frozenset({"justified", "unresolved", "not_applicable"})
NECESSITY_JUSTIFIED_KEYS = (
    "capability",
    "alternatives_assessed",
    "evidence",
    "residual_scope",
    "authority",
    "io_contract",
    "quality_baseline",
    "owner",
    "reexam",
    "removal_condition",
)
_ISSUE_REF = re.compile(r"^[a-z0-9][a-z0-9-]*-I[1-9]\d*$")
TRACE_WRITING_CAPTURE = frozenset({CAPTURE_FULL, CAPTURE_HASH_ONLY})
ALLOWED_TRACE_CAPTURE = TRACE_WRITING_CAPTURE | {"off"}
TRACE_EMITTING_TRANSPORTS = frozenset({"krepis_llm", "krepis_router"})
ALLOWED_GROUNDED_OUTPUT = frozenset({"required", "not_factual"})
_CALLSITE_ID_SHAPE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")

SENTINEL_CALLSITE_IDS = frozenset({"unknown"})
_TEST_PATH_PARTS = frozenset({"tests", "test", "testing"})

DLP_MECHANISMS = {"egress_proxy", "pretooluse_hooks", "both", "none", "session_dlp"}
DLP_TIERS = {"voluntary", "compelled", "custodial"}
DLP_HOSTS = {
    "lambda",
    "gha",
    "ec2_spot",
    "ec2",
    "laptop",
    "cloud_run",
    "unknown",
    "n/a",
}

DLP_HOST_UNESTABLISHED = "unknown"


@dataclass(frozen=True)
class _ModelIndex:
    providers: frozenset[str]
    groups: frozenset[str]
    identifiers: frozenset[str]


class _RegistryIndexModel(ModelRow):
    provider: Optional[Name] = None
    model: Optional[Name] = None
    execution_transport: Optional[Name] = None

    @field_validator("execution_transport")
    @classmethod
    def validate_transport(cls, value: object) -> str:
        return entry_transport({"execution_transport": value})


class _NativeIndexModel(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    provider: Optional[Name] = None


class _NativeIndex(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    models: list[_NativeIndexModel]


class _ModelIndexInput(MembershipRegistryInput):
    models: list[_RegistryIndexModel]  # pyright: ignore[reportIncompatibleVariableOverride]
    native_registry: Optional[_NativeIndex] = None


def _model_index(path: Path, extra_providers: set[str]) -> _ModelIndex:
    document = load_input(path, _ModelIndexInput.model_validate)
    registry = Registry(path, document.model_dump(exclude_unset=True))
    providers = extra_providers | {"litellm", "none"}
    api_ids: set[str] = set()
    identifiers: set[str] = set()
    for model_id, row in registry.models.items():
        provider: object = row.get("provider")
        if isinstance(provider, str) and provider:
            providers.add(provider)
        if entry_transport(row) == "api":
            api_ids.add(model_id)
            identifiers.add(model_id)
            model: object = row.get("model")
            if isinstance(model, str) and model:
                identifiers.add(model)
    if document.native_registry is not None:
        providers.update(
            row.provider for row in document.native_registry.models if row.provider is not None
        )
    groups = {"none"} | {
        group
        for group, ids in registry.groups.items()
        if ids and api_ids.issuperset(ids)
    }
    return _ModelIndex(frozenset(providers), frozenset(groups), frozenset(identifiers))


def _fail(msg: str) -> NoReturn:
    print(
        f"❌ LLM_CALLSITE_REGISTRY.yaml validation failure:\n   {msg}", file=sys.stderr
    )
    raise Findings


def check_necessity_ratchet(
    callsites: Sequence[Mapping[str, object]],
    baseline: frozenset[str],
) -> list[str]:
    """Only grandfathered active rows may omit a necessity record."""
    unrecorded = {
        str(row["id"])
        for row in callsites
        if row.get("status", "active") == "active" and "inference_necessity" not in row
    }
    return [
        f"new active row {identifier} has no inference_necessity record; add one "
        "(justified, not_applicable with reason, or unresolved with a tracking_issue)"
        for identifier in sorted(unrecorded - baseline)
    ] + [
        f"baseline entry {identifier} is stale; delete it (the baseline only shrinks)"
        for identifier in sorted(baseline - unrecorded)
    ]


def _literal(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def emitted_callsite_ids(source: str) -> list[tuple[str, int]]:
    """Collect literal callsite IDs and their line numbers from Python syntax."""
    found: list[tuple[str, int]] = []

    def append(value: ast.expr | None, line: int) -> None:
        literal = _literal(value)
        if literal is not None:
            found.append((literal, line))

    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            for keyword in node.keywords:
                if keyword.arg == "callsite_id":
                    append(keyword.value, keyword.value.lineno)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            args = node.args
            positional = args.posonlyargs + args.args
            defaults = zip(
                positional[len(positional) - len(args.defaults) :], args.defaults
            )
            for arg, default in defaults:
                if arg.arg == "callsite_id":
                    append(default, default.lineno)
            for arg, default in zip(args.kwonlyargs, args.kw_defaults):
                if arg.arg == "callsite_id" and default is not None:
                    append(default, default.lineno)
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if _literal(key) == "callsite_id":
                    append(value, value.lineno)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(
                isinstance(target, ast.Name) and target.id.endswith("CALLSITE_ID")
                for target in targets
            ):
                append(node.value, node.lineno)
    return found


def _drift_fail(cid: str, file_path: str, detail: str) -> NoReturn:
    print(
        f"❌ DRIFT: {cid} — {detail} in {file_path}\n"
        f"   Run `python -m krepis.validate_llm_callsite_registry --drift` "
        f"to reproduce locally.",
        file=sys.stderr,
    )
    raise Findings


def _validate_entry(
    entry: _Callsite,
    index: int,
    seen_ids: set[str],
    models: _ModelIndex,
    policy: CallsiteInputs,
) -> None:
    # _CallsiteRowInput has already required these keys as non-empty strings
    # and context_delivery as a mapping.
    cid = cast(str, entry["id"])
    if not _CALLSITE_ID_SHAPE.match(cid):
        _fail(
            f"callsites[{index}].id {cid!r} is not lowercase kebab-case "
            "(^[a-z0-9]+(-[a-z0-9]+)*$). The id is the join key to the cost, "
            "trace and router-edge rows, which compare it byte for byte; one "
            "spelling is declared here"
        )
    if cid in seen_ids:
        _fail(f"duplicate id: {cid!r}")
    seen_ids.add(cid)

    repo = entry["repo"]
    provider = entry["provider"]
    if provider not in models.providers:
        _fail(f"{cid}: provider {provider!r} not in {sorted(models.providers)}")

    transport = entry["transport"]
    if transport not in ALLOWED_TRANSPORTS:
        _fail(f"{cid}: transport {transport!r} not in {sorted(ALLOWED_TRANSPORTS)}")

    model_group = entry["model_group"]
    if model_group not in models.groups:
        _fail(f"{cid}: model_group {model_group!r} not in {sorted(models.groups)}")

    ctx = entry["context_delivery"]
    ctx = cast(_Callsite, ctx)
    ctx_missing = CONTEXT_DELIVERY_REQUIRED_KEYS - ctx.keys()
    if ctx_missing:
        _fail(f"{cid}: context_delivery missing required keys: {sorted(ctx_missing)}")

    mechanism = ctx["mechanism"]
    if not isinstance(mechanism, str) or mechanism not in ALLOWED_CONTEXT_MECHANISMS:
        _fail(
            f"{cid}: context_delivery.mechanism {mechanism!r} not in "
            f"{sorted(ALLOWED_CONTEXT_MECHANISMS)}"
        )

    source = ctx["source"]
    if not isinstance(source, str) or not source:
        _fail(f"{cid}: context_delivery.source must be a non-empty string")

    summary = ctx["summary"]
    if not isinstance(summary, str) or not summary:
        _fail(f"{cid}: context_delivery.summary must be a non-empty string")

    status = entry["status"]
    if not isinstance(status, str) or status not in ALLOWED_CALLSITE_STATUS:
        _fail(f"{cid}: status {status!r} not in {sorted(ALLOWED_CALLSITE_STATUS)}")
    if status == "retired":
        reason = entry.get("retired_reason")
        if not isinstance(reason, str) or not reason.strip():
            _fail(
                f"{cid}: status=retired requires a non-empty retired_reason — "
                "a row marked dead without a stated reason is indistinguishable "
                "from one marked dead by mistake, and nobody can safely revive it"
            )
        if not entry.get("retired_date"):
            _fail(f"{cid}: status=retired requires retired_date")
    if status == "pending":
        reason = entry.get("pending_reason")
        if not isinstance(reason, str) or not reason.strip():
            _fail(
                f"{cid}: status=pending requires a non-empty pending_reason — "
                "what must hold before the first live call — or `pending` "
                "becomes a resting state nobody can flip"
            )

    pinned = entry.get("pinned_model")
    if pinned is not None:
        if not isinstance(pinned, str) or not pinned.strip():
            _fail(f"{cid}: pinned_model must be a non-empty string when present")
        for companion in PIN_REQUIRED_COMPANIONS:
            value = entry.get(companion)
            if not isinstance(value, str) or not value.strip():
                _fail(
                    f"{cid}: pinned_model requires a non-empty {companion}. "
                    "An unpin_trigger stops a pin taken "
                    "for a real reason from outliving it."
                )
        unpin_trigger = entry.get("unpin_trigger")
        try:
            unpin_date = _dt.date.fromisoformat(str(unpin_trigger).strip())
        except ValueError:
            unpin_date = None
        if unpin_date is not None and unpin_date < _dt.date.today():
            _fail(
                f"{cid}: unpin_trigger is a lapsed date ({unpin_date.isoformat()}) "
                "and pinned_model is still set — re-verify whether the pin is "
                "still justified and either unpin or restate unpin_trigger "
                "with a new date/condition"
            )
    else:
        stray = [c for c in PIN_REQUIRED_COMPANIONS if entry.get(c)]
        if stray:
            _fail(
                f"{cid}: {sorted(stray)} present without pinned_model — a "
                "pin rationale with no pin reads as though the call site is "
                "pinned when it is class-resolved"
            )

    if provider == "openrouter" and repo not in policy.openrouter_exempt_repositories:
        carveout = entry.get("openrouter_carveout")
        if not isinstance(carveout, dict):
            _fail(
                f"{cid}: provider is 'openrouter' and repo is not "
                f"{sorted(policy.openrouter_exempt_repositories)!r} — this requires an "
                "openrouter_carveout block (reason, tracking_issue, reexam). "
                "Record the rationale, tracking issue, and re-examination date."
            )
        carveout = cast(_Callsite, carveout)
        missing_carveout = OPENROUTER_CARVEOUT_REQUIRED_KEYS - carveout.keys()
        if missing_carveout:
            _fail(
                f"{cid}: openrouter_carveout missing required keys: "
                f"{sorted(missing_carveout)}"
            )
        if not _nonempty_str(carveout.get("reason")):
            _fail(f"{cid}: openrouter_carveout.reason must be a non-empty string")
        if not _nonempty_str(carveout.get("tracking_issue")):
            _fail(
                f"{cid}: openrouter_carveout.tracking_issue must be a non-empty string"
            )
        try:
            carveout_reexam = _dt.date.fromisoformat(str(carveout.get("reexam")))
        except ValueError:
            _fail(f"{cid}: openrouter_carveout.reexam must be YYYY-MM-DD")
        else:
            if carveout_reexam < _dt.date.today():
                _fail(
                    f"{cid}: openrouter_carveout.reexam was "
                    f"{carveout_reexam.isoformat()} and provider is still "
                    "'openrouter' — re-verify (migrate to litellm, or renew "
                    "the carve-out with a new reexam and a written reason "
                    "for why it is still legitimate) rather than letting the "
                    "date pass silently"
                )
    elif entry.get("openrouter_carveout") is not None:
        _fail(
            f"{cid}: openrouter_carveout present but provider is "
            f"{provider!r} (or repo is {sorted(policy.openrouter_exempt_repositories)!r}) — "
            "the carve-out only applies to a live provider:openrouter row "
            "outside the exempt repositories; remove it once the row no longer needs it "
            "rather than leaving a stale rationale behind"
        )

    if "cache" not in entry:
        _fail(
            f"{cid}: missing required 'cache' block — every call site declares "
            "its cache-economics bucket and, where the prefix repeats, a "
            "hit-rate floor"
        )
    cache = entry["cache"]
    if not isinstance(cache, dict):
        _fail(f"{cid}: cache must be a mapping, got {type(cache).__name__}")

    cache = cast(_Callsite, cache)
    cache_missing = CACHE_REQUIRED_KEYS - cache.keys()
    if cache_missing:
        _fail(f"{cid}: cache missing required keys: {sorted(cache_missing)}")

    bucket = cache["bucket"]
    if type(bucket) not in (str, int) or bucket not in ALLOWED_CACHE_BUCKETS:
        _fail(
            f"{cid}: cache.bucket {bucket!r} not in "
            f"{sorted(ALLOWED_CACHE_BUCKETS, key=str)}"
        )

    floor_status = cache["floor_status"]
    if not isinstance(floor_status, str) or floor_status not in ALLOWED_FLOOR_STATUS:
        _fail(
            f"{cid}: cache.floor_status {floor_status!r} not in "
            f"{sorted(ALLOWED_FLOOR_STATUS)}"
        )

    ttl = cache["ttl"]
    if not isinstance(ttl, str) or ttl not in ALLOWED_CACHE_TTL:
        _fail(f"{cid}: cache.ttl {ttl!r} not in {sorted(ALLOWED_CACHE_TTL)}")

    why = cache["why"]
    if not isinstance(why, str) or not why.strip():
        _fail(
            f"{cid}: cache.why must be a non-empty string — the bucket is a "
            "judgement about call SHAPE, and an unexplained one cannot be "
            "reviewed or re-derived later"
        )

    floor = cache["hit_rate_floor"]
    if status == "retired":
        if floor_status != "not_applicable":
            _fail(
                f"{cid}: status=retired requires cache.floor_status "
                f"'not_applicable', got {floor_status!r} — a dead call site "
                "cannot be measured"
            )
        if floor is not None:
            _fail(
                f"{cid}: status=retired must carry hit_rate_floor: null, got {floor!r}"
            )
    elif bucket in PREFIX_REPEATING_BUCKETS:
        if floor_status == "not_applicable":
            _fail(
                f"{cid}: cache.bucket={bucket} repeats its prefix, so "
                "floor_status may not be 'not_applicable' — use "
                "'pending_measurement' until a week of observed hit rate "
                "justifies a number, then 'measured'"
            )
        if floor_status == "measured" and not (
            isinstance(floor, (int, float))
            and not isinstance(floor, bool)
            and 0.0 < float(floor) <= 1.0
        ):
            _fail(
                f"{cid}: cache.floor_status='measured' requires a "
                f"hit_rate_floor in (0, 1], got {floor!r}"
            )
        if floor_status == "pending_measurement" and floor is not None:
            _fail(
                f"{cid}: cache.floor_status='pending_measurement' must carry "
                f"hit_rate_floor: null, got {floor!r} — a floor nobody has "
                "measured is an aspiration, and alarming on it would train "
                "the team to ignore the alarm"
            )
    else:
        if floor_status != "not_applicable":
            _fail(
                f"{cid}: cache.bucket={bucket!r} has no repeated prefix, so "
                f"floor_status must be 'not_applicable', got {floor_status!r}"
            )
        if floor is not None:
            _fail(
                f"{cid}: cache.bucket={bucket!r} must carry "
                f"hit_rate_floor: null, got {floor!r}"
            )

    _validate_dlp_coverage(cid, entry, policy)

    if "inference_necessity" in entry:
        _validate_inference_necessity(cid, entry["inference_necessity"])

    _validate_trace_capture(cid, entry)
    _validate_grounded_output(cid, entry)

    if "notes" in entry:
        notes = entry["notes"]
        if not isinstance(notes, str):
            _fail(f"{cid}: notes must be a string when present")


def _nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_inference_necessity(cid: str, nec: object) -> None:
    """Check the completeness of the optional inference necessity record."""
    if not isinstance(nec, dict):
        _fail(f"{cid}: inference_necessity must be a mapping, got {type(nec).__name__}")
    nec = cast(_Callsite, nec)
    status = nec.get("status")
    if not isinstance(status, str) or status not in ALLOWED_NECESSITY_STATUS:
        _fail(
            f"{cid}: inference_necessity.status {status!r} not in "
            f"{sorted(ALLOWED_NECESSITY_STATUS)}"
        )
    if status == "unresolved":
        issue = nec.get("tracking_issue")
        if not (isinstance(issue, str) and _ISSUE_REF.match(issue.strip())):
            _fail(
                f"{cid}: inference_necessity.status=unresolved requires a "
                f"tracking_issue of the form <repo>-I<N>, got {issue!r}. An "
                "unresolved record with no owner is the absence it replaces"
            )
        return
    if status == "not_applicable":
        if not _nonempty_str(nec.get("reason")):
            _fail(
                f"{cid}: inference_necessity.status=not_applicable requires a "
                "non-empty reason (no recurring automated inference: a non-LLM "
                "egress row or a human-initiated surface)"
            )
        return
    missing = [k for k in NECESSITY_JUSTIFIED_KEYS if k not in nec]
    if missing:
        _fail(f"{cid}: inference_necessity.status=justified is missing {missing}")
    for key in NECESSITY_JUSTIFIED_KEYS:
        if key in ("alternatives_assessed", "reexam"):
            continue
        if not _nonempty_str(nec.get(key)):
            _fail(f"{cid}: inference_necessity.{key} must be a non-empty string")
    alts = nec.get("alternatives_assessed")
    if not isinstance(alts, list) or not alts:
        _fail(
            f"{cid}: inference_necessity.alternatives_assessed must name at "
            "least one deterministic alternative. 'No alternative was "
            "considered' is the failure the record exists to expose"
        )
    for i, alt in enumerate(cast(list[object], alts)):
        if not (
            isinstance(alt, dict)
            and _nonempty_str(cast(_Callsite, alt).get("approach"))
            and _nonempty_str(cast(_Callsite, alt).get("inadequate_because"))
        ):
            _fail(
                f"{cid}: inference_necessity.alternatives_assessed[{i}] needs "
                "non-empty `approach` and `inadequate_because`"
            )
    try:
        reexam = _dt.date.fromisoformat(str(nec.get("reexam")).strip())
    except ValueError:
        _fail(f"{cid}: inference_necessity.reexam must be YYYY-MM-DD")
    if reexam < _dt.date.today():
        _fail(
            f"{cid}: inference_necessity.reexam lapsed on {reexam.isoformat()}. "
            "Re-examine whether a deterministic path can now replace this "
            "inference, then restate the record with a new date or remove "
            "the dependency"
        )


def necessity_counts(callsites: list[_Callsite]) -> dict[str, int]:
    """Count active rows by inference-necessity status; absent = ``unrecorded``."""
    counts = {"justified": 0, "unresolved": 0, "not_applicable": 0, "unrecorded": 0}
    for c in callsites:
        if c.get("status", "active") != "active":
            continue
        nec = c.get("inference_necessity")
        key = (
            cast(_Callsite, nec).get("status")
            if isinstance(nec, dict)
            else "unrecorded"
        )
        counts[key if isinstance(key, str) and key in counts else "unrecorded"] += 1
    return counts


def _validate_trace_capture(cid: str, entry: _Callsite) -> None:
    """Check trace capture levels, rationales, and transport support."""
    has_reason = "trace_capture_reason" in entry
    if "trace_capture" not in entry:
        if has_reason:
            _fail(
                f"{cid}: trace_capture_reason without trace_capture. The reason "
                "justifies a capture level below `full`; with no level it "
                "justifies nothing"
            )
        return
    level = entry["trace_capture"]
    if not isinstance(level, str) or level not in ALLOWED_TRACE_CAPTURE:
        _fail(
            f"{cid}: trace_capture {level!r} not in {sorted(ALLOWED_TRACE_CAPTURE)} "
            "(the values krepis.llm.LLMClient(trace_capture=) accepts)"
        )
    if level != "full" and not _nonempty_str(entry.get("trace_capture_reason")):
        _fail(
            f"{cid}: trace_capture={level!r} requires a non-empty "
            "trace_capture_reason. Anything below `full` is an exception to the "
            "record the policy requires, and an exception must be said"
        )
    if level == "full" and has_reason:
        _fail(
            f"{cid}: trace_capture=full carries a trace_capture_reason. Only a "
            "level below `full` is justified; a stale reason left on a `full` "
            "row reads as an exception that no longer exists"
        )
    if level in TRACE_WRITING_CAPTURE:
        transport = entry.get("transport")
        if transport not in TRACE_EMITTING_TRANSPORTS:
            _fail(
                f"{cid}: trace_capture={level!r} on transport {transport!r}. "
                "Only krepis.llm.LLMClient (transports "
                f"{sorted(TRACE_EMITTING_TRANSPORTS)}) writes llm_trace.v1, so "
                "this row would declare a trace nothing emits. Declare `off` "
                "with a reason until the call site moves onto A3"
            )


def _validate_grounded_output(cid: str, entry: _Callsite) -> None:
    """Check grounded-output declarations against trace availability."""
    has_reason = "grounded_output_reason" in entry
    if "grounded_output" not in entry:
        if has_reason:
            _fail(
                f"{cid}: grounded_output_reason without grounded_output. The "
                "reason explains `not_factual`; with no declaration it explains "
                "nothing"
            )
        return
    value = entry["grounded_output"]
    if not isinstance(value, str) or value not in ALLOWED_GROUNDED_OUTPUT:
        _fail(
            f"{cid}: grounded_output {value!r} not in {sorted(ALLOWED_GROUNDED_OUTPUT)}"
        )
    if value == "not_factual":
        if not _nonempty_str(entry.get("grounded_output_reason")):
            _fail(
                f"{cid}: grounded_output=not_factual requires a non-empty "
                "grounded_output_reason naming why the output states no facts "
                "drawn from injected sources"
            )
        return
    if has_reason:
        _fail(
            f"{cid}: grounded_output=required carries a grounded_output_reason. "
            "The reason belongs to `not_factual` only"
        )
    if entry.get("trace_capture") not in TRACE_WRITING_CAPTURE:
        _fail(
            f"{cid}: grounded_output=required needs trace_capture `full` or "
            f"`hash_only`, got {entry.get('trace_capture')!r}. Every citation is "
            "validated against the call's own trace record "
            "; a call site that "
            "writes no trace can never pass that validation"
        )


def declaration_counts(
    callsites: list[_Callsite], field: str, values: frozenset[str]
) -> dict[str, int]:
    """Count active rows by one optional declared field; absent = ``undeclared``."""
    counts = dict.fromkeys(sorted(values), 0)
    counts["undeclared"] = 0
    for c in callsites:
        if c.get("status", "active") != "active":
            continue
        val = c.get(field)
        counts[val if isinstance(val, str) and val in values else "undeclared"] += 1
    return counts


def _validate_dlp_coverage(cid: str, entry: _Callsite, policy: CallsiteInputs) -> None:
    """Check the declared DLP mechanism and its consumer policy requirements."""
    if "dlp_coverage" not in entry:
        _fail(
            f"{cid}: missing required `dlp_coverage` block. Every call site must "
            f"declare whether its outbound traffic is DLP-scanned "
            f". An undeclared call site is not "
            f"'uncovered' — it is invisible to the reconciler, which is worse."
        )

    dlp = entry["dlp_coverage"]
    if not isinstance(dlp, dict):
        _fail(f"{cid}: dlp_coverage must be a mapping")

    dlp = cast(_Callsite, dlp)
    mechanism = dlp.get("mechanism")
    if not isinstance(mechanism, str) or mechanism not in DLP_MECHANISMS:
        _fail(
            f"{cid}: dlp_coverage.mechanism must be one of "
            f"{sorted(DLP_MECHANISMS)}, got {mechanism!r}"
        )

    host = dlp.get("execution_host")
    if not isinstance(host, str) or host not in DLP_HOSTS:
        _fail(
            f"{cid}: dlp_coverage.execution_host must be one of "
            f"{sorted(DLP_HOSTS)}, got {host!r}"
        )

    retired = entry.get("status") == "retired"

    if host == DLP_HOST_UNESTABLISHED and not retired:
        establish_by = dlp.get("establish_by")
        if establish_by is None:
            _fail(
                f"{cid}: dlp_coverage.execution_host is 'unknown' and requires "
                f"`establish_by: YYYY-MM-DD` — the date this row must name a "
                f"real host. Without it 'unknown' is a resting state, and the "
                f"router degraded-mode drill counts the row as an uncovered "
                f"consumer class for as long as it sits there."
            )
        try:
            due = _dt.date.fromisoformat(str(establish_by))
        except ValueError:
            _fail(
                f"{cid}: dlp_coverage.establish_by must be YYYY-MM-DD, got "
                f"{establish_by!r}"
            )
        else:
            if due < _dt.date.today():
                _fail(
                    f"{cid}: dlp_coverage.establish_by was {due.isoformat()} and "
                    f"execution_host is still 'unknown'. Trace where this call "
                    f"site runs and name the host; do not extend the date "
                    f"without establishing something."
                )

    if mechanism in ("none", "session_dlp"):
        for forbidden in ("proxy_port", "upstream_host"):
            if dlp.get(forbidden) is not None:
                _fail(
                    f"{cid}: dlp_coverage.mechanism is {mechanism!r} but "
                    f"{forbidden} is set — that claims a scanning path which "
                    f"does not exist"
                )
    else:
        if not dlp.get("proxy_port"):
            _fail(
                f"{cid}: dlp_coverage.proxy_port is required unless mechanism is 'none'"
            )
        if not dlp.get("upstream_host"):
            _fail(
                f"{cid}: dlp_coverage.upstream_host is required unless mechanism is 'none'"
            )

        if host not in policy.proxy_reachable_hosts:
            _fail(
                f"{cid}: dlp_coverage.mechanism is {mechanism!r} but "
                f"execution_host is {host!r}, which cannot reach a host-local "
                f"proxy. Set mechanism: none, or "
                f"establish the host."
            )

    target = dlp.get("execution_target")
    if host in policy.target_required_hosts and not retired:
        if not isinstance(target, str) or not target:
            _fail(
                f"{cid}: dlp_coverage.execution_host is {host!r} and requires "
                "dlp_coverage.execution_target naming the concrete resource"
            )
    elif target is not None and not isinstance(target, str):
        _fail(f"{cid}: dlp_coverage.execution_target must be a string")

    tier = dlp.get("tier")
    if not retired:
        if not isinstance(tier, str) or tier not in DLP_TIERS:
            _fail(
                f"{cid}: dlp_coverage.tier must be one of {sorted(DLP_TIERS)}, "
                f"got {tier!r}"
            )
        if tier == "custodial" and host not in policy.custodial_hosts:
            _fail(
                f"{cid}: dlp_coverage.tier 'custodial' is verified only on "
                f"{sorted(policy.custodial_hosts)}; "
                f"execution_host {host!r} has no custody detector. Declare "
                f"'voluntary' with a reason until one lands."
            )
        if tier == "compelled" and not policy.compelled_enabled:
            _fail(f"{cid}: dlp_coverage.tier 'compelled' requires compelled_enabled")

    needs_reason = mechanism == "none" or (
        tier == "voluntary" and mechanism != "session_dlp"
    )
    if needs_reason:
        if not _nonempty_str(dlp.get("exempt_reason")):
            _fail(
                f"{cid}: dlp_coverage needs a non-empty `exempt_reason` when "
                f"mechanism is 'none' or tier is 'voluntary'"
            )
        if not retired:
            reexam = dlp.get("reexam")
            if reexam is None:
                _fail(f"{cid}: dlp_coverage.exempt_reason requires a `reexam` date")
            try:
                reexam_date = _dt.date.fromisoformat(str(reexam))
            except ValueError:
                _fail(f"{cid}: dlp_coverage.reexam must be YYYY-MM-DD, got {reexam!r}")
            else:
                if reexam_date < _dt.date.today():
                    _fail(
                        f"{cid}: dlp_coverage.reexam was "
                        f"{reexam_date.isoformat()} and this row still needs "
                        "the exemption (mechanism 'none' or tier "
                        "'voluntary') — re-measure the actual posture "
                        "(provider route in LLM_MODEL_REGISTRY.yaml + "
                        "whether execution_host can reach a host-local "
                        "proxy) and either upgrade mechanism with evidence "
                        "or restate exempt_reason with a new reexam date. "
                        "Do not renew the date without re-measuring."
                    )


class _VersionedInput(BaseModel):
    model_config = ConfigDict(strict=True)

    schema_version: int

    @field_validator("schema_version")
    @classmethod
    def validate_version(cls, version: int) -> int:
        if version != 1:
            raise ValueError("expected schema_version 1")
        return version


class _NecessityBaseline(_VersionedInput):
    model_config = ConfigDict(extra="forbid")

    generated_from: Name
    unrecorded_ids: list[Name]

    @field_validator("unrecorded_ids")
    @classmethod
    def validate_ids(cls, ids: list[str]) -> list[str]:
        if any(not _CALLSITE_ID_SHAPE.fullmatch(cid) for cid in ids):
            raise ValueError("unrecorded_ids must be a list of callsite ids")
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate unrecorded_ids")
        return ids


def load_necessity_baseline(path: Path, registry: Path) -> frozenset[str]:
    """Load the ratchet's shrink-only allowance."""
    baseline = load_input(path, _NecessityBaseline.model_validate)
    source = Path(baseline.generated_from).parts
    if registry.resolve().parts[-len(source):] != source:
        raise InputError(path, f"generated_from {baseline.generated_from!r} does not name {registry}")
    return frozenset(baseline.unrecorded_ids)


class _CallsiteDocument(_VersionedInput):
    model_config = ConfigDict(extra="allow")

    callsites: list[_CallsiteRowInput]


def _load_callsites(
    path: Path, models: _ModelIndex, policy: CallsiteInputs
) -> list[_Callsite]:
    document = load_input(path, _CallsiteDocument.model_validate)
    rows = [row.model_dump(exclude_unset=True) for row in document.callsites]
    seen: set[str] = set()
    for index, entry in enumerate(rows):
        _validate_entry(entry, index, seen, models, policy)
    return rows


def write_necessity_baseline(
    path: Path, destination: Path, models: _ModelIndex, policy: CallsiteInputs
) -> int:
    """Bootstrap a new allowance explicitly."""
    rows = _load_callsites(path, models, policy)
    ids = sorted(
        cast(str, row["id"])
        for row in rows
        if row["status"] == "active" and "inference_necessity" not in row
    )
    text = "# Shrink-only: delete an entry in the same PR that records the row.\n" + yaml.safe_dump(
        {"schema_version": 1, "generated_from": path.as_posix(), "unrecorded_ids": ids},
        sort_keys=False,
    )
    read_source(destination, lambda: destination.write_text(text, encoding="utf-8"))
    return len(rows)


def validate(
    path: Path, *, model_registry: Path, baseline_path: Path, policy: CallsiteInputs
) -> tuple[list[_Callsite], frozenset[str]]:
    """Validate the file and return its callsites and necessity baseline."""
    models = _model_index(model_registry, policy.extra_providers)
    callsites = _load_callsites(path, models, policy)
    for row in callsites:
        pinned = row.get("pinned_model")
        if pinned is not None and pinned not in models.identifiers:
            _fail(
                f"{row['id']}: pinned_model {pinned!r} is not in LLM_MODEL_REGISTRY.yaml"
            )
    baseline = load_necessity_baseline(baseline_path, path)
    errors = check_necessity_ratchet(callsites, baseline)
    if errors:
        _fail("\n   ".join(errors))
    return callsites, baseline


def _print_summary(
    callsites: list[_Callsite], baseline: frozenset[str], policy: CallsiteInputs
) -> None:
    nc = necessity_counts(callsites)
    active = sum(nc.values())
    print(
        f"inference_necessity (active rows): justified {nc['justified']} · "
        f"unresolved {nc['unresolved']} · not_applicable {nc['not_applicable']} · "
        f"unrecorded {nc['unrecorded']} of {active} · baseline {len(baseline)}"
    )
    for field, values in (
        ("trace_capture", ALLOWED_TRACE_CAPTURE),
        ("grounded_output", ALLOWED_GROUNDED_OUTPUT),
    ):
        dc = declaration_counts(callsites, field, values)
        print(
            f"{field} (active rows): "
            + " · ".join(f"{k} {n}" for k, n in dc.items())
            + f" of {sum(dc.values())}"
        )

    same_repo = sum(1 for c in callsites if c.get("repo") == policy.primary_repository)
    print(
        f"✅ LLM_CALLSITE_REGISTRY.yaml OK — {len(callsites)} callsite(s); "
        f"same-repo (drift-checkable): {same_repo}"
    )


def _source_files(entry: _Callsite) -> Optional[tuple[str, list[str]]]:
    """The repo and files a row declares, or None when it declares ``n/a``."""
    repo = cast(str, entry["repo"])
    file_path_str = cast(str, entry["file"])
    if file_path_str == "n/a" or repo == "n/a":
        return None
    return repo, [p.strip() for p in file_path_str.split(" + ")]


def _unreachable(callsites: list[_Callsite], roots: dict[str, Path]) -> tuple[str, ...]:
    """Rows a source audit must examine whose repo has no checkout root."""
    return tuple(
        f"{entry['id']} (repo {source[0]!r})"
        for entry in callsites
        if (source := _source_files(entry)) is not None and source[0] not in roots
    )


def _run_drift_check(
    callsites: list[_Callsite],
    roots: dict[str, Path],
) -> None:
    """Verify the ``file`` path exists for every row that declares one."""
    checked = 0
    for entry in callsites:
        source = _source_files(entry)
        if source is None:
            continue
        repo, paths = source
        root = roots[repo]
        cid = cast(str, entry["id"])
        file_path_str = cast(str, entry["file"])
        if entry.get("status") == "retired" and not any(
            (root / p).exists() for p in paths
        ):
            checked += 1
            print(f"  ✓ drift ok: {cid} (retired; {file_path_str} removed)")
            continue
        for p in paths:
            fp = root / p
            if not fp.exists():
                _drift_fail(cid, p, "source file not found")

        checked += 1
        print(f"  ✓ drift ok: {cid} ({file_path_str})")

    if checked == 0:
        print("  (no entries to drift-check)")
    else:
        print(f"✅ All {checked} drift check(s) passed.")


def _is_test_path(rel: Path) -> bool:
    name = rel.name
    return (
        bool(_TEST_PATH_PARTS & set(rel.parts[:-1]))
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    )


def _source_paths(root: Path, patterns: tuple[str, ...]) -> list[Path]:
    """List tracked source files, or walk an exported checkout."""
    try:
        result = subprocess.run(
            [
                shutil.which("git") or "git",
                "-C",
                str(root),
                "ls-files",
                "-z",
                "--",
                *patterns,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        result = None
    if result is not None and result.returncode == 0:
        return [Path(name) for name in result.stdout.split("\0") if name]
    return sorted(
        path.relative_to(root)
        for path in walk_files(root)
        if any(path.match(pattern) for pattern in patterns)
    )


def _python_sources(root: Path) -> list[Path]:
    return [path for path in _source_paths(root, ("*.py",)) if not _is_test_path(path)]


class _DelegatedRow(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    id: Name


class _DelegatedRegistry(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    callsites: Union[dict[Name, dict[str, object]], list[_DelegatedRow]]


def _delegated_ids(path: Path) -> set[str]:
    rows = load_input(path, _DelegatedRegistry.model_validate).callsites
    return set(rows) if isinstance(rows, dict) else {row.id for row in rows}


def _run_emitted_id_check(
    callsites: list[_Callsite],
    roots: dict[str, Path],
    delegated_paths: dict[str, Path],
    grandfathered: dict[str, dict[str, str]],
) -> None:
    registered = {cast(str, row["id"]) for row in callsites}
    unregistered: list[str] = []
    stale: list[str] = []
    scanned = 0
    for repo in sorted(roots):
        root = roots[repo]
        delegated: set[str] = (
            _delegated_ids(delegated_paths[repo]) if repo in delegated_paths else set()
        )
        allowances = grandfathered.get(repo, {})
        emitted: set[str] = set()
        for rel in _python_sources(root):
            source = root / rel
            try:
                pairs = emitted_callsite_ids(read_file(source))
            except SyntaxError as exc:
                raise InputError(source, exc) from exc
            for cid, line in pairs:
                emitted.add(cid)
                if (
                    cid in registered
                    or cid in delegated
                    or cid in SENTINEL_CALLSITE_IDS
                ):
                    continue
                if cid in allowances:
                    print(
                        f"  ⏳ emitted-id grandfathered: {repo}/{rel}:{line} {cid!r} "
                        f"({allowances[cid]})"
                    )
                    continue
                hint = ""
                kebab = cid.replace("_", "-").replace(".", "-").lower()
                if kebab != cid and kebab in registered:
                    hint = f" — the row is spelled {kebab!r}"
                unregistered.append(f"{repo}/{rel}:{line} emits {cid!r}{hint}")
        scanned += 1
        for g_id, issue in sorted(allowances.items()):
            if g_id not in emitted:
                stale.append(
                    f"{repo} no longer emits {g_id!r}: delete its "
                    f"grandfathered_ids entry ({issue})"
                )

    if unregistered or stale:
        for line in unregistered:
            print(f"  ❌ emitted-id unregistered: {line}", file=sys.stderr)
        for line in stale:
            print(f"  ❌ emitted-id grandfather stale: {line}", file=sys.stderr)
        _fail(
            f"emitted-id check: {len(unregistered)} literal callsite id(s) with no "
            f"registry row, {len(stale)} stale grandfather entr(ies). Spend and "
            "traces under an unregistered id join to nothing. Add the row, correct the "
            "emitter's spelling, or delete the stale entry"
        )
    print(f"✅ Emitted-id check passed across {scanned} reachable repo(s).")


def _run_presence_check(
    callsites: list[_Callsite],
    roots: dict[str, Path],
) -> None:
    """Coarse grep sweep for known LLM client patterns.

    For every matching source line found in-tracked files, check whether at
    least one registry row's ``file`` field is a substring of the absolute
    file path.  Report misses but do NOT fail CI — the presence check is
    advisory (it will have false positives from comments, test fixtures,
    etc.).
    """
    PY_PATTERNS = [
        *(f"{name}(" for name in ANTHROPIC_CLIENT_NAMES),
        "ChatOpenAI(",
        "OpenAI(",
        "krepis.LLMClient",
    ]
    TS_PATTERNS = [
        "new Anthropic(",
        "new OpenAI(",
    ]

    registry_by_repo: dict[str, list[tuple[str, list[str]]]] = {}
    for entry in callsites:
        source = _source_files(entry)
        if source is not None:
            registry_by_repo.setdefault(source[0], []).append((cast(str, entry["id"]), source[1]))

    misses: list[tuple[str, str, str]] = []  # (repo, rel_path, pattern)

    for repo, _rows in sorted(registry_by_repo.items()):
        root = roots[repo]
        candidates = _source_paths(root, ("*.py", "*.ts", "*.tsx", "*.js", "*.mjs"))

        all_patterns = PY_PATTERNS.copy()
        all_patterns.extend(TS_PATTERNS)
        for candidate in candidates:
            fp = root / candidate
            text = read_file(fp)
            rel = str(candidate)
            ext = fp.suffix
            for pattern in all_patterns:
                if pattern in TS_PATTERNS and ext not in (".ts", ".tsx", ".js", ".mjs"):
                    continue
                if pattern in PY_PATTERNS and ext != ".py":
                    continue
                if pattern.lower() not in text.lower():
                    continue
                covered = False
                for _cid, parts in registry_by_repo.get(repo, []):
                    for part in parts:
                        if part in rel:
                            covered = True
                            break
                    if covered:
                        break
                if not covered:
                    misses.append((repo, rel, pattern))

    if misses:
        for repo, rel, pattern in misses:
            print(
                f"  ⚠  presence miss: {repo}/{rel} "
                f"(pattern {pattern!r} — no registry row)"
            )
        print(
            f"⚠  {len(misses)} unregistered LLM call-site(s) found.  "
            "The presence check is advisory (false positives are expected); "
            "exiting 0."
        )
    else:
        print("✅ No unregistered LLM call sites detected.")


def _source_roots(
    inputs: Path, policy: CallsiteInputs, *, audits: bool
) -> tuple[dict[str, Path], dict[str, Path]]:
    roots = {
        repo: (inputs.parent / root).resolve()
        for repo, root in policy.repository_roots.items()
    }
    delegated = {
        repo: (inputs.parent / manifest).resolve()
        for repo, manifest in policy.delegated_registries.items()
    }
    if audits and policy.primary_repository not in roots:
        raise InputError(
            inputs,
            f"repository_roots must name the primary repository {policy.primary_repository!r} for source audits",
        )
    for repo, root in roots.items():
        if not root.is_dir():
            raise InputError(root, f"repository_roots.{repo} is not a directory")
    for repo, manifest in delegated.items():
        if repo not in roots or not manifest.is_file():
            raise InputError(
                manifest, f"delegated_registries.{repo} requires an existing manifest and checkout"
            )
    return roots, delegated


def check(
    path: Path,
    *,
    model_registry: Path,
    baseline_path: Path,
    inputs: Path,
    drift: bool = False,
    presence: bool = False,
) -> CheckResult:
    """Validate every callsite row, then audit the sources of the rows that name files."""
    policy = read_inputs(inputs, "callsite", CallsiteInputs)
    roots, delegated = _source_roots(inputs, policy, audits=drift or presence)
    callsites, baseline = validate(
        path, model_registry=model_registry, baseline_path=baseline_path, policy=policy
    )
    unexamined = _unreachable(callsites, roots) if drift or presence else ()

    def report() -> None:
        _print_summary(callsites, baseline, policy)
        if drift:
            print("Running drift checks...")
            _run_drift_check(callsites, roots)
            print("Running emitted-id check...")
            _run_emitted_id_check(callsites, roots, delegated, policy.grandfathered_ids)
        if presence:
            print("Running presence check...")
            _run_presence_check(callsites, roots)

    return CheckResult(
        path, "callsite rows", len(callsites), len(callsites) - len(unexamined), 0,
        report, unexamined,
    )


def _write_baseline(path: Path, model_registry: Path, destination: Path, inputs: Path) -> CheckResult:
    policy = read_inputs(inputs, "callsite", CallsiteInputs)
    rows = write_necessity_baseline(
        path, destination, _model_index(model_registry, policy.extra_providers), policy
    )
    return CheckResult(path, "callsite rows", rows, rows, 0, lambda: None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a callsite registry.")
    parser.add_argument("--registry", "--path", type=Path, required=True)
    parser.add_argument("--model-registry", type=Path, required=True)
    parser.add_argument("--necessity-baseline", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--drift", action="store_true")
    parser.add_argument("--presence", action="store_true")
    parser.add_argument("--write-necessity-baseline", action="store_true")
    args = parser.parse_args(argv)
    path = cast(Path, args.registry)
    model_path = cast(Path, args.model_registry)
    baseline_path = cast(Path, args.necessity_baseline)
    inputs = cast(Path, args.inputs)
    if args.write_necessity_baseline:
        return run_check(lambda: _write_baseline(path, model_path, baseline_path, inputs))
    return run_check(
        lambda: check(
            path,
            model_registry=model_path,
            baseline_path=baseline_path,
            inputs=inputs,
            drift=bool(args.drift),
            presence=bool(args.presence),
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
