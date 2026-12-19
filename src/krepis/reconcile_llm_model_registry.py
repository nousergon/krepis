"""Reconcile a model registry against upstream prices and context limits.

LiteLLM supplies metadata for direct and egress proxy routes. OpenRouter
supplies metadata for its own routes. A missing OpenRouter slug is a check
failure because it is absent from the provider catalogue. A missing LiteLLM
price card leaves the model unsourced.

Capability differences are advisory. A populated ``pricing_overrides``
reason preserves the corresponding declared registry value.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Optional, SupportsFloat, SupportsIndex, Union, cast

import yaml
from .model_registry import entry_transport

_LITELLM_URL = (
    "https://raw.githubusercontent.com/BerriAI/litellm/main/"
    "model_prices_and_context_window.json"
)
_OPENROUTER_URL = "https://openrouter.ai/api/v1/models"

_HTTP_TIMEOUT = 30

# Registry field -> how to read it out of each upstream payload shape.
# Prices are stored per 1M tokens; both upstreams report per-token.
_PRICE_FIELDS = (
    "cost_per_1m_input",
    "cost_per_1m_output",
    "cost_per_1m_cache_read",
)
_LIMIT_FIELDS = (
    "max_context_tokens",
    "max_output_tokens",
)
_RECONCILED_FIELDS = _PRICE_FIELDS + _LIMIT_FIELDS

# Context limits are published as integers. The small band only absorbs
# floating-point representation noise. Prices use a wider band for currency
# conversion fluctuations in upstream feeds.
_REL_TOL = 1e-9
_PRICE_REL_TOL = 0.05

# provider -> the prefixes to try in litellm's key space, in order.
# litellm keys are inconsistently prefixed (some bare, some provider/model),
# so we try qualified first then bare rather than guessing one convention.
_Document = Mapping[str, object]
_Catalogue = Mapping[str, _Document]
_Finding = dict[str, object]
_FloatInput = Union[str, SupportsFloat, SupportsIndex]

_LITELLM_PREFIXES = {
    "deepseek": ("deepseek/", ""),
    "xai": ("xai/", ""),
    "moonshot": ("moonshot/", ""),
    "zhipu": ("zhipu/", ""),
    "anthropic": ("anthropic/", ""),
    "gemini": ("gemini/", ""),
}


class ReconcileError(RuntimeError):
    """Fatal problem loading a source or the registry."""


class UnknownOpenRouterModel(ReconcileError):
    """A registry slug is absent from OpenRouter's catalogue.

    Distinct from "unsourced": OpenRouter publishes the complete set of
    models it can serve, so an absent slug is a DEAD entry that 404s when
    a fallback reaches it — not merely a model we lack a price for.
    """


# ── upstream loaders ─────────────────────────────────────────────────────


def _fetch_json(url: str) -> object:
    """GET *url* over HTTPS and decode JSON. Any failure is fatal.

    The scheme is enforced rather than assumed: ``urlopen`` will happily
    open ``file:`` and other schemes, so a URL reaching here from anywhere
    but the two module constants could read local disk and pass it off as
    upstream pricing. This function decides prices — the cheap guard is
    worth more than the assumption that callers behave.
    """
    if not url.startswith("https://"):
        raise ReconcileError(
            f"refusing to fetch {url!r}: only https:// sources are permitted"
        )
    try:
        with urllib.request.urlopen(url, timeout=_HTTP_TIMEOUT) as resp:  # noqa: S310 — scheme enforced above
            if resp.status != 200:
                raise ReconcileError(f"{url} returned HTTP {resp.status}")
            return json.loads(resp.read().decode("utf-8"))
    except ReconcileError:
        raise
    except Exception as exc:  # network, DNS, TLS, JSON — all fatal
        raise ReconcileError(f"could not load {url}: {exc}") from exc


def load_litellm_prices(offline: Optional[str] = None) -> _Catalogue:
    """Return the litellm price database keyed by litellm model name."""
    if offline:
        return cast(_Catalogue, json.loads(Path(offline).read_text()))
    return cast(_Catalogue, _fetch_json(_LITELLM_URL))


def load_openrouter_models(offline: Optional[str] = None) -> _Catalogue:
    """Return OpenRouter's model catalogue keyed by model id (slug)."""
    if offline:
        doc = cast(_Document, json.loads(Path(offline).read_text()))
    else:
        doc = cast(_Document, _fetch_json(_OPENROUTER_URL))
    return {
        cast(str, row["id"]): row
        for row in cast("list[_Document]", doc.get("data", []))
        if "id" in row
    }


# ── normalization ────────────────────────────────────────────────────────


def _per_1m(per_token: object) -> Optional[float]:
    """Convert an upstream per-token price to per-1M-tokens."""
    if per_token in (None, ""):
        return None
    try:
        return round(float(cast(_FloatInput, per_token)) * 1_000_000, 10)
    except (TypeError, ValueError):
        return None


def _norm_litellm(card: _Document) -> _Document:
    """Normalize a litellm price card into registry field names."""
    return {
        "cost_per_1m_input": _per_1m(card.get("input_cost_per_token")),
        "cost_per_1m_output": _per_1m(card.get("output_cost_per_token")),
        # litellm exposes the cache-hit rate under two spellings depending on
        # provider; cache_read_input_token_cost is the modern one.
        "cost_per_1m_cache_read": _per_1m(
            card.get("cache_read_input_token_cost")
            if card.get("cache_read_input_token_cost") is not None
            else card.get("input_cost_per_token_cache_hit")
        ),
        "max_context_tokens": card.get("max_input_tokens"),
        "max_output_tokens": card.get("max_output_tokens"),
        "_supports_prompt_caching": card.get("supports_prompt_caching"),
        "_supports_function_calling": card.get("supports_function_calling"),
        "_supports_response_schema": card.get("supports_response_schema"),
    }


def _norm_openrouter(model: _Document) -> _Document:
    """Normalize an OpenRouter catalogue entry into registry field names."""
    pricing = cast(_Document, model.get("pricing") or {})
    top = cast(_Document, model.get("top_provider") or {})
    return {
        "cost_per_1m_input": _per_1m(pricing.get("prompt")),
        "cost_per_1m_output": _per_1m(pricing.get("completion")),
        "cost_per_1m_cache_read": _per_1m(pricing.get("input_cache_read")),
        "max_context_tokens": model.get("context_length"),
        "max_output_tokens": top.get("max_completion_tokens"),
        "_supports_prompt_caching": None,  # OpenRouter does not report this
        "_supports_function_calling": None,
        "_supports_response_schema": None,
    }


# ── lookup ───────────────────────────────────────────────────────────────


def resolve_upstream(
    entry: _Document, litellm_db: _Catalogue, openrouter_db: _Catalogue
) -> tuple[Optional[str], Optional[str], Optional[_Document]]:
    """Resolve *entry* against the route-appropriate upstream source.

    Returns ``(source_name, matched_key, normalized_fields)``; all three are
    ``None`` when the model appears in no upstream source (legitimately
    possible — those stay manual and are reported as such).
    """
    route = entry.get("route", "")
    provider = cast(str, entry.get("provider", ""))
    model = cast(str, entry.get("model", ""))

    if route == "openrouter":
        hit = openrouter_db.get(model)
        if hit is not None:
            return "openrouter", model, _norm_openrouter(hit)
        # OpenRouter's /models response is a COMPLETE catalogue of what that
        # route can serve, not merely a price list. A registry slug absent
        # from it is not "unpriced" — it is a model OpenRouter cannot serve,
        # i.e. a dead entry that will 404 the moment a fallback reaches it.
        # Distinguish it from the litellm case below, where absence really
        # does just mean "not in that price database".
        raise UnknownOpenRouterModel(
            f"{entry.get('id', '?')!r}: model {model!r} is not in OpenRouter's "
            "catalogue — this entry can never be served. Check the slug "
            "against https://openrouter.ai/api/v1/models."
        )

    # direct / egress_proxy → what the provider charges us directly.
    for prefix in _LITELLM_PREFIXES.get(provider, ("",)):
        key = f"{prefix}{model}"
        card = litellm_db.get(key)
        if card is not None:
            return "litellm", key, _norm_litellm(card)
    return None, None, None


def _values_agree(ours: object, theirs: object, field: str = "") -> bool:
    """True when *ours* matches *theirs* within the tolerance for *field*.

    Prices get a band (FX-denominated upstreams drift); limits are exact.
    """
    if ours is None or theirs is None:
        return ours is None and theirs is None
    try:
        a, b = float(cast(_FloatInput, ours)), float(cast(_FloatInput, theirs))
    except (TypeError, ValueError):
        return ours == theirs
    if a == b:
        return True
    tol = _PRICE_REL_TOL if field in _PRICE_FIELDS else _REL_TOL
    scale = max(abs(a), abs(b))
    return abs(a - b) <= tol * scale


# ── reconciliation ───────────────────────────────────────────────────────


def reconcile(
    registry: _Document, litellm_db: _Catalogue, openrouter_db: _Catalogue
) -> tuple[list[_Finding], list[_Finding], list[_Finding], list[_Finding]]:
    """Compare every model entry against upstream.

    Returns ``(drifts, unsourced, advisories, dead)``.

    * ``drifts`` — a reconciled field disagrees with upstream and carries no
      justified override. Each is a defect.
    * ``unsourced`` — the model is in no upstream source; stays hand-maintained.
    * ``advisories`` — capability-boolean disagreements. Reported, never
      auto-applied (see module docstring).
    * ``dead`` — an ``openrouter``-route slug absent from OpenRouter's
      catalogue. Always a defect: the entry cannot be served.
    """
    drifts: list[_Finding] = []
    unsourced: list[_Finding] = []
    advisories: list[_Finding] = []
    dead: list[_Finding] = []

    for entry in cast("list[_Document]", registry.get("models", [])):
        if entry_transport(entry) != "api":
            continue  # Subscription execution has no API price card.
        mid = entry.get("id", "<no id>")
        if entry.get("status") == "deprecated":
            continue  # not reachable from any group; not worth pricing

        try:
            source, key, upstream = resolve_upstream(entry, litellm_db, openrouter_db)
        except UnknownOpenRouterModel as exc:
            dead.append(
                {"id": mid, "model": entry.get("model", ""), "detail": str(exc)}
            )
            continue
        if upstream is None:
            unsourced.append(
                {
                    "id": mid,
                    "model": entry.get("model", ""),
                    "route": entry.get("route", ""),
                }
            )
            continue

        overrides = cast(_Document, entry.get("pricing_overrides") or {})

        for field in _RECONCILED_FIELDS:
            ours = entry.get(field)
            theirs = upstream.get(field)
            if _values_agree(ours, theirs, field):
                continue
            if theirs is None:
                # Upstream does not publish this field (e.g. OpenRouter omits
                # cache-read for non-caching models). Ours standing alone is
                # not drift — there is nothing to disagree with.
                continue
            reason = overrides.get(field)
            if reason:
                continue  # justified pin — see module docstring
            drifts.append(
                {
                    "id": mid,
                    "field": field,
                    "ours": ours,
                    "theirs": theirs,
                    "source": source,
                    "key": key,
                    "unjustified_override": field in overrides,
                }
            )

        # Advisory: capability booleans we do NOT auto-apply.
        if upstream.get("_supports_prompt_caching") is not None:
            caps = cast(_Document, entry.get("capabilities") or {})
            ours_pc = bool(caps.get("prompt_caching", False)) or bool(
                caps.get("automatic_prefix_caching", False)
            )
            if bool(upstream["_supports_prompt_caching"]) != ours_pc:
                advisories.append(
                    {
                        "id": mid,
                        "field": "capabilities.(prompt_caching|automatic_prefix_caching)",
                        "ours": ours_pc,
                        "theirs": upstream["_supports_prompt_caching"],
                        "source": source,
                        "key": key,
                    }
                )

    return drifts, unsourced, advisories, dead


# ── --apply: surgical, comment-preserving edits ──────────────────────────
#
# The registry carries a load-bearing header comment block and per-entry
# notes. A yaml round-trip through safe_dump would destroy them, and
# ruamel is not a repo dependency. So --apply edits LINES: it replaces the
# scalar on an existing "field: value" line, or inserts a new line
# immediately before the entry's "status:" line (every entry has one) at
# matching indentation. It never reflows, reorders, or rewrites structure.


def _entry_line_span(lines: list[str], entry_id: str) -> Optional[tuple[int, int]]:
    """Return ``(start, end)`` line indices of the block for *entry_id*."""
    start = None
    for i, line in enumerate(lines):
        if re.match(rf"^- id:\s*{re.escape(entry_id)}\s*$", line):
            start = i
            break
    if start is None:
        return None
    for j in range(start + 1, len(lines)):
        if lines[j].startswith("- ") or (
            lines[j] and not lines[j][0].isspace() and not lines[j].startswith("-")
        ):
            return start, j
    return start, len(lines)


def _format_number(value: object, field: str = "") -> str:
    """Render *value* for *field*, keeping YAML types honest.

    Token limits render as ints; prices always render as floats — a price
    written as bare ``2`` parses back as an int and reads as a count, which
    is exactly the kind of ambiguity a money column should not have.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    if field in _LIMIT_FIELDS:
        return str(int(value))
    if isinstance(value, int):
        return f"{float(value):.1f}"
    # repr round-trips exactly and avoids scientific-notation surprises on
    # the sub-cent cache-read rates that matter most here.
    text = repr(float(value))
    if "e" in text or "E" in text:
        # Sub-1e-4 values repr as 1e-05; write them out longhand so the YAML
        # stays greppable and diff-readable.
        text = f"{float(value):.12f}".rstrip("0")
    return text


def apply_drifts(path: Path, drifts: list[_Finding]) -> int:
    text = path.read_text()
    lines = text.split("\n")
    applied = 0

    # Apply bottom-up per entry so inserts do not invalidate later spans.
    by_entry: dict[str, list[_Finding]] = {}
    for d in drifts:
        by_entry.setdefault(cast(str, d["id"]), []).append(d)

    spans: list[tuple[int, str, tuple[int, int]]] = []
    for entry_id in by_entry:
        span = _entry_line_span(lines, entry_id)
        if span is None:
            raise ReconcileError(
                f"--apply: could not locate the block for entry {entry_id!r} "
                "— refusing to guess. Fix the value by hand."
            )
        spans.append((span[0], entry_id, span))
    spans.sort(reverse=True)

    for _, entry_id, (start, end) in spans:
        # `end` is advanced on every insertion below: an inserted line shifts
        # the rest of the block down, and a stale `end` would push the
        # entry's `status:` anchor outside the search window (it did — the
        # anchor lookup failed on the third field of an entry).
        for d in by_entry[entry_id]:
            field, new_value = cast(str, d["field"]), d["theirs"]
            pattern = re.compile(rf"^(\s*){re.escape(field)}:\s*.*$")
            replaced = False
            for i in range(start, end):
                m = pattern.match(lines[i])
                if m:
                    lines[i] = (
                        f"{m.group(1)}{field}: {_format_number(new_value, field)}"
                    )
                    replaced = True
                    applied += 1
                    break
            if replaced:
                continue
            # Insert before the entry's "status:" line.
            for i in range(start, end):
                m = re.match(r"^(\s*)status:\s*", lines[i])
                if m:
                    lines.insert(
                        i, f"{m.group(1)}{field}: {_format_number(new_value, field)}"
                    )
                    applied += 1
                    end += 1
                    break
            else:
                raise ReconcileError(
                    f"--apply: entry {entry_id!r} has no 'status:' anchor to "
                    f"insert {field!r} before — refusing to guess."
                )

    path.write_text("\n".join(lines))
    return applied


# ── reporting ────────────────────────────────────────────────────────────


def _report(
    drifts: list[_Finding],
    unsourced: list[_Finding],
    advisories: list[_Finding],
    dead: list[_Finding],
) -> None:
    if dead:
        print(
            f"\n\u274c {len(dead)} DEAD entr(ies) "
            "\u2014 slug absent from OpenRouter's catalogue, will 404 when reached:"
        )
        for d in dead:
            print(f"   \u00b7 {d['id']:<34} model={d['model']!r}")

    if unsourced:
        print(
            f"\nℹ  {len(unsourced)} model(s) in no upstream source "
            "— these stay hand-maintained:"
        )
        for u in unsourced:
            print(f"   · {u['id']:<34} ({u['route']}/{u['model']})")

    if advisories:
        print(
            f"\n⚠  {len(advisories)} capability advisory "
            "(reported only — never auto-applied):"
        )
        for a in advisories:
            print(
                f"   · {a['id']:<34} {a['field']}: ours={a['ours']} "
                f"upstream={a['theirs']}  [{a['source']}:{a['key']}]"
            )

    if drifts:
        print(f"\n❌ {len(drifts)} price/limit drift(s) vs upstream:")
        for d in drifts:
            note = (
                "  (override present but unjustified)"
                if d["unjustified_override"]
                else ""
            )
            print(
                f"   · {d['id']:<34} {d['field']}: "
                f"ours={d['ours']} upstream={d['theirs']}  "
                f"[{d['source']}:{d['key']}]{note}"
            )
        print("\n   Run the reconciler with --apply to update those fields.")
        print(
            "   Or pin a value with a `pricing_overrides:` reason if ours is "
            "deliberately different."
        )
    else:
        print("\n✅ No price or context-limit drift vs upstream.")


# ── CLI ──────────────────────────────────────────────────────────────────


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description="Reconcile a model registry with upstream metadata."
    )
    ap.add_argument(
        "--registry", required=True, type=Path, help="model registry YAML path"
    )
    ap.add_argument("--check", action="store_true", help="exit 1 on drift (CI mode)")
    ap.add_argument(
        "--apply", action="store_true", help="rewrite drifted values in place"
    )
    ap.add_argument("--offline-litellm", help="path to a cached litellm price JSON")
    ap.add_argument(
        "--offline-openrouter", help="path to a cached OpenRouter /models JSON"
    )
    args = ap.parse_args(argv)

    if args.check and args.apply:
        print("--check and --apply are mutually exclusive", file=sys.stderr)
        sys.exit(2)

    path = cast(Path, args.registry)
    try:
        registry = cast(_Document, yaml.safe_load(path.read_text()))
    except Exception as exc:
        print(f"❌ could not load registry {path}: {exc}", file=sys.stderr)
        sys.exit(1)

    try:
        litellm_db = load_litellm_prices(cast(Optional[str], args.offline_litellm))
        openrouter_db = load_openrouter_models(
            cast(Optional[str], args.offline_openrouter)
        )
    except ReconcileError as exc:
        # Fail loud: a reconciler that silently skips its sources reports
        # "no drift" for the wrong reason, which is worse than not running.
        print(f"❌ {exc}", file=sys.stderr)
        sys.exit(1)

    print(
        f"Sources: litellm={len(litellm_db)} models, "
        f"openrouter={len(openrouter_db)} models"
    )

    drifts, unsourced, advisories, dead = reconcile(registry, litellm_db, openrouter_db)

    if args.apply:
        if dead:
            print(
                f"\n\u274c refusing to --apply: {len(dead)} dead entr(ies) "
                "must be fixed first (a corrected price on an unservable "
                "slug is a green check on a broken chain).",
                file=sys.stderr,
            )
            for d in dead:
                print(f"   \u00b7 {d['id']}: {d['detail']}", file=sys.stderr)
            sys.exit(1)
        if not drifts:
            print("\n✅ Nothing to apply — no drift.")
            return
        n = apply_drifts(path, drifts)
        print(f"\n✅ Applied {n} corrected value(s) to {path}.")
        print(
            "   Review the diff before committing — these are provider "
            "facts, but the diff is your last check on the lookup."
        )
        return

    _report(drifts, unsourced, advisories, dead)
    # A dead entry fails --check even with zero price drift: an unservable
    # fallback is a worse defect than a stale number.
    if args.check and (drifts or dead):
        sys.exit(1)


if __name__ == "__main__":
    main()
