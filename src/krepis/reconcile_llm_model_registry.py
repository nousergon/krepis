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
import re
import sys
from pathlib import Path
from typing import Optional, cast

import yaml
from .model_registry import entry_transport

from .pricing._reconciler import (
    Catalogue,
    Document,
    ReconcileError,
    UnknownOpenRouterModel,
    load_litellm_prices,
    load_openrouter_models,
    upstream_for,
    values_agree,
)

_PRICE_FIELD_MAP = {
    "cost_per_1m_input": "input_per_1m",
    "cost_per_1m_output": "output_per_1m",
    "cost_per_1m_cache_read": "cache_read_per_1m",
}
_PRICE_FIELDS = tuple(_PRICE_FIELD_MAP)
_LIMIT_FIELDS = (
    "max_context_tokens",
    "max_output_tokens",
)
_RECONCILED_FIELDS = _PRICE_FIELDS + _LIMIT_FIELDS

# Registry checks allow for currency conversion fluctuations in upstream feeds.
_PRICE_REL_TOL = 0.05
_Finding = dict[str, object]


def resolve_upstream(
    entry: Document, litellm_db: Catalogue, openrouter_db: Catalogue
) -> tuple[Optional[str], Optional[str], Optional[Document]]:
    """Resolve *entry* against the route-appropriate upstream source.

    Returns ``(source_name, matched_key, normalized_fields)``; all three are
    ``None`` when the model appears in no upstream source (legitimately
    possible — those stay manual and are reported as such).
    """
    route = cast(str, entry.get("route", ""))
    provider = cast(str, entry.get("provider", ""))
    model = cast(str, entry.get("model", ""))
    try:
        source, key, upstream = upstream_for(
            provider, model, route, litellm_db, openrouter_db
        )
    except UnknownOpenRouterModel as exc:
        raise UnknownOpenRouterModel(f"{entry.get('id', '?')!r}: {exc}") from exc
    if upstream is None:
        return source, key, None

    registry_fields = {
        field: upstream.get(_PRICE_FIELD_MAP.get(field, field))
        for field in _RECONCILED_FIELDS
    }
    card: Document = litellm_db[cast(str, key)] if source == "litellm" else {}
    for capability in (
        "supports_prompt_caching",
        "supports_function_calling",
        "supports_response_schema",
    ):
        registry_fields[f"_{capability}"] = card.get(capability)
    return source, key, registry_fields


# ── reconciliation ───────────────────────────────────────────────────────


def reconcile(
    registry: Document, litellm_db: Catalogue, openrouter_db: Catalogue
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

    for entry in cast("list[Document]", registry.get("models", [])):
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

        overrides = cast(Document, entry.get("pricing_overrides") or {})

        for field in _RECONCILED_FIELDS:
            ours = entry.get(field)
            theirs = upstream.get(field)
            if values_agree(
                ours,
                theirs,
                price_field=field in _PRICE_FIELDS,
                price_relative_tolerance=_PRICE_REL_TOL,
            ):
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
            caps = cast(Document, entry.get("capabilities") or {})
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
        registry = cast(Document, yaml.safe_load(path.read_text()))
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
