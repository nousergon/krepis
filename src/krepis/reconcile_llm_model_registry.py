"""Reconcile a model registry against upstream prices and context limits.

LiteLLM supplies metadata for direct and egress proxy routes. OpenRouter
supplies metadata for its own routes. A missing OpenRouter slug is a check
failure because it is absent from the provider catalogue. A missing LiteLLM
price card leaves the model unsourced.

Capability differences are advisory. A populated ``pricing_overrides``
reason preserves the corresponding declared registry value.
"""

import argparse
import sys
from collections.abc import MutableMapping
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional, cast

from pydantic import BaseModel, ConfigDict, StrictBool, StrictFloat, StrictInt, StrictStr, model_validator

from ._registry_check_inputs import InputError, ModelRegistryInput, ModelRow, Name, load_input, model_document, read_file
from .model_registry import LITELLM_PRICE_FIELDS, entry_transport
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
    registry_field: canonical for registry_field, canonical, _ in LITELLM_PRICE_FIELDS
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


class _CachingCapabilities(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    prompt_caching: Optional[StrictBool] = None
    automatic_prefix_caching: Optional[StrictBool] = None


class _ReconciliationRow(ModelRow):
    model_config = ConfigDict(extra="allow", strict=True)

    route: Optional[StrictStr] = None
    provider: Optional[Name] = None
    model: Optional[Name] = None
    execution_transport: Optional[StrictStr] = None
    pricing_overrides: Optional[dict[str, StrictStr]] = None
    capabilities: Optional[_CachingCapabilities] = None
    cost_per_1m_input: Optional[StrictFloat] = None
    cost_per_1m_output: Optional[StrictFloat] = None
    cost_per_1m_cache_read: Optional[StrictFloat] = None
    max_context_tokens: Optional[StrictInt] = None
    max_output_tokens: Optional[StrictInt] = None


    @model_validator(mode="after")
    def require_upstream_identity(self) -> "_ReconciliationRow":
        transport = entry_transport(self.model_dump(exclude_unset=True))
        if transport == "api" and self.status != "deprecated":
            if not (self.provider and self.model):
                raise ValueError("API rows require provider and model")
            if self.route not in {"direct", "egress_proxy", "openrouter"}:
                raise ValueError("API rows require a recognized route")
        return self


class _ReconciliationInput(ModelRegistryInput):
    models: list[_ReconciliationRow]  # pyright: ignore[reportIncompatibleVariableOverride]


def _reconciliation_document(value: object) -> Document:
    _ReconciliationInput.model_validate(value)
    return model_document(value)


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


def apply_drifts(path: Path, drifts: list[_Finding]) -> int:
    """Update registry scalars while retaining the YAML document's comments."""
    try:
        from ruamel.yaml import YAML
        from ruamel.yaml.comments import CommentedMap
        from ruamel.yaml.util import load_yaml_guess_indent  # pyright: ignore[reportUnknownVariableType]
    except ImportError as exc:
        raise ReconcileError("--apply requires krepis[registry]") from exc

    codec = YAML(typ="rt")
    codec.preserve_quotes = True
    codec.width = 4096

    path = path.resolve()
    # ruamel uses untyped round-trip containers.
    document, sequence, offset = cast(
        "tuple[object, int | None, int | None]",
        load_yaml_guess_indent(read_file(path), yaml=codec),
    )
    codec.indent(
        mapping=sequence - offset if sequence is not None and offset is not None else sequence,
        sequence=sequence,
        offset=offset,
    )
    registry = cast("dict[str, list[CommentedMap]]", document)

    entries: dict[object, CommentedMap] = {}
    duplicate_ids: set[object] = set()
    for entry in registry.get("models", []):
        entry_id = cast("MutableMapping[str, object]", entry).get("id")
        if entry_id in entries:
            duplicate_ids.add(entry_id)
        entries[entry_id] = entry

    for drift in drifts:
        entry_id, field = drift["id"], cast(str, drift["field"])
        if entry_id not in entries or entry_id in duplicate_ids:
            raise ReconcileError(f"--apply: could not locate a unique entry for {entry_id!r}")
        entry = entries[entry_id]
        upstream = cast("int | float", drift["theirs"])
        if field in _LIMIT_FIELDS:
            value: object = int(upstream)
        else:
            # Retain full precision while displaying small prices in decimal form.
            decimal = format(Decimal(str(float(upstream))), "f")
            value = codec.load(decimal if "." in decimal else decimal + ".0")  # pyright: ignore[reportUnknownMemberType]
        if field in entry:
            entry[field] = value
        elif "status" in entry:
            keys = list(cast("MutableMapping[str, object]", entry))
            entry.insert(keys.index("status"), field, value)  # pyright: ignore[reportUnknownMemberType]
        else:
            raise ReconcileError(f"--apply: entry {entry_id!r} has no 'status:' anchor")

    mode = path.stat().st_mode
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as temporary:
        temp_path = Path(temporary.name)
        try:
            codec.dump(registry, temporary)  # pyright: ignore[reportUnknownMemberType]
            temporary.close()
            temp_path.chmod(mode)
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)
    return len(drifts)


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
        print("\n   Fix with:  python3 scripts/reconcile_llm_model_registry.py --apply")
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
    ap.add_argument("--check", action="store_true", help="report drift without writing (default)")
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
        registry = load_input(path, _reconciliation_document)
        litellm_db = load_litellm_prices(cast(Optional[str], args.offline_litellm))
        openrouter_db = load_openrouter_models(
            cast(Optional[str], args.offline_openrouter)
        )
    except InputError as exc:
        sys.exit(exc.report())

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
        try:
            n = apply_drifts(path, drifts)
        except (ReconcileError, OSError, ValueError) as exc:
            sys.exit(InputError(path, exc).report())
        print(f"\n✅ Applied {n} corrected value(s) to {path}.")
        print(
            "   Review the diff before committing — these are provider "
            "facts, but the diff is your last check on the lookup."
        )
        return

    _report(drifts, unsourced, advisories, dead)
    if drifts or dead:
        sys.exit(1)


if __name__ == "__main__":
    main()
