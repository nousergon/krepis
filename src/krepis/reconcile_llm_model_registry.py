"""Reconcile a model registry against upstream prices and context limits.

LiteLLM supplies metadata for direct and egress proxy routes. OpenRouter
supplies metadata for its own routes. A missing OpenRouter slug is a check
failure because it is absent from the provider catalogue. A missing LiteLLM
price card leaves the model unsourced.

Capability differences are advisory. A populated ``pricing_overrides``
reason preserves the corresponding declared registry value. The CLI reports
only; it never rewrites the registry. Exit status follows
:mod:`krepis._registry_check_inputs`.
"""

import argparse
from pathlib import Path
from typing import NamedTuple, Optional, cast

from pydantic import BaseModel, ConfigDict, StrictBool, StrictFloat, StrictInt, StrictStr, model_validator

from ._registry_check_inputs import CheckResult, ModelRegistryInput, ModelRow, Name, load_input, model_document, run_check
from .model_registry import LITELLM_PRICE_FIELDS, entry_transport
from .pricing._reconciler import (
    Catalogue,
    Document,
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
        if in_scope(self.model_dump(exclude_unset=True)):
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


class Reconciliation(NamedTuple):
    drifts: list[_Finding]
    unsourced: list[_Finding]
    advisories: list[_Finding]
    dead: list[_Finding]
    compared: list[object]


def in_scope(entry: Document) -> bool:
    """API rows that a group can reach carry an upstream price card."""
    return entry_transport(entry) == "api" and entry.get("status") != "deprecated"


def reconcile(
    registry: Document, litellm_db: Catalogue, openrouter_db: Catalogue
) -> Reconciliation:
    """Compare every in-scope model entry against upstream.

    Returns ``(drifts, unsourced, advisories, dead, compared)``.

    * ``drifts`` — a reconciled field disagrees with upstream and carries no
      justified override. Each is a defect.
    * ``unsourced`` — the model is in no upstream source; stays hand-maintained.
    * ``advisories`` — capability-boolean disagreements. Reported, never
      auto-applied (see module docstring).
    * ``dead`` — an ``openrouter``-route slug absent from OpenRouter's
      catalogue. Always a defect: the entry cannot be served.
    * ``compared`` — ids of entries compared field by field with upstream.

    Every in-scope entry lands in exactly one of ``dead``, ``unsourced`` and
    ``compared``.
    """
    drifts: list[_Finding] = []
    unsourced: list[_Finding] = []
    advisories: list[_Finding] = []
    dead: list[_Finding] = []
    compared: list[object] = []

    for entry in cast("list[Document]", registry.get("models", [])):
        if not in_scope(entry):
            continue
        mid = entry.get("id", "<no id>")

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

        compared.append(mid)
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

    return Reconciliation(drifts, unsourced, advisories, dead, compared)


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
        print(
            "\n   Correct the registry value, or pin it with a "
            "`pricing_overrides:` reason if ours is deliberately different."
        )
    else:
        print("\n✅ No price or context-limit drift vs upstream.")


# ── CLI ──────────────────────────────────────────────────────────────────


def check(
    path: Path, offline_litellm: Optional[str], offline_openrouter: Optional[str]
) -> CheckResult:
    """Reconcile every in-scope registry row with its upstream catalogue."""
    registry = load_input(path, _reconciliation_document)
    litellm_db = load_litellm_prices(offline_litellm)
    openrouter_db = load_openrouter_models(offline_openrouter)
    result = reconcile(registry, litellm_db, openrouter_db)
    given = sum(1 for entry in cast("list[Document]", registry["models"]) if in_scope(entry))

    def report() -> None:
        print(
            f"Sources: litellm={len(litellm_db)} models, "
            f"openrouter={len(openrouter_db)} models"
        )
        _report(result.drifts, result.unsourced, result.advisories, result.dead)

    return CheckResult(
        path,
        "API model rows",
        given,
        len(result.dead) + len(result.unsourced) + len(result.compared),
        len(result.drifts) + len(result.dead),
        report=report,
    )


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Report model registry drift from upstream metadata."
    )
    ap.add_argument(
        "--registry", required=True, type=Path, help="model registry YAML path"
    )
    ap.add_argument("--offline-litellm", help="path to a cached litellm price JSON")
    ap.add_argument(
        "--offline-openrouter", help="path to a cached OpenRouter /models JSON"
    )
    args = ap.parse_args(argv)
    return run_check(
        lambda: check(
            cast(Path, args.registry),
            cast(Optional[str], args.offline_litellm),
            cast(Optional[str], args.offline_openrouter),
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
