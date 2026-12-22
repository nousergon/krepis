"""Reconcile a model registry against upstream prices and context limits.

LiteLLM supplies metadata for direct and egress proxy routes, OpenRouter for
its own. Every price and limit a row declares is one owed item, and it is
compared or the run is unmeasured: for a declared value, a renamed upstream
field, an empty card or a model absent from LiteLLM is never a pass. A value the
row does not declare is owed only while the upstream card publishes it.
A row's ``pricing_overrides`` reason accepts a different value, or the absence
of an upstream one. An OpenRouter slug missing from its catalogue is a finding,
because the route cannot serve. Deprecated and ``chaos_probe`` rows owe nothing.

The CLI reports only; it never rewrites the registry. Exit status follows
:mod:`krepis._registry_check`.
"""

import argparse
from pathlib import Path
from typing import Optional, cast, get_args

from ._registry_check import InputError, Ledger, load, run_check
from .model_registry import LITELLM_PRICE_FIELDS, ModelRegistryDocument, ModelRow, UpstreamField
from .pricing._reconciler import (
    Catalogue,
    UnknownOpenRouterModel,
    load_litellm_prices,
    load_openrouter_models,
    upstream_for,
    values_agree,
)
from .safe_errors import start_logging

_CANONICAL = {registry: canonical for registry, canonical, _ in LITELLM_PRICE_FIELDS}

# Registry checks allow for currency conversion fluctuations in upstream feeds.
_PRICE_REL_TOL = 0.05


def _reconcile_row(
    ledger: Ledger, row: ModelRow, litellm_db: Catalogue, openrouter_db: Catalogue
) -> None:
    fields = cast("tuple[UpstreamField, ...]", get_args(UpstreamField))
    ours = {field: cast("Optional[float]", getattr(row, field)) for field in fields}
    declared = [field for field in fields if ours[field] is not None]
    try:
        source, key, upstream = upstream_for(
            row.provider, row.model, row.route, litellm_db, openrouter_db
        )
    except UnknownOpenRouterModel:
        ledger.owe(row.id)
        _ = ledger.expect(
            row.id, False, f"{row.id}: DEAD, its model is absent from OpenRouter's catalogue")
        return
    except InputError as exc:
        ledger.owe(row.id)
        ledger.leave(row.id, str(exc))
        return
    if upstream is None:
        ledger.owe(row.id)
        if declared and all(field in row.pricing_overrides for field in declared):
            ledger.waive(row.id, "in no upstream catalogue; every value has a pricing_overrides reason")
        else:
            ledger.leave(row.id, (
                "its model is in no upstream catalogue; correct the slug, or give each "
                "declared value a pricing_overrides reason"))
        return

    compared: list[UpstreamField] = [
        f for f in fields if ours[f] is not None or upstream.get(_CANONICAL.get(f, f)) is not None
    ]
    if not compared:
        ledger.owe(row.id)
        ledger.leave(row.id, f"neither the row nor {source}:{key} states a price or limit")
    for field in compared:
        theirs = upstream.get(_CANONICAL.get(field, field))
        item, reason = f"{row.id}.{field}", row.pricing_overrides.get(field)
        ledger.owe(item)
        if theirs is None:
            settle = ledger.waive if reason else ledger.leave
            settle(item, reason or f"{source}:{key} publishes no such value")
            continue
        agrees = values_agree(
            ours[field], theirs, price_field=field in _CANONICAL,
            price_relative_tolerance=_PRICE_REL_TOL,
        )
        _ = ledger.expect(item, agrees or reason is not None, (
            f"{row.id} {field}: ours={ours[field]} upstream={theirs} [{source}:{key}]. Correct the "
            "registry value, or give it a pricing_overrides reason"))

    published = litellm_db.get(key or "", {}).get("supports_prompt_caching") if source == "litellm" else None
    caching = row.capabilities.prompt_caching or row.capabilities.automatic_prefix_caching
    if published is not None and published is not caching:
        ledger.notes.append(
            f"{row.id}: declares caching={caching}, {source}:{key} says {published} (advisory)")


def check(
    ledger: Ledger, registry: Path, offline_litellm: Optional[str], offline_openrouter: Optional[str]
) -> None:
    rows = [
        row for row in load(registry, ModelRegistryDocument).models
        if row.status != "deprecated" and not row.chaos_probe
    ]
    litellm_db = load_litellm_prices(offline_litellm)
    openrouter_db = load_openrouter_models(offline_openrouter)
    for row in rows:
        _reconcile_row(ledger, row, litellm_db, openrouter_db)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Report model registry drift from upstream metadata.")
    ap.add_argument("--registry", required=True, type=Path, help="model registry YAML path")
    ap.add_argument("--offline-litellm", help="path to a cached litellm price JSON")
    ap.add_argument("--offline-openrouter", help="path to a cached OpenRouter /models JSON")
    args = ap.parse_args(argv)
    return run_check("upstream values", lambda ledger: check(
        ledger, cast(Path, args.registry),
        cast("Optional[str]", args.offline_litellm), cast("Optional[str]", args.offline_openrouter),
    ))


if __name__ == "__main__":
    start_logging("krepis.reconcile_llm_model_registry")
    raise SystemExit(main())
