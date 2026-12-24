"""Compare every registry price with the LiteLLM catalogue — exactly.

**Why this exists.** A price in the model registry is a *provider fact*, and
nothing notices when it stops matching what the provider charges. This command
walks every active row, finds its card in the catalogue bundled with the
installed LiteLLM, and fails with the name of every field that differs.

Unlike the fetchers in :mod:`krepis.pricing._reconciler`, this command never
touches the network: ``LITELLM_LOCAL_MODEL_COST_MAP`` is set before ``litellm``
is imported, so ``litellm.model_cost`` is the price map that shipped in the
installed wheel. Prices are compared exactly (``price_field=False``) — the
catalogue is the standard, and a 1% drift is drift.

**Exit codes:**

- ``0`` — every active row agrees with the catalogue.
- ``1`` — at least one finding.
- ``2`` — the registry could not be read, or the catalogue was empty. A broken
  input is never a pass.

Output is one JSON line per finding or unlisted model, then one summary line.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

# Must be set before litellm is imported, or litellm may fetch its price map
# from GitHub at import time — the exact network dependency this command
# exists to avoid. Set at module import rather than inside the command so the
# ordering holds wherever this module is imported from.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from krepis.model_registry import load_registry  # noqa: E402
from krepis.pricing import _reconciler  # noqa: E402

# Registry field → canonical field produced by _reconciler's normalisers.
_CHECKED_FIELDS = (
    ("cost_per_1m_input", "input_per_1m"),
    ("cost_per_1m_output", "output_per_1m"),
    ("cost_per_1m_cache_read", "cache_read_per_1m"),
)

# The route whose prices come from OpenRouter rather than the LiteLLM catalogue.
_SKIP_ROUTE = "openrouter"

# A row that exists only to probe chaos is not a thing we pay for.
_CHAOS_GROUP = "chaos_probe"

_REMOVED_PREFIX = "responses/"


class CatalogueError(RuntimeError):
    """The catalogue or the registry could not be read."""


def load_catalogue() -> tuple[dict[str, dict[str, object]], str]:
    """Return ``(model_cost, litellm_version)`` from the installed LiteLLM."""
    try:
        import litellm  # noqa: PLC0415 — optional dependency, inside the command
    except ImportError as exc:  # pragma: no cover — exercised only without litellm
        raise CatalogueError(f"litellm is not installed: {exc}") from exc
    cost = getattr(litellm, "model_cost", None)
    if not cost:
        raise CatalogueError("litellm.model_cost is empty")
    return dict(cost), str(getattr(litellm, "version", "") or "")


def _field(row: object, name: str) -> object:
    """Read *name* off a registry row, whether it is a mapping or an object."""
    if isinstance(row, Mapping):
        return cast("Mapping[str, object]", row).get(name)
    return getattr(row, name, None)  # noqa: B009 — row attrs are the fallback shape


def _groups(row: object) -> tuple[str, ...]:
    groups = _field(row, "model_groups")
    if isinstance(groups, str):
        return (groups,)
    if isinstance(groups, Sequence):
        return tuple(str(g) for g in cast("Sequence[object]", groups))
    return ()


def _overrides(row: object) -> Mapping[str, object]:
    overrides = _field(row, "pricing_overrides")
    if isinstance(overrides, Mapping):
        return cast("Mapping[str, object]", overrides)
    return {}


def is_checked(row: object) -> bool:
    """True when *row* should be compared against the catalogue."""
    if _field(row, "status") != "active":
        return False
    if _field(row, "route") == _SKIP_ROUTE:
        return False
    return _groups(row) != (_CHAOS_GROUP,)


def compare_row(
    row: object,
    litellm_db: dict[str, dict[str, object]],
) -> tuple[str, list[dict[str, object]], bool]:
    """Compare one row; return ``(model, findings, listed)``.

    *listed* is False when the catalogue does not name the model — those are
    reported as ``not listed`` and are never findings.
    """
    model = str(_field(row, "model") or "")
    provider = str(_field(row, "provider") or "")
    route = str(_field(row, "route") or "")
    lookup = model.removeprefix(_REMOVED_PREFIX)

    # _reconciler's own databases are unparameterised dicts; re-typing the
    # returned card here keeps this module strict without touching that one.
    _source, key, raw = cast(
        "tuple[str | None, str | None, Mapping[str, object] | None]",
        # _reconciler takes unparameterised dicts; the card it returns is typed
        # here instead of changing that module's public signatures.
        _reconciler.upstream_for(  # pyright: ignore[reportUnknownMemberType]
            provider, lookup, route,
            cast("dict[str, object]", litellm_db),
            cast("dict[str, object]", {}),
        ),
    )
    if raw is None:
        return model, [], False
    upstream = raw

    overrides = _overrides(row)
    findings: list[dict[str, object]] = []
    for ours_field, canonical in _CHECKED_FIELDS:
        ours = _field(row, ours_field)
        theirs = upstream.get(canonical)
        if ours_field in overrides:
            continue  # a stated reason covers this field
        if _reconciler.values_agree(ours, theirs, price_field=False):
            continue
        findings.append({
            "model": model,
            "field": ours_field,
            "ours": ours,
            "catalogue": theirs,
            "key": key,
        })

    # An override that now matches the catalogue explains nothing.
    for ours_field, canonical in _CHECKED_FIELDS:
        if ours_field not in overrides:
            continue
        ours = _field(row, ours_field)
        theirs = upstream.get(canonical)
        if _reconciler.values_agree(ours, theirs, price_field=False):
            findings.append({
                "model": model,
                "field": ours_field,
                "ours": ours,
                "catalogue": theirs,
                "key": key,
            })
    return model, findings, True


def run(registry_path: Path) -> int:
    """Check *registry_path*; return the process exit code."""
    try:
        registry = load_registry(registry_path)
        litellm_db, version = load_catalogue()
        if not litellm_db:
            raise CatalogueError("litellm.model_cost is empty")
    except Exception as exc:  # noqa: BLE001 — any load failure is exit 2
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    rows = registry.models or {}
    findings = 0
    unlisted = 0
    for row in rows.values():
        if not is_checked(row):
            continue
        model, row_findings, listed = compare_row(row, litellm_db)
        if not listed:
            unlisted += 1
            print(json.dumps({
                "model": model,
                "field": None,
                "ours": None,
                "catalogue": "not listed",
                "key": None,
            }))
            continue
        for finding in row_findings:
            findings += 1
            print(json.dumps(finding))

    print(json.dumps({
        "findings": findings,
        "not_listed": unlisted,
        "litellm": version,
    }))
    return 1 if findings else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m krepis.pricing.check",
        description="Compare registry prices with the installed LiteLLM catalogue.",
    )
    parser.add_argument(
        "--registry", required=True, help="path to the model registry YAML",
    )
    args = parser.parse_args(argv)
    return run(Path(args.registry))


if __name__ == "__main__":
    sys.exit(main())
