"""Check that each configured tier can use its model group capabilities."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import yaml
from krepis.model_registry import entry_transport


_CAPABILITY_KEYS: dict[str, tuple[str, ...]] = {
    "structured_outputs": ("params", "capabilities"),
    "tool_choice": ("capabilities", "params"),
    "web_search": ("capabilities", "params"),
}


Config = dict[str, object]


def _mapping(value: object) -> Config | None:
    """Narrow a dynamically loaded YAML value to this config's mappings."""
    if not isinstance(value, dict):
        return None
    return cast(Config, value)


def _load(path: Path) -> Config:
    if not path.is_file():
        raise SystemExit(f"missing required file: {path}")
    with path.open() as fh:
        loaded: object = yaml.safe_load(fh)
    return _mapping(loaded) or {}


def _tiers(doc: Config) -> dict[str, Config]:
    """`thinktank.llm.tiers`, tolerating the un-nested shape."""
    tt = _mapping(doc.get("thinktank")) or doc
    llm = _mapping(tt.get("llm")) or {}
    tiers = _mapping(llm.get("tiers"))
    if tiers is None:
        return {}
    return {
        name: tier
        for name, value in tiers.items()
        if (tier := _mapping(value)) is not None
    }


def _model_declares(model: Config, key: str) -> bool | None:
    """Whether ``model`` declares boolean ``key``, or None if it is silent."""
    for section in _CAPABILITY_KEYS[key]:
        block = _mapping(model.get(section)) or {}
        if key in block:
            return bool(block[key])
    return None


def find_violations(tiers: Mapping[str, object], registry: Config) -> list[str]:
    groups = _mapping(registry.get("model_groups")) or {}
    raw_models = registry.get("models")
    models = cast(list[object], raw_models) if isinstance(raw_models, list) else []
    models_by_id: dict[str, Config] = {}
    for value in models:
        model = _mapping(value)
        model_id = model.get("id") if model is not None else None
        if model is not None and isinstance(model_id, str):
            models_by_id[model_id] = model

    violations: list[str] = []
    for tier_name, value in sorted(tiers.items()):
        tier = _mapping(value)
        if tier is None:
            continue
        group_name = tier.get("group")
        if not group_name:
            continue
        if not isinstance(group_name, str):
            violations.append(
                f"tier {tier_name!r} addresses group {group_name!r}, which does not "
                f"exist in the registry model_groups (known: {sorted(groups)})"
            )
            continue
        raw_member_ids = groups.get(group_name)
        if group_name in groups and not isinstance(raw_member_ids, list):
            violations.append(
                f"tier {tier_name!r} addresses group {group_name!r}, which is not a "
                f"list of model ids in the registry model_groups (got "
                f"{type(raw_member_ids).__name__})"
            )
            continue
        member_ids = (
            [
                member_id
                for member_id in cast(list[object], raw_member_ids)
                if isinstance(member_id, str)
            ]
            if isinstance(raw_member_ids, list)
            else None
        )
        if member_ids is None:
            violations.append(
                f"tier {tier_name!r} addresses group {group_name!r}, which does not "
                f"exist in the registry model_groups (known: {sorted(groups)})"
            )
            continue
        if not member_ids:
            violations.append(
                f"tier {tier_name!r} addresses group {group_name!r}, which has NO "
                f"members — no call from this tier can ever be served"
            )
            continue

        if any(
            mid not in models_by_id or entry_transport(models_by_id[mid]) != "api"
            for mid in member_ids
        ):
            violations.append(
                f"tier {tier_name!r} requires an API group with known API members"
            )
            continue

        for cap in _CAPABILITY_KEYS:
            if not tier.get(cap):
                continue  # tier does not demand it
            declared = {
                mid: _model_declares(models_by_id[mid], cap) for mid in member_ids
            }
            if not any(declared.values()):
                violations.append(
                    f"tier {tier_name!r} declares {cap}=true but NO member of its "
                    f"group {group_name!r} provides it — {declared}. There is no "
                    f"reachable success path for this tier: the primary and every "
                    f"fallback fail the same way. Either set {cap}=false on the "
                    f"tier, or point it at a group that can serve it."
                )
    return violations


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tiers-file", required=True, type=Path)
    ap.add_argument("--registry", required=True, type=Path)
    args = ap.parse_args(argv)

    tiers_path = cast(Path, args.tiers_file)
    registry_path = cast(Path, args.registry)
    tiers = _tiers(_load(tiers_path))
    registry = _load(registry_path)

    if not tiers:
        print(f"ERROR: no tiers found in {tiers_path}", file=sys.stderr)
        return 1

    violations = find_violations(tiers, registry)
    if violations:
        print(
            f"Tier/group capability contract VIOLATED ({len(violations)} finding(s)):",
            file=sys.stderr,
        )
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    print(
        f"OK: {len(tiers)} tier(s) checked against {registry_path}, no capability contradictions"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
