"""Check that each configured tier can use its model group capabilities."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Optional, cast

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from krepis._registry_check_inputs import (
    InputError, MembershipRegistryInput, ModelRow, Name, load_input, model_document,
)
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


class _CapabilityFlags(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    structured_outputs: bool = False
    tool_choice: bool = False
    web_search: bool = False


class _Tier(_CapabilityFlags):
    group: Optional[Name] = None


class _TierModel(ModelRow):
    params: Optional[_CapabilityFlags] = None
    capabilities: Optional[_CapabilityFlags] = None


class _TierRegistry(MembershipRegistryInput):
    models: list[_TierModel]  # pyright: ignore[reportIncompatibleVariableOverride]


_TIERS = TypeAdapter(Annotated[dict[Name, _Tier], Field(min_length=1)])


def _tiers(value: object) -> dict[str, Config]:
    doc = model_document(value)
    if "thinktank" in doc:
        doc = model_document(doc["thinktank"])
    if "llm" in doc:
        return _dump_tiers(model_document(doc["llm"]).get("tiers"))
    return _dump_tiers(doc)


def _dump_tiers(value: object) -> dict[str, Config]:
    tiers = _TIERS.validate_python(value)
    return {name: row.model_dump(exclude_unset=True) for name, row in tiers.items()}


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
    try:
        tiers = load_input(tiers_path, _tiers)
        registry = load_input(
            registry_path, _TierRegistry.model_validate
        ).model_dump(exclude_unset=True)
    except InputError as exc:
        return exc.report()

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
