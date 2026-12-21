"""Check that each configured tier can use its model group capabilities.

For every tier T addressing group G, and every boolean capability C that T
declares true, at least one member of G must declare C true. The tiers are
read from ``--tiers-key``, a dotted path into ``--tiers-file``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from collections.abc import Callable
from typing import Optional, cast

from pydantic import BaseModel, ConfigDict, TypeAdapter, model_validator

from krepis._registry_check_inputs import (
    CheckResult, MembershipRegistryInput, ModelRow, Name, load_input, model_document,
    run_check,
)
from krepis.model_registry import entry_transport


_CAPABILITY_KEYS: dict[str, tuple[str, ...]] = {
    "structured_outputs": ("params", "capabilities"),
    "tool_choice": ("capabilities", "params"),
    "web_search": ("capabilities", "params"),
}


class _CapabilityFlags(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    structured_outputs: bool = False
    tool_choice: bool = False
    web_search: bool = False


class _Tier(_CapabilityFlags):
    group: Name


class _TierModel(ModelRow):
    params: Optional[_CapabilityFlags] = None
    capabilities: Optional[_CapabilityFlags] = None

    @model_validator(mode="after")
    def _known_transport(self) -> _TierModel:
        entry_transport(self.model_dump(exclude_unset=True))
        return self


class _TierRegistry(MembershipRegistryInput):
    models: list[_TierModel]  # pyright: ignore[reportIncompatibleVariableOverride]


_TIERS = TypeAdapter(dict[Name, _Tier])


def tiers_at(key: str) -> Callable[[object], dict[str, _Tier]]:
    """Return a validator for the tier mapping at dotted ``key``."""

    def validate(value: object) -> dict[str, _Tier]:
        for part in key.split("."):
            document = model_document(value)
            if part not in document:
                raise ValueError(f"no {part!r} key on the tiers path {key!r}")
            value = document[part]
        return _TIERS.validate_python(value)

    return validate


def _model_declares(model: _TierModel, key: str) -> bool | None:
    """Whether ``model`` declares boolean ``key``, or None if it is silent."""
    for section in _CAPABILITY_KEYS[key]:
        block = cast(Optional[_CapabilityFlags], getattr(model, section))
        if block is not None and key in block.model_fields_set:
            return cast(bool, getattr(block, key))
    return None


def find_violations(
    tiers: dict[str, _Tier], registry: _TierRegistry, registry_path: object
) -> list[str]:
    groups = registry.model_groups
    models = {model.id: model for model in registry.models}
    violations: list[str] = []
    for tier_name, tier in sorted(tiers.items()):
        group_name = tier.group
        member_ids = groups.get(group_name)
        if member_ids is None:
            violations.append(
                f"tier {tier_name!r} addresses group {group_name!r}, which does not "
                f"exist in {registry_path} model_groups (known: {sorted(groups)})"
            )
            continue
        if not member_ids:
            violations.append(
                f"tier {tier_name!r} addresses group {group_name!r}, which has NO "
                f"members — no call from this tier can ever be served"
            )
            continue

        if any(
            mid not in models
            or entry_transport(models[mid].model_dump(exclude_unset=True)) != "api"
            for mid in member_ids
        ):
            violations.append(
                f"tier {tier_name!r} requires an API group with known API members"
            )
            continue

        for cap in _CAPABILITY_KEYS:
            if not getattr(tier, cap):
                continue  # tier does not demand it
            declared = {mid: _model_declares(models[mid], cap) for mid in member_ids}
            if not any(declared.values()):
                violations.append(
                    f"tier {tier_name!r} declares {cap}=true but NO member of its "
                    f"group {group_name!r} provides it — {declared}. There is no "
                    f"reachable success path for this tier: the primary and every "
                    f"fallback fail the same way. Either set {cap}=false on the "
                    f"tier, or point it at a group that can serve it."
                )
    return violations


def _report(tiers: int, registry_path: Path, violations: list[str]) -> None:
    if violations:
        print(
            f"Tier/group capability contract VIOLATED ({len(violations)} finding(s)):",
            file=sys.stderr,
        )
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return
    print(
        f"OK: {tiers} tier(s) checked against {registry_path}, no capability contradictions"
    )


def check(tiers_path: Path, tiers_key: str, registry_path: Path) -> CheckResult:
    tiers = load_input(tiers_path, tiers_at(tiers_key))
    registry = load_input(registry_path, _TierRegistry.model_validate)
    violations = find_violations(tiers, registry, registry_path)
    return CheckResult(
        source=tiers_path,
        item="tiers",
        given=len(tiers),
        examined=len(tiers),
        findings=len(violations),
        report=lambda: _report(len(tiers), registry_path, violations),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tiers-file", required=True, type=Path)
    ap.add_argument(
        "--tiers-key", required=True,
        help="dotted path to the tier mapping in --tiers-file, e.g. app.llm.tiers",
    )
    ap.add_argument("--registry", required=True, type=Path)
    args = ap.parse_args(argv)
    return run_check(lambda: check(
        cast(Path, args.tiers_file), cast(str, args.tiers_key), cast(Path, args.registry)
    ))


if __name__ == "__main__":
    raise SystemExit(main())
