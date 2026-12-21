"""Check that model declarations and group membership lists agree.

A model declaring a group must appear in its membership list unless it
records an exclusion. Excluded models must omit membership fields and stay
out of every membership list. Exit status follows
:mod:`krepis._registry_check_inputs`.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Optional, cast

from ._registry_check_inputs import CheckResult, MembershipRegistryInput, load_input, run_check


def find_violations(registry: Mapping[str, object]) -> list[str]:
    """Return one contextful string per membership-contract violation.

    The input is a parsed model registry document.
    """
    groups = cast(
        "Mapping[str, Optional[list[object]]]", registry.get("model_groups") or {}
    )
    models = cast("list[object]", registry.get("models") or [])

    violations: list[str] = []
    for entry in models:
        model = cast("Mapping[str, object]", entry)
        model_id = model.get("id") or "<no id>"
        reason = model.get("excluded_from_group_reason")
        has_reason = bool(reason and str(reason).strip())

        if has_reason:
            # Invariant 2 — the keys must not read as membership.
            for lying_key in ("group", "group_role"):
                if model.get(lying_key) is not None:
                    violations.append(
                        f"model {model_id!r} carries "
                        f"excluded_from_group_reason AND {lying_key}="
                        f"{model[lying_key]!r}. A row that is deliberately out "
                        f"of its group must not also declare membership-shaped "
                        f"fields — a reader cannot tell it from an available "
                        f"arm. Use `excluded_from_group: <group>` and drop "
                        f"`group`/`group_role`."
                    )
            # Invariant 3 — and it is in NO group's list.
            in_lists = sorted(g for g, ms in groups.items() if model_id in (ms or []))
            if in_lists:
                violations.append(
                    f"model {model_id!r} carries excluded_from_group_reason "
                    f"({str(reason).strip()[:120]!r}) yet appears in "
                    f"model_groups{in_lists}. An exclusion is never resolved by "
                    f"re-adding the model to a group; if the exclusion no "
                    f"longer holds, the REASON is what gets removed, and that "
                    f"is a funding/routing decision made elsewhere."
                )
            excluded_from = model.get("excluded_from_group")
            if excluded_from and cast(str, excluded_from) not in groups:
                violations.append(
                    f"model {model_id!r} declares excluded_from_group="
                    f"{excluded_from!r}, which does not exist in model_groups "
                    f"at all (known: {sorted(groups)})"
                )
        elif model.get("excluded_from_group"):
            violations.append(
                f"model {model_id!r} declares excluded_from_group="
                f"{model['excluded_from_group']!r} with no non-empty "
                f"excluded_from_group_reason. "
                f'"Excluded" without a reason is indistinguishable from an '
                f"accidental drop, which is the whole point of this guard."
            )

        group_name = model.get("group")
        if not group_name:
            continue  # no membership claim to check

        members = groups.get(cast(str, group_name))

        if members is None:
            violations.append(
                f"model {model_id!r} declares group={group_name!r}, which does "
                f"not exist in model_groups at all (known: {sorted(groups)})"
            )
            continue

        if model_id in members:
            continue  # consistent — declaration and membership agree

        if not has_reason:
            status = model.get("status", "<no status>")
            violations.append(
                f"model {model_id!r} (status={status!r}) declares "
                f"group={group_name!r} but is absent from "
                f"model_groups[{group_name!r}]={members}, and carries no "
                f"excluded_from_group_reason. Either add it to the group's "
                f"membership list, or declare a non-empty "
                f"excluded_from_group_reason explaining why it stays out."
            )

    return violations


def check(registry_path: Path) -> CheckResult:
    """Examine every model row of the registry for membership drift."""
    registry = load_input(
        registry_path, MembershipRegistryInput.model_validate
    ).model_dump(exclude_unset=True)
    models = cast("list[Mapping[str, object]]", registry["models"])
    violations = find_violations(registry)

    def report() -> None:
        if violations:
            print(
                f"Model/group membership contract VIOLATED ({len(violations)} "
                f"finding(s)) in {registry_path}:",
                file=sys.stderr,
            )
            for v in violations:
                print(f"  - {v}", file=sys.stderr)
            return
        model_count = sum(1 for model in models if model.get("group"))
        print(
            f"OK: {model_count} group-declaring model(s) checked against "
            f"{registry_path}, no unexplained membership drift"
        )

    return CheckResult(
        registry_path, "model rows", len(models), len(models), len(violations), report=report
    )


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--registry", required=True, type=Path, help="model registry YAML path"
    )
    args = ap.parse_args(argv)
    return run_check(lambda: check(cast(Path, args.registry)))


if __name__ == "__main__":
    raise SystemExit(main())
