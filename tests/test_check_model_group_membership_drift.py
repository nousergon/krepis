"""Tests for the model group membership contract."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pytest
import yaml

from krepis import check_model_group_membership_drift as drift


def _registry(
    model_groups: dict[str, list[str]], models: list[object]
) -> dict[str, object]:
    return {"schema_version": 1, "model_groups": model_groups, "models": models}


class TestFindViolations:
    def test_no_group_declared_is_out_of_scope(self) -> None:
        registry = _registry(
            {"low": ["a"]},
            [{"id": "b", "status": "active"}],  # no group field at all
        )
        assert drift.find_violations(registry) == []

    def test_absent_member_with_no_reason_is_a_violation(self) -> None:
        registry = _registry(
            {"low": ["a"]},
            [{"id": "b", "group": "low", "status": "active"}],
        )
        violations = drift.find_violations(registry)
        assert len(violations) == 1
        assert "'b'" in violations[0]
        assert "group='low'" in violations[0]
        assert "excluded_from_group_reason" in violations[0]

    def test_a_reasoned_row_may_not_also_declare_membership_fields(self) -> None:
        registry = _registry(
            {"high": ["a"]},
            [
                {
                    "id": "sample-model",
                    "group": "high",
                    "group_role": "fallback",
                    "status": "active",
                    "excluded_from_group_reason": "Provider is unavailable",
                }
            ],
        )
        violations = drift.find_violations(registry)
        assert len(violations) == 2
        assert "AND group='high'" in violations[0]
        assert "AND group_role='fallback'" in violations[1]

    def test_a_reasoned_row_may_not_appear_in_any_group(self) -> None:
        registry = _registry(
            {"high": ["sample-model"], "ultra": ["z"]},
            [
                {
                    "id": "sample-model",
                    "excluded_from_group": "high",
                    "status": "active",
                    "excluded_from_group_reason": "Provider is unavailable",
                }
            ],
        )
        violations = drift.find_violations(registry)
        assert len(violations) == 1
        assert "model_groups['high']" in violations[0]

    def test_excluded_from_group_without_a_reason_is_a_violation(self) -> None:
        registry = _registry(
            {"low": ["a"]},
            [{"id": "b", "excluded_from_group": "low", "status": "active"}],
        )
        violations = drift.find_violations(registry)
        assert len(violations) == 1
        assert "no non-empty" in violations[0]

    def test_group_missing_from_model_groups_entirely(self) -> None:
        registry = _registry(
            {"low": ["a"]},
            [{"id": "b", "group": "ultra", "status": "active"}],
        )
        violations = drift.find_violations(registry)
        assert len(violations) == 1
        assert "does not exist in model_groups" in violations[0]

    def test_non_dict_model_entries_are_skipped(self) -> None:
        registry = _registry({"low": ["a"]}, [None, "not-a-model"])
        assert drift.find_violations(registry) == []


@pytest.mark.parametrize("reason,expected", [("Temporarily unavailable", 0), ("", 1)])
def test_cli_checks_explicit_registry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], reason: str, expected: int
) -> None:
    registry = _registry(
        {"low": ["available"]},
        [
            {"id": "available", "group": "low"},
            {
                "id": "excluded",
                "excluded_from_group": "low",
                "excluded_from_group_reason": reason,
            },
        ],
    )
    path = tmp_path / "registry.yaml"
    path.write_text(yaml.safe_dump(registry))
    assert drift.main(["--registry", str(path)]) == expected
    captured = capsys.readouterr()
    if expected:
        assert "no non-empty excluded_from_group_reason" in captured.err
    else:
        assert "no unexplained membership drift" in captured.out


def test_cli_requires_an_existing_registry(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="missing required file"):
        drift.main(["--registry", str(tmp_path / "missing.yaml")])


def test_exclusion_must_name_an_existing_group() -> None:
    registry = _registry(
        {"low": []},
        [
            {
                "id": "example",
                "excluded_from_group": "missing",
                "excluded_from_group_reason": "Retired",
            }
        ],
    )
    assert "does not exist in model_groups" in drift.find_violations(registry)[0]


def test_module_exits_nonzero_for_membership_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "registry.yaml"
    path.write_text(
        yaml.safe_dump(_registry({"low": []}, [{"id": "dropped", "group": "low"}]))
    )
    name = drift.__name__
    monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "argv", [name, "--registry", str(path)])

    with pytest.raises(SystemExit) as exc:
        runpy.run_module(name, run_name="__main__")

    assert exc.value.code == 1
    assert "'dropped'" in capsys.readouterr().err
