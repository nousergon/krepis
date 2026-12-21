from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pytest
import yaml

from krepis import check_tier_capability_contract as tier
from krepis.check_tier_capability_contract import find_violations, main


def test_tiers_reject_unusable_groups_and_accept_a_capable_fallback() -> None:
    registry = {
        "model_groups": {
            "working": [False, "first", "second"],
            "declined": ["first"],
            "empty": [],
            "malformed": {},
            "unknown_member": ["missing"],
            "native_group": ["native-model"],
        },
        "models": [
            False,
            {"id": "first", "capabilities": {"structured_outputs": False}},
            {"id": "second", "params": {"structured_outputs": True}},
            {"id": "native-model", "execution_transport": "native"},
        ],
    }
    tiers = {
        "ignored": None,
        "unassigned": {"structured_outputs": True, "group": None},
        **{
            group: {"group": group, "structured_outputs": True, "web_search": True}
            for group in (
                "working",
                "declined",
                "missing",
                "empty",
                "malformed",
                "unknown_member",
                "native_group",
            )
        },
        "non-string": {"group": 12},
    }
    findings = find_violations(tiers, registry)
    assert len(findings) == 9
    assert any("working" in finding and "web_search" in finding for finding in findings)
    assert all(
        "working" not in finding or "structured_outputs" not in finding
        for finding in findings
    )
    assert "NO member" in findings[0]
    assert find_violations({"unassigned": {"group": "missing"}}, {})[0].endswith(
        "(known: [])"
    )


def test_cli_distinguishes_missing_empty_incompatible_and_compatible_files(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "tiers.yaml"
    registry = tmp_path / "registry.yaml"
    args = ["--tiers-file", str(config), "--registry", str(registry)]
    with pytest.raises(SystemExit, match="missing required file"):
        main(args)
    config.write_text("[]")
    registry.write_text("{}")
    assert main(args) == 1
    assert "no tiers found" in capsys.readouterr().err

    config.write_text(
        yaml.safe_dump(
            {
                "thinktank": {
                    "llm": {"tiers": {"sample": {"group": "example"}, "ignored": 2}}
                }
            }
        )
    )
    assert main(args) == 1
    assert "VIOLATED" in capsys.readouterr().err
    registry.write_text(
        yaml.safe_dump(
            {"models": [{"id": "model"}], "model_groups": {"example": ["model"]}}
        )
    )
    monkeypatch.setattr(sys, "argv", ["tier-check", *args])
    with pytest.raises(SystemExit, match="0"):
        runpy.run_path(tier.__file__, run_name="__main__")
    assert "1 tier(s) checked" in capsys.readouterr().out
