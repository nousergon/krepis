from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pytest
import yaml

from krepis import check_tier_capability_contract as tier
from krepis.check_tier_capability_contract import main


def _write(path: Path, document: object) -> str:
    path.write_text(yaml.safe_dump(document))
    return str(path)


def test_tiers_reject_unusable_groups_and_accept_a_capable_fallback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    registry = _write(tmp_path / "registry.yaml", {
        "schema_version": 1,
        "model_groups": {
            "working": ["first", "second"],
            "declined": ["first"],
            "empty": [],
            "unknown_member": ["missing"],
            "native_group": ["native-model"],
        },
        "models": [
            {"id": "first", "capabilities": {"structured_outputs": False}},
            {"id": "second", "params": {"structured_outputs": True}},
            {"id": "native-model", "execution_transport": "native"},
        ],
    })
    groups = ("working", "declined", "missing", "empty", "unknown_member", "native_group")
    tiers = _write(tmp_path / "tiers.yaml", {"llm": {"tiers": {
        group: {"group": group, "structured_outputs": True, "web_search": True}
        for group in groups
    }}})
    assert main(["--tiers-file", tiers, "--tiers-key", "llm.tiers", "--registry", registry]) == 1
    findings = capsys.readouterr().err.splitlines()[1:]
    assert len(findings) == 7
    assert any("'working'" in line and "web_search" in line for line in findings)
    assert not any("'working'" in line and "structured_outputs" in line for line in findings)
    assert f"exist in {registry} model_groups (known: " in "".join(findings)


@pytest.mark.parametrize(
    ("key", "transport", "message"),
    [("other.tiers", "api", "no 'other' key on the tiers path"),
     ("app.llm.tiers", "invalid", "invalid execution transport")],
)
def test_unresolvable_tiers_key_or_transport_is_unmeasurable(
    key: str, transport: str, message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tiers = _write(tmp_path / "tiers.yaml", {"app": {"llm": {"tiers": {"t": {"group": "g"}}}}})
    registry = _write(tmp_path / "registry.yaml", {
        "schema_version": 1, "model_groups": {"g": ["m"]},
        "models": [{"id": "m", "execution_transport": transport}],
    })
    assert main(["--tiers-file", tiers, "--tiers-key", key, "--registry", registry]) == 2
    assert message in capsys.readouterr().err


def test_cli_reports_contract_and_runs_as_a_module(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tiers = _write(tmp_path / "tiers.yaml", {"app": {"llm": {"tiers": {"sample": {"group": "example"}}}}})
    registry = _write(tmp_path / "registry.yaml", {
        "schema_version": 1, "models": [{"id": "model"}], "model_groups": {"example": ["model"]},
    })
    args = ["--tiers-file", tiers, "--tiers-key", "app.llm.tiers", "--registry", registry]
    monkeypatch.setattr(sys, "argv", ["tier-check", *args])
    with pytest.raises(SystemExit, match="0"):
        runpy.run_path(tier.__file__, run_name="__main__")
    assert "1 tier(s) checked" in capsys.readouterr().out
