"""Compare public audit output against captured synthetic predecessor runs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from krepis import (
    check_llm_custody_conformance,
    check_retired_callsites,
    check_tier_capability_contract,
    litellm_group_canary,
)

_FIXTURES = Path(__file__).parent / "fixtures" / "registry_checks"


@pytest.mark.parametrize("name", ["tier", "canary", "retired", "custody"])
def test_audit_matches_predecessor_output(
    name: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    expected = json.loads((_FIXTURES / "audit_predecessor_outputs.json").read_bytes())[name]
    monkeypatch.chdir(_FIXTURES)
    if name == "tier":
        code = check_tier_capability_contract.main([
            "--registry", "model.yaml", "--tiers-file", "tiers.yaml",
        ])
        expected["stderr"] = expected["stderr"].replace(
            "model.yaml model_groups", "the registry model_groups"
        )
    elif name == "canary":
        def post(url: str, *_args: object) -> dict[str, object]:
            return {"model": "fixture/fallback"} if url.endswith("completions") else {"content": []}

        monkeypatch.setattr(litellm_group_canary, "_post", post)
        monkeypatch.setattr(litellm_group_canary, "resolve_api_key", lambda: "fixture")
        monkeypatch.setattr(
            litellm_group_canary, "fetch_deployments", lambda *_args: [{"model_name": "sample"}],
        )
        code = litellm_group_canary.main([
            "--registry", "model.yaml", "--router-url", "https://example.invalid",
            "--must-admit-input-tokens", "200000", "--json",
        ])
    elif name == "retired":
        code = check_retired_callsites.main([
            "--registry", "callsites.yaml", "--repo-root", "sample=source",
        ])
        expected["stdout"] = expected["stdout"].replace("retired call sites", "retired callsites")
        expected["stdout"] += "Delete retired references or mark retirement tests with `retired-callsite-guard: <row-id>`.\n"
    else:
        code = check_llm_custody_conformance.main([
            "--registry", "callsites.yaml", "--repo-dir", "sample=source",
            "--provider-key", "SAMPLE_PROVIDER_KEY",
        ])
    output = capsys.readouterr()
    assert (code, output.out, output.err) == (
        expected["returncode"], expected["stdout"], expected["stderr"],
    )
