"""Run the CLI entry points against captured predecessor output."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import pytest

_FIXTURES = Path(__file__).parent / "fixtures" / "registry_validators"


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        (
            "model",
            [
                "--registry",
                "LLM_MODEL_REGISTRY.yaml",
                "--callsites",
                "LLM_CALLSITE_REGISTRY.yaml",
                "--ports",
                "ports.yaml",
            ],
        ),
        (
            "callsite",
            [
                "--registry",
                "LLM_CALLSITE_REGISTRY.yaml",
                "--model-registry",
                "LLM_MODEL_REGISTRY.yaml",
                "--necessity-baseline",
                "baseline.yaml",
            ],
        ),
    ],
    ids=["model", "callsite"],
)
def test_validator_module_preserves_predecessor_transcript(
    name: str,
    arguments: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = f"krepis.validate_llm_{name}_registry"
    monkeypatch.delitem(sys.modules, module, raising=False)
    monkeypatch.chdir(_FIXTURES)
    monkeypatch.setattr(sys, "argv", [module, "--inputs", "inputs.yaml", *arguments])

    try:
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    except SystemExit as exc:
        status = exc.code
    else:
        status = 0

    output = capsys.readouterr()
    expected = json.loads((_FIXTURES / f"{name}_output.json").read_text())
    assert {"exit_code": status, "stdout": output.out, "stderr": output.err} == expected
