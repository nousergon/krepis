"""Pin predecessor output on synthetic data with private citations removed."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_FIXTURES = Path(__file__).parent / "fixtures" / "registry_cli"


def _assert_cli_output(module: str, fixture: str, *args: str) -> None:
    expected = json.loads((_FIXTURES / fixture).read_bytes())
    result = subprocess.run(
        [sys.executable, "-m", f"krepis.{module}", "--registry", "registry.yaml", *args],
        cwd=_FIXTURES,
        capture_output=True,
        check=False,
    )
    assert (result.returncode, result.stdout, result.stderr) == (
        expected["returncode"],
        expected["stdout"].encode(),
        expected["stderr"].encode(),
    )


def test_membership_cli_preserves_exclusion_violation_diagnostics() -> None:
    _assert_cli_output("check_model_group_membership_drift", "membership.json")


def test_reconcile_cli_preserves_the_price_drift_report() -> None:
    _assert_cli_output(
        "reconcile_llm_model_registry",
        "reconcile.json",
        "--check",
        "--offline-litellm", "litellm.json",
        "--offline-openrouter", "openrouter.json",
    )
