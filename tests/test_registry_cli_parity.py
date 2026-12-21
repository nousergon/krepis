"""Each ported CLI reproduces its predecessor's captured output, except named deltas.

A fixture is the predecessor's own output on the synthetic inputs beside it,
captured by running the original script; only private citations are removed,
and ``raw_sha256`` hashes the unredacted capture. A delta is an intended
behaviour change: the test applies it to the predecessor's output, so an
unlisted difference fails.
"""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path
from typing import NamedTuple

import pytest

_FIXTURES = Path(__file__).parent / "fixtures"


class Case(NamedTuple):
    fixture: str
    module: str
    argv: tuple[str, ...]
    deltas: tuple[tuple[str, str], ...] = ()


_REGISTRY_PATH = ("private-docs/LLM_MODEL_REGISTRY.yaml", "registry.yaml")

CASES = {
    # The registry path is the caller's --registry argument.
    "membership": Case(
        "registry_cli/membership.json",
        "check_model_group_membership_drift",
        ("--registry", "registry.yaml"),
        (_REGISTRY_PATH,),
    ),
    # Report-only: write mode and its --check/--apply flags are gone.
    "reconcile": Case(
        "registry_cli/reconcile.json",
        "reconcile_llm_model_registry",
        (
            "--registry", "registry.yaml",
            "--offline-litellm", "litellm.json",
            "--offline-openrouter", "openrouter.json",
        ),
        ((
            "\n   Fix with:  python3 scripts/reconcile_llm_model_registry.py --apply\n"
            "   Or pin a value with",
            "\n   Correct the registry value, or pin it with",
        ),),
    ),
}

_MODEL = ("--callsites", "LLM_CALLSITE_REGISTRY.yaml", "--ports", "ports.yaml", "--inputs", "inputs.yaml")
_CALLSITE = (
    "--model-registry", "LLM_MODEL_REGISTRY.yaml",
    "--necessity-baseline", "baseline.yaml", "--inputs", "inputs.yaml",
)
# Consumer files that the predecessor read from fixed paths are caller inputs.
for _name, _registry in (("ok", "LLM_MODEL_REGISTRY.yaml"), ("invalid", "LLM_MODEL_REGISTRY.invalid.yaml")):
    CASES[f"model-{_name}"] = Case(
        f"registry_validators/predecessor_model_{_name}.json",
        "validate_llm_model_registry",
        ("--registry", _registry, *_MODEL),
    )
for _name, _registry in (("ok", "LLM_CALLSITE_REGISTRY.yaml"), ("invalid", "LLM_CALLSITE_REGISTRY.invalid.yaml")):
    CASES[f"callsite-{_name}"] = Case(
        f"registry_validators/predecessor_callsite_{_name}.json",
        "validate_llm_callsite_registry",
        ("--registry", _registry, *_CALLSITE),
    )


@pytest.mark.parametrize("case", CASES.values(), ids=list(CASES))
def test_cli_matches_predecessor_output_except_named_deltas(
    case: Case, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fixture = _FIXTURES / case.fixture
    expected = json.loads(fixture.read_text(encoding="utf-8"))
    stdout, stderr = expected["stdout"], expected["stderr"]
    for old, new in case.deltas:
        assert old in stdout + stderr, f"delta {old!r} no longer applies"
        stdout, stderr = stdout.replace(old, new), stderr.replace(old, new)
    module = f"krepis.{case.module}"
    monkeypatch.delitem(sys.modules, module, raising=False)
    monkeypatch.chdir(fixture.parent)
    monkeypatch.setattr(sys, "argv", [module, *case.argv])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    output = capsys.readouterr()
    assert (exc.value.code, output.out, output.err) == (expected["returncode"], stdout, stderr)
