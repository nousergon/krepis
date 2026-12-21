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
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from http.server import HTTPServer
from pathlib import Path
from typing import NamedTuple, Optional

import pytest

from tests import fake_balance_api
from tests.fake_litellm_router import handler

_FIXTURES = Path(__file__).parent / "fixtures"


class Case(NamedTuple):
    fixture: str
    module: str
    argv: tuple[str, ...]
    deltas: tuple[tuple[str, str], ...] = ()
    # Groups the fake router degrades; None runs the CLI without a router.
    degraded: Optional[tuple[str, ...]] = None
    # An intended change of exit status, named with its reason at the case.
    returncode: Optional[int] = None
    # Installs fakes for remote inputs, given a setattr.
    fakes: Optional[Callable[[Callable[[object, str, object], None]], None]] = None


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

_TIER_REGISTRY = ("private-docs/LLM_MODEL_REGISTRY.yaml", "tier_registry.yaml")
for _name in ("ok", "violated"):
    # The tier mapping's location is the caller's --tiers-key.
    CASES[f"tier-{_name}"] = Case(
        f"registry_checks/predecessor_tier_{_name}.json",
        "check_tier_capability_contract",
        ("--tiers-file", f"tiers_{_name}.yaml", "--tiers-key", "llm.tiers",
         "--registry", "tier_registry.yaml"),
        (_TIER_REGISTRY,),
    )
CASES["price-card"] = Case(
    "registry_checks/predecessor_price.json",
    "check_installed_price_card_drift",
    ("--installed", "price_installed.yaml", "--latest", "price_latest.yaml"),
)
for _name, _degraded in (("healthy", ()), ("degraded", ("beta",))):
    # The registry and the admission floor are caller inputs.
    CASES[f"canary-{_name}"] = Case(
        f"registry_checks/predecessor_canary_{_name}.json",
        "litellm_group_canary",
        ("--registry", "canary_registry.yaml", "--router-url", "{router}",
         "--must-admit-input-tokens", "200000"),
        degraded=_degraded,
    )
CASES["retired-clean"] = Case(
    "registry_checks/predecessor_retired_clean.json",
    "check_retired_callsites",
    ("--registry", "retired_clean.yaml", "--repo-root", "sample=source"),
)
CASES["retired-found"] = Case(
    "registry_checks/predecessor_retired_found.json",
    "check_retired_callsites",
    ("--registry", "callsites.yaml", "--repo-root", "sample=source"),
    # The predecessor's guidance cites private rulings; the capture names that.
    ((
        "<predecessor guidance, citing private rulings>\n",
        "A retired call site must have NO reference left in its repo — source or tests.\n"
        "Either finish the retirement (delete the code and its tests), or, if the "
        "reference is a test that GUARDS the retirement, mark that line "
        "`retired-callsite-guard: <row-id>`.\n"
        "Do not re-flip the row to `active` to quiet this: a test caller is not liveness.\n",
    ),),
)
# The provider key names are the caller's --provider-key.
_CUSTODY = ("--provider-key", "ANTHROPIC_API_KEY")
CASES["custody-violation"] = Case(
    "registry_checks/predecessor_custody_violation.json",
    "check_llm_custody_conformance",
    ("--registry", "callsites.yaml", "--repo-dir", "sample=source", *_CUSTODY),
    # Evidence is line numbers only: a line naming a key may hold its value.
    (('  L8: client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))', "  L8"),),
)
# A declared exception whose file is gone exempts nothing and is a finding.
CASES["custody-stale"] = Case(
    "registry_checks/predecessor_custody_stale.json",
    "check_llm_custody_conformance",
    ("--registry", "custody_stale.yaml", "--repo-dir", "sample=clean", *_CUSTODY),
    (
        ("--- REGISTRY WARNINGS ---", "--- STALE EXCEPTIONS ---"),
        ("PASS: all LLM call sites are custodial-compliant or declared exceptions.",
         "FAIL: 1 stale custodial exception(s) found."),
    ),
    returncode=1,
)
# The registry and the credential region are caller inputs.
CASES["balance"] = Case(
    "registry_checks/predecessor_balance.json",
    "check_provider_balance",
    ("--registry", "balance_registry.yaml", "--ssm-region", "example-region", "--dry-run"),
    fakes=fake_balance_api.install,
)


@contextmanager
def _router(registry: Path, degraded: tuple[str, ...]) -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), handler(registry, degraded))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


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
    monkeypatch.setenv("LITELLM_MASTER_KEY", "fixture")
    if case.fakes:
        case.fakes(monkeypatch.setattr)
    router = (
        nullcontext("") if case.degraded is None
        else _router(fixture.parent / "canary_registry.yaml", case.degraded)
    )
    with router as url:
        monkeypatch.setattr(sys, "argv", [module, *(a.replace("{router}", url) for a in case.argv)])
        with pytest.raises(SystemExit) as exc:
            runpy.run_module(module, run_name="__main__", alter_sys=True)
    output = capsys.readouterr()
    assert (exc.value.code, output.out, output.err) == (
        expected["returncode"] if case.returncode is None else case.returncode, stdout, stderr,
    )
