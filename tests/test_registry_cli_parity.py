"""Each check flags what its predecessor script flagged, except named deltas.

A fixture is the predecessor's own captured output on the shared documents
after the changes it lists, with private citations removed and each line cut to
100 characters. The policy it hard-coded was first set to the fixture's. Wording may
differ, so what is compared is the exit status and, per finding, the first
registry name and field it names.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, NamedTuple, Optional

import pytest
import yaml

from tests.test_registry_checks import CLIS, FIXTURES, documents, run


class Case(NamedTuple):
    module: str
    #: The new exit status where it differs on purpose, and why.
    status: Optional[int] = None
    why: str = ""
    #: Subjects flagged now and not before.
    added: tuple[str, ...] = ()
    #: Files of the ``app`` checkout to remove (None) or write.
    sources: dict[str, Optional[str]] = {}


CASES = {
    "reconcile_clean": Case("reconcile_llm_model_registry"),
    "reconcile_drift": Case("reconcile_llm_model_registry"),
    "reconcile_unsourced": Case(
        "reconcile_llm_model_registry", 2, "a row in no catalogue was compared with nothing", ("delta",)),
    "reconcile_renamed_upstream": Case(
        "reconcile_llm_model_registry", 2, "a card without the fields was compared with nothing", ("delta",)),
    "membership_clean": Case("reconcile_llm_model_registry"),
    "membership_drift": Case(
        "reconcile_llm_model_registry", 2, "membership is part of the registry's schema"),
    "model_ok": Case("validate_llm_model_registry"),
    "model_invalid": Case("validate_llm_model_registry"),
    "model_unservable": Case("validate_llm_model_registry", added=("high",)),
    "callsite_ok": Case("validate_llm_callsite_registry"),
    "callsite_invalid": Case("validate_llm_callsite_registry"),
    "callsite_file_missing": Case("validate_llm_callsite_registry", sources={"src/carved.py": None}),
    "callsite_stray_id": Case(
        "validate_llm_callsite_registry", sources={"src/extra.py": "call(callsite_id='stray')\n"}),
    "retired_clean": Case("validate_llm_callsite_registry"),
    "retired_found": Case("validate_llm_callsite_registry", sources={"src/extra.py": "ask_gone()\n"}),
    "price_clean": Case("check_installed_price_card_drift"),
    "price_drift": Case("check_installed_price_card_drift"),
    "price_tool_fee": Case("check_installed_price_card_drift", 1, "tool fees were never compared", ("gamma",)),
}

_NAMES = re.compile(r"\b(alpha|beta|gamma|delta|old|high|ultra|writer|carved|planned|app)\b")


def _subjects(text: str) -> set[str]:
    """The registry row or group each reported problem is about."""
    found: set[str] = set()
    for line in text.replace("; ", "\n").splitlines():
        names = _NAMES.findall(line)
        if names and re.match(r"\s*([-·]|FINDING|UNEXAMINED|UNMEASURED|model |group |[❌✗]|planned: )", line):
            found.add(names[0])
    return found


def _named(text: str, registry: Any) -> str:
    """A refused registry is described by place: put the row's id back."""
    return re.sub(r"\bmodels\.(\d+)", lambda place: f"model {registry['models'][int(place[1])]['id']}", text)


def test_every_capture_has_a_case() -> None:
    assert {path.stem for path in (FIXTURES / "predecessor").iterdir()} == set(CASES)


@pytest.mark.parametrize("name", CASES)
def test_check_flags_what_its_predecessor_flagged(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    case = CASES[name]
    capture = json.loads((FIXTURES / "predecessor" / f"{name}.json").read_text(encoding="utf-8"))
    cli = next(cli for cli in CLIS if cli.module == case.module)
    docs = documents(cli)
    by_file = {fixture: docs[option] for option, (fixture, _) in cli.inputs.items()}
    for fixture, path, *value in capture["changes"]:
        node: Any = by_file[fixture]
        for key in path[:-1]:
            node = node[key]
        if value:
            # JSON has no date: read the value as the registry's YAML would.
            node[path[-1]] = yaml.safe_load(value[0]) if isinstance(value[0], str) else value[0]
        else:
            del node[path[-1]]
    trees = {repo: {**files, **case.sources} for repo, files in cli.trees.items()}
    kept = {repo: {name: text for name, text in files.items() if text is not None} for repo, files in trees.items()}
    rows = by_file.get("model_registry.yaml")
    status = run(cli._replace(trees=kept), docs, tmp_path)
    now = capsys.readouterr()
    assert status == (capture["returncode"] if case.status is None else case.status), now.out + now.err
    before = _subjects(capture["stdout"] + "\n" + capture["stderr"]) if capture["returncode"] else set()
    after = _subjects(_named(now.out + now.err.replace("NOTE", ""), rows)) if status else set()
    assert after == before | set(case.added)
