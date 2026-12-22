"""No registry check exits 0 on an input it did not examine.

The table is generated. Every file option of every CLI is broken as a file, and
every field of its document is renamed, given the wrong type and, when the
schema requires it, removed. The schemas come from the pydantic models, so a
field added to a model without a fixture value, or an option added to a CLI
without a table entry, fails here.
"""

from __future__ import annotations

import argparse
import ast
import copy
import functools
import importlib
import json
import re
import shutil
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple, Optional, Union, get_args, get_origin

import pytest
import requests
import yaml
from pydantic import BaseModel

from krepis import _registry_check as boundary
from krepis.callsite_registry import CallsiteRegistryDocument
from krepis.check_installed_price_card_drift import PricingDocument
from krepis.check_lambda_custody import CustodyInputs
from krepis.model_registry import ModelRegistryDocument, NativeMetadata
from krepis.validate_llm_callsite_registry import CallsiteInputs, NecessityBaseline
from krepis.validate_llm_model_registry import ModelInputs
from tests.test_check_lambda_custody import GOOD, stub_lambda

FIXTURES = Path(__file__).parent / "fixtures" / "registry_checks"


class Cli(NamedTuple):
    module: str
    #: File option -> (fixture, schema). None: another repository owns the
    #: schema, and the fixture holds only the fields the check reads.
    inputs: dict[str, tuple[str, Optional[type[BaseModel]]]]
    #: Option -> why a broken value cannot reach a pass.
    other: dict[str, str] = {}
    #: Repository -> path -> source text, given as ``--repo-root``.
    trees: dict[str, dict[str, str]] = {}


#: One repository that the callsite fixture describes in full.
SOURCES = {"app": {
    "src/writer.py": "def write(callsite_id='writer'):\n    call(callsite_id='unlisted-site')\n",
    "src/prompts.py": "PROMPT_CALLSITE_ID = 'delegated-site'\n",
    "src/carved.py": "call({'callsite_id': 'unknown'})\n",
    "src/planned.py": "LLMClient().shared_helper()\nrun()\nask_gone_again()\nre_ask_gone()\n",
    "logo.png": "\0ask_gone",
    "tests/test_gone.py": """# retired-callsite-guard: gone
assert not hasattr(app, 'ask_gone')

assert not hasattr(app, 'Asker')  # retired-callsite-guard
""",
    # Registered ids, and text that is no id: another scope's, a key, a description, or empty.
    "src/reader.py": """from app import OTHER
SITE = 'not an id'
def read(SITE, row, callsite_id: str = Field(min_length=1, description='Join key.')):
    row['callsite_id'] = row['id']
    call(callsite_id=SITE or OTHER or row.get('callsite_id') or '')
def write():
    SITE = 'writer'
    row = {'model': 'not an id', 'callsite_id': SITE}
    callsite_id, model = SITE if live else row['callsite_id'] or row.get('callsite_id') or SITE, 'not an id'
    for _, callsite_id in rows.items(): log(SITE, OTHER=1)
    call(callsite_id=app.OTHER)
    [call(callsite_id=one) for one in rows if one != 'not an id']
def default(other, NAMED: str = 'writer', another='not an id'):
    callsite_id: str = NAMED
""",
    "tests/test_writer.py": "call(callsite_id='made-up')\n",
    "callsites.yaml": "callsites: [{id: delegated-site}]\n",
}}


CLIS = [
    Cli("reconcile_llm_model_registry", {
        "--registry": ("model_registry.yaml", ModelRegistryDocument),
        "--offline-litellm": ("litellm.json", None),
        "--offline-openrouter": ("openrouter.json", None),
    }),
    Cli("validate_llm_model_registry", {
        "--registry": ("model_registry.yaml", ModelRegistryDocument),
        "--callsites": ("callsite_registry.yaml", CallsiteRegistryDocument),
        "--ports": ("ports.yaml", None),
        "--inputs": ("model_inputs.yaml", ModelInputs),
    }),
    Cli("validate_llm_callsite_registry", {
        "--registry": ("callsite_registry.yaml", CallsiteRegistryDocument),
        "--model-registry": ("model_registry.yaml", ModelRegistryDocument),
        "--necessity-baseline": ("baseline.yaml", NecessityBaseline),
        "--inputs": ("callsite_inputs.yaml", CallsiteInputs),
    }, {"--repo-root": "broken by test_no_broken_repository_passes"}, SOURCES),
    Cli("check_installed_price_card_drift", {
        "--installed": ("price_installed.yaml", PricingDocument),
        "--latest": ("price_latest.yaml", PricingDocument),
    }),
    Cli("check_lambda_custody", {"--inputs": ("custody_inputs.yaml", CustodyInputs)}),
]


_DUMPER = getattr(yaml, "CSafeDumper", yaml.SafeDumper)


@pytest.fixture(autouse=True)
def _one_json_schema_per_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every refusal builds its model's JSON schema, and the table refuses thousands."""
    build = functools.cache(BaseModel.model_json_schema.__func__)
    monkeypatch.setattr(BaseModel, "model_json_schema", classmethod(build))


@pytest.fixture(autouse=True)
def _lambda_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    stub_lambda(monkeypatch, GOOD)


def documents(cli: Cli) -> dict[str, Any]:
    return {
        option: yaml.safe_load((FIXTURES / name).read_text(encoding="utf-8"))
        for option, (name, _) in cli.inputs.items()
    }


def plant(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    return root


def run(cli: Cli, docs: dict[str, Any], tmp_path: Path, roots: Optional[list[str]] = None) -> int:
    """Run the CLI in process. A value may be a document, or bytes for a raw file."""
    argv: list[str] = []
    for option, (name, _) in cli.inputs.items():
        path, value = tmp_path / name, docs[option]
        if isinstance(value, bytes):
            path.write_bytes(value)
        elif value is not None:
            text = json.dumps(value) if path.suffix == ".json" else yaml.dump(value, Dumper=_DUMPER)
            path.write_text(text, encoding="utf-8")
        argv += [option, str(path)]
    if roots is None:
        roots = [f"{repo}={plant(tmp_path / repo, files)}" for repo, files in cli.trees.items()]
    for root in roots:
        argv += ["--repo-root", root]
    return importlib.import_module(f"krepis.{cli.module}").main(argv)


# ── Generated mutations ─────────────────────────────────────────────────────

Mutation = tuple[str, Callable[[Any], None]]
_REJECTED = "sk-rejected-value"
#: A mapping key may be a number, such as an account's.
_REJECTED_NUMBER = 987654321
_WRONG = [[_REJECTED]]


def _unwrap(annotation: Any) -> Iterator[Any]:
    """The alternatives an annotation allows, without Annotated and Optional."""
    if get_origin(annotation) is Annotated:
        yield from _unwrap(get_args(annotation)[0])
    elif get_origin(annotation) is Union:
        for part in get_args(annotation):
            yield from _unwrap(part)
    else:
        yield annotation


def _nested(annotation: Any, value: Any, path: tuple[Any, ...]) -> Iterator[tuple[type[BaseModel], tuple[Any, ...]]]:
    """Every model instance inside *value*, with its path."""
    for kind in _unwrap(annotation):
        origin, args = get_origin(kind), get_args(kind)
        if isinstance(kind, type) and issubclass(kind, BaseModel) and isinstance(value, dict):
            yield kind, path
        elif origin is list and isinstance(value, list):
            for index, item in enumerate(value):
                yield from _nested(args[0], item, (*path, index))
        elif origin is dict and isinstance(value, dict):
            for key, item in value.items():
                yield from _nested(args[1], item, (*path, key))


def _at(document: Any, path: tuple[Any, ...]) -> Any:
    for key in path:
        document = document[key]
    return document


def _breaks(path: tuple[Any, ...], key: str, *, required: bool, enum: bool = False) -> Iterator[Mutation]:
    where = ".".join(map(str, (*path, key)))

    def rename(document: Any) -> None:
        node = _at(document, path)
        node[_REJECTED] = node.pop(key)

    yield f"{where} renamed", rename
    yield f"{where} wrong type", lambda document: _at(document, path).update({key: _WRONG})
    if required:
        yield f"{where} removed", lambda document: _at(document, path).pop(key)
    if enum:
        yield f"{where} not in the enum", lambda document: _at(document, path).update({key: _REJECTED})


def from_schema(schema: type[BaseModel], document: Any) -> tuple[list[Mutation], set[str]]:
    """Breaks of every declared field, and the fields the fixture never shows."""
    mutations: list[Mutation] = []
    declared: set[str] = set()
    shown: set[str] = set()
    todo: list[tuple[type[BaseModel], tuple[Any, ...]]] = [(schema, ())]
    while todo:
        model, path = todo.pop()
        node = _at(document, path)
        for name, field in model.model_fields.items():
            name = field.alias or name
            declared.add(f"{model.__name__}.{name}")
            if name not in node or f"{model.__name__}.{name}" in shown:
                todo += _nested(field.annotation, node.get(name), (*path, name))
                continue
            shown.add(f"{model.__name__}.{name}")
            enum = any(get_origin(kind) is Literal for kind in _unwrap(field.annotation))
            mutations += _breaks(path, name, required=field.is_required(), enum=enum)
            todo += _nested(field.annotation, node[name], (*path, name))
    return mutations, declared - shown


def from_document(document: Any, path: tuple[Any, ...] = ()) -> Iterator[Mutation]:
    """Breaks of every key, for a document that holds only what the check reads."""
    if isinstance(document, dict):
        for key, value in document.items():
            yield from _breaks(path, key, required=True)
            yield from from_document(value, (*path, key))
    elif isinstance(document, list):
        for index, value in enumerate(document):
            yield from from_document(value, (*path, index))


def foreign_values(document: Any, path: tuple[Any, ...] = ()) -> Iterator[Mutation]:
    """Each mapping key as text and as a number, and each text field but the name
    of the item itself, set to text that names nothing."""
    pairs = document.items() if isinstance(document, dict) else enumerate(document)
    for key, value in pairs:
        if isinstance(document, dict):
            for name in (_REJECTED, _REJECTED_NUMBER):
                def rename(broken: Any, key: Any = key, name: Any = name) -> None:
                    _at(broken, path)[name] = _at(broken, path).pop(key)
                yield ".".join(map(str, (*path, key, "renamed", type(name).__name__))), rename
        if isinstance(value, (dict, list)):
            yield from foreign_values(value, (*path, key))
        elif isinstance(value, str) and key not in ("id", "model_name", "tool_name"):
            def change(broken: Any, key: Any = key) -> None:
                _at(broken, path)[key] = _REJECTED
            yield ".".join(map(str, (*path, key))), change


FILE_BREAKS: dict[str, Any] = {
    "missing": None,
    "empty": b"",
    "null": b"null",
    "scalar": b"text",
    "list": b"[]",
    "empty mapping": b"{}",
    "not UTF-8": b"\xff\xfe{}",
    "truncated": b'{"schema_version": 1, "models": [',
    "repeated key": b'{"schema_version": 1, "schema_version": 1}',
    "deeply nested": b"[" * 100_000,
}

TABLE = [(cli, option) for cli in CLIS for option in cli.inputs]
IDS = [f"{cli.module}{option}" for cli, option in TABLE]


@pytest.mark.parametrize("cli", CLIS, ids=[cli.module for cli in CLIS])
def test_fixture_passes_and_every_option_is_in_the_table(
    cli: Cli, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(cli, documents(cli), tmp_path) == 0, capsys.readouterr().err
    seen: list[str] = []

    def capture(parser: argparse.ArgumentParser, _argv: object = None) -> None:
        seen.extend(name for action in parser._actions for name in action.option_strings)
        raise SystemExit(0)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
    with pytest.raises(SystemExit):
        importlib.import_module(f"krepis.{cli.module}").main([])
    assert set(seen) - {"-h", "--help"} == set(cli.inputs) | set(cli.other)


@pytest.mark.parametrize(("cli", "option"), TABLE, ids=IDS)
def test_no_broken_input_passes(
    cli: Cli, option: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good = documents(cli)
    schema = cli.inputs[option][1]
    mutations, missing = from_schema(schema, good[option]) if schema else (list(from_document(good[option])), set())
    assert not missing, "the fixture shows no value for these fields"

    passed: list[str] = []
    for label, content in FILE_BREAKS.items():
        case = tmp_path / label
        case.mkdir()
        if run(cli, {**good, option: content}, case) != 2:
            passed.append(f"file {label}")
    for label, mutate in mutations:
        broken = copy.deepcopy(good[option])
        mutate(broken)
        status, captured = run(cli, {**good, option: broken}, tmp_path), capsys.readouterr()
        if status == 0 or "OK:" in captured.out or _REJECTED in captured.out + captured.err:
            passed.append(label)
    assert not passed
    assert len(mutations) > 5


@pytest.mark.parametrize(("cli", "option"), TABLE, ids=IDS)
def test_no_message_quotes_a_rejected_value(
    cli: Cli, option: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good = documents(cli)
    quoted: list[str] = []
    # One change per kind of place: the rows of a list share it.
    kinds = {re.sub(r"\d+", "n", label): (label, change) for label, change in foreign_values(good[option])}
    for label, change in kinds.values():
        broken = copy.deepcopy(good[option])
        change(broken)
        status, captured = run(cli, {**good, option: broken}, tmp_path), capsys.readouterr()
        if status and any(str(name) in captured.out + captured.err for name in (_REJECTED, _REJECTED_NUMBER)):
            quoted.append(label)
    assert not quoted


def _symlink_out(root: Path) -> None:
    (root / "src/carved.py").unlink()
    (root / "src/carved.py").symlink_to("/etc/hostname")


def _directory(root: Path) -> None:
    (root / "src/carved.py").unlink()
    (root / "src/carved.py").mkdir()


#: Each way code can state an id that is not a literal argument. The first part
#: holds every form that binds a name, and the last line of each reads that name.
_READ = "\ncall(callsite_id=site)"
STATED = {
    **{form: code + _READ for form, code in {
        "constant": "site = 'stray'",
        "annotated": "site: str = 'stray'",
        "tuple target": "site, x = 'stray', 1",
        "starred target": "x, *site = 1, 'stray', 2",
        "unpacked": "site, x = pair('stray')",
        "walrus": "f(site := 'stray')",
        "walrus in a comprehension": "[site := 'stray' for x in y]",
        "augmented": "site = 'writer'\nsite += suffix",
        "deleted": "del site",
        "loop": "for site in ('writer', 'stray'): pass",
        "async loop": "async def f():\n    async for site in sites('stray'):\n        call(callsite_id=site)",
        "with": "with use('stray') as site: pass",
        "async with": "async def f():\n    async with use() as site: call(callsite_id=site)",
        "except": "try: pass\nexcept E as site: pass",
        "function": "def site(): return 'stray'",
        "async function": "async def site(): return 'stray'",
        "generator": "def site(): yield 'stray'",
        "class": "class site: name = 'stray'",
        "global": "site = 'writer'\ndef f():\n    global site\n    site = 'stray'",
        "nonlocal": "def f():\n    site = 'writer'\n    def g():\n        nonlocal site\n        site = 'stray'\n    call(callsite_id=site)",
        "match": "match x:\n    case site: pass",
        "match star": "match x:\n    case [*site]: pass",
        "match rest": "match x:\n    case {**site}: pass",
        "type alias": "type site = X",
        "type variable": "def f[site](x): call(callsite_id=site)",
        "type variable tuple": "def f[*site](x): call(callsite_id=site)",
        "parameter specification": "def f[**site](x): call(callsite_id=site)",
    }.items()},
    "local name": "def f():\n    site = 'stray'\n    call(callsite_id=site)",
    "parameter default": "def f(site='stray'):\n    call(callsite_id=site)",
    "keyword-only default": "def f(*, site='stray'):\n    call(callsite_id=site)",
    "class body behind a function's back": "site = 'stray'\ndef f():\n    class A: site = 'writer'\n    call(callsite_id=site)",
    "comprehension behind a function's back": "site = 'stray'\ndef f():\n    [site for site in x]\n    call(callsite_id=site)",
    "default from outside": "site = 'stray'\ndef f(site=site): call(callsite_id=site)",
    "class body in front of its method": "site = 'stray'\nclass A:\n    site = 'writer'\n    def f(self): call(callsite_id=site)",
    "starred on both sides": "*x, callsite_id = 'stray', *none",
    "decorator from outside": "site = 'stray'\n@at(callsite_id=site)\ndef f(site): pass",
    "call in a default": "site = 'stray'\ndef f(site, x=at(callsite_id=site)): pass",
    "names in a circle": "a = b or 'stray'\nb = a\ncall(callsite_id=b)",
    "a registered id, computed with too": "a = 'writer'\ncall(callsite_id=a)\ncall(callsite_id=str(a))\ncall(callsite_id=a)",
    "sum of names": "call(callsite_id=prefix + arm)",
    "lookup by get": "call(callsite_id={'a': 'stray'}.get(arm))",
    "conditional": "self.callsite_id = 'writer' if live else name or 'stray'",
    "subscript": "kw['callsite_id'] = 'stray'",
    "setdefault": "kw.setdefault('callsite_id', 'stray')",
    "option default": "parser.add_argument('--callsite-id', default='stray')",
    "with target": "with use() as self.callsite_id: pass",
    "match capture": "match x:\n    case callsite_id: pass",
    "augmented target": "self.callsite_id += suffix",
    "walrus value": "f(callsite_id=(site := 'stray'))",
    "comprehension": "[call(callsite_id=site) for site in ('writer', 'stray')]",
    "f-string": "call(callsite_id=f'writer-{arm}')",
    "percent": "call(callsite_id='stray-%s' % arm)",
    "format": "call(callsite_id='stray-{}'.format(arm))",
    "join": "call(callsite_id='-'.join(['stray', arm]))",
    "environment default": "call(callsite_id=os.environ.get('C', 'stray'))",
    "str": "call(callsite_id=str('stray'))",
    "bytes": "call(callsite_id=b'stray')",
    "field default": "class A:\n    callsite_id: str = field(default='stray')",
    "lookup": "SITES = {'a': 'stray'}\ncall(callsite_id=SITES[arm])",
}


def _parsed(code: str) -> Optional[ast.Module]:
    try:
        return ast.parse(code)
    except SyntaxError:  # newer than this Python
        return None


#: What happens to the checkout, or the --repo-root options that replace it.
ROOT_BREAKS: dict[str, Union[Callable[[Path], Any], list[str]]] = {
    "root missing": ["app=/nonexistent"],
    "root is a file": ["app=/etc/hostname"],
    "no directory": ["app="],
    "no name": ["=/"],
    "no separator": ["app"],
    "root given twice": ["app=/", "app=/"],
    "another repository": ["other=/etc"],
    "path too long": ["app=" + "a" * 5000],
    "empty": shutil.rmtree,
    "file missing": lambda root: (root / "src/carved.py").unlink(),
    "file is a directory": _directory,
    "file outside the root": _symlink_out,
    "one of two files missing": lambda root: (root / "src/prompts.py").unlink(),
    "no Python": lambda root: [path.rename(path.with_suffix(".txt")) for path in root.rglob("*.py")],
    "syntax error": lambda root: (root / "src/extra.py").write_text("def ("),
    "not UTF-8": lambda root: (root / "src/extra.py").write_bytes(b"\xff"),
    "too deep to parse": lambda root: (root / "src/extra.py").write_text("-" * 200_000 + "1"),
    "unregistered id": lambda root: (root / "src/extra.py").write_text("call(callsite_id='stray')"),
    "a removed function still called": lambda root: (root / "src/extra.sh").write_text("python -c 'ask_gone()'"),
    **{f"a removed function still named in {name}": lambda root, name=name: plant(root, {name: "ask_gone"})
       for name in ("bin/start", "Dockerfile", "app.service", "src/app.js", "schema.sql", "archive/old.py")},
    "a removed helper still called": lambda root: (root / "src/a.py").write_text("gone_helper()"),
    "a NUL byte in code": lambda root: (root / "src/a.py").write_bytes(b"\0"),
    "a second removed function still called": lambda root: (root / "docs.md").write_text("Use `Asker`."),
    "a removed function with a plain name still called": lambda root: (root / "src/a.py").write_text(
        "from gone import (\n    run,\n)"),
    "a removed function with a plain name still defined": lambda root: (root / "src/gone.py").write_text("run = 1"),
    "a file that may name a removed function is unreadable": lambda root: (root / "a.md").write_bytes(b"\xff"),
    **{f"unregistered id: {form}": lambda root, code=code: (root / "src/extra.py").write_text(code)
       for form, code in STATED.items() if _parsed(code)},
    "stale grandfathered id": lambda root: (root / "src/writer.py").write_text(""),
    "delegated registry missing": lambda root: (root / "callsites.yaml").unlink(),
    "delegated registry empty": lambda root: (root / "callsites.yaml").write_text("callsites: []"),
    "delegated registry renamed": lambda root: (root / "callsites.yaml").write_text("sites: [{id: delegated-site}]"),
    "a broken Git folder inside another repository": lambda root: (_track(root.parent), (root / ".git").mkdir()),
}


def _track(root: Path) -> None:
    for command in (["init", "-q"], ["add", "-A"]):
        subprocess.run(["git", *command], cwd=root, check=True)


@pytest.mark.parametrize("name", ROOT_BREAKS)
def test_no_broken_repository_passes(name: str, tmp_path: Path) -> None:
    cli = next(cli for cli in CLIS if cli.trees)
    change = ROOT_BREAKS[name]
    if isinstance(change, list):
        assert run(cli, documents(cli), tmp_path, change) == 2
        return
    root = plant(tmp_path / "app", cli.trees["app"])
    change(root)
    root.mkdir(exist_ok=True)
    assert run(cli, documents(cli), tmp_path, [f"app={root}"]) != 0


#: How a file may still name a removed ``src/jobs/worker.py``, by the word the finding prints.
STARTS = {
    "its path": ("python /srv/src/jobs/worker.py", "src/jobs/worker.py"),
    "its name": ("python worker.py", "worker.py"),
    "a unit": ("ExecStart=/usr/bin/python3 -m src.jobs.worker", "jobs.worker"),
    "a short unit": ("ExecStart=/usr/bin/python3 -m worker", "worker"),
    "a unit in a list": ('command: ["python", "-m", "worker"]', "worker"),
    "import": ("import os as o, worker", "worker"),
    "import from it": ("from .worker import go", "worker"),
    "import from below it": ("from worker.parts import go", "worker"),
    "import it from its package": ("from src.jobs import other, worker", "worker"),
    "import in brackets": ("from src.jobs import (\n    other,\n    worker,\n)", "worker"),
    "import in brackets after a comment": ("from src.jobs import (\n    other,  # (was here)\n    worker,\n)", "worker"),
    "import on a continued line": ("from src.jobs import other, \\\n    worker", "worker"),
    "a unit in a YAML list": ('- "-m"\n- "worker"', "worker"),
    "import on the next line": ("from src.jobs import \\\n    worker", "worker"),
}


@pytest.mark.parametrize("name", STARTS)
@pytest.mark.parametrize("function", ["run", "run_all", "Runner"])
def test_a_removed_file_is_searched_whatever_its_function_is_called(
    name: str, function: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    line, word = STARTS[name]
    # The unit, a config and a page share the module's name; none of them is the module.
    sources = {"units/worker.service": line, "conf/worker.yaml": "", "worker/README.md": ""}
    assert _removal(tmp_path, "src/jobs/worker.py", function, sources) == 1
    assert f"'{word}'" in capsys.readouterr().out


def _removal(tmp_path: Path, file: str, function: str, sources: dict[str, str]) -> int:
    """The status when a retired row names this file and function."""
    cli = next(cli for cli in CLIS if cli.trees)
    docs = documents(cli)
    docs["--registry"]["callsites"][3].update(file=file, function=function)
    root = plant(tmp_path / "app", {**cli.trees["app"], **sources})
    return run(cli, docs, tmp_path, [f"app={root}"])


@pytest.mark.parametrize(("file", "function", "sources", "status", "words"), [
    ("src/gone.py", "run", {"a.py": "\nfrom app import gone"}, 1,
     "still names ['gone'], gone with the removal of gone, on lines [2]"),
    ("src/gone.py", "run", {"a.md": "The worker is gone. Its import has gone. Use -max gone."}, 0, "OK"),
    ("src/old_job.py", "run", {"a.md": "Uses old_job."}, 1, "['old_job']"),
    ("src/gone/__init__.py", "run", {"src/a.py": "from src.gone import run"}, 1, "'src.gone'"),
    ("src/gone/__init__.py", "run", {"a.md": "See __init__.py."}, 0, "OK"),
    ("gone.py", "run", {"a.md": "The worker is gone."}, 0, "OK"),
    ("planned.py", "run", {"a.md": "As planned."}, 2, "no file to look for"),
    (".", "run", {}, 2, "no file to look for"),
    ("src/gone/__main__.py", "run_all", {"app.service": "ExecStart=python -m gone"}, 1, "['gone']"),
    ("bin/planned.py", "run_all", {"app.service": "ExecStart=/srv/app/bin/planned.py"}, 1, "['bin/planned.py']"),
    ("bin/planned.py", "run_all", {"a.py": "from src import planned\nopen('planned.py')"}, 0, "OK"),
    ("bin/job", "run", {"bin/job": "run() {"}, 1, "['run']"),
    ("src/planned.py", "run", {}, 0, "OK"),
    ("src/a.py", "run", {"src/a.py": "def ("}, 2, "removal of gone: app/src/a.py cannot be parsed"),
    ("n/a", "ask_gone", {"src/a.py": "ask_gone()"}, 1, "['ask_gone']"),
    ("n/a", "ask_gone / run", {}, 2, "names no function of its own, or only a plain word and no file"),
    ("src/gone.py", "shared_helper", {}, 2, "names no function of its own, or only a plain word and no file"),
], ids=["its module", "a one-word module in prose", "a module of two words", "its package", "another package",
        "a file at the top", "one with another file of that name", "the checkout itself", "a package that is run", "its path, with another file of that name", "another file of that name",
        "a script that still defines it", "a kept file that only calls another run", "a kept file beyond the parser",
        "no file", "a plain name without a file", "only a shared helper"])
def test_a_removal_is_searched_by_what_the_row_names(
    file: str, function: str, sources: dict[str, str], status: int, words: str, tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _removal(tmp_path, file, function, sources) == status
    captured = capsys.readouterr()
    assert words in captured.out + captured.err


def test_a_submodule_is_another_repository(tmp_path: Path) -> None:
    cli = next(cli for cli in CLIS if cli.trees)
    root = plant(tmp_path / "app", {**cli.trees["app"], "vendor/other/a.py": "ask_gone()"})
    name = ["-c", "user.name=a", "-c", "user.email=a@example.com"]
    _track(root / "vendor/other")
    subprocess.run(["git", *name, "commit", "-qm", "a"], cwd=root / "vendor/other", check=True)
    _track(root)
    assert run(cli, documents(cli), tmp_path, [f"app={root}"]) == 0
    (root / "link").symlink_to("nowhere")
    _track(root)
    assert run(cli, documents(cli), tmp_path, [f"app={root}"]) == 2


def test_a_registry_kept_in_the_checkout_does_not_accuse_itself(tmp_path: Path) -> None:
    cli = next(cli for cli in CLIS if cli.trees)
    plant(tmp_path, cli.trees["app"])
    assert run(cli, documents(cli), tmp_path, [f"app={tmp_path}"]) == 0
def test_every_form_that_binds_a_name_has_a_case() -> None:
    """The docstring of a syntax node is its grammar: a form that Python gains fails here until STATED has it."""
    followed_nowhere = {"arg.arg", "alias.name", "alias.asname"}
    bind_nothing = {"Name.id", "Attribute.attr", "keyword.arg", "ImportFrom.module", "MatchClass.kwd_attrs"}
    forms = {
        f"{name}.{field}" for name, kind in vars(ast).items() if re.match(rf"{name}\(", getattr(kind, "__doc__", None) or "")
        for field in re.findall(r"identifier[?*]? (\w+)|$", kind.__doc__)
        + re.findall(r"expr[?*]? (targets?|optional_vars)\b|$", kind.__doc__) if field
    }
    cases = {
        f"{type(node).__name__}.{field}" for code in STATED.values() for node in ast.walk(_parsed(code) or ast.Pass())
        for field, value in ast.iter_fields(node) if value
    }
    assert {"FunctionDef.name", "Global.names", "withitem.optional_vars"} <= forms
    assert not forms - cases - followed_nowhere - bind_nothing


def test_a_checkout_is_listed_by_its_own_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli = next(cli for cli in CLIS if cli.trees)
    root = plant(tmp_path / "app", cli.trees["app"])
    _track(root)
    (root / "untracked.py").write_text("def (")
    monkeypatch.setenv("GIT_INDEX_FILE", str(tmp_path / "another index"))
    assert run(cli, documents(cli), tmp_path, [f"app={root}"]) == 0


# ── The boundary itself ─────────────────────────────────────────────────────


@pytest.mark.parametrize("error", [RecursionError, MemoryError, OSError, KeyError, RuntimeError])
def test_a_crash_is_exit_2_names_only_its_type_and_keeps_findings(
    error: type[Exception], capsys: pytest.CaptureFixture[str]
) -> None:
    def check(ledger: boundary.Ledger) -> None:
        ledger.owe("row")
        ledger.expect("row", False, "row is wrong")
        raise error("sk-secret")

    assert boundary.run_check("rows", check) == 2
    captured = capsys.readouterr()
    assert "FINDING: row is wrong" in captured.out
    assert f"UNMEASURED: {error.__name__} at " in captured.err
    assert "sk-secret" not in captured.out + captured.err


@pytest.mark.parametrize(("steps", "status"), [
    ([], 2),
    ([("owe", "a")], 2),
    ([("owe", "a"), ("expect", "a", True, "")], 0),
    ([("owe", "a"), ("expect", "a", False, "wrong")], 1),
    ([("owe", "a"), ("expect", "a", False, "wrong"), ("owe", "b")], 2),
    ([("owe", "a"), ("expect", "a", True, ""), ("leave", "a", "half read")], 2),
    ([("owe", "a"), ("waive", "a", "declared")], 2),
    ([("owe", "a"), ("owe", "a")], 2),
    ([("expect", "never owed", True, "")], 2),
], ids=["nothing owed", "forgotten", "compared", "finding", "finding and forgotten",
        "partly read", "only waived", "given twice", "never owed"])
def test_only_a_comparison_settles_an_owed_item(steps: list[tuple[Any, ...]], status: int) -> None:
    def check(ledger: boundary.Ledger) -> None:
        for name, *args in steps:
            getattr(ledger, name)(*args)

    assert boundary.run_check("items", check) == status


@pytest.mark.parametrize("text", [
    'key: "sk-secret\n', "a: [sk-secret, : }", "!sk-secret x", "models: sk-secret", "sk-secret: 1\nsk-secret: 2",
])
def test_an_input_error_never_quotes_a_value(text: str) -> None:
    with pytest.raises(boundary.InputError) as exc:
        boundary.parse("file", text, ModelRegistryDocument)
    assert "sk-secret" not in str(exc.value)


@pytest.mark.parametrize(("status", "problem"), [(302, "HttpRetryError from TooManyRedirects at "), (404, "HTTP 404"), (500, "HTTP 500")])
def test_fetch_refuses_redirects_and_never_quotes_the_answer(
    monkeypatch: pytest.MonkeyPatch, status: int, problem: str
) -> None:
    asked: list[str] = []

    class Answers(requests.adapters.HTTPAdapter):
        def send(self, request: requests.PreparedRequest, **_: Any) -> requests.Response:  # type: ignore[override]
            asked.append(str(request.url))
            response = requests.Response()
            response.status_code, response.reason, response.url = status, "sk-secret", str(request.url)
            response.headers["Location"] = "https://elsewhere.example.com/"
            response._content, response.request = b"sk-secret", request
            response.raw = None
            return response

    monkeypatch.setattr(requests.sessions, "HTTPAdapter", Answers)
    monkeypatch.setattr(boundary, "request_with_retry", lambda url, **kw: _once(url, **kw))
    with pytest.raises(boundary.InputError) as exc:
        boundary.fetch_text("https://example.com/prices")
    assert str(exc.value).startswith(f"https://example.com/prices: {problem}")
    assert asked == ["https://example.com/prices"]


def _once(url: str, **kwargs: Any) -> requests.Response:
    from krepis.http_retry import request_with_retry
    return request_with_retry(url, max_attempts=1, **kwargs)


def test_native_metadata_matches_the_released_wire_contract() -> None:
    contract = json.loads((Path(boundary.__file__).parent / "native_entry_schema.json").read_text())
    assert set(NativeMetadata.model_fields) == set(contract["required"]) == set(contract["properties"])
