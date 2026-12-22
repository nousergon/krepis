"""Validate a callsite registry, and audit the source code its rows describe.

:class:`krepis.callsite_registry.CallsiteRegistryDocument` already refuses a
wrong shape or fields that contradict each other. This check adds the rules
that need the model registry, the operator's policy (``--inputs``, a
:class:`CallsiteInputs` document), the shrink-only ``--necessity-baseline`` and
today's date.

``--repo-root REPO=DIR``, once per repository, turns on the source audit. Every
row that names a file must then have its repository's checkout and every file
it names, and every ``callsite_id`` that repository's ``.py`` files state must
have a row. Test files are skipped: a ``test``, ``tests`` or ``testing``
folder, ``test_*.py``, ``*_test.py`` and ``conftest.py``. An id is read where
the code states it, as :func:`_emitted_ids` lists. One that arrives through a
parameter, an import, a positional argument, a pair in a list, or an attribute
or call whose parts state no text is not followed. No file may still name what
a retired row's ``function`` names, or the row's file once it is gone, unless
that line or the one above carries ``retired-callsite-guard``: a test of the
removal. Every file is searched, but for the registry itself, a file with a NUL
byte and a Git submodule. A repository without a checkout, a checkout without
Python source, a file that cannot be parsed and an id computed from text are
unexamined, never clean. Without ``--repo-root`` the run says that no source
was audited. Exit status follows :mod:`krepis._registry_check`.
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import shutil
import subprocess
from collections.abc import Iterable, Iterator
from datetime import date, datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Annotated, Dict, List, Optional, Set, Tuple, Union, cast

from pydantic import BaseModel, ConfigDict, Field

from ._registry_check import InputError, Ledger, load, run_check
from .callsite_registry import CallsiteId, CallsiteRegistryDocument, CallsiteRow, ExecutionHost
from .model_registry import ModelRegistryDocument, Name, SchemaVersion, Strict, Text
from .safe_errors import failure, start_logging

#: Emitted when the caller names no call site; it is not one.
_UNNAMED_CALLSITE = "unknown"
_RETIRED_GUARD = "retired-callsite-guard"
#: The value of a name that states no id itself.
_NOTHING = ast.Constant(None)
#: The fields of a syntax node that hold text but bind no name.
_NOT_BOUND = {"value", "attr", "arg", "module"}
#: A year, or two numbers around a third: text that may be a date.
_DATE_LIKE = re.compile(r"(?<!\d)(?:19|20)\d\d(?:\d{4})?(?!\d)|\d[-/]\d+[-/]\d")


class CallsiteInputs(Strict):
    """The operator's policy for call sites."""

    schema_version: SchemaVersion
    #: Repositories that may use the ``openrouter`` provider without a carve-out.
    openrouter_exempt_repositories: List[Name]
    #: Providers that serve call sites but have no model registry row.
    extra_providers: List[Name]
    #: Hosts where a custody detector runs, and hosts that reach a local proxy.
    custodial_hosts: List[ExecutionHost]
    proxy_reachable_hosts: List[ExecutionHost]
    #: Hosts whose rows must name the concrete resource they run on.
    target_required_hosts: List[ExecutionHost]
    compelled_enabled: bool
    #: Repository -> its own callsite registry, a path inside the checkout.
    delegated_registries: Dict[Name, Name]
    #: Repository -> emitted id that has no row yet -> why. It only shrinks.
    grandfathered_ids: Dict[Name, Dict[Name, Text]]
    #: Helpers that a retired row's ``function`` names and live code still uses.
    shared_symbols: List[Name]


class NecessityBaseline(Strict):
    """Active rows that may still lack an ``inference_necessity`` record."""

    schema_version: SchemaVersion
    generated_from: Name
    unrecorded_ids: List[CallsiteId]


class _DelegatedRow(BaseModel):
    model_config = ConfigDict(strict=True)
    id: Name


class _DelegatedRegistry(BaseModel):
    """The one part of another repository's registry this check reads."""

    model_config = ConfigDict(strict=True)
    callsites: Annotated[
        Union[Dict[Name, Dict[str, object]], List[_DelegatedRow]], Field(min_length=1)
    ]


# ── The rows ────────────────────────────────────────────────────────────────


def _check_row(ledger: Ledger, row: CallsiteRow, registry: ModelRegistryDocument, policy: CallsiteInputs) -> None:
    def expect(agrees: bool, finding: str) -> None:
        _ = ledger.expect(row.id, agrees, f"callsite {row.id}: {finding}")

    providers = {"litellm", "none", *policy.extra_providers, *(model.provider for model in registry.models)}
    if registry.native_registry is not None:
        providers |= {model.provider for model in registry.native_registry.models}
    expect(row.provider in providers, "provider is neither in the model registry nor in extra_providers")
    expect(row.model_group in ("none", *registry.model_groups), "model_group is not in the model registry")
    if row.pinned_model is not None:
        expect(row.pinned_model in {name for model in registry.models for name in (model.id, model.model)},
               "pinned_model is not in the model registry")
    needs_carveout = row.provider == "openrouter" and row.repo not in policy.openrouter_exempt_repositories
    expect(needs_carveout == (row.openrouter_carveout is not None),
           "openrouter_carveout belongs to a row on the openrouter provider outside the exempt repositories")

    dlp, live = row.dlp_coverage, row.status != "retired"
    if dlp.proxy_port is not None:
        expect(dlp.execution_host in policy.proxy_reachable_hosts,
               f"claims a local scanning proxy on {dlp.execution_host}, which cannot reach one")
    if live:
        expect(dlp.execution_host not in policy.target_required_hosts or dlp.execution_target is not None,
               f"dlp_coverage.execution_target must name what runs on {dlp.execution_host}")
        expect(dlp.tier != "custodial" or dlp.execution_host in policy.custodial_hosts,
               f"no custody detector runs on {dlp.execution_host}")
        expect(dlp.tier != "compelled" or policy.compelled_enabled, "the compelled tier is not enabled")

    today = datetime.now(timezone.utc).date()
    deadlines = {
        "openrouter_carveout.reexam": row.openrouter_carveout and row.openrouter_carveout.reexam,
        "inference_necessity.reexam": row.inference_necessity and row.inference_necessity.reexam,
        "unpin_trigger": _as_date(ledger, row),
        "dlp_coverage.establish_by": dlp.establish_by if live and dlp.execution_host == "unknown" else None,
        "dlp_coverage.reexam": dlp.reexam if live and dlp.exempt else None,
    }
    for name, due in deadlines.items():
        if due is not None:
            expect(due >= today, f"{name} lapsed on {due}; measure again before setting a new date")


def _as_date(ledger: Ledger, row: CallsiteRow) -> Optional[date]:
    trigger = row.unpin_trigger
    if isinstance(trigger, str):
        try:
            return date.fromisoformat(trigger.strip())
        except ValueError:
            if _DATE_LIKE.search(trigger):
                ledger.leave(row.id, "unpin_trigger seems to hold a date; write only YYYY-MM-DD, or a condition without one")
            return None
    return trigger


def _check_baseline(ledger: Ledger, rows: List[CallsiteRow], path: Path, registry: Path) -> None:
    baseline = load(path, NecessityBaseline)
    source = PurePosixPath(baseline.generated_from).parts
    if registry.resolve().parts[-len(source):] != source:
        raise InputError(path, "generated_from does not name the registry being checked")
    unrecorded = {row.id for row in rows if row.status == "active" and row.inference_necessity is None}
    for row in rows:
        _ = ledger.expect(row.id, row.id not in unrecorded or row.id in baseline.unrecorded_ids,
                          f"callsite {row.id}: a new active row needs an inference_necessity record")
    ledger.owe("necessity baseline")
    stale = [number for number, name in enumerate(baseline.unrecorded_ids, 1) if name not in unrecorded]
    _ = ledger.expect("necessity baseline", not stale, f"necessity baseline: delete entries {stale}, which are settled or name no row")


# ── The source audit ────────────────────────────────────────────────────────


def repo_roots(pairs: Iterable[str]) -> Dict[str, Path]:
    """Parse repeated ``REPO=DIR`` options."""
    roots: Dict[str, Path] = {}
    for number, pair in enumerate(pairs, 1):
        repo, _, directory = pair.partition("=")
        root = Path(directory)
        if not repo or not directory or repo in roots or not root.is_dir():
            raise InputError("--repo-root", f"option {number} must be REPO=DIR, an existing directory, once per repository")
        roots[repo] = root.resolve()
    return roots


def source_files(root: Path) -> List[Path]:
    """Every tracked file of a checkout, or every file of an exported tree."""
    if (root / ".git").exists():
        # Neither a folder above nor Git's own variables may answer for this one.
        environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        listing = subprocess.run(
            [shutil.which("git") or "git", f"--git-dir={root / '.git'}", "ls-files", "-s", "-z"],
            capture_output=True, check=True, timeout=60, env=environment, cwd=root,
        ).stdout
        # "<mode> <hash> <stage>\t<path>"; mode 160000 is a submodule, another repository.
        entries = [entry.split(b"\t", 1) for entry in listing.split(b"\0") if entry]
        return [root / os.fsdecode(name) for mode, name in entries if not mode.startswith(b"160000")]

    def refuse(error: OSError) -> None:
        raise error

    return [
        Path(directory) / name
        for directory, _, names in os.walk(root, onerror=refuse) for name in sorted(names)
    ]


def _is_test(path: Path) -> bool:
    return (
        not {"tests", "test", "testing"}.isdisjoint(path.parts[:-1])
        or path.name.startswith("test_") or path.name.endswith("_test.py") or path.name == "conftest.py"
    )


def _is_id(name: object) -> bool:
    return isinstance(name, str) and name.lower().replace("-", "_").endswith("callsite_id")


class _Scope:
    """The names one part of a module binds, each with every value it is given.

    A function's own names hide the outer ones. Those of a *loose* scope, a class
    or a comprehension, may not reach the code that reads them, so both count.
    """

    def __init__(self, parent: Optional[_Scope] = None, function: str = "", loose: bool = False) -> None:
        self.parent: Optional[_Scope] = parent
        self.function: str = function
        self.loose: bool = loose
        self.names: Dict[str, List[Tuple[ast.AST, _Scope]]] = {}

    def chain(self) -> Iterator[_Scope]:
        scope: Optional[_Scope] = self
        while scope is not None:
            yield scope
            scope = scope.parent

    def values(self, name: str) -> List[Tuple[ast.AST, _Scope]]:
        found: List[Tuple[ast.AST, _Scope]] = []
        for scope in self.chain():
            found += scope.names.get(name, [])
            if name in scope.names and not scope.loose:
                break
        return found


def _target_name(target: ast.AST) -> object:
    """What an assignment sets: a name, an attribute, or the key in ``x["key"]``."""
    if isinstance(target, ast.Subscript):
        return target.slice.value if isinstance(target.slice, ast.Constant) else None
    return getattr(target, "id", getattr(target, "attr", None))


def _resolved(tree: ast.AST) -> Dict[ast.AST, ast.AST]:
    """Each assignment target and parameter whose value can be read, with that value."""
    found: Dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        pairs: List[Tuple[ast.AST, Optional[ast.AST]]] = []
        if isinstance(node, ast.Assign):
            pairs = [(target, node.value) for target in node.targets]
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)):
            pairs = [(node.target, node.value or _NOTHING)]
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            pairs = [(node.target, node.iter)]
        elif isinstance(node, ast.arguments):
            named = [*node.posonlyargs, *node.args]
            pairs = [*zip(reversed(named), reversed(node.defaults)), *zip(node.kwonlyargs, node.kw_defaults)]
        while pairs:
            target, value = pairs.pop()
            if isinstance(target, (ast.Tuple, ast.List)):
                paired = (isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(target.elts)
                          and not any(isinstance(part, ast.Starred) for part in value.elts))
                pairs += zip(target.elts, cast(ast.Tuple, value).elts if paired else [value] * len(target.elts))
            elif value is not None:
                found[target] = value
    return found


def _bindings(node: ast.AST, resolved: Dict[ast.AST, ast.AST]) -> List[Tuple[object, ast.AST]]:
    """Every name a node binds, with its value.

    A parameter and an import bind a value stated elsewhere. Any other form that
    is not resolved is unexamined, so a form nobody thought of is too: whatever
    name a node holds counts as bound, unless ``_NOT_BOUND`` lists its field.
    """
    unexamined = ast.JoinedStr([], lineno=getattr(node, "lineno", 0))
    if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
        binds = isinstance(node.ctx, ast.Store) or isinstance(node, ast.Name) and isinstance(node.ctx, ast.Del)
        return [(_target_name(node), resolved.get(node, unexamined))] if binds else []
    if isinstance(node, ast.arg):
        return [(node.arg, resolved.get(node, _NOTHING))]
    if isinstance(node, ast.alias):
        return [((node.asname or node.name).split(".")[0], _NOTHING)]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return [(node.name, _NOTHING)]  # and what it returns
    if isinstance(node, ast.NamedExpr):
        return [(node.target.id, node.value)]
    fields = [cast(object, value) for name, value in ast.iter_fields(node) if name not in _NOT_BOUND]
    return [(name, unexamined) for value in fields
            for name in (cast("List[object]", value) if isinstance(value, list) else [value]) if isinstance(name, str)]


def _given(tree: ast.AST) -> Iterator[Tuple[ast.AST, _Scope]]:
    """Every value the code gives to a ``callsite_id``, with the scope to read it in."""
    resolved, todo = _resolved(tree), [(tree, _Scope())]
    while todo:
        node, scope = todo.pop()
        given, outside = _bindings(node, resolved), scope
        within = scope.chain() if isinstance(node, (ast.Global, ast.Nonlocal, ast.NamedExpr)) else [scope]
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            scope = _Scope(scope, getattr(node, "name", ""))
        elif isinstance(node, (ast.ClassDef, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            scope = _Scope(scope, loose=True)
        elif isinstance(node, (ast.arg, ast.arguments)) and scope.parent is not None:
            outside = scope.parent  # a default is read where the function is defined
        elif isinstance(node, (ast.Return, ast.Yield, ast.YieldFrom)) and scope.parent is not None:
            given, within = [(scope.function, node.value or _NOTHING)], [scope.parent]
        for target in within:
            for name, value in given:
                target.names.setdefault(str(name), []).append((value, outside))
        if isinstance(node, ast.Dict):
            given = [(key.value, value) for key, value in zip(node.keys, node.values) if isinstance(key, ast.Constant)]
        elif isinstance(node, ast.Call):
            # setdefault("callsite_id", value), add_argument("--callsite-id", default=value)
            defaults = [keyword.value for keyword in node.keywords if keyword.arg == "default"]
            given = [(key.value, value) for index, key in enumerate(node.args) if isinstance(key, ast.Constant)
                     for value in (*node.args[index + 1:index + 2], *defaults)]
        elif isinstance(node, ast.keyword):
            given = [(node.arg, node.value)]
        yield from ((value, outside) for name, value in given if _is_id(name))
        for child in ast.iter_child_nodes(node):
            decorates = child in getattr(node, "decorator_list", [])
            defaults_to = isinstance(node, ast.arguments) and isinstance(child, ast.expr)
            todo.append((child, outside if decorates or defaults_to else scope))


def _emitted_ids(source: str) -> List[Tuple[int, Optional[str]]]:
    """The line and text of every id the code gives to a name ending in ``callsite_id``.

    The name may be a keyword, a parameter with a default, a dict key, an option,
    a function that returns it or an assignment's target. A plain name stands for
    every value its function or module gives it. An expression that computes with
    text or with an unexamined name is marked None, except where the text is a
    key (``row["id"]``) or a field's description.
    """
    found: Set[Tuple[int, Optional[str]]] = set()
    read: Set[Tuple[str, int, bool]] = set()
    # An expression, its scope, and the line of the expression that computes with it.
    todo = [(value, scope, 0) for value, scope in [*_given(ast.parse(source))]]
    while todo:
        value, scope, line = todo.pop()
        if isinstance(value, ast.Name):
            name = (value.id, id(scope), line > 0)
            if name not in read:
                read.add(name)
                todo += [(given, where, line) for given, where in scope.values(value.id)]
        elif isinstance(value, ast.Constant):
            if value.value and isinstance(value.value, (str, bytes)):
                found.add((line or value.lineno, value.value if isinstance(value.value, str) and not line else None))
        elif isinstance(value, (ast.IfExp, ast.BoolOp)):
            parts = [value.body, value.orelse] if isinstance(value, ast.IfExp) else value.values
            todo += [(part, scope, line) for part in parts]
        else:
            line, inner = line or cast(int, getattr(value, "lineno", 0)), [*ast.iter_child_nodes(value)]
            if isinstance(value, (ast.JoinedStr, ast.BinOp)):
                found.add((line, None))
            elif isinstance(value, ast.Subscript):
                inner = [] if _is_id(_target_name(value)) else [value.value]
            elif isinstance(value, ast.Call) and _target_name(value.func) == "get" and value.args:
                key, *rest = value.args
                inner = rest if isinstance(key, ast.Constant) and _is_id(key.value) else [value.func, *rest]
            elif isinstance(value, ast.keyword) and value.arg == "description":
                inner = []
            todo += [(part, scope, line) for part in inner]
    return sorted(found, key=lambda place: place[0])


def _check_files(ledger: Ledger, row: CallsiteRow, roots: Dict[str, Path]) -> None:
    item = f"source of {row.id}"
    ledger.owe(item)
    if not row.paths:
        ledger.waive(item, "the row declares no file")
        return
    root = roots.get(row.repo)
    if root is None:
        ledger.leave(item, "its repository has no --repo-root")
        return
    present = {name: _inside(root, name) and (root / name).is_file() for name in row.paths}
    removed = row.status == "retired" and not any(present.values())
    missing = [number for number, found in enumerate(present.values(), 1) if not found]
    _ = ledger.expect(item, removed or not missing, f"callsite {row.id}: its repository has no file at entry {missing} of its file field")


def _inside(root: Path, name: str) -> bool:
    return root in (root / name).resolve().parents


def _retired_names(row: CallsiteRow, shared: Iterable[str]) -> List[str]:
    """The names a retired row's ``function`` declares as its own.

    ``a / b -> c`` declares ``a`` and ``b``; ``c`` is what they called, often in
    words, so only an underscore makes it a name.
    """
    declared, *called = re.split("→|->", row.function)
    names = set(re.findall(r"[^\W\d]\w*", declared))
    names |= {name for text in called for name in re.findall(r"[^\W\d]\w*", text) if "_" in name}
    return sorted(names - set(shared))


def _bound(source: str, name: str) -> List[Tuple[int, str]]:
    """Where a Python file defines, assigns or imports *name*."""
    return [
        (cast(int, getattr(node, "lineno", 0)), name) for node in ast.walk(ast.parse(source))
        if name in (getattr(node, "name", None), getattr(node, "asname", None))
        or (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id == name)
    ]


def _unit(path: Union[Path, PurePosixPath]) -> Tuple[str, ...]:
    """The parts of the Python module or package that a file holds."""
    whole = path.name in ("__init__.py", "__main__.py")
    return path.parent.parts if whole else (*path.parent.parts, path.stem)


class _Removal:
    """What to look for once a row is retired.

    A plain word such as ``run`` is everywhere, so it is looked for only as a
    definition in the row's file. A file that is gone may be named by its path,
    its last two parts with a dot, its file name or its module. The last two
    count only if no file here still has that name, and one without ``.``, ``_``
    or ``-`` only after ``-m`` or in an import: elsewhere it may be any word.
    """

    def __init__(self, row: CallsiteRow, root: Path, files: Iterable[Path], shared: Iterable[str]) -> None:
        names = _retired_names(row, shared)
        plain = {name for name in names if "_" not in name and name == name.lower()}
        kept = {name for name in row.paths if (root / name).is_file()}
        alive = {name for path in files for name in (path.name, *_unit(path)[-1:])}
        self.item: str = f"removal of {row.id}"
        self.defined: Dict[str, List[str]] = {name: sorted(plain) for name in kept}
        words = {name: re.escape(name) for name in names if name not in plain}
        for path in [PurePosixPath(name) for name in row.paths if name not in kept]:
            unit = _unit(path)
            words.update({name: re.escape(name) for name in (str(path), ".".join(unit[-2:])) if len(unit) > 1})
            for name in {path.name, *unit[-1:]} - alive - {"", "__init__.py", "__main__.py"}:
                word = re.escape(name)
                words[name] = word if re.search(r"[._-]", name) else (
                    rf"""-m[\s"',]*(?:[\w.]+\.)?{word}|from\s+(?:[\w.]*\.)?{word}(?:\.[\w.]+)?\s+import"""
                    rf"""|import[\s\\]*(?:\((?:[^)]*\W)?|(?:[\w.]+(?:\s+as\s+\w+)?\s*,\s*)*(?:[\w.]+\.)?){word}""")
        file_known = bool(kept) or len(words) > len({*names} - plain)
        self.complete: bool = bool(names) and (not plain or file_known)
        self.words: Dict[str, re.Pattern[str]] = {name: self._whole(word) for name, word in words.items()}

    @staticmethod
    def _whole(word: str) -> re.Pattern[str]:
        return re.compile(rf"(?<!\w)(?:{word})(?!\w)")

    def uses(self, where: str, text: str) -> List[Tuple[int, str]]:
        """The line and word of every use in one file, but for a guarded test of the removal."""
        words, found, lines = dict(self.words), cast("List[Tuple[int, str]]", []), text.split("\n")
        for name in self.defined.get(where, []):
            if where.endswith(".py"):
                found += _bound(text, name)
            else:
                words[name] = self._whole(re.escape(name))
        for name, pattern in words.items():
            if name not in text:
                continue
            for match in pattern.finditer(text):
                number = text.count("\n", 0, match.end())
                if not any(_RETIRED_GUARD in line for line in lines[max(number - 1, 0):number + 1]):
                    found.append((number + 1, name))
        return found


def _check_ids(ledger: Ledger, item: str, where: str, source: str, known: Set[str]) -> Set[str]:
    """Compare the ids one Python file states with the known ones, and return them."""
    try:
        ids = _emitted_ids(source)
    except Exception as exc:  # also RecursionError and MemoryError from the parser
        ledger.leave(item, f"{where} cannot be parsed: {failure(exc)}")
        return set()
    built = [line for line, name in ids if name is None]
    if built:
        ledger.leave(item, f"{where} computes a callsite id from text on lines {built}; state it whole")
    strays = [line for line, name in ids if name is not None and name not in known]
    _ = ledger.expect(item, not strays, (
        f"{where} emits a callsite id with no row on lines {strays}: its spend and traces join to nothing"))
    return {name for _, name in ids if name is not None}


def _check_repository(
    ledger: Ledger, repo: str, root: Path, rows: List[CallsiteRow], policy: CallsiteInputs, registry: Path
) -> None:
    item = f"repository {repo}"
    ledger.owe(item)
    known = {row.id for row in rows} | {_UNNAMED_CALLSITE}
    if repo in policy.delegated_registries:
        manifest = policy.delegated_registries[repo]
        if not _inside(root, manifest):
            raise InputError(f"delegated_registries.{repo}", "the path leaves the checkout")
        try:
            delegated = load(root / manifest, _DelegatedRegistry).callsites
        except InputError as exc:
            raise InputError(f"delegated_registries.{repo}", "names no readable callsite registry") from exc
        known |= set(delegated) if isinstance(delegated, dict) else {row.id for row in delegated}
    allowed = policy.grandfathered_ids.get(repo, {})
    emitted: set[str] = set()
    try:
        files = source_files(root)
    except (OSError, subprocess.SubprocessError) as exc:
        ledger.leave(item, f"its files cannot be listed: {failure(exc)}")
        return
    removals: List[_Removal] = []
    for row in rows:
        if row.repo == repo and row.status == "retired":
            removal = _Removal(row, root, files, policy.shared_symbols)
            if removal.complete:
                removals.append(removal)
            else:
                ledger.leave(removal.item, "the row names no function of its own, or only a plain word and no file to look for")
    code = {path for path in files if path.suffix == ".py" and not _is_test(path.relative_to(root))}
    if not code:
        ledger.leave(item, "no Python source was found")
    for path in files:
        where = path.relative_to(root).as_posix()
        try:
            data = path.read_bytes()
            if b"\0" in data and path not in code:
                continue
            text = data.decode("utf-8")
        except Exception as exc:
            for name in [removal.item for removal in removals] + [item] * (path in code):
                ledger.leave(name, f"{repo}/{where} cannot be read: {failure(exc)}")
            continue
        if path in code:
            emitted |= _check_ids(ledger, item, f"{repo}/{where}", text, {*known, *allowed})
        for removal in removals if path != registry.resolve() else []:
            try:
                uses = removal.uses(where, text)
            except Exception as exc:  # beyond the parser
                ledger.leave(removal.item, f"{repo}/{where} cannot be parsed: {failure(exc)}")
                continue
            _ = ledger.expect(removal.item, not uses, (
                f"{repo}/{where} still names {sorted({word for _, word in uses})}, gone with the {removal.item},"
                f" on lines {sorted({line for line, _ in uses})[:5]}"))
    if item not in ledger.unexamined:
        stale = [number for number, name in enumerate(allowed) if name not in emitted]
        _ = ledger.expect(item, not stale, f"{repo} no longer emits its grandfathered ids {stale}, counted from 0; delete them")


def check(
    ledger: Ledger, registry_path: Path, models_path: Path, baseline_path: Path, inputs_path: Path,
    root_options: List[str],
) -> None:
    rows = load(registry_path, CallsiteRegistryDocument).callsites
    models = load(models_path, ModelRegistryDocument)
    policy = load(inputs_path, CallsiteInputs)
    for row in rows:
        ledger.owe(row.id)
        _check_row(ledger, row, models, policy)
    _check_baseline(ledger, rows, baseline_path, registry_path)
    if not root_options:
        ledger.notes.append("no --repo-root was given, so no source was audited")
        return
    roots = repo_roots(root_options)
    if not {*policy.delegated_registries, *policy.grandfathered_ids} <= set(roots):
        raise InputError(inputs_path, "delegated_registries or grandfathered_ids names a repository with no --repo-root")
    for row in rows:
        _check_files(ledger, row, roots)
        if row.status == "retired":
            ledger.owe(f"removal of {row.id}")
    for repo, root in roots.items():
        _check_repository(ledger, repo, root, rows, policy, registry_path)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a callsite registry.")
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--model-registry", type=Path, required=True)
    parser.add_argument("--necessity-baseline", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--repo-root", action="append", default=[], metavar="REPO=DIR")
    args = parser.parse_args(argv)
    return run_check("callsite entries", lambda ledger: check(
        ledger, cast(Path, args.registry), cast(Path, args.model_registry),
        cast(Path, args.necessity_baseline), cast(Path, args.inputs), cast("List[str]", args.repo_root)))


if __name__ == "__main__":
    start_logging("krepis.validate_llm_callsite_registry")
    raise SystemExit(main())
