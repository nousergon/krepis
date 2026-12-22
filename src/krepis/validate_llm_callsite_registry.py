"""Validate a callsite registry, and audit the source code its rows describe.

:class:`krepis.callsite_registry.CallsiteRegistryDocument` already refuses a
wrong shape or fields that contradict each other. This check adds the rules
that need the model registry, the operator's policy (``--inputs``, a
:class:`CallsiteInputs` document), the shrink-only ``--necessity-baseline`` and
today's date.

``--repo-root REPO=DIR``, once per repository, turns on the source audit. Every
row that names a file must then have its repository's checkout and every file
it names, and every literal ``callsite_id`` in that repository's Python code
must have a row. No text file may still name what a retired row's ``function``
names, unless that line or the one above carries ``retired-callsite-guard``: a
test of the removal. A repository without a checkout, a checkout without Python
source, a file that cannot be parsed and an id built from parts are unexamined,
never clean. Without
``--repo-root`` the run says that no source was audited. Exit status follows
:mod:`krepis._registry_check`.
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
from typing import Annotated, Dict, List, Optional, Tuple, Union, cast

from pydantic import BaseModel, ConfigDict, Field

from ._registry_check import InputError, Ledger, load, read_text, run_check
from .callsite_registry import CallsiteId, CallsiteRegistryDocument, CallsiteRow, ExecutionHost
from .model_registry import ModelRegistryDocument, Name, SchemaVersion, Strict, Text
from .safe_errors import failure, start_logging

#: Emitted when the caller names no call site; it is not one.
_UNNAMED_CALLSITE = "unknown"
_RETIRED_GUARD = "retired-callsite-guard"
_TEXT_SUFFIXES = {".py", ".sh", ".yaml", ".yml", ".json", ".toml", ".cfg", ".md"}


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
        "unpin_trigger": _as_date(row.unpin_trigger),
        "dlp_coverage.establish_by": dlp.establish_by if live and dlp.execution_host == "unknown" else None,
        "dlp_coverage.reexam": dlp.reexam if live and dlp.exempt else None,
    }
    for name, due in deadlines.items():
        if due is not None:
            expect(due >= today, f"{name} lapsed on {due}; measure again before setting a new date")


def _as_date(value: Union[date, str, None]) -> Optional[date]:
    if isinstance(value, str):
        try:
            return date.fromisoformat(value.strip())
        except ValueError:
            return None  # a condition in words, not a date
    return value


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
        # Git's own variables would point it at another repository.
        environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        environment["GIT_CEILING_DIRECTORIES"] = str(root.parent)
        listing = subprocess.run(
            [shutil.which("git") or "git", "-C", str(root), "ls-files", "-z"],
            capture_output=True, check=True, timeout=60, env=environment,
        ).stdout
        return [root / os.fsdecode(name) for name in listing.split(b"\0") if name]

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


def _emitted_ids(source: str) -> Iterator[Tuple[int, Optional[str]]]:
    """The line and text of every ``callsite_id`` the code states.

    A name, attribute or call passes on an id stated elsewhere. None marks one
    built from parts, which only a run can tell.
    """
    for node in ast.walk(ast.parse(source)):
        values: List[Optional[ast.expr]] = []
        if isinstance(node, ast.Call):
            values = [keyword.value for keyword in node.keywords if keyword.arg == "callsite_id"]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            args = node.args
            named = [*args.posonlyargs, *args.args]
            defaults = [*zip(reversed(named), reversed(args.defaults)), *zip(args.kwonlyargs, args.kw_defaults)]
            values = [default for arg, default in defaults if arg.arg == "callsite_id"]
        elif isinstance(node, ast.Dict):
            values = [value for key, value in zip(node.keys, node.values)
                      if isinstance(key, ast.Constant) and key.value == "callsite_id"]
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [target.id if isinstance(target, ast.Name) else target.attr
                     for target in targets if isinstance(target, (ast.Name, ast.Attribute))]
            if any(name.lower().endswith("callsite_id") for name in names):
                values = [node.value]
        while values:
            value = values.pop()
            if isinstance(value, ast.IfExp):
                values += [value.body, value.orelse]
            elif isinstance(value, ast.BoolOp):
                values += value.values
            elif isinstance(value, ast.Constant) and isinstance(value.value, str):
                yield value.lineno, value.value
            elif isinstance(value, (ast.JoinedStr, ast.BinOp)):
                yield value.lineno, None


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


def _bound(source: str, name: str) -> List[int]:
    """The lines of a Python file that define, assign or import *name*."""
    return [
        cast(int, getattr(node, "lineno", 0)) for node in ast.walk(ast.parse(source))
        if name in (getattr(node, "name", None), getattr(node, "asname", None))
        or (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id == name)
    ]


def _check_retired(ledger: Ledger, row: CallsiteRow, root: Path, files: List[Path], shared: List[str]) -> None:
    """No text file names what the row retired.

    A plain word such as ``run`` is everywhere. While the row's file remains,
    the file must not define it; once the file is gone, nothing may name the
    file's module.
    """
    item = f"removal of {row.id}"
    names = _retired_names(row, shared)
    if not names or not row.paths:
        ledger.leave(item, "the row names no function of its own, or no file")
        return
    kept = {name for name in row.paths if (root / name).is_file()}
    modules = "|".join(re.escape(PurePosixPath(name).stem) for name in row.paths)
    for path in files:
        where = path.relative_to(root).as_posix()
        if path.suffix not in _TEXT_SUFFIXES or "archive" in path.relative_to(root).parts:
            continue
        try:
            text = read_text(path)
            lines = text.splitlines()
            for name in names:
                plain = "_" not in name and name == name.lower()
                if plain and kept and where not in kept:
                    continue
                if plain and where in kept and path.suffix == ".py":
                    found = _bound(text, name)
                else:
                    pattern = re.compile(rf"\b({modules if plain and not kept else name})\b")
                    found = [
                        number + 1 for number, line in enumerate(lines) if pattern.search(line)
                        and _RETIRED_GUARD not in line and _RETIRED_GUARD not in lines[max(number - 1, 0)]
                    ]
                _ = ledger.expect(item, not found, (
                    f"{row.repo}/{where} still uses {name}, retired with callsite {row.id}, on lines {found[:5]}"))
        except Exception as exc:  # unreadable, or beyond the parser
            ledger.leave(item, f"{row.repo}/{where} cannot be read: {failure(exc)}")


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
    code = [path for path in files if path.suffix == ".py" and not _is_test(path.relative_to(root))]
    if not code:
        ledger.leave(item, "no Python source was found")
    for path in code:
        where = f"{repo}/{path.relative_to(root)}"
        try:
            ids = list(_emitted_ids(read_text(path)))
        except Exception as exc:  # also RecursionError and MemoryError from the parser
            ledger.leave(item, f"{where} cannot be parsed: {failure(exc)}")
            continue
        emitted |= {name for _, name in ids if name is not None}
        built = sorted(line for line, name in ids if name is None)
        if built:
            ledger.leave(item, f"{where} builds a callsite id from parts on lines {built}; state it whole")
        strays = sorted(line for line, name in ids if name is not None and name not in known and name not in allowed)
        _ = ledger.expect(item, not strays, (
            f"{where} emits a callsite id with no row on lines {strays}: its spend and traces join to nothing"))
    for row in rows:
        if row.repo == repo and row.status == "retired":
            _check_retired(
                ledger, row, root, [path for path in files if path != registry.resolve()], policy.shared_symbols)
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
