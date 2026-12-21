"""Find source and test references to retired call sites declared by the caller.

Every ``status: retired`` row is one item. A row is examined when its
``function`` names at least one symbol (after ``--shared-symbol`` names are
removed) and its repository has a ``--repo-root``; otherwise it is unexamined
and the run is unmeasurable. A reference on a line carrying, or following a
line carrying, ``retired-callsite-guard`` is a declared retirement guard.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Optional, cast

from pydantic import BaseModel, ConfigDict, model_validator

from krepis._registry_check_inputs import (
    CheckResult, Name, load_input, read_file, run_check, walk_files,
)

_SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "archive",
}
_SUFFIXES = {".py", ".sh", ".yaml", ".yml", ".json", ".toml", ".cfg", ".md"}
_GUARD_MARKER = "retired-callsite-guard"
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def symbols_for(row: Mapping[str, object], shared: frozenset[str]) -> list[str]:
    """Extract the function names that identify a retired callsite."""
    raw = str(row.get("function") or "")
    names = {match.group(0) for match in _IDENT.finditer(raw)}
    return sorted(name for name in names - shared if len(name) > 4 and "_" in name)


def _iter_files(root: Path) -> Iterator[Path]:
    return (path for path in sorted(walk_files(root, _SKIP_DIRS)) if path.suffix in _SUFFIXES)


def scan_repo(root: Path, symbols: Mapping[str, str]) -> list[str]:
    """Find unguarded references, with a source location and retired row ID."""
    patterns = {symbol: re.compile(rf"\b{re.escape(symbol)}\b") for symbol in symbols}
    findings: list[str] = []
    for path in _iter_files(root):
        lines = read_file(path).splitlines()
        for index, line in enumerate(lines):
            previous = lines[index - 1] if index else ""
            if _GUARD_MARKER in line or _GUARD_MARKER in previous:
                continue
            for symbol, pattern in patterns.items():
                if pattern.search(line):
                    findings.append(
                        f"{path.relative_to(root)}:{index + 1}: {symbol!r} "
                        f"(retired row {symbols[symbol]!r}) — {line.strip()[:100]}"
                    )
    return findings


class _CallsiteRow(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    status: Name
    id: Optional[Name] = None
    repo: Optional[Name] = None
    function: Optional[Name] = None

    @model_validator(mode="after")
    def check_retired_shape(self) -> _CallsiteRow:
        if self.status == "retired" and not (self.id and self.repo and self.function):
            raise ValueError("retired rows require nonempty id, repo and function")
        return self


class _RetirementRegistry(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    callsites: list[_CallsiteRow]


def _report(
    retired: int, by_repo: dict[str, dict[str, str]], measured: dict[str, list[str]]
) -> None:
    print(f"retired rows: {retired} | repos named: {len(by_repo)}")
    for repo, findings in measured.items():
        if findings:
            print(f"  ✗ {repo}: {len(findings)} reference(s) to retired call sites:")
            for finding in findings[:40]:
                print(f"      {finding}")
            if len(findings) > 40:
                print(f"      … and {len(findings) - 40} more")
        else:
            print(f"  ✓ {repo}: clean ({len(by_repo[repo])} retired symbol(s) checked)")
    if any(measured.values()):
        print(
            "\nA retired call site must have NO reference left in its repo — source "
            "or tests.\n"
            "Either finish the retirement (delete the code and its tests), or, if "
            "the reference is a test that GUARDS the retirement, mark that line "
            f"`{_GUARD_MARKER}: <row-id>`.\n"
            "Do not re-flip the row to `active` to quiet this: a test caller is "
            "not liveness."
        )
        return
    print("\nAll retired call sites are unreferenced.")


def check(path: Path, roots: Mapping[str, Path], shared: frozenset[str]) -> CheckResult:
    registry = load_input(path, _RetirementRegistry.model_validate)
    retired = [row for row in registry.callsites if row.status == "retired"]
    by_repo: dict[str, dict[str, str]] = {}
    unexamined: list[str] = []
    for row in retired:
        repo, row_id = cast(str, row.repo), cast(str, row.id)
        symbols = symbols_for(row.model_dump(), shared)
        root = roots.get(repo)
        if not symbols or root is None or not root.is_dir():
            unexamined.append(row_id)
            continue
        for symbol in symbols:
            by_repo.setdefault(repo, {})[symbol] = row_id
    measured = (
        {} if unexamined
        else {repo: scan_repo(roots[repo], symbols) for repo, symbols in sorted(by_repo.items())}
    )
    return CheckResult(
        source=path,
        item="retired call sites",
        given=len(retired),
        examined=len(retired) - len(unexamined),
        findings=sum(len(findings) for findings in measured.values()),
        report=lambda: _report(len(retired), by_repo, measured),
        unexamined=tuple(unexamined),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--repo-root", action="append", default=[], metavar="REPO=PATH")
    parser.add_argument(
        "--shared-symbol", action="append", default=[], metavar="SYMBOL",
        help="a shared helper name that identifies no single call site",
    )
    args = parser.parse_args(argv)
    roots: dict[str, Path] = {}
    for pair in cast("list[str]", args.repo_root):
        name, separator, path = pair.partition("=")
        if not (name and separator and path):
            parser.error("--repo-root requires REPO=PATH")
        roots[name] = Path(path)
    shared = frozenset(cast("list[str]", args.shared_symbol))
    return run_check(lambda: check(cast(Path, args.registry), roots, shared))


if __name__ == "__main__":
    raise SystemExit(main())
