"""Find source and test references to retired callsites declared by the caller."""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Optional, cast

from pydantic import BaseModel, ConfigDict, model_validator

from krepis._registry_check_inputs import InputError, Name, load_input, read_file, walk_files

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--repo-root", action="append", default=[], metavar="REPO=PATH")
    parser.add_argument(
        "--shared-symbol", action="append", default=[], metavar="SYMBOL"
    )
    args = parser.parse_args(argv)
    roots: dict[str, Path] = {}
    for pair in cast("list[str]", args.repo_root):
        name, separator, path = pair.partition("=")
        if not (name and separator and path):
            parser.error("--repo-root requires REPO=PATH")
        roots[name] = Path(path)

    path = cast(Path, args.registry)
    try:
        registry = load_input(path, _RetirementRegistry.model_validate)
        retired = [row for row in registry.callsites if row.status == "retired"]
        shared = frozenset(cast("list[str]", args.shared_symbol))
        by_repo: dict[str, dict[str, str]] = {}
        for row in retired:
            for symbol in symbols_for(row.model_dump(), shared):
                by_repo.setdefault(cast(str, row.repo), {})[symbol] = cast(str, row.id)

        measured: list[tuple[str, dict[str, str], list[str]]] = []
        for repo, symbols in sorted(by_repo.items()):
            root = roots.get(repo)
            if root is None or not root.is_dir():
                raise InputError(root or repo, "no readable --repo-root for retired callsites")
            measured.append((repo, symbols, scan_repo(root, symbols)))
    except InputError as exc:
        return exc.report()

    print(f"retired rows: {len(retired)} | repos named: {len(by_repo)}")
    failed = False
    for repo, symbols, findings in measured:
        if findings:
            failed = True
            print(f"  ✗ {repo}: {len(findings)} reference(s) to retired callsites:")
            for finding in findings[:40]:
                print(f"      {finding}")
            if len(findings) > 40:
                print(f"      … and {len(findings) - 40} more")
        else:
            print(f"  ✓ {repo}: clean ({len(symbols)} retired symbol(s) checked)")
    if failed:
        print(
            f"Delete retired references or mark retirement tests with `{_GUARD_MARKER}: <row-id>`."
        )
        return 1
    print("All retired callsites are unreferenced.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
