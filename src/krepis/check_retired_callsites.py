"""Find source and test references to retired callsites declared by the caller."""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import cast

import yaml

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
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in _SUFFIXES:
            continue
        if _SKIP_DIRS.intersection(path.relative_to(root).parts):
            continue
        yield path


def scan_repo(root: Path, symbols: Mapping[str, str]) -> list[str]:
    """Find unguarded references, with a source location and retired row ID."""
    patterns = {symbol: re.compile(rf"\b{re.escape(symbol)}\b") for symbol in symbols}
    findings: list[str] = []
    for path in _iter_files(root):
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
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


def _load_rows(path: Path) -> list[dict[str, object]]:
    doc: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(doc, dict):
        doc = cast("dict[str, object]", doc).get("callsites")
    if not isinstance(doc, list):
        raise ValueError("registry requires a callsites list")
    return [
        cast("dict[str, object]", row)
        for row in cast("list[object]", doc)
        if isinstance(row, dict)
        and cast("dict[str, object]", row).get("status") == "retired"
    ]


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
        retired = _load_rows(path)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"Could not read retired callsites from {path}: {exc}", file=sys.stderr)
        return 2
    shared = frozenset(cast("list[str]", args.shared_symbol))
    by_repo: dict[str, dict[str, str]] = {}
    for row in retired:
        repo = row.get("repo")
        if not isinstance(repo, str) or not repo:
            continue
        for symbol in symbols_for(row, shared):
            by_repo.setdefault(repo, {})[symbol] = str(row.get("id"))

    print(f"retired rows: {len(retired)} | repos named: {len(by_repo)}")
    failed = False
    for repo, symbols in sorted(by_repo.items()):
        root = roots.get(repo)
        if root is None or not root.is_dir():
            print(
                f"  ✗ {repo}: UNCHECKED — no readable --repo-root. {len(symbols)} retired symbol(s) unverified."
            )
            failed = True
            continue
        findings = scan_repo(root, symbols)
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
