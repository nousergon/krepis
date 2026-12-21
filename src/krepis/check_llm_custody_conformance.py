"""Audit repositories for unregistered LLM provider-key holders."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import NamedTuple, cast

import yaml

_CLIENT = re.compile(r"(?:ChatAnthropic|anthropic\.Anthropic|AsyncAnthropic)\s*\(")
_EXCLUDED_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    ".next",
    ".mypy_cache",
    ".pytest_cache",
    "archive",
    "worktrees",
    ".claude",
    "tests",
    "test",
}
_EXCLUDED_FILE = re.compile(r"(?:test_.*|.*_test|smoke_.*|conftest)\.py$")


class CustodyEntry(NamedTuple):
    repo: str
    path: str
    classification: str


class Violation(NamedTuple):
    path: Path
    keys: tuple[str, ...]


def load_registry(path: Path) -> list[CustodyEntry]:
    raw: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("expected a callsite registry mapping")
    entries: object = cast("dict[str, object]", raw).get("_custodial_exceptions") or []
    if not isinstance(entries, list):
        raise ValueError("_custodial_exceptions must be a list")
    result: list[CustodyEntry] = []
    for entry in cast("list[object]", entries):
        if not isinstance(entry, dict):
            raise ValueError("each custodial exception must be a mapping")
        row = cast("dict[str, object]", entry)
        classification = row.get("classification")
        if classification not in ("exception", "dev_script", "chokepoint"):
            continue
        repo, relative = row.get("repo"), row.get("path")
        if not isinstance(repo, str) or not isinstance(relative, str):
            raise ValueError("custodial exceptions require string repo and path fields")
        result.append(CustodyEntry(repo, relative, cast(str, classification)))
    return result


def scan_repo(root: Path, allow: set[str], keys: set[str]) -> list[Violation]:
    patterns = {key: re.compile(rf"\b{re.escape(key)}\b") for key in sorted(keys)}
    findings: list[Violation] = []
    for directory, dirs, files in os.walk(root):
        dirs[:] = sorted(set(dirs) - _EXCLUDED_DIRS)
        for name in sorted(files):
            if not name.endswith(".py") or _EXCLUDED_FILE.fullmatch(name):
                continue
            path = Path(directory) / name
            relative = path.relative_to(root)
            if relative.as_posix() in allow:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if not _CLIENT.search(text):
                continue
            found = tuple(
                key for key, pattern in patterns.items() if pattern.search(text)
            )
            if found:
                findings.append(Violation(relative, found))
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument(
        "--repo-dir", required=True, action="append", metavar="REPO=DIR"
    )
    parser.add_argument(
        "--provider-key", required=True, action="append", metavar="ENV_VAR"
    )
    parser.add_argument(
        "--validate-registry",
        action="store_true",
        help="verify exception paths without scanning",
    )
    args = parser.parse_args(argv)

    repo_dirs: dict[str, Path] = {}
    for spec in cast("list[str]", args.repo_dir):
        name, separator, directory = spec.partition("=")
        if not (name and separator and directory):
            parser.error("--repo-dir requires REPO=DIR")
        root = Path(directory)
        if not root.is_dir():
            parser.error(f"{name}: directory not found at {root}")
        repo_dirs[name] = root

    try:
        entries = load_registry(cast(Path, args.registry))
        keys = set(cast("list[str]", args.provider_key))
        violations = (
            [
                (repo, finding)
                for repo, root in sorted(repo_dirs.items())
                for finding in scan_repo(
                    root, {entry.path for entry in entries if entry.repo == repo}, keys
                )
            ]
            if not args.validate_registry
            else []
        )
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"Custody check could not run: {exc}", file=sys.stderr)
        return 2

    for entry in entries:
        if entry.classification == "chokepoint":
            continue
        root = repo_dirs.get(entry.repo)
        if root is None:
            print(
                f"WARNING: {entry.repo}/{entry.path}: repo not available locally",
                file=sys.stderr,
            )
        elif not (root / entry.path).exists():
            print(
                f"WARNING: {entry.repo}/{entry.path}: file not found", file=sys.stderr
            )
    for repo, finding in violations:
        print(f"{repo}/{finding.path}: {', '.join(finding.keys)}")
    if violations:
        print(f"FAIL: {len(violations)} unauthorized LLM provider-key holder(s) found.")
        return 1
    print(
        "PASS: all checked LLM callsites are custodial-compliant or declared exceptions."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
