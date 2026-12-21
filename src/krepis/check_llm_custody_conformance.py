"""Audit repositories for unregistered LLM provider-key holders."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Literal, NamedTuple, Optional, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from krepis._registry_check_inputs import InputError, Name, load_input, read_file, walk_files
from krepis.validate_llm_callsite_registry import ANTHROPIC_CLIENT_NAMES

_CLIENT = re.compile(r"(?:" + "|".join(map(re.escape, ANTHROPIC_CLIENT_NAMES)) + r")\s*\(")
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


class CustodyEntry(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    repo: Name
    path: Name
    classification: Literal["exception", "dev_script", "chokepoint"]


class _CustodyRegistry(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    callsites: Optional[list[dict[str, object]]] = None
    exceptions: list[CustodyEntry] = Field(alias="_custodial_exceptions", default_factory=list)

    @model_validator(mode="after")
    def require_registry(self) -> _CustodyRegistry:
        if self.callsites is None and "exceptions" not in self.model_fields_set:
            raise ValueError("expected callsites or _custodial_exceptions")
        return self


class Violation(NamedTuple):
    path: Path
    keys: tuple[str, ...]


def load_registry(path: Path) -> list[CustodyEntry]:
    return load_input(path, _CustodyRegistry.model_validate).exceptions


def scan_repo(root: Path, allow: set[str], keys: set[str]) -> list[Violation]:
    patterns = {key: re.compile(rf"\b{re.escape(key)}\b") for key in sorted(keys)}
    findings: list[Violation] = []
    for path in walk_files(root, _EXCLUDED_DIRS):
        if path.suffix != ".py" or _EXCLUDED_FILE.fullmatch(path.name):
            continue
        relative = path.relative_to(root)
        if relative.as_posix() in allow:
            continue
        text = read_file(path)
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
        for entry in entries:
            root = repo_dirs.get(entry.repo)
            if root is None:
                raise InputError(f"{entry.repo}/{entry.path}", "repo not available locally")
            read_file(root / entry.path)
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
    except InputError as exc:
        return exc.report()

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
