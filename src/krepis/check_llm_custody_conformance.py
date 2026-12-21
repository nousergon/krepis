"""Audit repositories for unregistered LLM provider-key holders.

A Python file that constructs an Anthropic client and names a ``--provider-key``
is a violation unless the registry's ``_custodial_exceptions`` declares it.
Each ``--repo-dir`` is one item to scan and each declared exception one item
to verify. A declared exception whose file is gone is a finding; one whose
repository has no ``--repo-dir``, or a ``--repo-dir`` that is not a directory,
is unexamined and the run is unmeasurable.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Literal, NamedTuple, Optional, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from krepis._registry_check_inputs import (
    CheckResult, Name, load_input, read_file, run_check, walk_files,
)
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
    detail: str


def load_registry(path: Path) -> list[CustodyEntry]:
    return load_input(path, _CustodyRegistry.model_validate).exceptions


def _detail(text: str, keys: tuple[str, ...]) -> str:
    """The numbers of the lines that name a provider key, as evidence.

    Never the lines themselves: a line that names a key may also hold its value.
    """
    lines = [
        f"  L{number}"
        for number, line in enumerate(text.split("\n"), 1)
        if any(key in line for key in keys)
    ]
    return "\n".join(lines[:10])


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
            findings.append(Violation(relative, found, _detail(text, found)))
    return findings


def _report(
    scanned: dict[str, list[Violation]], roots: dict[str, Path], stale: list[str]
) -> None:
    for repo, found in scanned.items():
        verdict = f"{len(found)} VIOLATION(S)" if found else "OK"
        print(f"  Scanning {repo} ({roots[repo]}) ... {verdict}")
    violations = [(repo, finding) for repo, found in scanned.items() for finding in found]
    if violations:
        print("\n--- VIOLATIONS ---")
        print(f"{'Repository':<30} {'File':<60} {'Keys'}")
        print("-" * 110)
        for repo, finding in violations:
            print(f"{repo:<30} {finding.path.as_posix():<60} {', '.join(finding.keys)}")
            print(f"{'':->110}")
            print(finding.detail)
            print()
    if stale:
        print("\n--- STALE EXCEPTIONS ---")
        for entry in stale:
            print(
                f"  {entry}: file NOT FOUND — entry likely stale "
                f"(the file was moved/deleted, remove from registry)"
            )
        print()
    if violations:
        print(f"FAIL: {len(violations)} unauthorized LLM provider-key holder(s) found.")
    if stale:
        print(f"FAIL: {len(stale)} stale custodial exception(s) found.")
    if violations or stale:
        return
    print("PASS: all LLM call sites are custodial-compliant or declared exceptions.")


def check(
    registry: Path, repo_dirs: dict[str, Path], keys: set[str], *, scan: bool = True
) -> CheckResult:
    entries = load_registry(registry)
    unexamined = [f"{repo}={root}" for repo, root in sorted(repo_dirs.items()) if not root.is_dir()]
    unexamined += [
        f"{entry.repo}/{entry.path}" for entry in entries if entry.repo not in repo_dirs
    ]
    roots = {repo: root for repo, root in sorted(repo_dirs.items()) if root.is_dir()}
    stale = [
        f"{entry.repo}/{entry.path}" for entry in entries
        if entry.repo in roots and not (roots[entry.repo] / entry.path).is_file()
    ]
    scanned = {
        repo: scan_repo(root, {e.path for e in entries if e.repo == repo}, keys)
        for repo, root in roots.items()
    } if scan and not unexamined else {}
    given = len(entries) + (len(repo_dirs) if scan else 0)
    return CheckResult(
        source=registry,
        item="repositories and declared exceptions",
        given=given,
        examined=given - len(unexamined),
        findings=len(stale) + sum(len(found) for found in scanned.values()),
        report=lambda: _report(scanned, roots, stale),
        unexamined=tuple(unexamined),
    )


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
        repo_dirs[name] = Path(directory)
    keys = set(cast("list[str]", args.provider_key))
    return run_check(lambda: check(
        cast(Path, args.registry), repo_dirs, keys, scan=not args.validate_registry
    ))


if __name__ == "__main__":
    raise SystemExit(main())
