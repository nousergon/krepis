#!/usr/bin/env python3
"""Merge-time patch-version bump.

The only writer of the version line: pull requests don't touch it
(version-bump-check.yml forbids it, except with the release:manual label), and
auto-version-bump.yml runs this script on push to main and pushes the bump
commit directly.

Reads pyproject.toml [project].version and src/krepis/__init__.py
__version__, asserts that they are equal, bumps the patch component in BOTH
files, and prints the new version to stdout. Fails on any mismatch or parse
error, because PyPI never accepts the same version number twice.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

PYPROJECT = Path("pyproject.toml")
INIT = Path("src/krepis/__init__.py")

_PYPROJECT_RE = re.compile(r'^version = "(\d+)\.(\d+)\.(\d+)"$', re.MULTILINE)
_INIT_RE = re.compile(r'^__version__ = "(\d+)\.(\d+)\.(\d+)"$', re.MULTILINE)


def read_version(text: str, pattern: re.Pattern[str], path: Path) -> tuple[int, int, int]:
    matches = pattern.findall(text)
    if len(matches) != 1:
        raise SystemExit(
            f"autobump: expected exactly one version line in {path}, found {len(matches)}"
        )
    return tuple(int(p) for p in matches[0])  # type: ignore[return-value]


def bump(pyproject_path: Path = PYPROJECT, init_path: Path = INIT) -> str:
    py_text = pyproject_path.read_text()
    init_text = init_path.read_text()
    py_ver = read_version(py_text, _PYPROJECT_RE, pyproject_path)
    init_ver = read_version(init_text, _INIT_RE, init_path)
    if py_ver != init_ver:
        raise SystemExit(
            f"autobump: version lockstep violated — {pyproject_path} has "
            f"{'.'.join(map(str, py_ver))}, {init_path} has {'.'.join(map(str, init_ver))}"
        )
    major, minor, patch = py_ver
    new = f"{major}.{minor}.{patch + 1}"
    pyproject_path.write_text(_PYPROJECT_RE.sub(f'version = "{new}"', py_text))
    init_path.write_text(_INIT_RE.sub(f'__version__ = "{new}"', init_text))
    return new


if __name__ == "__main__":
    sys.stdout.write(bump() + "\n")
