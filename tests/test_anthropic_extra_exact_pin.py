"""``krepis[anthropic]`` pins the Anthropic SDK EXACTLY, never with a floor.

alpha-engine-config-I15858 (decision card
cmsg_01N3B1WSaV2QaHy37cD37vyxUYHBWs8Rdw43W9xdquTskM): the dashboard box's
shared krepis venv keeps an exact version for every distribution it runs,
and it must not name the provider SDK itself. It names only
``krepis[anthropic]==<version>``, so this extra is the single place the SDK
version is declared. A floor here (the old ``anthropic>=0.40``) would let a
fresh venv build resolve an SDK version nobody reviewed.

Reads the live ``pyproject.toml`` with a regex (the stdlib-free convention of
``tests/test_flow_doctor_extra_no_anthropic.py``), so the guard follows the
file rather than a copy of it.
"""

from __future__ import annotations

import re
from pathlib import Path

_PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def _anthropic_extra() -> list[str]:
    match = re.search(
        r"^anthropic\s*=\s*\[([^\]]*)\]", _PYPROJECT.read_text(), re.MULTILINE
    )
    assert match is not None, "anthropic extra not found in pyproject.toml"
    return re.findall(r'"([^"]+)"', match.group(1))


def test_anthropic_extra_is_one_exact_pin():
    reqs = _anthropic_extra()
    assert len(reqs) == 1, f"anthropic extra must declare one requirement: {reqs}"
    assert re.fullmatch(r"anthropic==\d+(\.\d+)*", reqs[0]), (
        f"anthropic extra must be an exact `anthropic==X.Y.Z` pin, got {reqs[0]!r}"
    )
