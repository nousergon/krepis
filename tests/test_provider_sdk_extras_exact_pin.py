"""``krepis[anthropic]`` and ``krepis[openai]`` pin their SDK EXACTLY, never with a floor.

A shared venv that keeps an exact version for every distribution names only
``krepis[<extra>]==<version>``, so each extra is the single place its SDK
version is declared. A floor would let a fresh venv build resolve an SDK version
nobody reviewed, and the venv's exact-pin check refuses to install it.

Reads the live ``pyproject.toml`` with a regex (the convention of
``tests/test_flow_doctor_extra_no_anthropic.py``), so the guard follows the
file rather than a copy of it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def _extra(name: str) -> list[str]:
    match = re.search(rf"^{name}\s*=\s*\[([^\]]*)\]", _PYPROJECT.read_text(), re.MULTILINE)
    assert match is not None, f"{name} extra not found in pyproject.toml"
    return re.findall(r'"([^"]+)"', match.group(1))


@pytest.mark.parametrize("sdk", ["anthropic", "openai"])
def test_provider_sdk_extra_is_one_exact_pin(sdk):
    reqs = _extra(sdk)
    assert len(reqs) == 1, f"{sdk} extra must declare one requirement: {reqs}"
    assert re.fullmatch(rf"{sdk}==\d+(\.\d+)*", reqs[0]), (
        f"{sdk} extra must be an exact `{sdk}==X.Y.Z` pin, got {reqs[0]!r}"
    )
