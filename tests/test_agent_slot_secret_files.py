"""The refs file is read strictly: a repeated key is refused, never last-value-wins."""
from __future__ import annotations

from pathlib import Path

import pytest

from krepis.agent_slot import secret_files


def test_secret_refs_with_a_repeated_key_are_refused_without_the_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    distinctive = "sd0-not-secret-8f2c1b"
    refs = tmp_path / "refs.json"
    refs.write_text(
        '{"dir": "/run/agent-secrets", "dir": "' + distinctive + '"}'
    )
    called: list[object] = []

    def _write(*args: object, **kwargs: object) -> None:
        called.append((args, kwargs))

    monkeypatch.setattr(secret_files, "write", _write)
    with pytest.raises(ValueError) as raised:
        _ = secret_files.main(["write", str(refs)])
    assert distinctive not in str(raised.value)
    assert called == []
