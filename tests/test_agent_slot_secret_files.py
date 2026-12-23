"""Refuse ambiguous credential references before staging any files."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from krepis.agent_slot import secret_files


def test_secret_refs_with_a_repeated_key_are_refused_without_the_value(tmp_path: Path) -> None:
    distinctive_value = "distinctive-secret-directory-must-not-leak"
    refs = tmp_path / "refs.json"
    refs.write_text(
        '{"dir": "/run/agent-secrets", "dir": "' + distinctive_value + '", '
        '"parameters": {}, "region": "us-east-1", "uid": 1000, "gid": 1000, '
        '"mount": "/usr/bin/mount"}',
        encoding="utf-8",
    )

    with patch.object(secret_files, "write") as write:
        with pytest.raises(ValueError, match="an object repeats a key") as caught:
            secret_files.main(["write", str(refs)])
        write.assert_not_called()

    assert distinctive_value not in str(caught.value)
