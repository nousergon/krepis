from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pytest
import yaml

from krepis import check_retired_callsites as retired


def test_retired_scan_respects_word_boundaries_guard_lines_and_archives(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "worker.py"
    source.write_text(
        "send_retired_event()\n"
        "# retired-callsite-guard: old-event\n"
        "assert missing(send_retired_event)\n"
        "send_retired_event_extra()\n"
        "assert missing(send_retired_event) # retired-callsite-guard: old-event\n"
        "healthy()\n"
    )
    (tmp_path / "worker.bin").write_text("send_retired_event()")
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "old.py").write_text("send_retired_event()")
    unreadable = tmp_path / "gone.py"
    unreadable.touch()
    read_text = Path.read_text

    def read(path: Path, *args: object, **kwargs: object) -> str:
        if path == unreadable:
            raise OSError("fixture")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    assert retired.scan_repo(tmp_path, {"send_retired_event": "old-event"}) == [
        "worker.py:1: 'send_retired_event' (retired row 'old-event') — send_retired_event()"
    ]


def test_retired_cli_names_unchecked_repos_and_supports_explicit_exclusions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "registry.yaml"
    args = ["--registry", str(path)]
    assert retired.main(args) == 2
    path.write_text("{}")
    assert retired.main(args) == 2
    root = tmp_path / "source"
    root.mkdir()
    rows = [
        None,
        {"status": "active"},
        {"status": "retired", "repo": "", "function": "ignored_name"},
        {"status": "retired", "repo": False, "function": "ignored_name"},
        {"status": "retired", "repo": "example", "id": "empty", "function": None},
        {
            "status": "retired",
            "repo": "example",
            "id": "example",
            "function": "send_retired_event -> shared_function + words + a_b",
        },
    ]
    path.write_text(yaml.safe_dump({"callsites": rows}))
    assert retired.main(args) == 1
    assert retired.main(args + ["--repo-root", f"example={tmp_path / 'absent'}"]) == 1
    assert "UNCHECKED" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="2"):
        retired.main(args + ["--repo-root", "example"])

    root_args = args + [
        "--repo-root",
        f"example={root}",
        "--shared-symbol",
        "shared_function",
    ]
    source = root / "worker.py"
    source.write_text("send_retired_event()\n")
    assert retired.main(root_args) == 1
    source.write_text("send_retired_event()\n" * 41)
    assert retired.main(root_args) == 1
    assert "and 1 more" in capsys.readouterr().out

    path.write_text(yaml.safe_dump(rows))
    source.write_text("shared_function()")
    monkeypatch.setattr(sys, "argv", ["retired", *root_args])
    with pytest.raises(SystemExit, match="0"):
        runpy.run_path(retired.__file__, run_name="__main__")
