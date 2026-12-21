from __future__ import annotations

import io
import json
import runpy
import sys
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from krepis import check_installed_price_card_drift as drift


def test_diff_distinguishes_changed_added_and_removed_records() -> None:
    assert drift.load_cards("[]") == {}
    installed = drift.load_cards(
        "cards: [0, {}, {model_name: removed}, {model_name: model, rate: 11}]"
    )
    latest = drift.load_cards(
        "cards: [{model_name: added}, {model_name: model, rate: 13}]"
    )
    assert drift.diff_cards(installed, latest) == [
        "MISSING added (from ): in latest release, not installed",
        "CHANGED model (from ) rate: installed 11 vs latest 13",
        "EXTRA removed (from ): installed, not in latest release",
    ]


def test_cli_keeps_local_and_release_inputs_and_targets_only_the_requested_tracker(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file = tmp_path / "prices.yaml"
    args = ["--installed", str(file), "--latest", str(file)]
    assert drift.main(args) == 2
    assert "unreadable" in capsys.readouterr().err

    file.write_text("cards: []")
    monkeypatch.setattr(sys, "argv", ["price-check", *args])
    with pytest.raises(SystemExit, match="0"):
        runpy.run_path(drift.__file__, run_name="__main__")
    assert "none" in capsys.readouterr().out

    monkeypatch.setattr(
        drift, "read_latest", lambda: ("cards: [{model_name: example, rate: 11}]", "v0")
    )
    assert drift.main(args[:2]) == 1
    assert "MISSING example" in capsys.readouterr().out

    pushed: list[tuple[str, str]] = []
    monkeypatch.setattr(
        drift, "file_issue", lambda _client, repo, body: pushed.append((repo, body))
    )
    with pytest.raises(SystemExit, match="2"):
        drift.main(args[:2] + ["--file-issue"])
    assert (
        drift.main(
            args[:2]
            + [
                "--file-issue",
                "--issue-repo",
                "example/tracker",
                "--issue-client",
                "gh",
            ]
        )
        == 0
    )
    assert pushed[0][0] == "example/tracker"


def test_latest_card_uses_pypi_version_in_the_public_release_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    urls: list[str] = []

    def fetch(request: object, *, timeout: int) -> io.BytesIO:
        url = request.full_url
        urls.append(url)
        return io.BytesIO(
            json.dumps({"info": {"version": "0.0.0"}}).encode()
            if len(urls) == 1
            else b"cards: []"
        )

    monkeypatch.setattr(drift.urllib.request, "urlopen", fetch)
    assert drift.read_latest() == ("cards: []", "0.0.0")
    assert "/v0.0.0/" in urls[1]
    text, version = drift.read_installed()
    assert "cards:" in text
    assert version


def test_issue_reporter_deduplicates_and_reports_missing_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(drift.shutil, "which", lambda _name: None)
    with pytest.raises(SystemExit, match="issue client .* is unavailable"):
        drift.file_issue("gh", "example/tracker", "synthetic")
    monkeypatch.setattr(drift.shutil, "which", lambda _name: "/bin/gh")
    calls: list[list[str]] = []

    def run(args: list[str], **options: object) -> CompletedProcess[str]:
        calls.append(args)
        return CompletedProcess(args, 0, stdout="[{}]" if len(calls) == 1 else "[]")

    monkeypatch.setattr(drift.subprocess, "run", run)
    drift.file_issue("gh", "example/tracker", "synthetic")
    assert len(calls) == 1
    drift.file_issue("gh", "example/tracker", "synthetic")
    assert calls[-1][2] == "create"
    assert calls[-1][-1] == "synthetic"
