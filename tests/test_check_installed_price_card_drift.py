from __future__ import annotations

import io
import json
import runpy
import sys
from pathlib import Path
from subprocess import CalledProcessError, CompletedProcess, run

import pytest

from krepis import check_installed_price_card_drift as drift
from krepis._registry_check_inputs import InputError


def _cards(*rows: tuple[str, int]) -> str:
    return "cards:\n" + "".join(
        f"  - model_name: {name}\n"
        f"    effective_from: 2026-01-01\n"
        f"    input_per_1m: {rate}\n"
        "    output_per_1m: 0\n"
        "    cache_read_per_1m: 0\n"
        "    cache_create_per_1m: 0\n"
        for name, rate in rows
    )


def test_diff_distinguishes_changed_added_and_removed_records() -> None:
    installed = drift.load_cards(_cards(("removed", 100), ("model", 110)))
    latest = drift.load_cards(_cards(("added", 100), ("model", 130)))
    assert drift.diff_cards(installed, latest) == [
        "MISSING added (from 2026-01-01): in latest release, not installed",
        "CHANGED model (from 2026-01-01) input_per_1m: installed 110 vs latest 130",
        "EXTRA removed (from 2026-01-01): installed, not in latest release",
    ]


def test_cli_keeps_local_and_release_inputs_and_targets_only_the_requested_tracker(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file = tmp_path / "prices.yaml"
    args = ["--installed", str(file), "--latest", str(file)]
    file.write_text("cards: []")
    monkeypatch.setattr(sys, "argv", ["price-check", *args])
    with pytest.raises(SystemExit, match="0"):
        runpy.run_path(drift.__file__, run_name="__main__")
    assert "none" in capsys.readouterr().out

    monkeypatch.setattr(
        drift, "read_latest", lambda: (_cards(("example", 100)), "v0")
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
        == 1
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
    with pytest.raises(InputError, match="issue client is unavailable"):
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


def test_installed_default_uses_packaged_price_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text, _ = drift.read_installed()
    latest = tmp_path / "prices.yaml"
    latest.write_text(text)
    assert drift.main(["--latest", str(latest)]) == 0
    assert "price-card drift: none" in capsys.readouterr().out


@pytest.mark.parametrize(
    "error",
    [InputError("issue list", "invalid JSON"), CalledProcessError(1, ["gh", "issue", "list"])],
)
def test_failed_issue_report_keeps_nonzero_status(
    error: Exception,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    installed = tmp_path / "installed.yaml"
    installed.write_text("cards: []")
    latest = tmp_path / "latest.yaml"
    latest.write_text(_cards(("example", 100)))

    def fail(*args: object) -> None:
        raise error

    monkeypatch.setattr(drift, "file_issue", fail)
    assert drift.main([
        "--installed", str(installed), "--latest", str(latest),
        "--file-issue", "--issue-client", "gh", "--issue-repo", "example/tracker",
    ]) == 2
    assert capsys.readouterr().err.startswith("Unmeasurable: ")


def test_price_drift_output_matches_the_predecessor_cli_fixture() -> None:
    fixtures = Path(__file__).parent / "fixtures" / "registry_checks"
    expected = json.loads((fixtures / "price_predecessor_output.json").read_text())
    result = run(
        [sys.executable, "-m", drift.__name__, "--installed", "price_installed.yaml",
         "--latest", "price_latest.yaml"],
        cwd=fixtures, capture_output=True, check=False,
    )
    assert (result.returncode, result.stdout, result.stderr) == (
        expected["returncode"], expected["stdout"].encode(), expected["stderr"].encode(),
    )


def test_price_card_rejects_boolean_rates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    price_card = tmp_path / "pricing.yaml"
    price_card.write_text(_cards(("example", 100)).replace("input_per_1m: 100", "input_per_1m: true"))
    assert drift.main(["--installed", str(price_card), "--latest", str(price_card)]) == 2
    assert "input_per_1m" in capsys.readouterr().err
