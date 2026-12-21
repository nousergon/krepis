from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pytest
import yaml

from krepis import check_llm_custody_conformance as custody


def test_custody_reports_unregistered_clients_without_echoing_credential_lines(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = tmp_path / "sample"
    source.mkdir()
    credentials = 'anthropic.Anthropic(api_key=os.getenv("SAMPLE_VENDOR_KEY")) # private source example'
    for name in (
        "worker.py",
        "exempt.py",
        "chokepoint.py",
        "test_worker.py",
        "ignored.md",
    ):
        (source / name).write_text(credentials)
    (source / "no_client.py").write_text('os.getenv("SAMPLE_VENDOR_KEY")')
    (source / "no_key.py").write_text(
        'anthropic.Anthropic(api_key=os.getenv("OTHER_KEY"))'
    )
    tests = source / "tests"
    tests.mkdir()
    (tests / "fixtures.py").write_text(credentials)
    path = tmp_path / "callsites.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "_custodial_exceptions": [
                    {
                        "repo": "sample",
                        "path": "exempt.py",
                        "classification": "exception",
                    },
                    {
                        "repo": "sample",
                        "path": "chokepoint.py",
                        "classification": "chokepoint",
                    },
                ]
            }
        )
    )
    args = [
        "--registry",
        str(path),
        "--provider-key",
        "SAMPLE_VENDOR_KEY",
        "--repo-dir",
        f"sample={source}",
    ]
    assert custody.main(args) == 1
    captured = capsys.readouterr()
    assert "worker.py" in captured.out
    assert "1 unauthorized" in captured.out
    assert captured.out.count("SAMPLE_VENDOR_KEY") == 1  # the table row
    assert "private source example" not in captured.out
    assert custody.main(args + ["--validate-registry"]) == 0


def test_custody_cli_rejects_missing_repos_instead_of_printing_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "callsites.yaml"
    args = [
        "--registry",
        str(path),
        "--provider-key",
        "SAMPLE_VENDOR_KEY",
        "--repo-dir",
    ]
    with pytest.raises(SystemExit, match="2"):
        custody.main(args + ["sample"])
    path.write_text("callsites: []")
    assert custody.main(args + [f"sample={tmp_path / 'absent'}"]) == 2
    assert "not examined: sample=" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["custody", *args, f"sample={tmp_path}"])
    with pytest.raises(SystemExit, match="0"):
        runpy.run_path(custody.__file__, run_name="__main__")
