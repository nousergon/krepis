"""The spend export's unit under a real systemd, with a stub for the release's Python.

Runs where systemd and passwordless sudo exist, which every GitHub-hosted Linux runner has.
"""
from __future__ import annotations

import fcntl
import os
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

from .test_host_jobs import changed, render

pytestmark = pytest.mark.skipif(not os.environ.get("GITHUB_ACTIONS"), reason="needs a disposable host with systemd")

# Not below /tmp or the runner's home, which the units cannot see.
ROOT, STATE, INSTALLED = Path("/srv/krepis-host-jobs"), Path("/var/lib/krepis-host-jobs"), Path("/run/systemd/system")
#: Every case installs the same units and folders on the one host, and CI runs tests in parallel workers (`-n auto`),
#: which may hand two cases to two workers at once: each case holds this lock from install to cleanup.
HOST_LOCK = Path("/tmp/krepis-host-jobs-systemd.lock")
#: Records when it ran, and as whom, in the one folder its unit may write. Then ends as the test says.
STUB = """#!/bin/sh
: > "$TMPDIR/ran" || exit 9
echo "$(date +%s%N) $(id -un)" > "$STATE_DIRECTORY/ran"
end=$(cat "$(dirname "$0")/end")
[ "$end" = kill ] && kill -9 $$
exit "$end"
"""


def sudo(*argv: str, text: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["sudo", *argv], input=text, capture_output=True, text=True, timeout=90, check=False)


@pytest.fixture
def installed(tmp_path: Path) -> Iterator[Path]:
    """The folder with the stub, whose units are installed unchanged; one case at a time on the host."""
    with HOST_LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield from _installed(tmp_path)


def _installed(tmp_path: Path) -> Iterator[Path]:
    doc = changed(str(ROOT), "deploy", "root")
    doc["router_probes"]["state_dir"] = str(STATE)
    doc["systemd"]["jobs"]["spend-export"]["user"] = "nobody"
    units = render(tmp_path, doc)
    stub = ROOT / "current/venv/bin/python"
    assert sudo("install", "-D", "-m755", "/dev/stdin", str(stub), text=STUB).returncode == 0
    for name in units:
        assert sudo("install", "-m644", str(tmp_path / "units" / name), str(INSTALLED / name)).returncode == 0
    assert sudo("systemctl", "daemon-reload").returncode == 0
    yield stub.parent
    sudo("rm", "-rf", str(ROOT), str(STATE), *(str(INSTALLED / name) for name in units))
    sudo("systemctl", "daemon-reload")


@pytest.mark.parametrize("end, failed", [("0", False), ("3", False), ("2", True), ("kill", True)])
def test_a_finding_does_not_fail_the_unit_and_a_crash_does(installed: Path, end: str, failed: bool) -> None:
    """A finding counted as a crash, or a run that died and nobody reports."""
    assert sudo("install", "-m644", "/dev/stdin", str(installed / "end"), text=end).returncode == 0
    started = sudo("systemctl", "start", "krepis-spend-export.service")
    assert (started.returncode != 0) == failed, started.stderr
    begun, user = (STATE / "spend/ran").read_text().split()
    assert user == "nobody"
    # The unit, under its own user, reads what it used.
    sudo("journalctl", "--sync")
    journal = sudo("journalctl", "-o", "cat", "-u", "krepis-spend-export", "--since", f"@{int(begun) / 1e9:.6f}").stdout
    assert len(re.findall(r"^memory_peak_bytes=[1-9]\d+$", journal, re.MULTILINE)) == 1, journal
    assert (sudo("systemctl", "is-failed", "krepis-spend-export.service").returncode == 0) == failed
    sudo("systemctl", "reset-failed")
