"""The model probe's units under a real systemd, with a stub for the release's Python.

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

from .test_host_jobs import changed, memory, render

pytestmark = pytest.mark.skipif(not os.environ.get("GITHUB_ACTIONS"), reason="needs a disposable host with systemd")

# Not below /tmp or the runner's home, which the units cannot see.
ROOT, STATE, INSTALLED = Path("/srv/krepis-host-jobs"), Path("/var/lib/krepis-host-jobs"), Path("/run/systemd/system")
#: Every case installs the same units and folders on the one host, and CI runs tests in parallel workers (`-n auto`),
#: which may hand two cases to two workers at once: each case holds this lock from install to cleanup.
HOST_LOCK = Path("/tmp/krepis-host-jobs-systemd.lock")
STEPS = {"prepare": "requests/prepare", "cli-one": "results/cli-one/cli-one", "native": "results/native-one/native",
         "publish": "requests/publish"}
#: Records when it ran, and as whom, in the one folder its unit may write. Then ends as the test says.
STUB = """#!/bin/sh
for step in "$@"; do :; done
: > "$TMPDIR/$step" || exit 9
echo "$(date +%s%N) $(id -un)" > "$STATE_DIRECTORY/$step"
sleep 0.3
date +%s%N >> "$STATE_DIRECTORY/$step"
end=$(cat "$(dirname "$0")/end-$step" 2>/dev/null || echo 0)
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
    doc["systemd"]["jobs"]["model-probe"]["user"] = "nobody"
    doc["systemd"]["lanes"] = {"cli-one": {"user": "daemon", "memory": memory(70), "writable": [str(ROOT)]},
                               "native-one": {"user": "games", "memory": memory(80), "groups": ["users"]}}
    units = render(tmp_path, doc)
    stub = ROOT / "current/venv/bin/python"
    assert sudo("install", "-D", "-m755", "/dev/stdin", str(stub), text=STUB).returncode == 0
    for name in units:
        assert sudo("install", "-m644", str(tmp_path / "units" / name), str(INSTALLED / name)).returncode == 0
    assert sudo("systemctl", "daemon-reload").returncode == 0
    yield stub.parent
    sudo("rm", "-rf", str(ROOT), str(STATE), *(str(INSTALLED / name) for name in units))
    sudo("systemctl", "daemon-reload")


@pytest.mark.parametrize("step, end, unit, failed", [
    ("none", "0", "krepis-model-probe", False),
    ("cli-one", "3", "krepis-model-probe-lane-cli-one", False),
    ("publish", "3", "krepis-model-probe", False),
    ("prepare", "2", "krepis-model-probe-prepare", True),
    ("prepare", "kill", "krepis-model-probe-prepare", True),
    ("cli-one", "2", "krepis-model-probe-lane-cli-one", True),
    ("native", "kill", "krepis-model-probe-lane-native-one", True),
    ("publish", "2", "krepis-model-probe", True),
])
def test_publish_runs_last_and_always_however_a_step_ends(installed: Path, step: str, end: str, unit: str,
                                                          failed: bool) -> None:
    """A failed step that nobody reports, a lane asked before its cycle exists, or a finding counted as a crash."""
    assert sudo("install", "-m644", "/dev/stdin", str(installed / f"end-{step}"), text=end).returncode == 0
    started = sudo("systemctl", "start", "krepis-model-probe.service")
    assert (started.returncode != 0) == (failed and step == "publish"), started.stderr
    ran = {name: (STATE / file).read_text().split() for name, file in STEPS.items()}
    assert {name: user for name, (_, user, _) in ran.items()} == {
        "prepare": "nobody", "cli-one": "daemon", "native": "games", "publish": "nobody"}
    begun, ended = ({name: int(times[place]) for name, times in ran.items()} for place in (0, 2))
    assert ended["prepare"] < min(begun["cli-one"], begun["native"])
    assert max(ended["cli-one"], ended["native"]) < begun["publish"]
    # Each unit, under its own user and confinement, reads what it used.
    sudo("journalctl", "--sync")
    journal = sudo("journalctl", "-o", "cat", "-u", "krepis-model-probe*", "--since", f"@{begun['prepare'] / 1e9:.6f}").stdout
    assert len(re.findall(r"^memory_peak_bytes=[1-9]\d+$", journal, re.MULTILINE)) == len(STEPS), journal
    result = sudo("systemctl", "is-failed", f"{unit}.service").returncode == 0
    assert result == failed
    sudo("systemctl", "reset-failed")
