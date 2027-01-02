"""The bounds of a supervised program: no run outlives its deadline, its capture limit or its cancellation."""
from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Callable

import pytest

from krepis.native_cli import run_supervised


def _run(tmp_path: Path, script: str, *, seconds: float = 30, cancelled: Callable[[], bool] = lambda: False) -> bytes:
    with open(os.devnull, "rb") as nothing:
        return run_supervised(["/bin/sh", "-c", script], cwd=tmp_path, environment={"PATH": os.defpath},
                              stdin=nothing.fileno(), deadline=time.monotonic() + seconds, cancelled=cancelled,
                              markers=())


def _gone(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except FileNotFoundError:
        return True


def test_a_child_survives_the_deadline_of_its_program(tmp_path: Path) -> None:
    with pytest.raises(TimeoutError, match="deadline"):
        _ = _run(tmp_path, "sleep 30 & echo $! > child; wait", seconds=1)
    child = int((tmp_path / "child").read_text())
    end = time.monotonic() + 5
    while not _gone(child):
        assert time.monotonic() < end, "the child still runs"
        time.sleep(0.01)


def test_endless_output_fills_the_memory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="capture bound"):
        _ = _run(tmp_path, "exec yes")


def test_a_program_that_closed_its_output_can_no_longer_be_cancelled(tmp_path: Path) -> None:
    started = tmp_path / "started"
    with pytest.raises(InterruptedError):
        _ = _run(tmp_path, "exec >/dev/null 2>&1; touch started; exec sleep 30", cancelled=started.exists)
