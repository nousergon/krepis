"""Supervision of a subscription CLI: it ends in time, within its output bound, and a failure quotes no output."""
from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from krepis.native_cli import run_supervised


def run(tmp_path: Path, script: str, *, seconds: float = 10, cancelled: Callable[[], bool] = lambda: False,
        markers: tuple[str, ...] = ()) -> bytes:
    stdin = os.open(os.devnull, os.O_RDONLY)
    try:
        return run_supervised(["/bin/sh", "-c", script], cwd=tmp_path, environment={}, stdin=stdin,
                              deadline=time.monotonic() + seconds, cancelled=cancelled, markers=markers)
    finally:
        os.close(stdin)


def test_deadline_ends_a_cli_that_hangs(tmp_path: Path) -> None:
    with pytest.raises(TimeoutError):
        run(tmp_path, "exec sleep 30", seconds=0.5)


def test_unbounded_output_is_stopped(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="output"):
        run(tmp_path, "while :; do echo oversized; done")


def test_cancellation_is_seen_while_the_cli_runs(tmp_path: Path) -> None:
    marker = tmp_path / "started"
    with pytest.raises(InterruptedError):
        run(tmp_path, ": > started; while :; do :; done", cancelled=marker.exists)


@pytest.mark.parametrize(("script", "message"), [
    ("echo 'usage limit account=secret-value'; exit 1", "native execution failed: exit 1 (usage limit)"),
    ("echo 'token=abc' >&2; exit 2", "native execution failed: exit 2"),
])
def test_a_failed_run_names_a_marker_and_never_the_line(tmp_path: Path, script: str, message: str) -> None:
    with pytest.raises(RuntimeError) as caught:
        run(tmp_path, script, markers=("usage limit",))
    assert str(caught.value) == message
