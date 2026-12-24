"""Shared supervision for subscription agent CLIs.

What is common to every CLI lives here, once: the bounded process supervision
(deadline, cancellation, capture bound, process-group kill) and the failure
report, which names at most a fixed marker the CLI printed, never the output
around it. A caller keeps only its own command line and output grammar.
"""
from __future__ import annotations

import os
from pathlib import Path
import selectors
import signal
import subprocess
import time
from typing import Callable, Optional, Sequence

MAX_CAPTURE_BYTES = 65_536


def first_marker(captured: bytes, markers: Sequence[str]) -> Optional[str]:
    """The first of ``markers`` that occurs in ``captured``, or None."""
    text = captured.decode("utf-8", "replace")
    return next((marker for marker in markers if marker in text), None)


class NativeExecutionError(RuntimeError):
    """Bounded failure report, with exact diagnostic lines kept as fixed markers."""

    def __init__(self, code: int, marker: Optional[str], diagnostic_markers: frozenset[str]) -> None:
        super().__init__("native execution failed: exit " + str(code) + (" (" + marker + ")" if marker else ""))
        self.diagnostic_markers = diagnostic_markers


def run_supervised(command: list[str], *, cwd: Path, environment: dict[str, str], stdin: int,
                   deadline: float, cancelled: Callable[[], bool],
                   markers: Sequence[str]) -> bytes:
    """Run one CLI to completion inside ``deadline``; return its stdout.

    stdin is an open file descriptor (an unlinked private file, so content never
    reaches argv or the environment and pipes cannot deadlock). stdout and stderr
    together are bounded by MAX_CAPTURE_BYTES. A non-zero exit raises RuntimeError
    "native execution failed: exit N", with " (<marker>)" when the output held one
    of ``markers``: provider diagnostics can carry content or credentials, so the
    caller records this bounded outcome, never raw stderr.
    """
    process = subprocess.Popen(command, cwd=cwd, env=environment, stdin=stdin,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               start_new_session=True)
    assert process.stdout is not None and process.stderr is not None
    output = bytearray()
    diagnostics = bytearray()  # stderr, scanned only for fixed markers on failure
    captured = 0
    try:
        with selectors.DefaultSelector() as selector:
            _ = selector.register(process.stdout, selectors.EVENT_READ, True)
            _ = selector.register(process.stderr, selectors.EVENT_READ, False)
            while selector.get_map() or process.poll() is None:
                if cancelled():
                    raise InterruptedError("native execution cancelled")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("native execution deadline exceeded")
                for key, _mask in selector.select(min(remaining, 0.1)):
                    chunk = os.read(key.fd, 4096)
                    if not chunk:
                        _ = selector.unregister(key.fileobj)
                        continue
                    captured += len(chunk)
                    if captured > MAX_CAPTURE_BYTES:
                        raise ValueError("native output exceeds capture bound")
                    (output if key.data is True else diagnostics).extend(chunk)
        try:
            code = process.wait(timeout=max(0.001, deadline - time.monotonic()))
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError("native execution deadline exceeded") from exc
        if code != 0:
            marker = first_marker(bytes(output) + b"\n" + bytes(diagnostics), markers)
            lines = set(diagnostics.decode("utf-8", "replace").splitlines())
            raise NativeExecutionError(code, marker, frozenset(lines.intersection(markers)))
        return bytes(output)
    finally:
        # Kill the session even if the leader exited with children holding
        # inherited pipes. A qualified OS sandbox must prevent detachment.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass  # No process group remains; wait below verifies leader exit.
        _ = process.wait()
        process.stdout.close()
        process.stderr.close()
