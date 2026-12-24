"""Shared supervision for subscription agent CLIs run as native content workers.

A native runner (``codex_adapter.CodexAdapter``, ``claude_adapter.ClaudeAdapter``)
translates a resolved, qualified content route into one CLI invocation. What is
common to every runner lives here, once: the worker directory contract, the
bounded process supervision (deadline, cancellation, capture bound, process-group
kill) and the failure report, which names at most a fixed marker the CLI printed,
never the output around it. Each runner keeps only its own command line and
output grammar, so a new CLI family is one runner, not a copy of this file.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import time
from typing import Callable, Optional, Sequence
from urllib.parse import urlsplit

from .workload_admission import ContentCandidate, ContentRequest

MAX_CAPTURE_BYTES = 65_536


def validate_worker(*, binary: Path, home: Path, credential_home: Path, workdir: Path,
                    identities: Sequence[str], egress_url: str, upstream_host: str,
                    diagnostic_markers: Sequence[str]) -> None:
    """The worker contract every native runner's spec shares."""
    if any(not marker.strip() or len(marker) > 80 or not marker.isprintable()
           for marker in diagnostic_markers):
        raise ValueError("bounded printable diagnostic markers required")
    for path in (binary, home, credential_home, workdir):
        if not path.is_absolute() or path.is_symlink():
            raise ValueError("absolute non-symlink worker paths required")
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError("native executable required")
    for path in (home, credential_home, workdir):
        if not path.is_dir() or path.stat().st_mode & 0o077:
            raise ValueError("private worker directories required")
    if len({p.resolve() for p in (home, credential_home, workdir)}) != 3:
        raise ValueError("separate worker, credential and work directories required")
    for value in identities:
        if not value.strip() or len(value) > 512:
            raise ValueError("bounded deployment identity required")
    url = urlsplit(egress_url)
    if (url.scheme not in {"http", "https"} or not url.hostname
            or url.username or url.password or url.query or url.fragment):
        raise ValueError("invalid qualified egress URL")
    if not re.fullmatch(r"[a-zA-Z0-9.-]+", upstream_host):
        raise ValueError("invalid upstream host")


@dataclass(frozen=True)
class ServedEvidence:
    """Independent transport evidence that one execution was served on its route."""

    execution_id: str
    thread_id: str
    adapter_id: str
    qualification_ref: str
    served_model: str
    receipt_id: str


def admit(request: ContentRequest, candidate: ContentCandidate, content: str, *, adapter_id: str,
          qualification_ref: str, deadline: float, cancelled: Callable[[], bool]) -> None:
    """Refuse a request before any program runs, in the order every runner shares."""
    if deadline - time.monotonic() <= 0:
        raise TimeoutError("native execution deadline exceeded")
    if not request.execution_id:
        raise ValueError("durably minted execution identity required")
    if os.name != "posix":
        raise ValueError("qualified POSIX worker required")
    if (candidate.adapter_id != adapter_id
            or candidate.qualification_ref != qualification_ref
            or candidate.execution_class != "content" or candidate.billing != "subscription"):
        raise ValueError("candidate does not match qualified native adapter")
    if len(content.encode("utf-8")) != request.input_bytes:
        raise ValueError("complete input size mismatch")
    if cancelled():
        raise InterruptedError("native execution cancelled")


def receipt(request: ContentRequest, candidate: ContentCandidate, thread_id: str, *, deadline: float,
            cancelled: Callable[[], bool],
            served_evidence: Callable[[str, str, float], Optional[ServedEvidence]],
            ) -> ServedEvidence:
    """The evidence that counts an answer, or the refusal every runner shares.

    ``thread_id`` is the identity this run reported to the egress (the session or
    thread the CLI chose). The reader is trusted local transport infrastructure that
    must return within the supplied remaining-seconds budget; late replies are refused.
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("native execution deadline exceeded before receipt")
    if cancelled():
        raise InterruptedError("native execution cancelled before receipt")
    evidence = served_evidence(request.execution_id, thread_id, remaining)
    if time.monotonic() >= deadline:
        raise TimeoutError("served-route evidence deadline exceeded")
    if cancelled():
        raise InterruptedError("native execution cancelled during receipt")
    if (evidence is None or evidence.execution_id != request.execution_id
            or evidence.thread_id != thread_id
            or evidence.adapter_id != candidate.adapter_id
            or evidence.qualification_ref != candidate.qualification_ref):
        raise ValueError("matching served-route evidence required")
    return evidence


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


