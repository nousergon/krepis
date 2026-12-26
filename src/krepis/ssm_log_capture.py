"""Run a command, capture its output to a log file, and ship the log to S3.

For commands started by SSM, whose own output is truncated at 24 KB and whose
host may be gone afterwards. :func:`run` tees the merged stdout and stderr of an
inner command to a local file and to its own stdout, uploads the file when the
command ends, and returns the command's exit code.

CLI::

    python -m krepis.ssm_log_capture run --slug <X> --log /var/log/<X>.log
        [--step-name <N>] [--correlation-id <ID>] -- <inner-cmd...>

S3 key: ``_ssm_logs/{slug}/{YYYY-MM-DD}/{hostname}-{HHMMSSZ}[-{correlation_id}].log``,
with the UTC time at exit.

The inner exit code always reaches the caller. A failed upload is logged and
swallowed, so that it cannot mask that code. A failing command also gets one
line on stderr that names the step and the likely cause
(:func:`format_subprocess_failure`).

The capture ends with the inner command, not with its output pipe: a background
process that the command leaves behind would hold the pipe open for ever. See
:data:`ORPHAN_DRAIN_SECONDS`.

The correlation id comes from ``--correlation-id`` or ``$RUN_TOKEN``; without
either, the CLI generates one and warns. It is written as the first line of the
log, added to the S3 key, and exported to the inner command as ``$RUN_TOKEN`` so
that nested work uses the same id.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import select
import signal
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Final, Optional, Protocol, cast

from . import resource_kill
from krepis import rss_budget, s3_surface

logger = logging.getLogger(__name__)


class _S3Uploader(Protocol):
    """The one boto3 S3 client method this module calls (boto3 ships no stubs)."""

    def upload_file(self, filename: str, bucket: str, key: str, /) -> None: ...

DEFAULT_BUCKET: Final[str] = "alpha-engine-research"
S3_PREFIX: Final[str] = "_ssm_logs"

#: Declared S3 surface (``krepis.s3_surface``).
S3_SURFACE = (s3_surface.literal("_ssm_logs", s3_surface.MODE_READWRITE),)

# Env var for the correlation id when ``--correlation-id`` is not passed.
CORRELATION_ID_ENV_VAR: Final[str] = "RUN_TOKEN"

# Set by the SSM agent for long-running commands. Source for an auto-generated
# correlation id.
SSM_COMMAND_ID_ENV_VAR: Final[str] = "SSM_COMMAND_ID"

# ── Orphan holdover ──────────────────────────────────────────────────────────
#
# EOF on the output pipe arrives when its last holder closes it, not when the
# inner command exits. A background process left behind by the command would keep
# the read loop blocked until the SSM timeout kills this process, and the log
# would never be uploaded. So the direct child's exit ends the capture, and a
# pipe still held after it is reported and its holders are killed.
#
#: Seconds of SILENCE tolerated after the direct child has exited before the
#: remaining pipe holders are killed. Output still in the pipe is read first.
ORPHAN_DRAIN_SECONDS: Final[float] = 5.0

#: Poll granularity for the read loop. Bounds how long a quiet-but-live command
#: waits between `poll()` checks; costs nothing on a chatty one.
_READ_POLL_SECONDS: Final[float] = 0.5

#: Seconds an orphaned process group gets after SIGTERM before SIGKILL.
_ORPHAN_SIGKILL_GRACE_SECONDS: Final[float] = 2.0

#: Env override for :data:`ORPHAN_DRAIN_SECONDS`.
ORPHAN_DRAIN_ENV_VAR: Final[str] = "KREPIS_SSM_ORPHAN_DRAIN_S"


def _orphan_drain_seconds() -> float:
    """Resolve the post-exit silence budget from the env, else the default."""
    raw = os.environ.get(ORPHAN_DRAIN_ENV_VAR)
    if not raw:
        return ORPHAN_DRAIN_SECONDS
    try:
        value = float(raw)
    except ValueError:
        logger.warning(
            "ssm_log_capture: %s=%r is not a number — using default %.1fs",
            ORPHAN_DRAIN_ENV_VAR,
            raw,
            ORPHAN_DRAIN_SECONDS,
        )
        return ORPHAN_DRAIN_SECONDS
    if value <= 0:
        logger.warning(
            "ssm_log_capture: %s=%r is not positive — using default %.1fs",
            ORPHAN_DRAIN_ENV_VAR,
            raw,
            ORPHAN_DRAIN_SECONDS,
        )
        return ORPHAN_DRAIN_SECONDS
    return value


def _kill_orphan_group(pgid: int) -> str:
    """SIGTERM then SIGKILL an orphaned process group. Never raises.

    ``pgid`` is the direct child's pid, which is also its group id because
    :func:`run` starts it with ``start_new_session=True``. ``os.getpgid(pid)``
    fails once the child has been reaped, so the caller keeps the pid. The
    signal cannot reach this process, which is in another group. Returns a
    description of what happened.
    """
    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError) as exc:
        return "{}: {}".format(type(exc).__name__, exc)
    deadline = time.monotonic() + _ORPHAN_SIGKILL_GRACE_SECONDS
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
        except (ProcessLookupError, OSError):
            return "SIGTERM"
        time.sleep(0.1)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError) as exc:
        return "SIGTERM, then {}: {}".format(type(exc).__name__, exc)
    return "SIGTERM then SIGKILL"


def _child_env(
    env: dict[str, str] | None, correlation_id: str | None
) -> dict[str, str]:
    """Build the inner command's environment, carrying the correlation id down.

    A command that starts nested work reads the id from ``$RUN_TOKEN`` and has
    no other way to learn it. ``env`` replaces the base environment; the id is
    set on top of it.
    """
    child = dict(env) if env is not None else os.environ.copy()
    if correlation_id:
        child[CORRELATION_ID_ENV_VAR] = correlation_id
    return child


def _exit_key(
    slug: str,
    *,
    now: datetime | None = None,
    host: str | None = None,
    correlation_id: str | None = None,
) -> str:
    """Compute the S3 key for the log upload at exit time.

    Layout: ``_ssm_logs/{slug}/{YYYY-MM-DD}/{hostname}-{HHMMSSZ}.log``, with
    ``-{correlation_id}`` before the suffix when given.
    """
    now = now or datetime.now(timezone.utc)
    host = host or socket.gethostname()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H%M%SZ")
    suffix = f"-{correlation_id}" if correlation_id else ""
    return f"{S3_PREFIX}/{slug}/{date_str}/{host}-{time_str}{suffix}.log"


def _ship_log_to_s3(
    slug: str, log_path: Path, bucket: str, *, correlation_id: str | None = None
) -> tuple[bool, str]:
    """Upload ``log_path`` to S3.

    Returns ``(ok, detail)``, never raises.
    """
    key = _exit_key(slug, correlation_id=correlation_id)
    if not log_path.exists():
        return False, f"log file not found: {log_path}"
    try:
        import boto3  # pyright: ignore[reportMissingTypeStubs]  # boto3 ships no stubs

        s3 = cast("_S3Uploader", boto3.client("s3"))  # pyright: ignore[reportUnknownMemberType]  # boto3 ships no stubs
        s3.upload_file(str(log_path), bucket, key)
        return True, f"s3://{bucket}/{key}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


#: Lines worth leading a failure message with. Broad on purpose: they come from
#: Python logging, tracebacks, shells and Go binaries, and a miss costs the
#: reader a fetch of the whole log.
_CAUSE_RE = re.compile(
    r"(Traceback \(most recent call last\)|^\s*raise\b|\bERROR\b|\bCRITICAL\b"
    r"|\bphase failed\b|\bstatus=error\b|\b[A-Za-z_]*Error\b|\b[A-Za-z_]*Exception\b"
    r"|^\s*assert\b|\bFAILED\b|\bfatal:)"
)

#: A resource kill (OOM or timeout) is tracked apart from :data:`_CAUSE_RE` and
#: takes priority over it. Bash's own message ("line N: <pid> Killed <command>")
#: has no ERROR or FAILED in it, so a later generic error line would otherwise
#: replace it. The private names are used by consumers' contract tests.
_RESOURCE_KILL_RE = resource_kill.KILL_LINE_RE
_OOM_RETURNCODES = resource_kill.OOM_RETURNCODES
#: A killer never writes through the victim's own logging handler, so an
#: INFO/DEBUG line is never a kill line, even with a kill token in it.
_STRUCTURED_LOG_LINE_RE = resource_kill.STRUCTURED_LOG_LINE_RE


def _classify_resource_kill(
    returncode: int | None,
    kill_line: str | None,
    *,
    peak_rss_kb: int | None = None,
    mem_total_kb: int | None = None,
) -> str | None:
    """Return ``"OOM"``, ``"TIMEOUT"``, or ``None`` (not a resource kill).

    See :func:`krepis.resource_kill.classify`. ``returncode`` is authoritative
    when it survived; ``kill_line`` helps when an intermediate shell turned it
    into a bare ``exit 1``. A measured ``peak_rss_kb`` / ``mem_total_kb`` with
    headroom vetoes an OOM match that rests on text alone.
    """
    return resource_kill.classify(
        returncode=returncode,
        kill_line=kill_line,
        peak_rss_kb=peak_rss_kb,
        mem_total_kb=mem_total_kb,
    )


#: Cap on either line in a failure message, so that both fit where the message
#: is shown (SSM's stderr limit, a chat message).
_FAILURE_LINE_CLIP = 400


def _clip(line: str | None) -> str:
    if not line:
        return "no output captured"
    line = line.strip()
    if len(line) <= _FAILURE_LINE_CLIP:
        return line
    return line[:_FAILURE_LINE_CLIP] + f"… (+{len(line) - _FAILURE_LINE_CLIP} chars)"


def format_subprocess_failure(
    step_name: str,
    *,
    returncode: int,
    last_output_line: str | None = None,
    cause_line: str | None = None,
    kill_line: str | None = None,
    peak_rss_kb: int | None = None,
    mem_total_kb: int | None = None,
) -> str:
    """Format a terminal-failure message naming the failing step + its cause.

    The last line of a failing run is usually the exit path, not the cause, so
    ``cause_line`` leads when the two differ and the last line is appended.

    A resource kill is named as such: the message then leads with ``RESOURCE
    KILL (OOM): `` or ``RESOURCE KILL (TIMEOUT): `` and the kill line.

    Args:
        step_name: human-readable label for the failing step
            (e.g. ``"morning-enrich"``, ``"spot-train"``).
        returncode: the subprocess return code (non-zero indicates failure).
        last_output_line: the last non-empty line of merged stdout/stderr
            captured from the failing subprocess, or ``None`` when no
            output was captured (setup failure, empty output).
            cause_line: the last line matching :data:`_CAUSE_RE`, or ``None``.
            kill_line: the last line matching :data:`_RESOURCE_KILL_RE`, or
                ``None``. Leads the message before ``cause_line`` when a
                resource kill is classified.
            peak_rss_kb: measured peak memory of the workload, from
                :mod:`krepis.rss_budget`, or ``None``.
            mem_total_kb: total memory of the box from the same reading, or
                ``None``.

        Returns:
            A single-line string suitable for ``stderr``.

    Example output::

        ssm_log_capture: RESOURCE KILL (OOM): [evaluate.py] failed (rc=137) — bash: line 31: 26756 Killed   python -u evaluate.py --mode diagnostics (last output: Instance terminated; S3 staging cleaned.)
    """
    classification = _classify_resource_kill(
        returncode, kill_line, peak_rss_kb=peak_rss_kb, mem_total_kb=mem_total_kb
    )
    if classification:
        head = (
            f"ssm_log_capture: RESOURCE KILL ({classification}): "
            f"[{step_name}] failed (rc={returncode})"
        )
        lead = kill_line or cause_line
        if lead and lead != last_output_line:
            return f"{head} — {_clip(lead)} (last output: {_clip(last_output_line)})"
        if lead:
            return f"{head} — {_clip(lead)}"
        return f"{head} — no kill line captured; last output: {_clip(last_output_line)}"

    head = f"ssm_log_capture: ERROR: [{step_name}] failed (rc={returncode})"
    if cause_line and cause_line != last_output_line:
        return f"{head} — {_clip(cause_line)} (last output: {_clip(last_output_line)})"
    if cause_line or last_output_line:
        return f"{head} — {_clip(cause_line or last_output_line)}"
    return f"{head} — no output captured"


def _resolve_correlation_id(cli_arg: str | None) -> str | None:
    """Correlation id from ``--correlation-id``, else ``$RUN_TOKEN``, else ``None``.

    The CLI generates one for ``None``.
    """
    if cli_arg:
        return cli_arg
    env_val = os.environ.get(CORRELATION_ID_ENV_VAR)
    if env_val:
        return env_val
    return None


def _auto_generate_correlation_id() -> str:
    """``$SSM_COMMAND_ID`` when the SSM agent set it, else a fresh uuid4."""
    ssm_id = os.environ.get(SSM_COMMAND_ID_ENV_VAR)
    if ssm_id:
        return ssm_id
    return str(uuid.uuid4())


def _write_correlation_header(logf: IO[bytes], correlation_id: str | None) -> None:
    """Write the ``# correlation-id: ...`` first line. Never raises."""
    if not correlation_id:
        return
    try:
        header = f"# correlation-id: {correlation_id}\n".encode("utf-8")
        logf.write(header)
        logf.flush()
    except Exception:
        pass


@dataclass
class _Seen:
    """The lines seen so far in a command's output, for the failure message."""

    last_output_line: Optional[str] = None
    # Rarely the last line: the run usually continues to a generic exit.
    cause_line: Optional[str] = None
    # Tracked apart from the cause, so that a later generic error line cannot
    # replace it.
    kill_line: Optional[str] = None
    # Last krepis.rss_budget reading, if the workload ran under that harness.
    rss_reading: Optional[dict[str, object]] = None
    # Buffer for tracking last meaningful line across chunk boundaries
    _partial: str = ""

    def feed(self, chunk: bytes) -> None:
        """Track the lines in ``chunk``, joining it to the unfinished line."""
        decoded = chunk.decode("utf-8", errors="replace")
        lines = (self._partial + decoded).split("\n")
        self._partial = lines.pop() if lines else ""
        for line in lines:
            stripped = line.strip()
            if stripped:
                self.last_output_line = stripped
                if _STRUCTURED_LOG_LINE_RE.search(stripped):
                    if _CAUSE_RE.search(stripped):
                        self.cause_line = stripped
                elif _RESOURCE_KILL_RE.search(stripped):
                    self.kill_line = stripped
                elif _CAUSE_RE.search(stripped):
                    self.cause_line = stripped
                reading = rss_budget.parse_reading(stripped)
                if reading is not None:
                    self.rss_reading = reading


def _drain(proc: subprocess.Popen[bytes], logf: IO[bytes], seen: _Seen) -> str | None:
    """Tee the child's output to stdout and ``logf`` until the capture ends.

    Returns the note about a process that still holds the pipe, or ``None``.
    """
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    drain_budget = _orphan_drain_seconds()
    # Set when the DIRECT child has exited but the pipe is still held.
    quiet_since: Optional[float] = None
    while True:
        # Poll instead of blocking in os.read, so that the direct
        # child's exit is seen while a descendant holds the pipe.
        readable, _, _ = select.select([fd], [], [], _READ_POLL_SECONDS)
        if readable:
            chunk = os.read(fd, 8192)
            if not chunk:
                break  # true EOF: no writer left
            quiet_since = None
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
            logf.write(chunk)
            logf.flush()
            # Track last non-empty output line for the failure message
            seen.feed(chunk)
            continue
        # A live child is merely slow.
        if proc.poll() is None:
            quiet_since = None
            continue
        # The child has exited; something it left holds the pipe.
        if quiet_since is None:
            quiet_since = time.monotonic()
        elif time.monotonic() - quiet_since >= drain_budget:
            return (
                "ssm_log_capture: the inner command exited but left a "
                "process holding its output pipe; capture ended after "
                "{:.0f}s of silence rather than waiting for an EOF that "
                "cannot arrive. A leaked "
                "background process in the launcher is a DEFECT — "
                "unfixed it converts any early failure into a full-"
                "budget timeout with no log shipped."
            ).format(drain_budget)
    return None


def _ship(slug: str, log_path: Path, bucket: str, correlation_id: str | None) -> None:
    """Upload the finished log to S3, logging the outcome. Never raises."""
    try:
        ok, detail = _ship_log_to_s3(
            slug, log_path, bucket, correlation_id=correlation_id
        )
        if ok:
            logger.info("ssm_log_capture: shipped %s", detail)
            print(f"ssm_log_capture: shipped {detail}", file=sys.stderr)
        else:
            logger.warning("ssm_log_capture: ship failed (%s)", detail)
            print(f"ssm_log_capture: log ship to S3 FAILED: {detail}", file=sys.stderr)
    except Exception:
        pass


def run(
    slug: str,
    log_path: Path | str,
    cmd: list[str],
    *,
    bucket: str | None = None,
    env: dict[str, str] | None = None,
    correlation_id: str | None = None,
    step_name: str | None = None,
) -> int:
    """Run ``cmd``, tee output to ``log_path`` and parent stdout, ship the log on exit.

    On a non-zero exit, a message naming the step and its likely cause is
    printed to stderr and appended to the log.

    Args:
        slug: log slug used in the S3 key (e.g., ``"morning-enrich"``).
        log_path: local log path to tee to (e.g., ``"/var/log/morning-enrich.log"``).
        cmd: inner command as a list of argv (passed to subprocess
                directly, without a shell).
            bucket: S3 bucket override (default: :data:`DEFAULT_BUCKET`).
            env: base environment for the subprocess (default: inherit). The
                correlation id is set on top as ``$RUN_TOKEN``.
            correlation_id: run id for the log header, the S3 key and the child.
                ``None`` takes ``$RUN_TOKEN``; without that there is no id.
            step_name: name used in the failure message; defaults to ``slug``.

    Returns:
        Inner command's exit code. ``127`` if the subprocess could not
        start (matches bash ``command not found`` convention).
    """
    bucket = bucket or DEFAULT_BUCKET
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_correlation_id = _resolve_correlation_id(correlation_id)
    step = step_name or slug

    seen = _Seen()
    exit_code = 1
    orphan_note: Optional[str] = None
    try:
        with open(log_path, "wb") as logf:
            _write_correlation_header(logf, resolved_correlation_id)
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=_child_env(env, resolved_correlation_id),
                # Own process group, so that leaked descendants can be signalled
                # without reaching this process.
                start_new_session=True,
            )
            # Also the group id; os.getpgid() fails once the child is reaped.
            child_pgid = proc.pid
            orphan_note = _drain(proc, logf, seen)
            proc.wait()
            exit_code = proc.returncode
            if orphan_note is not None:
                disposition = _kill_orphan_group(child_pgid)
                orphan_note += " Orphan group {} terminated ({}).".format(
                    child_pgid, disposition
                )
                logger.warning("%s", orphan_note)
                print(orphan_note, file=sys.stderr)
                logf.write((orphan_note + "\n").encode("utf-8"))
                logf.flush()
    except FileNotFoundError as exc:
        msg = f"krepis.ssm_log_capture: cannot exec {cmd!r}: {exc}\n"
        _append_log(log_path, msg)
        print(msg, file=sys.stderr)
        exit_code = 127
    except Exception as exc:
        msg = f"krepis.ssm_log_capture: subprocess setup failed: {type(exc).__name__}: {exc}\n"
        _append_log(log_path, msg)
        print(msg, file=sys.stderr)
        exit_code = 127

    try:
        if exit_code != 0:
            failure_msg = format_subprocess_failure(
                step,
                returncode=exit_code,
                last_output_line=seen.last_output_line,
                cause_line=seen.cause_line,
                kill_line=seen.kill_line,
                # The reading is parsed JSON; the harness writes these as ints.
                peak_rss_kb=cast("int | None", (seen.rss_reading or {}).get("peak_rss_kb")),
                mem_total_kb=cast("int | None", (seen.rss_reading or {}).get("mem_total_kb")),
            )
            print(failure_msg, file=sys.stderr)
            _append_log(log_path, failure_msg + "\n")
    except Exception:
        pass

    _ship(slug, log_path, bucket, resolved_correlation_id)

    return exit_code


def _append_log(log_path: Path, msg: str) -> None:
    """Best-effort append to the log file. Never raises."""
    try:
        with open(log_path, "ab") as logf:
            logf.write(msg.encode("utf-8"))
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m krepis.ssm_log_capture",
        description=(
            "Run an inner command with stdout/stderr tee'd to a local log "
            "file + parent stdout, ship the log to S3 on exit, propagate "
            "the inner exit code. The institutional replacement for the "
            "inline `trap 'aws s3 cp ...' EXIT` pattern that broke under "
            "ASL States.Array escape semantics."
        ),
    )
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    run_p = subparsers.add_parser(
        "run",
        help="Run a command with log capture + S3 ship-on-exit.",
    )
    run_p.add_argument(
        "--slug",
        required=True,
        help=(
            "Log slug for the S3 key (e.g., 'morning-enrich'). Identifies "
            "the SSM step under the _ssm_logs/ tree."
        ),
    )
    run_p.add_argument(
        "--log",
        required=True,
        help="Local log file path (e.g., /var/log/morning-enrich.log).",
    )
    run_p.add_argument(
        "--bucket",
        default=None,
        help=f"S3 bucket override (default: {DEFAULT_BUCKET}).",
    )
    run_p.add_argument(
        "--step-name",
        default=None,
        help=(
            "Human-readable name for the failing step in the failure message "
            "(defaults to --slug when not provided)."
        ),
    )
    run_p.add_argument(
        "--correlation-id",
        default=None,
        help=(
            "Run/execution correlation id embedded in the log file header "
            "and S3 key for traceability. Falls back to $RUN_TOKEN env var, "
            "then to an auto-generated id ($SSM_COMMAND_ID or uuid4) with a "
            "WARNING — absence degrades gracefully, never hard-fails."
        ),
    )
    run_p.add_argument(
        "inner_cmd",
        nargs=argparse.REMAINDER,
        help=(
            "Inner command after `--`, e.g., "
            "`-- bash infrastructure/spot_data_weekly.sh --morning-enrich-only`."
        ),
    )

    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING)

    inner: list[str] = args.inner_cmd or []
    if inner and inner[0] == "--":
        inner = inner[1:]
    if not inner:
        parser.error("inner command required after `--`")

    # Generate rather than fail: a missing id must not stop the workload.
    correlation_id = args.correlation_id or os.environ.get(CORRELATION_ID_ENV_VAR)
    if not correlation_id:
        correlation_id = _auto_generate_correlation_id()
        logger.warning(
            "ssm_log_capture: no --correlation-id and no $%s — auto-generated "
            "correlation id %r (traceability degraded: logs will not correlate "
            "to the triggering execution without it)",
            CORRELATION_ID_ENV_VAR, correlation_id,
        )

    return run(
        args.slug,
        args.log,
        list(inner),
        bucket=args.bucket,
        correlation_id=correlation_id,
        step_name=args.step_name,
    )


if __name__ == "__main__":
    sys.exit(main())
