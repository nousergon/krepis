"""Progress heartbeats for long-running phases.

A phase that logs a heartbeat more often than its timeout lets an operator tell "slow"
from "stuck".

Python::

    last = None
    for batch in batches:
        process(batch)
        last = emit_heartbeat_if_elapsed("enrich", last_heartbeat_at=last)

Bash, as a background process that is killed when the phase ends::

    python -m krepis.heartbeat emit --slug spot-train --interval 300 &
    HEARTBEAT_PID=$!
    trap 'kill "$HEARTBEAT_PID" 2>/dev/null || true' EXIT
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

# Default interval in seconds. A phase with a timeout of N seconds should use at most
# ``min(N // 3, HEARTBEAT_INTERVAL_S)``.
HEARTBEAT_INTERVAL_S: int = 300


def emit_heartbeat(slug: str, *, interval_s: int = HEARTBEAT_INTERVAL_S) -> None:
    """Log one heartbeat at INFO and print it to stderr.

    Args:
        slug: Name of the phase.
        interval_s: Interval that the caller keeps; it is only shown in the text.

    Example output::

        HEARTBEAT [spot-train] alive at 2026-07-23T12:00:00+00:00 (interval=300s)
    """
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    msg = f"HEARTBEAT [{slug}] alive at {now} (interval={interval_s}s)"
    logger.info(msg)
    # stderr reaches the captured output also when logging is not configured.
    print(msg, file=sys.stderr)


def emit_heartbeat_if_elapsed(
    slug: str,
    *,
    interval_s: int = HEARTBEAT_INTERVAL_S,
    last_heartbeat_at: float | None = None,
    now: float | None = None,
) -> float:
    """Emit a heartbeat if ``interval_s`` seconds have passed since the last one.

    Args:
        slug: Name of the phase.
        interval_s: Least number of seconds between heartbeats.
        last_heartbeat_at: The value that the last call returned, or ``None``
            for the first call, which always emits.
        now: Replaces ``time.monotonic()`` in tests.

    Returns:
        The time of the last heartbeat; pass it to the next call.
    """
    now = now if now is not None else time.monotonic()
    if last_heartbeat_at is None or (now - last_heartbeat_at) >= interval_s:
        emit_heartbeat(slug, interval_s=interval_s)
        return now
    return last_heartbeat_at or 0.0


def _heartbeat_loop(slug: str, *, interval_s: int = HEARTBEAT_INTERVAL_S) -> None:
    """Emit heartbeats until the process is killed."""
    while True:
        emit_heartbeat(slug, interval_s=interval_s)
        time.sleep(interval_s)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m krepis.heartbeat",
        description=(
            "Emit progress heartbeats for a long-running phase at a declared "
            "cadence (§116 rule 5).  Run as a background subprocess from bash "
            "and kill it when the phase completes."
        ),
    )
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    emit_p = subparsers.add_parser(
        "emit",
        help="Emit heartbeats on an infinite loop until killed.",
    )
    emit_p.add_argument(
        "--slug",
        required=True,
        help="Slug identifying the long-running phase (e.g. 'spot-train').",
    )
    emit_p.add_argument(
        "--interval",
        type=int,
        default=HEARTBEAT_INTERVAL_S,
        help=(
            f"Heartbeat cadence in seconds (default: {HEARTBEAT_INTERVAL_S}).  "
            "Shorter than one third of the phase's total timeout."
        ),
    )

    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING)

    if args.cmd == "emit":
        _heartbeat_loop(args.slug, interval_s=args.interval)

    return 0


if __name__ == "__main__":
    sys.exit(main())
