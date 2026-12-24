"""Tell a resource kill (out of memory or timeout) from an ordinary failure.

A killed process cannot report what happened, so any one of three signals is
enough:

1. A return code, when it survives. Many launchers turn a 137 into a 1.
2. SSM's terminal status ``TimedOut``: the agent killed the command before there
   was an exit code.
3. A kill line in the captured output, from the shell, the kernel or a runtime.
   It is written at the moment of death, so the last one counts and the tail of
   the output is enough.

:func:`format_cause` always prints ``limit=`` and ``observed=``, with ``unknown``
where the value is missing.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Final, Optional, Sequence

#: The only two classifications. Consumers match on these words.
OOM: Final[str] = "OOM"
TIMEOUT: Final[str] = "TIMEOUT"

#: Return codes that mean "killed for memory". 137 = 128+SIGKILL (POSIX shell
#: exit-code convention); -9 = SIGKILL as a Python negative ``returncode``.
OOM_RETURNCODES: Final[frozenset[int]] = frozenset({137, -9})

#: 124 is the ``timeout`` command's exit code; 143 = 128+SIGTERM; -14/-15 =
#: SIGALRM/SIGTERM as Python negative return codes.
TIMEOUT_RETURNCODES: Final[frozenset[int]] = frozenset({124, 143, -14, -15})

#: SSM's terminal status for a command it killed at ``executionTimeout``.
TIMEOUT_STATUSES: Final[frozenset[str]] = frozenset({"TimedOut"})

#: Lines that name a memory kill. Broad on purpose: they come from bash, the
#: kernel, glibc, CPython and Go.
OOM_LINE_RE: Final = re.compile(
    r"\bKilled\b"
    r"|\boom.?killer\b"
    r"|[Oo]ut of memory"
    r"|oom.?kill"
    r"|Cannot allocate memory"
    r"|\bMemoryError\b"
    r"|\bSIGKILL\b"
    r"|\bsignal 9\b"
)

#: Lines that name a time kill. The two watchdog names are systemd units that
#: power the box off.
#:
#: A bare ``timed out`` is left out: HTTP clients log it for a request that then
#: succeeds on retry, and a false resource kill can stop a legitimate relaunch.
TIMEOUT_LINE_RE: Final = re.compile(
    r"\bexecutionTimeout\b"
    r"|\bExecutionTimedOut\b"
    r"|\bSIGALRM\b"
    r"|\balpha-engine-watchdog\b"
    r"|\bec2-spot-watchdog\b"
    r"|\bTimeoutExpired\b"
)

#: Either kind of kill line.
KILL_LINE_RE: Final = re.compile(
    "(?:{})|(?:{})".format(OOM_LINE_RE.pattern, TIMEOUT_LINE_RE.pattern)
)

#: An ``INFO`` or ``DEBUG`` record of the victim's own logger. A killer never
#: writes through it, so such a line is never a kill line, whatever words it has.
STRUCTURED_LOG_LINE_RE: Final = re.compile(r"\b(?:INFO|DEBUG)\b\s*\[")

#: Cap on a rendered kill line, so that it fits beside the other fields where the
#: message is shown.
KILL_LINE_CLIP: Final[int] = 400

#: Rendered where a value is not known.
UNKNOWN: Final[str] = "unknown"

#: Why an OOM has no observed value.
OOM_OBSERVED_UNAVAILABLE: Final[str] = (
    "unavailable (a SIGKILLed process reports no peak RSS)"
)


def _clip(line: Optional[str]) -> str:
    if not line:
        return ""
    line = line.strip()
    if len(line) <= KILL_LINE_CLIP:
        return line
    return line[:KILL_LINE_CLIP] + "... (+{} chars)".format(len(line) - KILL_LINE_CLIP)


def find_kill_line(text: Optional[str]) -> Optional[str]:
    """Return the last kill line in ``text``, or ``None``.

    Lines matching :data:`STRUCTURED_LOG_LINE_RE` are skipped.
    """
    if not text:
        return None
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if not stripped or STRUCTURED_LOG_LINE_RE.search(stripped):
            continue
        if KILL_LINE_RE.search(stripped):
            return stripped
    return None


def classify(
    *,
    returncode: Optional[int] = None,
    status: Optional[str] = None,
    kill_line: Optional[str] = None,
    text: Optional[str] = None,
    peak_rss_kb: Optional[int] = None,
    mem_total_kb: Optional[int] = None,
) -> Optional[str]:
    """Return :data:`OOM`, :data:`TIMEOUT`, or ``None`` (not a resource kill).

    Any one signal is enough. ``status`` is SSM's terminal status. ``text`` is
    scanned with :func:`find_kill_line` when ``kill_line`` is not given; pass
    the tail of the output.

    OOM wins over TIMEOUT when both match. An OOM match that rests on a line
    alone is dropped when ``peak_rss_kb`` and ``mem_total_kb``, a measurement
    of the run by :mod:`krepis.rss_budget`, show headroom above that module's
    hard floor. An OOM return code is never dropped, because a sampled peak can
    miss a short spike.
    """
    if returncode in OOM_RETURNCODES:
        return OOM
    line = kill_line if kill_line is not None else find_kill_line(text)
    if line and OOM_LINE_RE.search(line):
        if not _oom_vetoed_by_measured_rss(peak_rss_kb, mem_total_kb):
            return OOM
    if returncode in TIMEOUT_RETURNCODES:
        return TIMEOUT
    if status and status in TIMEOUT_STATUSES:
        return TIMEOUT
    if line and TIMEOUT_LINE_RE.search(line):
        return TIMEOUT
    return None


def _oom_vetoed_by_measured_rss(
    peak_rss_kb: Optional[int], mem_total_kb: Optional[int]
) -> bool:
    """True when a measured RSS reading contradicts a text-only OOM match.

    Without both measurements, nothing is vetoed.
    """
    if peak_rss_kb is None or mem_total_kb is None:
        return False
    from krepis.rss_budget import HARD_HEADROOM_FLOOR, headroom

    try:
        free = headroom(peak_rss_kb, mem_total_kb)
    except ValueError:
        # mem_total_kb <= 0: a malformed reading vetoes nothing.
        return False
    return free > HARD_HEADROOM_FLOOR


def format_cause(
    *,
    classification: str,
    stage: str,
    returncode: Optional[int] = None,
    kill_line: Optional[str] = None,
    limit: Optional[str] = None,
    observed: Optional[str] = None,
) -> str:
    """Render the operator-facing cause line for a classified resource kill.

    Shape::

        RESOURCE KILL (OOM) stage=train rc=137 limit=<...> observed=<...>
        — bash: line 16: 26748 Killed  python -u train.py

    ``limit`` and ``observed`` are always present. A missing value is
    ``unknown``, or :data:`OOM_OBSERVED_UNAVAILABLE` for an OOM's observed
    value.
    """
    if observed is None and classification == OOM:
        observed = OOM_OBSERVED_UNAVAILABLE
    parts = [
        "RESOURCE KILL ({})".format(classification),
        "stage={}".format(stage or UNKNOWN),
        "rc={}".format(UNKNOWN if returncode is None else returncode),
        "limit={}".format(limit or UNKNOWN),
        "observed={}".format(observed or UNKNOWN),
    ]
    head = " ".join(parts)
    clipped = _clip(kill_line)
    if clipped:
        return "{} — {}".format(head, clipped)
    return "{} — no kill line survived in the captured output".format(head)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``classify`` for shell launchers.

    Exit 0 when a resource kill is classified, with the cause line on stdout;
    3 when it is not::

        if cause=$(... classify --stage "$S" --rc "$rc" --log "$L"); then
            echo "$cause" >&2
        fi

    An unreadable log is reported on stderr and does not change the exit code.
    """
    parser = argparse.ArgumentParser(
        prog="python -m krepis.resource_kill",
        description=(
            "Classify a terminal failure as an OOM / TIMEOUT resource kill and "
            "render the operator-facing cause line required by "
            "sf-pipeline-policy §3 (alpha-engine-config-I7442)."
        ),
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("classify", help="Classify and render a cause line.")
    p.add_argument("--stage", required=True, help="Stage name for the cause line.")
    p.add_argument("--rc", type=int, default=None, help="Observed return code.")
    p.add_argument("--status", default=None, help="SSM terminal status, if any.")
    p.add_argument(
        "--log",
        default=None,
        help="Path to a captured log to scan for a kill line ('-' for stdin).",
    )
    p.add_argument(
        "--tail-bytes",
        type=int,
        default=64 * 1024,
        help="Bytes of --log to scan, from the END (default: 65536).",
    )
    p.add_argument("--limit", default=None, help="The resource limit that was hit.")
    p.add_argument("--observed", default=None, help="The observed value, if known.")
    p.add_argument("--json", action="store_true", help="Emit a JSON object.")

    args = parser.parse_args(argv)

    text = None
    if args.log == "-":
        text = sys.stdin.read()
    elif args.log:
        try:
            with open(args.log, "rb") as fh:
                try:
                    fh.seek(-abs(args.tail_bytes), 2)
                except OSError:
                    fh.seek(0)
                text = fh.read().decode("utf-8", errors="replace")
        except OSError as exc:
            # The return code and status still classify without the log.
            print(
                "resource_kill: could not read {!r} ({}); "
                "classifying from rc/status only".format(args.log, exc),
                file=sys.stderr,
            )

    kill_line = find_kill_line(text)
    classification = classify(
        returncode=args.rc, status=args.status, kill_line=kill_line
    )
    if args.json:
        print(
            json.dumps(
                {
                    "classification": classification,
                    "stage": args.stage,
                    "returncode": args.rc,
                    "status": args.status,
                    "kill_line": kill_line,
                    "cause": (
                        format_cause(
                            classification=classification,
                            stage=args.stage,
                            returncode=args.rc,
                            kill_line=kill_line,
                            limit=args.limit,
                            observed=args.observed,
                        )
                        if classification
                        else None
                    ),
                }
            )
        )
        return 0 if classification else 3
    if not classification:
        return 3
    print(
        format_cause(
            classification=classification,
            stage=args.stage,
            returncode=args.rc,
            kill_line=kill_line,
            limit=args.limit,
            observed=args.observed,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
