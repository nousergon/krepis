"""Compare the use of a quota with a straight-line pace through its window.

For a quota that resets at a fixed interval. A pace check warns early in the window; a
fixed threshold such as 85% warns only when most of the quota is gone::

    anchor = datetime(2026, 6, 28, 20, 59)   # one observed reset
    now = datetime(2026, 7, 2, 20, 59)       # 4 days into the window
    status = pace_check(used_frac=0.70, now=now, anchor=anchor, period=timedelta(days=7))
    status.exceeded       # True: 70% used after 57% of the window

Nothing here does I/O; the caller measures the use.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta


def reset_window(now: datetime, anchor: datetime, period: timedelta) -> tuple[datetime, datetime]:
    """Return ``(window_start, next_reset)`` of the window that contains ``now``.

    ``anchor`` is any observed reset. ``now`` and ``anchor`` must both be naive or
    both have a time zone.
    """
    k = (now - anchor) // period
    start = anchor + k * period
    if start > now:
        start -= period
    return start, start + period


def elapsed_fraction(now: datetime, anchor: datetime, period: timedelta) -> float:
    """Return the part of the current window that has passed, from 0.0 to 1.0."""
    start, _ = reset_window(now, anchor, period)
    frac = (now - start) / period
    return max(0.0, min(1.0, frac))


@dataclass(frozen=True)
class PaceStatus:
    """Use of a quota against the straight-line pace.

    ``overrun`` is ``used_frac - elapsed_frac``; ``exceeded`` is True when it is
    positive.
    """

    elapsed_frac: float
    used_frac: float
    overrun: float
    exceeded: bool


def pace_check(used_frac: float, now: datetime, anchor: datetime, period: timedelta) -> PaceStatus:
    """Compare ``used_frac``, the used part of the quota, with the elapsed time."""
    elapsed = elapsed_fraction(now, anchor, period)
    overrun = used_frac - elapsed
    return PaceStatus(elapsed_frac=elapsed, used_frac=used_frac, overrun=overrun,
                       exceeded=overrun > 0)
