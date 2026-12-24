"""Dates for artifacts that depend on NYSE sessions.

There are three dates for one moment. Choose by what the artifact is:

- ``calendar_date``: the UTC date on which it was written, for the audit trail.
- ``trading_day``: the newest closed session. Use it for everything computed from
  market data. :func:`now_dual` returns both.
- the session of an event such as a fill or an account snapshot:
  :func:`session_date`. During a session it is one session after ``trading_day``.
  :func:`assert_within_session` checks a timestamp against such a key.

For a freshness check, use :func:`is_fresh_in_trading_days` and not a difference in
calendar days, which fails after weekends and holidays.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, time, timezone

from .trading_calendar import (
    assert_within_session as assert_within_session,
    session_date as session_date,
    count_trading_days,
    is_trading_day,
    last_closed_trading_day,
    previous_trading_day,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DualDate:
    """The two dates of one moment, as ISO ``yyyy-mm-dd`` strings.

    ``calendar_date`` is the UTC date. ``trading_day`` is the newest NYSE session
    that has closed::

        >>> now_dual(now=datetime(2026, 4, 25, tzinfo=timezone.utc))  # a Saturday
        DualDate(calendar_date='2026-04-25', trading_day='2026-04-24')
    """

    calendar_date: str
    trading_day: str


def now_dual(*, now: datetime | None = None) -> DualDate:
    """Return the :class:`DualDate` of ``now``, which defaults to the current time.

    A naive ``now`` is taken as UTC.
    """
    if now is None:
        now = datetime.now(timezone.utc)
    elif now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    cal_utc = now.astimezone(timezone.utc).date()
    td = last_closed_trading_day(now)

    return DualDate(
        calendar_date=cal_utc.isoformat(),
        trading_day=td.isoformat(),
    )


def resolve_trading_day(
    date_str: str | None = None, *, on_error: str = "raise"
) -> str:
    """Return the newest NYSE trading day on or before a date, as an ISO string.

    Use it to turn a calendar date into the key under which session data is
    stored. A trading day comes back unchanged.

    ``date_str`` defaults to today in UTC. Only its first 10 characters are read,
    so a longer ISO string works::

        >>> resolve_trading_day("2026-05-30T12:00:00Z")  # a Saturday
        '2026-05-29'

    Raises ``ValueError`` for a string that is not a date, or a date that the
    calendar does not cover. With ``on_error="passthrough"`` it logs a WARNING
    and returns the string unchanged; a caller that writes keys should not use
    that, because no reader finds such a key.
    """
    if on_error not in ("raise", "passthrough"):
        raise ValueError(
            f"resolve_trading_day: on_error must be 'raise' or 'passthrough', "
            f"got {on_error!r}"
        )
    raw = (
        date_str
        if date_str is not None
        else datetime.now(timezone.utc).date().isoformat()
    )
    try:
        d = date.fromisoformat(raw[:10])
        td = d if is_trading_day(d) else previous_trading_day(d)
        return td.isoformat()
    except Exception as exc:
        if on_error == "passthrough":
            logger.warning(
                "resolve_trading_day(%r, on_error='passthrough') failed "
                "(%s) — using input unchanged", raw, exc
            )
            return raw
        raise ValueError(
            f"resolve_trading_day({raw!r}) could not be parsed as a date: "
            f"{exc}. This is an artifact-keying chokepoint — pass "
            f"on_error='passthrough' only if the caller has a specific, "
            f"documented reason a normalization miss must not abort it."
        ) from exc


# ── Freshness checks (trading-day-aware) ─────────────────────────────────────


def expected_last_close(run_date: date | str) -> date:
    """Return the newest NYSE session that has closed by the end of ``run_date``.

    That is ``run_date`` itself on a trading day, and the session before it on
    a weekend or holiday. ``run_date`` is a date or an ISO string.
    """
    if isinstance(run_date, str):
        run_date = datetime.strptime(run_date, "%Y-%m-%d").date()
    # 23:00 UTC is after the close in both summer and winter time.
    anchor = datetime.combine(run_date, time(23, 0), tzinfo=timezone.utc)
    return last_closed_trading_day(anchor)


def trading_days_stale(last_date: date, reference: date | str) -> int:
    """Return how many NYSE sessions ``last_date`` is behind ``reference``.

    Counts the sessions in ``(last_date, expected_last_close(reference)]``; 0
    means that ``last_date`` has the newest close::

        >>> trading_days_stale(date(2026, 5, 22), date(2026, 5, 24))  # Friday, Sunday
        0
        >>> trading_days_stale(date(2026, 5, 13), date(2026, 5, 22))
        7
    """
    expected = expected_last_close(reference)
    if last_date >= expected:
        return 0
    return count_trading_days(last_date, expected)


def is_fresh_in_trading_days(
    last_date: date,
    reference: date | str,
    *,
    max_stale: int = 0,
) -> bool:
    """Return True if ``last_date`` is at most ``max_stale`` sessions behind.

    0 asks for the newest close as of ``reference``, which fits a check right after
    writing. 1 also accepts data from a provider that publishes a day later.
    """
    return trading_days_stale(last_date, reference) <= max_stale


def session_for_timestamp(ts: datetime) -> str:
    """Return the newest NYSE session that had closed at ``ts``, as an ISO string.

    For rows that have only a timestamp. A naive ``ts`` is taken as UTC.
    """
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return last_closed_trading_day(ts).isoformat()
