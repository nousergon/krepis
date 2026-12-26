"""NYSE trading days, holidays and session times, without dependencies.

The holiday and early-close tables are static and cover
``NYSE_CALENDAR_COVERS_FROM`` to ``NYSE_CALENDAR_COVERS_THROUGH``. A test compares
them with ``exchange_calendars``, which is a development dependency only: it would
bring numpy and pandas to every user of this package.

Command line::

    python trading_calendar.py              # today
    python trading_calendar.py 2026-04-03   # a given date

Prints ``TRADING DAY`` or ``MARKET_CLOSED`` and exits 0 in both cases, so read the
text and not the exit code.
"""

from __future__ import annotations

import sys
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

# Source: https://www.nyse.com/markets/hours-calendars
# After a change run tests/test_trading_calendar_reconciliation.py.
NYSE_HOLIDAYS: set[date] = {
    # The years before 2025 are generated from exchange_calendars.
    # 2016
    date(2016, 1, 1),
    date(2016, 1, 18),
    date(2016, 2, 15),
    date(2016, 3, 25),
    date(2016, 5, 30),
    date(2016, 7, 4),
    date(2016, 9, 5),
    date(2016, 11, 24),
    date(2016, 12, 26),
    # 2017
    date(2017, 1, 2),
    date(2017, 1, 16),
    date(2017, 2, 20),
    date(2017, 4, 14),
    date(2017, 5, 29),
    date(2017, 7, 4),
    date(2017, 9, 4),
    date(2017, 11, 23),
    date(2017, 12, 25),
    # 2018
    date(2018, 1, 1),
    date(2018, 1, 15),
    date(2018, 2, 19),
    date(2018, 3, 30),
    date(2018, 5, 28),
    date(2018, 7, 4),
    date(2018, 9, 3),
    date(2018, 11, 22),
    date(2018, 12, 5),
    date(2018, 12, 25),
    # 2019
    date(2019, 1, 1),
    date(2019, 1, 21),
    date(2019, 2, 18),
    date(2019, 4, 19),
    date(2019, 5, 27),
    date(2019, 7, 4),
    date(2019, 9, 2),
    date(2019, 11, 28),
    date(2019, 12, 25),
    # 2020
    date(2020, 1, 1),
    date(2020, 1, 20),
    date(2020, 2, 17),
    date(2020, 4, 10),
    date(2020, 5, 25),
    date(2020, 7, 3),
    date(2020, 9, 7),
    date(2020, 11, 26),
    date(2020, 12, 25),
    # 2021
    date(2021, 1, 1),
    date(2021, 1, 18),
    date(2021, 2, 15),
    date(2021, 4, 2),
    date(2021, 5, 31),
    date(2021, 7, 5),
    date(2021, 9, 6),
    date(2021, 11, 25),
    date(2021, 12, 24),
    # 2022
    date(2022, 1, 17),
    date(2022, 2, 21),
    date(2022, 4, 15),
    date(2022, 5, 30),
    date(2022, 6, 20),
    date(2022, 7, 4),
    date(2022, 9, 5),
    date(2022, 11, 24),
    date(2022, 12, 26),
    # 2023
    date(2023, 1, 2),
    date(2023, 1, 16),
    date(2023, 2, 20),
    date(2023, 4, 7),
    date(2023, 5, 29),
    date(2023, 6, 19),
    date(2023, 7, 4),
    date(2023, 9, 4),
    date(2023, 11, 23),
    date(2023, 12, 25),
    # 2024
    date(2024, 1, 1),
    date(2024, 1, 15),
    date(2024, 2, 19),
    date(2024, 3, 29),
    date(2024, 5, 27),
    date(2024, 6, 19),
    date(2024, 7, 4),
    date(2024, 9, 2),
    date(2024, 11, 28),
    date(2024, 12, 25),
    # 2025
    date(2025, 1, 1),    # New Year's Day
    date(2025, 1, 9),    # National Day of Mourning — President Carter
    date(2025, 1, 20),   # MLK Day
    date(2025, 2, 17),   # Presidents' Day
    date(2025, 4, 18),   # Good Friday
    date(2025, 5, 26),   # Memorial Day
    date(2025, 6, 19),   # Juneteenth
    date(2025, 7, 4),    # Independence Day
    date(2025, 9, 1),    # Labor Day
    date(2025, 11, 27),  # Thanksgiving
    date(2025, 12, 25),  # Christmas
    # 2026
    date(2026, 1, 1),    # New Year's Day
    date(2026, 1, 19),   # MLK Day
    date(2026, 2, 16),   # Presidents' Day
    date(2026, 4, 3),    # Good Friday
    date(2026, 5, 25),   # Memorial Day
    date(2026, 6, 19),   # Juneteenth
    date(2026, 7, 3),    # Independence Day (observed, July 4 is Saturday)
    date(2026, 9, 7),    # Labor Day
    date(2026, 11, 26),  # Thanksgiving
    date(2026, 12, 25),  # Christmas
    # 2027
    date(2027, 1, 1),    # New Year's Day
    date(2027, 1, 18),   # MLK Day
    date(2027, 2, 15),   # Presidents' Day
    date(2027, 3, 26),   # Good Friday
    date(2027, 5, 31),   # Memorial Day
    date(2027, 6, 18),   # Juneteenth (observed, June 19 is Saturday)
    date(2027, 7, 5),    # Independence Day (observed, July 4 is Sunday)
    date(2027, 9, 6),    # Labor Day
    date(2027, 11, 25),  # Thanksgiving
    date(2027, 12, 24),  # Christmas (observed, Dec 25 is Saturday)
    # 2028
    date(2028, 1, 17),   # MLK Day
    date(2028, 2, 21),   # Presidents' Day
    date(2028, 4, 14),   # Good Friday
    date(2028, 5, 29),   # Memorial Day
    date(2028, 6, 19),   # Juneteenth
    date(2028, 7, 4),    # Independence Day
    date(2028, 9, 4),    # Labor Day
    date(2028, 11, 23),  # Thanksgiving
    date(2028, 12, 25),  # Christmas
    # 2029
    date(2029, 1, 1),    # New Year's Day
    date(2029, 1, 15),   # MLK Day
    date(2029, 2, 19),   # Presidents' Day
    date(2029, 3, 30),   # Good Friday
    date(2029, 5, 28),   # Memorial Day
    date(2029, 6, 19),   # Juneteenth
    date(2029, 7, 4),    # Independence Day
    date(2029, 9, 3),    # Labor Day
    date(2029, 11, 22),  # Thanksgiving
    date(2029, 12, 25),  # Christmas
    # 2030
    date(2030, 1, 1),    # New Year's Day
    date(2030, 1, 21),   # MLK Day
    date(2030, 2, 18),   # Presidents' Day
    date(2030, 4, 19),   # Good Friday
    date(2030, 5, 27),   # Memorial Day
    date(2030, 6, 19),   # Juneteenth
    date(2030, 7, 4),    # Independence Day
    date(2030, 9, 2),    # Labor Day
    date(2030, 11, 28),  # Thanksgiving
    date(2030, 12, 25),  # Christmas
    # 2031
    date(2031, 1, 1),    # New Year's Day
    date(2031, 1, 20),   # MLK Day
    date(2031, 2, 17),   # Presidents' Day
    date(2031, 4, 11),   # Good Friday
    date(2031, 5, 26),   # Memorial Day
    date(2031, 6, 19),   # Juneteenth
    date(2031, 7, 4),    # Independence Day
    date(2031, 9, 1),    # Labor Day
    date(2031, 11, 27),  # Thanksgiving
    date(2031, 12, 25),  # Christmas
    # 2032
    date(2032, 1, 1),    # New Year's Day
    date(2032, 1, 19),   # MLK Day
    date(2032, 2, 16),   # Presidents' Day
    date(2032, 3, 26),   # Good Friday
    date(2032, 5, 31),   # Memorial Day
    date(2032, 6, 18),   # Juneteenth (observed, June 19 is Saturday)
    date(2032, 7, 5),    # Independence Day (observed, July 4 is Sunday)
    date(2032, 9, 6),    # Labor Day
    date(2032, 11, 25),  # Thanksgiving
    date(2032, 12, 24),  # Christmas (observed, Dec 25 is Saturday)
}

# Last date with checked holiday and early-close data. Extend it together with both
# tables: without data, every weekday would read as a trading day.
NYSE_CALENDAR_COVERS_THROUGH: date = date(2032, 12, 31)


# First date with checked holiday and early-close data. Extend it together with both
# tables.
NYSE_CALENDAR_COVERS_FROM: date = date(2016, 1, 1)


class TradingCalendarRangeError(ValueError):
    """The date is outside the range that the tables cover."""


class TradingCalendarExpiredError(TradingCalendarRangeError):
    """The date is after ``NYSE_CALENDAR_COVERS_THROUGH``."""


class TradingCalendarPrecedesCoverageError(TradingCalendarRangeError):
    """The date is before ``NYSE_CALENDAR_COVERS_FROM``."""


def is_trading_day(d: date | None = None) -> bool:
    """Return True if ``d`` (default: today in New York) is an NYSE trading day.

    Raises :class:`TradingCalendarRangeError` for a date that the tables do not
    cover. Every function of this module that asks for a trading day does the same.
    """
    if d is None:
        d = _today_new_york()
    if d < NYSE_CALENDAR_COVERS_FROM:
        raise TradingCalendarPrecedesCoverageError(
            f"is_trading_day({d.isoformat()}): NYSE_HOLIDAYS starts at "
            f"{NYSE_CALENDAR_COVERS_FROM.isoformat()} — a date before it has no "
            f"holiday data at all, so answering would call every weekday a "
            f"trading day (Christmas included). Extend NYSE_HOLIDAYS, "
            f"NYSE_EARLY_CLOSES and NYSE_CALENDAR_COVERS_FROM in "
            f"krepis.trading_calendar before resolving dates before that range."
        )
    if d > NYSE_CALENDAR_COVERS_THROUGH:
        raise TradingCalendarExpiredError(
            f"is_trading_day({d.isoformat()}): NYSE_HOLIDAYS only covers "
            f"through {NYSE_CALENDAR_COVERS_THROUGH.isoformat()} — extend "
            f"NYSE_HOLIDAYS, NYSE_EARLY_CLOSES and "
            f"NYSE_CALENDAR_COVERS_THROUGH in krepis.trading_calendar "
            f"before resolving dates past that range."
        )
    if d.weekday() > 4:  # Saturday=5, Sunday=6
        return False
    if d in NYSE_HOLIDAYS:
        return False
    return True


def next_trading_day(d: date | None = None) -> date:
    """Return the next NYSE trading day after the given date."""
    if d is None:
        d = _today_new_york()
    d = d + timedelta(days=1)
    while not is_trading_day(d):
        d = d + timedelta(days=1)
    return d


def previous_trading_day(d: date | None = None) -> date:
    """Return the most recent NYSE trading day strictly before the given date."""
    if d is None:
        d = _today_new_york()
    d = d - timedelta(days=1)
    while not is_trading_day(d):
        d = d - timedelta(days=1)
    return d


def add_trading_days(start: date, n: int) -> date:
    """Return the date ``n`` trading days after ``start``.

    ``n`` = 0 returns ``start``, also when it is not a trading day. Raises
    ``ValueError`` for a negative ``n``.
    """
    if n < 0:
        raise ValueError(f"add_trading_days requires n >= 0, got {n}")
    current = start
    for _ in range(n):
        current = next_trading_day(current)
    return current


def subtract_trading_days(start: date, n: int) -> date:
    """Return the date ``n`` trading days before ``start``.

    Raises ``ValueError`` for a negative ``n``.
    """
    if n < 0:
        raise ValueError(f"subtract_trading_days requires n >= 0, got {n}")
    current = start
    for _ in range(n):
        current = previous_trading_day(current)
    return current


def count_trading_days(start: date, end: date) -> int:
    """Count the trading days in ``(start, end]``; 0 when ``end <= start``.

    ``count_trading_days(d, add_trading_days(d, n)) == n`` for every ``n >= 0``.
    """
    if end <= start:
        return 0
    total = 0
    current = start
    while current < end:
        current = current + timedelta(days=1)
        if is_trading_day(current):
            total += 1
    return total


# Sessions that close at 1 PM ET. Do not add a date by hand without running
# tests/test_trading_calendar_reconciliation.py.
NYSE_EARLY_CLOSES: set[date] = {
    # 2016
    date(2016, 11, 25),  # close 13:00:00
    # 2017
    date(2017, 7, 3),  # close 13:00:00
    date(2017, 11, 24),  # close 13:00:00
    # 2018
    date(2018, 7, 3),  # close 13:00:00
    date(2018, 11, 23),  # close 13:00:00
    date(2018, 12, 24),  # close 13:00:00
    # 2019
    date(2019, 7, 3),  # close 13:00:00
    date(2019, 11, 29),  # close 13:00:00
    date(2019, 12, 24),  # close 13:00:00
    # 2020
    date(2020, 11, 27),  # close 13:00:00
    date(2020, 12, 24),  # close 13:00:00
    # 2021
    date(2021, 11, 26),  # close 13:00:00
    # 2022
    date(2022, 11, 25),  # close 13:00:00
    # 2023
    date(2023, 7, 3),  # close 13:00:00
    date(2023, 11, 24),  # close 13:00:00
    # 2024
    date(2024, 7, 3),  # close 13:00:00
    date(2024, 11, 29),  # close 13:00:00
    date(2024, 12, 24),  # close 13:00:00
    date(2025, 7, 3),    # day before Independence Day (July 4 is Friday)
    date(2025, 11, 28),  # day after Thanksgiving
    date(2025, 12, 24),  # Christmas Eve
    date(2026, 11, 27),  # day after Thanksgiving
    date(2026, 12, 24),  # Christmas Eve
    date(2027, 11, 26),  # day after Thanksgiving
    # 2027-12-24 is a full closure (observed Christmas).
    date(2028, 7, 3),    # day before Independence Day (July 4 is Tuesday)
    date(2028, 11, 24),  # day after Thanksgiving
    date(2029, 7, 3),    # day before Independence Day (July 4 is Wednesday)
    date(2029, 11, 23),  # day after Thanksgiving
    date(2029, 12, 24),  # Christmas Eve
    date(2030, 7, 3),    # day before Independence Day (July 4 is Thursday)
    date(2030, 11, 29),  # day after Thanksgiving
    date(2030, 12, 24),  # Christmas Eve
    date(2031, 7, 3),    # day before Independence Day (July 4 is Friday)
    date(2031, 11, 28),  # day after Thanksgiving
    date(2031, 12, 24),  # Christmas Eve
    date(2032, 11, 26),  # day after Thanksgiving
    # 2032-12-24 is a full closure (observed Christmas).
}

# Regular session. Use session_close_et(d) for the real close of a given day.
_NYSE_CLOSE_ET = time(16, 0)
_EARLY_CLOSE_ET = time(13, 0)
_NYSE_TZ = ZoneInfo("America/New_York")

_NYSE_OPEN_ET = time(9, 30)


def session_close_et(d: date) -> time:
    """Return the close of session ``d`` in ET: 13:00 on an early-close day, else 16:00."""
    return _EARLY_CLOSE_ET if d in NYSE_EARLY_CLOSES else _NYSE_CLOSE_ET


def _new_york(now: datetime | None) -> datetime:
    """Return ``now`` in New York time: default now, naive means New York, else convert."""
    if now is None:
        return datetime.now(_NYSE_TZ)
    if now.tzinfo is None:
        return now.replace(tzinfo=_NYSE_TZ)
    return now.astimezone(_NYSE_TZ)


def _today_new_york() -> date:
    """Return the current date in New York, in which NYSE trading days are defined.

    Uses ``_new_york`` (the module's IANA ``America/New_York`` zone) rather than the
    server's UTC date, which runs a day ahead of New York in the evening.
    """
    return _new_york(None).date()


def is_market_hours(
    now: datetime | None = None,
    *,
    open_et: time | None = None,
    close_et: time | None = None,
) -> bool:
    """Return True if ``now`` is inside a regular NYSE session.

    The session is ``[09:30, 16:00)`` ET on a trading day. The close itself is
    outside, because post-close jobs start at 16:00.

    Early closes are not considered: on such a day the function returns True
    until 16:00. This is the safe side for a caller that must not act during a
    session. :func:`last_closed_trading_day` uses the real close.

    ``now`` defaults to the current time; a naive value is taken as New York
    time. ``open_et`` and ``close_et`` replace the limits of the session.
    """
    now = _new_york(now)

    if not is_trading_day(now.date()):
        return False

    return (open_et or _NYSE_OPEN_ET) <= now.time() < (close_et or _NYSE_CLOSE_ET)


def session_date(
    now: datetime | None = None, *, strict: bool = False
) -> date:
    """Return the NYSE session that an event at ``now`` belongs to.

    Session S owns the interval from the close of the session before it
    (exclusive) to its own close (inclusive), in ET. This is the trade date of a
    fill or an account snapshot. It is not :func:`last_closed_trading_day`, which
    is the newest session with complete data; during a session the two differ by
    one session.

    - Monday 9 AM or 1 PM ET: Monday
    - Monday 4:00 PM ET: Monday
    - Monday 4:05 PM ET: Tuesday
    - Saturday, or a holiday: the next session

    The close is always 16:00, also on an early-close day. A process that works
    for one session should call this once at its start and keep the value, because
    the result changes at the close.

    ``now`` defaults to the current time; a naive value is taken as New York
    time. With ``strict``, raises ``ValueError`` when ``now`` is not on the
    session's own day at or before the close.
    """
    now = _new_york(now)

    today = now.date()
    if is_trading_day(today) and now.time() <= _NYSE_CLOSE_ET:
        return today
    nxt = next_trading_day(today)
    if strict:
        raise ValueError(
            f"session_date(strict=True): {now.isoformat()} does not fall "
            f"within a live NYSE session (next session: {nxt.isoformat()}). "
            f"Refusing to attribute a weekend/holiday/post-close start to a "
            f"future session."
        )
    return nxt


def assert_within_session(ts: datetime, session: date | str) -> None:
    """Raise ``ValueError`` if ``ts`` does not belong to ``session``.

    Call it before you write an event under a session key. ``session`` is a date
    or an ISO string.
    """
    if isinstance(session, str):
        session = date.fromisoformat(session)
    actual = session_date(ts)
    if actual != session:
        raise ValueError(
            f"Event timestamp {ts.isoformat()} belongs to session "
            f"{actual.isoformat()}, not the labeled session "
            f"{session.isoformat()} — refusing to write a mis-keyed "
            f"session artifact."
        )


def last_closed_trading_day(now: datetime | None = None) -> date:
    """Return the newest NYSE trading day whose session has closed at ``now``.

    - Monday 9 AM ET: Friday
    - Monday 4:30 PM ET: Monday
    - Sunday: Friday

    Uses the real close, so on an early-close day the session counts as closed
    from 13:00 ET. ``now`` defaults to the current time; a naive value is taken
    as New York time.
    """
    now = _new_york(now)

    today = now.date()
    if is_trading_day(today) and now.time() >= session_close_et(today):
        return today
    return previous_trading_day(today)


if __name__ == "__main__":
    check_date = _today_new_york()
    if len(sys.argv) > 1:
        check_date = date.fromisoformat(sys.argv[1])

    trading = is_trading_day(check_date)
    day_name = check_date.strftime("%A")

    if trading:
        print(f"{check_date} ({day_name}): TRADING DAY")
        sys.exit(0)
    else:
        reason = "weekend" if check_date.weekday() > 4 else "NYSE holiday"
        nxt = next_trading_day(check_date)
        print(f"{check_date} ({day_name}): MARKET_CLOSED ({reason}) — next trading day: {nxt}")
        # Callers read the printed text, so that exit codes other than 0 mean a crash.
        sys.exit(0)
