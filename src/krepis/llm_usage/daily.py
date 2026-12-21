"""Write one row per source, category and model for each closed usage day, then export the table."""
from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Protocol
from zoneinfo import ZoneInfo

from .settings import DailySettings

#: A call that began just before the day ended may still be running; until this passes it would count as failed.
SETTLE = timedelta(hours=2)


class Unmeasured(Exception):
    """An input was missing or empty; the message names what was not measured."""


class Cursor(Protocol):
    def execute(self, sql: str, params: object = ...) -> object: ...

    def fetchall(self) -> Sequence[Sequence[object]]: ...


class Connection(Protocol):
    def cursor(self) -> Cursor: ...

    def commit(self) -> None: ...


def window(day: date, settings: DailySettings) -> tuple[datetime, datetime]:
    zone = ZoneInfo(settings.timezone)
    start, end = (datetime.combine(d, time(settings.day_start_hour), zone).astimezone(timezone.utc)
                  for d in (day, day + timedelta(days=1)))
    return start, end


def closed_days(now: datetime, settings: DailySettings) -> list[date]:
    """The lookback's closed days, oldest first."""
    latest = now.astimezone(ZoneInfo(settings.timezone)).date()
    while window(latest, settings)[1] + SETTLE > now:
        latest -= timedelta(days=1)
    return [latest - timedelta(days=n) for n in reversed(range(settings.lookback_days))]


def _sql(name: str, settings: DailySettings) -> str:
    text = Path(__file__).with_name(name).read_text(encoding="utf-8")
    return (text.replace("{schema}", settings.table.split(".")[0]).replace("{table}", settings.table)
            .replace("{trace_table}", settings.trace_table))


def write_day(cursor: Cursor, day: date, settings: DailySettings) -> list[str]:
    """Replace the day's rows. Returns the sources that held no call, whose usage is unknown."""
    start, end = window(day, settings)
    cursor.execute(
        'SELECT (SELECT count(*) FROM "LiteLLM_SpendLogs" WHERE "startTime" >= %(start)s::timestamptz '
        """AT TIME ZONE 'UTC' AND "startTime" < %(end)s::timestamptz AT TIME ZONE 'UTC'), """
        f"(SELECT count(*) FROM {settings.trace_table} WHERE started_at >= %(start)s AND started_at < %(end)s)",
        {"start": start, "end": end})
    empty = [source for source, count in zip(("router", "trace"), cursor.fetchall()[0]) if not count]
    cursor.execute(f"DELETE FROM {settings.table} WHERE day = %s", (day,))
    cursor.execute(_sql("day.sql", settings), {
        "day": day, "start": start, "end": end, "state": "partial" if empty else "complete",
        "categories": json.dumps(list(settings.categories.items()))})
    return empty


def run(connection: Connection, settings: DailySettings, publish: Callable[[bytes], None], *,
        now: datetime, day: date | None = None) -> str:
    """Fill `day`, or every closed day not yet complete, and export. Raises Unmeasured after exporting."""
    cursor = connection.cursor()
    cursor.execute("SET application_name = 'krepis_llm_usage'")
    cursor.execute(_sql("schema.sql", settings))
    days = closed_days(now, settings)
    if day is None:
        cursor.execute(f"SELECT DISTINCT day FROM {settings.table} WHERE state = 'complete'")
        done = {row[0] for row in cursor.fetchall()}
        days = [d for d in days if d not in done]
    elif day > days[-1]:
        raise Unmeasured(f"{day} has not closed; nothing was measured")
    else:
        days = [day]
    gaps = [f"{d} {source}" for d in days for source in write_day(cursor, d, settings)]
    cursor.execute(f"SELECT to_jsonb(t) FROM {settings.table} t WHERE day > %s ORDER BY day DESC, source, category, model",
                   (closed_days(now, settings)[-1] - timedelta(days=settings.export_days),))
    rows = [row[0] for row in cursor.fetchall()]
    connection.commit()
    if rows:
        publish(json.dumps({"schema_version": 1, "generated_utc": now.isoformat(), "rows": rows}).encode())
    if gaps:
        raise Unmeasured("no calls recorded, usage unknown: " + ", ".join(gaps))
    return f"{len(days)} day(s) written, {len(rows)} row(s) exported"
