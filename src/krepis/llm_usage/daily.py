"""Write one row per source, category and model for each closed usage day, then export the table."""
from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Protocol, cast
from zoneinfo import ZoneInfo

from .settings import DailySettings


class Unmeasured(Exception):
    """An input was missing or empty; the message names what was not measured."""


class Busy(Exception):
    """Another run holds the table's lock, and with it the export and the check record."""


class Cursor(Protocol):
    def execute(self, sql: str, params: object = ...) -> object: ...

    def fetchall(self) -> Sequence[Sequence[object]]: ...


class Connection(Protocol):
    def cursor(self) -> Cursor: ...

    def commit(self) -> None: ...


def last_closed(now: datetime, settings: DailySettings) -> date:
    local = now.astimezone(ZoneInfo(settings.timezone)).replace(tzinfo=None)
    return (local - timedelta(hours=settings.day_start_hour, days=1)).date()


def _sql(name: str, settings: DailySettings) -> str:
    text = Path(__file__).with_name(name).read_text(encoding="utf-8")
    return (text.replace("{schema}", settings.table.split(".")[0]).replace("{table}", settings.table)
            .replace("{trace_table}", settings.trace_table))


def lock(connection: Connection, settings: DailySettings) -> None:
    """Hold the table's lock until the connection closes, or raise Busy after the connection's lock_timeout."""
    try:
        connection.cursor().execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (settings.table,))
    except Exception as exc:
        if getattr(exc, "pgcode", None) == "55P03":
            raise Busy("another run holds the usage table; nothing was measured") from None
        raise
    connection.commit()


def run(connection: Connection, settings: DailySettings, publish: Callable[[bytes], None], *,
        now: datetime, since: date | None = None) -> str:
    """Recompute the last closed days, or every day from `since`, and export. The caller holds `lock`.

    The table is the checkpoint: after an outage the run resumes from its last day. Raises Unmeasured,
    after exporting, when the newest closed day is not covered; older gaps stay `partial` in the table.
    """
    last = last_closed(now, settings)
    if since is not None and since > last:
        raise Unmeasured("the requested day has not closed; nothing was measured")
    cursor = connection.cursor()
    cursor.execute("SET application_name = 'krepis_llm_usage'")
    cursor.execute(_sql("schema.sql", settings))
    connection.commit()
    cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
    cursor.execute(f"SELECT max(day) FROM {settings.table}")
    stored = cast("date | None", cursor.fetchall()[0][0])
    recent = last - timedelta(days=settings.recompute_days - 1)
    first = since or (min(recent, stored + timedelta(days=1)) if stored else recent)
    cursor.execute(_sql("days.sql", settings), {
        "first": first, "last": last, "zone": settings.timezone, "hour": settings.day_start_hour,
        "categories": json.dumps(list(settings.categories.items()))})
    gaps = [str(row[0]) for row in cursor.fetchall()]
    cursor.execute(f"SELECT to_jsonb(t) FROM {settings.table} t WHERE day > %s ORDER BY day DESC, source, category, model",
                   (last - timedelta(days=settings.export_days),))
    rows = [row[0] for row in cursor.fetchall()]
    connection.commit()
    publish(json.dumps({"schema_version": 1, "generated_utc": now.isoformat(), "rows": rows}).encode())
    if gaps:
        raise Unmeasured(f"usage unknown for {last}: no complete record from " + ", ".join(gaps))
    return f"{first} to {last} written, {len(rows)} row(s) exported"
