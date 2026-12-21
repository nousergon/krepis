"""Write one row per source, category and model for each closed usage day, then export the table."""
from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Protocol, cast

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


def _sql(name: str, settings: DailySettings) -> str:
    text = Path(__file__).with_name(name).read_text(encoding="utf-8")
    return (text.replace("{schema}", settings.table.split(".")[0]).replace("{table}", settings.table)
            .replace("{trace_table}", settings.trace_table))


def lock(connection: Connection, settings: DailySettings) -> None:
    """Hold the table's lock until the connection closes, or raise Busy after the connection's lock_timeout."""
    try:
        connection.cursor().execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (settings.table,))
    except Exception as exc:
        if getattr(exc, "pgcode", None) != "55P03":
            raise
    else:
        return connection.commit()
    raise Busy("another run holds the usage table; nothing was measured")


def run(connection: Connection, settings: DailySettings, publish: Callable[[bytes], None], *,
        now: datetime, since: date | None = None) -> str:
    """Recompute the last closed days, or every closed day from `since`, and export. The caller holds `lock`.

    Without `since`, days the table has missed since its first one are filled too. Raises Unmeasured, after
    exporting, when the newest closed day is stored as `partial`, or when a source now holds less of a day than
    it did and the stored day was kept. Older gaps stay visible in the table.
    """
    cursor = connection.cursor()
    cursor.execute("SET application_name = 'krepis_llm_usage'")
    cursor.execute(_sql("schema.sql", settings))
    connection.commit()
    cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
    cursor.execute(_sql("days.sql", settings), {
        "now": now, "since": since, "recompute": settings.recompute_days, "gap": settings.max_gap_hours,
        "zone": settings.timezone, "hour": settings.day_start_hour,
        "categories": json.dumps(list(settings.categories.items()))})
    last, written, kept, gaps = cast("tuple[date | None, list[date] | None, list[date] | None, list[str]]", cursor.fetchall()[0])
    if last is None:
        raise Unmeasured("the requested day has not closed; nothing was measured")
    cursor.execute(f"SELECT to_jsonb(t) FROM {settings.table} t WHERE day > %s::date - %s "
                   "ORDER BY day DESC, source, category, model", (last, settings.export_days))
    rows = [row[0] for row in cursor.fetchall()]
    connection.commit()
    publish(json.dumps({"schema_version": 1, "generated_utc": now.isoformat(), "rows": rows}).encode())
    problems = [f"usage unknown for {last}: no complete record from " + ", ".join(gaps)] if gaps else []
    if kept:
        problems.append("stored days kept, a source now holds less of them: " + ", ".join(map(str, kept)))
    if problems:
        raise Unmeasured("; ".join(problems))
    return f"wrote {', '.join(map(str, written or ()))}; {len(rows)} row(s) exported"
