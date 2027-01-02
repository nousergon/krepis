"""Write one row per source, category, model and app for each closed usage day, then export the table."""
from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Protocol, cast

from .settings import DailySettings


# Whether a call has token counts: the router stores zero for missing ones.
REPORTED = "input_tokens + output_tokens > 0"
# What a call cost, NULL where that is unknown: the router stores zero for a call without a price. A zero is known for a
# cache hit with reported tokens or a call covered by a subscription.
KNOWN_SPEND = """CASE WHEN spend_usd <> 0 OR (lower(cache_hit) = 'true' AND reported) OR provider IN ('chatgpt', 'claude-plan')
            THEN spend_usd END"""


class Unmeasured(Exception):
    """An input was missing or empty; the message names what was not measured."""


class Partial(Unmeasured):
    """Everything was read, written and exported, and a day that was due is not complete."""


class Busy(Exception):
    """Another run holds the lock, and with it what it publishes and the check record."""


class Cursor(Protocol):
    def execute(self, sql: str, params: object = ...) -> object: ...

    def set_result(self, index: int) -> object: ...

    def fetchall(self) -> Sequence[Sequence[object]]: ...


class Connection(Protocol):
    def cursor(self) -> Cursor: ...

    def commit(self) -> None: ...


def _sql(name: str, settings: DailySettings) -> str:
    text = Path(__file__).with_name(name).read_text(encoding="utf-8")
    return (text.replace("{schema}", settings.table.split(".")[0]).replace("{table}", settings.table)
            .replace("{router_calls_table}", settings.router_calls_table).replace("{known_spend}", KNOWN_SPEND)
            .replace("{reported}", REPORTED).replace("{view}", settings.view).replace("{console_schema}", settings.console_schema))


def lock(connection: Connection, settings: DailySettings) -> None:
    """Hold the table's lock until the connection closes, or raise Busy after the connection's lock_timeout."""
    try:
        connection.cursor().execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (settings.table,))
    except Exception as exc:
        if getattr(exc, "sqlstate", None) != "55P03":
            raise
    else:
        return connection.commit()
    raise Busy("another run holds the usage table; nothing was measured")


def _span(days: Sequence[object]) -> str:
    return ", ".join(map(str, days)) if len(days) <= 10 else f"{days[0]} to {days[-1]} ({len(days)} days)"


def run(connection: Connection, settings: DailySettings, publish: Callable[[bytes], None], *,
        now: datetime, since: date | None = None) -> str:
    """Compute the days that `days.sql` picks, and export. The caller holds `lock`.

    Raises Partial, after exporting, while a day that was due is partial, or the router holds fewer calls for it than were
    stored.
    """
    cursor = connection.cursor()
    cursor.execute("SET application_name = 'krepis_llm_usage'")
    cursor.execute(_sql("schema.sql", settings), {"credits": json.dumps([c.model_dump() for c in settings.credits])})
    connection.commit()
    cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
    values = {"now": now, "since": since, "recompute": settings.recompute_days, "gap": settings.max_gap_hours,
              "zone": settings.timezone, "hour": settings.day_start_hour, "retention": settings.retention_days,
              "export": settings.export_days, "categories": json.dumps(list(settings.categories.items()))}
    cursor.execute(_sql("refusals.sql", settings), values)
    other_hours, too_early = cursor.fetchall()[0]
    if other_hours:
        raise Unmeasured("the table holds days with another start or time zone; nothing was written")
    if too_early:
        raise Unmeasured("--since is before router retention; nothing was written")
    cursor.execute(_sql("days.sql", settings), values)
    cursor.set_result(-1)  # Only the last of its statements tells what was done.
    last, written, kept, kept_older, gaps, older = cast(
        "tuple[date, list[date], list[date], list[date], list[date], list[date]]", cursor.fetchall()[0])
    if since is not None and since > last:
        raise Unmeasured("the requested day has not closed; nothing was measured")
    cursor.execute(f"SELECT to_jsonb(t) FROM {settings.table} t WHERE day > %s::date - %s "
                   "ORDER BY day DESC, source, category, model, app", (last, settings.export_days))
    rows = [row[0] for row in cursor.fetchall()]
    connection.commit()
    publish(json.dumps({"schema_version": 1, "generated_utc": now.isoformat(), "rows": rows}).encode())
    earlier = f"; partial since earlier: {_span(older)}" if older else ""
    if kept_older:
        earlier += f"; earlier days kept, the router has fewer calls for them than before: {_span(kept_older)}"
    problems = [f"usage unknown for {_span(gaps)}: no complete record from the router"] if gaps else []
    if kept:
        problems.append(f"stored days kept, the router has fewer calls for them than before: {_span(kept)}")
    if problems:
        raise Partial("; ".join(problems) + earlier)
    return f"wrote {_span(written)}; {len(rows)} row(s) exported{earlier}"
