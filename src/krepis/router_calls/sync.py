"""Send the calls that our table does not hold, and prove that it then holds them all.

Nothing is remembered between runs: each one compares every id that the router still holds. So a missed run, or a call
that was written late, needs no repair. Runs may overlap: each statement is a transaction of its own, and a call that
another run sent first is left as it is.
"""
from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import NamedTuple, Protocol, cast

logger = logging.getLogger("krepis.router_calls")

#: Calls per statement. It bounds the memory of a run and how long it reads the router's table at a time.
BATCH = 5000
#: The next ids in the order of an index that holds both columns. `startTime` first: random ids would read the whole table.
IDS = """SELECT request_id, "startTime" FROM "LiteLLM_SpendLogs" {after} ORDER BY "startTime", request_id LIMIT %s"""


class Unmeasured(Exception):
    """The router's table holds no call: that proves nothing."""


class Cursor(Protocol):
    def execute(self, sql: str, params: object = ...) -> object: ...

    def fetchall(self) -> Sequence[Sequence[object]]: ...


class Connection(Protocol):
    """In autocommit mode, so that no transaction stays open between two statements."""

    def cursor(self) -> Cursor: ...


class Result(NamedTuple):
    sent: int
    router: Counter[date]  # Calls by UTC day
    missing: Counter[date]  # Those that our table does not hold after the insert


def _sql(name: str) -> str:
    return Path(__file__).with_name(name).read_text(encoding="utf-8")


def create_table(cursor: Cursor, table: str) -> None:
    schema, name = table.split(".")
    cursor.execute(_sql("schema.sql").format(schema=schema, table=table, name=name))


def sync(router: Connection, ours: Connection, table: str, run_id: str) -> Result:
    source, target = router.cursor(), ours.cursor()

    def absent(calls: dict[str, datetime]) -> list[str]:
        target.execute("SELECT id FROM unnest(%s::text[], %s::timestamp[]) call(id, at) WHERE NOT EXISTS (SELECT FROM "
                       f"{table} WHERE request_id = id AND started_at = at AT TIME ZONE 'UTC')", ([*calls], [*calls.values()]))
        return [cast(str, row[0]) for row in target.fetchall()]

    create_table(target, table)
    calls, seen, missing, sent = _sql("calls.sql"), Counter[date](), Counter[date](), 0
    source.execute(IDS.format(after=""), (BATCH,))
    while page := {cast(str, call): cast(datetime, at) for call, at in source.fetchall()}:
        lost = absent(page)
        if lost:
            source.execute(calls, {"ids": lost})
            target.execute(f"INSERT INTO {table} SELECT * FROM json_populate_recordset(NULL::{table}, %s) "
                           "ON CONFLICT DO NOTHING", (source.fetchall()[0][0],))
            sent += len(lost)
            lost = absent({call: page[call] for call in lost})
            sent -= len(lost)
        seen.update(at.date() for at in page.values())
        missing.update(page[call].date() for call in lost)
        last, at = page.popitem()
        source.execute(IDS.format(after='WHERE ("startTime", request_id) > (%s, %s)'), (at, last, BATCH))
    logger.info(json.dumps({"step": "sync", "run_id": run_id, "outcome": "missing" if missing else "ok",
                            "sent": sent, "router_calls": seen.total(), "missing": missing.total()}))
    if not seen:
        raise Unmeasured("the router's table holds no call; nothing was measured")
    return Result(sent, seen, missing)
