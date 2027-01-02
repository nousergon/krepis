"""Copy the calls of the new router, agentgateway, from its lines in this host's journal into our table.

Each run reads the last days again, and a call that our table holds stays as it is. So a missed run needs no repair.
"""
from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Iterator
from datetime import datetime, timedelta
from itertools import islice
from typing import cast

from krepis.safe_errors import failure

from .sync import Cursor, Unmeasured

DAYS = 3
BATCH = 1000
#: The deploy's check asks the router every half hour, so a longer silence means that its lines are missing.
SILENCE = timedelta(hours=2)
#: What krepis-scan says of the operator's instructions in a call, and agentgateway where it says nothing.
INSTRUCTIONS = re.compile(r"none|[0-9a-f]{12}")


def request(entry: dict[str, object]) -> dict[str, object] | None:
    """agentgateway's line about a request; None for its other lines and systemd's."""
    text = entry["MESSAGE"]
    line = cast("dict[str, object]", json.loads(text)) if isinstance(text, str) and text.startswith("{") else {}
    return line if line.get("scope") == "request" else None


def row(cursor: object, line: dict[str, object]) -> dict[str, object] | None:
    """The call in the columns of schema.sql; None for a request that is none."""
    app, operation = line.get("agentgateway.user"), line.get("gen_ai.operation.name")
    # A line without a user is a caller that the router doesn't know. Counting tokens and reading a list are free.
    if not app or line["http.method"] != "POST" or operation == "count_tokens":
        return None
    ended = datetime.fromisoformat(cast(str, line["time"]))
    provider = line.get("gen_ai.provider.name")
    read, cached, written, out = (cast(int, line.get(f"gen_ai.usage.{name}_tokens", 0))
                                  for name in ("input", "cache_read.input", "cache_creation.input", "output"))
    if provider == "claude-plan":
        read += cached + written  # As Anthropic counts them, input tokens are only those outside the cache. The other lines hold all.
    if not {"gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens"} <= line.keys():  # Half a count is none, which is 0 here.
        read = cached = out = 0
    asked, status = line.get("agw.ai.original_model"), line.get("http.status")
    # Such as "reviewer example#12": the part of the program, then its task. The costs page sums over the first alone.
    part, _, task = cast(str, line.get("call_site", "unknown")).partition(" ")
    instructions = line.get("instructions")
    failed = not isinstance(status, int) or status >= 400  # A caller that leaves before the answer gets no status.
    return {
        "request_id": cursor, "started_at": (ended - timedelta(
            milliseconds=float(cast(str, line["duration"]).removesuffix("ms")))).isoformat(), "ended_at": ended.isoformat(),
        "status": "failure" if failed else "success", "call_type": operation or "refused",
        # LiteLLM's name for the plan of Codex, which the readers of this table know.
        "provider": "chatgpt" if provider == "chatgpt-plan" else provider,
        "model": line.get("gen_ai.response.model") or line.get("gen_ai.request.model") or asked or "unknown-model",
        "group_asked": asked, "app": app, "fallbacks": 0,
        "spend_usd": float(cast(str, line.get("agw.ai.usage.cost.total", "0"))), "input_tokens": read, "output_tokens": out,
        "total_tokens": read + out, "cached_tokens": cached, "callsite": None if part == "unknown" else part, "run_id": task or None,
        "trace_id": line.get("trace.id"),
        "failure": " ".join(str(why) for why in (status, line.get("reason")) if why) if failed else None,
        "instructions": instructions if isinstance(instructions, str) and INSTRUCTIONS.fullmatch(instructions) else None,
    }


def entries(unit: str) -> Iterator[dict[str, object]]:
    with subprocess.Popen(["journalctl", "--unit", unit, "--since", f"-{DAYS}d", "--output", "json", "--output-fields", "MESSAGE",
                           "--all", "--quiet"], stdout=subprocess.PIPE) as journal:
        assert journal.stdout
        yield from map(json.loads, journal.stdout)
    if journal.returncode:
        raise Unmeasured(f"journalctl ended with {journal.returncode}")


def store(cursor: Cursor, table: str, rows: list[dict[str, object]]) -> list[str]:
    """Why some of them can't be stored: a caller can write what no column takes, such as a model's name with a NUL in it."""
    try:
        cursor.execute(f"INSERT INTO {table} SELECT * FROM json_populate_recordset(NULL::{table}, %s) ON CONFLICT DO NOTHING",
                       (json.dumps(rows),))
        return []
    except Exception as exc:  # noqa: BLE001 - every error but one about the data goes on
        if not str(getattr(exc, "sqlstate", None)).startswith("22"):
            raise
        half = len(rows) // 2
        return store(cursor, table, rows[:half]) + store(cursor, table, rows[half:]) if half else [failure(exc)]


def copy(cursor: Cursor, table: str, unit: str, now: datetime, *, only: bool = False) -> int:
    """How many calls the journal holds. All of them are in our table afterwards, or it raises once the rest are.

    With *only* there is no other router, so a journal without a call is an error too.
    """
    calls, newest, unkept = 0, now - timedelta(days=DAYS), list[str]()
    journal = entries(unit)
    while batch := [*islice(journal, BATCH)]:
        rows = list[dict[str, object]]()
        for entry in batch:
            try:
                if not (line := request(entry)):
                    continue
                newest = max(newest, datetime.fromisoformat(cast(str, line["time"])))
                rows += [call] if (call := row(entry["__CURSOR"], line)) else []
            except Exception as exc:  # noqa: BLE001 - the others are kept, and the check tells of this one
                unkept.append(failure(exc))
        calls += len(rows)
        unkept += store(cursor, table, rows)
    if unkept:
        raise Unmeasured(f"{len(unkept)} call(s) in the lines of {unit} could not be kept, the first with {unkept[0]}")
    if only and not calls:
        raise Unmeasured("no call of the router in the journal; nothing was measured")
    if now - newest > SILENCE:
        raise Unmeasured(f"the journal shows no request to {unit} since {newest:%Y-%m-%d %H:%M} UTC")
    return calls
