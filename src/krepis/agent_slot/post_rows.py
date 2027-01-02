"""Keep what an agent's scheduled jobs posted in `praxis.agent_posts`, one row for each message. The list comes from
`agens job list` in the agent's own container, and only its counts and a fixed reason are ever logged."""
from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timedelta
from typing import cast

from . import job, lead_rows
from .image import Runner
from .metrics import MIGRATIONS, Connection, migration_statements

#: Short, because the health publication waits for it.
INSPECT_TIMEOUT_S, LIST_TIMEOUT_S = 10, 15
NOT_WRITTEN = "post_rows_unwritten"
#: A release without the command: the older ones take `list` for a stray word after `job`.
UNKNOWN = ({"error": "invalid_command"}, {"error": "unexpected_error", "name": "TypeError"})
INSERT = (
    "INSERT INTO praxis.agent_posts (agent, event_id, job, run_id, returned, sent_at, text) "
    "SELECT %s, event_id, job, run_id, returned, sent_at, text FROM jsonb_to_recordset(%s::jsonb) "
    "AS post(event_id text, job text, run_id text, returned boolean, sent_at timestamptz, text text) ON CONFLICT DO NOTHING"
)


class Unread(Exception):
    """Why there is no list, as a fixed code."""


def _utc(value: object) -> bool:
    try:
        return isinstance(value, str) and datetime.fromisoformat(value).utcoffset() == timedelta(0)
    except ValueError:
        return False


def _post(line: str) -> dict[str, object] | None:
    """A line of the list as a row, or None where it isn't one."""
    try:
        said = cast(object, json.loads(line))
    except ValueError:
        return None
    if not isinstance(said, dict):
        return None
    row = cast(dict[str, object], said)
    texts = all(row.get(key) is None or isinstance(row[key], str) for key in ("job", "run_id", "text"))
    if not isinstance(row.get("event_id"), str) or not row["event_id"] or not isinstance(row.get("returned"), bool) or not texts:
        return None
    return row if row.get("sent_at") is None or _utc(row["sent_at"]) else None


def listed(output: str) -> tuple[list[dict[str, object]], int]:
    """The rows of a whole list, and how many of its lines are no row."""
    *lines, last = output.split("\n")[:-1] or [""]
    try:
        end = cast(object, json.loads(last))
    except ValueError:
        end = None
    if end != {"event": "job_list", "posts": len(lines)}:
        raise Unread("job_list_cut")
    rows = [row for row in map(_post, lines) if row is not None]
    return rows, len(lines) - len(rows)


def read(command: Runner, *, podman: str, container: str, config: str) -> tuple[list[dict[str, object]], int]:
    try:
        entrypoint = job.entrypoint(command, podman=podman, container=container, timeout=INSPECT_TIMEOUT_S)
        if entrypoint is None:
            raise Unread("container_not_running")
        result = command([podman, "exec", container, *entrypoint, "job", "list", "--config", config], timeout=LIST_TIMEOUT_S)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        raise Unread("job_list_failed") from None
    if result.returncode != 0:
        line = job.agens_line(result.stdout) or {}
        raise Unread("job_list_unknown" if any(known.items() <= line.items() for known in UNKNOWN) else "job_list_failed")
    return listed(result.stdout)


def keep(agent: str, command: Runner, *, podman: str, container: str, config: str, connect: Callable[[], Connection]) -> str | None:
    """Store the posts that aren't yet stored. Return a fixed reason code unless every post of the list is stored, and never
    raise: the next run reads the same list again."""
    reason, rows, left_out = None, list[dict[str, object]](), 0
    try:
        rows, left_out = read(command, podman=podman, container=container, config=config)
        if rows:
            reason = NOT_WRITTEN
            with closing(connect()) as connection:
                cursor = connection.cursor()
                for statement in migration_statements(MIGRATIONS):
                    _ = cursor.execute(statement)
                _ = cursor.execute(INSERT, (agent, json.dumps(lead_rows.storable(rows))))
                connection.commit()
        reason = "post_rows_left_out" if left_out else None
    except Unread as unread:
        reason = str(unread)
    except Exception:  # noqa: BLE001 - reported by reason code, never with its text
        reason = reason or "job_list_failed"
    print(json.dumps({"event": "agent_posts", "agent": agent, "outcome": reason or "ok", "posts": len(rows), "left_out": left_out}))
    return reason
