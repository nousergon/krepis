"""Did each session of an agent get the operator's instructions, and in the version of now?

krepis-scan tells the version for each call, and the copy keeps it. A single call proves nothing: the helpers and subagents of a session
carry no instructions. So the calls of the last day are judged by session: an app, a part of it and its task. Calls without a task
count as one session for each hour.
"""
from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import NamedTuple, cast

from .settings import Instructions
from .sync import Cursor, Unmeasured

WINDOW = timedelta(days=1)
#: An agent can read the file just before it changes, and make its first call a while later.
GRACE = timedelta(hours=2)
LINE = re.compile(r"^Instructions version: ([0-9a-f]{12})\r?$", re.MULTILINE)
#: A caller writes its task, and the check is published.
ODD = re.compile(r"[^\w#./:-]")
#: By session: when it began, and the version in its newest call that has one. A call that nobody looked at is left out.
SESSIONS = """SELECT app, callsite, run_id, min(started_at),
       (array_agg(instructions ORDER BY started_at DESC) FILTER (WHERE instructions <> 'none'))[1]
FROM {table} JOIN unnest(%s::text[], %s::text[]) told(app, callsite) USING (app, callsite)
WHERE started_at > %s AND status = 'success' AND instructions IS NOT NULL
GROUP BY app, callsite, run_id, CASE WHEN run_id IS NULL THEN date_trunc('hour', started_at) END
ORDER BY min(started_at) DESC"""


class Session(NamedTuple):
    app: str
    part: str
    task: str | None
    began: datetime
    version: str | None


def current(settings: Instructions) -> tuple[str, datetime]:
    """The version in the file, and when the file last changed."""
    try:
        found = LINE.search(settings.file.read_text(encoding="utf-8"))
        changed = datetime.fromtimestamp(settings.file.stat().st_mtime, UTC)
    except (OSError, ValueError) as exc:
        raise Unmeasured(f"the instructions file can't be read: {type(exc).__name__}") from None
    if not found:
        raise Unmeasured("the instructions file names no version")
    return found[1], changed


def judged(cursor: Cursor, table: str, settings: Instructions, now: datetime) -> tuple[bool, str]:
    """Whether every session had them, and what the check says of it."""
    version, changed = current(settings)
    told = [(app, part) for app, parts in settings.callsites.items() for part in parts]
    cursor.execute(SESSIONS.format(table=table), ([app for app, _ in told], [part for _, part in told], now - WINDOW))
    sessions = [Session(*cast("tuple[str, str, str | None, datetime, str | None]", tuple(row))) for row in cursor.fetchall()]
    if not sessions:
        return True, "no session was looked at for the instructions"
    missing = [one for one in sessions if one.version is None]
    old = [one for one in sessions if one.version not in (None, version) and one.began > changed + GRACE]
    if not missing and not old:
        return True, f"{len(sessions)} session(s) of the last day had the instructions"
    newest = max([*missing, *old], key=lambda one: one.began)
    name = " ".join(ODD.sub("?", text)[:80] for text in (newest.app, newest.part, newest.task) if text)
    return False, f"{len(missing)} session(s) of the last day without the instructions, {len(old)} with an old version, the newest {name}"
