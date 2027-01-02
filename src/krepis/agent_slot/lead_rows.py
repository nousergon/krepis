"""Keep every run of an agent's track leads in `praxis.lead_runs`, one row for each fire. The run folder drops a run
after a week (`lead_run.LEDGER_KEEP_S`); its row stays."""
from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import closing
from typing import cast

from .metrics import MIGRATIONS, Connection, migration_statements

#: The field of a check's line and the finding in its record that name why the runs were not stored.
STORE_ERROR = "lead_rows_error"
#: Each column a run fills, with its type.
COLUMNS = {
    "agent": "text", "fire": "text", "track": "text", "started_at": "timestamptz", "ended_at": "timestamptz",
    "step": "text", "reason": "text", "model": "text", "item": "text", "pull_request": "text", "planned": "jsonb",
    "refused": "jsonb", "question": "text", "said": "text", "trace_id": "text",
}
_CHANGING = [column for column in COLUMNS if column not in ("agent", "fire", "started_at")]
# A run that hasn't changed is not written again: every check sends a week of runs.
UPSERT = (
    f"INSERT INTO praxis.lead_runs AS r ({', '.join(COLUMNS)}) SELECT {', '.join(COLUMNS)} "
    f"FROM jsonb_to_recordset(%s::jsonb) AS run({', '.join(f'{name} {kind}' for name, kind in COLUMNS.items())}) "
    "ON CONFLICT (agent, fire) DO UPDATE SET started_at = coalesce(r.started_at, EXCLUDED.started_at), "
    f"{', '.join(f'{column} = EXCLUDED.{column}' for column in _CHANGING)}, updated_at = now() "
    f"WHERE ({', '.join(f'r.{column}' for column in _CHANGING)}) "
    f"IS DISTINCT FROM ({', '.join(f'EXCLUDED.{column}' for column in _CHANGING)})"
)


def _storable(value: object) -> object:
    """PostgreSQL refuses a NUL and half a surrogate pair. A lead's text may hold one, and it would stop every row."""
    if isinstance(value, str):
        return value.replace("\0", "").encode("utf-8", "replace").decode()
    if isinstance(value, list):
        return [_storable(entry) for entry in cast(list[object], value)]
    if isinstance(value, dict):
        return {key: _storable(entry) for key, entry in cast(dict[str, object], value).items()}
    return value


def _row(run: dict[str, object]) -> dict[str, object]:
    asked = cast(list[dict[str, object]], run["needs_person"])
    return {
        "agent": run["who"], "fire": run["fire"], "track": run["track"], "started_at": run["taken"],
        "ended_at": run["ended"], "step": run["step"], "reason": run["reason"], "model": run["model"],
        "item": run["item"], "pull_request": run["pull"], "planned": run["planned"], "refused": run["refused"],
        "question": asked[0]["question"] if asked else None, "said": run["said"], "trace_id": run["trace_id"],
    }


def store(runs: list[dict[str, object]], *, connect: Callable[[], Connection]) -> str | None:
    """Write the rows of `lead_run.ledger`. Return a fixed reason code on failure, and never raise: the next check
    sends the same runs again, as long as the run folder has them."""
    if not runs:
        return None
    reason = "lead_rows_database_away"
    try:
        with closing(connect()) as connection:
            reason = "lead_rows_write_failed"
            cursor = connection.cursor()
            for statement in migration_statements(MIGRATIONS):
                _ = cursor.execute(statement)
            _ = cursor.execute(UPSERT, (json.dumps(_storable([_row(run) for run in runs])),))
            connection.commit()
    except Exception:  # noqa: BLE001 - reported by reason code, never with its text
        return reason
    return None
