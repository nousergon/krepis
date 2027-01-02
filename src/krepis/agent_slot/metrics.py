"""Persist agent qualification and rollout records through a durable metrics outbox."""
from __future__ import annotations

import fcntl
import hashlib
import json
import re
import tempfile
from collections.abc import Callable, Sequence
from contextlib import closing, suppress
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from typing import Protocol, cast

from .secret_files import ssm_secret
from .settings import HealthPublishSettings

MIGRATIONS = Path(__file__).with_name("sql")
SLOT_RUNS_TABLE = "praxis.agent_slot_runs"
STORE_COLUMNS = ("run_id", "agent", "ops_sha", "inputs_sha256", "image_digest", "verdict", "reason",
                 "reused", "cases", "passed", "build_s", "run_s", "ran_at", "runner_version", "style_misses",
                 "flaky")


def store_row(record: dict[str, object]) -> tuple[object, ...]:
    cases = cast(list[dict[str, object]], record.get("cases") or [])
    return (record["run_id"], record["agent"], record.get("ops_sha") or "", record.get("inputs_sha256") or "",
            record.get("image_digest") or "", record["verdict"], str(record["reason"])[:400],
            bool(record.get("reused")), len(cases), sum(1 for c in cases if c["passed"]),
            record.get("build_s"), record.get("run_s"), record["ran_at"], record.get("runner_version") or "",
            sum(len(cast(list[str], c.get("style") or [])) for c in cases), sum(1 for c in cases if c.get("flaky")))


def migration_statements(directory: Path) -> list[str]:
    out: list[str] = []
    for path in sorted(directory.glob("[0-9][0-9][0-9][0-9]_*.sql")):
        body = re.sub(r"--[^\n]*", "", path.read_text())
        body = body.replace("{slot_runs_table}", SLOT_RUNS_TABLE)
        out.extend(s.strip() for s in body.split(";") if s.strip())
    if not out:
        raise FileNotFoundError(f"no migrations under {directory}")
    return out


class _Cursor(Protocol):
    def execute(self, sql: str, params: Sequence[object] | None = ...) -> object: ...


class Connection(Protocol):
    def cursor(self) -> _Cursor: ...

    def commit(self) -> None: ...

    def rollback(self) -> None: ...

    def close(self) -> None: ...


def store(record: dict[str, object], *, connect: Callable[[], Connection]) -> str | None:
    """Write the run's row; an error string on failure, never raised."""
    conn: Connection | None = None
    try:
        statements = migration_statements(MIGRATIONS)
        conn = connect()
        cur = conn.cursor()
        for sql in statements:
            cur.execute(sql)
        columns: list[str] = list(STORE_COLUMNS)
        values = list(store_row(record))
        if "swap" in record:
            columns.append("swap")
            values.append(json.dumps(record["swap"], sort_keys=True))
        cur.execute(f"INSERT INTO {SLOT_RUNS_TABLE} ({', '.join(columns)}) VALUES ("
                    + ", ".join(["%s"] * len(columns)) + ") ON CONFLICT (run_id) DO NOTHING", values)
        conn.commit()
        return None
    except Exception as error:  # noqa: BLE001 - surfaced on the check
        if conn is not None:
            with suppress(Exception):
                conn.rollback()
        return f"{type(error).__name__}: {error}"[:300].replace("\n", " ")
    finally:
        if conn is not None:
            with suppress(Exception):
                conn.close()


def queue_metrics(record: dict[str, object], outbox: Path) -> str | None:
    """Queue evidence independently of the agent gate and its S3 publication."""
    try:
        outbox.mkdir(parents=True, exist_ok=True, mode=0o700)
        name = hashlib.sha256(str(record["run_id"]).encode()).hexdigest()
        with tempfile.NamedTemporaryFile(mode="w", dir=outbox, delete=False) as tmp:
            pending = Path(tmp.name)
            try:
                _ = tmp.write(json.dumps(record))
                tmp.close()
                _ = pending.replace(outbox / f"{name}.json")
            finally:
                pending.unlink(missing_ok=True)
    except OSError as exc:
        return f"metrics outbox unavailable ({type(exc).__name__})"
    return None


def flush_metrics(outbox: Path, *, window_at: Callable[[datetime], datetime | None],
                  store_row: Callable[[dict[str, object]], str | None]) -> None:
    """Flush pending slot and swap evidence once during the router's hourly window, and log how many rows are in."""
    if not outbox.is_dir():
        return
    window = window_at(datetime.now(timezone.utc))
    if window is None:
        return
    with (outbox / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stamp = outbox / "window"
        if stamp.exists() and stamp.read_text() == window.isoformat():
            return
        rows = 0
        for pending in sorted(outbox.glob("*.json")):
            if window_at(datetime.now(timezone.utc)) != window:
                return
            if store_row(cast(dict[str, object], json.loads(pending.read_text()))):
                raise RuntimeError("agent slot metrics flush failed")
            pending.unlink()
            rows += 1
        _ = stamp.write_text(window.isoformat())
        print(json.dumps({"event": "agent_slot_metrics", "status": "stored", "rows": rows}))


def metrics_write_window(now: datetime) -> datetime | None:
    """Return the router window identity for the first five minutes of each UTC hour."""
    utc = now.astimezone(timezone.utc)
    return utc.replace(minute=0, second=0, microsecond=0) if utc.minute < 5 else None


def connect_store(parameter: str, *, region: str, application_name: str = "agent_slot", scripts: bool = False) -> Connection:
    """Read the DSN on demand and connect to it."""
    try:
        dsn = ssm_secret(parameter, region=region)
    except Exception:
        raise RuntimeError("could not read metrics DSN from SSM") from None
    return connect_dsn(dsn, application_name=application_name, scripts=scripts)


def connect_dsn(dsn: str, *, application_name: str, scripts: bool = False) -> Connection:
    """Keep connection diagnostics free of credentials.

    The values of a statement go to the server beside its text. The server takes none beside several statements at once, or
    for a view, so with *scripts* they are written into the text: only for settings, days and counts.
    """
    driver = import_module("psycopg")
    if "-pooler." in dsn:
        raise ValueError("metrics DSN must use the direct PostgreSQL endpoint")
    try:
        return cast(Connection, driver.connect(
            dsn, connect_timeout=20, application_name=application_name,
            options="-c statement_timeout=30s -c lock_timeout=5s",
            cursor_factory=driver.ClientCursor if scripts else None,
        ))
    except Exception:
        raise RuntimeError("could not connect to the metrics database") from None


HEALTH_COLUMNS = (
    "run_id", "key", "kind", "name", "doing", "started_at", "last_seen", "state_changed_at",
    "ended_at", "outcome", "reason", "call_count", "source", "updated_at",
)
HEALTH_UPSERT = (
    f"INSERT INTO praxis.runs AS r ({', '.join(HEALTH_COLUMNS)}) "
    f"VALUES ({', '.join(['%s'] * len(HEALTH_COLUMNS))}) ON CONFLICT (run_id) DO UPDATE SET "
    "doing = EXCLUDED.doing, last_seen = EXCLUDED.last_seen, state_changed_at = EXCLUDED.state_changed_at, "
    "ended_at = EXCLUDED.ended_at, outcome = EXCLUDED.outcome, reason = EXCLUDED.reason, "
    "call_count = EXCLUDED.call_count, updated_at = EXCLUDED.updated_at WHERE r.source = EXCLUDED.source"
)


def health_record_row(sample: dict[str, object], updated: datetime, *,
                      health: HealthPublishSettings) -> tuple[object, ...] | None:
    """Build the configured daily run row for the praxis.runs contract."""
    try:
        at = datetime.strptime(str(sample.get("observed_at")), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    details = sample.get(health.details_key)
    jobs = cast(dict[str, object], details).get("jobs") if isinstance(details, dict) else None
    counters = cast(dict[str, object], jobs) if isinstance(jobs, dict) else {}
    delivered, failed = counters.get("delivered"), counters.get("failed")
    tools = cast(dict[str, object], details).get("tool_failures") if isinstance(details, dict) else None
    return (
        f"{health.run_id_prefix}{at.date().isoformat()}", health.run_key, health.run_key, health.run_name,
        json.dumps({"failed": failed if type(failed) is int else None,
                    "tool_failures": tools if type(tools) is int else None}),
        at, at, at, at, str(sample.get("state") or "unobserved"), str(sample.get("state_reason") or "")[:300],
        delivered if type(delivered) is int else None, health.run_source, updated,
    )


def write_health_record(sample: dict[str, object], *, connect: Callable[[], Connection],
                        health: HealthPublishSettings) -> str | None:
    row = health_record_row(sample, datetime.now(timezone.utc), health=health)
    if row is None:
        return "Agens health sample has no valid observed_at"
    try:
        with closing(connect()) as conn:
            _ = conn.cursor().execute(HEALTH_UPSERT, row)
            conn.commit()
    except Exception as error:
        return f"Agens health write failed ({type(error).__name__})"
    return None
