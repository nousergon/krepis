"""Persist agent qualification and rollout records through a durable metrics outbox."""
from __future__ import annotations

import fcntl
import hashlib
import json
import re
import tempfile
from collections.abc import Callable, Sequence
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, cast

STORE_COLUMNS = ("run_id", "agent", "ops_sha", "inputs_sha256", "image_digest", "verdict", "reason",
                 "reused", "cases", "passed", "build_s", "run_s", "ran_at", "runner_version")


def store_row(record: dict[str, object]) -> tuple[object, ...]:
    cases = cast(list[dict[str, object]], record.get("cases") or [])
    return (record["run_id"], record["agent"], record.get("ops_sha") or "", record.get("inputs_sha256") or "",
            record.get("image_digest") or "", record["verdict"], str(record["reason"])[:400],
            bool(record.get("reused")), len(cases), sum(1 for c in cases if c["passed"]),
            record.get("build_s"), record.get("run_s"), record["ran_at"], record.get("runner_version") or "")


def migration_statements(directory: Path) -> list[str]:
    out: list[str] = []
    for path in sorted(directory.glob("[0-9][0-9][0-9][0-9]_*.sql")):
        body = re.sub(r"--[^\n]*", "", path.read_text())
        out.extend(s.strip() for s in body.split(";") if s.strip())
    if not out:
        raise FileNotFoundError(f"no migrations under {directory}")
    return out


class _Cursor(Protocol):
    def execute(self, sql: str, params: Sequence[object] | None = ...) -> object: ...


class _Connection(Protocol):
    def cursor(self) -> _Cursor: ...

    def commit(self) -> None: ...

    def rollback(self) -> None: ...

    def close(self) -> None: ...


def store(record: dict[str, object], *, connect: Callable[[], _Connection],
          table: str, migrations: Path) -> str | None:
    """Write the run's row; an error string on failure, never raised."""
    conn: _Connection | None = None
    try:
        if not re.fullmatch(r"[a-z_][a-z_0-9]*(?:\.[a-z_][a-z_0-9]*)?", table):
            raise ValueError("invalid database table name")
        statements = migration_statements(migrations)
        conn = connect()
        cur = conn.cursor()
        for sql in statements:
            cur.execute(sql)
        columns: list[str] = list(STORE_COLUMNS)
        values = list(store_row(record))
        if "swap" in record:
            columns.append("swap")
            values.append(json.dumps(record["swap"], sort_keys=True))
        cur.execute(f"INSERT INTO {table} ({', '.join(columns)}) VALUES ("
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
    """Flush pending slot and swap evidence once during the router's hourly window."""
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
        for pending in sorted(outbox.glob("*.json")):
            if window_at(datetime.now(timezone.utc)) != window:
                return
            if store_row(cast(dict[str, object], json.loads(pending.read_text()))):
                raise RuntimeError("agent slot metrics flush failed")
            pending.unlink()
        _ = stamp.write_text(window.isoformat())
