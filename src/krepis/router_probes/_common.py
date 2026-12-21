"""What the router probes share: exit codes, step logs, secret-free
failure text, the validated registry, the Postgres row writer, and the host I/O a run reaches through (injected, so tests never touch
a network, a database or a bucket)."""
from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from importlib import import_module
from typing import Protocol, TypedDict, cast

from pydantic import ValidationError

from krepis.llm_errors import http_status_of
from krepis.model_registry import Registry
from krepis.model_registry import load_registry as _load_registry

from .settings import RouterProbeSettings

#: Measured everything it was given; nothing to report.
EXIT_OK = 0
#: Measured everything it was given; something needs attention. Not 1: that is
#: Python's own exit for an uncaught exception, and a unit that accepts a
#: finding (``SuccessExitStatus=3``) must still fail on a crash.
EXIT_FINDING = 3
#: Could not measure all of its input: empty, malformed or partly unexaminable.
EXIT_UNMEASURABLE = 2


def log_step(logger: logging.Logger, step: str, *, run_id: str, outcome: str, **fields: object) -> None:
    """One structured line per key step: what ran, on what, the outcome, the run id."""
    logger.info(json.dumps({"step": step, "run_id": run_id, "outcome": outcome, **fields},
                           sort_keys=True, default=str))


class Unmeasured(RuntimeError):
    """Input a run could not examine. The text is ours (codes, table and column names), so it is publishable."""


def failure(exc: BaseException) -> str:
    """Class names, SQLSTATE, HTTP status and settings field names only: a driver,
    HTTP or validation message can quote a DSN, a header or a provider body."""
    if isinstance(exc, Unmeasured):
        return str(exc)
    out = " from ".join(type(e).__name__ for e in (exc, exc.__cause__) if e is not None)
    state: object = getattr(exc, "pgcode", None)
    if state:
        return f"{out}, SQLSTATE {state}"
    if isinstance(exc, ValidationError):
        fields = {str(e["loc"][0]) for e in exc.errors() if e["loc"]} & set(RouterProbeSettings.model_fields)
        return f"{out} ({', '.join(sorted(fields))})" if fields else out
    status = http_status_of(exc)
    return f"{out}, HTTP {status}" if status else out


def load_registry(settings: RouterProbeSettings) -> Registry:
    """The settings' registry, refused when any row or group would go unexamined."""
    registry = _load_registry(settings.registry_path)
    if not registry.models:
        raise Unmeasured("registry lists no models")
    if (len(registry.models) != len(cast("list[object]", registry.doc["models"]))
            or not all(isinstance(mid, str) and mid for mid in cast("Mapping[object, object]", registry.models))):
        raise Unmeasured("registry rows without a unique id")
    for members in cast("Mapping[object, object]", registry.groups).values():
        if not isinstance(members, list) or not all(isinstance(m, str) for m in cast("list[object]", members)):
            raise Unmeasured("registry model_groups must list model ids")
    return registry


def finding(key: object, detail: object) -> dict[str, object]:
    """One check-envelope finding."""
    return {"key": str(key), "detail": str(detail)[:500]}


def run_stamp(when: datetime) -> str:
    return when.strftime("%Y%m%dT%H%M%SZ")


def exit_code(*, measured_all: bool, finding: bool) -> int:
    if not measured_all:
        return EXIT_UNMEASURABLE
    return EXIT_FINDING if finding else EXIT_OK


class Cursor(Protocol):
    def execute(self, sql: str, params: Sequence[object] | None = ...) -> object: ...


class Connection(Protocol):
    def cursor(self) -> Cursor: ...

    def commit(self) -> None: ...

    def rollback(self) -> None: ...

    def close(self) -> None: ...


class StoreOutcome(TypedDict):
    table: str
    rows: int
    error: str | None


def write_rows(connect: Callable[[], Connection], *, ddl: Sequence[str], table: str,
               columns: Sequence[str], rows: Sequence[Sequence[object]]) -> StoreOutcome:
    """Apply the table's re-runnable DDL and insert the run's rows in one
    transaction, keyed ``(run_id, model)``. Returns the error; never raises, so
    a database outage costs the record its rows and never the record."""
    conn: Connection | None = None
    try:
        conn = connect()
        cur = conn.cursor()
        for statement in ddl:
            _ = cur.execute(statement)
        if rows:
            one = "(" + ", ".join(["%s"] * len(columns)) + ")"
            _ = cur.execute(f"INSERT INTO {table} ({', '.join(columns)}) VALUES "
                            + ", ".join([one] * len(rows)) + " ON CONFLICT (run_id, model) DO NOTHING",
                            [v for row in rows for v in row])
        conn.commit()
        return {"table": table, "rows": len(rows), "error": None}
    except Exception as exc:  # noqa: BLE001 - returned and surfaced on the check
        if conn is not None:
            with suppress(Exception):
                conn.rollback()
        return {"table": table, "rows": len(rows), "error": failure(exc)}
    finally:
        if conn is not None:
            with suppress(Exception):
                conn.close()


class PublishCheck(Protocol):
    def __call__(self, *, check_id: str, label: str, status: str, summary: str, cadence_minutes: int,
                 findings: list[dict[str, object]], deep_link: str | None,
                 extra: Mapping[str, object]) -> None: ...


class Alert(Protocol):
    def __call__(self, message: str, *, severity: str, source: str, dedup_key: str,
                 details_url: str | None) -> None: ...


class _ObjectStore(Protocol):
    def put_object(self, **kwargs: object) -> None: ...


@dataclass(frozen=True)
class HostIO:
    """Everything a run reaches outside the process."""

    connect: Callable[[], Connection]
    put_object: Callable[[str, str, bytes, str | None], None]
    publish_check: PublishCheck
    alert: Alert
    get_secret: Callable[[str], str]


def publish_unmeasured(io: HostIO | None, *, check_id: str, label: str, cadence_minutes: int, run_id: str,
                       reason: str) -> tuple[dict[str, object], int]:
    """The run examined nothing it can report: an ``error`` check and exit 2. *io* is None on a dry run."""
    summary = f"NOT MEASURED: {reason}"
    if io is not None:
        io.publish_check(check_id=check_id, label=label, status="error", summary=summary,
                         cadence_minutes=cadence_minutes, findings=[finding("not_measured", reason)],
                         deep_link=None, extra={"run_id": run_id})
    return {"run_id": run_id, "status": "error", "summary": summary}, EXIT_UNMEASURABLE


def live_io(settings: RouterProbeSettings, application_name: str) -> HostIO:  # pragma: no cover - live AWS, Postgres
    from functools import partial

    import boto3  # pyright: ignore[reportMissingTypeStubs]

    from krepis.agent_slot.metrics import connect_store
    from krepis.alerts import publish
    from krepis.secrets import get_secret

    s3 = cast(_ObjectStore, boto3.client("s3", region_name=settings.region))  # pyright: ignore[reportUnknownMemberType]

    def put_object(bucket: str, key: str, body: bytes, encoding: str | None) -> None:
        extra = {"ContentEncoding": encoding} if encoding else {}
        s3.put_object(Bucket=bucket, Key=key, Body=body, ContentType="application/json", **extra)

    def publish_check(*, check_id: str, label: str, status: str, summary: str, cadence_minutes: int,
                      findings: list[dict[str, object]], deep_link: str | None,
                      extra: Mapping[str, object]) -> None:
        fcr = import_module("nousergon_lib.fleet_check_result")
        envelope = cast("dict[str, object]", fcr.build(
            check_id=check_id, label=label, status=status, summary=summary,
            cadence_minutes=cadence_minutes, findings=findings, deep_link=deep_link))
        envelope.update(extra)
        _ = fcr.emit(envelope)

    def alert(message: str, *, severity: str, source: str, dedup_key: str, details_url: str | None) -> None:
        _ = publish(message, severity=severity, source=source, dedup_key=dedup_key,
                    dedup_window_min=60 * 12, details_url=details_url)

    def secret(name: str) -> str:
        return str(get_secret(name, required=True))

    return HostIO(connect=partial(connect_store, settings.metrics_dsn_parameter, region=settings.region,
                                  application_name=application_name),
                  put_object=put_object, publish_check=publish_check, alert=alert, get_secret=secret)
