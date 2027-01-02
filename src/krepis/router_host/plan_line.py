"""Say of each subscription whether new work may start on it now.

A plan's use for the week may be on a straight line: from nothing when its week began to `percent` after `hours`. New work
starts below that line. At or above it a caller waits until the line has caught up, or takes its next model. Work that has
begun goes on: the router says how things stand and refuses nothing for it.

The gate puts the answer on the model list, which a program reads before it starts, as the header `krepis-plan-usage`:
one JSON object by the plan's mode, `{"open": true}`, `{"open": false, "resets_at": …}`, or `{"open": null}` if the use
or the line can't be told. Then nothing may start either. The router looks again by itself, but most causes last until a person
repairs them, so krepis-agent answers that the plan's setup is broken, for which each agent has an alarm.
"""
from __future__ import annotations

import json
import time
import tomllib
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Generic, Protocol, TypeVar, cast

from krepis.plan_meter import NEW_WEEK, Line, Meter, Record, unusable
from krepis.safe_errors import failure
from krepis.strict_config import yaml_document

from .serve import log
from .settings import PLAN_USAGE_HEADER, PlanUsage

#: The table of the limits file that holds the line.
TABLE = "x-usage-line"
#: How long to keep what was read, and how soon to look again after a failure.
KEEP_S, RETRY_S = 300, 30

T = TypeVar("T")
class _Body(Protocol):
    def read(self) -> bytes: ...


class _Store(Protocol):
    def get_object(self, *, Bucket: str, Key: str) -> dict[str, _Body]: ...


def _store() -> _Store:
    import boto3  # pyright: ignore[reportMissingTypeStubs]
    from botocore.config import Config  # pyright: ignore[reportMissingTypeStubs]

    # A program waits for the model list for five seconds.
    quick = Config(connect_timeout=1, read_timeout=2, retries={"total_max_attempts": 1})
    return cast(_Store, boto3.client("s3", config=quick))  # pyright: ignore[reportUnknownMemberType]


def standing(record: Record, line: Line, now: datetime) -> dict[str, object]:
    """Whether new work may start, and if not, when the line reaches what is used, or the next week is read."""
    if unusable(record, now):
        return {"open": None}
    week = record.weekly
    until = week.resets_at
    if now >= until:
        until += NEW_WEEK
    elif week.used_percent < line.percent:
        until = min(until, week.week_start + timedelta(hours=week.used_percent * line.hours / line.percent))
    if now >= until:
        return {"open": True}
    return {"open": False, "resets_at": until.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


class PlanLine:
    """Reads the limits file and each record, where its meter now writes it, again after some minutes, and logs what is wrong with it once for each read."""

    def __init__(self, usage: PlanUsage, store: Callable[[], _Store] = _store,
                 clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self._usage, self._store, self._clock = usage, store, clock
        self._line, self._records = _Kept[Line](), {mode: _Kept[Record]() for mode in usage.meters}

    def header(self) -> tuple[bytes, bytes]:
        return PLAN_USAGE_HEADER.encode(), json.dumps({mode: self._plan(mode) for mode in self._usage.meters}).encode()

    def _plan(self, mode: str) -> dict[str, object]:
        line = self._line.get("limits", self._read_line)
        record = self._records[mode].get(mode, lambda: self._read_record(mode))
        return standing(record, line, self._clock()) if line and record else {"open": None}

    def _read_line(self) -> Line:
        limits = tomllib.loads(Path(self._usage.limits).read_text(encoding="utf-8"))
        return Line.model_validate(limits[TABLE])

    def _read_record(self, mode: str) -> Record:
        meter = Meter.model_validate(yaml_document(Path(self._usage.meters[mode]).read_text(encoding="utf-8")))
        bucket, _, key = meter.record.removeprefix("s3://").partition("/")
        record = Record.model_validate_json(self._store().get_object(Bucket=bucket, Key=key)["Body"].read())
        if why := unusable(record, self._clock()):
            log("plan_usage", mode, why, recorded=record.utc.isoformat())
        return record


class _Kept(Generic[T]):
    """The last thing read, or None after a failure, until it is time to read again."""

    def __init__(self) -> None:
        self._until, self._value = 0.0, cast("T | None", None)

    def get(self, source: str, read: Callable[[], T]) -> T | None:
        if time.monotonic() >= self._until:
            try:
                self._value = read()
            except Exception as error:  # noqa: BLE001 - whatever is wrong, no work starts, and the model list is still served
                self._value = None
                log("plan_usage", source, "failed", reason=failure(error))
            self._until = time.monotonic() + (KEEP_S if self._value else RETRY_S)
        return self._value
