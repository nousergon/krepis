"""Turn each subscription's meter into the times the gateway scan needs.

Only the first reading at or above the free allowance has to survive the timer.
The meter supplies the week anew each time, even after a midweek reset.
"""
from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Self, cast

from pydantic import AwareDatetime, TypeAdapter, model_validator

from krepis.agent_slot.settings import StrictModel
from krepis.plan_meter import FRESH, NEW_WEEK, Line, Meter, Number, Record, unusable
from krepis.strict_config import json_document


class Plan(Line, Meter, StrictModel, strict=True):
    free: Number = 0

    @model_validator(mode="after")
    def free_below_limit(self) -> Self:
        if self.free >= self.percent:
            raise ValueError("the free part must end before the limit")
        return self


class Moment(StrictModel):
    week_start: AwareDatetime
    reached: AwareDatetime

    @model_validator(mode="after")
    def within_week(self) -> Self:
        if self.reached < self.week_start:
            raise ValueError("the free part ended before the week began")
        return self


MOMENTS = TypeAdapter(dict[str, Moment])


def replace(path: Path, text: str, *, public: bool = False) -> None:
    file = NamedTemporaryFile("w", dir=path.parent, delete=False)
    temp = Path(file.name)
    try:
        with file:
            _ = file.write(text)
        if public:
            temp.chmod(0o644)
        _ = temp.replace(path)
    except OSError:
        temp.unlink(missing_ok=True)
        raise


@contextmanager
def locked(folder: Path) -> Generator[None, None, None]:
    """Keep overlapping runs in order from the first read through both replacements."""
    directory = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        yield
    finally:
        os.close(directory)


def standing(plan: Plan, record: Record, previous: Moment | None) -> tuple[dict[str, int | bool], Moment | None]:
    week = record.weekly
    start, used = week.week_start, week.used_percent
    moment = None
    if plan.free and used >= plan.free:
        moment = previous
        if moment is None or abs(moment.week_start - start) > NEW_WEEK:
            moment = Moment(week_start=start, reached=record.utc)

    full = used >= plan.percent
    if full:
        opens = week.resets_at
    elif used < plan.free:
        opens = start
    else:
        begin = moment.reached if moment else start
        end = max(begin, start + timedelta(hours=plan.hours))
        opens = begin + (end - begin) * ((used - plan.free) / (plan.percent - plan.free))
    until = min(record.utc + FRESH, week.resets_at)
    return {"opens_at": int(opens.timestamp()), "until": int(until.timestamp()), "full": full}, moment


def checked_json(text: str) -> str:
    """Reject duplicate keys before Pydantic checks JSON types and ISO timestamps."""
    _ = json_document(text)
    return text


def read(plan: Plan, region: str) -> Record:
    import boto3  # pyright: ignore[reportMissingTypeStubs]

    bucket, _, key = plan.record.removeprefix("s3://").partition("/")
    body = cast(bytes, boto3.client("s3", region_name=region).get_object(Bucket=bucket, Key=key)["Body"].read())  # pyright: ignore[reportUnknownMemberType]
    record = Record.model_validate_json(checked_json(body.decode()), strict=True)
    now = datetime.now(timezone.utc)
    if unusable(record, now) or not record.weekly.week_start <= record.utc <= now:
        raise ValueError("unusable meter record")
    return record


def report(plans: dict[str, Plan], region: str, told: Callable[[str, Exception], int]) -> tuple[str, int]:
    if not plans:
        return "{}", 0
    path = Path(os.environ["STATE_DIRECTORY"]) / "moments.json"
    try:
        kept = MOMENTS.validate_json(checked_json(path.read_text()), strict=True)
    except FileNotFoundError:
        kept = {}
    updated = kept.copy()
    result: dict[str, dict[str, int | bool]] = {}
    failed = 0
    for name, plan in plans.items():
        try:
            result[name], moment = standing(plan, read(plan, region), kept.get(name))
            if moment is None:
                updated.pop(name, None)
            else:
                updated[name] = moment
        except Exception as error:  # noqa: BLE001 - the next plan can still be read
            failed = told(name, error)
    if updated != kept:
        replace(path, MOMENTS.dump_json(updated).decode())
    return json.dumps(result), failed
