"""How each subscription stands, for the model gateway: `krepis-scan` reads it for each request (router/src/limit.rs).

A plan's use for the week may be on a straight line to `percent` after `hours`. With `free` the first part may be used at any time, and
the line runs from there: from the moment when the use reached `free`. That moment is kept in a file, since no meter tells it later.
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Protocol, TypedDict, cast

from pydantic import AwareDatetime, Field, StringConstraints, TypeAdapter

from krepis.agent_slot.settings import StrictModel
from krepis.router_host.plan_line import FRESH, Record, unusable

#: A meter can tell the start of the same week a little differently each time.
SAME_WEEK = timedelta(hours=1)


class Plan(StrictModel):
    record: Annotated[str, StringConstraints(pattern=r"^s3://[^/]+/.+")] = Field(description="What the plan's meter writes.")
    free: Annotated[float, Field(ge=0, lt=100)] = Field(default=0, description="Percent of the week that may be used at any time.")
    percent: Annotated[float, Field(gt=0, le=100)] = Field(description="At this use everything stops, also a task that has begun.")
    hours: Annotated[float, Field(gt=0, le=168)] = Field(description="So long after its week began a plan may reach `percent`.")


class Passed(StrictModel):
    """When a plan's use reached `free`, and in which week."""

    week: AwareDatetime
    at: AwareDatetime


class Body(Protocol):
    def read(self) -> bytes: ...


class Store(Protocol):
    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Body]: ...


class Standing(TypedDict):
    """For the scan. Each time is in seconds since 1970."""

    opens_at: int
    #: From then on this says nothing any more.
    until: int
    full: bool


KEPT = TypeAdapter(dict[str, Passed])


def standing(plan: Plan, record: Record, passed: Passed | None) -> tuple[Standing, Passed | None]:
    """When new work may start, and the moment when the free part ended, to keep."""
    week, used = record.weekly, record.weekly.used_percent
    opens = week.week_start
    if used < plan.free:
        passed = None
    else:
        if plan.free and (passed is None or abs(passed.week - week.week_start) > SAME_WEEK):
            passed = Passed(week=week.week_start, at=record.utc)
        begin = passed.at if plan.free and passed else week.week_start
        end = week.week_start + timedelta(hours=plan.hours)
        opens = begin + max(end - begin, timedelta()) * ((used - plan.free) / (plan.percent - plan.free))
    if full := used >= plan.percent:
        opens = week.resets_at
    until = min(record.utc + FRESH, week.resets_at)
    return {"opens_at": int(opens.timestamp()), "until": int(until.timestamp()), "full": full}, passed


def plans(settings: dict[str, Plan], kept: Path, store: Callable[[], Store],
          clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> tuple[dict[str, Standing], dict[str, Exception]]:
    """How each plan stands, and why one can't be told. That stops no other plan, but nothing new starts on it."""
    try:
        before = KEPT.validate_json(kept.read_bytes())
    except (OSError, ValueError):  # then the free part ended now
        before = {}
    after: dict[str, Passed] = {}
    said: dict[str, Standing] = {}
    unread: dict[str, Exception] = {}
    for name, plan in settings.items():
        passed = before.get(name)
        try:
            bucket, _, key = plan.record.removeprefix("s3://").partition("/")
            record = Record.model_validate_json(store().get_object(Bucket=bucket, Key=key)["Body"].read())
            if why := unusable(record, clock()):
                raise ValueError(f"the meter's record is unusable: {why}")
            said[name], passed = standing(plan, record, passed)
        except Exception as error:  # noqa: BLE001
            unread[name] = error
        if passed:
            after[name] = passed
    if after != before:
        new = kept.with_suffix(".new")
        _ = new.write_bytes(KEPT.dump_json(after))
        _ = new.replace(kept)
    return said, unread


def s3() -> Store:
    import boto3  # pyright: ignore[reportMissingTypeStubs]

    return cast(Store, boto3.client("s3"))  # pyright: ignore[reportUnknownMemberType]
