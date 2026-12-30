"""How each subscription stands, for the model gateway: `krepis-scan` reads it for each request (router/src/limit.rs).

A plan's use for the week may be on a straight line to `percent` after `hours`. With `free` the first part may be used at any time, and
the line runs from there: from the moment when the use reached `free`. That moment is kept in a file, since no meter tells it later.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Protocol, cast

from pydantic import AwareDatetime, Field, StringConstraints, TypeAdapter

from krepis.agent_slot.settings import StrictModel
from krepis.router_host.plan_line import Record, unusable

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


#: The scan's words: `open`, `full`, and in `resets_at` the second when it opens again.
Standing = Mapping[str, int | None]
KEPT = TypeAdapter(dict[str, Passed])


def standing(plan: Plan, record: Record, passed: Passed | None, now: datetime) -> tuple[Standing, Passed | None]:
    """Whether new work may start, else when it may again; and the moment when the free part ended, to keep."""
    if why := unusable(record, now):
        raise ValueError(f"the meter's record is unusable: {why}")
    week, used = record.weekly, record.weekly.used_percent
    if now >= week.resets_at:  # the meter hasn't read the new week yet
        return {"open": False, "resets_at": int(now.timestamp()) + 600}, None
    if used >= plan.percent:
        return {"open": False, "full": True, "resets_at": int(week.resets_at.timestamp())}, passed
    if used < plan.free:
        return {"open": True}, None
    if plan.free and (passed is None or abs(passed.week - week.week_start) > SAME_WEEK):
        passed = Passed(week=week.week_start, at=max(record.utc, week.week_start))
    begin = passed.at if plan.free and passed else week.week_start
    end = week.week_start + timedelta(hours=plan.hours)
    due = begin + max(end - begin, timedelta()) * ((used - plan.free) / (plan.percent - plan.free))
    return ({"open": True} if now >= due else {"open": False, "resets_at": int(min(due, week.resets_at).timestamp())}), passed


def plans(settings: dict[str, Plan], kept: Path, store: Store,
          clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> tuple[dict[str, Standing], dict[str, Exception]]:
    """How each plan stands, and why one can't be told. That stops no other plan, but nothing new starts on it."""
    before = KEPT.validate_json(kept.read_bytes()) if kept.exists() else {}
    after: dict[str, Passed] = {}
    said: dict[str, Standing] = {}
    unread: dict[str, Exception] = {}
    for name, plan in settings.items():
        passed = before.get(name)
        try:
            bucket, _, key = plan.record.removeprefix("s3://").partition("/")
            record = Record.model_validate_json(store.get_object(Bucket=bucket, Key=key)["Body"].read())
            said[name], passed = standing(plan, record, passed, clock())
        except Exception as error:  # noqa: BLE001
            said[name], unread[name] = {"open": None}, error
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
