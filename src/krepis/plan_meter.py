"""The subscriptions that krepis-agent can start a program on, and what a plan's meter writes about its use."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Annotated

from pydantic import AwareDatetime, BaseModel, Field, StringConstraints

#: The plans that krepis-agent can start a program on: the `mode` of a plan's models, by which the scan and the products
#: know them, and the registry's provider of these models.
CLAUDE_PLAN, CHATGPT_PLAN = "claude-plan", "chatgpt-plan"
PLANS = {CLAUDE_PLAN: "anthropic", CHATGPT_PLAN: "openai"}
#: Ends the name of a plan's model, after the registry's keyword for that model: `claude-opus-plan`.
PLAN_MODEL = "-plan"
#: A record older than this says nothing about now.
FRESH = timedelta(hours=6)
#: How long a meter may take to read a new week. Until then nothing starts, but nothing is broken either.
NEW_WEEK = timedelta(hours=1)

Number = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Line(BaseModel):
    percent: Annotated[float, Field(gt=0, le=100)]
    hours: Annotated[float, Field(gt=0, le=168)]


class Meter(BaseModel):
    record: Annotated[str, StringConstraints(pattern=r"^s3://[^/]+/.+")]


class Week(BaseModel):
    used_percent: Number
    week_start: AwareDatetime
    resets_at: AwareDatetime


class Record(BaseModel):
    """What a plan's meter wrote last."""

    utc: AwareDatetime
    weekly: Week


def unusable(record: Record, now: datetime) -> str | None:
    """Why *record* says nothing about now."""
    if record.utc < now - FRESH:
        return "stale"
    return None if record.weekly.week_start <= now < record.weekly.resets_at + NEW_WEEK else "another_week"
