"""Typed inputs for the usage table and the provider spend reading."""
from __future__ import annotations

from contextlib import suppress
from pathlib import Path
from typing import Annotated
from zoneinfo import ZoneInfo

import yaml
from pydantic import Field, PositiveInt, StringConstraints, field_validator

from krepis.agent_slot.settings import StrictModel

Relation = Annotated[str, StringConstraints(pattern=r"^[a-z_][a-z0-9_]*\.[a-z_][a-z0-9_]*$")]
Name = Annotated[str, StringConstraints(min_length=1)]
CheckId = Annotated[str, StringConstraints(pattern=r"^[^/]+$")]  # One path segment, as the publisher requires.


class S3Object(StrictModel):
    bucket: Name
    key: Name


class DailySettings(StrictModel):
    dsn_parameter: Name
    table: Relation = Field(description="Table this package creates and owns.")
    trace_table: Relation = Field(description="Existing table of llm_trace.v1 rows.")
    timezone: Name
    day_start_hour: Annotated[int, Field(strict=True, ge=0, le=23)] = Field(
        default=0, description="After a change, days that are not recomputed keep their old hours; rerun with --since.")
    recompute_days: PositiveInt = Field(
        default=3, description="Closed days each run recomputes; keep it inside the spend log's retention.")
    max_gap_hours: Annotated[int, Field(strict=True, ge=1, le=22)] = Field(
        default=12, description="Longest normal time between two calls of one source. A longer gap leaves every day it "
        "touches partial. A shorter outage is not detected. Below 23, so that an empty day is always partial.")
    categories: dict[Name, Name] = Field(
        default_factory=dict, description="Category to a PostgreSQL pattern on the call site; the first match wins. "
        "Only a daily run judges the patterns: check-config accepts one PostgreSQL would refuse.")
    export: S3Object
    export_days: PositiveInt = 60
    check_id: CheckId = "llm_usage_daily"
    cadence_minutes: PositiveInt = 1440

    @field_validator("categories")
    @classmethod
    def no_total_name(cls, value: dict[str, str]) -> dict[str, str]:
        if "ALL" in value:
            raise ValueError("ALL names the totals")
        return value

    @field_validator("timezone")
    @classmethod
    def known_timezone(cls, value: str) -> str:
        with suppress(KeyError, ValueError, OSError):
            return ZoneInfo(value).key
        raise ValueError("unknown timezone")


class ProviderSpendSettings(StrictModel):
    key_parameter: Name = Field(description="Parameter holding a DeepInfra key with the billing:read scope.")
    reading: S3Object
    check_id: CheckId = "llm_usage_provider_spend"
    cadence_minutes: PositiveInt = 60


class Settings(StrictModel):
    region: Name
    daily: DailySettings | None = None
    provider_spend: ProviderSpendSettings | None = None

    @classmethod
    def load(cls, path: Path) -> Settings:
        document: object = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or "llm_usage" not in document:
            raise ValueError("the config has no llm_usage section")
        return cls.model_validate(document["llm_usage"])
