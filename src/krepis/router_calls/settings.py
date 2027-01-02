"""Typed inputs of the copy."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import Field, PositiveInt, StringConstraints, model_validator
from pydantic_core import PydanticCustomError

from krepis.agent_slot.settings import KeyPrefix, LocalDsn, S3BucketName, StrictModel
from krepis.host_cli import section
from krepis.llm_usage.settings import Name, Relation


#: The longest that systemd lets one copy run.
COPY_LIMIT_S = 600

#: Each run logs and publishes it, so it has no place for a password or a token: no user, query or fragment.
Address = Annotated[str, StringConstraints(pattern=r"^https://[A-Za-z0-9.-]+(/[A-Za-z0-9_.-]+)*$")]


class Traces(StrictModel):
    """Where each program's traces are stored. A program that stands nowhere here counts as missing its traces."""

    bucket: S3BucketName
    apps: dict[Name, tuple[KeyPrefix, ...]] = Field(
        default_factory=dict, description="The `app` of the calls to the prefixes under which its traces are stored, each as "
        "`<prefix>/date=<UTC day>/<trace id>.jsonl.gz`.")
    untraced: dict[Name, Address] = Field(
        default_factory=dict, description="A program without a recorder to the issue that builds it. It is counted and named, but "
        "the check stays as it is.")
    ignored: tuple[Name, ...] = Field(default=(), description="Programs whose calls need no trace.")
    console_schema: Annotated[str, StringConstraints(pattern=r"^[a-z_][a-z0-9_]*$")] = Field(
        default="console", description="Schema of the view `trace_day`.")

    @model_validator(mode="after")
    def _each_app_once(self) -> Traces:
        named = [*self.apps, *self.untraced, *self.ignored]
        if len(named) != len(set(named)):
            raise PydanticCustomError("app_named_twice", "an app stands in one of apps, untraced and ignored, once")
        return self


class Instructions(StrictModel):
    """Which agents must get the operator's instructions."""

    file: Annotated[Path, Field(strict=False, description="The text that they get, with a line `Instructions version: ` and 12 digits of 0-9a-f.")]
    callsites: dict[Name, Annotated[tuple[Name, ...], Field(min_length=1)]] = Field(
        min_length=1, description="The `app` of the calls to its parts that must get it, such as `shipru: [writer]`.")


class Settings(StrictModel):
    region: Name
    source_dsn_parameter: Name | None = Field(default=None, description="LiteLLM's own database. "
        "Without it and source_dsn, gateway_unit alone names the router.")
    source_dsn: LocalDsn | None = Field(default=None, description="In place of source_dsn_parameter.")
    dsn_parameter: Name = Field(description="The database that holds the table.")
    table: Relation = Field(description="Table this package creates and owns.")
    clear_after_days: PositiveInt | None = Field(
        default=None, description="Delete a call from the router's table this long after its start, once our table holds "
        "it. Unset: never.")

    gateway_unit: str | None = Field(
        default=None, pattern=r"^[\w@.-]+\.service$", description="The systemd unit of agentgateway "
        "with `logging: {format: json}`. Its calls are read from the journal, which this job's account has to be allowed to read.")

    traces: Traces | None = Field(default=None, description="Compare the calls with their stored traces once a day.")

    instructions: Instructions | None = Field(default=None, description="Check that the agents' calls carry the operator's instructions.")

    @property
    def trace_days(self) -> str:
        """The table of the comparison, beside the calls."""
        return f"{self.table.split('.')[0]}.trace_day"

    @model_validator(mode="after")
    def _view_is_not_the_table(self) -> Settings:
        if self.traces and self.trace_days in (f"{self.traces.console_schema}.trace_day", self.table):
            raise PydanticCustomError("trace_day_taken", "trace_day must be neither the calls table nor the console's view")
        return self

    @model_validator(mode="after")
    def _one_source(self) -> Settings:
        if self.source_dsn_parameter and self.source_dsn:
            raise PydanticCustomError("one_source", "set source_dsn_parameter or source_dsn, not both")
        if not self.has_source and not self.gateway_unit:
            raise PydanticCustomError("no_router", "set source_dsn_parameter, source_dsn or gateway_unit")
        if not self.has_source and self.clear_after_days:
            raise PydanticCustomError("nothing_to_clear", "clear_after_days needs source_dsn_parameter or source_dsn")
        return self

    @property
    def has_source(self) -> bool:
        return bool(self.source_dsn_parameter or self.source_dsn)

    @classmethod
    def load(cls, path: Path) -> Settings:
        return cls.model_validate(section(path, "router_calls"))
