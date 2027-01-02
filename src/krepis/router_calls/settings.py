"""Typed inputs of the copy."""
from __future__ import annotations

from pathlib import Path

from pydantic import Field, PositiveInt, model_validator
from pydantic_core import PydanticCustomError

from krepis.agent_slot.settings import LocalDsn, StrictModel
from krepis.host_cli import section
from krepis.llm_usage.settings import Name, Relation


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
