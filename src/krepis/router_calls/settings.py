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
    source_dsn_parameter: Name | None = Field(default=None, description="The router's own database.")
    source_dsn: LocalDsn | None = Field(default=None, description="In place of source_dsn_parameter.")
    dsn_parameter: Name = Field(description="The database that holds the table.")
    table: Relation = Field(description="Table this package creates and owns.")
    clear_after_days: PositiveInt | None = Field(
        default=None, description="Delete a call from the router's table this long after its start, once our table holds "
        "it. Unset: never.")

    @model_validator(mode="after")
    def _one_source(self) -> Settings:
        if (self.source_dsn_parameter is None) == (self.source_dsn is None):
            raise PydanticCustomError("one_source", "set source_dsn_parameter or source_dsn")
        return self

    @classmethod
    def load(cls, path: Path) -> Settings:
        return cls.model_validate(section(path, "router_calls"))
