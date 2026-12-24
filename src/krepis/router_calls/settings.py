"""Typed inputs of the copy."""
from __future__ import annotations

from pathlib import Path

from pydantic import Field

from krepis.agent_slot.settings import StrictModel
from krepis.host_cli import section
from krepis.llm_usage.settings import Name, Relation


class Settings(StrictModel):
    region: Name
    source_dsn_parameter: Name = Field(description="The router's own database.")
    dsn_parameter: Name = Field(description="The database that holds the table.")
    table: Relation = Field(description="Table this package creates and owns.")

    @classmethod
    def load(cls, path: Path) -> Settings:
        return cls.model_validate(section(path, "router_calls"))
