"""Read explicit deployment inputs for the two registry validators."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, field_validator

from ._registry_check_inputs import Name, load_input


class ModelInputs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instance: Name
    required_proxy_hosts: set[Name]
    conditional_proxy_hosts: set[Name]
    disjoint_groups: tuple[Name, Name]
    api_only_groups: set[Name]
    minimum_capability_depth: Annotated[int, Field(strict=True, gt=0)]

    @field_validator("disjoint_groups")
    @classmethod
    def distinct_groups(cls, groups: tuple[str, str]) -> tuple[str, str]:
        if groups[0] == groups[1]:
            raise ValueError("disjoint_groups must name two different groups")
        return groups


class CallsiteInputs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    primary_repository: Name
    repository_roots: dict[Name, Name]
    delegated_registries: dict[Name, Name]
    openrouter_exempt_repositories: set[Name]
    grandfathered_ids: dict[Name, dict[Name, Name]]
    extra_providers: set[Name]
    custodial_hosts: set[Name]
    proxy_reachable_hosts: set[Name]
    target_required_hosts: set[Name]
    compelled_enabled: StrictBool


class _InputFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: StrictInt

    @field_validator("schema_version")
    @classmethod
    def validate_version(cls, version: int) -> int:
        if version != 1:
            raise ValueError("expected schema_version 1")
        return version

    model: dict[str, object]
    callsite: dict[str, object]


_Input = TypeVar("_Input", bound=BaseModel)


def read_inputs(
    path: Path, section: Literal["model", "callsite"], schema: type[_Input]
) -> _Input:
    """Parse the applicable section of the versioned consumer input file."""
    def validate(value: object) -> _Input:
        inputs = _InputFile.model_validate(value)
        return schema.model_validate(getattr(inputs, section))

    return load_input(path, validate)
