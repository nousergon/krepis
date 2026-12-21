"""Read explicit deployment inputs for the two registry validators."""

from __future__ import annotations

from collections.abc import Hashable
from pathlib import Path
from typing import Annotated, Literal, TypeVar, cast

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    PositiveInt,
    StringConstraints,
    field_validator,
)
from yaml.nodes import MappingNode

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class RegistryLoader(yaml.SafeLoader):
    """Reject duplicate keys before a validation rule can miss an overwritten value."""

    def construct_mapping(
        self, node: MappingNode, deep: bool = False
    ) -> dict[Hashable, object]:
        mapping = cast("dict[Hashable, object]", super().construct_mapping(node, deep))
        if len(mapping) != len(node.value):
            raise ValueError(f"duplicate registry mapping key near {node.start_mark}")
        return mapping


def read_document(path: Path, *, content: bytes | None = None) -> dict[str, object]:
    """Read a required UTF-8 mapping, with the source in any error."""
    try:
        text = (
            path.read_text(encoding="utf-8")
            if content is None
            else content.decode("utf-8")
        )
        value: object = yaml.load(text, Loader=RegistryLoader)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"could not read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return cast("dict[str, object]", value)


class ModelInputs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instance: Name
    required_proxy_hosts: set[Name]
    conditional_proxy_hosts: set[Name]
    disjoint_groups: tuple[Name, Name]
    api_only_groups: set[Name]
    minimum_capability_depth: PositiveInt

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
    compelled_enabled: bool


class _InputFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    model: dict[str, object]
    callsite: dict[str, object]


_Input = TypeVar("_Input", bound=BaseModel)


def read_inputs(
    path: Path, section: Literal["model", "callsite"], schema: type[_Input]
) -> _Input:
    """Parse the applicable section of the versioned consumer input file."""
    try:
        inputs = _InputFile.model_validate(read_document(path))
        return schema.model_validate(getattr(inputs, section))
    except ValueError as exc:
        raise ValueError(f"{path}: invalid {section} validator inputs: {exc}") from exc
