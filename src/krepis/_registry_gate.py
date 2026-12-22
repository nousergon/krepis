"""What a model registry must hold before it is published, judged on its own rows.

``Registry`` indexes rows by id: one without an id, or with another row's, is simply not there. A
check that asks the index cannot see it, so this one never does.

The names, rules and wording are those of ``ModelRegistryDocument`` in the open krepis PR 386,
which types every nested field too. Whichever of the two lands second deletes this file and points
``publish_llm_model_registry`` at that class.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Annotated, Dict, List, Literal, Optional, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError
from typing_extensions import LiteralString

Status = Literal["active", "deprecated", "unavailable", "pending"]
Name = Annotated[str, Field(max_length=512, pattern=r"^\S(.*\S)?$")]
Text = Annotated[str, Field(pattern=r"\S")]
_Members = Annotated[List[Name], Field(min_length=1)]
_Groups = Annotated[Dict[Name, _Members], Field(min_length=1)]
SchemaVersion = Annotated[int, Field(ge=1, le=1)]


def refused(rule: str) -> PydanticCustomError:
    """A broken rule in our own words, which ``safe_errors.invalid_fields`` prints as the type."""
    return PydanticCustomError(cast(LiteralString, rule), "{rule}", {"rule": rule})


class Strict(BaseModel):
    """No unknown field, no coercion, no input value in an error."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, hide_input_in_errors=True)


class ModelRow(Strict):
    """One API deployment. The fields typed ``object`` are only known by name here."""

    id: Name
    name: Name
    provider: Name
    route: Literal["egress_proxy", "openrouter", "direct"]
    model: Name
    status: Status
    reachable_from: List[Literal["laptop", "ec2", "lambda", "ci"]] = Field(min_length=1)
    # Never "": the resolver reads that as the SDK's default address, past the egress proxy.
    endpoints: Dict[Literal["openai", "anthropic"], Name] = Field(min_length=1)
    params: Dict[str, object]
    capabilities: Dict[str, object]
    execution_transport: Optional[Literal["api"]] = None
    native_egress: Optional[bool] = None
    chaos_probe: Optional[bool] = None
    group: Optional[Name] = None
    group_role: Optional[Literal["primary", "fallback"]] = None
    excluded_from_group: Optional[Name] = None
    excluded_from_group_reason: Optional[Text] = None
    api_key_env: Optional[Name] = None
    api_base: Optional[Name] = None
    upstream_host: Optional[Name] = None
    openrouter_provider_pinning: object = None
    rpm: object = None
    tpm: object = None
    cost_per_1m_input: object = None
    cost_per_1m_output: object = None
    cost_per_1m_cache_read: object = None
    max_context_tokens: object = None
    max_output_tokens: object = None
    pricing_overrides: object = None
    thinking: object = None
    notes: object = None


class GroupVisibility(Strict):
    public: Name
    private: Name


class NativeRow(Strict):
    id: Name
    name: Name
    provider: Name
    model: Name
    status: Status
    execution_transport: Literal["native"]
    native: Dict[str, object]
    router_qualified: Optional[bool] = None


class NativeRegistryDocument(Strict):
    schema_version: SchemaVersion
    models: List[NativeRow] = Field(min_length=1)
    model_groups: _Groups


class ModelRegistryDocument(Strict):
    """The whole registry file. ``load_agents`` judges the agent rows."""

    schema_version: SchemaVersion
    models: List[ModelRow] = Field(min_length=1)
    model_groups: _Groups
    group_visibility: Dict[Name, GroupVisibility] = Field(default_factory=dict)
    group_disjointness_exemptions: List[Dict[str, object]] = Field(default_factory=list)
    provider_billing: Dict[Name, Dict[str, object]] = Field(default_factory=dict)
    # Required: a private section that is missing may stand under another name.
    native_registry: NativeRegistryDocument
    agent_registry: Dict[str, object]

    @model_validator(mode="after")
    def _references_resolve(self) -> ModelRegistryDocument:
        problems = _membership_problems(self.models, self.model_groups)
        ids = {row.id for row in self.models}
        for index, (group, visibility) in enumerate(self.group_visibility.items()):
            if group not in self.model_groups or not {visibility.public, visibility.private} <= ids:
                problems.append(f"group_visibility <{index}> names an unknown group or model")
        for index, exemption in enumerate(self.group_disjointness_exemptions):
            groups = exemption.get("groups")
            if not isinstance(groups, list) or any(name not in self.model_groups for name in cast("list[object]", groups)):
                problems.append(f"group_disjointness_exemptions.{index} names an unknown group")
        if not set(self.provider_billing) <= {row.provider for row in self.models}:
            problems.append("provider_billing names a provider that no model row has")
        native_ids = [row.id for row in self.native_registry.models]
        native = set(native_ids) | set(self.native_registry.model_groups)
        if _repeated(native_ids):
            problems.append("native_registry declares an id twice")
        if (ids | set(self.model_groups)) & native:
            problems.append("an API and a native name are the same")
        for index, members in enumerate(self.native_registry.model_groups.values()):
            if _repeated(members) or not set(members) <= set(native_ids):
                problems.append(f"native_registry.model_groups <{index}> needs unique members from its own rows")
        if problems:
            raise refused("; ".join(problems))
        return self


def _repeated(values: Iterable[str]) -> list[str]:
    return [value for value, count in Counter(values).items() if count > 1]


def _membership_problems(rows: list[ModelRow], groups: dict[str, list[str]]) -> list[str]:
    """Row declarations and member lists must agree in both directions. Problems name places only:
    ``<n>`` is the nth key of a mapping, counted from 0."""
    by_id = {row.id: row for row in rows}
    listed = {mid for members in groups.values() for mid in members}
    problems = [f"models.{index} repeats an id" for index, row in enumerate(rows) if by_id[row.id] is not row]
    for number, members in enumerate(groups.values()):
        where = f"model_groups <{number}>"
        if _repeated(members):
            problems.append(f"{where} lists a model twice")
        problems += [
            f"{where}.{index} is an unknown model" if mid not in by_id else f"{where}.{index} declares no home group"
            for index, mid in enumerate(members) if mid not in by_id or by_id[mid].group is None
        ]
    for index, row in enumerate(rows):
        if row.group is not None and row.id not in groups.get(row.group, []):
            problems.append(f"models.{index} declares a group that does not list it")
        if (row.group is None) != (row.group_role is None):
            problems.append(f"models.{index} needs both group and group_role, or neither")
        if (row.excluded_from_group is None) != (row.excluded_from_group_reason is None):
            problems.append(f"models.{index} needs both excluded_from_group and its reason, or neither")
        if row.excluded_from_group is not None:
            if row.excluded_from_group not in groups:
                problems.append(f"models.{index} is excluded from an unknown group")
            if row.group is not None or row.id in listed:
                problems.append(f"models.{index} is excluded from its group and also a member")
    return problems
