"""Validate a model registry's routing, prices and fallback chains.

:class:`krepis.model_registry.ModelRegistryDocument` already refuses a wrong
shape, a broken reference and a membership that disagrees. This check adds the
rules that need more than the file: the call sites that depend on each group,
the active listeners, the egress proxy's hosts and today's date. Every model
row, group and policy name is an owed item.

``--inputs`` is the operator's policy, a :class:`ModelInputs` document.
``--ports`` is a mapping whose ``services`` list gives each listener's
``status`` and ``port``; its other fields belong to that file's own validator.
``--api-output`` writes the registry without its native and agent sections, on
a pass only. Exit status follows :mod:`krepis._registry_check`.
"""

from __future__ import annotations

import argparse
from collections.abc import Collection
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, List, Optional, cast, get_args
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ._registry_check import InputError, Ledger, load, run_check
from .cache_minimums import cache_minimum
from .callsite_registry import CallsiteRegistryDocument
from .llm_config import PROVIDER_REGISTRY  # pyright: ignore[reportUnknownVariableType]  # Only its provider keys are used.
from .model_registry import (
    ROUTABLE_CAPABILITIES, ExecContext, ModelRegistryDocument, ModelRow, Name, SchemaVersion,
    Strict, api_key_env,
)

_CONSUMER_FLAG = {
    "tool_choice": "requires_forced_tool_call",
    "streaming": "requires_streaming",
    "batches": "requires_batches",
}


class ModelInputs(Strict):
    """What the operator's deployment adds to the registry."""

    schema_version: SchemaVersion
    #: Hosts the egress proxy always serves, and those it serves only sometimes.
    required_proxy_hosts: Annotated[List[Name], Field(min_length=1)]
    conditional_proxy_hosts: List[Name]
    #: Two groups that must not share a model: one grades the other's output.
    disjoint_groups: Annotated[List[Name], Field(min_length=2, max_length=2)]
    #: How many members must serve a capability that a call site requires.
    minimum_capability_depth: Annotated[int, Field(gt=0)]

    @model_validator(mode="after")
    def _names_are_distinct(self) -> ModelInputs:
        if self.disjoint_groups[0] == self.disjoint_groups[1]:
            raise ValueError("disjoint_groups must name two different groups")
        if set(self.required_proxy_hosts) & set(self.conditional_proxy_hosts):
            raise ValueError("a proxy host is either required or conditional")
        return self


class _Service(BaseModel):
    model_config = ConfigDict(strict=True)
    status: Name
    port: Annotated[int, Field(ge=1, le=65535)]


class _Ports(BaseModel):
    model_config = ConfigDict(strict=True)
    services: Annotated[List[_Service], Field(min_length=1)]


def _check_row(ledger: Ledger, row: ModelRow, ports: Collection[int]) -> None:
    def expect(agrees: bool, finding: str) -> None:
        _ = ledger.expect(f"model {row.id}", agrees, f"model {row.id!r}: {finding}")

    caps, active = row.capabilities, row.status == "active"
    caching = caps.prompt_caching or caps.automatic_prefix_caching
    minimum, source = caps.cache_min_tokens, caps.cache_min_tokens_source

    if row.route == "egress_proxy":
        expect(row.api_base is not None and row.upstream_host is not None,
               "route egress_proxy needs api_base and upstream_host")
    if row.provider not in PROVIDER_REGISTRY:
        expected = api_key_env({"route": row.route, "provider": row.provider})
        expect(row.api_key_env == expected, f"api_key_env must be {expected}, the variable its route reads")
    expect(None in (row.api_base, row.endpoints.openai) or row.api_base == row.endpoints.openai,
           "api_base and endpoints.openai state the same fact and differ")
    expect(not (caps.prompt_caching and caps.automatic_prefix_caching),
           "prompt_caching and automatic_prefix_caching are exclusive: one needs client markers, one forbids them")
    expect(row.cost_per_1m_cache_read is None or caching,
           "a cache-read price with no caching mechanism is priced at the uncached rate")
    expect(not caps.prompt_caching or minimum is not None,
           "prompt_caching needs cache_min_tokens: below it a marker caches nothing")
    if caps.automatic_prefix_caching:
        expect(source is not None or minimum is not None,
               "cache_min_tokens is null with no source; declare cache_min_tokens_source: unmeasured")
        expect(source is None or (source == "unmeasured") == (minimum is None),
               f"cache_min_tokens_source {source} contradicts cache_min_tokens {minimum}")
    published = cache_minimum(row.model)
    expect(published in (None, minimum),
           f"cache_min_tokens is {minimum}, krepis.cache_minimums publishes {published}")
    expect(row.max_output_tokens is None or row.params.max_tokens <= row.max_output_tokens,
           "params.max_tokens exceeds max_output_tokens, so the provider refuses the call")
    if active:
        absent = [name for name in (
            "cost_per_1m_input", "cost_per_1m_output", "max_context_tokens", "max_output_tokens", "thinking",
        ) if getattr(row, name) is None]
        absent += [f"capabilities.{name}" for name in ("cache_min_tokens", "cache_ttl_seconds")
                   if name not in caps.model_fields_set]
        expect(not absent, f"active without {', '.join(absent)}; a cache field may be null, thinking may be unknown")
        if "ec2" in row.reachable_from:
            for url in filter(None, (row.endpoints.openai, row.endpoints.anthropic)):
                endpoint = urlsplit(url)
                if endpoint.hostname in ("localhost", "127.0.0.1", "::1"):
                    port = endpoint.port or (443 if endpoint.scheme == "https" else 80)
                    expect(port in ports, f"no active listener is registered on its endpoint port {port}")


def _check_diversity(ledger: Ledger, group: str, where: str, members: List[ModelRow]) -> None:
    """A chain on one provider is no redundancy when that provider fails."""
    active = {row.provider for row in members if row.status == "active"}
    declared = {row.provider for row in members if row.status != "deprecated"}
    if not active:
        ledger.notes.append(f"group {group!r} has no active member {where}: the router is the only path")
        return
    parked = len(active) == 1 and len(declared) > 1
    if parked:
        ledger.notes.append(
            f"group {group!r} has one active provider {where}, {sorted(active)}; its redundancy is parked "
            "on members that are not active")
    _ = ledger.expect(f"group {group}", len(active) > 1 or parked,
                      f"group {group!r} spans only one provider {where}: {sorted(active)}")


def _check_group(
    ledger: Ledger, group: str, members: List[ModelRow], inputs: ModelInputs, required: Collection[str],
    routable: Collection[str],
) -> None:
    def expect(agrees: bool, finding: str) -> None:
        _ = ledger.expect(f"group {group}", agrees, f"group {group!r}: {finding}")

    primaries = [row.id for row in members if row.group == group and row.group_role == "primary"]
    expect(not primaries or primaries[0] == members[0].id,
           f"model_groups routes to {members[0].id!r} first but {primaries} claim group_role primary")
    dead = [row.id for row in members if row.status == "deprecated"]
    expect(not dead, f"lists deprecated {dead}; remove a model from its group when it is deprecated")
    expect(len({bool(row.chaos_probe) for row in members}) == 1,
           "mixes chaos_probe members, which always fail, with members that serve")

    candidates = [row for row in members if row.status == "active" and not row.native_egress]
    conditional = [row for row in candidates if row.upstream_host in inputs.conditional_proxy_hosts]
    unknown = [row for row in candidates if row.route == "egress_proxy" and row.upstream_host not in (
        *inputs.required_proxy_hosts, *inputs.conditional_proxy_hosts)]
    expect(not unknown, f"{[row.id for row in unknown]} name upstream hosts the egress proxy refuses")
    candidates = [row for row in candidates if row not in unknown]
    servable = [row for row in candidates if row not in conditional]
    expect(bool(servable), "no member is servable without a conditional proxy route")
    expect(len(candidates) < 2 or servable != candidates[:1],
           "every fallback depends on a conditional proxy route")

    _check_diversity(ledger, group, "overall", members)
    for context in cast("tuple[ExecContext, ...]", get_args(ExecContext)):
        _check_diversity(
            ledger, group, f"from {context}", [row for row in members if context in row.reachable_from])

    for capability in required:
        capable = [row for row in servable if getattr(row.capabilities, capability)]
        if capability not in routable:
            ledger.notes.append(
                f"group {group!r}: a call site requires {capability}, which no group can route; it is "
                "refused when it resolves")
            continue
        expect(len(capable) >= inputs.minimum_capability_depth,
               f"a call site requires {capability}, and only {[row.id for row in capable]} serve it")
        if len({row.provider for row in capable}) == 1:
            ledger.notes.append(f"group {group!r} serves every {capability} request from one provider")


def _check_disjoint(ledger: Ledger, registry: ModelRegistryDocument, pair: List[str]) -> None:
    """No model may grade its own output, under any row id."""
    item = " / ".join(pair)
    ledger.owe(item)
    by_id = {row.id: row for row in registry.models}
    first, second = ([by_id[mid] for mid in registry.model_groups[group]] for group in pair)
    today = datetime.now(timezone.utc).date()
    exempt = {
        (entry.provider, entry.model): entry.expires
        for entry in registry.group_disjointness_exemptions if set(entry.groups) == set(pair)
    }
    shared = {row.id for row in first} & {row.id for row in second}
    _ = ledger.expect(item, not shared, f"{item}: both list {sorted(shared)}")
    routes = {(row.provider, row.model) for row in first} & {(row.provider, row.model) for row in second}
    for route in sorted(routes):
        expires = exempt.pop(route, None)
        _ = ledger.expect(item, expires is not None and today <= expires, (
            f"{item}: both reach {'/'.join(route)}, so a model grades its own output; "
            + ("its exemption expired" if expires else "separate the groups or add a dated exemption")))
    _ = ledger.expect(item, not exempt, f"{item}: exemptions no longer needed: {sorted(exempt)}")
    names = [{row.model.rsplit("/", 1)[-1].lower() for row in rows} for rows in (first, second)]
    alike = names[0] & names[1] - {model.rsplit("/", 1)[-1].lower() for _, model in routes}
    if alike:
        ledger.notes.append(f"{item}: possibly the same model through different providers: {sorted(alike)}")


def check(ledger: Ledger, registry_path: Path, inputs_path: Path, callsites_path: Path, ports_path: Path) -> None:
    registry = load(registry_path, ModelRegistryDocument.model_validate)
    inputs = load(inputs_path, ModelInputs.model_validate)
    callsites = load(callsites_path, CallsiteRegistryDocument.model_validate).callsites
    services = load(ports_path, _Ports.model_validate).services
    groups, by_id = registry.model_groups, {row.id: row for row in registry.models}
    unknown = sorted(set(inputs.disjoint_groups) - set(groups))
    if unknown:
        raise InputError(inputs_path, f"names groups the registry does not declare: {unknown}")
    ports = {service.port for service in services if service.status == "active"}

    for row in registry.models:
        ledger.owe(f"model {row.id}")
        _check_row(ledger, row, ports)
        if row.route == "egress_proxy" and row.status == "active" and row.group is None and (
                row.upstream_host not in (*inputs.required_proxy_hosts, *inputs.conditional_proxy_hosts)):
            ledger.notes.append(f"model {row.id!r}: the egress proxy refuses its upstream host; calls by name fail")

    required: dict[str, set[str]] = {group: set() for group in groups}
    for site in callsites:
        if site.status == "retired" or site.model_group == "none":
            continue
        item = f"callsite {site.id}"
        ledger.owe(item)
        if ledger.expect(item, site.model_group in groups, f"{item}: unknown model group {site.model_group!r}"):
            required[site.model_group] |= {
                capability for capability in ROUTABLE_CAPABILITIES if getattr(site, _CONSUMER_FLAG[capability])}
    routable = {
        capability for capability in ROUTABLE_CAPABILITIES for row in registry.models
        if row.group is not None and row.status == "active" and getattr(row.capabilities, capability)}
    for group, members in groups.items():
        ledger.owe(f"group {group}")
        _check_group(
            ledger, group, [by_id[mid] for mid in members], inputs, sorted(required[group]), routable)
    _check_disjoint(ledger, registry, inputs.disjoint_groups)

    if registry.native_registry is not None:
        status = {row.id: row.status for row in registry.native_registry.models}
        for group, members in registry.native_registry.model_groups.items():
            ledger.owe(f"group {group}")
            dead = [mid for mid in members if status[mid] == "deprecated"]
            _ = ledger.expect(f"group {group}", not dead, f"native group {group!r} lists deprecated {dead}")
    if registry.agent_registry is not None:
        active = {row.id for row in registry.agent_registry.agents if row.status == "active"}
        for group, members in registry.agent_registry.agent_groups.items():
            ledger.owe(f"group {group}")
            _ = ledger.expect(f"group {group}", not active.isdisjoint(members), f"agent group {group!r} has no active member")


def write_api_registry(source: Path, destination: Path) -> None:
    """Write the registry an API-only reader gets: no native or agent section."""
    def raw(value: object) -> dict[str, object]:
        _ = ModelRegistryDocument.model_validate(value)
        return cast("dict[str, object]", value)

    sections = {
        key: value for key, value in load(source, raw).items()
        if key not in ("native_registry", "agent_registry")
    }
    text = yaml.safe_dump(sections, sort_keys=False, allow_unicode=True)
    try:
        _ = destination.write_text(text, encoding="utf-8")
    except OSError as exc:
        raise InputError(destination, exc.strerror or type(exc).__name__) from exc


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a model registry.")
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--callsites", type=Path, required=True)
    parser.add_argument("--ports", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--api-output", type=Path)
    args = parser.parse_args(argv)
    registry, output = cast(Path, args.registry), cast("Optional[Path]", args.api_output)
    return run_check(
        "registry entries",
        lambda ledger: check(
            ledger, registry, cast(Path, args.inputs), cast(Path, args.callsites), cast(Path, args.ports)),
        (lambda: write_api_registry(registry, output)) if output is not None else None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
