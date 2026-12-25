"""The whole agent-slot deployment file: the runtime sections, the units to render, and the
`deploy` section that `nousergon_lib.host_deploy` reads (from the agent-slot-host extra)."""
from __future__ import annotations

import re
from pathlib import Path, PurePosixPath
from typing import Annotated, cast

from nousergon_lib.host_deploy import Deploy
import yaml
from pydantic import (
    Field,
    PositiveInt,
    model_validator,
)

from krepis.strict_config import json_document, yaml_document
from krepis.unit_memory import Memory

from .context import Layout, mapping, text
from .secret_files import LEAD_ROOT
from .settings import ImagePin, LiveSettings, SlotSettings, StrictModel, UnitPath

UNIT_NAME = re.compile(r"[a-z][a-z0-9-]{0,30}")


class SystemdSettings(StrictModel):
    path: tuple[UnitPath, ...] = Field(min_length=1)
    failure_registry: UnitPath
    guard_allow_tcp_ports: tuple[Annotated[int, Field(strict=True, ge=1, le=65535)], ...] = Field(
        default=(), description="TCP ports of the host's own services that containers on the bridge may reach "
        "(network.ruleset), such as a model router reached by a name that resolves to a host address.")
    timer_offset_minutes: Annotated[int, Field(strict=True, ge=0, le=4)]
    slot_dead_man_minutes: PositiveInt
    slot_memory: Memory = Field(description="The slot service, its benched container included (Delegate=yes).")
    swap_memory: Memory
    health_memory: Memory
    deploy_memory: Memory


class Deployment(StrictModel):
    layout: Layout
    slot: SlotSettings
    live: dict[str, LiveSettings]
    deploy: Deploy
    image: ImagePin = Field(description="The signed image the slot benches and the swap promotes.")
    systemd: SystemdSettings

    @model_validator(mode="after")
    def check_systemd_inputs(self) -> Deployment:
        """Every live agent gets its own health units, and all share one swap template whose state folder is
        `<one folder>/<agent>`, so each needs its heartbeat and publication settings and a root named for it."""
        if not self.live:
            raise ValueError("live must name at least one agent")
        if not all(UNIT_NAME.fullmatch(name) for name in self.live):
            raise ValueError("live agent names must be systemd unit names")
        if any(agent.health_publish is None or not agent.health_path for agent in self.live.values()):
            raise ValueError("every live agent requires heartbeat and publication settings")
        roots = {name: PurePosixPath(agent.root) for name, agent in self.live.items()}
        if any(root.name != name for name, root in roots.items()) or len({root.parent for root in roots.values()}) != 1:
            raise ValueError("every live agent's root must be <one folder>/<its name>")
        # Lead credentials live on ramfs folders under one fixed root. A live container binds its folders
        # recursively, so a live path inside that root, or around it, would carry a mounted lead ramfs into the
        # live container. Every absolute path any live agent's settings name is checked, not a chosen few.
        if any(PurePosixPath(path).is_relative_to(LEAD_ROOT) or PurePosixPath(LEAD_ROOT).is_relative_to(path)
               for agent in self.live.values() for path in _absolute_paths(agent.model_dump())):
            raise ValueError(f"no live agent path may overlap the lead credential root {LEAD_ROOT}")
        return self

    @classmethod
    def load(cls, path: Path) -> Deployment:
        return cls.model_validate(yaml_document(path.read_text(encoding="utf-8")))


def _absolute_paths(value: object) -> list[str]:
    """Every string in a settings dump that names an absolute host path, at any depth."""
    if isinstance(value, str):
        return [value] if value.startswith("/") else []
    if isinstance(value, dict):
        return [path for item in cast(dict[object, object], value).values() for path in _absolute_paths(item)]
    if isinstance(value, (list, tuple)):
        return [path for item in cast(list[object], value) for path in _absolute_paths(item)]
    return []


def agent_config_refusals(config: Path, deployment: Deployment) -> list[str]:
    """Where an agent's own config, beside `config` in the same release, names a state or heartbeat file other than
    the one its `live` block backs up and watches. Two homes for one path drift apart silently: a backup or a
    health check then reads a file nobody writes, and still reports a sound result."""
    folder = PurePosixPath(deployment.deploy.source.config).parent

    def local(relative: str) -> Path:
        return config.parent / PurePosixPath(relative).relative_to(folder)

    refusals: list[str] = []
    for name, agent in sorted(deployment.live.items()):
        try:
            manifest = mapping(yaml_document(local(deployment.layout.manifest(name)).read_text(encoding="utf-8")),
                               "agent.yaml")
            own = mapping(json_document(local(text(mapping(manifest.get("slot"), "slot"), "config", "slot"))
                                        .read_text(encoding="utf-8")), "agent config")
        except (OSError, ValueError, yaml.YAMLError) as error:
            refusals.append(f"{name}: its agent config could not be read ({type(error).__name__})")
            continue
        for key, expected in (("state_path", agent.state), ("health_path", agent.health_path)):
            if own.get(key) != expected:
                refusals.append(f"{name}: {key} in its agent config differs from live.{name}")
    return refusals
