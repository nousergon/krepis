"""The whole agent-slot deployment file: the runtime sections, the units to render, and the
`deploy` section that `nousergon_lib.host_deploy` reads (from the agent-slot-host extra)."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated

import yaml
from nousergon_lib.host_deploy import Deploy
from pydantic import (
    Field,
    IPvAnyNetwork,
    PositiveInt,
    StringConstraints,
    model_validator,
)

from .context import Layout
from .settings import LiveSettings, SlotSettings, StrictModel, UnitPath


class ImagePin(StrictModel):
    ref: Annotated[str, StringConstraints(pattern=r"^[^\s@]+$")]
    digest: Annotated[str, StringConstraints(pattern=r"^sha256:[a-f0-9]{64}$")]


class SystemdSettings(StrictModel):
    agent: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]{0,30}$")]
    path: tuple[UnitPath, ...] = Field(min_length=1)
    failure_registry: UnitPath
    slot_failure_writer: UnitPath
    health_failure_writer: UnitPath
    ip_address_deny: tuple[IPvAnyNetwork, ...] = ()
    timer_offset_minutes: Annotated[int, Field(strict=True, ge=0, le=4)]
    slot_dead_man_minutes: PositiveInt


class Deployment(StrictModel):
    layout: Layout
    slot: SlotSettings
    live: dict[str, LiveSettings]
    deploy: Deploy
    image: ImagePin = Field(description="MG-3b uses this to select the pinned deployment image.")
    systemd: SystemdSettings

    @model_validator(mode="after")
    def check_systemd_inputs(self) -> Deployment:
        agent = self.live.get(self.systemd.agent)
        if agent is None or agent.health_publish is None or not agent.health_path:
            raise ValueError("systemd.agent requires live heartbeat and publication settings")
        return self

    @classmethod
    def load(cls, path: Path) -> Deployment:
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
