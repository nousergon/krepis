"""Typed inputs for rendering and running an agent-slot deployment."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, ConfigDict, Field, IPvAnyNetwork, PositiveInt, StringConstraints, model_validator

from .context import Layout

TimerMinutes = Annotated[int, Field(strict=True, ge=1, le=59)]
UnitPath = Annotated[str, StringConstraints(pattern=r"^/[a-zA-Z0-9_./-]+$")]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class SlotSettings(StrictModel):
    repo: str
    ref: str
    bucket: str
    check_prefix: str
    region: str
    podman: str
    state_root: UnitPath
    slot_secrets: str
    slot_cadence: TimerMinutes
    mount: str
    umount: str
    notices: tuple[str, ...] = ()
    command_prefixes: tuple[str, ...] = ()
    command_replies: tuple[str, ...] = ()
    metrics_dsn_parameter: Annotated[str, StringConstraints(pattern=r"^/?[A-Za-z0-9_./-]+$")]


class Settings(SlotSettings):
    layout: Layout

    @classmethod
    def load(cls, path: Path) -> tuple[Settings, dict[str, LiveSettings]]:
        deployment = Deployment.load(path)
        settings = cls.model_validate({**deployment.slot.model_dump(), "layout": deployment.layout})
        return settings, deployment.live

    def image_repository(self, agent: str) -> str:
        return f"localhost/{self.layout.image_prefix}{agent}"

    def check_path(self, check_id: str) -> str:
        return f"{self.check_prefix.rstrip('/')}/{check_id}"


class HealthPublishSettings(StrictModel):
    check_id: str
    label: Annotated[str, StringConstraints(pattern=r"^[^\x00-\x1f\x7f]+$")]
    cadence_minutes: PositiveInt
    stale_after_s: PositiveInt
    record_key: str
    details_key: str
    metrics_outbox: str
    run_id_prefix: str = Field(min_length=1, description="Prefix immediately before the UTC date in the daily run ID.")
    run_key: str = Field(min_length=1, description="Value for both the run key and kind.")
    run_name: str = Field(min_length=1)
    run_source: str = Field(min_length=1)


class LiveSettings(StrictModel):
    unit: str
    bundle_unit: str
    quadlet_path: str
    generator: str
    activation_config: str
    state: str
    root: UnitPath
    credential_dir: str
    python: UnitPath
    image_uid: int
    account: str
    container_name: str
    config_target: str
    description: str
    committed_hold: str
    installed_hold: str
    install_lock: str
    cadence: PositiveInt
    health_fresh_seconds: PositiveInt
    state_tables: tuple[str, ...] = ()
    health_path: str | None = None

    health_publish: HealthPublishSettings | None = None


class Release(StrictModel):
    version: Annotated[str, StringConstraints(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+(\.post[0-9]+)?$")]
    lock_sha256: Sha256


class DeploySettings(StrictModel):
    release: Release = Field(description="MG-3b uses this to install the pinned host release.")


class ImagePin(StrictModel):
    ref: Annotated[str, StringConstraints(pattern=r"^[^\s@]+$")]
    digest: Annotated[str, StringConstraints(pattern=r"^sha256:[a-f0-9]{64}$")]


class SystemdSettings(StrictModel):
    agent: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]{0,30}$")]
    config_path: UnitPath
    home: UnitPath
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
    deploy: DeploySettings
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
