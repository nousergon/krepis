"""Typed inputs for rendering and running an agent-slot deployment."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, StringConstraints

from krepis.strict_config import yaml_document

from .context import Layout

TimerMinutes = Annotated[int, Field(strict=True, ge=1, le=59)]
UnitPath = Annotated[str, StringConstraints(pattern=r"^/[a-zA-Z0-9_./-]+$")]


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
        """The sections the slot, swap and health commands run on. The whole file, `deploy` and
        `systemd` included, is validated by `config check` before a release is activated."""
        runtime = Runtime.model_validate(yaml_document(path.read_text(encoding="utf-8")))
        return cls.model_validate({**runtime.slot.model_dump(), "layout": runtime.layout}), runtime.live

    def image_repository(self, agent: str) -> str:
        return f"localhost/{self.layout.image_prefix}{agent}"

    def check_path(self, check_id: str) -> str:
        return f"{self.check_prefix.rstrip('/')}/{check_id}"


class HealthPublishSettings(StrictModel):
    check_id: str
    # Written into Description=, where % is a specifier and a quote or backslash is an escape.
    label: Annotated[str, StringConstraints(pattern=r"^[^\x00-\x1f\x7f%\"'\\]+$")]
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


class Runtime(BaseModel):
    """The runtime sections of a deployment file; the others belong to `deployment.Deployment`."""

    model_config = ConfigDict(extra="ignore", frozen=True, hide_input_in_errors=True)

    layout: Layout
    slot: SlotSettings
    live: dict[str, LiveSettings]
