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
    model_config = ConfigDict(extra="forbid", frozen=True)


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


# Relative, and no segment starts with a dot, so it cannot leave the checkout.
RelativePath = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-][A-Za-z0-9_.-]*(/[A-Za-z0-9_-][A-Za-z0-9_.-]*)*$")]


class Release(StrictModel):
    version: Annotated[str, StringConstraints(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+(\.post[0-9]+)?$")]
    lock_sha256: Sha256
    staged: bool = Field(
        default=False,
        description="Render and qualify the release without linking its units: another deployer still owns them.",
    )


class Source(StrictModel):
    url: Annotated[str, StringConstraints(pattern=r"^https://[a-z0-9.-]+/[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*\.git$")] = Field(
        description="The configuration repository's HTTPS clone URL: https://<host>/<owner>/<name>.git.",
    )
    checkout: UnitPath
    config: RelativePath = Field(description="This file, relative to the checkout.")
    lock: RelativePath = Field(description="The hash lock deploy.release.lock_sha256 pins, relative to the checkout.")
    branch: str = "main"


class DeploySettings(StrictModel):
    release: Release
    root: UnitPath = Field(description="Releases, virtualenvs and the current/previous links live here.")
    python: UnitPath = Field(description="The interpreter that creates each release's virtualenv.")
    source: Source
    credentials_ssm_prefix: Annotated[str, StringConstraints(pattern=r"^/[A-Za-z0-9_./-]*/$")] = Field(
        description="SSM parameter-name prefix of the GitHub App that fetches the source repository.",
    )
    metric_namespace: str
    health_seconds: PositiveInt

    def current(self, *parts: str) -> str:
        """A path inside the active release, as the rendered units name it."""
        return "/".join((self.root.rstrip("/"), "current", *parts))

    @property
    def owner_and_name(self) -> tuple[str, str]:
        owner, name = self.source.url.removesuffix(".git").split("/")[-2:]
        return owner, name

    @property
    def config_name(self) -> str:
        return self.source.config.rsplit("/", 1)[-1]


class ImagePin(StrictModel):
    ref: Annotated[str, StringConstraints(pattern=r"^[^\s@]+$")]
    digest: Annotated[str, StringConstraints(pattern=r"^sha256:[a-f0-9]{64}$")]


class SystemdSettings(StrictModel):
    agent: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]{0,30}$")]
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
    image: ImagePin = Field(description="The pinned deployment image, used from the image cutover.")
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
