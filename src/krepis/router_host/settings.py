"""Typed inputs for rendering and running the LiteLLM router host."""
from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Annotated

import yaml
from pydantic import (
    Field,
    IPvAnyAddress,
    PositiveInt,
    StringConstraints,
    field_validator,
    model_validator,
)

from krepis.agent_slot.settings import DeploySettings, StrictModel, UnitPath

#: An SSM parameter NAME. The value is resolved at start and never stored.
ParameterName = Annotated[str, StringConstraints(pattern=r"^/[A-Za-z0-9_.\-/]+$")]
AwsName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_./-]*$")]
EnvName = Annotated[str, StringConstraints(pattern=r"^[A-Z_][A-Z0-9_]{0,127}$")]
#: Names serve sets itself; a static entry must not shadow them.
RESERVED_ENV = frozenset({"HOME", "PATH", "AWS_DEFAULT_REGION", "LITELLM_MASTER_KEY", "DATABASE_URL"})


class Secrets(StrictModel):
    master_key: ParameterName = Field(description="SSM name of LITELLM_MASTER_KEY.")
    database_url: ParameterName | None = Field(
        default=None, description="SSM name of the virtual-key store DSN; unset runs keyless."
    )


class Inputs(StrictModel):
    """Files of the installed release that the proxy config is generated from."""

    registry: UnitPath
    provider_rpm: UnitPath
    proxy_settings: UnitPath


class Listen(StrictModel):
    host: IPvAnyAddress
    port: Annotated[int, Field(strict=True, ge=1, le=65535)]


class Router(StrictModel):
    user: Annotated[str, StringConstraints(pattern=r"^[a-z_][a-z0-9_-]{0,31}$")]
    path: tuple[UnitPath, ...] = Field(min_length=1, description="PATH after the release's own bin.")
    venv: UnitPath = Field(description="The active release's environment, which holds krepis and litellm.")
    config_dir: UnitPath = Field(description="Durable directory for the generated proxy config.")
    region: Annotated[str, StringConstraints(pattern=r"^[a-z0-9-]+$")]
    listen: Listen
    secrets: Secrets
    inputs: Inputs
    environment: dict[EnvName, str] = Field(default_factory=dict, description="Static env for litellm.")

    @field_validator("environment")
    @classmethod
    def _no_reserved(cls, value: dict[str, str]) -> dict[str, str]:
        shadowed = sorted(RESERVED_ENV & value.keys())
        if shadowed:
            raise ValueError(f"environment may not set {', '.join(shadowed)}; serve sets them")
        return value

    @property
    def python(self) -> str:
        return str(PurePosixPath(self.venv) / "bin" / "python")

    def input_environment(self) -> dict[str, str]:
        """What the existing generator, checker and reconcile read."""
        return {
            "LLM_MODEL_REGISTRY_PATH": self.inputs.registry,
            "LITELLM_PROVIDER_RPM_PATH": self.inputs.provider_rpm,
            "LITELLM_PROXY_SETTINGS_PATH": self.inputs.proxy_settings,
            "CONFIG_DIR": self.config_dir,
        }


class RestartMetric(StrictModel):
    aws: UnitPath
    namespace: AwsName
    name: AwsName
    dimensions: dict[AwsName, AwsName] = Field(default_factory=dict)

    @field_validator("dimensions")
    @classmethod
    def _no_result(cls, value: dict[str, str]) -> dict[str, str]:
        if "Result" in value:
            raise ValueError("the unit sets the Result dimension itself")
        return value


class Systemd(StrictModel):
    config_path: UnitPath = Field(description="Where this file is installed on the host.")
    start_limit_interval_s: PositiveInt = 300
    start_limit_burst: PositiveInt = 5
    restart_s: PositiveInt = 10
    timeout_start_s: PositiveInt = Field(
        default=600, description="Until litellm listens. Covers a first start, which generates the Prisma client."
    )
    timeout_stop_s: PositiveInt = Field(default=300, description="How long a stop may drain before litellm is killed.")
    reconcile_minutes: Annotated[int, Field(strict=True, ge=1, le=59)] = 10
    reconcile_dead_man_minutes: PositiveInt = 30
    reconcile_timeout_s: PositiveInt = Field(default=120, description="For its own checks, beyond a full restart.")
    restart_metric: RestartMetric | None = None

    @model_validator(mode="after")
    def _dead_man_outlasts_a_run(self) -> Systemd:
        if self.reconcile_dead_man_minutes * 60 <= self.reconcile_minutes * 60 + self.reconcile_run_s:
            raise ValueError("reconcile_dead_man_minutes must outlast one interval plus one full run")
        return self

    @property
    def reconcile_run_s(self) -> int:
        """The longest run: a full stop and start of the proxy, plus the checks around it."""
        return self.timeout_stop_s + self.timeout_start_s + self.reconcile_timeout_s


class Deployment(StrictModel):
    deploy: DeploySettings
    router: Router
    systemd: Systemd

    @classmethod
    def load(cls, path: Path) -> Deployment:
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
