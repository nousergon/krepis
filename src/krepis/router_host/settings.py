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
)

from krepis.agent_slot.settings import DeploySettings, StrictModel, UnitPath

#: An SSM parameter NAME. The value is resolved at start and never stored.
ParameterName = Annotated[str, StringConstraints(pattern=r"^/[A-Za-z0-9_.\-/]+$")]
EnvName = Annotated[str, StringConstraints(pattern=r"^[A-Z_][A-Z0-9_]{0,127}$")]
#: Names serve sets itself; a static entry must not shadow them.
RESERVED_ENV = frozenset({"HOME", "PATH", "AWS_DEFAULT_REGION", "LITELLM_MASTER_KEY", "DATABASE_URL"})


class Secrets(StrictModel):
    master_key: ParameterName = Field(description="SSM name of LITELLM_MASTER_KEY.")
    database_url: ParameterName | None = Field(
        default=None, description="SSM name of the virtual-key store DSN; unset runs keyless."
    )


class Inputs(StrictModel):
    checkout: UnitPath = Field(description="Git checkout that holds the model registry.")
    branch: str = "main"
    registry: str = Field(description="Registry path inside the checkout.")
    provider_rpm: UnitPath
    proxy_settings: UnitPath

    @field_validator("registry")
    @classmethod
    def _inside_checkout(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("registry must be a relative path inside the checkout")
        return value

    @property
    def registry_path(self) -> str:
        return str(PurePosixPath(self.checkout) / self.registry)


class Listen(StrictModel):
    host: IPvAnyAddress
    port: Annotated[int, Field(strict=True, ge=1, le=65535)]


class Router(StrictModel):
    user: str
    path: tuple[UnitPath, ...] = Field(min_length=1)
    venv: UnitPath
    litellm_bin: UnitPath
    config_dir: UnitPath = Field(description="Durable directory for the generated proxy config.")
    region: str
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
            "LLM_MODEL_REGISTRY_PATH": self.inputs.registry_path,
            "LITELLM_PROVIDER_RPM_PATH": self.inputs.provider_rpm,
            "LITELLM_PROXY_SETTINGS_PATH": self.inputs.proxy_settings,
            "CONFIG_DIR": self.config_dir,
        }


class RestartMetric(StrictModel):
    aws: UnitPath
    namespace: str
    name: str
    dimensions: dict[str, str] = Field(default_factory=dict)


class Systemd(StrictModel):
    config_path: UnitPath = Field(description="Where this file is installed on the host.")
    start_limit_interval_s: PositiveInt = 300
    start_limit_burst: PositiveInt = 5
    restart_s: PositiveInt = 10
    timeout_start_s: PositiveInt = 30
    timeout_stop_s: PositiveInt = Field(default=300, description="Drain window for in-flight requests.")
    reconcile_minutes: Annotated[int, Field(strict=True, ge=1, le=59)] = 10
    reconcile_dead_man_minutes: PositiveInt = 30
    reconcile_timeout_s: PositiveInt = 60
    restart_metric: RestartMetric | None = None


class Deployment(StrictModel):
    deploy: DeploySettings
    router: Router
    systemd: Systemd

    @classmethod
    def load(cls, path: Path) -> Deployment:
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
