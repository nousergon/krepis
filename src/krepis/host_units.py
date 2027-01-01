"""The text of the systemd units every host product renders: a oneshot and its timer."""
from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

from krepis.agent_slot.settings import UnitPath
from krepis.unit_memory import Memory

Account = Annotated[str, StringConstraints(pattern=r"^[a-z_][a-z0-9_-]{0,31}$")]
#: The instance metadata service, which serves the host role's credentials. A unit that acts for
#: anyone but the host denies it (IPAddressDeny=).
METADATA_SERVICE = "169.254.169.254 fd00:ec2::254"


class _Deploy(BaseModel):
    """What the units need of the section. ``nousergon_lib.host_deploy`` owns and validates the whole."""

    model_config = ConfigDict(extra="ignore", frozen=True, hide_input_in_errors=True)


class Source(_Deploy):
    config: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-][A-Za-z0-9_./-]*$")]


class Health(_Deploy):
    commands: tuple[tuple[str, ...], ...] = ()


class Deploy(_Deploy):
    product: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]*$")]
    root: UnitPath
    source: Source
    health: Health = Health()
    #: Required here: without it nothing would deploy the product again.
    deploy_unit: dict[str, object]


class Units:
    """Unit files under construction: name to text."""

    def __init__(self, deploy: Deploy, path: tuple[str, ...]) -> None:
        self.files: dict[str, str] = {}
        self.deploy: Deploy = deploy
        self.path: tuple[str, ...] = path

    def service(self, name: str, description: str, module: str, *settings: str, user: str, limit_s: int,
                memory: Memory) -> None:
        """A oneshot that runs *module* (with its arguments) on the active release and its configuration."""
        current = f"{self.deploy.root}/current"
        command, _, arguments = module.partition(" ")
        config = f"--config {current}/config/{PurePosixPath(self.deploy.source.config).name}"
        path = (f"Environment=PATH={':'.join(self.path)}",) if self.path else ()
        self.files[f"{name}.service"] = "\n".join((
            "[Unit]", f"Description={description}",
            "Wants=network-online.target", "After=network-online.target",
            "", "[Service]", "Type=oneshot", f"User={user}",
            " ".join(filter(None, (f"ExecStart={current}/venv/bin/python -I -m {command} {config}", arguments))),
            f"TimeoutStartSec={limit_s}", "NoNewPrivileges=yes", "PrivateTmp=yes", *path, *settings,
            *memory.settings(), ""))

    def timer(self, name: str, description: str, *settings: str) -> None:
        self.files[f"{name}.timer"] = "\n".join((
            "[Unit]", f"Description={description}", "", "[Timer]", *settings, "",
            "[Install]", "WantedBy=timers.target", ""))

    def write(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for name, text in self.files.items():
            _ = (directory / name).write_text(text, encoding="utf-8")
