"""Render the systemd units of krepis's scheduled host jobs for ``nousergon_lib.host_deploy``.

``deploy --render`` takes one configuration file. It holds ``deploy`` (whose owner is
``host_deploy``), ``systemd`` (users and schedules) and the sections of the packages it
schedules: ``llm_usage``, ``router_probes`` or ``edge_secrets``. The jobs read the same file
from the active release. Each job is one oneshot unit ``krepis-<job>`` with a timer; the
product's own deploy unit comes with them.

A missed or failed run shows as the job's own published check turning red or stale. The one
that publishes none, ``edge-secrets``, fails its unit, and the deploy that starts it.
"""
from __future__ import annotations

import math
import re
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from pydantic_core import PydanticCustomError

from krepis import host_cli
from krepis.agent_slot.settings import StrictModel, UnitPath
from krepis.edge_secrets import Config as EdgeSettings
from krepis.llm_usage.settings import Settings as UsageSettings
from krepis.router_host.render import PROXY_UNIT
from krepis.router_probes.settings import RouterProbeSettings
from krepis.safe_errors import start_logging
from krepis.strict_config import yaml_document

JobName = Literal["llm-usage-daily", "provider-spend", "funded-depth", "model-probe", "spend-export", "edge-secrets"]
Account = Annotated[str, StringConstraints(pattern=r"^[a-z_][a-z0-9_-]{0,31}$")]
#: systemd.time(7), with no line break and no specifier. systemd refuses to start a timer it cannot parse.
Calendar = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9*][A-Za-z0-9*:/,.~ _+-]*$")]
#: A directory that systemd can create for a unit.
STATE = re.compile(r"/var/lib/([A-Za-z0-9_][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)*)")
EDGE_UNIT = "krepis-edge-secrets.service"
#: The instance role's credentials. A lane acts for a subscription, never for the host.
METADATA_SERVICE = "169.254.169.254 fd00:ec2::254"
CONFINED = ("ProtectSystem=strict", "ProtectHome=yes")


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


class Job(StrictModel):
    user: Account
    on_calendar: Calendar


class Lane(StrictModel):
    """The identity that holds one subscription's sign-in."""

    user: Account
    groups: tuple[Account, ...] = ()
    writable: tuple[UnitPath, ...] = Field(default=(), description="Such as the home where its CLI renews its sign-in; not below /home.")


class Systemd(StrictModel):
    path: tuple[UnitPath, ...] = Field(default=(), description="PATH of every unit; empty keeps systemd's own.")
    jobs: dict[JobName, Job]
    lanes: dict[str, Lane] = Field(default_factory=dict, description="By agent id, one for each lane of the probes.")


def state_directory(path: Path) -> str:
    match = STATE.fullmatch(str(path))
    if match is None:
        raise PydanticCustomError("state_directory", "a unit's state directory must be below /var/lib")
    return match[1]


class Deployment(StrictModel):
    deploy: Deploy
    systemd: Systemd
    llm_usage: UsageSettings | None = None
    router_probes: RouterProbeSettings | None = None
    edge_secrets: EdgeSettings | None = None

    @model_validator(mode="after")
    def _every_job_has_its_unit(self) -> Deployment:
        usage, probes = self.llm_usage, self.router_probes
        jobs: set[str] = set()
        if usage and usage.daily:
            jobs.add("llm-usage-daily")
        if usage and usage.provider_spend:
            jobs.add("provider-spend")
            _ = state_directory(usage.provider_spend.lock_file.parent)
        if probes:
            jobs |= {"funded-depth", "model-probe", "spend-export"}
            _ = state_directory(probes.state_dir)
        if self.edge_secrets:
            jobs.add("edge-secrets")
            if not any(argv[-2:] == ("start", EDGE_UNIT) for argv in self.deploy.health.commands):
                raise PydanticCustomError("edge_not_started_at_deploy", "deploy.health.commands must start the edge unit")
        if not jobs or self.systemd.jobs.keys() != jobs:
            raise PydanticCustomError("jobs_differ_from_sections", "systemd.jobs must name exactly the configured jobs")
        if self.systemd.lanes.keys() != set(probes.lanes if probes else ()):
            raise PydanticCustomError("lanes_differ_from_probes", "systemd.lanes must name exactly the probes' lanes")
        return self

    @classmethod
    def load(cls, path: Path) -> Deployment:
        return cls.model_validate(yaml_document(path.read_text(encoding="utf-8")))


class _Units:
    def __init__(self, deployment: Deployment) -> None:
        self.files: dict[str, str] = {}
        self.deploy: Deploy = deployment.deploy
        self.systemd: Systemd = deployment.systemd

    def service(self, name: str, description: str, module: str, *settings: str, user: str, limit_s: int,
                after: tuple[str, ...] = (), wants: tuple[str, ...] = ()) -> None:
        """A oneshot that runs *module* (with its arguments) on the active release and its configuration."""
        current = f"{self.deploy.root}/current"
        command, _, arguments = module.partition(" ")
        config = f"--config {current}/config/{PurePosixPath(self.deploy.source.config).name}"
        path = (f"Environment=PATH={':'.join(self.systemd.path)}",) if self.systemd.path else ()
        self.files[f"{name}.service"] = "\n".join((
            "[Unit]", f"Description={description}",
            " ".join(("Wants=network-online.target", *wants)), " ".join(("After=network-online.target", *after)),
            "", "[Service]", "Type=oneshot", f"User={user}",
            " ".join(filter(None, (f"ExecStart={current}/venv/bin/python -I -m {command} {config}", arguments))),
            f"TimeoutStartSec={limit_s}", "NoNewPrivileges=yes", "PrivateTmp=yes", *path, *settings, ""))

    def timer(self, name: str, description: str, *settings: str) -> None:
        self.files[f"{name}.timer"] = "\n".join((
            "[Unit]", f"Description={description}", "", "[Timer]", *settings, "",
            "[Install]", "WantedBy=timers.target", ""))

    def job(self, job: JobName, description: str, module: str, *settings: str, limit_s: int,
            after: tuple[str, ...] = (), wants: tuple[str, ...] = ()) -> None:
        stated = self.systemd.jobs[job]
        self.service(f"krepis-{job}", description, module, *settings, user=stated.user, limit_s=limit_s,
                     after=after, wants=wants)
        self.timer(f"krepis-{job}", description, f"OnCalendar={stated.on_calendar}", "Persistent=true",
                   "RandomizedDelaySec=90")


def _probes(units: _Units, probes: RouterProbeSettings) -> None:
    host, found = "krepis.router_probes.model_probe_host", "SuccessExitStatus=3"  # 3: measured, with a finding
    state, user = state_directory(probes.state_dir), units.systemd.jobs["model-probe"].user

    def owns(folder: str) -> tuple[str, ...]:
        # A later step reads what this one writes, under another user.
        return found, f"StateDirectory={state}/{folder}", "StateDirectoryMode=0755"

    prepare = "krepis-model-probe-prepare"
    units.service(prepare, "Router model probe: open a cycle", f"{host} prepare", *owns("requests"), user=user,
                  limit_s=300, after=(PROXY_UNIT,))
    steps = [f"{prepare}.service"]
    for lane, identity in units.systemd.lanes.items():
        cli = lane in probes.cli_lanes
        network = (f"IPAddressDeny={METADATA_SERVICE}",) if cli else ("RestrictAddressFamilies=AF_UNIX", "IPAddressDeny=any")
        groups = (f"SupplementaryGroups={' '.join(identity.groups)}",) if identity.groups else ()
        writable = (f"ReadWritePaths={' '.join(identity.writable)}",) if identity.writable else ()
        units.service(f"krepis-model-probe-lane-{lane}", f"Router model probe: ask lane {lane}",
                      f"{host} agent {lane}" if cli else f"{host} native", *owns(f"results/{lane}"), *CONFINED,
                      *network, *groups, *writable, user=identity.user, limit_s=600, after=(f"{prepare}.service",))
        steps.append(f"krepis-model-probe-lane-{lane}.service")
    # Wants, not Requires: publish reports a step that failed, so it runs after one too.
    units.job("model-probe", "Router model probe: ask the API models and publish the cycle", f"{host} publish",
              *owns("requests"), limit_s=1800, after=(PROXY_UNIT, *steps), wants=tuple(steps))
    units.job("funded-depth", "Router funded depth: which models can serve", "krepis.router_probes.funded_depth",
              found, limit_s=1800, after=(PROXY_UNIT,))
    units.job("spend-export", "Router spend export", "krepis.router_probes.spend_export", *owns("spend"), limit_s=600)


def render(deployment: Deployment, directory: Path) -> None:
    units, usage = _Units(deployment), deployment.llm_usage
    product, root = deployment.deploy.product, deployment.deploy.root
    if usage and usage.daily:
        units.job("llm-usage-daily", "Daily LLM usage table", "krepis.llm_usage daily", limit_s=600)
    if usage and usage.provider_spend:
        units.job("provider-spend", "LLM provider's billed month", "krepis.llm_usage provider-spend",
                  f"StateDirectory={state_directory(usage.provider_spend.lock_file.parent)}", "StateDirectoryMode=0700",
                  limit_s=300)
    if deployment.router_probes:
        _probes(units, deployment.router_probes)
    if deployment.edge_secrets:
        # A refused change runs the 60 s commands five times and confirms twice; the rest is for the secret store.
        units.job("edge-secrets", "Edge bearer tokens from the secret store", "krepis.edge_secrets",
                  limit_s=390 + 2 * math.ceil(deployment.edge_secrets.confirm_seconds))
    deployer = f"{product}-deploy"
    units.service(deployer, f"Reconcile {product} with its configuration repository", "nousergon_lib.host_deploy deploy",
                  "SuccessExitStatus=75", f"CacheDirectory={deployer}", f"Environment=HOME=/var/cache/{deployer}",
                  *CONFINED, f"ReadWritePaths={root} /etc/systemd/system", user="root", limit_s=7200)
    units.timer(deployer, f"Reconcile {product} every five minutes", "OnBootSec=2min", "OnUnitInactiveSec=5min",
                "RandomizedDelaySec=30")
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in units.files.items():
        _ = (directory / name).write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = host_cli.arguments("krepis.host_jobs", __doc__)
    _ = host_cli.deployment(parser, parser.parse_args(argv), Deployment, render)
    return 0


if __name__ == "__main__":
    start_logging("krepis.host_jobs")
    raise SystemExit(main())
