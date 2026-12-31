"""Render the systemd units of krepis's scheduled host jobs for ``nousergon_lib.host_deploy``.

``deploy --render`` takes one configuration file. It holds ``deploy`` (whose owner is
``host_deploy``), ``systemd`` (users and schedules) and the sections of the packages it
schedules: ``llm_usage``, ``router_calls``, ``model_check``, ``model_versions``, ``router_probes`` or ``edge_secrets``. The jobs read the same file
from the active release. Each job is one oneshot unit ``krepis-<job>`` with a timer; the
product's own deploy unit comes with them.

A missed or failed run shows as the job's own published check turning red or stale. The one
that publishes none, ``edge-secrets``, fails its unit, and the deploy that starts it.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Annotated, Literal, cast

from pydantic import Field, StringConstraints, model_validator
from pydantic_core import PydanticCustomError

from krepis import host_cli
from krepis import model_check as gateway_check
from krepis.agent_slot.settings import StrictModel, UnitPath
from krepis.edge_secrets import ROUTER_WAIT
from krepis.edge_secrets import Config as EdgeSettings
from krepis.host_units import CONFINED, METADATA_SERVICE, Account, Deploy, Units
from krepis.llm_usage.settings import Settings as UsageSettings
from krepis.model_versions import Settings as VersionSettings
from krepis.router_calls import Settings as CallsSettings
from krepis.router_host.render import PROXY_UNIT
from krepis.router_probes._common import cause, load_registry
from krepis.router_probes.model_probe_host import lane_difference
from krepis.router_probes.settings import RouterProbeSettings
from krepis.safe_errors import start_logging
from krepis.strict_config import yaml_document
from krepis.unit_memory import Memory

JobName = Literal["llm-usage-daily", "router-calls", "model-check", "funded-depth", "model-probe", "model-versions",
                  "spend-export", "declared-routes", "plan-usage", "edge-secrets"]
#: systemd.time(7), with no line break and no specifier. systemd refuses to start a timer it cannot parse.
Calendar = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9*][A-Za-z0-9*:/,.~ _+-]*$")]
#: A directory that systemd can create for a unit.
STATE = re.compile(r"/var/lib/([A-Za-z0-9_][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)*)")
EDGE_UNIT = "krepis-edge-secrets.service"


class Job(StrictModel):
    user: Account
    on_calendar: Calendar
    memory: Memory


class Lane(StrictModel):
    """The identity that holds one subscription's sign-in."""

    user: Account
    memory: Memory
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
    model_versions: VersionSettings | None = None
    router_calls: CallsSettings | None = None
    model_check: gateway_check.Settings | None = None
    router_probes: RouterProbeSettings | None = None
    edge_secrets: EdgeSettings | None = None

    @model_validator(mode="after")
    def _every_job_has_its_unit(self) -> Deployment:
        probes = self.router_probes
        lanes: set[str] = set()
        jobs: set[str] = set()
        if self.llm_usage:
            jobs.add("llm-usage-daily")
        if self.model_versions:
            jobs.add("model-versions")
        if self.router_calls:
            jobs.add("router-calls")
        if self.model_check:
            jobs.add(gateway_check.JOB_NAME)
        if probes:
            jobs.add("spend-export")
            _ = state_directory(probes.state_dir)
            if not self.model_check:
                lanes.update(probes.lanes)
                jobs |= {"funded-depth", "model-probe", "declared-routes"}
                if "plan-usage" in self.systemd.jobs:
                    jobs.add("plan-usage")
        if self.edge_secrets:
            jobs.add("edge-secrets")
            # Exactly this command: with an option such as --no-block it succeeds before the unit has run.
            if ("/usr/bin/systemctl", "start", EDGE_UNIT) not in self.deploy.health.commands:
                raise PydanticCustomError("edge_not_started_at_deploy", "deploy.health.commands must start the edge unit")
        if not jobs or self.systemd.jobs.keys() != jobs:
            raise PydanticCustomError("jobs_differ_from_sections", "systemd.jobs must name exactly the configured jobs")
        if self.systemd.lanes.keys() != lanes:
            raise PydanticCustomError("lanes_differ_from_probes", "systemd.lanes must name exactly the probes' lanes")
        return self

    @classmethod
    def load(cls, path: Path) -> Deployment:
        return cls.model_validate(yaml_document(path.read_text(encoding="utf-8")))


class _Units(Units):
    def __init__(self, deployment: Deployment) -> None:
        super().__init__(deployment.deploy, deployment.systemd.path)
        self.systemd: Systemd = deployment.systemd

    def job(self, job: JobName, description: str, module: str, *settings: str, limit_s: int,
            after: tuple[str, ...] = (), wants: tuple[str, ...] = ()) -> None:
        stated = self.systemd.jobs[job]
        self.service(f"krepis-{job}", description, module, *settings, user=stated.user, limit_s=limit_s,
                     memory=stated.memory, after=after, wants=wants)
        self.timer(f"krepis-{job}", description, f"OnCalendar={stated.on_calendar}", "Persistent=true",
                   "RandomizedDelaySec=90")


def _probes(units: _Units, probes: RouterProbeSettings) -> None:
    host, found = "krepis.router_probes.model_probe_host", "SuccessExitStatus=3"  # 3: delivered, with something to tell
    state = state_directory(probes.state_dir)

    def owns(folder: str) -> tuple[str, ...]:
        # A later step reads what this one writes, under another user.
        return found, f"StateDirectory={state}/{folder}", "StateDirectoryMode=0755"

    units.job("spend-export", "Router spend export", "krepis.router_probes.spend_export", *owns("spend"), limit_s=600)
    if gateway_check.JOB_NAME in units.systemd.jobs:
        return

    job = units.systemd.jobs["model-probe"]
    prepare = "krepis-model-probe-prepare"
    units.service(prepare, "Router model probe: open a cycle", f"{host} prepare", *owns("requests"),
                  user=job.user, memory=job.memory, limit_s=300, after=(PROXY_UNIT,))
    steps = [f"{prepare}.service"]
    for lane, identity in units.systemd.lanes.items():
        cli = lane in probes.cli_lanes
        network = (f"IPAddressDeny={METADATA_SERVICE}",) if cli else ("RestrictAddressFamilies=AF_UNIX", "IPAddressDeny=any")
        groups = (f"SupplementaryGroups={' '.join(identity.groups)}",) if identity.groups else ()
        writable = (f"ReadWritePaths={' '.join(identity.writable)}",) if identity.writable else ()
        units.service(f"krepis-model-probe-lane-{lane}", f"Router model probe: ask lane {lane}",
                      f"{host} agent {lane}" if cli else f"{host} native", *owns(f"results/{lane}"), *CONFINED,
                      *network, *groups, *writable, user=identity.user, memory=identity.memory,
                      limit_s=600, after=(f"{prepare}.service",))
        steps.append(f"krepis-model-probe-lane-{lane}.service")
    # Wants, not Requires: publish reports a step that failed, so it runs after one too.
    units.job("model-probe", "Router model probe: ask the API models and publish the cycle", f"{host} publish",
              *owns("requests"), limit_s=1800, after=(PROXY_UNIT, *steps), wants=tuple(steps))
    units.job("funded-depth", "Router funded depth: which models can serve", "krepis.router_probes.funded_depth",
              found, limit_s=1800, after=(PROXY_UNIT,))
    units.job("declared-routes", "Router declared routes: capabilities and fallbacks", "krepis.router_probes.declared_routes",
              found, limit_s=3600, after=(PROXY_UNIT,))
    if "plan-usage" in units.systemd.jobs:
        units.job("plan-usage", "Router plan usage", "krepis.router_probes.plan_usage",
                  found, limit_s=600, after=(PROXY_UNIT,))


def render(deployment: Deployment, directory: Path) -> None:
    units = _Units(deployment)
    if deployment.llm_usage:
        units.job("llm-usage-daily", "Daily LLM usage table", "krepis.llm_usage daily", limit_s=600)
    if deployment.model_versions:
        units.job("model-versions", "Daily check for newer model versions", "krepis.model_versions",
                  "SuccessExitStatus=3", limit_s=300)
    if deployment.router_calls:
        units.job("router-calls", "Hourly copy of the router's calls", "krepis.router_calls", limit_s=600)
    if deployment.model_check:
        units.job(gateway_check.JOB_NAME, "Hourly check of the gateway's models", gateway_check.__name__, limit_s=1800)
    if deployment.router_probes:
        _probes(units, deployment.router_probes)
    if deployment.edge_secrets:
        # A refused change runs the 60 s commands five times and confirms twice; the rest is for the secret store.
        units.job("edge-secrets", "Edge bearer tokens from the secret store", "krepis.edge_secrets",
                  limit_s=390 + ROUTER_WAIT + 2 * math.ceil(deployment.edge_secrets.confirm_seconds))
    units.write(directory)


def main(argv: list[str] | None = None) -> int:
    parser = host_cli.arguments("krepis.host_jobs", __doc__, check_files={
        "registry": "the registry that the probes' lanes and skipped lanes must match"})
    args = parser.parse_args(argv)
    deployment = host_cli.deployment(parser, args, Deployment, render)
    registry = cast("Path | None", getattr(args, "registry", None))
    if deployment and registry:
        probes = deployment.router_probes
        if probes is None or deployment.model_check:
            parser.refuse("--registry was given but this config has no lanes to compare")
        try:
            difference = lane_difference(probes, load_registry(probes.model_copy(update={"registry_path": registry})))
        except Exception as error:  # noqa: BLE001 - a traceback would print the registry's own text
            parser.refuse(f"the registry could not be examined: {cause(error)}")
        if difference:
            parser.refuse(difference)
    return 0


if __name__ == "__main__":
    start_logging("krepis.host_jobs")
    raise SystemExit(main())
