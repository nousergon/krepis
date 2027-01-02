"""Render the systemd units of krepis's scheduled host jobs for ``nousergon_lib.host_deploy``.

``deploy --render`` takes one configuration file. It holds ``deploy`` (whose owner is
``host_deploy``), ``systemd`` (users and schedules) and the sections of the packages it
schedules: ``llm_usage``, ``router_calls``, ``model_check``, ``model_versions``,
``router_probes``, ``trace_folders`` or ``edge_secrets``. The jobs read the same file from the
active release. Each job is one oneshot unit ``krepis-<job>`` with a timer; the
product's own deploy unit comes with them.

A missed or failed run shows as the job's own published check turning red or stale. The one
that publishes none, ``edge-secrets``, fails its unit, and the deploy that starts it.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, model_validator
from pydantic_core import PydanticCustomError

from krepis import host_cli
from krepis import model_check as gateway_check
from krepis import trace_folders as collector
from krepis.agent_slot.settings import StrictModel, UnitPath
from krepis.edge_secrets import ROUTER_WAIT
from krepis.edge_secrets import Config as EdgeSettings
from krepis.host_units import Account, Deploy, Units
from krepis.llm_usage.settings import Settings as UsageSettings
from krepis.model_versions import Settings as VersionSettings
from krepis.router_calls import Settings as CallsSettings
from krepis.router_calls.settings import COPY_LIMIT_S
from krepis.router_probes.settings import RouterProbeSettings
from krepis.safe_errors import start_logging
from krepis.strict_config import yaml_document
from krepis.unit_memory import Memory

JobName = Literal["llm-usage-daily", "router-calls", "router-traces", "model-check", "model-versions", "spend-export",
                  "trace-folders", "edge-secrets"]
#: systemd.time(7), with no line break and no specifier. systemd refuses to start a timer it cannot parse.
Calendar = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9*][A-Za-z0-9*:/,.~ _+-]*$")]
#: A directory that systemd can create for a unit.
STATE = re.compile(r"/var/lib/([A-Za-z0-9_][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)*)")
EDGE_UNIT = "krepis-edge-secrets.service"


class Job(StrictModel):
    user: Account
    on_calendar: Calendar
    memory: Memory


class Systemd(StrictModel):
    path: tuple[UnitPath, ...] = Field(default=(), description="PATH of every unit; empty keeps systemd's own.")
    jobs: dict[JobName, Job]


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
    trace_folders: collector.Settings | None = None
    edge_secrets: EdgeSettings | None = None

    @model_validator(mode="after")
    def _every_job_has_its_unit(self) -> Deployment:
        jobs: set[str] = set()
        if self.llm_usage:
            jobs.add("llm-usage-daily")
        if self.model_versions:
            jobs.add("model-versions")
        if self.router_calls:
            jobs.add("router-calls")
            if self.router_calls.traces:
                jobs.add("router-traces")
        if self.model_check:
            jobs.add(gateway_check.JOB_NAME)
        if self.router_probes:
            jobs.add("spend-export")
            _ = state_directory(self.router_probes.state_dir)
        if self.trace_folders:
            jobs.add(collector.JOB_NAME)
        if self.edge_secrets:
            jobs.add("edge-secrets")
            # Exactly this command: with an option such as --no-block it succeeds before the unit has run.
            if ("/usr/bin/systemctl", "start", EDGE_UNIT) not in self.deploy.health.commands:
                raise PydanticCustomError("edge_not_started_at_deploy", "deploy.health.commands must start the edge unit")
        if not jobs or self.systemd.jobs.keys() != jobs:
            raise PydanticCustomError("jobs_differ_from_sections", "systemd.jobs must name exactly the configured jobs")
        return self

    @classmethod
    def load(cls, path: Path) -> Deployment:
        return cls.model_validate(yaml_document(path.read_text(encoding="utf-8")))


class _Units(Units):
    def __init__(self, deployment: Deployment) -> None:
        super().__init__(deployment.deploy, deployment.systemd.path)
        self.systemd: Systemd = deployment.systemd

    def job(self, job: JobName, description: str, module: str, *settings: str, limit_s: int) -> None:
        stated = self.systemd.jobs[job]
        self.service(f"krepis-{job}", description, module, *settings, user=stated.user, limit_s=limit_s,
                     memory=stated.memory)
        self.timer(f"krepis-{job}", description, f"OnCalendar={stated.on_calendar}", "Persistent=true",
                   "RandomizedDelaySec=90")


def render(deployment: Deployment, directory: Path) -> None:
    units = _Units(deployment)
    if deployment.llm_usage:
        units.job("llm-usage-daily", "Daily LLM usage table", "krepis.llm_usage daily", limit_s=600)
    if deployment.model_versions:
        units.job("model-versions", "Daily check for newer model versions", "krepis.model_versions",
                  "SuccessExitStatus=3", limit_s=300)
    if deployment.router_calls:
        units.job("router-calls", "Hourly copy of the router's calls", "krepis.router_calls", limit_s=COPY_LIMIT_S)
        if deployment.router_calls.traces:
            units.job("router-traces", "Daily check that the router's calls left a trace", "krepis.router_calls.traces",
                      limit_s=600)
    if deployment.model_check:
        units.job(gateway_check.JOB_NAME, "Hourly check of the gateway's models", gateway_check.__name__, limit_s=1800)
    if deployment.router_probes:
        units.job("spend-export", "Router spend export", "krepis.router_probes.spend_export",
                  "SuccessExitStatus=3",  # 3: delivered, with something to tell
                  f"StateDirectory={state_directory(deployment.router_probes.state_dir)}/spend", "StateDirectoryMode=0755",
                  limit_s=600)
    if deployment.trace_folders:
        units.job(collector.JOB_NAME, "Store each program's traces", collector.__name__, limit_s=600)
    if deployment.edge_secrets:
        # A refused change runs the 60 s commands five times and confirms twice; the rest is for the secret store.
        units.job("edge-secrets", "Edge bearer tokens from the secret store", "krepis.edge_secrets",
                  limit_s=390 + ROUTER_WAIT + 2 * math.ceil(deployment.edge_secrets.confirm_seconds))
    units.write(directory)


def main(argv: list[str] | None = None) -> int:
    parser = host_cli.arguments("krepis.host_jobs", __doc__)
    _ = host_cli.deployment(parser, parser.parse_args(argv), Deployment, render)
    return 0


if __name__ == "__main__":
    start_logging("krepis.host_jobs")
    raise SystemExit(main())
