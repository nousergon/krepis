"""Run one scheduled agent job (agent.yaml `live.jobs`) in the live container and publish its check.

The release's timer (`timer` below) starts the rendered `agent-job-<agent>@<job>.service`, which
runs this. The job runs as `<image entrypoint> job --config <config target> --job <job> --run-id
<job>-<UTC date>` by `podman exec` in the running live container, so it uses the live release's
pinned prompt, config and credentials. Agens claims the run id before it posts, so a second start
on one UTC day never posts twice. Success publishes an `ok` envelope that stays fresh until the
timer's next start. A failure prints one structured line with a fixed reason code and exits
non-zero; the unit's `failure_page` stop hook publishes the error envelope and pages."""
from __future__ import annotations

import json
import math
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, cast

from krepis.safe_arguments import ArgumentParser

from .context import JOB

if TYPE_CHECKING:
    from . import slot
    from .image import Runner
    from .publish_agens_health import BuildEnvelope
    from .settings import LiveSettings, Settings

#: Agens bounds a job's work by its own deadline; this also covers the container exec's start.
EXEC_TIMEOUT_S = 5 * 60
#: The cadence a failure envelope claims: the job's next start is unknown to the stop hook.
FAILED_CADENCE_MINUTES = 24 * 60
#: `systemctl show --timestamp=unix` (systemd 248+): the timer's next start as `@<epoch seconds>`.
NEXT_START = re.compile(r"@(\d+)")


def check_id(agent: str, job: str) -> str:
    if not JOB.fullmatch(job):
        raise ValueError("job name refused")
    return f"agent-job-{agent}-{job}"


def label(agent: str, job: str) -> str:
    return f"Agent {agent}: scheduled job {job}"


def timer_name(agent: str, job: str) -> str:
    """The timer of one agent.yaml `live.jobs` entry: an instance of the rendered job service template."""
    return f"agent-job-{agent}@{job}.timer"


def timer(agent: str, job: str, calendar: str) -> str:
    """Starts `agent-job-<agent>@<job>.service` on the job's calendar. Persistent= runs a start
    missed while the host was down; the run id is the UTC date, so the job posts once a day."""
    return f"""[Unit]
Description={label(agent, job)}

[Timer]
OnCalendar={calendar}
Persistent=true

[Install]
WantedBy=timers.target
"""


def run(*, settings: Settings, agent: str, job: str, deployment: LiveSettings, command: Runner,
        s3: slot.ObjectStore, build: BuildEnvelope, now: datetime) -> tuple[int, dict[str, object]]:
    """One job run: its exit status and the structured line `main` prints."""
    from .publish_agens_health import publish_envelope

    identity = check_id(agent, job)
    run_id = f"{job}-{now.date().isoformat()}"
    event: dict[str, object] = {"event": "agent_job", "agent": agent, "job": job, "check_id": identity,
                                "run_id": run_id}

    def failed(reason: str, **detail: object) -> tuple[int, dict[str, object]]:
        return 1, {**event, "outcome": "error", "reason": reason, **detail}

    # The next start bounds this run's freshness; read first, so a job with no timer posts nothing.
    shown = command(["systemctl", "show", timer_name(agent, job), "--property=NextElapseUSecRealtime",
                     "--value", "--timestamp=unix"], timeout=60)
    next_start = NEXT_START.fullmatch(shown.stdout.strip()) if shown.returncode == 0 else None
    if next_start is None or int(next_start[1]) <= now.timestamp():
        return failed("job_timer_missing")
    inspected = command([settings.podman, "container", "inspect", "--format", "{{json .Config.Entrypoint}}",
                         deployment.container_name], timeout=60)
    try:
        entrypoint = cast(object, json.loads(inspected.stdout)) if inspected.returncode == 0 else None
    except ValueError:
        entrypoint = None
    argv = cast(list[object], entrypoint) if isinstance(entrypoint, list) else []
    if not argv or not all(isinstance(part, str) for part in argv):
        return failed("container_not_running")
    try:
        result = command([settings.podman, "exec", deployment.container_name, *cast(list[str], argv),
                          "job", "--config", deployment.config_target, "--job", job, "--run-id", run_id],
                         timeout=EXEC_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return failed("job_timeout")
    if result.returncode != 0:
        return failed("job_failed", exit_code=result.returncode)
    cadence = max(1, math.ceil((int(next_start[1]) - now.timestamp()) / 60))
    try:
        envelope = build(check_id=identity, label=label(agent, job), status="ok",
                         summary=f"{label(agent, job)}: run {run_id} done", cadence_minutes=cadence,
                         findings=[{"key": "run_id", "detail": run_id}], now=now)
        publish_envelope(s3, settings, identity, envelope)
    except Exception as error:  # noqa: BLE001 - reported by reason code, never with its text
        return failed("publish_failed", error_type=type(error).__name__)
    return 0, {**event, "outcome": "ok", "published": True}


def main(argv: list[str] | None = None, *, s3: slot.ObjectStore | None = None) -> int:
    from . import slot
    from .publish_agens_health import load_builder
    from .settings import Settings

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--agent", required=True)
    parser.add_argument("--job", required=True)
    args = parser.parse_args(argv)
    settings, agents = Settings.load(args.config)
    deployment = agents.get(args.agent)
    if deployment is None or not JOB.fullmatch(args.job):
        parser.refuse("a live agent and a job name are required")
    status, line = run(settings=settings, agent=args.agent, job=args.job, deployment=deployment,
                       command=slot.run_command, s3=s3 or slot.s3_client(settings.region),
                       build=load_builder(), now=datetime.now(timezone.utc))
    print(json.dumps(line, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
