"""Run one scheduled agent job (agent.yaml `live.jobs`) in the live container and publish its check.

The release's timer (`timer` below) starts the rendered `agent-job-<agent>@<job>.service`, which
runs this. The job runs as `<image entrypoint> job --config <config target> --job <job> --run-id
<job>-<UTC date>` by `podman exec` in the running live container, so it uses the live release's
pinned prompt, config and credentials. Agens claims the run id before it posts, so a second start
on one UTC day never posts twice; release staging refuses a calendar with two starts on one date.
Success publishes an `ok` envelope that stays fresh until the calendar's next start. A failure
prints one structured line with a fixed reason code and exits non-zero; the unit's `failure_page`
stop hook publishes the error envelope and pages."""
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
#: One start in `systemd-analyze calendar` output under TZ=UTC: "Next elapse:", then "Iteration #N:"
#: from systemd 253 on, or "Iter. #N:" before it (252 is Amazon Linux 2023's). The output has no JSON form.
START_LINE = re.compile(r"\s*(?:Next elapse|Iteration #\d+|Iter\. #\d+): \w{3} (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) UTC")
#: Starts checked for two on one UTC date, which share a run id: the run id makes a job at most daily.
CHECKED_STARTS = 8


def agens_line(stdout: str) -> dict[str, object] | None:
    """Agens's last structured line (fixed fields, no message text), so a failure is traced without a rerun."""
    lines = stdout.strip().splitlines()
    try:
        row = cast(object, json.loads(lines[-1])) if lines else None
    except ValueError:
        return None
    return cast(dict[str, object], row) if isinstance(row, dict) else None


#: Agens's (pino) level numbers for a warning and worse, and the fixed fields kept from such a line: codes and ids only,
#: never message text, so a failure's cause reaches the journal without a rerun and without anything private.
WARN_LEVEL = 40
WARNING_FIELDS = ("event", "error", "reason", "track", "fire", "step", "proposal")
#: The last warnings kept: enough for every fire a check names, bounded so one bad run cannot flood the journal.
MAX_WARNINGS = 8


def agens_warnings(stdout: str) -> list[dict[str, object]]:
    """Agens's last warning and error lines, fixed fields only. Its last line alone hides the cause of a failed run
    whenever Agens ends with a summary line (as `lead check` ends with `lead_tracks`)."""
    kept: list[dict[str, object]] = []
    for text in stdout.splitlines():
        try:
            row = cast(object, json.loads(text))
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        entry = cast(dict[str, object], row)
        level = entry.get("level")
        if type(level) is int and level >= WARN_LEVEL:
            kept.append({key: entry[key] for key in WARNING_FIELDS if key in entry})
    return kept[-MAX_WARNINGS:]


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


def analyze(command: Runner, calendar: str, count: int) -> tuple[int, list[datetime]]:
    """systemd-analyze's exit code and the starts read from its output, in UTC: `systemd-analyze
    calendar` is the parser `OnCalendar=` itself uses."""
    shown = command(["env", "TZ=UTC", "LC_ALL=C", "systemd-analyze", "calendar", f"--iterations={count}", calendar],
                    timeout=60)
    found = [datetime.strptime(match[1], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
             for match in map(START_LINE.fullmatch, shown.stdout.splitlines()) if match]
    return shown.returncode, found


def starts(command: Runner, calendar: str, count: int) -> list[datetime] | None:
    """The calendar's next `count` starts in UTC, or None when systemd refuses the calendar or its
    output shows fewer starts."""
    code, found = analyze(command, calendar, count)
    return found[:count] if code == 0 and len(found) >= count else None


def calendar_refusal(command: Runner, calendar: str) -> str | None:
    """Why a job calendar cannot be installed: systemd refuses it, its output shows fewer starts than
    asked for (a calendar that ends, or output this module cannot read), or two starts share a UTC
    date (the second would reuse the first's run id and post nothing)."""
    code, found = analyze(command, calendar, CHECKED_STARTS)
    if code != 0:
        return f"job calendar refused by systemd (exit {code})"
    if len(found) < CHECKED_STARTS:
        return f"job calendar shows {len(found)} of {CHECKED_STARTS} starts"
    if len({start.date() for start in found[:CHECKED_STARTS]}) != CHECKED_STARTS:
        return "job calendar starts more than once on one UTC date"
    return None


def installed_calendar(deployment: LiveSettings, agent: str, job: str) -> str | None:
    """The `OnCalendar=` of the job's installed timer, which activation wrote from the release."""
    try:
        text = (Path(deployment.job_timer_dir) / timer_name(agent, job)).read_text()
    except OSError:
        return None
    found = [line.removeprefix("OnCalendar=") for line in text.splitlines() if line.startswith("OnCalendar=")]
    return found[0] if len(found) == 1 else None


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
    calendar = installed_calendar(deployment, agent, job)
    upcoming = starts(command, calendar, 1) if calendar is not None else None
    if not upcoming:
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
        return failed("job_failed", exit_code=result.returncode, agens=agens_line(result.stdout),
                      agens_warnings=agens_warnings(result.stdout))
    cadence = max(1, math.ceil((upcoming[0] - now).total_seconds() / 60))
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
    if status:
        from . import failure_page
        from .publish_agens_health import publish_failure

        check, cadence, title = failure_page.identity(settings, agents, args.agent, "job", args.job)
        line["failure_published"] = publish_failure(s3 or slot.s3_client(settings.region), settings, load_builder(),
                                                    check_id=check, label=title, cadence_minutes=cadence, line=line,
                                                    now=datetime.now(timezone.utc))
    print(json.dumps(line, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
