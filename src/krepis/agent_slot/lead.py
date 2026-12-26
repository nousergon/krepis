"""Run one `agens lead` command for an agent (live `leads`) in its own short-lived container.

The rendered `agent-lead-<agent>@<op>.service` runs this: `check` on its timer, `fire-<track>` when started by hand
or by the executor. The container runs the live container's own image (by its image id) with the live config and
state directory, plus the lead's credentials on a ramfs mounted at LEAD_MOUNT. The live container never mounts that
directory, so the Agens process that calls the model, and its sandbox, cannot read the routine token: Agens refuses
to start `serve` while it can. The credentials are written before the run and removed after it, whatever the outcome; if the process is killed,
the unit's stop hook removes them.
Success publishes an `ok` envelope; a failure prints one structured line with a fixed reason and exits non-zero, and
the unit's `failure_page` stop hook pages."""
from __future__ import annotations

import json
import pwd
import re
import subprocess
from collections.abc import Callable
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, cast

from krepis.safe_arguments import ArgumentParser

from . import lead_run, network, secret_files
from .job import agens_line, agens_warnings

if TYPE_CHECKING:
    from . import slot
    from .image import Runner
    from .publish_agens_health import BuildEnvelope
    from .settings import LiveSettings, Settings

#: Where the lead's credential files appear in its container (and only there).
LEAD_MOUNT = "/run/agent-lead-secrets"
#: `check`, `fire-<track issue number>`, or `run-<fire>` (an API lead run, `lead_run`): the unit instance names
#: this module accepts.
OP = re.compile(r"check|fire-([1-9][0-9]{0,8})|run-([0-9a-f]{16})")
#: A fire answers once its session exists; a check reads a few pages of comments per running fire.
RUN_TIMEOUT_S = 4 * 60


#: A run's own envelope is written only when a run ends, which may be days apart: it is never stale before then.
RUN_CADENCE_MINUTES = 7 * 24 * 60


def is_run(op: str) -> bool:
    match = OP.fullmatch(op)
    return match is not None and match.group(2) is not None


def check_id(agent: str, op: str = "check") -> str:
    """The check a unit instance publishes under. A run has its own, so the next five-minute check's ok never
    covers a run that failed: the failure stays up until a later run of that agent ends well."""
    return f"agent-lead-run-{agent}" if is_run(op) else f"agent-lead-{agent}"


def check_timer(agent: str) -> str:
    """The unit that runs an agent's `lead check` on its schedule; `deploy.enable` must name it with `leads`."""
    return f"agent-lead-{agent}-check.timer"


def label(agent: str, op: str = "check") -> str:
    return f"Agent {agent}: track lead runs" if is_run(op) else f"Agent {agent}: track leads"


def cadence(op: str, check_minutes: int) -> int:
    return RUN_CADENCE_MINUTES if is_run(op) else check_minutes


def credential_dir(agent: str, op: str) -> Path:
    """The lead credential ramfs of one agent's unit instance (`check` or `fire-<n>`) under the fixed
    `secret_files.LEAD_ROOT`: no two instances, of one agent or of two, share a directory."""
    if OP.fullmatch(op) is None:
        raise ValueError("lead operation refused")
    return Path(secret_files.LEAD_ROOT) / agent / op


def container(agent: str, op: str) -> str:
    """The lead container's fixed name, so the unit's stop hook can remove one that outlived its client."""
    if OP.fullmatch(op) is None:
        raise ValueError("lead operation refused")
    return f"agent-lead-{agent}-{op}"


def remove_container(command: Runner, podman: str, name: str) -> bool:
    """Stop and remove the named lead container now; whether podman confirmed it is gone (or was never there)."""
    try:
        return command([podman, "rm", "--force", "--ignore", "--time=0", name], timeout=60).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def lead_args(op: str) -> list[str]:
    """The `agens lead` arguments for a unit instance name; ValueError for any other name."""
    match = OP.fullmatch(op)
    if match is None:
        raise ValueError("lead operation refused")
    if match.group(2) is not None:
        return ["run", "--fire", match.group(2)]
    return ["check"] if match.group(1) is None else ["fire", "--track", match.group(1)]


def live_container(settings: Settings, deployment: LiveSettings,
                   command: Runner) -> tuple[str, list[str], dict[str, tuple[str, bool]]] | None:
    """The live container's image id, entrypoint and mounts (destination -> source and whether it is writable), or
    None when it is not running with its state and config mounts: a step container runs the same image and reads the
    same config and database."""
    inspected = command([settings.podman, "container", "inspect", "--format",
                         "{{json .Image}}\t{{json .Config.Entrypoint}}\t{{json .Mounts}}",
                         deployment.container_name], timeout=60)
    try:
        image, entrypoint, binds = (cast(object, json.loads(part)) for part in inspected.stdout.strip().split("\t"))
    except ValueError:
        return None
    mounts: dict[str, tuple[str, bool]] = {}
    for bind in cast(list[object], binds) if isinstance(binds, list) else []:
        if isinstance(bind, dict):
            entry = cast(dict[str, object], bind)
            mounts[str(entry.get("Destination"))] = (str(entry.get("Source")), entry.get("RW") is True)
    command_line = cast(list[object], entrypoint) if isinstance(entrypoint, list) else []
    if inspected.returncode != 0 or not isinstance(image, str) or not command_line \
            or not all(isinstance(part, str) for part in command_line) \
            or str(Path(deployment.state).parent) not in mounts or deployment.config_target not in mounts:
        return None
    return image, [str(part) for part in command_line], mounts


def run(*, settings: Settings, agent: str, op: str, deployment: LiveSettings, command: Runner,
        resolve: Callable[[str], str], mount: Callable[[Path], None], release: Callable[[Path], None],
        s3: slot.ObjectStore, build: BuildEnvelope, now: datetime, mounts: str = "/proc/self/mounts",
        identity: Callable[[str], tuple[int, int]] | None = None,
        ask: lead_run.Ask | None = None) -> tuple[int, dict[str, object]]:
    """One lead command: its exit status and the structured line `main` prints."""
    leads = deployment.leads
    event: dict[str, object] = {"event": "agent_lead", "agent": agent, "op": op, "check_id": check_id(agent, op)}

    def failed(reason: str, **detail: object) -> tuple[int, dict[str, object]]:
        return 1, {**event, "outcome": "error", "reason": reason, **detail}

    if leads is None:
        return failed("leads_not_configured")
    args = lead_args(op)
    live = live_container(settings, deployment, command)
    if live is None:
        return failed("container_not_running")
    image, command_line, mounts_seen = live
    state_dir = str(Path(deployment.state).parent)
    sources = {destination: source for destination, (source, _) in mounts_seen.items()}
    runs = Path(sources[state_dir]) / lead_run.RUNS
    if args[0] == "run":
        # An API lead runs in the live container itself, whose sandbox holds no write credential.
        try:
            done = lead_run.finish(
                agent=agent, fire=args[2], command=command, podman=settings.podman,
                container=deployment.container_name, entrypoint=command_line,
                config_target=deployment.config_target, config_source=Path(sources[deployment.config_target]),
                folder=runs, runs_target=f"{state_dir}/{lead_run.RUNS}", bot=leads.bot,
                ask=ask or (lead_run.bot_ask(leads.bot, settings.region, agent) if leads.bot else _no_bot))
        except lead_run.Refused as refused:
            return failed(refused.code, **refused.detail)
        return _published(s3, settings, build, agent, op, cadence(op, leads.check_minutes), now, event, failed, done)
    uid, gid = (identity or account)(deployment.account)
    # One ramfs per unit instance: systemd never runs two copies of one instance, so a check and a fire can never
    # unmount each other's credentials mid-write, and the instance's own stop hook empties only its own.
    directory = credential_dir(agent, op)
    name = container(agent, op)
    if not remove_container(command, settings.podman, name):
        return failed("stale_container")
    try:
        secret_files.write(directory, leads.secrets, resolve, uid=uid, gid=gid, mounts=mounts, mount=mount)
    except secret_files.Refused as error:
        left = secret_files.remove(directory, mounts=mounts, release=release)
        return failed("credentials_unavailable", detail="; ".join([str(error), *left])[:200])
    try:
        # --timeout makes conmon kill the container itself: a killed client or unit never leaves it running.
        argv = [settings.podman, "run", "--rm", f"--name={name}", f"--timeout={RUN_TIMEOUT_S}", "--pull=never",
                f"--network={network.BRIDGE}", "--read-only",
                "--cap-drop=all", "--security-opt=no-new-privileges",
                f"--userns=auto:uidmapping={deployment.image_uid}:{uid}:1,gidmapping={deployment.image_uid}:{gid}:1",
                f"--volume={sources[state_dir]}:{state_dir}:rw",
                f"--volume={sources[deployment.config_target]}:{deployment.config_target}:ro",
                f"--volume={directory}:{LEAD_MOUNT}:ro",
                # As the live Quadlet does: each credential is found only through its NAME_FILE variable.
                *(f"--env={k}={v}" for k, v in secret_files.file_bindings(list(leads.secrets), LEAD_MOUNT).items()),
                f"--entrypoint={json.dumps(command_line)}", image, "lead", *args, "--config", deployment.config_target]
        try:
            result: subprocess.CompletedProcess[str] | None = command(argv, timeout=RUN_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            result = None
    finally:
        cleanup = [] if remove_container(command, settings.podman, name) else ["the lead container was not removed"]
        cleanup += secret_files.remove(directory, mounts=mounts, release=release)
    if cleanup:
        return failed("credential_cleanup_failed", detail="; ".join(cleanup)[:200], timed_out=result is None)
    if result is None:
        return failed("lead_timeout")
    fields: dict[str, object] = {}
    findings: list[dict[str, str]] = []
    started: list[str] = []
    if args[0] == "check":
        # Agens writes a start file before any read that can fail, so starts are dispatched whatever the check's own
        # exit: a failed read of a track never holds back an approved run.
        started, unstarted = lead_run.dispatch(runs, agent, command, swap_root=Path(deployment.root))
        fields = {"runs_started": started}
        # The leads record is written whatever the check's exit, so a failed check still shows where each run stands.
        try:
            published_runs(s3, settings, agent, leads.check_minutes, runs, now)
        except lead_run.Refused as refused:
            return failed(refused.code, **refused.detail, runs_started=started)
        except Exception as error:  # noqa: BLE001 - reported by reason code, never with its text
            return failed("lead_ledger_publish_failed", error_type=type(error).__name__, runs_started=started)
        if unstarted:
            # The check's own exit and Agens's lines stay on the line: a failed dispatch never hides why the check failed.
            return failed("run_dispatch_failed", detail="; ".join(unstarted)[:200], runs_started=started,
                          exit_code=result.returncode, agens=agens_line(result.stdout),
                          agens_warnings=agens_warnings(result.stdout))
    if result.returncode != 0:
        return failed("lead_failed", exit_code=result.returncode, agens=agens_line(result.stdout),
                      agens_warnings=agens_warnings(result.stdout), **fields)
    if args[0] == "check":
        idle = idle_tracks(result.stdout)
        if idle is None:
            return failed("lead_tracks_unread", runs_started=started)
        fields["tracks_idle"] = idle
        findings = [{"key": "track_idle", "detail": track} for track in idle]
    return _published(s3, settings, build, agent, op, leads.check_minutes, now, event, failed, fields, findings)


def idle_tracks(stdout: str) -> list[str] | None:
    """The tracks with open items and no live lead, from the check's last line; None when that line is not there.

    Agens ends `lead check` with `lead_tracks`: each listed track, whether a fire holds it, and its open sub-issues
    (an unreadable count is null and fails the check, so a check that exits 0 has every count)."""
    line = agens_line(stdout)
    rows = line.get("tracks") if line is not None and line.get("event") == "lead_tracks" else None
    if not isinstance(rows, list):
        return None
    idle: list[str] = []
    for row in cast(list[object], rows):
        if not isinstance(row, dict):
            return None
        entry = cast(dict[str, object], row)
        track, live, items = entry.get("track"), entry.get("live"), entry.get("open_items")
        if not isinstance(track, str) or type(live) is not bool or type(items) is not int or items < 0:
            return None
        if items and not live:
            idle.append(track)
    return idle


def ledger_id(agent: str) -> str:
    return f"{agent}-leads"


def published_runs(s3: slot.ObjectStore, settings: Settings, agent: str, minutes: int, runs: Path,
                   now: datetime) -> None:
    """Write `<agent>-leads/latest.json`: one row per lead run (lead_run.ledger), for the console's work-in-flight
    page beside the issue ledger's rows. Current state only; the run folder is its one home."""
    rows = lead_run.ledger(runs, agent, now.timestamp())
    document = {"schema_version": 1, "agent": agent, "generated_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "cadence_minutes": minutes, "rows": rows}
    s3.put_object(Bucket=settings.bucket, Key=settings.check_path(f"{ledger_id(agent)}/latest.json"),
                  Body=json.dumps(document, sort_keys=True).encode(), ContentType="application/json")


def _no_bot(_: dict[str, object]) -> dict[str, object]:
    return {"outcome": "refused", "reason": "lead_bot_not_configured"}


def _published(s3: slot.ObjectStore, settings: Settings, build: BuildEnvelope, agent: str, op: str, minutes: int,
               now: datetime, event: dict[str, object],
               failed: Callable[..., tuple[int, dict[str, object]]],
               fields: dict[str, object],
               findings: list[dict[str, str]] | None = None) -> tuple[int, dict[str, object]]:
    from .publish_agens_health import publish_envelope

    try:
        envelope = build(check_id=check_id(agent, op), label=label(agent, op), status="ok",
                         summary=f"{label(agent, op)}: {op} done", cadence_minutes=minutes,
                         findings=[{"key": "op", "detail": op}, *(findings or [])], now=now)
        publish_envelope(s3, settings, check_id(agent, op), envelope)
    except Exception as error:  # noqa: BLE001 - reported by reason code, never with its text
        return failed("publish_failed", error_type=type(error).__name__)
    return 0, {**event, "outcome": "ok", "published": True, **fields}


def account(name: str) -> tuple[int, int]:
    entry = pwd.getpwnam(name)
    return entry.pw_uid, entry.pw_gid


def main(argv: list[str] | None = None, *, s3: slot.ObjectStore | None = None) -> int:
    from . import context as ctx
    from . import slot
    from .publish_agens_health import load_builder
    from .settings import Settings

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--agent", required=True)
    parser.add_argument("--op", required=True)
    parser.add_argument("--cleanup", action="store_true",
                        help="the unit's stop hook: remove this instance's credential ramfs, even after a killed run")
    args = parser.parse_args(argv)
    settings, agents = Settings.load(args.config)
    # The instance name reaches this command unchecked by systemd: only a valid agent and operation name a directory.
    if not ctx.AGENT.fullmatch(args.agent) or not OP.fullmatch(args.op):
        parser.refuse("an agent name and a lead operation are required")
    # Cleanup reads nothing of the agent's settings: the container name and the credential root are fixed, so a stop
    # hook still removes both after a deploy took the agent, or its leads, out of the config the unit names.
    if args.cleanup:
        # The container goes first, so nothing holds the credentials when they are removed.
        failed = [] if remove_container(slot.run_command, settings.podman, container(args.agent, args.op)) \
            else ["the lead container was not removed"]
        failed += secret_files.remove(credential_dir(args.agent, args.op),
                                      release=partial(secret_files.unmount, binary=settings.umount))
        print(json.dumps({"event": "agent_lead_cleanup", "agent": args.agent, "op": args.op,
                          "outcome": "failed" if failed else "ok", "reasons": failed}, sort_keys=True))
        return 1 if failed else 0
    deployment = agents.get(args.agent)
    if deployment is None or deployment.leads is None:
        parser.refuse("a live agent with leads is required")
    status, line = run(settings=settings, agent=args.agent, op=args.op, deployment=deployment,
                       command=slot.run_command, resolve=partial(secret_files.ssm_secret, region=settings.region),
                       mount=partial(secret_files.mount_ramfs, binary=settings.mount),
                       release=partial(secret_files.unmount, binary=settings.umount),
                       s3=s3 or slot.s3_client(settings.region), build=load_builder(), now=datetime.now(timezone.utc))
    if status:
        from . import failure_page
        from .publish_agens_health import publish_failure

        check, cadence, title = failure_page.identity(settings, agents, args.agent, "lead", None, op=args.op)
        line["failure_published"] = publish_failure(s3 or slot.s3_client(settings.region), settings, load_builder(),
                                                    check_id=check, label=title, cadence_minutes=cadence, line=line,
                                                    now=datetime.now(timezone.utc))
    print(json.dumps(line, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
