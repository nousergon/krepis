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

import fcntl
import json
import os
import pwd
import re
import subprocess
import tempfile
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, cast

from krepis.safe_arguments import ArgumentParser
from krepis.strict_config import json_document

from . import lead_run, network, secret_files, swap
from .job import agens_line, agens_warnings

if TYPE_CHECKING:
    from . import slot
    from .image import Runner
    from .publish_agens_health import BuildEnvelope
    from .settings import LiveSettings, Settings

#: Where the lead's credential files appear in its container (and only there).
LEAD_MOUNT = "/run/agent-lead-secrets"
#: `check`, `fire-<track issue number>`, or `run-<id>` (an API lead run or approved write).
OP = re.compile(rf"check|fire-([1-9][0-9]{{0,8}})|run-({lead_run.FIRE.pattern}|{lead_run.PROPOSAL.pattern})")
#: A fire answers once its session exists; a check reads a few pages of comments per running fire.
RUN_TIMEOUT_S = 4 * 60
#: Per track, the newest open item time and fired_at at the track's last fire, under the agent's state folder.
FIRES = "lead-fires.json"
#: Item times for the latest check's track_idle findings, passed to the separate fire units.
IDLE_ITEMS = "lead-idle-items.json"


#: A run's own envelope is written only when a run ends, which may be days apart: it is never stale before then.
RUN_CADENCE_MINUTES = 7 * 24 * 60


def is_run(op: str) -> bool:
    match = OP.fullmatch(op)
    return match is not None and match.group(2) is not None


def _is_write(op: str) -> bool:
    return op.startswith("run-") and lead_run.PROPOSAL.fullmatch(op[4:]) is not None


def check_id(agent: str, op: str = "check") -> str:
    """The check a unit instance publishes under. A run has its own, so the next five-minute check's ok never
    covers a run that failed: the failure stays up until a later run of that agent ends well."""
    return f"agent-lead-run-{agent}" if is_run(op) else f"agent-lead-{agent}"


def check_timer(agent: str) -> str:
    """The unit that runs an agent's `lead check` on its schedule."""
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
    state_dir = str(Path(deployment.state).parent)
    if _is_write(op):
        # The live unit binds state at the same path on the host and in the container. A write needs only state.
        image, command_line = "", []
        state_root, config_source = Path(state_dir), Path(deployment.config_target)
    else:
        live = live_container(settings, deployment, command)
        if live is None:
            if op == "check":
                with swap.in_progress(Path(deployment.root)) as swapping:
                    if swapping:
                        return 0, {**event, "outcome": "skipped", "reason": "swap_in_progress"}
            return failed("container_not_running")
        image, command_line, mounts_seen = live
        sources = {destination: source for destination, (source, _) in mounts_seen.items()}
        state_root, config_source = Path(sources[state_dir]), Path(sources[deployment.config_target])
    runs = state_root / lead_run.RUNS
    findings: list[dict[str, str]] = []
    if args[0] == "run":
        def trace(folder: int) -> None:
            if leads.traces is not None:
                error = lead_run.upload_trace(folder, args[2], s3, leads.traces,
                                              now.astimezone(timezone.utc).date().isoformat())
                if error:
                    event[lead_run.TRACE_UPLOAD_ERROR] = error
                    findings.append({"key": lead_run.TRACE_UPLOAD_ERROR, "detail": error})

        # Only an API lead runs in the live container itself, whose sandbox holds no write credential.
        try:
            done = lead_run.finish(
                agent=agent, fire=args[2], command=command, podman=settings.podman,
                container=deployment.container_name, entrypoint=command_line,
                config_target=deployment.config_target, config_source=config_source,
                folder=runs, runs_target=f"{state_dir}/{lead_run.RUNS}", bot=leads.bot,
                ask=ask or (lead_run.bot_ask(leads.bot, settings.region, agent) if leads.bot else _no_bot),
                apply=leads.apply, trace=trace)
        except lead_run.Refused as refused:
            return failed(refused.code, **refused.detail)
        return _published(s3, settings, build, agent, op, cadence(op, leads.check_minutes), now, event, failed, done,
                          findings)
    # Snapshot before starting the fire: another check may see the new lead live or a later item update.
    pending = _fires(state_root / IDLE_ITEMS if args[0] == "fire" else None)
    if pending is None:
        return failed("lead_idle_items_unread")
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
                f"--volume={state_root}:{state_dir}:rw",
                f"--volume={config_source}:{deployment.config_target}:ro",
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
    rows = fires = None
    started: list[str] = []
    if args[0] == "check":
        # Agens writes a start file before any read that can fail, so starts are dispatched whatever the check's own
        # exit: a failed read of a track never holds back an approved run.
        started, unstarted = lead_run.dispatch(runs, agent, command, swap_root=Path(deployment.root),
                                               units=leads.units)
        fields = {"runs_started": started}
        if result.returncode == 0 and not unstarted:
            rows = track_rows(result.stdout)
            fires = _fires(state_root / FIRES)
        # The leads record is written whatever the check's exit, so a failed check still shows where each run stands.
        try:
            published_runs(s3, settings, agent, leads.check_minutes, runs, now, rows if fires is not None else None)
        except lead_run.Refused as refused:
            return failed(refused.code, **refused.detail, runs_started=started)
        except Exception as error:  # noqa: BLE001 - reported by reason code, never with its text
            return failed("lead_ledger_publish_failed", error_type=type(error).__name__, runs_started=started)
        if unstarted:
            # The check's own exit and Agens's lines stay on the line: a failed dispatch never hides why the check failed.
            return failed("run_dispatch_failed", detail="; ".join(unstarted)[:200], runs_started=started,
                          exit_code=result.returncode, agens=_failure_line(result.stdout),
                          agens_warnings=agens_warnings(result.stdout))
    if result.returncode != 0:
        return failed("lead_failed", exit_code=result.returncode, agens=_failure_line(result.stdout),
                      agens_warnings=agens_warnings(result.stdout), **fields)
    if args[0] == "check":
        if rows is None:
            return failed("lead_tracks_unread", runs_started=started)
        if fires is None:
            return failed("lead_fire_ledger_unread", runs_started=started)
        idle, skipped = _select_idle(rows, fires)
        wake = set(idle)
        try:
            _write_times(state_root / IDLE_ITEMS, {
                track: newest for track, _, _, newest, _, _ in rows if track in wake
            })
        except OSError as error:
            return failed("lead_idle_items_write_failed", error_type=type(error).__name__, runs_started=started)
        fields["tracks_idle"] = idle
        fields["tracks_seen"] = len(rows)
        fields["tracks_woken"] = len(idle)
        fields["tracks_skipped"] = skipped
        findings = [{"key": "track_idle", "detail": track} for track in idle]
    else:
        line = agens_line(result.stdout)
        if line is None:
            return failed("lead_fire_unread")
        event_name = line.get("event")
        if event_name != "lead_fired":
            if isinstance(event_name, str) and event_name:
                return failed("lead_fire_failed", agens=line)
            return failed("lead_fire_unread")
        track = line.get("track")
        if not isinstance(track, str) or not track.endswith(f"#{args[2]}"):
            return failed("lead_fire_unread")
        newest, _ = pending.get(track, (None, None))
        try:
            if not _record_fire(state_root, track, newest, _time_text(now)):
                return failed("lead_fire_ledger_unread")
        except OSError as error:
            return failed("lead_fire_ledger_write_failed", error_type=type(error).__name__)
    return _published(s3, settings, build, agent, op, leads.check_minutes, now, event, failed, fields, findings)


#: Track, live, open item count, newest item time as sent and parsed, and the original lead_tracks entry.
TrackRow = tuple[str, bool, int, str | None, datetime | None, dict[str, object]]
ISSUE_REF = re.compile(r"[A-Za-z0-9-]+/[A-Za-z0-9_.-]+#[1-9][0-9]*")


def _parse_time(value: object) -> tuple[bool, datetime | None]:
    """An ISO time in UTC, or null; an unreadable value is refused, not read as no time."""
    if value is None:
        return True, None
    if not isinstance(value, str):
        return False, None
    try:
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return True, parsed.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        return False, None


def _time_text(value: datetime) -> str:
    at = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    return at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _time_value(value: object) -> tuple[bool, str | None]:
    """A ledger time as ISO text or null; an unreadable value is refused."""
    if value is None:
        return True, None
    if isinstance(value, datetime):
        return True, _time_text(value)
    if not isinstance(value, str):
        return False, None
    ok, _ = _parse_time(value)
    return (True, value) if ok else (False, None)


def _failure_line(stdout: str) -> dict[str, object] | None:
    """Keep unvalidated track details out of the journal on a failed check."""
    line = agens_line(stdout)
    return {"event": "lead_tracks"} if line is not None and line.get("event") == "lead_tracks" else line


def track_rows(stdout: str) -> list[TrackRow] | None:
    """The check's lead_tracks rows, or None when the line or any row's count or time is unreadable."""
    try:
        line = json_document(stdout.strip().splitlines()[-1])
    except (IndexError, ValueError, RecursionError):
        return None
    if not isinstance(line, dict):
        return None
    summary = cast(dict[str, object], line)
    rows = summary.get("tracks") if summary.get("event") == "lead_tracks" else None
    if not isinstance(rows, list):
        return None
    parsed: list[TrackRow] = []
    seen: set[str] = set()
    for row in cast(list[object], rows):
        if not isinstance(row, dict):
            return None
        entry = cast(dict[str, object], row)
        track, live, items = entry.get("track"), entry.get("live"), entry.get("open_items")
        if not isinstance(track, str) or type(live) is not bool or type(items) is not int or items < 0:
            return None
        if not ISSUE_REF.fullmatch(track) or track in seen or "newest_item_at" not in entry:
            return None
        seen.add(track)
        newest = entry["newest_item_at"]
        ok, when = _parse_time(newest)
        if not ok:
            return None
        parsed.append((track, live, items, newest if isinstance(newest, str) else None, when, entry))
    return parsed


#: A track's last fire: newest open item time as reported then (None when unknown), and when it fired.
FireEntry = tuple[str | None, str | None]


def _parse_fire(value: object) -> tuple[bool, FireEntry]:
    """One fire ledger entry, old string-only entries included; False when any time is unreadable."""
    if isinstance(value, Mapping):
        entry = cast(Mapping[object, object], value)
        ok_newest, newest = _time_value(entry.get("newest_item_at"))
        ok_fired, fired = _time_value(entry.get("fired_at"))
        if not ok_newest or not ok_fired:
            return False, (None, None)
        return True, (newest, fired)
    ok, newest = _time_value(value)
    if not ok:
        return False, (None, None)
    return True, (newest, None)


def _fires(source: object) -> dict[str, FireEntry] | None:
    """The fire ledger as track -> (newest item time, fired at) at its last fire, or None when unreadable."""
    if source is None:
        return {}
    if isinstance(source, (str, Path)):
        try:
            fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, encoding="utf-8") as data:
                source = cast(object, json.load(data))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            return None
        if isinstance(source, dict):
            ledger = cast(dict[str, object], source)
            if isinstance(ledger.get("tracks"), dict):
                source = ledger["tracks"]
    if not isinstance(source, Mapping):
        return None
    fires: dict[str, FireEntry] = {}
    for track, value in cast(Mapping[object, object], source).items():
        if not isinstance(track, str):
            return None
        ok, entry = _parse_fire(value)
        if not ok:
            return None
        fires[track] = entry
    return fires


def _write_times(path: Path, times: dict[str, object]) -> None:
    # The container can plant links in its state folder. Create a fresh file exclusively and replace the name.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
        try:
            json.dump(times, output, sort_keys=True)
            output.write("\n")
            output.flush()
            os.replace(output.name, path)
        finally:
            Path(output.name).unlink(missing_ok=True)


def _record_fire(folder: Path, track: str, newest: str | None, fired_at: str) -> bool:
    """Different fire units may finish together. Lock the directory across the ledger's read and replace."""
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        fires = _fires(folder / FIRES)
        if fires is None:
            return False
        fires[track] = (newest, fired_at)
        _write_times(folder / FIRES, {
            name: {"newest_item_at": entry[0], "fired_at": entry[1]} for name, entry in fires.items()
        })
        return True
    finally:
        os.close(fd)


def _select_idle(rows: list[TrackRow], fires: dict[str, FireEntry]) -> tuple[list[str], int]:
    """The tracks to wake and how many idle tracks were skipped because no open item changed since their last fire."""
    idle: list[str] = []
    skipped = 0
    for track, live, items, _, when, _ in rows:
        if not items or live:
            continue
        if track not in fires:
            idle.append(track)
            continue
        newest, fired = fires[track]
        _, threshold = _parse_time(newest if newest is not None else fired)
        if when is not None and (threshold is None or when > threshold):
            idle.append(track)
        else:
            skipped += 1
    return idle, skipped


def idle_tracks(stdout: str, fires: object = None, **aliases: object) -> list[str] | None:
    """The tracks with open items and no live lead whose items changed since the track's last fire, or that have
    never been fired; None when the lead_tracks line, a count or a newest item time is unreadable.

    Agens ends `lead check` with `lead_tracks`: each listed track, whether a fire holds it, its open sub-issues, and
    the newest open item's `updated_at` (null when there is none)."""
    if fires is None:
        for name in ("ledger", "last_fired", "fired", "last_fires", "fire_ledger"):
            if name in aliases:
                fires = aliases.pop(name)
                break
    if aliases:
        raise TypeError(f"unexpected keyword arguments: {', '.join(sorted(aliases))}")
    rows = track_rows(stdout)
    if rows is None:
        return None
    recorded = _fires(fires)
    if recorded is None:
        return None
    return _select_idle(rows, recorded)[0]


def _track_time(value: object) -> datetime | None:
    ok, parsed = _parse_time(value)
    if not ok:
        raise lead_run.Refused("lead_tracks_unread")
    return parsed


def _stuck_items(stuck: object) -> list[tuple[str, datetime]]:
    """The complete stuck item updates in a series; a missing item or time gives no entry."""
    if not isinstance(stuck, list):
        raise lead_run.Refused("lead_tracks_unread")
    result: list[tuple[str, datetime]] = []
    seen: set[str] = set()
    for raw in cast(list[object], stuck):
        if not isinstance(raw, dict):
            raise lead_run.Refused("lead_tracks_unread")
        target = cast(dict[str, object], raw)
        item, updated = target.get("item"), _track_time(target.get("updated_at"))
        if item is not None and (not isinstance(item, str) or not ISSUE_REF.fullmatch(item)):
            raise lead_run.Refused("lead_tracks_unread")
        if item is None or updated is None:
            continue
        if item in seen:
            raise lead_run.Refused("lead_tracks_unread")
        seen.add(item)
        result.append((item, updated))
    return result


def _stuck(entries: list[tuple[str, datetime]], track: str, fire: str, ended: str,
           now: datetime) -> list[dict[str, object]]:
    """The items given to this run as stuck, still unmoved eight hours after its recorded end."""
    end = datetime.fromisoformat(ended)
    return [{"kind": "stuck", "item": f"{track} {item} {fire}", "since": ended}
            for item, updated in entries if updated <= end and now - end >= timedelta(hours=8)]


def _attention(rows: list[dict[str, object]], tracks: list[TrackRow], now: datetime) -> list[dict[str, object]]:
    """Join lead_tracks to the console's run snapshot by fire. Only an explicit null series means no series."""
    runs = {row["fire"]: row for row in rows}
    result: list[dict[str, object]] = []
    for track, live, items, _, _, entry in tracks:
        series = entry.get("series", entry)
        if series is None:
            since = _track_time(entry.get("no_series_since"))
            if not live and items and since and now - since >= timedelta(days=1):
                result.append({"kind": "none", "item": track, "since": entry["no_series_since"]})
            continue
        if not isinstance(series, dict):
            raise lead_run.Refused("lead_tracks_unread")
        details = cast(dict[str, object], series)
        for field, expected in (("state", str), ("waiting", bool), ("wait_reason", str)):
            if details.get(field) is not None and not isinstance(details[field], expected):
                raise lead_run.Refused("lead_tracks_unread")
        for name in ("last_fire", "fire"):
            value = details.get(name)
            if value is not None and (not isinstance(value, str) or not lead_run.FIRE.fullmatch(value)):
                raise lead_run.Refused("lead_tracks_unread")
        expires = _track_time(details.get("expires_at"))
        lead_run.run_counts(details.get("run"), details.get("runs"), "lead_tracks_unread")
        stuck = _stuck_items(details["stuck"]) if "stuck" in details else []
        if live or details.get("state") in ("running", "waiting") or details.get("waiting") \
                or details.get("wait_reason"):
            continue
        fire = details.get("last_fire", details.get("fire"))
        if not isinstance(fire, str):
            continue
        run = runs.get(fire)
        if run is None or run["track"] is None:
            continue
        if run["track"] != track:
            raise lead_run.Refused("lead_tracks_unread")
        if run["ended"] is None:
            continue
        ended = str(run["ended"])
        key = f"{track} {fire}"
        reason = run["reason"]
        if run["step"] == "stopped" and reason == lead_run.LOST_UNIT:
            continue
        if run["step"] == "stopped" and isinstance(reason, str) and reason != lead_run.UNKNOWN_OUTCOME:
            result.append({"kind": "failed", "item": key, "since": ended, "what": reason})
        if items:
            number = details["run"] if "run" in details else run["run"]
            limit = details["runs"] if "runs" in details else run["runs"]
            number, limit = lead_run.run_counts(number, limit, "lead_tracks_unread")
            if number is not None and number == limit:
                result.append({"kind": "ended", "item": key, "since": ended})
            elif expires and now >= expires:
                result.append({"kind": "ended", "item": key, "since": details["expires_at"]})
        for need in cast(list[dict[str, str]], run["needs_person"]):
            result.append({"kind": "asks", "item": f"{track} {need['item']} {fire}",
                           "since": ended, "what": need["question"]})
        if items and stuck:
            result.extend(_stuck(stuck, track, fire, ended, now))
    return result


def ledger_id(agent: str) -> str:
    return f"{agent}-leads"


def published_runs(s3: slot.ObjectStore, settings: Settings, agent: str, minutes: int, runs: Path,
                   now: datetime, tracks: list[TrackRow] | None = None) -> None:
    """Publish the console ledger even on a failed check. Only a complete check can clear the job's rows."""
    def publish(name: str, entries: list[dict[str, object]]) -> None:
        document = {"schema_version": 1, "agent": agent, "generated_utc": _time_text(now),
                    "cadence_minutes": minutes, "rows": entries}
        s3.put_object(Bucket=settings.bucket, Key=settings.check_path(f"{ledger_id(agent)}/{name}.json"),
                      Body=json.dumps(document, sort_keys=True).encode(), ContentType="application/json")

    rows = lead_run.ledger(runs, agent, now.timestamp())
    publish("latest", rows)
    if tracks is not None:
        current = lead_run.ledger(runs, agent, now.timestamp(), keep=None)
        publish("rows", _attention(current, tracks, now))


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
        # What the run did stays on the line: the bot may already have changed issues.
        return failed("publish_failed", error_type=type(error).__name__, **fields)
    return 0, {**event, "outcome": "ok", "published": True, **fields}


def account(name: str) -> tuple[int, int]:
    entry = pwd.getpwnam(name)
    return entry.pw_uid, entry.pw_gid


def main(argv: list[str] | None = None, *, s3: slot.ObjectStore | None = None) -> int:
    from . import context as ctx
    from . import failure_page, slot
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
        if _is_write(args.op):
            return 0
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
    store, build = s3 or slot.s3_client(settings.region), load_builder()
    status, line = run(settings=settings, agent=args.agent, op=args.op, deployment=deployment,
                       command=slot.run_command, resolve=partial(secret_files.ssm_secret, region=settings.region),
                       mount=partial(secret_files.mount_ramfs, binary=settings.mount),
                       release=partial(secret_files.unmount, binary=settings.umount),
                       s3=store, build=build, now=datetime.now(timezone.utc))
    failure_page.publish_run_failure(status, line, settings=settings, agents=agents, agent=args.agent,
                                     unit="lead", op=args.op, s3=store, build=build)
    print(json.dumps(line, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
