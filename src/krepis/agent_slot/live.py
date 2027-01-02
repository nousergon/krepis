"""Podman and systemd adapter for health-gated promotion of the pinned, signed agent image."""
from __future__ import annotations

import json
import os
import pwd
import re
import shutil
import sqlite3
import subprocess
import time
from contextlib import closing
from pathlib import Path
from shlex import join
from typing import cast

from krepis.strict_config import json_document

from . import context, job, lead_run, network, secret_files, slot, swap, traces
from . import image as signed
from .image import Release, present
from .settings import ImagePin, Settings
from .settings import LiveSettings as LiveSettings


def _checked(run: slot.Runner, argv: list[str], timeout: float = 60) -> str:
    proc = run(argv, timeout=timeout)
    if proc.returncode:
        raise swap.Refused(f"{argv[0]} {argv[1]} exited {proc.returncode}")
    return proc.stdout.strip()


def object_file(path: Path) -> dict[str, object]:
    try:
        value: object = json_document(path.read_text())
    except (OSError, ValueError):
        return {}
    return cast(dict[str, object], value) if isinstance(value, dict) else {}


def ensure_image(record: dict[str, object], run: slot.Runner, *, settings: Settings, ref: str) -> None:
    """Verify that the benched image is present locally at the recorded digest (`Pull=never`)."""
    if not present(run, podman=settings.podman, reference=ref):
        raise swap.Refused("slot image is not local")
    digest = _checked(run, [settings.podman, "image", "inspect", "--format", "{{.Digest}}", ref])
    if digest != record["image_digest"]:
        raise swap.Refused("local image does not match the slot digest")


def process_health(path: Path, *, since: float, now: float, failed_before: int, freshness: int) -> str | None:
    row = object_file(path)
    at = row.get("updated")
    # Readings a shared dependency's restart can cause, or a slow start, are judged by how long they last (swap).
    if not isinstance(at, (float, int)) or at < since or now - at > freshness:
        return swap.Transient("no fresh health from candidate")
    if row.get("recovery_fenced"):
        return "candidate recovery is fenced"
    if row.get("connected") is not True:
        return swap.Transient("candidate disconnected")
    if row.get("inference_available") is not True:
        return swap.Transient("candidate inference unavailable")
    jobs = cast(dict[str, object], row.get("jobs") or {})
    failed = jobs.get("failed")
    if not isinstance(failed, int):
        return "candidate job counters missing"
    if failed > failed_before:
        return "candidate failed a live job"
    return None


def hook_command(python: str, module: str, *args: str) -> str:
    return join((python, "-I", "-m", f"krepis.agent_slot.{module}", *args))


#: The image hook's worst case (verify, then pull, by their own timeouts) plus the container's start.
# cosign version, two cosign checks, the pull, two presence checks, then the container start.
START_TIMEOUT_S = 2 * signed.VERIFY_TIMEOUT_S + signed.PULL_TIMEOUT_S + 4 * 60
#: How long the agent has after SIGTERM to end its running requests with a notice before podman kills it, and
#: systemd's own stop bound above that plus the secret cleanup. 12-27: systemd's 5 s fell under podman's default 10 s,
#: so every promotion recorded the old unit as failed ("State 'stop-sigterm' timed out") and could page.
STOP_TIMEOUT_S = 30
UNIT_STOP_TIMEOUT_S = STOP_TIMEOUT_S + 15


def quadlet(image: str, *, uid: int, gid: int, memory_max: int,
            tasks_max: int, config: Path, role: Path, deployment: LiveSettings, umount: str,
            image_spec: Path, refs: Path | None = None, targets: list[str] | None = None,
            proc_unmask: tuple[str, ...] = ()) -> str:
    """The live unit: the image by digest only, its config and role mounted read-only.

    It starts at boot (Quadlet's generator honours `[Install]`) and restarts after any exit.
    RestartSec x StartLimitBurst exceeds StartLimitIntervalSec, so automatic restarts alone never
    reach systemd's start-limit-hit, after which Restart= no longer applies. Before each start the
    image hook restores a pruned image, verified, so `Pull=never` never runs an unverified one;
    TimeoutStartSec covers that hook's pull and verify timeouts.

    The container joins Podman's default bridge network, so its loopback is its own. The guard unit's
    host firewall table denies it the host's own addresses and the metadata service; that covers every
    process in the container, the agent and any sandbox it starts. The unit is bound to the guard
    (`BindsTo=`): it does not start without it, and stops or restarts with it."""
    name, _, digest = image.rpartition("@")
    if not re.fullmatch(r"[^\s@]+", name) or not swap.DIGEST.fullmatch(digest) or memory_max <= 0 or tasks_max <= 0:
        raise swap.Refused("invalid image digest or qualified service limits")
    # The manifest's own /proc paths (slot.PROC_UNMASKABLE), the same ones its bench ran with.
    unmask = f"Unmask={':'.join(proc_unmask)}\n" if proc_unmask else ""
    bindings = ""
    stage = f"ExecStartPre={hook_command(deployment.python, 'image', 'ensure', str(image_spec))}\n"
    if refs is not None and targets:
        bindings = f"Volume={deployment.credential_dir}:{secret_files.MOUNT}:ro\n" + "".join(
            f"Environment={k}={v}\n" for k, v in secret_files.file_bindings(targets).items())
        start = hook_command(deployment.python, "secret_files", "write", str(refs))
        stop = hook_command(deployment.python, "secret_files", "remove", deployment.credential_dir, umount)
        stage += f"ExecStartPre={start}\nExecStopPost=-{stop}\n"
    return f"""[Unit]
Description={deployment.description}
After=network-online.target {network.GUARD_UNIT}
Wants=network-online.target
BindsTo={network.GUARD_UNIT}
StartLimitIntervalSec=300
StartLimitBurst=20

[Container]
Image={image}
Pull=never
ContainerName={deployment.container_name}
UserNS=auto:uidmapping={deployment.image_uid}:{uid}:1,gidmapping={deployment.image_uid}:{gid}:1
ReadOnly=true
NoNewPrivileges=true
DropCapability=all
{unmask}Network={network.BRIDGE}
# The container's output is the unit's own (systemd's journal), whatever the host's default log driver: a file driver
# would keep it from the journal and from any shipper that reads it. Passthrough needs no podman build tag.
LogDriver=passthrough
StopTimeout={STOP_TIMEOUT_S}
Volume={Path(deployment.state).parent}:{Path(deployment.state).parent}:rw
Volume={config}:{deployment.config_target}:ro
Volume={role}:{slot.ROLE_DIR}:ro
{bindings}
[Service]
{stage}Restart=always
RestartSec=30
TimeoutStartSec={START_TIMEOUT_S}
TimeoutStopSec={UNIT_STOP_TIMEOUT_S}
MemoryMax={memory_max}
TasksMax={tasks_max}
UMask=0077

[Install]
WantedBy=multi-user.target
"""


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w") as output:
        output.write(text)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temp, path)


def never_installed(root: Path, deployment: LiveSettings) -> bool:
    """Whether no release was ever promoted or pending under `root` and no unit of the agent exists: it is set up
    here but was never switched on, so nothing is expected to run."""
    state = swap.read_pointer(root)
    if state.get("current") is not None or state.get("pending"):
        return False
    return not any(path.exists() for path in (Path(deployment.bundle_unit), Path(deployment.quadlet_path),
                                              root / "bundle-unit.service"))


def preserve_bundle(root: Path, unit: Path) -> None:
    """Snapshot the immediately previous bundle on every bundle-owned migration."""
    state = swap.read_pointer(root)
    backup = root / "bundle-unit.service"
    if state.get("current") is None and not state.get("pending"):
        if not unit.is_file():
            raise swap.Refused("original bundle unit is missing")
        atomic_text(backup, unit.read_text())
    elif not backup.is_file():
        raise swap.Refused("retained bundle rollback unit is missing")


def committed_hold(repo: Path, commit: object, *, ref: str, path: str, run: slot.Runner = slot.run_command) -> bool:
    """Both the newest fetched main and the passed candidate can freeze promotion."""
    refs = [ref]
    if isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit):
        refs.append(commit)
    for ref in refs:
        found = _checked(run, ["git", "-C", str(repo), "ls-tree", "--name-only",
                               ref, "--", path])
        if found:
            return True
    return False


def backup_state(source: Path, destination: Path, required_tables: tuple[str, ...]) -> None:
    """Validate and copy an existing SQLite database without modifying it."""
    if not source.is_file():
        raise ValueError("existing state database required")
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not set(required_tables).issubset(tables):
            raise ValueError("unrecognized state database schema")
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("source integrity failed")
        fd = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        try:
            with closing(sqlite3.connect(destination)) as target:
                db.backup(target)
                if target.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise ValueError("backup integrity failed")
        except Exception:
            destination.unlink(missing_ok=True)
            raise


class BoxRuntime:
    def __init__(self, root: Path, repo: Path, *, agent: str, settings: Settings,
                 deployment: LiveSettings, run: slot.Runner = slot.run_command) -> None:
        self.root, self.repo, self.run = root, repo, run
        self.agent, self.settings, self.deployment = agent, settings, deployment
        self.health_path = Path(deployment.state + ".health.json")
        self.failed_before = 0
        #: The slot's verification cache: a digest it verified is not verified again.
        self.verified = Path(settings.state_root) / agent / "verified"

    def prepare(self, record: dict[str, object], release: Release) -> None:
        """Stage `<root>/rel-<inputs>/`: the config, the role and the unit, from the slot's commit
        and the release deployed now; refused unless they hash to the benched inputs."""
        if not Path(self.deployment.generator).is_file():
            raise swap.Refused("pinned Quadlet generator is not installed")
        first = self.first_install()
        image = str(record["image"])
        context.require_release(self.repo, str(record["ops_sha"]), self.settings.config_folder, release.id)
        defaults = context.shared_defaults(self.settings.layout, self.settings.config_folder,
                                           directory=release.directory, source=(self.repo, release.id))
        ensure_image(record, self.run, settings=self.settings, ref=image)
        image_dir = swap.release_dir(self.root, f"rel:{record['inputs_sha256']}")
        image_dir.mkdir(exist_ok=True)
        staged = image_dir / "ctx"
        for old in (staged, image_dir / "role"):
            if old.exists():
                shutil.rmtree(old)
        inputs = context.stage(self.repo, str(record["ops_sha"]), self.agent, staged, self.settings.layout,
                               role=release.role, digest=str(record["image_digest"]), defaults=defaults,
                               units=release.units)
        if inputs["agent_inputs_sha256"] != record["inputs_sha256"]:
            raise swap.Refused("slot inputs differ from the candidate source")
        config = context.config_document((staged / "config.json").read_bytes())
        role = image_dir / "role"
        os.replace(staged / "role", role)
        shutil.rmtree(staged)
        manifest = slot.slot_manifest(self.repo, str(record["ops_sha"]), self.agent, self.settings.layout, defaults)
        if not isinstance(config.get("health_path"), str):
            raise swap.Refused("candidate config has no health_path")
        self.health_path = Path(cast(str, config["health_path"]))
        jobs = cast(dict[str, object], object_file(self.health_path).get("jobs") or {})
        self.failed_before = int(cast(int, jobs.get("failed") or 0))
        try:
            config = slot.pin_role(config, role, traced=manifest.traces)
        except ValueError as error:
            raise swap.Refused(str(error)) from None
        swap.atomic_json(image_dir / "config.json", config)
        # The bind-mounted config has no secrets. The mapped user must be able to read it.
        (image_dir / "config.json").chmod(0o644)
        memory_max, tasks_max = self._limits(first)
        try:
            identity = pwd.getpwnam(self.deployment.account)
        except KeyError:
            raise swap.Refused("the agent's account does not exist on this host") from None
        if manifest.traces is not None:
            traces.prepare(self.deployment, manifest.traces, uid=identity.pw_uid, gid=identity.pw_gid)
        self._stage_timers(image_dir, manifest.jobs)
        parameter_refs = {**manifest.secrets, **manifest.live_secrets}
        # Names only: the unit's ExecStartPre reads the values from SSM onto a ramfs.
        refs = image_dir / "secrets.json"
        swap.atomic_json(refs, {"dir": self.deployment.credential_dir, "uid": identity.pw_uid, "gid": identity.pw_gid,
                                "region": self.settings.region, "mount": self.settings.mount,
                                "parameters": parameter_refs})
        spec = image_dir / "image.json"
        swap.atomic_json(spec, signed.ensure_spec(release.pin, podman=self.settings.podman,
                                                  cosign=self.settings.cosign, cache=self.verified,
                                                  account=self.deployment.account,
                                                  uid=identity.pw_uid, gid=identity.pw_gid))
        content = quadlet(image, uid=identity.pw_uid, gid=identity.pw_gid,
                          memory_max=memory_max, tasks_max=tasks_max,
                          config=image_dir / "config.json", role=role,
                          deployment=self.deployment, umount=self.settings.umount, image_spec=spec, refs=refs, targets=list(parameter_refs),
                          proc_unmask=manifest.proc_unmask)
        atomic_text(image_dir / Path(self.deployment.quadlet_path).name, content)
        self._back_up(image_dir, first)

    def _stage_timers(self, image_dir: Path, jobs: dict[str, context.LiveJob]) -> None:
        """Recreate the `jobs` folder and write one timer for each job, checking each calendar before it writes, and the
        hourly one for the traces once any version has had a destination: what that one left still has to go."""
        timers = image_dir / "jobs"
        if timers.exists():
            shutil.rmtree(timers)
        timers.mkdir()
        for name, entry in jobs.items():
            # Checked here, before the live unit stops: activation's `enable` would refuse it after.
            if refusal := job.calendar_refusal(self.run, entry.calendar, daily=entry.rows is None):
                raise swap.Refused(refusal)
            atomic_text(timers / job.timer_name(self.agent, name), job.timer(self.agent, name, entry))
        if traces.notes(self.deployment).is_dir():
            atomic_text(timers / traces.timer_name(self.agent), traces.timer(self.agent))

    def _installed_timers(self) -> list[Path]:
        """The timers of whichever release is active."""
        installed = Path(self.deployment.job_timer_dir)
        return sorted([*installed.glob(job.timer_name(self.agent, "*")), *installed.glob(traces.timer_name(self.agent))])

    def _limits(self, first: bool) -> tuple[int, int]:
        """The declared limits, or those read from the running unit; a first install with neither is refused."""
        if self.deployment.limits is not None:
            return self.deployment.limits.memory_max, self.deployment.limits.tasks_max
        if first:
            raise swap.Refused("a first install needs live.limits: there is no running unit to take them from")
        caps = _checked(self.run, ["systemctl", "show", self.deployment.unit,
                                  "--property=MemoryMax,TasksMax"]).splitlines()
        limits = dict(line.split("=", 1) for line in caps if "=" in line)
        return int(limits["MemoryMax"]), int(limits["TasksMax"])

    def _back_up(self, image_dir: Path, first: bool) -> None:
        """Preserve the previous bundle and copy the state database into the staged directory."""
        bundle, retained = Path(self.deployment.bundle_unit), self.root / "bundle-unit.service"
        # An agent that began with a first install never had a bundle: once it has a current release and neither
        # unit exists, there is nothing to preserve. Without a current release a missing bundle still refuses.
        never_bundled = swap.read_pointer(self.root).get("current") is not None and not bundle.exists() \
            and not retained.exists()
        if not first and not never_bundled:
            preserve_bundle(self.root, bundle)
        # An earlier attempt at this release left its copy; `backup_state` never writes over a file.
        before = image_dir / "before.db"
        before.unlink(missing_ok=True)
        if not first:
            backup_state(Path(self.deployment.state), before, self.deployment.state_tables)
        elif Path(self.deployment.state).exists():
            # Left by an earlier first install that was taken off again; it may have stopped before its tables.
            # No release was ever kept, so a copy that cannot be made is no reason to refuse the next try.
            try:
                backup_state(Path(self.deployment.state), before, self.deployment.state_tables)
            except (ValueError, sqlite3.Error) as error:
                print(json.dumps({"event": "agent_first_install_backup", "outcome": "skipped",
                                  "reason": type(error).__name__}))

    def first_install(self) -> bool:
        """Whether the agent has never run here: no promoted release, and no unit of any kind. Its state folder must
        already exist (the host creates it, owned by the agent's account), because the unit mounts it."""
        if not never_installed(self.root, self.deployment):
            return False
        if not Path(self.deployment.state).parent.is_dir():
            raise swap.Refused("a first install needs the agent's state folder, owned by its account")
        return True

    def activate(self, release: str | None) -> None:
        source = (self.root / "bundle-unit.service" if release is None else
                  swap.release_dir(self.root, release) / Path(self.deployment.quadlet_path).name)
        if release is None and not source.exists() and not Path(self.deployment.bundle_unit).exists():
            # No retained bundle and no bundle unit: nothing ran before this agent's first release (a first install,
            # see `first_install`), so going back means taking the agent off again, never keeping a failed candidate.
            self._remove()
            return
        # Read the unit before stopping anything: a release without one must leave the running unit alone.
        try:
            unit = source.read_text()
        except FileNotFoundError:
            raise swap.UnitMissing(f"no unit file {source.name} for {release or 'the retained bundle'}") from None
        # The retained bundle has no jobs; a release's timers are those it staged.
        timers = {} if release is None else {
            path.name: path.read_text() for path in (swap.release_dir(self.root, release) / "jobs").glob("*.timer")}
        installed = Path(self.deployment.job_timer_dir)
        stale = [path for path in self._installed_timers() if path.name not in timers]
        if stale:
            _checked(self.run, ["systemctl", "disable", "--now", *(path.name for path in stale)])
        for path in stale:
            path.unlink()
        self._stop()
        if release is None:
            atomic_text(Path(self.deployment.bundle_unit), unit)
            Path(self.deployment.quadlet_path).unlink(missing_ok=True)
        else:
            atomic_text(Path(self.deployment.quadlet_path), unit)
            Path(self.deployment.bundle_unit).unlink(missing_ok=True)
        for name, text in timers.items():
            atomic_text(installed / name, text)
        _checked(self.run, ["systemctl", "daemon-reload"])
        self._start()
        if timers:
            _checked(self.run, ["systemctl", "enable", "--now", *sorted(timers)])

    def _stop(self) -> None:
        # systemctl(1) exits 5 for a unit that is not loaded: a first install has no unit to stop yet.
        # Above the unit's own stop bound, so a slow but normal stop is never cut off here.
        proc = self.run(["systemctl", "stop", self.deployment.unit], timeout=UNIT_STOP_TIMEOUT_S + 15)
        if proc.returncode not in (0, 5):
            raise swap.Refused(f"systemctl stop exited {proc.returncode}")

    def _remove(self) -> None:
        timers = self._installed_timers()
        if timers:
            _checked(self.run, ["systemctl", "disable", "--now", *(path.name for path in timers)])
        for path in timers:
            path.unlink()
        self._stop()
        Path(self.deployment.quadlet_path).unlink(missing_ok=True)
        _checked(self.run, ["systemctl", "daemon-reload"])
        # Best effort: systemd keeps listing a removed unit that failed, which would read as a live failure.
        _ = self.run(["systemctl", "reset-failed", self.deployment.unit], timeout=60)

    def _start(self) -> None:
        # daemon-reload can unload the stopped unit. ResetFailedUnit deliberately
        # does not load units, so resetting an inactive/unloaded one fails before start.
        if self.run(["systemctl", "is-failed", "--quiet", self.deployment.unit], timeout=60).returncode == 0:
            _checked(self.run, ["systemctl", "reset-failed", self.deployment.unit])
        # `systemctl start` waits for ExecStartPre, which may restore a pruned image, so wait
        # past the unit's own TimeoutStartSec: systemd, not this call, decides the start failed.
        _checked(self.run, ["systemctl", "start", self.deployment.unit], timeout=START_TIMEOUT_S + 60)

    def _active(self) -> bool:
        return self.run(["systemctl", "is-active", "--quiet", self.deployment.unit], timeout=60).returncode == 0

    def leads_running(self) -> int:
        """This agent's lead run units that are starting, running or stopping: each runs inside the live container.
        Refused when systemd cannot list them, so an unknown never counts as idle."""
        pattern = lead_run.unit(self.agent, "*")
        try:
            listed = _checked(self.run, ["systemctl", "list-units", "--all", "--plain", "--no-legend",
                                         "--state=activating,active,deactivating", pattern])
            # A run the dispatcher just started with --no-block can still be a queued start job, not yet activating.
            queued = _checked(self.run, ["systemctl", "list-jobs", "--plain", "--no-legend", pattern])
        except subprocess.TimeoutExpired:
            raise swap.Refused("lead_units_unread") from None
        units = {line.split()[0] for line in listed.splitlines() if line.strip()}
        units |= {line.split()[1] for line in queued.splitlines() if len(line.split()) > 1}
        return len(units)

    def ensure_running(self, pin: ImagePin) -> str | None:
        """The repair made to keep the live release running (a reason code), or None when its image
        is local and its unit active. Refused with a reason code when it cannot be repaired."""
        try:
            restored = signed.ensure(self.run, pin, podman=self.settings.podman, cosign=self.settings.cosign,
                                     cache=self.verified, runner_version=slot.runner_version())
        except signed.ImageRefused as refused:
            raise swap.Refused(refused.code) from None
        if self._active():
            return swap.LIVE_IMAGE_RESTORED if restored else None
        # `root` can reach a new machine without the unit files, which live in /etc: write them again from the release.
        release = cast("str | None", swap.read_pointer(self.root).get("current"))
        lost = release is not None and not Path(self.deployment.quadlet_path).is_file()
        try:
            if lost:
                self.activate(release)
            else:
                self._start()
        except (swap.Refused, subprocess.TimeoutExpired):
            raise swap.Refused(swap.LIVE_UNIT_NOT_RUNNING) from None
        if not self._active():
            raise swap.Refused(swap.LIVE_UNIT_NOT_RUNNING)
        return swap.LIVE_UNIT_RESTORED if lost else swap.LIVE_UNIT_RESTARTED

    def health(self, since: float) -> str | None:
        status = _checked(self.run, ["systemctl", "show", self.deployment.unit,
                                    "--property=ActiveState,SubState,Result,NRestarts"])
        row = dict(line.split("=", 1) for line in status.splitlines() if "=" in line)
        if row.get("ActiveState") != "active" or row.get("SubState") != "running":
            return "candidate unit is not running"
        if row.get("NRestarts") != "0" or row.get("Result") != "success":
            return "candidate unit crashed or restarted"
        return process_health(self.health_path, since=since, now=time.time(),
                              failed_before=self.failed_before, freshness=self.deployment.health_fresh_seconds)
