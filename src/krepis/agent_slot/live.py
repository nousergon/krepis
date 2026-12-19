"""Podman and systemd adapter for health-gated agent image promotion."""
from __future__ import annotations

import hashlib
import json
import os
import pwd
import re
import shutil
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from shlex import quote
from typing import BinaryIO, Protocol, cast

from . import context, secret_files, slot, swap
from .settings import Settings


@dataclass(frozen=True)
class LiveSettings:
    unit: str
    bundle_unit: str
    quadlet_path: str
    generator: str
    activation_config: str
    state: str
    root: str
    credential_dir: str
    python: str
    image_uid: int
    account: str
    container_name: str
    config_target: str
    description: str
    archive_prefix: str
    committed_hold: str
    installed_hold: str
    install_lock: str
    cadence: int
    health_fresh_seconds: int
    state_tables: tuple[str, ...] = ()


class Reader(Protocol):
    def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]: ...


def _checked(run: slot.Runner, argv: list[str], timeout: float = 60) -> str:
    proc = run(argv, timeout=timeout)
    if proc.returncode:
        raise swap.Refused(f"{argv[0]} {argv[1]} exited {proc.returncode}")
    return proc.stdout.strip()


def object_file(path: Path) -> dict[str, object]:
    try:
        value: object = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return cast(dict[str, object], value) if isinstance(value, dict) else {}


def ensure_image(record: dict[str, object], work: Path, s3: Reader, run: slot.Runner,
                 *, settings: Settings, deployment: LiveSettings, ref: str) -> None:
    """Use the local tested image, or load its hash-checked OCI archive from the bench."""
    if run([settings.podman, "image", "exists", ref], timeout=60).returncode:
        key = record.get("image_archive_key")
        digest = record.get("image_archive_sha256")
        if not isinstance(key, str) or not key.startswith(deployment.archive_prefix.rstrip("/") + "/") or not key.endswith("/image.oci.tar"):
            raise swap.Refused("slot image is not local and has no bench archive")
        if not isinstance(digest, str) or len(digest) != 64:
            raise swap.Refused("bench image has no archive hash")
        archive = work / "image.oci.tar"
        try:
            body = cast(BinaryIO, s3.get_object(Bucket=settings.bucket, Key=key)["Body"])
            try:
                with archive.open("wb") as output:
                    shutil.copyfileobj(body, output)
            finally:
                body.close()
            with archive.open("rb") as source:
                hasher = hashlib.sha256()
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    hasher.update(block)
                actual = hasher.hexdigest()
            if actual != digest:
                raise swap.Refused("bench image archive hash mismatch")
            _checked(run, [settings.podman, "load", "--input", str(archive)], timeout=600)
        finally:
            archive.unlink(missing_ok=True)
    loaded = _checked(run, [settings.podman, "image", "inspect", "--format", "{{.Digest}}", ref])
    if loaded != record["image_digest"]:
        raise swap.Refused("loaded image does not match the slot digest")


def process_health(path: Path, *, since: float, now: float, failed_before: int, freshness: int) -> str | None:
    row = object_file(path)
    at = row.get("updated")
    if not isinstance(at, (float, int)) or at < since or now - at > freshness:
        return None if now - since < 60 else "no fresh health from candidate"
    if row.get("recovery_fenced"):
        return "candidate recovery is fenced"
    if row.get("connected") is not True:
        return None if now - since < 60 else "candidate disconnected"
    if row.get("inference_available") is not True:
        return None if now - since < 60 else "candidate inference unavailable"
    jobs = cast(dict[str, object], row.get("jobs") or {})
    failed = jobs.get("failed")
    if not isinstance(failed, int):
        return "candidate job counters missing"
    if failed > failed_before:
        return "candidate failed a live job"
    return None


def quadlet(digest: str, *, uid: int, gid: int, memory_max: int,
            tasks_max: int, config: Path, image_repository: str, deployment: LiveSettings, umount: str,
            refs: Path | None = None, targets: list[str] | None = None) -> str:
    if not swap.DIGEST.fullmatch(digest) or memory_max <= 0 or tasks_max <= 0:
        raise swap.Refused("invalid digest or qualified service limits")
    bindings = stage = ""
    if refs is not None and targets:
        bindings = f"Volume={deployment.credential_dir}:{secret_files.MOUNT}:ro\n" + "".join(
            f"Environment={k}={v}\n" for k, v in secret_files.file_bindings(targets).items())
        tool = f"{quote(deployment.python)} -I -m krepis.agent_slot.secret_files"
        stage = (f"ExecStartPre={tool} write {quote(str(refs))}\n"
                 f"ExecStopPost=-{tool} remove {quote(deployment.credential_dir)} {quote(umount)}\n")
    return f"""[Unit]
Description={deployment.description}
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=300
StartLimitBurst=3

[Container]
Image={image_repository}@{digest}
Pull=never
ContainerName={deployment.container_name}
UserNS=auto:uidmapping={deployment.image_uid}:{uid}:1,gidmapping={deployment.image_uid}:{gid}:1
ReadOnly=true
NoNewPrivileges=true
DropCapability=all
Network=host
Volume={Path(deployment.state).parent}:{Path(deployment.state).parent}:rw
Volume={config}:{deployment.config_target}:ro
{bindings}
[Service]
{stage}Restart=on-failure
RestartSec=10
TimeoutStartSec=60
TimeoutStopSec=5
MemoryMax={memory_max}
TasksMax={tasks_max}
IPAddressDeny=127.0.0.1/32 ::1/128
UMask=0077

"""


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w") as output:
        output.write(text)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temp, path)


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
    def __init__(self, root: Path, repo: Path, s3: Reader, *, agent: str, settings: Settings,
                 deployment: LiveSettings, run: slot.Runner = slot.run_command) -> None:
        self.root, self.repo, self.s3, self.run = root, repo, s3, run
        self.agent, self.settings, self.deployment = agent, settings, deployment
        self.health_path = Path(deployment.state + ".health.json")
        self.failed_before = 0

    def prepare(self, record: dict[str, object]) -> None:
        if not Path(self.deployment.generator).is_file():
            raise swap.Refused("pinned Quadlet generator is not installed")
        repository = self.settings.image_repository(self.agent)
        ensure_image(record, self.root, self.s3, self.run, settings=self.settings,
                     deployment=self.deployment, ref=f"{repository}@{record['image_digest']}")
        image_dir = self.root / str(record["image_digest"]).replace(":", "-")
        image_dir.mkdir(exist_ok=True)
        # Stage pinned role files from the same git objects the slot built, never HEAD.
        staged = image_dir / "ctx"
        if staged.exists():
            shutil.rmtree(staged)
        inputs = context.stage(self.repo, str(record["ops_sha"]), self.agent, staged, self.settings.layout)
        if inputs["agent_inputs_sha256"] != record["inputs_sha256"]:
            raise swap.Refused("slot inputs differ from the candidate source")
        role = staged / self.agent / "role"
        if object_file(Path(self.deployment.activation_config)).get("enabled") is not True:
            raise swap.Refused("live agent is not activated")
        manifest = slot.slot_manifest(self.repo, str(record["ops_sha"]), self.agent, self.settings.layout)
        config = cast(dict[str, object], json.loads(context.show(self.repo, str(record["ops_sha"]), manifest.config)))
        if not isinstance(config.get("health_path"), str):
            raise swap.Refused("candidate config has no health_path")
        self.health_path = Path(cast(str, config["health_path"]))
        jobs = cast(dict[str, object], object_file(self.health_path).get("jobs") or {})
        self.failed_before = int(cast(int, jobs.get("failed") or 0))
        config.update(context_path="/etc/agent/role/CONTEXT.md",
                      context_sha256=hashlib.sha256((role / "CONTEXT.md").read_bytes()).hexdigest())
        policies = role / "pinned-policies.md"
        if policies.is_file():
            config.update(policy_context_path="/etc/agent/role/pinned-policies.md",
                          policy_context_sha256=hashlib.sha256(policies.read_bytes()).hexdigest())
        swap.atomic_json(image_dir / "config.json", config)
        # The bind-mounted config has no secrets. The mapped user must be able to read it.
        (image_dir / "config.json").chmod(0o644)
        caps = _checked(self.run, ["systemctl", "show", self.deployment.unit,
                                  "--property=MemoryMax,TasksMax"]).splitlines()
        limits = dict(line.split("=", 1) for line in caps if "=" in line)
        identity = pwd.getpwnam(self.deployment.account)
        parameter_refs = {**manifest.secrets, **manifest.live_secrets}
        # Names only: the unit's ExecStartPre reads the values from SSM onto a ramfs.
        refs = image_dir / "secrets.json"
        swap.atomic_json(refs, {"dir": self.deployment.credential_dir, "uid": identity.pw_uid, "gid": identity.pw_gid,
                                "region": self.settings.region, "mount": self.settings.mount,
                                "parameters": parameter_refs})
        content = quadlet(str(record["image_digest"]), uid=identity.pw_uid, gid=identity.pw_gid,
                          memory_max=int(limits["MemoryMax"]), tasks_max=int(limits["TasksMax"]),
                          config=image_dir / "config.json", image_repository=repository,
                          deployment=self.deployment, umount=self.settings.umount, refs=refs, targets=list(parameter_refs))
        atomic_text(image_dir / Path(self.deployment.quadlet_path).name, content)
        preserve_bundle(self.root, Path(self.deployment.bundle_unit))
        backup_state(Path(self.deployment.state), image_dir / "before.db",
                     self.deployment.state_tables)

    def activate(self, digest: str | None) -> None:
        _checked(self.run, ["systemctl", "stop", self.deployment.unit], timeout=30)
        if digest is None:
            atomic_text(Path(self.deployment.bundle_unit), (self.root / "bundle-unit.service").read_text())
            Path(self.deployment.quadlet_path).unlink(missing_ok=True)
        else:
            candidate = self.root / digest.replace(":", "-") / Path(self.deployment.quadlet_path).name
            atomic_text(Path(self.deployment.quadlet_path), candidate.read_text())
            Path(self.deployment.bundle_unit).unlink(missing_ok=True)
        _checked(self.run, ["systemctl", "daemon-reload"])
        # daemon-reload can unload the stopped unit. ResetFailedUnit deliberately
        # does not load units, so resetting an inactive/unloaded one fails before start.
        if self.run(["systemctl", "is-failed", "--quiet", self.deployment.unit], timeout=60).returncode == 0:
            _checked(self.run, ["systemctl", "reset-failed", self.deployment.unit])
        _checked(self.run, ["systemctl", "start", self.deployment.unit], timeout=90)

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
