"""Copy an agent's live SQLite state database to S3 once a day, append-only, and publish its check.

The copy is SQLite's online backup API (`live.backup_state`): application-consistent and
integrity-checked, unlike a crash-consistent disk snapshot. It is stored at
`{key_prefix}/{agent}/{YYYY-MM-DD}.sqlite` (the run's UTC date) with a conditional put that never
replaces an object: a day already stored is success with outcome `exists`. A failed run prints one
structured line with a fixed reason code, exits non-zero and publishes no `ok`; the unit's
`failure_page` stop hook publishes the error envelope and pages."""
from __future__ import annotations

import base64
import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, Protocol, cast

from krepis.safe_arguments import ArgumentParser

from . import live, slot
from .publish_agens_health import BuildEnvelope, load_builder, publish_envelope
from .settings import LiveSettings, Settings, StateBackupSettings

#: The cadence the timer runs at and the envelope claims.
CADENCE_MINUTES = 24 * 60
#: S3's answer to `IfNoneMatch='*'` when the key already holds an object.
EXISTS_CODES = frozenset({"PreconditionFailed"})


class BackupStore(Protocol):
    """`slot.ObjectStore` with the streamed, conditional and checksummed put the backup needs."""

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]: ...

    def put_object(self, *, Bucket: str, Key: str, Body: BinaryIO | bytes, ContentType: str,
                   IfNoneMatch: str = ..., ChecksumSHA256: str = ...) -> object: ...


def object_key(backup: StateBackupSettings, agent: str, now: datetime) -> str:
    return f"{backup.key_prefix}/{agent}/{now.date().isoformat()}.sqlite"


def error_code(error: Exception) -> str | None:
    """The S3 error code of a botocore `ClientError`, without importing botocore."""
    response = getattr(error, "response", None)
    if not isinstance(response, dict):
        return None
    detail = cast(dict[str, object], response).get("Error")
    code = cast(dict[str, object], detail).get("Code") if isinstance(detail, dict) else None
    return code if isinstance(code, str) else None


def digest(path: Path) -> tuple[int, bytes]:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block)
    return path.stat().st_size, sha.digest()


def run(*, settings: Settings, agent: str, deployment: LiveSettings, backup: StateBackupSettings,
        s3: BackupStore, build: BuildEnvelope, now: datetime) -> tuple[int, dict[str, object]]:
    """One backup run: its exit status and the structured line `main` prints."""
    key = object_key(backup, agent, now)
    event: dict[str, object] = {"event": "state_backup", "agent": agent, "check_id": backup.check_id,
                                "run_id": f"{backup.check_id}:{now.date().isoformat()}", "key": key}

    def failed(reason: str, error: Exception) -> tuple[int, dict[str, object]]:
        # The failure line names the agent, check and run, not the object key.
        line = {k: v for k, v in event.items() if k != "key"} | {
            "outcome": "error", "reason": reason, "error_type": type(error).__name__}
        if code := error_code(error):
            line["error_code"] = code
        return 1, line

    # mkdtemp's directory is private (0700); the context removes it and the copy on every path.
    with tempfile.TemporaryDirectory(prefix="state-backup-") as folder:
        copy = Path(folder) / "state.sqlite"
        try:
            live.backup_state(Path(deployment.state), copy, deployment.state_tables)
            size, sha = digest(copy)
        except Exception as error:  # noqa: BLE001 - reported by reason code, never with its text
            return failed("backup_failed", error)
        outcome = "uploaded"
        try:
            with copy.open("rb") as body:
                _ = s3.put_object(Bucket=settings.bucket, Key=key, Body=body, ContentType="application/vnd.sqlite3",
                                  IfNoneMatch="*", ChecksumSHA256=base64.b64encode(sha).decode())
        except Exception as error:  # noqa: BLE001 - reported by reason code, never with its text
            if error_code(error) not in EXISTS_CODES:
                return failed("upload_failed", error)
            outcome = "exists"
    findings = [{"key": "key", "detail": key}, {"key": "outcome", "detail": outcome}]
    if outcome == "uploaded":
        # Only an object this run wrote is described; an existing day's object is not read back.
        findings += [{"key": "bytes", "detail": str(size)}, {"key": "sha256", "detail": sha.hex()}]
        event.update(bytes=size, sha256=sha.hex())
    try:
        envelope = build(check_id=backup.check_id, label=backup.label, status="ok",
                         summary=f"{backup.label}: {key} {outcome}", cadence_minutes=CADENCE_MINUTES,
                         findings=findings, now=now,
                         grace_minutes=backup.stale_after_s // 60 - CADENCE_MINUTES or None)
        publish_envelope(s3, settings, backup.check_id, envelope)
    except Exception as error:  # noqa: BLE001 - reported by reason code, never with its text
        return failed("publish_failed", error)
    return 0, {**event, "outcome": outcome, "published": True}


def main(argv: list[str] | None = None, *, s3: BackupStore | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--agent", required=True)
    args = parser.parse_args(argv)
    settings, agents = Settings.load(args.config)
    deployment = agents.get(args.agent)
    if deployment is None or deployment.state_backup is None:
        parser.refuse("agent state backup settings are required")
    status, line = run(settings=settings, agent=args.agent, deployment=deployment,
                       backup=deployment.state_backup,
                       s3=s3 or cast(BackupStore, slot.s3_client(settings.region)),
                       build=load_builder(), now=datetime.now(timezone.utc))
    print(json.dumps(line, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
