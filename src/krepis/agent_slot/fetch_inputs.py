"""Copy the S3 records an agent reads into a folder its bash sandbox can read, and publish its check.

The agent's sandbox reaches only its allowed hosts and holds no cloud credentials. Records it must judge
from (another program's published check, for example) are copied here, by the host's own role, to
`<state folder>/inputs/<file name>` (the names are the config's), each replaced atomically. The agent's config lists that folder in
`bash.read_paths`. A record that is missing or unreadable fails the run with a fixed reason, keeps the
last good copy, and the unit's `failure_page` stop hook pages."""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, cast

from krepis.safe_arguments import ArgumentParser

from . import slot
from .backup_state import error_code
from .publish_agens_health import BuildEnvelope, load_builder, publish_envelope
from .settings import InputSettings, LiveSettings, Settings

#: The largest record copied; a bigger one is refused, not truncated.
MAX_BYTES = 8 << 20


def folder(deployment: LiveSettings) -> Path:
    """`inputs/` beside the agent's state database: inside the folder its container already mounts."""
    return Path(deployment.state).parent / "inputs"


def run(*, settings: Settings, agent: str, deployment: LiveSettings, inputs: InputSettings,
        s3: slot.ObjectStore, build: BuildEnvelope, now: datetime) -> tuple[int, dict[str, object]]:
    """One copy run: its exit status and the structured line `main` prints."""
    event: dict[str, object] = {"event": "agent_inputs", "agent": agent, "check_id": inputs.check_id,
                                "run_id": f"{inputs.check_id}:{now.strftime('%Y-%m-%dT%H:%M')}"}
    target = folder(deployment)
    target.mkdir(mode=0o755, exist_ok=True)
    copied: list[dict[str, object]] = []
    failed: list[dict[str, object]] = []
    for name, key in inputs.files.items():
        try:
            body = cast(BinaryIO, s3.get_object(Bucket=inputs.bucket, Key=key)["Body"])
            try:
                data = body.read(MAX_BYTES + 1)
            finally:
                body.close()
            if len(data) > MAX_BYTES:
                failed.append({"key": key, "reason": "too_large"})
                continue
            handle, temp = tempfile.mkstemp(dir=target, prefix=".fetch-")
            with os.fdopen(handle, "wb") as stream:
                _ = stream.write(data)
            os.chmod(temp, 0o644)
            os.replace(temp, target / name)
            copied.append({"key": key, "file": name, "bytes": len(data)})
        except Exception as error:  # noqa: BLE001 - reported by reason code, never with its text
            failed.append({"key": key, "reason": "read_failed", "error_code": error_code(error) or type(error).__name__})
    event.update(copied=len(copied), failed=failed)
    status = "error" if failed else "ok"
    findings: list[dict[str, str]] = [{"key": str(row["key"]), "detail": f"{row['bytes']} bytes"} for row in copied]
    findings += [{"key": str(row["key"]), "detail": str(row["reason"])} for row in failed]
    try:
        envelope = build(check_id=inputs.check_id, label=inputs.label, status=status,
                         summary=f"{inputs.label}: {len(copied)} of {len(inputs.files)} records copied",
                         cadence_minutes=inputs.every_minutes, findings=findings, now=now, grace_minutes=None)
        publish_envelope(s3, settings, inputs.check_id, envelope)
    except Exception as error:  # noqa: BLE001 - reported by reason code, never with its text
        return 1, {**event, "outcome": "error", "reason": "publish_failed", "error_type": type(error).__name__}
    return (1 if failed else 0), {**event, "outcome": status, "published": True}


def main(argv: list[str] | None = None, *, s3: slot.ObjectStore | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--agent", required=True)
    args = parser.parse_args(argv)
    settings, agents = Settings.load(args.config)
    deployment = agents.get(args.agent)
    if deployment is None or deployment.inputs is None:
        parser.refuse("agent inputs settings are required")
    status, line = run(settings=settings, agent=args.agent, deployment=deployment, inputs=deployment.inputs,
                       s3=s3 or slot.s3_client(settings.region), build=load_builder(),
                       now=datetime.now(timezone.utc))
    print(json.dumps(line, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
