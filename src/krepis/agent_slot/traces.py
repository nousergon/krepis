"""Store the traces that an agent wrote: one file for each call of its model, in a folder under its state directory.

The container has no right to store anything, so the host does it: every hour for the live agent, and after each bench
for the bench's own folder. It first moves each finished file to a folder of its own (`own` of `store`), where the agent
can't change it. It is deleted only after the store has confirmed it; what could not be stored stays for the next hour.

The agent names the destination in agent.yaml `live.traces`. Each destination has its own folder, named by `place`, and
the host keeps the destination under its own root. So a file always goes where the version that wrote it said, also when
another version is live by then. The hourly timer belongs to the live release, like those of its jobs, so it changes with
what really runs. A later version without the setting keeps it, for what the one before left."""
from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, cast
from uuid import uuid4

from pydantic import ValidationError

from krepis.safe_arguments import ArgumentParser
from krepis.strict_config import json_document

from . import agent_folder, swap
from .context import mapping
from .settings import LiveSettings, S3Prefix, Settings

if TYPE_CHECKING:
    from .publish_agens_health import BuildEnvelope
    from .slot import ObjectStore

#: The folder under the state directory that the agent writes its traces to, and the host's own one under its root.
FOLDER = "traces"
#: A finished trace. Agens writes it under another name first.
NAME = re.compile(r"trace-.+\.jsonl\.gz")
MAX_TRACE = 16 << 20
MAX_TRACE_EXPANDED = 64 << 20
CADENCE_MINUTES = 60
#: One run of the hourly unit. A busy hour leaves hundreds of files, each stored in well under a second.
LIMIT_S = 15 * 60
#: All of a bench's traces. Storing them takes seconds; the verdict doesn't wait longer for a store that hangs.
BENCH_S = 60


def check_id(agent: str) -> str:
    return f"agent-traces-{agent}"


def timer_name(agent: str) -> str:
    return f"{check_id(agent)}.timer"


def timer(agent: str) -> str:
    """Starts the rendered `agent-traces-<agent>.service` every hour."""
    return f"""[Unit]
Description={label(agent)}, every hour

[Timer]
OnCalendar=hourly
Persistent=true
RandomizedDelaySec=5min

[Install]
WantedBy=timers.target
"""


def label(agent: str) -> str:
    return f"Agent {agent}: stored traces"


def destination(manifest: dict[str, object]) -> S3Prefix | None:
    """agent.yaml `live.traces`: the bucket and key prefix of this agent's traces."""
    live = mapping(manifest.get("live") or {}, "live")
    if "traces" not in live:
        return None
    try:
        return S3Prefix.model_validate(live["traces"])
    except ValidationError:
        raise ValueError("live.traces needs exactly a bucket and a key_prefix") from None


def place(traces: S3Prefix) -> str:
    """Where the traces for this destination are, from the state directory."""
    return f"{FOLDER}/{hashlib.sha256(f'{traces.bucket}/{traces.key_prefix}'.encode()).hexdigest()[:16]}"


def notes(deployment: LiveSettings) -> Path:
    """The host's folder with one note for each destination that a version of this agent has had."""
    return Path(deployment.root) / FOLDER


def prepare(deployment: LiveSettings, traces: S3Prefix, *, uid: int, gid: int) -> None:
    """Before a version with this destination starts: its folder, for the agent to write, and the host's note of it."""
    note = Path(deployment.root) / f"{place(traces)}.json"
    note.parent.mkdir(mode=0o700, exist_ok=True)
    for name in (FOLDER, place(traces)):
        fd = agent_folder.open_folder(Path(deployment.state).parent, *name.split("/"), create=True)
        try:
            if os.fstat(fd).st_dev != note.parent.stat().st_dev:
                raise swap.Refused("traces need the agent's state and root on one file system")
            os.fchown(fd, uid, gid)
            os.fchmod(fd, 0o700)
        finally:
            os.close(fd)
    swap.atomic_json(note, traces.model_dump())


def _trace_ids(line: object) -> list[object]:
    """The `traceId` of every span in one line of OpenTelemetry's JSON, as Agens writes it (agens src/trace.ts).
    Empty if the line has no span or a part of another type."""
    scopes = cast(dict[str, object], line).get("scopeSpans") if isinstance(line, dict) else None
    if not isinstance(scopes, list):
        return []
    ids: list[object] = []
    for scope in cast(list[object], scopes):
        spans = cast(dict[str, object], scope).get("spans") if isinstance(scope, dict) else None
        if not isinstance(spans, list):
            return []
        for span in cast(list[object], spans):
            if not isinstance(span, dict):
                return []
            ids.append(cast(dict[str, object], span).get("traceId"))
    return ids


def upload(folder: int, name: str, s3: ObjectStore, traces: S3Prefix | None, date: str
           ) -> tuple[str | None, str | None]:
    """Put the exact bytes read from the sandbox once. Return the id of a sound trace, kept or not, and only a safe
    finding on failure. Without a destination it only reads the id."""
    found: str | None = None
    try:
        data = agent_folder.read(folder, name, MAX_TRACE)
        trace_id: str | None = None
        size = 0
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
            # Read through the gzip trailer, bounding both a single line and the whole expansion.
            while line := stream.readline(MAX_TRACE + 1):
                size += len(line)
                if len(line) > MAX_TRACE or size > MAX_TRACE_EXPANDED:
                    return None, "trace_too_large"
                ids = _trace_ids(json_document(line.decode()))
                if not ids:
                    return None, "invalid_span"
                for current in ids:
                    # W3C Trace Context: a nonzero 16-byte id, never an arbitrary S3 key component.
                    if not isinstance(current, str) or not re.fullmatch(r"[0-9a-f]{32}", current) or current == "0" * 32:
                        return None, "invalid_trace_id"
                    if trace_id is not None and current != trace_id:
                        return None, "mixed_trace_ids"
                    trace_id = current
        if trace_id is None:
            return None, "empty_trace"
        found = trace_id
        if traces is None:
            return found, None
        key = f"{traces.key_prefix}/date={date}/{trace_id}.jsonl.gz"
        try:
            _ = s3.put_object(Bucket=traces.bucket, Key=key, Body=data, ContentType="application/gzip", IfNoneMatch="*")
        except Exception as error:
            from .backup_state import EXISTS_CODES, error_code

            if error_code(error) not in EXISTS_CODES:
                raise
            # A retry after a lost response is safe only if the existing object is this exact trace.
            body = cast(BinaryIO, s3.get_object(Bucket=traces.bucket, Key=key)["Body"])
            with contextlib.closing(body):
                if body.read(len(data) + 1) != data:
                    return found, "trace_conflict"
    except Exception as error:  # noqa: BLE001 - neither a bad trace nor an S3 failure changes the run
        return found, type(error).__name__
    return found, None


def _claim(state: Path, claimed: int, traces: S3Prefix) -> None:
    """Move every finished trace out of the agent's reach. The new name is the host's own, so nothing is replaced."""
    try:
        written = agent_folder.open_folder(state, *place(traces).split("/"))
    except FileNotFoundError:
        return
    try:
        for name in filter(NAME.fullmatch, os.listdir(written)):
            with contextlib.suppress(FileNotFoundError):
                os.rename(name, f"trace-{uuid4().hex}.jsonl.gz", src_dir_fd=written, dst_dir_fd=claimed)
    finally:
        os.close(written)


def store(state: Path, own: Path, s3: ObjectStore, traces: S3Prefix) -> tuple[int, list[str]]:
    """Store every finished trace for this destination and delete it, with what an earlier run left in `own`, the host's
    folder on the same file system. Returns how many, and the fixed reason of each that stays. Raises OSError when a
    folder can't be read. The caller has `own` to itself."""
    own.mkdir(mode=0o700, exist_ok=True)
    claimed = os.open(own, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    stored, left = 0, list[str]()
    try:
        _claim(state, claimed, traces)
        for name in sorted(os.listdir(claimed)):
            changed = os.stat(name, dir_fd=claimed, follow_symlinks=False).st_mtime
            _, error = upload(claimed, name, s3, traces, datetime.fromtimestamp(changed, timezone.utc).date().isoformat())
            if error is not None:
                left.append(error)
                continue
            os.unlink(name, dir_fd=claimed)
            stored += 1
    finally:
        os.close(claimed)
    return stored, left


def after_bench(agent: str, run_dir: Path, s3: ObjectStore, traces: S3Prefix) -> None:
    """Store a bench's traces before its folder goes. Whatever fails is one log line and never the bench's verdict, and
    after `BENCH_S` the bench goes on without them. Nothing else ends a thread that waits for the store, so it is a
    daemon; the folder's end leaves it nothing to do."""
    done: list[tuple[int, list[str]]] = []

    def work() -> None:
        try:
            done.append(store(run_dir / "state", run_dir / "claimed", s3, traces))
        except Exception as error:  # noqa: BLE001 - a trace is no part of the verdict
            done.append((0, [type(error).__name__]))

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    worker.join(BENCH_S)
    stored, left = done[0] if done else (0, ["deadline"])
    print(json.dumps({"event": "agent_slot_traces", "agent": agent, "outcome": "attention" if left else "ok",
                      "stored": stored, "lost": len(left), **({"reason": left[0]} if left else {})}, sort_keys=True))


def run(*, settings: Settings, deployment: LiveSettings, agent: str, s3: ObjectStore, build: BuildEnvelope,
        now: datetime) -> tuple[int, dict[str, object]]:
    from .publish_agens_health import publish_envelope

    event: dict[str, object] = {"event": "agent_traces", "agent": agent, "check_id": check_id(agent),
                                "run_id": f"{check_id(agent)}:{now.strftime('%Y-%m-%dT%H:%M')}"}
    try:
        stored, left, names = 0, list[str](), list[str]()
        folder = notes(deployment)
        with contextlib.suppress(FileNotFoundError):
            names = os.listdir(folder)
        for note in (folder / name for name in sorted(names) if name.endswith(".json")):
            traces = S3Prefix.model_validate(json_document(note.read_text()))
            more, stay = store(Path(deployment.state).parent, note.with_suffix(""), s3, traces)
            stored, left = stored + more, left + stay
    except Exception as error:  # noqa: BLE001 - reported by reason code, never with its text
        return 1, {**event, "outcome": "error", "reason": "traces_unread", "error_type": type(error).__name__}
    event.update(stored=stored, left=len(left), **({"first_reason": left[0]} if left else {}))
    status = "attention" if left else "ok"
    findings = [{"key": "stored", "detail": str(stored)}]
    if left:
        findings += [{"key": "left", "detail": str(len(left))}, {"key": "first_reason", "detail": left[0]}]
    try:
        publish_envelope(s3, settings, check_id(agent), build(
            check_id=check_id(agent), label=label(agent), status=status,
            summary=f"{label(agent)}: {stored} stored, {len(left)} could not be stored",
            cadence_minutes=CADENCE_MINUTES, findings=findings, now=now))
    except Exception as error:  # noqa: BLE001 - reported by reason code, never with its text
        return 1, {**event, "outcome": "error", "reason": "publish_failed", "error_type": type(error).__name__}
    return 0, {**event, "outcome": status}


def main(argv: list[str] | None = None, *, s3: ObjectStore | None = None) -> int:
    from . import failure_page, slot
    from .publish_agens_health import load_builder

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--agent", required=True)
    args = parser.parse_args(argv)
    settings, agents = Settings.load(args.config)
    if args.agent not in agents:
        parser.refuse("a live agent is required")
    client, build = s3 or slot.s3_client(settings.region), load_builder()
    # One run at a time, with its check record, so an older run never replaces what a newer one found.
    with swap.run_lock(Path(agents[args.agent].root), check_id(args.agent)):
        status, line = run(settings=settings, deployment=agents[args.agent], agent=args.agent, s3=client, build=build,
                           now=datetime.now(timezone.utc))
        failure_page.publish_run_failure(status, line, settings=settings, agents=agents, agent=args.agent,
                                         unit="traces", s3=client, build=build)
    print(json.dumps(line, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
