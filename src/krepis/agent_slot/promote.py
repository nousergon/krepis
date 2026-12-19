"""Promote a qualified image and publish the resulting rollout record."""
from __future__ import annotations

import hashlib
import json
import time
from functools import partial
from pathlib import Path
from typing import BinaryIO, Callable, cast

from . import live, metrics, slot
from .settings import Settings
from .swap import (
    Refused,
    atomic_json,
    promote,
    read_pointer,
    recover,
)


def publish_result(root: Path, gate: dict[str, object], result: dict[str, object],
                   s3: slot._S3, now: float, *, settings: Settings,
                   deployment: live.LiveSettings, agent: str,
                   queue_metrics: Callable[[dict[str, object]], str | None]) -> dict[str, object]:  # pyright: ignore[reportPrivateUsage] -- same record transport as the slot
    from datetime import datetime, timezone

    event = {**gate, **result}
    identity = json.dumps({k: event.get(k) for k in
                           ("slot_run_id", "run_id", "image_digest", "outcome", "reason", "ops_sha")},
                          sort_keys=True)
    stamp = hashlib.sha256(identity.encode()).hexdigest()[:32]
    record = {**gate, **result, "agent": agent, "verdict": gate.get("verdict", "unknown"),
              "cases": gate.get("cases", []), "run_id": f"{agent}/swap/{stamp}",
              "ran_at": datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "reused": False, "swap": result}
    if "swap" in gate:  # retry an incomplete publication with the SAME run identity
        record.update(run_id=gate["run_id"], ran_at=gate["ran_at"])
        stamp = str(gate["run_id"]).rsplit("/", 1)[-1]
    atomic_json(root / "publication-pending.json", record)
    record.pop("store_error", None)  # a successful retry clears its previous write failure
    previous = live.object_file(root / "published.json")
    changed = any(record.get(k) != previous.get(k) for k in
                  ("outcome", "reason", "image_digest", "slot_run_id", "ops_sha"))
    if changed:
        error = queue_metrics(record)
        if error:
            record["store_error"] = error
    status = "error" if result["outcome"] == "rolled_back" else (
        "ok" if result["outcome"] in ("kept", "unchanged") else "attention")
    if record.get("store_error"):
        status = "attention"
    check_id = f"agent-swap-{agent}"
    envelope = {"schema_version": 1, "check_id": check_id,
                "label": f"{agent} slot-passed image promotion", "ran_at": record["ran_at"],
                "cadence_minutes": deployment.cadence, "status": status,
                "summary": f"{agent} image: {result['outcome']} — {result['reason']}"[:500],
                "deep_link": None, "findings": [
                    {"key": k, "detail": str(record[k])} for k in
                    ("image_digest", "previous_digest", "slot_run_id", "watch_s", "store_error") if record.get(k)]}
    atomic_json(root / "last-record.json", record)
    atomic_json(root / "publication-pending.json", record)
    prefix = settings.check_path(check_id)
    documents = [(f"{prefix}/latest.json", envelope)]
    if changed:
        documents += [(f"{prefix}/runs/{stamp}.json", record), (f"{prefix}/record.json", record)]
    for key, doc in documents:
        s3.put_object(Bucket=settings.bucket, Key=key, Body=json.dumps(doc, sort_keys=True).encode(),
                      ContentType="application/json")
    if changed and not record.get("store_error"):
        atomic_json(root / "published.json", record)
    if not record.get("store_error"):
        if result["outcome"] in ("kept", "rolled_back"):
            atomic_json(root / "last-swap-published.json", result)
        (root / "publication-pending.json").unlink(missing_ok=True)
    print(json.dumps({k: record.get(k) for k in
                      ("run_id", "outcome", "ops_sha", "image_digest", "reason", "store_error")}, sort_keys=True))
    return record


def main(argv: list[str] | None = None) -> int:
    import argparse
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "recover"))
    parser.add_argument("--agent", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--repo", type=Path)
    args = parser.parse_args(argv)
    settings, agents = Settings.load(args.config)
    details = agents.get(args.agent)
    if not isinstance(details, dict):
        parser.error("agent has no live deployment")
    deployment = live.LiveSettings(**details)
    repo = args.repo or Path(settings.repo)
    queue = partial(metrics.queue_metrics, outbox=Path(settings.state_root) / "metrics-outbox")
    root = Path(deployment.root)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Share the deployment installer mutex so a rollout cannot interleave with installation.
    with Path(deployment.install_lock).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('{"event":"agent_swap","outcome":"install_in_progress"}')
            return 0
        s3 = slot.s3_client(settings.region)
        runtime = live.BoxRuntime(root, repo, s3, agent=args.agent, settings=settings, deployment=deployment)
        publish = partial(publish_result, root, s3=s3, settings=settings, deployment=deployment,
                          agent=args.agent, queue_metrics=queue)
        gate = live.object_file(root / "gate.json")
        result: dict[str, object] | None
        if args.command == "recover" or read_pointer(root).get("pending"):
            result = recover(root=root, runtime=runtime)
            if result is not None:
                publish(gate, result, now=time.time())
            return 0
        pending = live.object_file(root / "publication-pending.json")
        if pending:
            publish(pending, cast(dict[str, object], pending["swap"]), now=time.time())
            return 0
        completed = live.object_file(root / "last-swap.json")
        if completed and completed != live.object_file(root / "last-swap-published.json"):
            publish(gate, completed, now=time.time())
            return 0
        try:
            body = cast(BinaryIO, s3.get_object(Bucket=settings.bucket,
                                               Key=settings.check_path(slot.check_id(args.agent)) + "/record.json")["Body"])
            try:
                doc: object = json.load(body)
            finally:
                body.close()
            if not isinstance(doc, dict):
                raise Refused("slot record is not an object")
            gate = cast(dict[str, object], doc)
            atomic_json(root / "gate.json", gate)
            result = promote(root=root, gate=gate, runtime=runtime,
                             hold=Path(deployment.installed_hold), agent=args.agent,
                             image_repository=settings.image_repository(args.agent),
                             hold_check=lambda: live.committed_hold(
                                 repo, gate.get("ops_sha"), ref=settings.ref, path=deployment.committed_hold))
        except (Refused, OSError, ValueError) as exc:
            result = {"outcome": "refused", "reason": f"{type(exc).__name__}: {exc}"[:300]}
        publish(gate, result, now=time.time())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
