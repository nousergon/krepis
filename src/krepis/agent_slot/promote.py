"""Promote a slot-passed release of the pinned image and publish the resulting rollout record."""
from __future__ import annotations

import hashlib
import json
import time
from functools import partial
from pathlib import Path
from typing import BinaryIO, Callable, cast

from krepis.safe_arguments import ArgumentParser

from . import image, live, metrics, slot
from .image import Release
from .settings import Settings
from .swap import (
    ROLLBACK_FAILED,
    Refused,
    atomic_json,
    digest_of,
    promote,
    read_pointer,
    recover,
)


def publish_result(root: Path, gate: dict[str, object], result: dict[str, object],
                   s3: slot.ObjectStore, now: float, *, settings: Settings,
                   deployment: live.LiveSettings, agent: str,
                   queue_metrics: Callable[[dict[str, object]], str | None]) -> dict[str, object]:
    """Publish one swap result. latest.json moves only forward in ran_at, so a retried older run
    writes its history and metrics but never replaces a newer run's status."""
    from datetime import datetime, timezone

    event = {**gate, **result}
    identity = json.dumps({k: event.get(k) for k in
                           ("slot_run_id", "run_id", "release", "image_digest", "outcome", "reason", "ops_sha")},
                          sort_keys=True)
    stamp = hashlib.sha256(identity.encode()).hexdigest()[:32]
    record = {**gate, **result, "agent": agent, "verdict": gate.get("verdict", "unknown"),
              "cases": gate.get("cases", []), "run_id": f"{agent}/swap/{stamp}",
              "ran_at": datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "reused": False, "swap": result}
    if "swap" in gate:  # retry an incomplete publication with the SAME run identity
        record.update(run_id=gate["run_id"], ran_at=gate["ran_at"])
        stamp = str(gate["run_id"]).rsplit("/", 1)[-1]
    # One pending file per run, so a newer run never overwrites an older one still failing.
    pending = root / PENDING_DIR / f"{stamp}.json"
    atomic_json(pending, record)
    record.pop("store_error", None)  # a successful retry clears its previous write failure
    previous = live.object_file(root / "published.json")
    changed = any(record.get(k) != previous.get(k) for k in
                  ("outcome", "reason", "release", "image_digest", "slot_run_id", "ops_sha"))
    if changed:
        error = queue_metrics(record)
        if error:
            record["store_error"] = error
    status = "error" if result["outcome"] in ("rolled_back", "down", ROLLBACK_FAILED) else (
        "ok" if result["outcome"] in ("kept", "unchanged") else "attention")
    if record.get("store_error") and status == "ok":  # a store failure never hides an error
        status = "attention"
    check_id = f"agent-swap-{agent}"
    envelope = {"schema_version": 1, "check_id": check_id,
                "label": f"{agent} slot-passed image promotion", "ran_at": record["ran_at"],
                "cadence_minutes": deployment.cadence, "status": status,
                "summary": f"{agent} image: {result['outcome']} — {result['reason']}"[:500],
                "deep_link": None, "findings": [
                    {"key": k, "detail": str(record[k])} for k in
                    ("release", "image_digest", "previous_release", "previous_digest", "slot_run_id", "watch_s",
                     "store_error") if record.get(k)]}
    atomic_json(root / "last-record.json", record)
    atomic_json(pending, record)
    prefix = settings.check_path(check_id)
    shown = live.object_file(root / LATEST_SHOWN)
    newest = str(record["ran_at"]) >= str(shown.get("ran_at", ""))
    documents = [(f"{prefix}/latest.json", envelope)] if newest else []
    if changed:
        documents += [(f"{prefix}/runs/{stamp}.json", record), (f"{prefix}/record.json", record)]
    for key, doc in documents:
        s3.put_object(Bucket=settings.bucket, Key=key, Body=json.dumps(doc, sort_keys=True).encode(),
                      ContentType="application/json")
        if doc is envelope:
            atomic_json(root / LATEST_SHOWN, {"ran_at": record["ran_at"]})
    if changed and not record.get("store_error"):
        atomic_json(root / "published.json", record)
    if not record.get("store_error"):
        if result["outcome"] in ("kept", "rolled_back", ROLLBACK_FAILED):
            atomic_json(root / "last-swap-published.json", result)
        pending.unlink(missing_ok=True)
    print(json.dumps({k: record.get(k) for k in
                      ("run_id", "outcome", "ops_sha", "image_digest", "reason", "store_error")}, sort_keys=True))
    return record


#: ran_at of the envelope last written to latest.json, so an older run's retry never replaces it.
LATEST_SHOWN = "latest-shown.json"
#: Publications not yet complete, one `<stamp>.json` per run; LEGACY_PENDING is the old single file.
PENDING_DIR = "publication-pending"
LEGACY_PENDING = "publication-pending.json"


def pending_publications(root: Path) -> list[Path]:
    """Every incomplete publication, oldest first, so the newest run's envelope is published last."""
    found = sorted((root / PENDING_DIR).glob("*.json"), key=lambda path: path.stat().st_mtime)
    legacy = root / LEGACY_PENDING
    return ([legacy] if legacy.is_file() else []) + found


#: How long a swap waits for a running host deploy, and how long ExecStopPost's recover waits:
#: under the unit's TimeoutStopSec (3 min). A recover that times out leaves `pending` for the next run.
SWAP_LOCK_WAIT_S = 15 * 60
RECOVER_LOCK_WAIT_S = 150


def retain_images(runtime: live.BoxRuntime, root: Path, release: Callable[[], Release]) -> None:
    """Keep the current, previous and pinned images of the pinned repository; remove the rest."""
    try:
        state = read_pointer(root)
        pin = release().pin
    except (Refused, image.ImageRefused) as error:  # retention never changes the promotion's outcome
        print(json.dumps({"event": "agent_swap_retain", "outcome": "error", "reason": type(error).__name__}))
        return
    keep = frozenset(d for d in (digest_of(state, "current"), digest_of(state, "previous"), pin.digest) if d)
    failed = image.retain(runtime.run, podman=runtime.settings.podman, ref=pin.ref, keep=keep)
    print(json.dumps({"event": "agent_swap_retain", "outcome": "error" if failed else "ok", "failed": failed}))


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "recover"))
    parser.add_argument("--agent", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--repo", type=Path)
    args = parser.parse_args(argv)
    settings, agents = Settings.load(args.config)
    deployment = agents.get(args.agent)
    if deployment is None:
        parser.refuse("agent has no live deployment")
    repo = args.repo or Path(settings.repo)
    queue = partial(metrics.queue_metrics, outbox=Path(settings.state_root) / "metrics-outbox")
    root = Path(deployment.root)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    release = partial(image.read_release, args.config)
    wait = RECOVER_LOCK_WAIT_S if args.command == "recover" else SWAP_LOCK_WAIT_S
    s3 = slot.s3_client(settings.region)
    runtime = live.BoxRuntime(root, repo, agent=args.agent, settings=settings, deployment=deployment)
    publish = partial(publish_result, root, s3=s3, settings=settings, deployment=deployment,
                      agent=args.agent, queue_metrics=queue)

    def transaction(step: Callable[[], dict[str, object] | None]) -> tuple[bool, dict[str, object] | None]:
        """Run a live change under the deploy lock, shared, so `current` cannot move during it."""
        with image.shared_deploy_lock(Path(settings.deploy_root), wait=wait) as held:
            if not held:
                print('{"event":"agent_swap","outcome":"deploy_in_progress"}')
                return False, None
            result = step()
            if result is not None and result.get("outcome") in ("kept", "rolled_back", ROLLBACK_FAILED):
                retain_images(runtime, root, release)
            return True, result

    gate = live.object_file(root / "gate.json")
    if args.command == "recover" or read_pointer(root).get("pending"):
        _, result = transaction(lambda: recover(root=root, runtime=runtime))
        if result is not None:
            publish(gate, result, now=time.time())
        return 0
    # Retry unfinished publications, then still assess the live unit below: a publication that
    # keeps failing must not stop the swap from repairing a stopped unit. Each retry keeps its
    # own pending file until its metrics are queued, and the newer result below is published
    # last, so its envelope status is the one that stands.
    for path in pending_publications(root):
        pending = live.object_file(path)
        try:
            if pending.get("swap"):
                publish(pending, cast(dict[str, object], pending["swap"]), now=time.time())
            if path.name == LEGACY_PENDING:
                path.unlink()  # now under PENDING_DIR when it is still incomplete
        except Exception as error:  # noqa: BLE001 - kept pending, reported, and the live unit is still checked
            print(json.dumps({"event": "agent_swap", "outcome": "publication_retry_failed",
                              "pending": path.name, "error": type(error).__name__}))
    completed = live.object_file(root / "last-swap.json")
    if completed and completed != live.object_file(root / "last-swap-published.json"):
        try:
            publish(gate, completed, now=time.time())
        except Exception as error:  # noqa: BLE001 - its pending file keeps it for the next run
            print(json.dumps({"event": "agent_swap", "outcome": "publication_retry_failed",
                              "pending": "last-swap", "error": type(error).__name__}))
    result: dict[str, object] | None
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
        held, result = transaction(lambda: promote(
            root=root, gate=gate, runtime=runtime, hold=Path(deployment.installed_hold), agent=args.agent,
            release=release, hold_check=lambda: live.committed_hold(
                repo, gate.get("ops_sha"), ref=settings.ref, path=deployment.committed_hold)))
        if not held:
            return 0
    except (Refused, image.ImageRefused, OSError, ValueError) as exc:
        result = {"outcome": "refused", "reason": f"{type(exc).__name__}: {exc}"[:300]}
    assert result is not None  # promote always returns a result
    publish(gate, result, now=time.time())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
