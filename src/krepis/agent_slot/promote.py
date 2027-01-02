"""Promote a slot-passed release of the pinned image and publish the resulting rollout record."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from functools import partial
from pathlib import Path
from typing import BinaryIO, Callable, cast

from krepis.safe_arguments import ArgumentParser

from . import image, lead_run, live, metrics, slot
from .image import Release
from .settings import Settings
from .swap import (
    INPUTS,
    LEAD_RUNNING,
    ROLLBACK_FAILED,
    Refused,
    atomic_json,
    digest_of,
    promote,
    read_pointer,
    recover,
    release_dir,
    swap_lock,
)

#: How long the newest slot-benched release may stay not live before the swap envelope turns
#: error and pages. A healthy release is kept in the run that first sees it (one health watch,
#: 15 min), so a lag that outlasts two watches is a refusal or a rollback, not a cutover in progress.
LAG_S = 30 * 60
#: The longest one release waits for this agent's lead runs, which execute in the live container that a cutover
#: restarts: one run's own unit limit, which systemd enforces.
LEAD_WAIT_S = lead_run.UNIT_LIMIT_S
#: Since when the agent has been behind: the newest benched release is not live, or not known.
LAG_STATE = "release-lag.json"
#: Pages whose lag has ended but whose clear has not been delivered yet; retried every run.
CLEAR_PENDING = "release-lag-clear.json"

Page = Callable[[str, str, str], None]
Clear = Callable[[str, str, str], None]
#: A live change under the deploy lock: it is run only when the lock is held (shared, so `current`
#: cannot move during it); the pair is whether the lock was held and the step's result or None.
Transactions = Callable[[Callable[[], dict[str, object] | None]], tuple[bool, dict[str, object] | None]]


def _pending_clears(root: Path) -> list[str]:
    keys = live.object_file(root / CLEAR_PENDING).get("keys")
    return [k for k in cast(list[object], keys) if isinstance(k, str)] if isinstance(keys, list) else []


def release_lag(root: Path, gate: dict[str, object], result: dict[str, object],
                now: float) -> dict[str, object] | None:
    """Since when the agent has been behind, or None when its newest benched release is live or a
    hold keeps the current one on purpose. Only those two end a lag: a newer release that is not
    live either carries `since` on, and a slot record that names no release (main unreadable, pin
    or release refused) is missing data, so it keeps the lag ageing, or opens one, never clears it.
    An ended lag that paged leaves its key in CLEAR_PENDING before its record is removed."""
    inputs = gate.get("inputs_sha256")
    newest = f"rel:{inputs}" if isinstance(inputs, str) and INPUTS.fullmatch(inputs) else None
    try:
        current = read_pointer(root).get("current")
    except Refused:
        current = None  # an unreadable pointer is itself a refusal; the newest release is not live
    prior = live.object_file(root / LAG_STATE)
    if result.get("outcome") == "held" or (newest is not None and newest == current):
        if prior.get("paged") is True and isinstance(prior.get("key"), str):
            atomic_json(root / CLEAR_PENDING, {"keys": sorted({*_pending_clears(root), str(prior["key"])})})
        (root / LAG_STATE).unlink(missing_ok=True)
        return None
    since = prior.get("since")
    since = float(since) if isinstance(since, (int, float)) else now
    lag: dict[str, object] = {
        "key": prior.get("key") if isinstance(prior.get("key"), str) else f"not-live:{int(since)}",
        "release": newest or prior.get("release"), "since": since, "lag_s": round(now - since, 1),
        "paged": prior.get("paged") is True,
        "outcome": result.get("outcome"), "reason": str(result.get("reason") or "")[:300],
        "verdict": gate.get("verdict"), "verdict_reason": str(gate.get("reason") or "")[:300]}
    atomic_json(root / LAG_STATE, lag)
    return lag


def lag_due(lag: dict[str, object] | None) -> bool:
    """A lag pages at LAG_S, except while the swap defers for a running lead: that wait ends by itself within
    LEAD_WAIT_S, after which the outcome is no longer `deferred` and the same lag pages if it still stands."""
    lag_s = lag.get("lag_s") if lag else None
    if lag and lag.get("outcome") == "deferred" and lag.get("reason") == LEAD_RUNNING:
        return False
    return isinstance(lag_s, (int, float)) and lag_s >= LAG_S


def lag_message(agent: str, lag: dict[str, object]) -> str:
    minutes = int(cast(float, lag["lag_s"]) // 60)
    release = lag.get("release")
    named = f"release {release[4:16]}" if isinstance(release, str) else "release (the slot record names none)"
    return (f"{agent}: the newest merged {named} is not live; behind for {minutes} min. "
            f"Swap {lag['outcome']}: {lag['reason']}. Bench {lag['verdict']}: {lag['verdict_reason']}")[:900]


LAG_IMPACT = "The agent keeps answering with its previous release; merged changes do not reach it."
LAG_AUTO_FIX = "The swap retries every slot run and promotes the release as soon as its slot passes."
LAG_ACTION = ("Fix what the refusal names on main (a failing bench case, or the pin), so the next slot run "
              "passes; or commit the agent's hold file to keep the current release on purpose.")


def alert_lag(agent: str, root: Path, lag: dict[str, object] | None, *, page: Page, clear: Clear) -> None:
    """Deliver every pending clear, then page once per lag that reaches LAG_S. A failed clear or
    page stays on disk (CLEAR_PENDING, or `paged` false in LAG_STATE) and is retried next run;
    the log line records it."""
    source = f"agent-swap-{agent}"
    for key in _pending_clears(root):
        try:
            clear(f"{agent}: the newest release is live again (or held on purpose).", source, f"{source}:{key}")
        except Exception as error:  # noqa: BLE001 - kept in CLEAR_PENDING and retried next run
            print(json.dumps({"event": "agent_swap_lag", "outcome": "clear_error", "error": type(error).__name__}))
            continue
        remaining = [k for k in _pending_clears(root) if k != key]
        if remaining:
            atomic_json(root / CLEAR_PENDING, {"keys": remaining})
        else:
            (root / CLEAR_PENDING).unlink(missing_ok=True)
        print(json.dumps({"event": "agent_swap_lag", "outcome": "cleared", "key": key}, sort_keys=True))
    if lag is None or not lag_due(lag) or lag.get("paged") is True:
        return
    try:
        page(lag_message(agent, lag), source, f"{source}:{lag['key']}")
    except Exception as error:  # noqa: BLE001 - kept unpaged in LAG_STATE and retried next run
        print(json.dumps({"event": "agent_swap_lag", "outcome": "page_error", "error": type(error).__name__}))
        return
    atomic_json(root / LAG_STATE, {**lag, "paged": True})
    print(json.dumps({"event": "agent_swap_lag", "outcome": "paged", "release": lag["release"],
                      "lag_s": lag["lag_s"]}, sort_keys=True))


def default_page(message: str, source: str, key: str) -> None:  # pragma: no cover - live transport
    from krepis.alerts import publish

    _ = publish(message, source=source, severity="error", dedup_key=key, identity_key=key,
                impact=LAG_IMPACT, auto_fix=LAG_AUTO_FIX, action=LAG_ACTION)


def default_clear(message: str, source: str, key: str) -> None:  # pragma: no cover - live transport
    from krepis.alerts import publish_clear

    _ = publish_clear(message, identity_key=key, source=source)


def publish_result(root: Path, gate: dict[str, object], result: dict[str, object],
                   s3: slot.ObjectStore, now: float, *, settings: Settings,
                   deployment: live.LiveSettings, agent: str,
                   queue_metrics: Callable[[dict[str, object]], str | None],
                   lag: dict[str, object] | None = None) -> dict[str, object]:
    """Publish one swap result. latest.json moves only forward in ran_at, so a retried older run
    writes its history and metrics but never replaces a newer run's status. A `lag` past LAG_S
    turns the envelope to error, whatever the outcome."""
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
        "ok" if result["outcome"] in ("kept", "unchanged", "deferred") else "attention")
    if record.get("store_error") and status == "ok":  # a store failure never hides an error
        status = "attention"
    summary = f"{agent} image: {result['outcome']} — {result['reason']}"
    if lag is not None and lag_due(lag):
        status = "error"
        summary = f"newest release not live for {int(cast(float, lag['lag_s']) // 60)} min — {summary}"
    check_id = f"agent-swap-{agent}"
    envelope = {"schema_version": 1, "check_id": check_id,
                "label": f"{agent} slot-passed image promotion", "ran_at": record["ran_at"],
                "cadence_minutes": deployment.cadence, "status": status,
                "summary": summary[:500],
                "deep_link": None, "findings": [
                    {"key": k, "detail": str(record[k])} for k in
                    ("release", "image_digest", "previous_release", "previous_digest", "slot_run_id", "watch_s",
                     "store_error") if record.get(k)] + [
                    {"key": f"lag:{k}", "detail": str(lag[k])} for k in
                    ("release", "lag_s", "verdict_reason") if lag is not None and lag.get(k) is not None]}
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


#: The name of a release's folder directly under the agent's root, as `swap.release_dir` makes it.
RELEASE_FOLDER = re.compile(r"(?:rel|sha256)-[0-9a-f]{64}")


def retain_images(runtime: live.BoxRuntime, roots: list[Path], release: Callable[[], Release]) -> None:
    """Keep the pinned image and every live agent's current and previous images (agents share one image
    repository); remove the rest. An unreadable pointer of any agent removes nothing."""
    try:
        states = [read_pointer(root) for root in roots]
        pin = release().pin
    except (Refused, image.ImageRefused) as error:  # retention never changes the promotion's outcome
        print(json.dumps({"event": "agent_swap_retain", "outcome": "error", "reason": type(error).__name__}))
        return
    keep = frozenset(d for d in (pin.digest, *(digest_of(state, which) for state in states
                                                for which in ("current", "previous"))) if d)
    failed = image.retain(runtime.run, podman=runtime.settings.podman, ref=pin.ref, keep=keep)
    print(json.dumps({"event": "agent_swap_retain", "outcome": "error" if failed else "ok", "failed": failed}))


def retain_releases(root: Path) -> None:
    """Keep the folders of this agent's current and previous release, the two that a start or a rollback reads, and
    remove the folders of older ones, each with its copy of the agent's database. Without a settled pointer nothing is
    removed; what an error leaves is removed after the next swap."""
    removed = failed = 0
    try:
        state = read_pointer(root)
        if state["pending"] or not state.get("current"):
            outcome = "skipped"
        else:
            keep = {release_dir(root, release).name for release in (state.get("current"), state.get("previous"))
                    if isinstance(release, str)}
            with os.scandir(root) as entries:
                old = [entry.path for entry in entries if RELEASE_FOLDER.fullmatch(entry.name)
                       and entry.name not in keep and entry.is_dir(follow_symlinks=False)]
            for path in old:
                try:
                    shutil.rmtree(path)
                    removed += 1
                except OSError:
                    failed += 1
            outcome = "error" if failed else "ok"
    except (Refused, OSError):  # retention never changes the promotion's outcome
        outcome = "error"
    print(json.dumps({"event": "agent_swap_retain_releases", "outcome": outcome, "removed": removed, "failed": failed}))


#: The fixed reason for a slot record that could not be read, followed by the vendor's error code
#: (`NoSuchKey`, `AccessDenied`) or the exception's type, never its message.
SLOT_RECORD_UNREADABLE = "slot_record_unreadable"


class SlotRecordUnreadable(Refused):
    """The slot record could not be read or is not an object: missing data, never a pass."""


def read_gate(s3: slot.ObjectStore, settings: Settings, agent: str) -> dict[str, object]:
    """The slot's latest record. Every failure to read it (missing key, access denied, network,
    bad JSON) is SlotRecordUnreadable with a fixed reason, so the swap still ages the lag,
    publishes its status, retries a pending clear and pages."""
    try:
        body = cast(BinaryIO, s3.get_object(Bucket=settings.bucket,
                                           Key=settings.check_path(slot.check_id(agent)) + "/record.json")["Body"])
        try:
            doc: object = json.load(body)
        finally:
            body.close()
    except Exception as error:  # noqa: BLE001 - every read failure is the same missing data, reported by code
        response: object = getattr(error, "response", None)
        code: object = None
        if isinstance(response, dict):
            detail = cast(dict[str, object], response).get("Error")
            code = cast(dict[str, object], detail).get("Code") if isinstance(detail, dict) else None
        raise SlotRecordUnreadable(
            f"{SLOT_RECORD_UNREADABLE}: {code if isinstance(code, str) else type(error).__name__}"[:120]) from None
    if not isinstance(doc, dict):
        raise SlotRecordUnreadable(f"{SLOT_RECORD_UNREADABLE}: not an object")
    return cast(dict[str, object], doc)


def _retry_failed(pending: str, error: Exception) -> None:
    """Report an incomplete publication that a retry could not finish; its pending file keeps it
    for the next run."""
    print(json.dumps({"event": "agent_swap", "outcome": "publication_retry_failed",
                      "pending": pending, "error": type(error).__name__}))


def _retry_publications(root: Path, gate: dict[str, object], publish: Callable[..., dict[str, object]]) -> None:
    """Retry every unfinished publication, then the last swap whose outcome was never published."""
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
            _retry_failed(path.name, error)
    completed = live.object_file(root / "last-swap.json")
    if completed and completed != live.object_file(root / "last-swap-published.json"):
        try:
            publish(gate, completed, now=time.time())
        except Exception as error:  # noqa: BLE001 - its pending file keeps it for the next run
            _retry_failed("last-swap", error)


def _promote_newest(root: Path, s3: slot.ObjectStore, settings: Settings, agent: str, repo: Path,
                    release: Callable[[], Release], transactions: Transactions,
                    runtime: live.BoxRuntime, deployment: live.LiveSettings
                    ) -> tuple[dict[str, object], dict[str, object] | None]:
    """Read the newest slot record and promote it, once the retries are done. Returns the gate read
    and the promotion's result, or None as the result when a lock was not held; a slot
    record that cannot be read still returns the empty gate so that the lag ages."""
    gate: dict[str, object] = {}
    result: dict[str, object] | None
    try:
        try:
            gate = read_gate(s3, settings, agent)
        except SlotRecordUnreadable:
            gate = {}  # missing data: no release is named, so the lag ages and nothing is promoted
            raise
        atomic_json(root / "gate.json", gate)
        held, result = transactions(lambda: promote(
            root=root, gate=gate, runtime=runtime, hold=Path(deployment.installed_hold), agent=agent,
            release=release, lead_wait_s=LEAD_WAIT_S, hold_check=lambda: live.committed_hold(
                repo, gate.get("ops_sha"), ref=settings.ref, path=deployment.committed_hold)))
        if not held:
            return gate, None
    except SlotRecordUnreadable as exc:
        result = {"outcome": "refused", "reason": str(exc)}
    except (Refused, image.ImageRefused, OSError, ValueError) as exc:
        result = {"outcome": "refused", "reason": f"{type(exc).__name__}: {exc}"[:300]}
    return gate, result


def main(argv: list[str] | None = None, *, page: Page = default_page, clear: Clear = default_clear) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "recover"))
    parser.add_argument("--agent", required=True)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    settings, agents = Settings.load(args.config)
    deployment = agents.get(args.agent)
    if deployment is None:
        parser.refuse("agent has no live deployment")
    repo = Path(settings.repo)
    queue = partial(metrics.queue_metrics, outbox=Path(settings.state_root) / "metrics-outbox")
    root = Path(deployment.root)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    release = partial(image.read_release, args.config, args.agent)
    wait = RECOVER_LOCK_WAIT_S if args.command == "recover" else SWAP_LOCK_WAIT_S
    s3 = slot.s3_client(settings.region)
    runtime = live.BoxRuntime(root, repo, agent=args.agent, settings=settings, deployment=deployment)
    publish = partial(publish_result, root, s3=s3, settings=settings, deployment=deployment,
                      agent=args.agent, queue_metrics=queue)

    def transaction(step: Callable[[], dict[str, object] | None]) -> tuple[bool, dict[str, object] | None]:
        """Run a live change under the deploy lock, shared, so `current` cannot move during it, and alone for this
        agent, so no other run stages or starts a release while this one removes old ones."""
        with image.shared_deploy_lock(Path(settings.deploy_root), wait=wait) as held:
            if not held:
                print('{"event":"agent_swap","outcome":"deploy_in_progress"}')
                return False, None
            with swap_lock(root) as alone:
                if not alone:
                    print('{"event":"agent_swap","outcome":"swap_in_progress"}')
                    return False, None
                result = step()
                if result is not None and result.get("outcome") in ("kept", "rolled_back", ROLLBACK_FAILED):
                    retain_images(runtime, [Path(agent.root) for agent in agents.values()], release)
                    retain_releases(root)
                return True, result

    gate = live.object_file(root / "gate.json")
    try:
        interrupted = read_pointer(root).get("pending")
    except Refused:
        interrupted = False  # promote refuses an unreadable pointer below, and the release lag ages
    if args.command == "recover" or interrupted:
        _, result = transaction(lambda: recover(root=root, runtime=runtime))
        if result is not None:
            publish(gate, result, now=time.time())
        return 0
    _retry_publications(root, gate, publish)
    gate, result = _promote_newest(
        root, s3, settings, args.agent, repo, cast(Callable[[], Release], release), transaction,
        runtime, deployment)
    if result is None:  # a lock was not held, so `_promote_newest` did not promote
        return 0
    now = time.time()
    lag = release_lag(root, gate, result, now)
    try:
        publish(gate, result, now=now, lag=lag)
    finally:  # a failed publication must not withhold the page or a pending clear
        alert_lag(args.agent, root, lag, page=page, clear=clear)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
