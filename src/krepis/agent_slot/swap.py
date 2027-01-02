"""Promote only a slot-passed release of the pinned, signed agent image; retain and recover the
previous runtime.

A release is `rel:<inputs_sha256>`: the image digest, the role, the policies, the committed config
and the prompts together, so a role-only change is a new release. A pointer written before the
re-key names a release by its image digest, `sha256:<hex>`; it is read, never written."""
from __future__ import annotations

import fcntl
import json
import os
import re
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol, cast

from .image import Release
from .settings import PLACEHOLDER_DIGEST, ImagePin

WINDOW_S = 15 * 60
POLL_S = 10
#: How long a dependency reading (no fresh heartbeat, Slack disconnected, no inference) must stay bad, without one good
#: reading between, before it condemns the candidate. Measured: a shared router restart left inference away for about
#: 50 s (2026-12-25); the backstop is six times that. A start counts too, so a slow first heartbeat is judged the same way.
TRANSIENT_S = 5 * 60
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
RELEASE = re.compile(r"(?:rel|sha256):[0-9a-f]{64}")
INPUTS = re.compile(r"[0-9a-f]{64}")
#: Reason codes for an unchanged release found stopped or without its local image: `repaired`
#: outcomes, then the `down` one; an image that cannot be restored is `down` with image.py's code.
LIVE_UNIT_RESTARTED = "live_unit_restarted"
LIVE_UNIT_RESTORED = "live_unit_restored"
LIVE_IMAGE_RESTORED = "live_image_restored"
LIVE_UNIT_NOT_RUNNING = "live_unit_not_running"
#: A cutover restarts the live container, and a lead run executes inside it, so a swap defers while one runs.
LEAD_RUNNING = "lead_running"
DEFERRED = "deferred.json"


class Transient(str):
    """A health reading about a dependency the candidate shares (its heartbeat, Slack, the model router), which a
    restart of that dependency can produce. It condemns the candidate only when it lasts TRANSIENT_S."""


class Refused(ValueError):
    """A live change cannot be made safely."""


class UnitMissing(Refused):
    """The release to activate has no unit file; the running unit was not touched."""


#: A rollback whose previous release cannot be restored keeps the candidate live instead.
ROLLBACK_FAILED = "rollback_failed"


class Runtime(Protocol):
    def prepare(self, record: dict[str, object], release: Release) -> None: ...
    def activate(self, release: str | None) -> None: ...
    def health(self, since: float) -> str | None: ...
    def ensure_running(self, pin: ImagePin) -> str | None: ...
    def leads_running(self) -> int: ...


#: The lock between a cutover and the lead dispatcher: a swap holds it exclusively from its last lead check through its
#: health watch and any rollback, and a dispatch holds it shared while it claims and starts runs, so no run can start in
#: a container that is about to restart (flock(2), advisory, released when its holder exits).
LEADS_LOCK = "leads.lock"
#: The lock of one agent's whole swap, from staging the release to removing the folders of old ones. Every later step
#: reads or removes what an earlier one wrote, so a second run of the same agent must not start in between.
SWAP_LOCK = "swap.lock"


@contextmanager
def leads_lock(root: Path, *, shared: bool) -> Generator[bool, None, None]:
    """Whether the lock is held. The swap waits for it; a dispatch only tries, and skips its tick when a cutover holds
    it, so the start files stay for the next check."""
    with _lock(root / LEADS_LOCK, fcntl.LOCK_SH | fcntl.LOCK_NB if shared else fcntl.LOCK_EX) as held:
        yield held


@contextmanager
def swap_lock(root: Path) -> Generator[bool, None, None]:
    """Whether this run alone may change the agent's releases. It only tries: the run that holds the lock does the work,
    or undoes it, and the next run starts from what it left."""
    with _lock(root / SWAP_LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB) as held:
        yield held


@contextmanager
def run_lock(root: Path, name: str) -> Generator[None, None, None]:
    """One run of this name at a time: the next waits for it."""
    with _lock(root / f"{name}.lock", fcntl.LOCK_EX):
        yield


@contextmanager
def _lock(path: Path, how: int) -> Generator[bool, None, None]:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, how)
        except BlockingIOError:
            yield False
            return
        yield True
    finally:
        os.close(fd)


@contextmanager
def in_progress(root: Path) -> Generator[bool | None, None, None]:
    """Hold the shared lock through dispatch. An unreadable pointer leaves the swap state unknown."""
    with leads_lock(root, shared=True) as held:
        if not held:
            yield True
            return
        # A swap killed during its health watch stays pending until recovery restarts the container.
        try:
            pending = read_pointer(root)["pending"] is True
        except Refused:
            pending = None
        yield pending


def lead_wait(root: Path, runtime: Runtime, key: str, now: float, limit_s: float) -> dict[str, object] | None:
    """A `deferred` result while lead runs execute in the live container and this release has waited less than
    `limit_s`, else None. The wait is counted per release from its first deferral, in DEFERRED, so back-to-back runs
    delay a deploy by `limit_s` at most and never block it."""
    running = runtime.leads_running()
    path = root / DEFERRED
    prior: dict[str, object] = {}
    if path.exists():
        try:
            loaded: object = json.loads(path.read_text())
            prior = cast(dict[str, object], loaded) if isinstance(loaded, dict) else {}
        except (OSError, ValueError):
            prior = {}
    since = prior.get("since") if prior.get("release") == key else None
    since = float(since) if isinstance(since, (int, float)) else now
    if running and now - since < limit_s:
        if since == now:
            atomic_json(path, {"release": key, "since": since})
        return {"outcome": "deferred", "reason": LEAD_RUNNING, "release": key, "leads_running": running,
                "waited_s": round(now - since, 1)}
    if not running:
        path.unlink(missing_ok=True)  # an earlier release's wait never carries over to a later deferral
    return None


def release_dir(root: Path, release: str) -> Path:
    """`rel:<hex>` is staged in `rel-<hex>/`; a legacy `sha256:<hex>` in its `sha256-<hex>/`."""
    return root / release.replace(":", "-")


def read_pointer(root: Path) -> dict[str, object]:
    path = root / "pointer.json"
    if not path.exists():
        return {"current": None, "previous": None, "pending": False, "rejected": []}
    try:
        value: object = json.loads(path.read_text())
        if not isinstance(value, dict):
            raise TypeError("not an object")
        row = cast(dict[str, object], value)
        for key, pattern in (("current", RELEASE), ("previous", RELEASE),
                             ("current_digest", DIGEST), ("previous_digest", DIGEST)):
            item = row.get(key)
            if item is not None and (not isinstance(item, str) or not pattern.fullmatch(item)):
                raise ValueError(f"invalid {key}")
        rejected = row.get("rejected", [])
        if not isinstance(row.get("pending"), bool) or not isinstance(rejected, list):
            raise TypeError("invalid transaction")
        if not all(isinstance(item, str) and RELEASE.fullmatch(item) for item in cast(list[object], rejected)):
            raise ValueError("invalid rejected")
        return row
    except (OSError, ValueError, TypeError) as exc:
        raise Refused(f"unreadable pointer: {type(exc).__name__}") from exc


def atomic_json(path: Path, row: dict[str, object]) -> None:
    """Persist the intent before any restart, including across a machine crash."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temp = path.with_suffix(".tmp")
    with temp.open("w") as output:
        json.dump(row, output, sort_keys=True)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def gate_reason(gate: dict[str, object], *, agent: str, ref: str, pinned: str) -> str | None:
    """None when `gate` is a complete slot pass of the image pinned now (`ref`@`pinned`)."""
    digest = gate.get("image_digest")
    cases = gate.get("cases")
    if gate.get("agent") != agent or gate.get("verdict") != "pass" or gate.get("store_error"):
        return "a stored slot pass is required"
    if gate.get("signature") != "verified":
        return "slot record has no verified image signature"
    if not isinstance(digest, str) or not DIGEST.fullmatch(digest):
        return "slot record names no image digest"
    if gate.get("image") != f"{ref}@{digest}":
        return "slot image and digest disagree"
    if digest != pinned:
        return "pin changed since bench"
    if not isinstance(gate.get("inputs_sha256"), str) or not INPUTS.fullmatch(str(gate["inputs_sha256"])):
        return "slot record names no release inputs"
    if not isinstance(cases, list) or not cases:
        return "slot record has no graded cases"
    if not all(isinstance(case, dict) and cast(dict[str, object], case).get("passed") is True for case in cast(list[object], cases)):
        return "not every slot case passed"
    return None


def digest_of(state: dict[str, object], which: str) -> str | None:
    """The image digest of the `current` or `previous` release; a legacy key is its own digest."""
    digest, release = state.get(f"{which}_digest"), state.get(which)
    if isinstance(digest, str):
        return digest
    return release if isinstance(release, str) and release.startswith("sha256:") else None


def _rollback(root: Path, runtime: Runtime, state: dict[str, object], reason: str, *,
              transient_s: float | None = None) -> dict[str, object]:
    failed, failed_digest = str(state["current"]), digest_of(state, "current")
    previous, previous_digest = cast("str | None", state.get("previous")), digest_of(state, "previous")
    # Do not clear pending until restoring the old runtime succeeds. A failed rollback is
    # retried by ExecStopPost and on the next invocation, never mistaken for a healthy swap.
    try:
        runtime.activate(previous)
    except UnitMissing as missing:
        return _keep_candidate(root, runtime, state, f"{reason}; previous release: {missing}")
    rejected = cast(list[str], state.get("rejected") or [])
    state.update(current=previous, current_digest=previous_digest, previous=failed, previous_digest=failed_digest,
                 pending=False, rejected=sorted({*rejected, failed}))
    result = {"outcome": "rolled_back", "reason": reason, "release": failed, "image_digest": failed_digest,
              "previous_release": previous, "previous_digest": previous_digest,
              "slot_run_id": state.get("slot_run_id")}
    if transient_s is not None:
        result["transient_s"] = round(transient_s, 1)
    atomic_json(root / "last-swap.json", result)
    atomic_json(root / "pointer.json", state)
    return result


def _keep_candidate(root: Path, runtime: Runtime, state: dict[str, object], reason: str) -> dict[str, object]:
    """The previous release kept no unit (an older layout), so no retry can restore it, and
    stopping the candidate would leave the agent down. Activate the candidate instead; only once
    it runs is the result saved and then the transaction closed. Until then `pending` stays set,
    so a crash or a failed start is retried by the next recover, never mistaken for a kept swap."""
    failed = str(state["current"])
    runtime.activate(failed)
    result: dict[str, object] = {
        "outcome": ROLLBACK_FAILED, "reason": reason[:300], "release": failed,
        "image_digest": digest_of(state, "current"), "previous_release": state.get("previous"),
        "previous_digest": digest_of(state, "previous"), "slot_run_id": state.get("slot_run_id")}
    atomic_json(root / "last-swap.json", result)
    state["pending"] = False
    atomic_json(root / "pointer.json", state)
    return result


def recover(*, root: Path, runtime: Runtime) -> dict[str, object] | None:
    """An interrupted transaction rolls back even if a hold arrived during its watch."""
    state = read_pointer(root)
    if state.get("pending"):
        with leads_lock(root, shared=False):
            return _rollback(root, runtime, state, "interrupted health watch")
    return None


def promote(*, root: Path, gate: dict[str, object], runtime: Runtime, hold: Path,
            agent: str, release: Callable[[], Release], lead_wait_s: float,
            clock: Callable[[], float] = time.time,
            sleep: Callable[[float], None] = time.sleep,
            hold_check: Callable[[], bool] | None = None) -> dict[str, object]:
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    recovered = recover(root=root, runtime=runtime)
    if recovered is not None:
        return recovered
    state = read_pointer(root)
    if hold.exists() or hold.is_symlink() or (hold_check is not None and hold_check()):
        return {"outcome": "held", "reason": "hold.json is present"}
    # The pin is read now, from the release deployed now, not when the slot ran.
    deployed = release()
    if deployed.pin.digest == PLACEHOLDER_DIGEST:
        return {"outcome": "refused", "reason": "image_unpinned"}
    reason = gate_reason(gate, agent=agent, ref=deployed.pin.ref, pinned=deployed.pin.digest)
    if reason:
        return {"outcome": "refused", "reason": reason}
    digest = str(gate["image_digest"])
    key = f"rel:{gate['inputs_sha256']}"
    if key == state.get("current"):
        # A matching pointer proves only what was promoted; since then a reboot can stop the unit
        # and an image prune can delete its image.
        try:
            repaired = runtime.ensure_running(deployed.pin)
        except Refused as error:
            return {"outcome": "down", "reason": str(error), "release": key}
        if repaired:
            return {"outcome": "repaired", "reason": repaired, "release": key}
        return {"outcome": "unchanged", "reason": "slot-passed release is already live"}
    if key in cast(list[str], state.get("rejected") or []):
        return {"outcome": "refused", "reason": "release previously rolled back; re-pin or change it"}
    waiting = lead_wait(root, runtime, key, clock(), lead_wait_s)
    if waiting is not None:
        return waiting
    runtime.prepare(gate, deployed)
    # Loading can take time. A hold, or a lead run, that arrived meanwhile must prevent the cutover.
    if hold.exists() or hold.is_symlink() or (hold_check is not None and hold_check()):
        return {"outcome": "held", "reason": "hold.json arrived before cutover"}
    # From here to the end of the watch no lead run can start: the dispatcher needs this lock to claim one.
    with leads_lock(root, shared=False):
        return _cut_over(root, gate, runtime, state, key, digest, lead_wait_s, clock, sleep)


def _cut_over(root: Path, gate: dict[str, object], runtime: Runtime, state: dict[str, object], key: str, digest: str,
              lead_wait_s: float, clock: Callable[[], float], sleep: Callable[[float], None]) -> dict[str, object]:
    waiting = lead_wait(root, runtime, key, clock(), lead_wait_s)
    if waiting is not None:
        return waiting
    (root / DEFERRED).unlink(missing_ok=True)
    started = clock()
    state.update(current=key, current_digest=digest, previous=state.get("current"),
                 previous_digest=digest_of(state, "current"), pending=True,
                 slot_run_id=gate["run_id"], started_at=started)
    atomic_json(root / "pointer.json", state)
    try:
        runtime.activate(key)
        bad_since: float | None = None
        longest = 0.0
        while True:
            failure = runtime.health(started)
            now = clock()
            if isinstance(failure, Transient):
                bad_since = now if bad_since is None else bad_since
                longest = max(longest, now - bad_since)
                if now - bad_since >= TRANSIENT_S:
                    return _rollback(root, runtime, state, f"{failure} for {round(now - bad_since)} s",
                                     transient_s=longest)
            elif failure:
                return _rollback(root, runtime, state, failure, transient_s=longest)
            else:
                bad_since = None
            # The window ends on a good reading: an outage still open at its end is watched until it clears or lasts.
            if now - started >= WINDOW_S and bad_since is None:
                break
            sleep(POLL_S if bad_since is not None else min(POLL_S, WINDOW_S - (now - started)))
    except Exception as exc:  # noqa: BLE001 - every watch/start fault must restore the previous runtime
        return _rollback(root, runtime, state, f"{type(exc).__name__}: {exc}"[:300])
    state["pending"] = False
    result = {"outcome": "kept", "reason": "health watch passed", "release": key, "image_digest": digest,
              "previous_release": state.get("previous"), "previous_digest": state.get("previous_digest"),
              "slot_run_id": gate["run_id"],
              "watch_s": round(clock() - started, 1), "transient_s": round(longest, 1)}
    atomic_json(root / "last-swap.json", result)
    atomic_json(root / "pointer.json", state)
    return result
