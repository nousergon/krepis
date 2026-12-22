"""Promote only a slot-passed release of the pinned, signed agent image; retain and recover the
previous runtime.

A release is `rel:<inputs_sha256>`: the image digest, the role, the policies, the committed config
and the prompts together, so a role-only change is a new release. A pointer written before the
re-key names a release by its image digest, `sha256:<hex>`; it is read, never written."""
from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

from .image import Release
from .settings import PLACEHOLDER_DIGEST, ImagePin

WINDOW_S = 15 * 60
POLL_S = 10
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
RELEASE = re.compile(r"(?:rel|sha256):[0-9a-f]{64}")
INPUTS = re.compile(r"[0-9a-f]{64}")
#: Reason codes for an unchanged release found stopped or without its local image: `repaired`
#: outcomes, then the `down` one; an image that cannot be restored is `down` with image.py's code.
LIVE_UNIT_RESTARTED = "live_unit_restarted"
LIVE_IMAGE_RESTORED = "live_image_restored"
LIVE_UNIT_NOT_RUNNING = "live_unit_not_running"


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


def _rollback(root: Path, runtime: Runtime, state: dict[str, object], reason: str) -> dict[str, object]:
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
    atomic_json(root / "last-swap.json", result)
    atomic_json(root / "pointer.json", state)
    return result


def _keep_candidate(root: Path, runtime: Runtime, state: dict[str, object], reason: str) -> dict[str, object]:
    """The previous release kept no unit (an older layout), so a retry can never restore it and
    stopping the candidate would leave the agent down. Close the transaction with the candidate
    still current, then make sure it runs; the outcome is an error so its check turns red."""
    failed = str(state["current"])
    state["pending"] = False
    result: dict[str, object] = {
        "outcome": ROLLBACK_FAILED, "reason": reason[:300], "release": failed,
        "image_digest": digest_of(state, "current"), "previous_release": state.get("previous"),
        "previous_digest": digest_of(state, "previous"), "slot_run_id": state.get("slot_run_id")}
    atomic_json(root / "pointer.json", state)
    try:
        runtime.activate(failed)
    except Exception as exc:  # noqa: BLE001 - the transaction is closed; the live check reports a stopped unit
        result["reason"] = f"{reason}; candidate restart: {type(exc).__name__}: {exc}"[:300]
    atomic_json(root / "last-swap.json", result)
    return result


def recover(*, root: Path, runtime: Runtime) -> dict[str, object] | None:
    """An interrupted transaction rolls back even if a hold arrived during its watch."""
    state = read_pointer(root)
    if state.get("pending"):
        return _rollback(root, runtime, state, "interrupted health watch")
    return None


def promote(*, root: Path, gate: dict[str, object], runtime: Runtime, hold: Path,
            agent: str, release: Callable[[], Release],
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
    runtime.prepare(gate, deployed)
    # Loading can take time. A hold that arrived meanwhile must prevent the cutover.
    if hold.exists() or hold.is_symlink() or (hold_check is not None and hold_check()):
        return {"outcome": "held", "reason": "hold.json arrived before cutover"}
    started = clock()
    state.update(current=key, current_digest=digest, previous=state.get("current"),
                 previous_digest=digest_of(state, "current"), pending=True,
                 slot_run_id=gate["run_id"], started_at=started)
    atomic_json(root / "pointer.json", state)
    try:
        runtime.activate(key)
        while True:
            failure = runtime.health(started)
            if failure:
                return _rollback(root, runtime, state, failure)
            if clock() - started >= WINDOW_S:
                break
            sleep(min(POLL_S, WINDOW_S - (clock() - started)))
    except Exception as exc:  # noqa: BLE001 - every watch/start fault must restore the previous runtime
        return _rollback(root, runtime, state, f"{type(exc).__name__}: {exc}"[:300])
    state["pending"] = False
    result = {"outcome": "kept", "reason": "health watch passed", "release": key, "image_digest": digest,
              "previous_release": state.get("previous"), "previous_digest": state.get("previous_digest"),
              "slot_run_id": gate["run_id"],
              "watch_s": round(clock() - started, 1)}
    atomic_json(root / "last-swap.json", result)
    atomic_json(root / "pointer.json", state)
    return result
