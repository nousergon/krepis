"""Promote only a slot-passed agent image; retain and recover the previous runtime."""
from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

WINDOW_S = 15 * 60
POLL_S = 10
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")


class Refused(ValueError):
    """A live change cannot be made safely."""


class Runtime(Protocol):
    def prepare(self, record: dict[str, object]) -> None: ...
    def activate(self, digest: str | None) -> None: ...
    def health(self, since: float) -> str | None: ...


def read_pointer(root: Path) -> dict[str, object]:
    path = root / "pointer.json"
    if not path.exists():
        return {"current": None, "previous": None, "pending": False, "rejected": []}
    try:
        value: object = json.loads(path.read_text())
        if not isinstance(value, dict):
            raise TypeError("not an object")
        row = cast(dict[str, object], value)
        for key in ("current", "previous"):
            item = row.get(key)
            if item is not None and (not isinstance(item, str) or not DIGEST.fullmatch(item)):
                raise ValueError(f"invalid {key}")
        if not isinstance(row.get("pending"), bool) or not isinstance(row.get("rejected", []), list):
            raise TypeError("invalid transaction")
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


def gate_reason(gate: dict[str, object], *, agent: str, image_repository: str) -> str | None:
    digest = gate.get("image_digest")
    cases = gate.get("cases")
    if gate.get("agent") != agent or gate.get("verdict") != "pass" or gate.get("store_error"):
        return "a stored slot pass is required"
    if not isinstance(digest, str) or not DIGEST.fullmatch(digest):
        return "slot record names no image digest"
    if gate.get("image") != f"{image_repository}@{digest}":
        return "slot image and digest disagree"
    if not isinstance(cases, list) or not cases:
        return "slot record has no graded cases"
    if not all(isinstance(case, dict) and cast(dict[str, object], case).get("passed") is True for case in cast(list[object], cases)):
        return "not every slot case passed"
    return None


def _rollback(root: Path, runtime: Runtime, state: dict[str, object], reason: str) -> dict[str, object]:
    failed = str(state["current"])
    previous = cast("str | None", state.get("previous"))
    # Do not clear pending until restoring the old runtime succeeds. A failed rollback is
    # retried by ExecStopPost and on the next invocation, never mistaken for a healthy swap.
    runtime.activate(previous)
    rejected = cast(list[str], state.get("rejected") or [])
    state.update(current=previous, previous=failed, pending=False,
                 rejected=sorted({*rejected, failed}))
    result = {"outcome": "rolled_back", "reason": reason, "image_digest": failed,
              "previous_digest": previous, "slot_run_id": state.get("slot_run_id")}
    atomic_json(root / "last-swap.json", result)
    atomic_json(root / "pointer.json", state)
    return result


def recover(*, root: Path, runtime: Runtime) -> dict[str, object] | None:
    """An interrupted transaction rolls back even if a hold arrived during its watch."""
    state = read_pointer(root)
    if state.get("pending"):
        return _rollback(root, runtime, state, "interrupted health watch")
    return None


def promote(*, root: Path, gate: dict[str, object], runtime: Runtime, hold: Path,
            agent: str, image_repository: str,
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
    reason = gate_reason(gate, agent=agent, image_repository=image_repository)
    if reason:
        return {"outcome": "refused", "reason": reason}
    digest = str(gate["image_digest"])
    if digest == state.get("current"):
        return {"outcome": "unchanged", "reason": "slot-passed digest is already live"}
    if digest in cast(list[str], state.get("rejected") or []):
        return {"outcome": "refused", "reason": "digest previously rolled back; rebuild it"}
    runtime.prepare(gate)
    # Loading can take time. A hold that arrived meanwhile must prevent the cutover.
    if hold.exists() or hold.is_symlink() or (hold_check is not None and hold_check()):
        return {"outcome": "held", "reason": "hold.json arrived before cutover"}
    started = clock()
    state.update(current=digest, previous=state.get("current"), pending=True,
                 slot_run_id=gate["run_id"], started_at=started)
    atomic_json(root / "pointer.json", state)
    try:
        runtime.activate(digest)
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
    result = {"outcome": "kept", "reason": "health watch passed", "image_digest": digest,
              "previous_digest": state.get("previous"), "slot_run_id": gate["run_id"],
              "watch_s": round(clock() - started, 1)}
    atomic_json(root / "last-swap.json", result)
    atomic_json(root / "pointer.json", state)
    return result
