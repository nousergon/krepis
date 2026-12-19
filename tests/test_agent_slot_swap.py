"""Exercise promotion with durable pointer files and a fake runtime."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from krepis.agent_slot import swap

OLD = "sha256:" + "1" * 64
NEW = "sha256:" + "2" * 64


class Runtime:
    def __init__(self) -> None:
        self.running = OLD
        self.starts: list[str] = []
        self.failure: str | None = None
        self.prepared = False

    def prepare(self, record: dict[str, object]) -> None:
        self.prepared = True

    def activate(self, digest: str | None) -> None:
        self.running = digest or "bundle"
        self.starts.append(self.running)

    def health(self, since: float) -> str | None:
        return self.failure


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def gate(**updates: object) -> dict[str, object]:
    return {"agent": "example", "ops_sha": "a" * 40, "run_id": "example/test", "verdict": "pass",
            "inputs_sha256": "b" * 64, "image_digest": NEW, "image": "localhost/agent-example@" + NEW,
            "reason": "1/1 passed", "cases": [{"passed": True, "audience": "dm", "case": "who", "failed": []}], **updates}


def run(root: Path, runtime: Runtime, record: dict[str, object] | None = None,
        hold: Path | None = None) -> dict[str, object]:
    clock = Clock()
    return swap.promote(root=root, gate=record or gate(), runtime=runtime,
                        agent="example", image_repository="localhost/agent-example",
                        hold=hold or root / "hold.json", clock=clock, sleep=clock.sleep)


def pointer(root: Path) -> dict[str, object]:
    return json.loads((root / "pointer.json").read_text())


def seed(root: Path) -> None:
    (root / "pointer.json").write_text(json.dumps({"current": OLD, "previous": None, "pending": False}))


def test_slot_pass_is_required_before_any_live_change(tmp_path: Path) -> None:
    runtime = Runtime()
    result = run(tmp_path, runtime, gate(verdict="fail"))
    assert result["outcome"] == "refused"
    assert runtime.starts == [] and not runtime.prepared
    assert not (tmp_path / "pointer.json").exists()


_CASES_INCOMPLETE_OR_MISMATCHED_GATE_CANNOT_SWAP = [
    {"store_error": "database unavailable"}, {"cases": []},
    {"cases": [{"passed": False}]}, {"image_digest": "latest"},
    {"agent": "other"}, {"image": "localhost/agent-example@" + OLD},
]


def _check_incomplete_or_mismatched_gate_cannot_swap(tmp_path: Path, updates: dict[str, object]) -> None:
    runtime = Runtime()
    assert run(tmp_path, runtime, gate(**updates))["outcome"] == "refused"
    assert not runtime.prepared and not runtime.starts


@pytest.mark.parametrize("updates", _CASES_INCOMPLETE_OR_MISMATCHED_GATE_CANNOT_SWAP)
def test_incomplete_or_mismatched_gate_cannot_swap(tmp_path, updates):
    _check_incomplete_or_mismatched_gate_cannot_swap(tmp_path, updates)


_CASES_HOLD_PRESENCE_STOPS_PROMOTION_EVEN_IF_EMPTY_OR_MALFORMED = ["{}", '{"active": false}', "not json"]


def _check_hold_presence_stops_promotion_even_if_empty_or_malformed(tmp_path: Path, body: str) -> None:
    seed(tmp_path)
    (tmp_path / "hold.json").write_text(body)
    runtime = Runtime()
    assert run(tmp_path, runtime)["outcome"] == "held"
    assert pointer(tmp_path)["current"] == OLD
    assert not runtime.prepared and not runtime.starts


@pytest.mark.parametrize("body", _CASES_HOLD_PRESENCE_STOPS_PROMOTION_EVEN_IF_EMPTY_OR_MALFORMED)
def test_hold_presence_stops_promotion_even_if_empty_or_malformed(tmp_path, body):
    _check_hold_presence_stops_promotion_even_if_empty_or_malformed(tmp_path, body)


def test_slot_pass_swaps_exact_digest_and_retains_previous(tmp_path: Path) -> None:
    seed(tmp_path)
    runtime = Runtime()
    result = run(tmp_path, runtime)
    assert result["outcome"] == "kept"
    assert runtime.running == NEW
    assert pointer(tmp_path)["current"] == NEW
    assert pointer(tmp_path)["previous"] == OLD
    assert pointer(tmp_path)["pending"] is False
    assert result["slot_run_id"] == "example/test"
    assert result["watch_s"] >= 900


def test_failed_health_rolls_back_and_bad_digest_is_not_retried(tmp_path: Path) -> None:
    seed(tmp_path)
    runtime = Runtime()
    runtime.failure = "disconnected"
    result = run(tmp_path, runtime)
    assert result["outcome"] == "rolled_back" and result["reason"] == "disconnected"
    assert runtime.running == OLD
    assert pointer(tmp_path)["current"] == OLD
    assert NEW in pointer(tmp_path)["rejected"]
    runtime.failure = None
    assert run(tmp_path, runtime)["outcome"] == "refused"
    assert runtime.starts == [NEW, OLD]


def test_first_cutover_failure_restores_bundle_unit(tmp_path: Path) -> None:
    runtime = Runtime()
    runtime.failure = "start failed"
    assert run(tmp_path, runtime)["outcome"] == "rolled_back"
    assert runtime.running == "bundle"
    assert pointer(tmp_path)["current"] is None


def test_terminated_watch_is_recovered_before_any_other_promotion(tmp_path: Path) -> None:
    (tmp_path / "pointer.json").write_text(json.dumps({
        "current": NEW, "previous": OLD, "pending": True, "slot_run_id": "example/test",
        "rejected": [], "started_at": 1000,
    }))
    runtime = Runtime()
    result = swap.recover(root=tmp_path, runtime=runtime)
    assert result is not None and result["outcome"] == "rolled_back"
    assert runtime.running == OLD and not pointer(tmp_path)["pending"]
    assert NEW in pointer(tmp_path)["rejected"]


def test_start_exception_also_restores_previous(tmp_path: Path) -> None:
    seed(tmp_path)

    class Broken(Runtime):
        def activate(self, digest: str | None) -> None:
            super().activate(digest)
            if digest == NEW:
                raise RuntimeError("restart failed")

    runtime = Broken()
    assert run(tmp_path, runtime)["outcome"] == "rolled_back"
    assert runtime.running == OLD


def test_existing_digest_is_noop_without_restart_or_watch(tmp_path: Path) -> None:
    seed(tmp_path)
    runtime = Runtime()
    assert run(tmp_path, runtime, gate(image_digest=OLD, image="localhost/agent-example@" + OLD))["outcome"] == "unchanged"
    assert runtime.starts == [] and not runtime.prepared


def test_corrupt_pointer_never_becomes_first_cutover(tmp_path: Path) -> None:
    (tmp_path / "pointer.json").write_text("not json")
    runtime = Runtime()
    with pytest.raises(swap.Refused, match="pointer"):
        run(tmp_path, runtime)
    assert not runtime.starts


def test_rollback_failure_keeps_pending_for_next_recovery(tmp_path: Path) -> None:
    seed(tmp_path)

    class Broken(Runtime):
        def activate(self, digest: str | None) -> None:
            if digest == OLD:
                raise RuntimeError("old image could not start")
            super().activate(digest)

    runtime = Broken()
    runtime.failure = "disconnected"
    with pytest.raises(RuntimeError, match="old image"):
        run(tmp_path, runtime)
    assert pointer(tmp_path)["pending"] is True


def test_hold_arriving_during_prepare_prevents_cutover(tmp_path: Path) -> None:
    seed(tmp_path)

    class Held(Runtime):
        def prepare(self, record: dict[str, object]) -> None:
            (tmp_path / "hold.json").write_text("{}")

    runtime = Held()
    assert run(tmp_path, runtime)["outcome"] == "held"
    assert pointer(tmp_path)["current"] == OLD and not runtime.starts


def test_fetched_hold_arriving_during_prepare_prevents_cutover(tmp_path: Path) -> None:
    seed(tmp_path)
    held = False

    class Held(Runtime):
        def prepare(self, record: dict[str, object]) -> None:
            nonlocal held
            held = True

    runtime, clock = Held(), Clock()
    result = swap.promote(root=tmp_path, gate=gate(), runtime=runtime,
                        agent="example", image_repository="localhost/agent-example",
                          hold=tmp_path / "hold.json", hold_check=lambda: held,
                          clock=clock, sleep=clock.sleep)
    assert result["outcome"] == "held"
    assert pointer(tmp_path)["current"] == OLD and not runtime.starts
