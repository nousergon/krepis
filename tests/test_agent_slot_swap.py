"""Exercise promotion with durable pointer files and a fake runtime."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from krepis.agent_slot import swap
from krepis.agent_slot.image import Release
from krepis.agent_slot.settings import PLACEHOLDER_DIGEST, ImagePin, ImageVerify

REF = "registry.example/agent"
OLD_DIGEST = "sha256:" + "1" * 64
NEW_DIGEST = "sha256:" + "2" * 64
OLD = "rel:" + "3" * 64
NEW = "rel:" + "b" * 64
VERIFY = ImageVerify(certificate_identity_regexp="^https://example.com/release$",
                     certificate_oidc_issuer="https://example.com/issuer", source_repository="example/agent")


def release(digest: str = NEW_DIGEST) -> Release:
    return Release(id="r1", pin=ImagePin(ref=REF, digest=digest, verify=VERIFY), role=b"brief")


class Runtime:
    def __init__(self) -> None:
        self.running = OLD
        self.starts: list[str] = []
        self.failure: str | None = None
        self.prepared = False
        self.repair: str | None = None
        self.down: str | None = None
        self.leads = 0

    def prepare(self, record: dict[str, object], release: Release) -> None:
        self.prepared = True

    def activate(self, release: str | None) -> None:
        self.running = release or "bundle"
        self.starts.append(self.running)

    def health(self, since: float) -> str | None:
        return self.failure

    def leads_running(self) -> int:
        return self.leads

    def ensure_running(self, pin: object) -> str | None:
        if self.down:
            raise swap.Refused(self.down)
        return self.repair


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def gate(**updates: object) -> dict[str, object]:
    return {"agent": "example", "ops_sha": "a" * 40, "run_id": "example/test", "verdict": "pass",
            "signature": "verified", "inputs_sha256": "b" * 64, "image_digest": NEW_DIGEST,
            "image": f"{REF}@{NEW_DIGEST}",
            "reason": "1/1 passed", "cases": [{"passed": True, "audience": "dm", "case": "who", "failed": []}], **updates}


LEAD_WAIT_S = 7200.0


def run(root: Path, runtime: Runtime, record: dict[str, object] | None = None,
        hold: Path | None = None, pinned: str = NEW_DIGEST, clock: Clock | None = None) -> dict[str, object]:
    clock = clock or Clock()
    return swap.promote(root=root, gate=record or gate(), runtime=runtime,
                        agent="example", release=lambda: release(pinned), lead_wait_s=LEAD_WAIT_S,
                        hold=hold or root / "hold.json", clock=clock, sleep=clock.sleep)


def pointer(root: Path) -> dict[str, object]:
    return json.loads((root / "pointer.json").read_text())


def seed(root: Path) -> None:
    (root / "pointer.json").write_text(json.dumps({"current": OLD, "current_digest": OLD_DIGEST,
                                                   "previous": None, "pending": False}))


def test_slot_pass_is_required_before_any_live_change(tmp_path: Path) -> None:
    runtime = Runtime()
    result = run(tmp_path, runtime, gate(verdict="fail"))
    assert result["outcome"] == "refused"
    assert runtime.starts == [] and not runtime.prepared
    assert not (tmp_path / "pointer.json").exists()


_CASES_INCOMPLETE_OR_MISMATCHED_GATE_CANNOT_SWAP = [
    {"store_error": "database unavailable"}, {"cases": []},
    {"cases": [{"passed": False}]}, {"image_digest": "latest"},
    {"agent": "other"}, {"image": f"{REF}@{OLD_DIGEST}"}, {"signature": None},
    {"image": f"localhost/agent@{NEW_DIGEST}"}, {"inputs_sha256": "../x"},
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


def test_kill_during_watch_rolls_back(tmp_path: Path) -> None:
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
        def activate(self, release: str | None) -> None:
            super().activate(release)
            if release == NEW:
                raise RuntimeError("restart failed")

    runtime = Broken()
    assert run(tmp_path, runtime)["outcome"] == "rolled_back"
    assert runtime.running == OLD


def test_existing_release_is_noop_without_restart_or_watch(tmp_path: Path) -> None:
    seed(tmp_path)
    runtime = Runtime()
    record = gate(image_digest=OLD_DIGEST, image=f"{REF}@{OLD_DIGEST}", inputs_sha256=OLD.removeprefix("rel:"))
    assert run(tmp_path, runtime, record, pinned=OLD_DIGEST)["outcome"] == "unchanged"
    assert runtime.starts == [] and not runtime.prepared


def test_unchanged_release_whose_unit_stopped_is_reported_repaired(tmp_path: Path) -> None:
    seed(tmp_path)
    runtime = Runtime()
    runtime.repair = swap.LIVE_UNIT_RESTARTED
    record = gate(image_digest=OLD_DIGEST, image=f"{REF}@{OLD_DIGEST}", inputs_sha256=OLD.removeprefix("rel:"))
    result = run(tmp_path, runtime, record, pinned=OLD_DIGEST)
    assert (result["outcome"], result["reason"]) == ("repaired", swap.LIVE_UNIT_RESTARTED)
    assert pointer(tmp_path)["current"] == OLD and not runtime.prepared


def test_unchanged_release_that_cannot_run_is_reported_down(tmp_path: Path) -> None:
    seed(tmp_path)
    runtime = Runtime()
    runtime.down = swap.LIVE_UNIT_NOT_RUNNING
    record = gate(image_digest=OLD_DIGEST, image=f"{REF}@{OLD_DIGEST}", inputs_sha256=OLD.removeprefix("rel:"))
    result = run(tmp_path, runtime, record, pinned=OLD_DIGEST)
    assert (result["outcome"], result["reason"]) == ("down", swap.LIVE_UNIT_NOT_RUNNING)


def test_corrupt_pointer_never_becomes_first_cutover(tmp_path: Path) -> None:
    (tmp_path / "pointer.json").write_text("not json")
    runtime = Runtime()
    with pytest.raises(swap.Refused, match="pointer"):
        run(tmp_path, runtime)
    assert not runtime.starts


def test_rollback_failure_keeps_pending_for_next_recovery(tmp_path: Path) -> None:
    seed(tmp_path)

    class Broken(Runtime):
        def activate(self, release: str | None) -> None:
            if release == OLD:
                raise RuntimeError("old image could not start")
            super().activate(release)

    runtime = Broken()
    runtime.failure = "disconnected"
    with pytest.raises(RuntimeError, match="old image"):
        run(tmp_path, runtime)
    assert pointer(tmp_path)["pending"] is True


def test_hold_arriving_during_prepare_prevents_cutover(tmp_path: Path) -> None:
    seed(tmp_path)

    class Held(Runtime):
        def prepare(self, record: dict[str, object], release: Release) -> None:
            (tmp_path / "hold.json").write_text("{}")

    runtime = Held()
    assert run(tmp_path, runtime)["outcome"] == "held"
    assert pointer(tmp_path)["current"] == OLD and not runtime.starts


def test_fetched_hold_arriving_during_prepare_prevents_cutover(tmp_path: Path) -> None:
    seed(tmp_path)
    held = False

    class Held(Runtime):
        def prepare(self, record: dict[str, object], release: Release) -> None:
            nonlocal held
            held = True

    runtime, clock = Held(), Clock()
    result = swap.promote(root=tmp_path, gate=gate(), runtime=runtime,
                          agent="example", release=release, lead_wait_s=LEAD_WAIT_S,
                          hold=tmp_path / "hold.json", hold_check=lambda: held,
                          clock=clock, sleep=clock.sleep)
    assert result["outcome"] == "held"
    assert pointer(tmp_path)["current"] == OLD and not runtime.starts


def test_gate_refuses_digest_not_equal_to_current_pin(tmp_path: Path) -> None:
    seed(tmp_path)
    runtime = Runtime()
    result = run(tmp_path, runtime, pinned=OLD_DIGEST)
    assert result == {"outcome": "refused", "reason": "pin changed since bench"}
    assert not runtime.prepared and not runtime.starts


def test_placeholder_pin_at_gate_time_is_refused_as_unpinned(tmp_path: Path) -> None:
    runtime = Runtime()
    assert run(tmp_path, runtime, pinned=PLACEHOLDER_DIGEST) == {"outcome": "refused", "reason": "image_unpinned"}
    assert not runtime.prepared


def test_role_only_change_promotes_new_release(tmp_path: Path) -> None:
    seed(tmp_path)
    runtime = Runtime()
    same_image = gate(image_digest=OLD_DIGEST, image=f"{REF}@{OLD_DIGEST}", inputs_sha256="c" * 64)
    result = run(tmp_path, runtime, same_image, pinned=OLD_DIGEST)
    assert result["outcome"] == "kept" and result["release"] == "rel:" + "c" * 64
    assert pointer(tmp_path)["current_digest"] == OLD_DIGEST and runtime.starts == ["rel:" + "c" * 64]


def test_legacy_digest_pointer_rolls_back_after_rekey(tmp_path: Path) -> None:
    (tmp_path / "pointer.json").write_text(json.dumps({"current": OLD_DIGEST, "previous": None, "pending": False}))
    runtime = Runtime()
    runtime.failure = "disconnected"
    result = run(tmp_path, runtime)
    assert result["outcome"] == "rolled_back" and runtime.starts == [NEW, OLD_DIGEST]
    assert swap.release_dir(tmp_path, OLD_DIGEST) == tmp_path / OLD_DIGEST.replace(":", "-")
    state = pointer(tmp_path)
    assert state["current"] == OLD_DIGEST and state["current_digest"] == OLD_DIGEST
    assert state["rejected"] == [NEW]


@pytest.mark.parametrize("current", ["latest", "rel:" + "A" * 64, "sha512:" + "a" * 64, "rel:" + "a" * 63, 7])
def test_pointer_naming_no_release_is_refused_not_treated_as_first_cutover(tmp_path: Path, current: object) -> None:
    (tmp_path / "pointer.json").write_text(json.dumps({"current": current, "pending": False}))
    with pytest.raises(swap.Refused, match="pointer"):
        swap.read_pointer(tmp_path)


class NoOldUnit(Runtime):
    """The previous release kept no unit file (an older layout): activating it changes nothing."""

    def activate(self, release: str | None) -> None:
        if release == OLD:
            raise swap.UnitMissing("no unit file for the previous release")
        super().activate(release)


def test_rollback_to_a_release_without_a_unit_keeps_the_candidate_running(tmp_path: Path) -> None:
    (tmp_path / "pointer.json").write_text(json.dumps({
        "current": NEW, "previous": OLD, "pending": True, "slot_run_id": "example/test",
        "rejected": [], "started_at": 1000,
    }))
    runtime = NoOldUnit()
    result = swap.recover(root=tmp_path, runtime=runtime)
    assert result is not None and result["outcome"] == swap.ROLLBACK_FAILED
    # The transaction is closed, so no later recover stops the agent again.
    assert runtime.running == NEW and pointer(tmp_path)["pending"] is False
    assert pointer(tmp_path)["current"] == NEW and NEW not in pointer(tmp_path)["rejected"]
    assert swap.recover(root=tmp_path, runtime=runtime) is None and runtime.starts == [NEW]


def test_a_candidate_that_cannot_start_keeps_the_transaction_open_for_the_next_recover(tmp_path: Path) -> None:
    (tmp_path / "pointer.json").write_text(json.dumps({
        "current": NEW, "previous": OLD, "pending": True, "slot_run_id": "example/test",
        "rejected": [], "started_at": 1000,
    }))

    class StartFails(NoOldUnit):
        def activate(self, release: str | None) -> None:
            super().activate(release)
            if release == NEW and len(self.starts) == 1:
                raise RuntimeError("start failed")

    runtime = StartFails()
    with pytest.raises(RuntimeError):
        swap.recover(root=tmp_path, runtime=runtime)
    # Nothing claims the candidate is live: the next recover resumes the fallback.
    assert pointer(tmp_path)["pending"] is True and not (tmp_path / "last-swap.json").exists()
    result = swap.recover(root=tmp_path, runtime=runtime)
    assert result is not None and result["outcome"] == swap.ROLLBACK_FAILED
    assert pointer(tmp_path)["pending"] is False and runtime.starts == [NEW, NEW]
    assert json.loads((tmp_path / "last-swap.json").read_text())["outcome"] == swap.ROLLBACK_FAILED


class Readings(Runtime):
    """Health readings from a script, one per poll; the last repeats."""

    def __init__(self, readings: list[str | None]) -> None:
        super().__init__()
        self.readings = readings

    def health(self, since: float) -> str | None:
        return self.readings.pop(0) if len(self.readings) > 1 else self.readings[0]


def test_a_shared_dependency_restart_does_not_condemn_a_release(tmp_path: Path) -> None:
    # The router away for about a minute (six polls), then back: the release is kept, and the outage is recorded.
    away = swap.Transient("candidate inference unavailable")
    result = run(tmp_path, Readings([None] * 3 + [away] * 6 + [None]))
    assert result["outcome"] == "kept" and result["transient_s"] == 50.0
    assert pointer(tmp_path)["current"] == NEW and NEW not in pointer(tmp_path)["rejected"]


def test_a_dependency_reading_that_lasts_condemns_the_release(tmp_path: Path) -> None:
    result = run(tmp_path, Readings([None, swap.Transient("candidate inference unavailable")]))
    assert result["outcome"] == "rolled_back" and result["reason"] == "candidate inference unavailable for 300 s"
    assert result["transient_s"] == swap.TRANSIENT_S and NEW in pointer(tmp_path)["rejected"]


def test_an_outage_open_at_the_end_of_the_window_is_watched_until_it_clears(tmp_path: Path) -> None:
    polls = swap.WINDOW_S // swap.POLL_S
    result = run(tmp_path, Readings([None] * (polls - 2) + [swap.Transient("candidate disconnected")] * 10 + [None]))
    assert result["outcome"] == "kept" and result["watch_s"] > swap.WINDOW_S and result["transient_s"] == 90.0
    # A hard failure still rolls back at once, whatever came before.
    root = tmp_path / "hard"
    root.mkdir()
    result = run(root, Readings([swap.Transient("candidate disconnected"), "candidate failed a live job"]))
    assert result["outcome"] == "rolled_back" and result["reason"] == "candidate failed a live job"


def test_a_swap_never_restarts_the_container_under_a_running_lead(tmp_path: Path) -> None:
    """A lead run executes inside the live container; a cutover that restarted it killed the run (Gen, 2026-12-26)."""
    seed(tmp_path)
    runtime = Runtime()
    runtime.leads = 1
    result = run(tmp_path, runtime)
    assert result["outcome"] == "deferred" and result["reason"] == swap.LEAD_RUNNING
    assert not runtime.prepared and not runtime.starts and pointer(tmp_path)["current"] == OLD
    runtime.leads = 0
    assert run(tmp_path, runtime)["outcome"] == "kept" and runtime.starts == [NEW]
    assert not (tmp_path / swap.DEFERRED).exists()


def test_a_lead_starting_while_the_release_loads_still_defers_the_cutover(tmp_path: Path) -> None:
    seed(tmp_path)

    class Starts(Runtime):
        def prepare(self, record: dict[str, object], release: Release) -> None:
            super().prepare(record, release)
            self.leads = 1

    runtime = Starts()
    assert run(tmp_path, runtime)["outcome"] == "deferred"
    assert pointer(tmp_path)["current"] == OLD and not runtime.starts


def test_back_to_back_leads_delay_a_release_by_one_wait_at_most(tmp_path: Path) -> None:
    """A stuck lead, or one run after another, must not block deploys: the wait counts from the first deferral."""
    seed(tmp_path)
    runtime, clock = Runtime(), Clock()
    runtime.leads = 1
    assert run(tmp_path, runtime, clock=clock)["outcome"] == "deferred"
    clock.now += LEAD_WAIT_S - 1
    assert run(tmp_path, runtime, clock=clock)["outcome"] == "deferred"
    clock.now += 1
    assert run(tmp_path, runtime, clock=clock)["outcome"] == "kept" and runtime.starts == [NEW]


def test_no_lead_run_can_be_dispatched_from_the_last_check_through_the_watch_and_any_rollback(tmp_path: Path) -> None:
    """A run the dispatcher started between the swap's last lead check and its restart, or during its health watch, was
    killed by the cutover or by the rollback."""
    seed(tmp_path)
    blocked: list[bool] = []

    def dispatchable() -> bool:
        with swap.leads_lock(tmp_path, shared=True) as held:
            return held

    class Watched(Runtime):
        def activate(self, release: str | None) -> None:
            blocked.append(not dispatchable())
            super().activate(release)

        def health(self, since: float) -> str | None:
            blocked.append(not dispatchable())
            return "unhealthy"

    assert run(tmp_path, Watched())["outcome"] == "rolled_back"
    assert blocked and all(blocked)  # the cutover, every watch reading and the rollback's restart
    assert dispatchable()  # and released after
    # An interrupted watch that `recover` rolls back holds it too.
    swap.atomic_json(tmp_path / "pointer.json", {**pointer(tmp_path), "pending": True, "previous": OLD})
    blocked.clear()
    swap.recover(root=tmp_path, runtime=Watched())
    assert blocked == [True]
