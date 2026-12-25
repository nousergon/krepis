"""Verify Agens health publication with local fixtures."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from krepis.agent_slot import (
    failure_page,
    live,
    network,
    publish_agens_health,
    slot,
)
from krepis.agent_slot.publish_agens_health import HealthPublishSettings
from krepis.agent_slot.settings import Settings
from tests import test_agent_slot

deployment = test_agent_slot.deployment
settings = test_agent_slot.settings

NOW = datetime(2025, 1, 2, tzinfo=timezone.utc)
ISOLATED = network.Isolation(details={"guard_drops": 0, "router_status": 401})


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (None, "Agens heartbeat missing or unreadable"),
        ("[]", "Agens heartbeat missing or unreadable"),
        ('{"updated": true}', "Agens heartbeat stale"),
        ('{"updated": 0}', "Agens heartbeat stale"),
        (json.dumps({"updated": NOW.timestamp() + 1}), "Agens heartbeat clock wrong: beat 1.0 s in the future"),
        (json.dumps({"updated": NOW.timestamp(), "connected": False}), "agent disconnected"),
        (json.dumps({"updated": NOW.timestamp(), "connected": True}), "inference unavailable"),
        (json.dumps({"updated": NOW.timestamp(), "connected": True, "inference_available": True,
                     "recovery_fenced": True}), "recovery fenced"),
    ],
)
def test_health_refuses_missing_stale_or_degraded_heartbeat(tmp_path: Path, body: str | None,
                                                         expected: str) -> None:
    path = tmp_path / "heartbeat.json"
    if body is not None:
        path.write_text(body)
    record = publish_agens_health.health_record(path, lambda: NOW, 60, 300, "worker", isolation=ISOLATED)
    assert record["state"] == ("unobserved" if body in (None, "[]") else "degraded")
    assert expected in record["worker"]["reasons"]


def test_a_beat_written_while_the_record_is_built_is_healthy(tmp_path: Path) -> None:
    """The network probe takes seconds; a beat the agent writes meanwhile once read as from the future,
    so stale and down, and paged. The clock is read after the heartbeat."""
    path = tmp_path / "heartbeat.json"
    beat = {"connected": True, "inference_available": True, "jobs": {"delivered": 0, "failed": 0}}
    path.write_text(json.dumps({**beat, "updated": NOW.timestamp() - 10}))

    def clock() -> datetime:
        # The agent beats again just as the publisher looks at the time.
        path.write_text(json.dumps({**beat, "updated": NOW.timestamp() + 3}))
        return NOW

    record = publish_agens_health.health_record(path, clock, 60, 300, "worker", isolation=ISOLATED)
    assert (record["state"], record["down"]) == ("healthy", False)


@pytest.mark.parametrize(("started", "detail"), [
    (NOW.timestamp() - 30, ": no beat for 90 s; restarted 30 s ago"),
    (NOW.timestamp() - 3600, ": no beat for 90 s; process up 3600 s, so it stopped beating"),
    (None, ""),
])
def test_a_stale_beat_says_whether_the_agent_restarted_or_stopped_beating(tmp_path: Path, started: float | None,
                                                                          detail: str) -> None:
    path = tmp_path / "heartbeat.json"
    path.write_text(json.dumps({"updated": NOW.timestamp() - 90, "connected": True, "inference_available": True,
                                **({} if started is None else {"started": started})}))
    record = publish_agens_health.health_record(path, lambda: NOW, 60, 300, "worker", isolation=ISOLATED)
    assert record["state_reason"] == "Agens heartbeat stale" + detail


@pytest.mark.parametrize(("failed", "last", "red"), [(2, "github_token_failed", False), (3, "github_token_failed", True),
                                                   (5, "not a code; with text", True)])
def test_tool_calls_that_cannot_run_turn_health_red_at_the_limit(tmp_path: Path, failed: int, last: str,
                                                                 red: bool) -> None:
    """A teammate that answers but cannot run its tools (no sandbox, no GitHub token) is not healthy: it pages."""
    path = tmp_path / "heartbeat.json"
    path.write_text(json.dumps({"updated": NOW.timestamp(), "connected": True, "inference_available": True,
                                "tools": {"failed": failed, "window_s": 3600, "last": last}}))
    record = publish_agens_health.health_record(path, lambda: NOW, 60, 300, "worker", isolation=ISOLATED,
                                                tool_failure_limit=HealthPublishSettings.model_fields[
                                                    "tool_failure_limit"].default)
    assert record["worker"]["tool_failures"] == failed
    assert (record["state"], record["tools_failing"], publish_agens_health.failing(record)) == (
        ("degraded", True, True) if red else ("healthy", False, False))
    if red:
        # Only a fixed code reaches the reason; anything else reads as "other".
        assert record["state_reason"] == f"{failed} tool calls could not run in the last hour (last: " \
            f"{last if last.isidentifier() else 'other'})"


def test_publication_keeps_the_latest_daily_sample_for_the_shared_window(tmp_path: Path,
                                                                        settings: Settings) -> None:
    outbox = tmp_path / "outbox"
    health = HealthPublishSettings(check_id="sample_check", label="Sample worker", cadence_minutes=5,
                                   stale_after_s=300, record_key="worker/health.json",
                                   details_key="worker", metrics_outbox=str(outbox),
                                   run_id_prefix="worker:", run_key="worker-health",
                                   run_name="Worker health", run_source="worker-publisher")
    heartbeat = tmp_path / "heartbeat.json"
    s3 = test_agent_slot.ObjectStore()
    sent: list[dict[str, object]] = []
    window: datetime | None = None

    def write_window(_at: datetime) -> datetime | None:
        return window

    def build(**fields: object) -> dict[str, object]:
        now = fields.pop("now")
        return {**fields, "ran_at": str(now)}

    for index in range(4):
        now = NOW + timedelta(minutes=index)
        heartbeat.write_text(json.dumps({"updated": now.timestamp() - 60, "connected": True,
                                         "inference_available": True,
                                         "jobs": {"delivered": index, "failed": False}}))
        record = publish_agens_health.health_record(heartbeat, lambda: now, 60, 300, health.details_key,
                                                     isolation=ISOLATED)
        if index >= 2:
            window = NOW
        publish_agens_health.publish(record, now=now, settings=settings, health=health, s3=s3,
                                     build=build, write_window=write_window, write_health=sent.append)
        if index < 2:
            assert not sent
            assert len(list(outbox.glob("*.json"))) == 1

    [sample] = sent
    assert sample["run_id"] == f"{health.check_id}:{NOW.date()}"
    assert sample["worker"]["jobs"] == {"delivered": 2}
    latest = json.loads(s3.objects[settings.bucket, settings.check_path("worker/health.json")])
    assert latest["worker"]["jobs"] == {"delivered": 3}
    assert latest["stale_after_s"] == health.stale_after_s
    envelope = json.loads(s3.objects[settings.bucket, settings.check_path("sample_check/latest.json")])
    assert envelope["status"] == "ok"
    assert envelope["cadence_minutes"] == health.cadence_minutes
    assert envelope["findings"] == [{"key": "state", "detail": "healthy"}]


@pytest.mark.parametrize(("body", "installed", "status"), [
    (None, True, "error"),
    (None, False, "attention"),
    (json.dumps({"updated": NOW.timestamp() - 301, "connected": True, "inference_available": True}), True, "error"),
    (json.dumps({"updated": NOW.timestamp() - 120, "connected": True, "inference_available": True}), True,
     "attention"),
])
def test_health_fails_unit_when_heartbeat_stale_but_not_before_the_first_install(
        tmp_path: Path, settings: Settings, deployment: live.LiveSettings, monkeypatch: pytest.MonkeyPatch,
        body: str | None, installed: bool, status: str) -> None:
    """A missing heartbeat pages once the agent was installed; before its first install nothing is expected to run,
    so the record needs attention, does not page, and never probes a container that does not exist."""
    down = status == "error"
    doc = test_agent_slot.config_document(settings, deployment, agent="worker")
    if installed:
        Path(deployment.quadlet_path).write_text("[Container]\n")
    heartbeat = tmp_path / "heartbeat.json"
    if body is not None:
        heartbeat.write_text(body)
    doc["live"]["worker"].update(health_path=str(heartbeat), health_fresh_seconds=60)
    doc["live"]["worker"]["health_publish"].update(stale_after_s=300, metrics_outbox=str(tmp_path / "outbox"))
    config = tmp_path / "config.json"
    config.write_text(json.dumps(doc))
    s3 = test_agent_slot.ObjectStore()

    class Now(datetime):
        @classmethod
        def now(cls, tz: object = None) -> datetime:  # type: ignore[override]
            return NOW

    monkeypatch.setattr(publish_agens_health, "datetime", Now)
    monkeypatch.setattr(publish_agens_health.slot, "s3_client", lambda _region: s3)
    monkeypatch.setattr(publish_agens_health.metrics, "flush_metrics", lambda *_a, **_k: None)
    def probe(*_a: object, **_k: object) -> network.Isolation:
        assert installed, "a never-installed agent has no container to probe"
        return ISOLATED

    monkeypatch.setattr(publish_agens_health.network, "probe", probe)

    def build(**fields: object) -> dict[str, object]:
        return {**fields, "now": str(fields["now"])}

    # nousergon_lib is a host extra, absent from some test interpreters.
    monkeypatch.setattr(publish_agens_health, "import_module", lambda _name: SimpleNamespace(build=build))
    check_id = doc["live"]["worker"]["health_publish"]["check_id"]
    # Down fails the unit so its ExecStopPost writer pages, after the error envelope is published.
    assert publish_agens_health.main(["--config", str(config), "--agent", "worker"]) == (1 if down else 0)
    envelope = json.loads(s3.objects[settings.bucket, settings.check_path(f"{check_id}/latest.json")])
    assert envelope["status"] == status
    record = json.loads(s3.objects[settings.bucket, settings.check_path(doc["live"]["worker"]["health_publish"]
                                                                        ["record_key"])])
    assert (record["state"] == "not_installed") is not installed


PAGE = {"headline": "Sample worker is down.", "impact": "Replies stop.",
        "auto_fix": "The unit retries.", "action": "Restart the worker."}
TEXT = "Sample worker is down.\nImpact: Replies stop.\nAuto-fix: The unit retries.\nYou: Restart the worker."


def stop_post(tmp_path: Path, settings: Settings, deployment: live.LiveSettings, monkeypatch: pytest.MonkeyPatch,
              unit: str, s3: test_agent_slot.ObjectStore, page_file: str | None,
              raw: str | None = None) -> list[tuple[str, str]]:
    config = tmp_path / "config.json"
    config.write_text(json.dumps(test_agent_slot.config_document(settings, deployment, agent="worker")))
    registry = tmp_path / "registry"
    registry.mkdir()
    if page_file is not None:
        (registry / f"{page_file}.yaml").write_text(
            raw if raw is not None else json.dumps({"component_id": "x", "unit_failure_alert": PAGE}))
    for key, value in {"SERVICE_RESULT": "exit-code", "EXIT_CODE": "exited", "EXIT_STATUS": "1",
                       "UNIT_FAILURE_ALERT_REGISTRY": str(registry)}.items():
        monkeypatch.setenv(key, value)
    pages: list[tuple[str, str]] = []
    assert failure_page.main([unit, "--config", str(config), "--agent", "worker"], s3=s3,
                             page=lambda text, check: pages.append((text, check))) == 0
    return pages


def test_health_down_pages_even_after_publishing_an_error_envelope(
        tmp_path: Path, settings: Settings, deployment: live.LiveSettings, monkeypatch: pytest.MonkeyPatch) -> None:
    s3 = test_agent_slot.ObjectStore()
    key = settings.check_path("sample_check/latest.json")
    published = json.dumps({"status": "error", "ran_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
    s3.objects[settings.bucket, key] = published.encode()
    assert stop_post(tmp_path, settings, deployment, monkeypatch, "health", s3, "sample_check") == [
        (TEXT, "sample_check")]
    assert s3.objects[settings.bucket, key] == published.encode()  # the run's own verdict stands


def test_slot_failure_pages_with_operator_text(tmp_path: Path, settings: Settings, deployment: live.LiveSettings,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    s3 = test_agent_slot.ObjectStore()
    assert stop_post(tmp_path, settings, deployment, monkeypatch, "slot", s3, "agent-slot-worker") == [
        (TEXT, "agent-slot-worker")]
    envelope = json.loads(s3.objects[settings.bucket, settings.check_path("agent-slot-worker/latest.json")])
    assert envelope["status"] == "error" and envelope["label"] == slot.label("worker")


def test_missing_page_file_logs_and_does_not_page(tmp_path: Path, settings: Settings, deployment: live.LiveSettings,
                                                  monkeypatch: pytest.MonkeyPatch,
                                                  capsys: pytest.CaptureFixture[str]) -> None:
    assert stop_post(tmp_path, settings, deployment, monkeypatch, "health", test_agent_slot.ObjectStore(), None) == []
    assert json.loads(capsys.readouterr().out)["outcome"] == "no_page_file"


def test_malformed_page_file_logs_without_crashing_or_quoting_it(
        tmp_path: Path, settings: Settings, deployment: live.LiveSettings, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    assert stop_post(tmp_path, settings, deployment, monkeypatch, "health", test_agent_slot.ObjectStore(),
                     "sample_check", raw="unit_failure_alert: [secret-looking-line") == []
    out = capsys.readouterr().out
    assert json.loads(out)["outcome"].startswith("page_file_invalid:") and "secret-looking-line" not in out
