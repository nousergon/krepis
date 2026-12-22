"""Verify Agens health publication with local fixtures."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from krepis.agent_slot import (
    live,
    publish_agens_health,
)
from krepis.agent_slot.publish_agens_health import HealthPublishSettings
from krepis.agent_slot.settings import Settings
from tests import test_agent_slot

deployment = test_agent_slot.deployment
settings = test_agent_slot.settings

NOW = datetime(2025, 1, 2, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (None, "Agens heartbeat missing or unreadable"),
        ("[]", "Agens heartbeat missing or unreadable"),
        ('{"updated": true}', "Agens heartbeat stale"),
        ('{"updated": 0}', "Agens heartbeat stale"),
        (json.dumps({"updated": NOW.timestamp() + 1}), "Agens heartbeat stale"),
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
    record = publish_agens_health.health_record(path, NOW, 60, 300, "worker")
    assert record["state"] == ("unobserved" if body in (None, "[]") else "degraded")
    assert expected in record["worker"]["reasons"]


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
        record = publish_agens_health.health_record(heartbeat, now, 60, 300, health.details_key)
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


@pytest.mark.parametrize(("body", "down"), [
    (None, True),
    (json.dumps({"updated": NOW.timestamp() - 301, "connected": True, "inference_available": True}), True),
    (json.dumps({"updated": NOW.timestamp() - 120, "connected": True, "inference_available": True}), False),
])
def test_health_fails_unit_when_heartbeat_stale(tmp_path: Path, settings: Settings,
                                                deployment: live.LiveSettings, monkeypatch: pytest.MonkeyPatch,
                                                body: str | None, down: bool) -> None:
    doc = test_agent_slot.config_document(settings, deployment, agent="worker")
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

    def build(**fields: object) -> dict[str, object]:
        return {**fields, "now": str(fields["now"])}

    # nousergon_lib is a host extra, absent from some test interpreters.
    monkeypatch.setattr(publish_agens_health, "import_module", lambda _name: SimpleNamespace(build=build))
    check_id = doc["live"]["worker"]["health_publish"]["check_id"]
    # Down fails the unit so its ExecStopPost writer pages, after the error envelope is published.
    assert publish_agens_health.main(["--config", str(config), "--agent", "worker"]) == (1 if down else 0)
    envelope = json.loads(s3.objects[settings.bucket, settings.check_path(f"{check_id}/latest.json")])
    assert envelope["status"] == ("error" if down else "attention")


def test_stop_post_reads_the_same_check_identity_and_cadence(tmp_path: Path, settings: Settings,
                                                            deployment: live.LiveSettings) -> None:
    doc = test_agent_slot.config_document(settings, deployment, agent="worker")
    doc["live"]["worker"]["health_publish"].update(label="Sample worker", cadence_minutes=17)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(doc))
    writer = tmp_path / "writer.py"
    writer.write_text("def main(args):\n    assert args == ['sample_check', '17', 'Sample worker']\n    return 19\n")
    assert publish_agens_health.main(
        ["--config", str(config), "--agent", "worker", "--emit-stop-post", str(writer)]
    ) == 19
