"""Verify health publication and an in-place migration using only local fixtures."""
from __future__ import annotations

import json
import shlex
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from krepis.agent_slot import (
    live,
    migrate_agent_quadlet,
    publish_agens_health,
    secret_files,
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
    health = HealthPublishSettings("sample_check", "Sample worker", 5, 300,
                                        "worker/health.json", "worker", str(outbox))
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


def config_file(path: Path, settings: Settings, deployment: live.LiveSettings, *,
                health: dict[str, object]) -> Path:
    fields = asdict(settings)
    layout = fields.pop("layout")
    agent = {**asdict(deployment), "health_publish": health}
    path.write_text(json.dumps({"slot": fields, "layout": layout, "live": {"worker": agent}}))
    return path


def test_stop_post_reads_the_same_check_identity_and_cadence(tmp_path: Path, settings: Settings,
                                                            deployment: live.LiveSettings) -> None:
    health = HealthPublishSettings("sample_check", "Sample worker", 17, 300,
                                        "worker/health.json", "worker", str(tmp_path / "outbox"))
    config = config_file(tmp_path / "config.json", settings, deployment, health=asdict(health))
    writer = tmp_path / "writer.py"
    writer.write_text("def main(args):\n    assert args == ['sample_check', '17', 'Sample worker']\n    return 19\n")
    assert publish_agens_health.main(
        ["--config", str(config), "--agent", "worker", "--emit-stop-post", str(writer)]
    ) == 19


def test_migration_updates_installed_and_rollback_units_and_is_idempotent(
    tmp_path: Path, settings: Settings, deployment: live.LiveSettings,
) -> None:
    helper = str(tmp_path / "old helpers" / "secret.py")
    settings = replace(settings, legacy_secret_helper=helper)
    # Existing deployments used a shorter publication config that the migrator need not read.
    config = config_file(tmp_path / "config.json", settings, deployment, health={"check_id": "sample_check"})
    candidate = Path(deployment.root) / "sha256-example" / "worker.container"
    candidate.parent.mkdir(parents=True)
    refs = candidate.parent / "secrets.json"
    original_refs = {"secrets": {"TOKEN": "parameter/name"}, "uid": 1000}
    refs.write_text(json.dumps(original_refs))
    installed = Path(deployment.quadlet_path)
    start = shlex.join((deployment.python, "-I", helper, "write", str(refs)))
    stop = shlex.join((deployment.python, "-I", helper, "remove", deployment.credential_dir))
    for unit in (candidate, installed):
        unit.write_text(f"[Service]\n# previous helper: {helper}\nExecStartPre={start}\nExecStopPost=-{stop}\n")

    assert migrate_agent_quadlet.main(["--config", str(config)]) == 0
    expected = ["[Service]", f"# previous helper: {helper}",
                "ExecStartPre=" + secret_files.hook_command(deployment.python, "write", str(refs)),
                "ExecStopPost=-" + secret_files.hook_command(deployment.python, "remove",
                                                            deployment.credential_dir, settings.umount)]
    assert candidate.read_text().splitlines() == installed.read_text().splitlines() == expected
    assert json.loads(refs.read_text()) == {**original_refs, "parameters": original_refs["secrets"],
                                          "region": settings.region, "mount": settings.mount}
    assert not migrate_agent_quadlet.migrate(installed, deployment, settings, old_helper=helper)


def test_migration_rejects_an_unexpected_hook_before_changing_the_unit(
    tmp_path: Path, settings: Settings, deployment: live.LiveSettings,
) -> None:
    helper = str(tmp_path / "legacy.py")
    unit = Path(deployment.quadlet_path)
    body = "ExecStartPre=" + shlex.join((deployment.python, "-I", helper, "write", str(tmp_path / "wrong.json")))
    unit.write_text(body)
    with pytest.raises(ValueError, match="unexpected credential references path"):
        migrate_agent_quadlet.migrate(unit, deployment, settings, old_helper=helper)
    assert unit.read_text() == body
