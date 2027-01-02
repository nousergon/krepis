"""The daily state-database backup: append-only upload, honest failure, no leftover copy."""
from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
import tempfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

import pytest
import yaml

from krepis.agent_slot import backup_state, failure_page, live
from krepis.agent_slot.settings import Settings, StateBackupSettings
from tests import test_agent_slot

deployment = test_agent_slot.deployment
settings = test_agent_slot.settings

NOW = datetime(2025, 1, 2, 4, 17, tzinfo=timezone.utc)
BACKUP = StateBackupSettings(bucket="example-backups", key_prefix="example/state", check_id="sample_state_backup",
                             label="Sample agent state", stale_after_s=129600)
KEY = "example/state/assistant/2025-01-02.sqlite"


class ClientError(Exception):
    """botocore's shape: the S3 error code under `response['Error']['Code']`."""

    def __init__(self, code: str) -> None:
        super().__init__(f"{code} for bucket secret-bucket key secret-key")
        self.response = {"Error": {"Code": code}}


class Store(test_agent_slot.ObjectStore):
    """S3 with conditional puts: `IfNoneMatch='*'` on an existing key fails PreconditionFailed."""

    def __init__(self, fail: str | None = None) -> None:
        super().__init__()
        self.fail = fail
        self.puts: list[dict[str, object]] = []

    def put_object(self, *, Bucket: str, Key: str, Body: BinaryIO | bytes, ContentType: str,  # type: ignore[override]
                   IfNoneMatch: str | None = None, ChecksumSHA256: str | None = None) -> None:
        if self.fail and IfNoneMatch:
            raise ClientError(self.fail)
        if IfNoneMatch == "*" and (Bucket, Key) in self.objects:
            raise ClientError("PreconditionFailed")
        data = Body if isinstance(Body, bytes) else Body.read()
        if ChecksumSHA256 is not None:
            assert base64.b64decode(ChecksumSHA256) == hashlib.sha256(data).digest()
        self.puts.append({"Key": Key, "ContentType": ContentType, "IfNoneMatch": IfNoneMatch})
        self.objects[Bucket, Key] = data


def build(**fields: object) -> dict[str, object]:
    now = fields.pop("now")
    assert isinstance(now, datetime)
    return {**fields, "ran_at": now.strftime("%Y-%m-%dT%H:%M:%SZ")}


def state_db(path: Path, rows: int = 3) -> None:
    with closing(sqlite3.connect(path)) as db:
        db.executescript("PRAGMA journal_mode=WAL; CREATE TABLE jobs(id INTEGER PRIMARY KEY, body TEXT);"
                         "CREATE TABLE lessons(id INTEGER PRIMARY KEY);")
        db.executemany("INSERT INTO jobs(body) VALUES (?)", [(f"job {n}",) for n in range(rows)])
        db.commit()


@pytest.fixture
def private_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "tmp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


def run(settings: Settings, deployment: live.LiveSettings, s3: Store, now: datetime = NOW,
        ) -> tuple[int, dict[str, object]]:
    agent = deployment.model_copy(update={"state_tables": ("jobs", "lessons")})
    return backup_state.run(settings=settings, agent="assistant", deployment=agent, backup=BACKUP, s3=s3,
                            build=build, now=now)


def envelope(s3: Store, settings: Settings) -> dict[str, object]:
    return json.loads(s3.objects[settings.bucket, settings.check_path(f"{BACKUP.check_id}/latest.json")])


def test_backup_uploads_once_and_never_overwrites_an_existing_days_object(
        settings: Settings, deployment: live.LiveSettings, private_tmp: Path) -> None:
    state_db(Path(deployment.state))
    s3 = Store()
    status, line = run(settings, deployment, s3)
    assert status == 0 and line["outcome"] == "uploaded"
    stored = s3.objects[BACKUP.bucket, KEY]
    # The private copy goes only to the backup's own bucket, never to the bucket the slot shares.
    assert BACKUP.bucket != settings.bucket and (settings.bucket, KEY) not in s3.objects
    assert s3.puts[0]["IfNoneMatch"] == "*"
    restored = private_tmp.parent / "restored.sqlite"
    restored.write_bytes(stored)
    with closing(sqlite3.connect(restored)) as db:
        assert db.execute("SELECT count(*) FROM jobs").fetchone() == (3,)
    first = envelope(s3, settings)
    assert first["status"] == "ok" and first["cadence_minutes"] == 1440
    assert first["grace_minutes"] == 720
    assert {"key": "sha256", "detail": hashlib.sha256(stored).hexdigest()} in first["findings"]
    assert {"key": "bytes", "detail": str(len(stored))} in first["findings"]

    # A second run the same UTC day, after the database changed, keeps the first copy.
    state_db_more = Path(deployment.state)
    with closing(sqlite3.connect(state_db_more)) as db:
        db.execute("INSERT INTO jobs(body) VALUES ('later')")
        db.commit()
    status, line = run(settings, deployment, s3)
    assert status == 0 and line["outcome"] == "exists"
    assert s3.objects[BACKUP.bucket, KEY] == stored
    assert {"key": "outcome", "detail": "exists"} in envelope(s3, settings)["findings"]
    assert [put["Key"] for put in s3.puts].count(KEY) == 1


@pytest.mark.parametrize(("prepare", "fail", "reason"), [
    ("missing", None, "backup_failed"),
    ("foreign", None, "backup_failed"),
    ("ok", "AccessDenied", "upload_failed"),
])
def test_failed_backup_publishes_no_ok_and_exits_non_zero(
        settings: Settings, deployment: live.LiveSettings, private_tmp: Path,
        prepare: str, fail: str | None, reason: str) -> None:
    if prepare == "ok":
        state_db(Path(deployment.state))
    elif prepare == "foreign":
        with closing(sqlite3.connect(deployment.state)) as db:
            db.execute("CREATE TABLE other(id INTEGER)")
    s3 = Store(fail)
    status, line = run(settings, deployment, s3)
    assert status == 1
    assert line["outcome"] == "error" and line["reason"] == reason
    assert (settings.bucket, settings.check_path(f"{BACKUP.check_id}/latest.json")) not in s3.objects
    assert (BACKUP.bucket, KEY) not in s3.objects
    # The line names a fixed reason and S3 code, never exception text with paths or names.
    assert "key" not in line and "secret" not in json.dumps(line) and str(deployment.state) not in json.dumps(line)
    if fail:
        assert line["error_code"] == fail


def test_backup_temp_dir_is_removed_after_success_and_failure(
        settings: Settings, deployment: live.LiveSettings, private_tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state_db(Path(deployment.state))
    modes: list[int] = []
    original = live.backup_state

    def observe(source: Path, destination: Path, tables: tuple[str, ...]) -> None:
        modes.append(destination.parent.stat().st_mode & 0o777)
        original(source, destination, tables)

    monkeypatch.setattr(backup_state.live, "backup_state", observe)
    assert run(settings, deployment, Store())[0] == 0
    assert run(settings, deployment, Store("SlowDown"))[0] == 1
    assert modes == [0o700, 0o700]
    assert list(private_tmp.iterdir()) == []


def test_state_backup_failure_hook_publishes_its_error_envelope(
        tmp_path: Path, settings: Settings, deployment: live.LiveSettings, monkeypatch: pytest.MonkeyPatch) -> None:
    doc = test_agent_slot.config_document(settings, deployment, agent="worker")
    doc["live"]["worker"]["state_backup"] = BACKUP.model_dump()
    config = tmp_path / "config.json"
    config.write_text(json.dumps(doc))
    for key, value in {"SERVICE_RESULT": "exit-code", "EXIT_CODE": "exited", "EXIT_STATUS": "1",
                       "UNIT_FAILURE_ALERT_REGISTRY": str(tmp_path / "registry")}.items():
        monkeypatch.setenv(key, value)
    s3 = Store()
    assert failure_page.main(["state-backup", "--config", str(config), "--agent", "worker"], s3=s3,
                             page=lambda *_: None) == 0
    published = envelope(s3, settings)
    assert published["status"] == "error" and published["cadence_minutes"] == 1440


def rendered(tmp_path: Path, settings: Settings, deployment: live.LiveSettings,
             backup: StateBackupSettings | None) -> dict[str, str]:
    pytest.importorskip("nousergon_lib.host_deploy")
    from krepis.agent_slot.deployment import Deployment
    from krepis.agent_slot.render import render

    document = test_agent_slot.config_document(settings, deployment)
    document["slot"]["state_root"] = "/var/lib/example-slot"
    document["live"][test_agent_slot.AGENT]["root"] = "/var/lib/example-agent/assistant"
    if backup is not None:
        document["live"][test_agent_slot.AGENT]["state_backup"] = backup.model_dump()
    output = tmp_path / "units"
    render(Deployment.model_validate(yaml.safe_load(yaml.safe_dump(document))), output)
    return {path.name: path.read_text() for path in output.iterdir()}


def test_state_backup_units_render_only_when_configured(
        tmp_path: Path, settings: Settings, deployment: live.LiveSettings) -> None:
    assert not any("state-backup" in name for name in rendered(tmp_path / "off", settings, deployment, None))
    units = rendered(tmp_path / "on", settings, deployment, BACKUP)
    service = units["assistant-state-backup.service"].splitlines()
    timer = units["assistant-state-backup.timer"].splitlines()
    config = "--config /srv/example/current/config/agent.yaml"
    assert (f"ExecStart=/srv/example/current/venv/bin/python -I -m krepis.agent_slot.backup_state {config} "
            "--agent assistant") in service
    assert (f"ExecStopPost=-/srv/example/current/venv/bin/python -I -m krepis.agent_slot.failure_page "
            f"state-backup {config} --agent assistant") in service
    assert "Type=oneshot" in service and "PrivateTmp=yes" in service
    assert sum(line.startswith(("MemoryHigh=", "MemoryMax=")) for line in service) == 2
    assert {"OnCalendar=*-*-* 04:17:00 UTC", "Persistent=true", "X-DeadManStaleness=36h",
            "Unit=assistant-state-backup.service", "WantedBy=timers.target"} <= set(timer)


@pytest.mark.parametrize("field", [{"key_prefix": "/rooted"}, {"key_prefix": "a//b"}, {"key_prefix": "a/../b"},
                                   {"key_prefix": "trailing/"}, {"stale_after_s": 3600}, {"stale_after_s": 86430}, {"stale_after_s": 86401}, {"label": "50% done"}])
def test_state_backup_settings_refuse_a_rooted_prefix_or_short_staleness(field: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _ = StateBackupSettings.model_validate({**BACKUP.model_dump(), **field})


def test_state_backup_bucket_refuses_names_s3_rejects() -> None:
    refused = ["ab", "a" * 64, "Upper-case", "two" + ".." + "dots", "dot.-hyphen", "hyphen-.dot",
               ".".join(("192", "168", "5", "4")), "xn--example", "sthree-example", "amzn-s3-demo-example",
               "example-s3alias", "example--ol-s3", "example.mrap", "example--x-s3", "example--table-s3"]
    for bucket in refused:
        with pytest.raises(ValueError):
            _ = StateBackupSettings.model_validate({**BACKUP.model_dump(), "bucket": bucket})
    for bucket in ("example-backups", "a.b-c"):
        assert StateBackupSettings.model_validate({**BACKUP.model_dump(), "bucket": bucket}).bucket == bucket


def test_an_agents_backup_in_the_shared_bucket_is_loaded(
        tmp_path: Path, settings: Settings, deployment: live.LiveSettings, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("nousergon_lib.host_deploy")
    from krepis.agent_slot.__main__ import main

    shared = "example-shared-by-all"
    document = test_agent_slot.config_document(settings, deployment)
    document["slot"]["bucket"] = shared
    config = tmp_path / "agent.yaml"

    def write(bucket: str) -> None:
        document["live"][test_agent_slot.AGENT]["state_backup"] = {**BACKUP.model_dump(), "bucket": bucket}
        _ = config.write_text(yaml.safe_dump(document))

    write(shared)
    with pytest.raises(ValueError, match=r"state_backup\.bucket must differ") as refused:
        _ = Settings.load(config)
    assert shared not in str(refused.value)
    with pytest.raises(SystemExit) as stopped:
        _ = main(["config", "check", "--config", str(config)])
    said = "".join(capsys.readouterr())
    assert stopped.value.code == 2 and "state_backup_in_shared_bucket" in said and shared not in said

    write(BACKUP.bucket)
    _, agents = Settings.load(config)
    assert agents[test_agent_slot.AGENT].state_backup == BACKUP


def test_envelope_cadence_matches_the_daily_timer_so_a_healthy_backup_never_reads_stale() -> None:
    from krepis.agent_slot import render

    # A once-a-day OnCalendar (every year, month and day at one fixed time) and a one-day envelope cadence.
    assert render.STATE_BACKUP_CALENDAR.startswith("*-*-* ") and render.STATE_BACKUP_CALENDAR.count(":") == 2
    assert backup_state.CADENCE_MINUTES == 24 * 60
