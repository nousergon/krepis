"""Verify Agens health publication with local fixtures."""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from krepis import alerts
from krepis.agent_slot import (
    context,
    failure_page,
    job,
    live,
    network,
    publish_agens_health,
    slot,
)
from krepis.agent_slot.publish_agens_health import HealthPublishSettings
from krepis.agent_slot.settings import AgentLive, Settings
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


@pytest.mark.parametrize(("listed", "reason"), [
    (["plan-model"], "model setup broken: plan-model"),
    (["ok-1", "a b", 7, None, "x" * 200], "model setup broken: ok-1"),
    ([f"m{n}" for n in range(7)], "model setup broken: m0, m1, m2, m3, m4 and 2 more"),
    (["a b", 7], ""), ([], ""), ("plan-model", ""), (None, "")])
def test_a_model_whose_sign_in_broke_turns_health_red_while_the_next_one_answers(tmp_path: Path, listed: object,
                                                                                 reason: str) -> None:
    path = tmp_path / "heartbeat.json"
    path.write_text(json.dumps({"updated": NOW.timestamp(), "connected": True, "inference_available": True,
                                **({} if listed is None else {"models_setup_failed": listed})}))
    record = publish_agens_health.health_record(path, lambda: NOW, 60, 300, "worker", isolation=ISOLATED)
    assert (record["state"], record["state_reason"]) == ("degraded" if reason else "healthy", reason)
    assert record["setup_failing"] is publish_agens_health.failing(record) is bool(reason)


@pytest.fixture
def health(tmp_path: Path) -> HealthPublishSettings:
    return HealthPublishSettings(check_id="sample_check", label="Sample worker", cadence_minutes=5,
                                   stale_after_s=300, record_key="worker/health.json",
                                   details_key="worker", metrics_outbox=str(tmp_path / "outbox"),
                                   run_id_prefix="worker:", run_key="worker-health",
                                   run_name="Worker health", run_source="worker-publisher")


@pytest.mark.parametrize(("fields", "missing"), [
    pytest.param({"slack_scopes_missing": ["chat:write"]}, "chat:write", id="a missing right reads as healthy"),
    ({"slack_scopes_missing": ["chat:write", "reactions:write"]}, "chat:write, reactions:write"),
    ({"slack_scopes_missing": []}, ""),
    pytest.param({"slack_scopes_missing": None}, "", id="an unread grant raises an alert"),
    pytest.param({}, "", id="an older agent turns red"),
])
def test_missing_slack_rights_need_attention_without_paging(
        tmp_path: Path, settings: Settings, health: HealthPublishSettings, fields: dict[str, object],
        missing: str) -> None:
    path = tmp_path / "heartbeat.json"
    path.write_text(json.dumps({"updated": NOW.timestamp(), "connected": True, "inference_available": True, **fields}))
    record = publish_agens_health.health_record(path, lambda: NOW, 60, 300, health.details_key, isolation=ISOLATED)
    s3 = Mock(spec=slot.ObjectStore, wraps=test_agent_slot.ObjectStore())
    publish_agens_health.publish(record, now=NOW, settings=settings, health=health, s3=s3,
                                 build=publish_agens_health.load_builder(), write_window=lambda _: None,
                                 write_health=lambda _: None)
    published = {call.kwargs["Key"]: json.loads(call.kwargs["Body"]) for call in s3.put_object.call_args_list}
    latest = published[settings.check_path(health.record_key)]
    assert latest[health.details_key]["slack_scopes_missing"] == fields.get("slack_scopes_missing")
    envelope = published[settings.check_path(f"{health.check_id}/latest.json")]
    assert envelope["status"] == ("attention" if missing else "ok")
    findings = [{"key": "state", "detail": "degraded" if missing else "healthy"}]
    if missing:
        findings.append({"key": "slack_scopes", "detail": f"Slack app lacks: {missing}. "
                         "Add them under OAuth & Permissions and reinstall the app"})
    assert envelope["findings"] == findings


def test_malformed_slack_scopes_cannot_publish_free_text(tmp_path: Path) -> None:
    path = tmp_path / "heartbeat.json"
    path.write_text(json.dumps({"updated": NOW.timestamp(), "slack_scopes_missing": ["chat:write", "private text"]}))
    with pytest.raises(ValueError, match="^invalid slack_scopes_missing$"):
        publish_agens_health.health_record(path, lambda: NOW, 60, 300, "worker", isolation=ISOLATED)


GITHUB_LIMIT = {"limit": 5000, "remaining": 0, "resets": "2025-01-02T01:00:00.000Z", "read_at": "2025-01-02T00:00:00Z"}


@pytest.mark.parametrize(("reading", "published"), [
    pytest.param({**GITHUB_LIMIT, "note": "private text"}, GITHUB_LIMIT, id="the limit is dropped or leaks other fields"),
    pytest.param(None, None, id="an unread limit changes the state"),
    pytest.param([5000], None, id="a reading that is no object crashes"),
    pytest.param({**GITHUB_LIMIT, "remaining": "private text"}, None, id="text passes as a count"),
    pytest.param({**GITHUB_LIMIT, "remaining": True}, None, id="a boolean passes as a count"),
    pytest.param({**GITHUB_LIMIT, "limit": -1}, None, id="a negative count is published"),
    pytest.param({**GITHUB_LIMIT, "resets": 1735779600}, None, id="a number passes as a time"),
    pytest.param({**GITHUB_LIMIT, "resets": "2025-01-02T01:00:00+02:00"}, None, id="a local time passes as UTC"),
    pytest.param({**GITHUB_LIMIT, "read_at": "2025-02-30T00:00:00Z"}, None, id="a day that does not exist is published"),
    pytest.param({k: v for k, v in GITHUB_LIMIT.items() if k != "read_at"}, None, id="a partial reading is published"),
])
def test_github_limit_is_published_whole_or_as_null_and_changes_nothing_else(tmp_path: Path, reading: object,
                                                                             published: object) -> None:
    path = tmp_path / "heartbeat.json"
    beat = {"updated": NOW.timestamp(), "connected": True, "inference_available": True}
    path.write_text(json.dumps(beat))
    before = publish_agens_health.health_record(path, lambda: NOW, 60, 300, "worker", isolation=ISOLATED)
    assert (before["state"], before["worker"]["github_limit"]) == ("healthy", None)
    path.write_text(json.dumps({**beat, "github_limit": reading}))
    record = publish_agens_health.health_record(path, lambda: NOW, 60, 300, "worker", isolation=ISOLATED)
    assert record == {**before, "worker": {**before["worker"], "github_limit": published}}


def test_publication_keeps_the_latest_daily_sample_for_the_shared_window(
        tmp_path: Path, settings: Settings, health: HealthPublishSettings) -> None:
    outbox = Path(health.metrics_outbox)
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
        record = publish_agens_health.health_record(heartbeat, lambda now=now: now, 60, 300, health.details_key,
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
              raw: str | None = None, *, job_name: str | None = None) -> list[tuple[str, str]]:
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
    args = [unit, "--config", str(config), "--agent", "worker"]
    if job_name is not None:
        args.extend(["--job", job_name])
    assert failure_page.main(args, s3=s3, page=lambda text, check: pages.append((text, check))) == 0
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


def registered_pages(monkeypatch: pytest.MonkeyPatch, check_id: str) -> Mock:
    row = {"source": check_id, "class": "check_failure", "tier": "page"}
    monkeypatch.setattr(alerts.alert_tiers, "_load_registry", lambda: {"entries": [row]})
    monkeypatch.setattr(alerts, "takedown_for", lambda *a, **kw: None)
    monkeypatch.setattr(alerts, "_check_dedup_marker", lambda *a, **kw: (False, "missing"))
    monkeypatch.setattr(alerts, "_write_dedup_marker", lambda *a, **kw: None)
    monkeypatch.setattr(alerts, "_resolve_sns_topic_arn", lambda _: None)
    monkeypatch.setattr(alerts, "_publish_telegram", lambda *a, **kw: alerts.ChannelResult(ok=True))
    emit = Mock(return_value=True)
    monkeypatch.setattr(alerts.fleet_events, "emit_alert_event", emit)
    return emit


def test_registered_unit_failure_page_does_not_report_registry_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    check_id = slot.check_id("worker")
    emit = registered_pages(monkeypatch, check_id)

    failure_page.default_page(TEXT, check_id)

    emit.assert_called_once()
    event = emit.call_args.kwargs
    assert event["source"] == check_id and event["alert_class"] == "check_failure"
    assert event["registry_drift"] is False
    assert event["dedup_key"] == f"{check_id}:unit-failure"


def test_job_failure_published_seconds_before_exit_code_pages_only_once(
        tmp_path: Path, settings: Settings, deployment: live.LiveSettings, monkeypatch: pytest.MonkeyPatch) -> None:
    check_id = job.check_id("worker", "report")
    s3 = test_agent_slot.ObjectStore()
    monkeypatch.delenv("INVOCATION_ID", raising=False)
    assert publish_agens_health.publish_failure(
        s3, settings, publish_agens_health.load_builder(), check_id=check_id, label="Report",
        cadence_minutes=job.FAILED_CADENCE_MINUTES, line={"outcome": "error", "reason": "rows_failed"},
        now=datetime.now(timezone.utc) - timedelta(seconds=3))
    published = s3.objects.copy()
    verdict = json.loads(published[settings.bucket, settings.check_path(f"{check_id}/latest.json")])
    emit = registered_pages(monkeypatch, check_id)
    alerts.publish(verdict["summary"], source=check_id)

    assert stop_post(tmp_path, settings, deployment, monkeypatch, "job", s3, check_id, job_name="report") == []
    emit.assert_called_once()
    assert s3.objects == published


@pytest.mark.parametrize("same_run", [True, False])
def test_a_recent_failure_only_silences_its_own_job_invocation(
        tmp_path: Path, settings: Settings, deployment: live.LiveSettings, monkeypatch: pytest.MonkeyPatch,
        same_run: bool) -> None:
    check_id = job.check_id("worker", "report")
    s3 = test_agent_slot.ObjectStore()
    monkeypatch.setenv("INVOCATION_ID", "a" * 32)
    line: dict[str, object] = {"outcome": "error", "reason": "rows_failed"}
    failure_page.publish_run_failure(1, line, settings=settings, agents={}, agent="worker", unit="job",
                                     job_name="report", s3=s3, build=publish_agens_health.load_builder())
    assert line["failure_published"] is True
    if not same_run:
        monkeypatch.setenv("INVOCATION_ID", "b" * 32)
    pages = stop_post(tmp_path, settings, deployment, monkeypatch, "job", s3, check_id, job_name="report")
    assert pages == ([] if same_run else [(TEXT, check_id)])


def test_job_fallback_envelope_does_not_suppress_a_page_retry(tmp_path: Path, settings: Settings) -> None:
    check_id = job.check_id("worker", "report")
    (tmp_path / f"{check_id}.yaml").write_text(json.dumps({"unit_failure_alert": PAGE}))
    s3 = test_agent_slot.ObjectStore()
    page = Mock(side_effect=[OSError, None])
    for seconds, outcome in enumerate(("page_error:OSError", "paged")):
        event = failure_page.stop_post(
            settings=settings, check_id=check_id, cadence=job.FAILED_CADENCE_MINUTES, label="Report",
            env={"SERVICE_RESULT": "exit-code", "UNIT_FAILURE_ALERT_REGISTRY": str(tmp_path)},
            s3=s3, page=page, now=NOW + timedelta(seconds=seconds), is_job=True)
        assert event["outcome"] == outcome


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


@pytest.mark.parametrize("fields", [{"rows": "asks.json", "again": "once"}, {"again": "daily"}, {"again": "never"}])
def test_a_misspelled_or_rowless_again_is_refused(fields: dict[str, str]) -> None:
    entry = {"prompt": "p.md", "calendar": "13:00 UTC", **fields}
    with pytest.raises(ValueError, match="again"):
        context.live_jobs({"live": {"jobs": {"ask": entry}}})


def run_asks(tmp_path: Path, settings: Settings, deployment: live.LiveSettings, again: str):
    entry = {"prompt": "p.md", "calendar": "13:00 UTC", "rows": "asks.json", "again": again}
    manifest = {"jobs": {"ask": entry}}
    assert AgentLive.model_validate(manifest).jobs["ask"].again == again
    spec = context.live_jobs({"live": manifest})["ask"]
    (tmp_path / job.timer_name("worker", "ask")).write_text(job.timer("worker", "ask", spec))
    deployment = deployment.model_copy(update={"job_timer_dir": str(tmp_path)})
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    store = test_agent_slot.ObjectStore()
    build = Mock(return_value={})

    def run(now: datetime, *items: str, code: int = 0) -> list[list[str]]:
        asked: list[list[str]] = []
        rows = [{"kind": "review", "item": item} for item in items]
        (inputs / "asks.json").write_text(json.dumps({"rows": rows}))

        def command(argv: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
            if "systemd-analyze" in argv:
                following = now + timedelta(days=1)
                return subprocess.CompletedProcess(argv, 0, f"Next elapse: {following:%a %Y-%m-%d} 13:00:00 UTC", "")
            if "inspect" in argv:
                return subprocess.CompletedProcess(argv, 0, '["agent"]', "")
            assert argv[1] == "exec"
            asked.append([row["item"] for row in json.loads((inputs / "ask.new.json").read_text())["new"]])
            return subprocess.CompletedProcess(argv, code, "", "")

        status, line = job.run(settings=settings, agent="worker", job="ask", deployment=deployment, command=command,
                               s3=store, build=build, now=now)
        assert (status, line.get("reason")) == ((1, "job_failed") if code else (0, None))
        if not code and again == "never":
            assert build.call_args.kwargs["status"] == "ok"
        return asked

    return run


@pytest.mark.parametrize("again", ["never", "daily"])
def test_the_same_ask_is_repeated_every_morning_only_for_daily_jobs(
        tmp_path: Path, settings: Settings, deployment: live.LiveSettings, again: str) -> None:
    run = run_asks(tmp_path, settings, deployment, again)
    tomorrow = NOW + timedelta(days=1)
    assert run(NOW, "a") == [["a"]]
    assert run(tomorrow, "a") == ([["a"]] if again == "daily" else [])
    if again == "daily":
        timer = tmp_path / job.timer_name("worker", "ask")
        timer.write_text(timer.read_text().replace("X-Again=daily\n", ""))
        assert run(tomorrow + timedelta(days=1), "a") == [["a"]]


def test_a_job_forgets_only_the_asks_missing_on_a_quiet_start(
        tmp_path: Path, settings: Settings, deployment: live.LiveSettings) -> None:
    run = run_asks(tmp_path, settings, deployment, "never")
    assert run(NOW, "a", "b") == [["a", "b"]]
    assert run(NOW, "b") == []
    assert run(NOW, "a", "b") == [["a"]]
    assert run(NOW) == []
    assert run(NOW, "b") == [["b"]]


def test_a_failed_job_forgets_absent_rows_without_swallowing_new_asks(
        tmp_path: Path, settings: Settings, deployment: live.LiveSettings) -> None:
    run = run_asks(tmp_path, settings, deployment, "never")
    assert run(NOW, "a") == [["a"]]
    assert run(NOW, "b", code=1) == [["b"]]
    assert run(NOW, "a", "b") == [["a", "b"]]
    (tmp_path / "inputs" / "ask.given.json").write_text("{")
    assert run(NOW, "a") == [["a"]]


def test_a_job_with_again_never_carries_waiting_rows_overnight_without_a_dropped_row_alarm(
        tmp_path: Path, settings: Settings, deployment: live.LiveSettings) -> None:
    run = run_asks(tmp_path, settings, deployment, "never")
    many = [str(i) for i in range(job.NEW_ROWS + 1)]
    assert run(NOW, *many) == [many[:-1]]
    assert run(NOW + timedelta(days=1), *many) == [[many[-1]]]
