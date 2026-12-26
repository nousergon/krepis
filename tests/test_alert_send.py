"""The registry-row send gate. Each test is named for the failure it prevents."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from krepis import alert_send, alerts, telegram

pytestmark = pytest.mark.send_gate


@pytest.fixture
def index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def _write(kinds: object, schema_version: object = 1) -> None:
        path = tmp_path / "alert_send.json"
        path.write_text(json.dumps({"schema_version": schema_version, "kinds": kinds}), encoding="utf-8")
        monkeypatch.setenv(alert_send.INDEX_ENV, str(path))
        alert_send._cache["at"] = None

    yield _write
    alert_send._cache["at"] = None


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch):
    sns_client = MagicMock()
    sns_client.publish.return_value = {"MessageId": "m"}
    sts_client = MagicMock()
    sts_client.get_caller_identity.return_value = {"Account": "000000000000"}
    fake = MagicMock()
    fake.client.side_effect = lambda service, **kw: {"sns": sns_client, "sts": sts_client}[service]
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setattr(alerts, "_resolve_log_chat", lambda: (None, None))
    events: list[dict[str, object]] = []
    monkeypatch.setattr(alerts.fleet_events, "emit_alert_event", lambda **kw: events.append(kw) or True)
    monkeypatch.setattr(alerts, "takedown_for", lambda *a, **k: None)
    monkeypatch.setattr(
        alerts.alert_tiers, "resolve_tier",
        lambda *a, **k: alerts.alert_tiers.TierDecision(alerts.alert_tiers.TIER_NOTIFY_SILENT, "tier registry"),
    )
    sends: list[tuple[str, object]] = []

    def _send(text, disable_notification=False, bot_token=None, chat_id=None, message_thread_id=None):
        sends.append((text, disable_notification))
        return True

    def _run(message: str, **kw: object) -> alerts.PublishResult:
        kw.setdefault("source", "box-health")
        kw.setdefault("severity", "critical")
        with patch.dict("sys.modules", {"boto3": fake, "krepis.telegram": MagicMock(send_message=_send)}):
            return alerts.publish(message, **kw)  # pyright: ignore[reportArgumentType]

    return _run, sends, events


def test_a_stored_row_still_pushed_a_timer_failure(index, run):
    index({"box_health.timer_failed": {"send": "stored", "component_id": "box-health"}})
    publish, sends, events = run
    r = publish("timer job failing: x.timer", alert_class="box_health.timer_failed")
    assert sends == [] and r.tier == "tracked-only"
    assert events[-1]["send"] == "stored" and events[-1]["send_rule"] == "row"
    assert events[-1]["alert_class"] == "box_health.timer_failed"


def test_a_page_row_was_sent_without_a_buzz(index, run):
    index({"box_health.service_down": {"send": "page"}})
    publish, sends, _ = run
    r = publish("service down", alert_class="box_health.service_down", severity="warning")
    assert r.tier == "page" and len(sends) == 1
    assert sends[0][1] is False, "a row's page buzzes whatever severity was typed"


def test_a_declared_row_was_logged_as_registry_drift_every_run(
    index: Callable[..., None],
    run: tuple[Callable[..., alerts.PublishResult], list[tuple[str, object]], list[dict[str, object]]],
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    def no_class(*_: object, **__: object) -> alerts.alert_tiers.TierDecision:
        return alerts.alert_tiers.TierDecision(
            alerts.alert_tiers.TIER_PAGE, "no row in the alert-class registry", registry_drift=True)

    index({"agent-lead-example": {"send": "page"}})
    publish, sends, events = run
    monkeypatch.setattr(alerts.alert_tiers, "resolve_tier", no_class)
    r = publish("lead check failed", source="agent-lead-example", severity="error")
    assert r.tier == "page" and len(sends) == 1
    assert r.registry_drift is False and events[-1]["registry_drift"] is False
    assert "fail-upward" not in caplog.text
    # Without a row the same gap is still drift, and countable.
    index({})
    assert publish("lead check failed again", source="agent-lead-example", severity="error").registry_drift is True


def test_a_clear_under_a_row_pushed_a_second_message(index, run):
    index({"box_health.service_down": {"send": "page"}})
    publish, sends, _ = run
    r = publish("recovered", alert_class="box_health.service_down", state="cleared", identity_key="k")
    assert sends == [] and r.tier == "tracked-only"


@pytest.mark.parametrize("kinds, schema", [
    ({}, 1), ({"box-health": {"send": "loud"}}, 1), ({"box-health": {"send": "stored"}}, 2),
    ({"box-health": {"send": ["stored"]}}, 1), ({"box-health": {"send": {"x": 1}}}, 1), ({"box-health": "stored"}, 1),
])
def test_no_row_or_a_bad_index_changed_todays_routing(index, run, kinds, schema):
    index(kinds, schema)
    publish, sends, events = run
    r = publish("disk 95%")
    assert r.tier == "notify-silent" and len(sends) == 1, "the tier registry still decides"
    assert events[-1]["send"] is None and events[-1]["send_rule"] in ("unset", "malformed", "unreadable")


def test_an_unreadable_index_was_silent(monkeypatch, caplog):
    monkeypatch.setenv(alert_send.INDEX_ENV, "/nonexistent/alert_send.json")
    alert_send._cache["at"] = None
    decision = alert_send.decide("box-health")
    assert decision.rule == "unreadable" and decision.send is None
    assert "ALERT_SEND_INDEX_UNREADABLE error=FileNotFoundError" in caplog.text
    assert "/nonexistent" not in caplog.text, "no exception text in the log"
    alert_send._cache["at"] = None
    # No address at all: the gate is off in this process, said on every event, and nothing is logged as an error.
    monkeypatch.delenv(alert_send.INDEX_ENV)
    caplog.clear()
    assert alert_send.decide("box-health").rule == "unconfigured"
    assert "ALERT_SEND_INDEX_UNREADABLE" not in caplog.text


def test_a_direct_send_bypassed_a_stored_row(index, monkeypatch):
    index({"freshness-monitor": {"send": "stored"}})
    posts: list[object] = []
    events: list[dict[str, object]] = []
    monkeypatch.setattr(telegram.requests, "post", lambda *a, **k: posts.append(k) or MagicMock(status_code=200))
    monkeypatch.setattr(telegram.fleet_events, "emit_alert_event", lambda **kw: events.append(kw) or True)
    assert telegram.send_message("stale", source="freshness-monitor", bot_token="t", chat_id="1") is True
    assert posts == [] and events[-1]["send"] == "stored"
    index({"freshness-monitor": {"send": "silent"}})
    assert telegram.send_message("stale", source="freshness-monitor", bot_token="t", chat_id="1") is True
    assert posts and posts[-1]["json"]["disable_notification"] is True  # pyright: ignore[reportIndexIssue]
