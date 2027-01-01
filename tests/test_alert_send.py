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
    monkeypatch.delenv(alert_send.HAND_OVER_ENV, raising=False)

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


def test_a_stored_row_still_pushed_a_timer_failure(index, run, monkeypatch):
    monkeypatch.setenv(alert_send.HAND_OVER_ENV, "1")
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


def test_a_clear_under_a_row_pushed_a_second_message(index, run, monkeypatch):
    monkeypatch.setenv(alert_send.HAND_OVER_ENV, "1")
    index({"box_health.service_down": {"send": "page"}})
    publish, sends, _ = run
    r = publish("recovered", alert_class="box_health.service_down", state="cleared", identity_key="k")
    assert sends == [] and r.tier == "tracked-only"


@pytest.mark.parametrize("kinds, schema", [
    ({}, 1), ({"box-health": {"send": "loud"}}, 1), ({"box-health": {"send": "stored"}}, 2),
    ({"box-health": {"send": ["stored"]}}, 1), ({"box-health": {"send": {"x": 1}}}, 1), ({"box-health": "stored"}, 1),
])
def test_no_row_or_a_bad_index_changed_todays_routing(index, run, kinds, schema, monkeypatch):
    monkeypatch.setenv(alert_send.HAND_OVER_ENV, "1")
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


def test_a_handed_over_alert_is_sent_twice(index, run, monkeypatch):
    monkeypatch.setenv(alert_send.HAND_OVER_ENV, "1")
    index({"box-health": {"send": "page"}})
    publish, sends, events = run
    settle = MagicMock()
    with patch.object(alerts._dedup, "claim_chat_marker", return_value=(True, "claimed", settle)):
        result = publish("disk full", action="Free space", details_url="https://example.org/disk_full")
    assert result.telegram.ok and result.telegram.detail == "handed over"
    assert result.sns.ok and result.event_emitted and not sends
    settle.assert_called_once_with(True)
    event, = events
    assert event["handed_over"] is True and event["disable_notification"] is False
    assert "disk full" in event["body"] and "Free space" in event["body"]
    assert r"/disk\_full" in event["body"]
    assert event["channels"]["telegram"] is None


def test_refused_handover_loses_the_publish_or_its_chat_receipt(index, run, monkeypatch):
    monkeypatch.setenv(alert_send.HAND_OVER_ENV, "1")
    index({"box-health": {"send": "page"}})
    publish, sends, _ = run
    settle = MagicMock()
    with (
        patch.object(alerts._dedup, "claim_chat_marker", return_value=(True, "claimed", settle)),
        patch.object(alerts.fleet_events, "emit_alert_event", side_effect=[False, True]) as emit,
    ):
        result = publish("disk full", action="Free space")
    attempt, record = emit.call_args_list
    assert attempt.kwargs["handed_over"] and len(sends) == 1
    text, silent = sends[0]
    assert silent is False and telegram._escape_markdown(text) == attempt.kwargs["body"]
    assert "handed_over" not in record.kwargs and "disable_notification" not in record.kwargs
    assert "parse_mode" not in record.kwargs
    assert record.kwargs["channels"]["telegram"] is True
    assert result.telegram.ok and result.event_emitted
    settle.assert_called_once_with(True)


@pytest.mark.parametrize("setting, destination", [("1", alerts.DESTINATION_OPERATOR_CHAT), ("1 ", None)])
def test_explicit_destination_or_invalid_setting_sent_to_sorter(index, run, monkeypatch, setting, destination):
    monkeypatch.setenv(alert_send.HAND_OVER_ENV, setting)
    index({"box-health": {"send": "page"}})
    publish, sends, events = run
    publish("disk full", destination=destination)
    assert len(sends) == len(events) == 1
    assert not events[0].get("handed_over")


@pytest.fixture
def direct_bus(index, monkeypatch):
    monkeypatch.setenv(alert_send.HAND_OVER_ENV, "1")
    monkeypatch.setenv("NOUSERGON_ALLOW_TEST_EVENTS", "1")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    index({"box-health": {"send": "silent"}})
    monkeypatch.setattr(telegram, "get_secret", lambda *a, **k: "configured")
    client = MagicMock()
    client.put_events.return_value = {"FailedEntryCount": 0, "Entries": [{"EventId": "accepted"}]}
    with patch("boto3.client", return_value=client), patch.object(telegram, "_deliver", return_value=True) as deliver:
        yield client, deliver


def _validate_event(detail: dict[str, object]) -> None:
    schema = Path(alerts.fleet_events.__file__).with_name("fleet_event_schema_v1.json")
    pytest.importorskip("jsonschema").validate(detail, json.loads(schema.read_text()))


def test_direct_handover_loses_the_footer_or_sends_twice(direct_bus):
    client, deliver = direct_bus
    assert telegram.send_message("x" * 4000, source="box-health", action="Restart disk_check")
    deliver.assert_not_called()
    client.put_events.assert_called_once()
    detail = json.loads(client.put_events.call_args.kwargs["Entries"][0]["Detail"])
    assert detail["handed_over"] is True and detail["disable_notification"] is True
    assert r"Restart disk\_check" in detail["body"]
    assert detail["parse_mode"] == "Markdown"
    _validate_event(detail)


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("mode", ["HTML", "Markdown", None])
def test_handover_loses_markup_or_leaves_invalid_html_after_redaction(direct_bus, direct, mode):
    client, deliver = direct_bus
    message = "<b>Failed</b> ?apiKey=private-test-value" if mode == "HTML" else r"*Failed* [spot_backtest] `a\b`"
    if direct:
        assert telegram.send_message(message, source="box-health", parse_mode=mode)
    else:
        assert alerts.publish(message, source="box-health", sns=False, parse_mode=mode).event_emitted
    deliver.assert_not_called()
    detail = json.loads(client.put_events.call_args.kwargs["Entries"][0]["Detail"])
    assert detail["handed_over"] is True
    if mode is None:
        assert "parse_mode" not in detail
        assert message in detail["body"]
    else:
        assert detail["parse_mode"] == mode
    if mode == "HTML":
        assert "<b>Failed</b> ?apiKey=&lt;REDACTED&gt;" in detail["body"]
        assert "private" not in detail["body"]
    elif mode == "Markdown":
        assert r"*Failed* \[spot\_backtest\] \`a\\b\`" in detail["body"]
    _validate_event(detail)


@pytest.mark.parametrize("failure", [
    {"FailedEntryCount": 1, "Entries": [{"ErrorCode": "AccessDeniedException"}]},
    {"FailedEntryCount": 0, "Entries": [{}]},
    {"FailedEntryCount": 0, "Entries": [{"EventId": "id", "ErrorMessage": "rejected value"}]},
    {"FailedEntryCount": False, "Entries": [{"EventId": "id"}]},
    TimeoutError("rejected value"),
])
def test_an_alert_is_lost_when_the_bus_refuses_it(direct_bus, failure, caplog):
    client, deliver = direct_bus
    client.put_events.side_effect = [failure, TimeoutError("rejected value")]
    assert telegram.send_message("disk full", source="box-health")
    assert "handover failed" in caplog.text and "rejected value" not in caplog.text
    deliver.assert_called_once()
    assert deliver.call_args.args[1]["disable_notification"] is True
    client.put_object.assert_called_once()
    detail = json.loads(client.put_object.call_args.kwargs["Body"])["detail"]
    assert "parse_mode" not in detail
    assert "handed_over" not in detail and detail["channels"]["telegram"] is True


def test_a_message_for_another_chat_goes_to_the_wrong_one(direct_bus):
    client, deliver = direct_bus
    assert telegram.send_message("disk full", source="box-health", chat_id=42)
    deliver.assert_called_once()
    assert deliver.call_args.args[1]["chat_id"] == 42
    client.put_events.assert_called_once()
    assert "handed_over" not in json.loads(client.put_events.call_args.kwargs["Entries"][0]["Detail"])


def test_failed_delivery_record_leaks_fallback_error(direct_bus, caplog):
    client, deliver = direct_bus
    client.put_events.side_effect = TimeoutError("rejected value")
    client.put_object.side_effect = RuntimeError("private fallback error")
    assert telegram.send_message("disk full", source="box-health")
    deliver.assert_called_once()
    assert "NOUSERGON_ALERT_EVENT_EMIT_FAILED" in caplog.text
    assert "rejected value" not in caplog.text and "private fallback error" not in caplog.text
