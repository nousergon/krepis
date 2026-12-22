"""No operator action declared → no chat message (Brian, 2026-12-03 / 12-07)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from krepis import alerts

pytestmark = pytest.mark.no_action_gate


@pytest.fixture
def run(monkeypatch):
    sns_client = MagicMock()
    sns_client.publish.return_value = {"MessageId": "m"}
    sts_client = MagicMock()
    sts_client.get_caller_identity.return_value = {"Account": "711398986525"}
    fake = MagicMock()
    fake.client.side_effect = lambda service, **kw: {"sns": sns_client, "sts": sts_client}[service]
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setattr(alerts, "_resolve_log_chat", lambda: (None, None))
    monkeypatch.setattr(alerts.fleet_events, "emit_alert_event", lambda **kw: True)
    # Isolate from registry/take-down state other tests leave cached.
    monkeypatch.setattr(alerts, "takedown_for", lambda *a, **k: None)
    alerts.alert_tiers.reset_cache()
    monkeypatch.setattr(
        alerts.alert_tiers, "resolve_tier",
        lambda *a, **k: alerts.alert_tiers.TierDecision(alerts.alert_tiers.TIER_PAGE, "test"),
    )
    sends: list[str] = []

    def _send(text, disable_notification=False, bot_token=None, chat_id=None, message_thread_id=None):
        sends.append(text)
        return True

    def _run(message: str, source: str = "router-canary", severity: str = "error", **kw):
        with patch.dict("sys.modules", {"boto3": fake, "krepis.telegram": MagicMock(send_message=_send)}):
            return alerts.publish(message, source=source, severity=severity, **kw)

    return _run, sends, sns_client


def test_no_action_is_recorded_not_sent(run):
    publish, sends, sns = run
    r = publish("Router canary FAILED on 4/4 class(es)")
    assert sends == []
    assert r.no_action_held and r.tier == "tracked-only"
    assert sns.publish.called, "still recorded on SNS / the alert log"
    assert r.event_emitted is True


def test_you_nothing_in_the_body_is_no_action(run):
    publish, sends, _ = run
    publish("thing broke\n\nAuto-fix: retry\nYou: nothing.", severity="critical")
    assert sends == []


def test_a_declared_action_still_reaches_the_chat(run):
    publish, sends, _ = run
    publish("out of credit", severity="warning", action="top up that provider's credit")
    publish("x\n*You:* approve the PR", severity="critical", source="other")
    assert len(sends) == 2


@pytest.mark.parametrize("source", ["crucible-v2/failure", "crucible-executor/x", "data-collection/report.daily"])
def test_trading_and_pipeline_sources_are_exempt(run, source):
    publish, sends, _ = run
    publish("pipeline failed", source=source)
    assert len(sends) == 1


def test_explicit_push_or_destination_is_honoured(run):
    publish, sends, _ = run
    publish("x", silent=False)
    publish("y", destination="operator_chat")
    assert len(sends) == 2


def test_info_is_untouched(run):
    publish, _sends, _ = run
    r = publish("daily report", severity="info")
    assert not r.no_action_held


@pytest.mark.parametrize("use_sns, bus, claim", [
    (True, True, "recorded on SNS and the overseer bus"),
    (False, True, "recorded on the overseer bus"),
    (False, False, "NOT RECORDED"),
])
def test_a_held_alert_claims_only_the_records_that_were_written(run, monkeypatch, use_sns, bus, claim):
    publish, sends, _ = run
    monkeypatch.setattr(alerts.fleet_events, "emit_alert_event", lambda **kw: bus)
    r = publish("CI RED on main", source="ci:example@main", sns=use_sns)
    assert sends == [] and f"; {claim}" in r.telegram.detail
