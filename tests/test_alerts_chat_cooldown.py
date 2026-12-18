"""One chat message per condition per 24 hours (Brian, 2026-11-30)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from krepis import alerts

pytestmark = pytest.mark.chat_cooldown

_BOX = (
    "dashboard EC2 (i-09b539c844515d549) health alert:\n"
    " - timer job failing: emit-service-memory.timer (last run result=exit-code, "
    "driver=unattributed, failing run started Mon 2026-11-30 {t} UTC)"
)


def test_run_timestamps_do_not_make_a_new_condition():
    a = alerts.chat_cooldown_key("box-health", _BOX.format(t="16:18:33"))
    b = alerts.chat_cooldown_key("box-health", _BOX.format(t="16:28:33"))
    assert a == b


def test_a_different_unit_or_source_is_a_different_condition():
    base = alerts.chat_cooldown_key("box-health", _BOX.format(t="1"))
    assert base != alerts.chat_cooldown_key("box-health", _BOX.format(t="1").replace("emit-service", "fstrim"))
    assert base != alerts.chat_cooldown_key("other", _BOX.format(t="1"))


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
    store: dict[str, int] = {}
    def claim(bucket, marker, **kwargs):
        if marker in store:
            return False, "marker", None

        def settle(sent):
            if sent:
                store[marker] = store.get(marker, 0) + 1

        return True, "claimed", settle

    monkeypatch.setattr(alerts._dedup, "claim_chat_marker", claim)
    sends: list[str] = []

    def _send(text, disable_notification=False, bot_token=None, chat_id=None, message_thread_id=None):
        sends.append(text)
        return True

    def _run(message: str, **kwargs):
        with patch.dict("sys.modules", {"boto3": fake, "krepis.telegram": MagicMock(send_message=_send)}):
            return alerts.publish(message, source="box-health", severity="critical", **kwargs)

    return _run, sends, store


def test_a_repeat_inside_24h_is_recorded_not_sent(run):
    publish, sends, store = run
    first = publish(_BOX.format(t="16:18:33"))
    second = publish(_BOX.format(t="16:28:33"))
    assert len(sends) == 1
    assert not first.chat_cooldown_held
    assert second.chat_cooldown_held
    assert not second.telegram.ok
    assert second.tier == "tracked-only"
    assert second.event_emitted is True  # still on the bus, so on /page/incidents
    assert list(store.values()) == [1]


def test_an_unreadable_marker_sends(run, monkeypatch):
    publish, sends, _store = run
    monkeypatch.setattr(
        alerts._dedup, "claim_chat_marker", lambda *a, **kw: (True, "marker check error", None),
    )
    publish(_BOX.format(t="1"))
    publish(_BOX.format(t="2"))
    assert len(sends) == 2
