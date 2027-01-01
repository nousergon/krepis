"""What an account's summary and alert say about findings, and when an alert
reached a person through ``live_io``. Both stop at ``SUMMARY_ITEMS`` and count
the rest; the page topic only reaches a person for a page-tier alert."""
from __future__ import annotations

import logging

import pytest

from krepis import alerts
from krepis.router_probes._common import (
    SUMMARY_ITEMS,
    Account,
    Unmeasured,
    live_io,
)
from krepis.router_probes.settings import RouterProbeSettings
from tests.test_router_probes import _settings


class _SpyIO:
    """The two calls an account makes: record the alert and the check."""

    def __init__(self) -> None:
        self.alerts: list[tuple[str, dict[str, object]]] = []
        self.checks: list[dict[str, object]] = []

    def alert(self, message: str, **kw: object) -> None:
        self.alerts.append((message, kw))

    def publish_check(self, **kw: object) -> None:
        self.checks.append(kw)


def _failing_account(count: int) -> tuple[Account, list[str]]:
    items = [f"item-{n:02d}" for n in range(count)]
    account = Account(logging.getLogger("test-router-probe-messages"), "run-1", items)
    for item in items:
        account.find(item, f"detail {item}", failing=True)
    return account, items


@pytest.mark.parametrize(("count", "has_more"), [(SUMMARY_ITEMS, False), (SUMMARY_ITEMS + 2, True)])
def test_summary_and_alert_name_every_finding_or_say_how_many_more(count: int, has_more: bool) -> None:
    account, items = _failing_account(count)
    io = _SpyIO()
    assert account.finish(io, check_id="p", label="Probe") == 3
    [(message, _)] = io.alerts
    summary = account.summary
    if not has_more:
        assert "more" not in summary and "more" not in message
        assert all(item in summary for item in items)
        assert all(item in message for item in items)
    else:
        assert summary.endswith("2 more")
        assert message.rstrip(".").endswith("2 more")
        for shown in (items[0], items[SUMMARY_ITEMS - 1]):
            assert shown in summary and shown in message
        hidden = items[SUMMARY_ITEMS]
        assert hidden not in summary and hidden not in message


@pytest.mark.parametrize(("tier", "sns_ok", "accepted"), [
    ("page", True, True),  # the page topic has a reader
    ("page", False, False),  # the topic refused the alert too
    ("notify-silent", True, False),  # below the page tier nobody reads that topic
])
def test_live_io_alert_takes_the_topic_only_for_a_page_tier_alert(
        tmp_path, monkeypatch, tier: str, sns_ok: bool, accepted: bool) -> None:
    sent = alerts.PublishResult(sns=alerts.ChannelResult(ok=sns_ok), tier=tier)
    monkeypatch.setattr(alerts, "publish", lambda *a, **k: sent)
    monkeypatch.setattr(alerts.alert_tiers, "resolve_tier",
                        lambda *a, **k: alerts.alert_tiers.TierDecision(tier=tier, reason="test"))
    live = live_io(RouterProbeSettings.load(_settings(tmp_path)), "x")

    def send() -> None:
        live.alert("m", impact="i", auto_fix="f", action="a", severity="warning",
                   source="s", condition="k", details_url=None)

    if accepted:
        send()
    else:
        with pytest.raises(Unmeasured):
            send()
