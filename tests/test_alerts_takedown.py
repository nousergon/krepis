"""The take-down list: a listed alert kind reaches its console record only, and every doubt sends."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from krepis import alerts

BUCKET = "example-bucket"


def _doc(*entries: dict[str, object], enabled: bool = True, age: timedelta = timedelta(minutes=5),
         **extra: object) -> dict[str, object]:
    at = (datetime.now(timezone.utc) - age).isoformat()
    return {"enabled": enabled, "at": at, "demoted": list(entries), **extra}


def _entry(source: str, alert_class: str | None = None) -> dict[str, object]:
    return {"kind_key": alerts.alert_kind_key(source, alert_class), "source": source,
            "alert_class": alert_class or "", "sev": "example-I1"}


@pytest.fixture(autouse=True)
def _fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    alerts._TAKEDOWN_CACHE.clear()
    monkeypatch.delenv(alerts.TAKEDOWN_ENV, raising=False)


def _listing(monkeypatch: pytest.MonkeyPatch, doc: dict[str, object] | None) -> list[str]:
    reads: list[str] = []

    def fetch(bucket: str) -> dict[str, object] | None:
        reads.append(bucket)
        return doc
    monkeypatch.setattr(alerts, "_fetch_takedown_list", fetch)
    return reads


def test_the_kind_key_is_sha256_of_source_and_class_and_names_a_missing_source_by_its_origin() -> None:
    assert alerts.alert_kind_key("canary", "probe") == hashlib.sha256(b"canary\0probe").hexdigest()[:16]
    assert alerts.alert_kind_key(None, None) == hashlib.sha256(b"alerts.publish\0").hexdigest()[:16]


def test_a_listed_kind_is_taken_down_and_an_unlisted_one_is_not(monkeypatch: pytest.MonkeyPatch) -> None:
    _listing(monkeypatch, _doc(_entry("canary", "probe")))
    assert alerts.takedown_for("canary", "probe", "error", bucket=BUCKET) is not None
    assert alerts.takedown_for("canary", "other", "error", bucket=BUCKET) is None


@pytest.mark.parametrize("doc", [
    None,                                                     # unreadable or absent
    _doc(_entry("canary", "probe"), enabled=False),           # switched off
    _doc(_entry("canary", "probe"), age=timedelta(hours=3)),  # its publisher stopped
    {"enabled": True, "demoted": [_entry("canary", "probe")]},  # no `at`
    _doc({"source": "canary", "alert_class": "probe"}),       # an entry with no key
])
def test_every_doubt_keeps_alerting(monkeypatch: pytest.MonkeyPatch, doc: dict[str, object] | None) -> None:
    _listing(monkeypatch, doc)
    assert alerts.takedown_for("canary", "probe", "error", bucket=BUCKET) is None


def test_critical_kinds_and_critical_severity_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _listing(monkeypatch, _doc(_entry("trade-executor", "orders"), _entry("canary", "probe"),
                               _entry("nightly", "fx"), critical_patterns={"custom": r"\bfx\b"}))
    assert alerts.takedown_for("trade-executor", "orders", "error", bucket=BUCKET) is None
    assert alerts.takedown_for("nightly", "fx", "error", bucket=BUCKET) is None
    assert alerts.takedown_for("canary", "probe", "critical", bucket=BUCKET) is None
    assert alerts.takedown_for("canary", "probe", "warning", bucket=BUCKET) is not None


def test_the_list_is_read_once_per_ttl_and_can_be_switched_off(monkeypatch: pytest.MonkeyPatch) -> None:
    reads = _listing(monkeypatch, _doc(_entry("canary", "probe")))
    for _ in range(3):
        alerts.takedown_for("canary", "probe", "error", bucket=BUCKET)
    assert reads == [BUCKET]
    alerts._TAKEDOWN_CACHE.clear()
    monkeypatch.setenv(alerts.TAKEDOWN_ENV, "off")
    assert alerts.takedown_for("canary", "probe", "error", bucket=BUCKET) is None
    assert reads == [BUCKET]


Run = tuple[Callable[..., alerts.PublishResult], list[str], list[dict[str, object]]]


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch) -> Run:
    sns_client = MagicMock()
    sns_client.publish.return_value = {"MessageId": "m"}
    sts_client = MagicMock()
    sts_client.get_caller_identity.return_value = {"Account": "000000000000"}
    fake = MagicMock()
    fake.client.side_effect = lambda service, **kw: {"sns": sns_client, "sts": sts_client}[service]
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setattr(alerts, "_fetch_source_mutes", lambda *a, **kw: [])
    monkeypatch.setattr(alerts, "_resolve_log_chat", lambda: (None, None))
    monkeypatch.setattr(alerts, "_chat_cooldown_check", lambda b, m: (False, "fresh"))
    monkeypatch.setattr(alerts, "_chat_cooldown_write", lambda *a, **k: None)
    events: list[dict[str, object]] = []
    monkeypatch.setattr(alerts.fleet_events, "emit_alert_event", lambda **kw: events.append(kw) or True)
    sends: list[str] = []

    def _send(text: str, disable_notification: bool = False, bot_token: str | None = None,
              chat_id: str | None = None, message_thread_id: int | None = None) -> bool:
        sends.append(text)
        return True

    def _run(message: str, source: str, **kwargs: object) -> alerts.PublishResult:
        with patch.dict("sys.modules", {"boto3": fake, "krepis.telegram": MagicMock(send_message=_send)}):
            return alerts.publish(message, source=source, severity="error", **kwargs)

    return _run, sends, events


def test_a_taken_down_publish_sends_no_chat_message_but_still_emits_its_console_event(
        run: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    publish, sends, events = run
    first = publish("probe failed", "example-probe")
    _listing(monkeypatch, _doc(_entry("example-probe", first.alert_class)))
    alerts._TAKEDOWN_CACHE.clear()
    second = publish("probe failed again", "example-probe")
    assert len(sends) == 1 and not first.taken_down
    assert second.taken_down and second.tier == "tracked-only" and "example-I1" in second.tier_reason
    assert second.event_emitted is True and len(events) == 2
