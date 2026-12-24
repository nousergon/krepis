"""Shared test fixtures for ``krepis``.

``publish`` (``alerts.py``) gained a ``PYTEST_CURRENT_TEST`` guard that
short-circuits real SNS / Telegram fan-out from inside any test process
(the cross-repo chokepoint, L4566). This lib's OWN alert tests, however,
deliberately exercise the real fan-out logic against mocked boto3 /
Telegram transports — so they must opt back in via the
``ALPHA_ENGINE_ALLOW_TEST_ALERTS`` escape hatch. Enable it for the whole
lib suite here; the one test that verifies the guard itself unsets it.
"""
from types import SimpleNamespace
from urllib.parse import urlsplit

from botocore.exceptions import EndpointConnectionError
from botocore.httpsession import URLLib3Session
import pytest


@pytest.fixture(autouse=True)
def _no_real_aws(monkeypatch):
    """Block SDK transport and report attempts even when callers catch errors."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    requests = []

    def blocked_send(self, request):
        requests.append(f"{request.method} {urlsplit(request.url).hostname}")
        raise EndpointConnectionError(endpoint_url=request.url)

    monkeypatch.setattr(URLLib3Session, "send", blocked_send)
    yield
    if requests:
        pytest.fail("Real AWS requests attempted: " + ", ".join(requests))


@pytest.fixture(autouse=True)
def _allow_real_alert_fanout_under_mocked_transports(monkeypatch):
    monkeypatch.setenv("ALPHA_ENGINE_ALLOW_TEST_ALERTS", "1")
    yield


@pytest.fixture(autouse=True)
def _no_ssm_master_key_lookup_from_tests(monkeypatch):
    """Cut the one router leg that shells out to AWS.

    ``_resolve_litellm_master_key`` falls back to ``aws ssm get-parameter``. On a
    machine with no working credentials that call fails, and six tests in
    ``test_router.py`` were green only because of it — they asserted "no master
    key is resolvable here", which is a fact about the laptop, not about krepis.
    Giving the laptop a non-expiring machine identity (nous-ergon-ops-PR237)
    turned all six red on the same run.

    CI never had credentials, so CI never saw it: the suite would have stayed
    green while being wrong. Neutralising the leg makes the outcome the same
    everywhere. A test that wants the SSM path patches
    ``krepis.router._litellm_master_key_from_ssm`` directly.
    """
    monkeypatch.setattr(
        "krepis.router._litellm_master_key_from_ssm",
        # Takes the consumer's credential name since alpha-engine-config-I6414.
        # The default keeps this stub callable by any test that still invokes
        # the leg with no argument.
        lambda name="LITELLM_MASTER_KEY": None,
        raising=True,
    )
    yield


@pytest.fixture(autouse=True)
def _chat_cooldown_off_unless_asked(request, monkeypatch):
    """Neutralise the 24h chat cooldown's S3 marker for every test.

    The cooldown reads and writes an S3 marker on each chat-bound publish, and
    most alert tests run against a fake boto3 that refuses S3 on purpose. Tests
    of the cooldown itself carry ``@pytest.mark.chat_cooldown`` and provide
    their own in-memory storage.
    """
    if request.node.get_closest_marker("chat_cooldown"):
        yield
        return
    monkeypatch.setattr("krepis._dedup.claim_chat_marker", lambda *a, **k: (True, "stubbed", None))
    yield


@pytest.fixture(autouse=True)
def _no_action_gate_off_unless_asked(request, monkeypatch):
    """Existing transport tests send action-less pages and assert they reach the
    chat. The no-operator-action gate is exercised by tests marked
    ``@pytest.mark.no_action_gate``."""
    if request.node.get_closest_marker("no_action_gate"):
        yield
        return
    monkeypatch.setattr("krepis.alerts._no_action_held", lambda *a, **k: False)
    yield


@pytest.fixture(autouse=True)
def _send_gate_unset_unless_asked(request, monkeypatch):
    """No test reads the live row index. Tests of the gate carry ``@pytest.mark.send_gate``."""
    if request.node.get_closest_marker("send_gate"):
        yield
        return
    from krepis import alert_send

    monkeypatch.setattr(alert_send, "decide", lambda *a, **k: alert_send.SendDecision(rule=alert_send.RULE_UNSET))
    yield


@pytest.fixture
def fallback_marker(monkeypatch):
    from tests.test_dedup_claim_marker import _FakeS3

    marker = _FakeS3()
    monkeypatch.setattr("boto3.client", lambda name: marker)
    monkeypatch.setattr("krepis.alerts.publish", lambda *args, **kwargs: SimpleNamespace(any_ok=True))
    monkeypatch.setattr("krepis.alerts.publish_clear", lambda *args, **kwargs: SimpleNamespace(any_ok=True))
    return marker


def pytest_configure(config):
    config.addinivalue_line("markers", "chat_cooldown: exercises the 24h chat cooldown")
    config.addinivalue_line("markers", "no_action_gate: exercises the no-operator-action chat gate")
    config.addinivalue_line("markers", "send_gate: exercises the registry-row send gate")
