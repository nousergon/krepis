"""Shared test fixtures for ``krepis``.

``publish`` (``alerts.py``) uses a ``PYTEST_CURRENT_TEST`` guard that
short-circuits real SNS / Telegram fan-out from inside any test process.
This lib's alert tests exercise the real fan-out logic against mocked boto3 /
Telegram transports, so they must opt back in via
``ALPHA_ENGINE_ALLOW_TEST_ALERTS``. Enable it for the whole suite here;
the test that verifies the guard itself unsets it.
"""
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

from botocore.exceptions import EndpointConnectionError
from botocore.httpsession import URLLib3Session
import pytest

# krepis picks its secret rules when it is imported, and prefers those that the machine has in /opt. The tests always
# use the ones in this checkout, on a server that has others too.
os.environ["KREPIS_GITLEAKS_DIR"] = str(Path(__file__).parents[1] / "src" / "krepis" / "dlp_config")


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
def _root_logger_is_given_back():
    """A command under test gives the root logger a handler on the stream captured for that test. Left
    there, it writes the logs of later tests on the same worker to that closed stream, and Python's
    report of the failure puts the raw record into their output.
    """
    before, level = logging.root.handlers[:], logging.root.level
    yield
    logging.root.setLevel(level)
    for handler in logging.root.handlers[:]:
        if handler not in before:
            logging.root.removeHandler(handler)


@pytest.fixture(autouse=True)
def _allow_real_alert_fanout_under_mocked_transports(monkeypatch):
    monkeypatch.setenv("ALPHA_ENGINE_ALLOW_TEST_ALERTS", "1")
    yield


@pytest.fixture(autouse=True)
def _no_ssm_master_key_lookup_from_tests(monkeypatch):
    """Cut the one router leg that shells out to AWS.

    ``_resolve_litellm_master_key`` falls back to ``aws ssm get-parameter``, so
    leaving it live makes tests asserting no key depend on host credentials.
    Neutralising the leg makes the outcome the same everywhere.
    A test that wants the SSM path patches
    ``krepis.router._litellm_master_key_from_ssm`` directly.
    """
    monkeypatch.setattr(
        "krepis.router._litellm_master_key_from_ssm",
        # Takes the consumer's credential name.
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
