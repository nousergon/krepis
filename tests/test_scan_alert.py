"""Request findings alert once, without delaying requests or leaking secret text."""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Event
from unittest.mock import Mock

from krepis.router_host.scan_alert import Told


def test_a_caller_that_repeats_a_secret_is_told_once_not_per_request():
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    publish = Mock()
    told = Told(publish, clock=lambda: now)
    try:
        for _ in range(10):
            told.found("caller", "/responses", ["rule-b", "rule-a"])
        told.found("caller", "/chat/completions", ["rule-a", "rule-b"])
        told.found("caller", "/responses", ["rule-c"])
        told.found("another", "/responses", ["rule-a", "rule-b"])
        told._worker.submit(lambda: None).result(timeout=5)
        assert publish.call_count == 3
        now += timedelta(days=1)
        told.found("caller", "/responses", ["rule-b", "rule-a"])
        told._worker.submit(lambda: None).result(timeout=5)
        assert publish.call_count == 4
        assert publish.call_args.kwargs["dedup_key"] == "request-scan:caller:rule-a,rule-b"
        assert publish.call_args.kwargs["dedup_window_min"] == 10080
    finally:
        told._worker.shutdown(wait=True)


def test_an_alert_that_fails_never_reaches_the_request_and_is_tried_again(capsys):
    publish = Mock(side_effect=RuntimeError("secret exception text"))
    told = Told(publish)
    try:
        told.found("caller", "/responses", ["rule"])
        told._worker.submit(lambda: None).result(timeout=5)
        output = capsys.readouterr().err
        assert len(output.splitlines()) == 1
        assert '"step": "scan_alert"' in output
        assert '"outcome": "failed"' in output
        assert "RuntimeError" in output
        assert "secret exception text" not in output
        told.found("caller", "/responses", ["rule"])
        told._worker.submit(lambda: None).result(timeout=5)
        assert publish.call_count == 2
    finally:
        told._worker.shutdown(wait=True)


def test_an_alert_names_the_caller_and_rule_only():
    publish = Mock()
    told = Told(publish)
    try:
        told.found(None, "/responses", ["rule"])
    finally:
        told._worker.shutdown(wait=True)
    message = publish.call_args.args[0]
    fields = publish.call_args.kwargs
    assert "unnamed" in message and "/responses" in message and "rule" in message
    assert fields["dedup_key"] == fields["identity_key"] == "request-scan:unnamed:rule"
    assert fields["severity"] == "warning"
    assert fields["source"] == "router-request-scan"
    assert all(isinstance(value, str) and value for value in
               (message, fields["impact"], fields["action"], fields["auto_fix"]))
    assert "rotate" in fields["action"]


def test_a_slow_alert_does_not_hold_up_a_request():
    started, release = Event(), Event()

    def publish(*args, **kwargs):
        started.set()
        release.wait()

    told = Told(publish)
    request = ThreadPoolExecutor(max_workers=1)
    try:
        returned = request.submit(told.found, "caller", "/responses", ["rule"])
        assert started.wait(timeout=5)
        returned.result(timeout=5)
        assert not release.is_set()
    finally:
        release.set()
        request.shutdown(wait=True)
        told._worker.shutdown(wait=True)


def test_alerts_import_without_litellm_or_loading_the_publisher():
    result = subprocess.run(
        [sys.executable, "-c", "import sys; sys.modules['litellm'] = None; "
         "from krepis.router_host.scan_alert import Told; Told(); "
         "assert 'krepis.alerts' not in sys.modules"],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
