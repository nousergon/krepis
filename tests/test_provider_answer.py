"""krepis.provider_answer: the one reading of a provider's refusal.

Every case is offline: ``ask`` is exercised against a server on this host, or
against a closed port.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from krepis import model_probe as mp
from krepis import provider_answer as pa


class StatusError(Exception):
    """A failed call as a transport raises it: a status, and the provider's text."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status_code = status


@pytest.mark.parametrize(("status", "message"), [
    (400, "Your credit balance is too low to access the API"),
    (429, "insufficient_quota"),
])
def test_an_empty_account_is_not_a_bad_request_or_a_rate_limit(status, message):
    assert mp.error_reason(StatusError(status, message))[0] == "payment_required"


@pytest.mark.parametrize(("status", "message", "reason"), [
    (429, "You exceeded your current quota per minute", "rate_limited"),
    (400, "messages: too many tokens in the request", "invalid_request"),
])
def test_a_rate_limit_is_not_an_empty_account(status, message, reason):
    assert mp.error_reason(StatusError(status, message))[0] == reason


@pytest.mark.parametrize(("status", "body", "verdict"), [
    (200, "", "servable"),
    (0, "TimeoutError: timed out", "timeout"),
    (0, "ConnectionRefusedError: refused", "unreachable"),
    (400, "Secret detected in prompt", "dlp_blocked"),
    (402, "", "unfunded"),
    (429, '{"error": {"message": "insufficient_quota"}}', "unfunded"),
    (401, "Your credit balance is too low to access the API", "unfunded"),
    (401, "invalid x-api-key", "unauthorized"),
    (401, "<!DOCTYPE html><html><body>login</body></html>", "unauthorized"),
    (400, "unknown upstream host: example.net", "route_unconfigured"),
    (429, '{"error": {"message": "rate limit reached"}}', "cooled_down"),
    (500, "\n\n  <html><body>proxy error</body></html>", "wrong_path"),
    (404, "<!DOCTYPE html><html><body>not found</body></html>", "wrong_path"),
    (404, '{"error": {"message": "model not found"}}', "not_served"),
    (500, '{"error": {"message": "boom"}}', "error"),
])
def test_each_refusal_keeps_its_verdict(status, body, verdict):
    assert pa.classify(status, body) == verdict


@pytest.mark.parametrize(("status", "text", "expected"), [
    (402, "", True),
    (429, "insufficient_quota", True),
    (400, "Your credit balance is too low to access the API", True),
    (429, "You have no credits remaining. Add credits to continue using the API", True),
    (429, "You exceeded your current quota per minute", False),
    (401, "invalid x-api-key", False),
    (200, "insufficient_quota", False),
    (500, "insufficient_quota", False),
])
def test_only_an_empty_account_counts_as_one(status, text, expected):
    assert pa.out_of_credit(status, text) is expected


class Endpoint:
    """A router edge that answers one completion however the class says."""

    def __init__(self, status=200, body=b'{"choices": []}'):
        self.status, self.body, self.asked = status, body, []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers["content-length"])
                outer.asked.append((self.path, self.headers.get("Authorization"),
                                    self.headers.get("content-type"), self.rfile.read(length)))
                self.send_response(outer.status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(outer.body)))
                self.end_headers()
                self.wfile.write(outer.body)

            def log_message(self, *_):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def stop(self):
        self.http.shutdown()
        self.http.server_close()


@pytest.fixture
def endpoint():
    made = Endpoint()
    yield made
    made.stop()


def test_one_token_is_asked_for_with_the_bearer_key(endpoint):
    status, body = pa.ask(endpoint.url, model="m-1", key="k", timeout=5)
    assert (status, body) == (200, '{"choices": []}')
    path, authorization, content_type, sent = endpoint.asked[0]
    assert (path, authorization, content_type) == ("/chat/completions", "Bearer k", "application/json")
    asked = json.loads(sent)
    assert (asked["model"], asked["max_tokens"], asked["messages"]) == (
        "m-1", 1, [{"role": "user", "content": "ok"}])


def test_a_refused_call_is_its_status_and_body():
    refused = Endpoint(status=402, body=b'{"error": {"message": "out of credits"}}')
    try:
        assert pa.ask(refused.url, model="m", key="k", timeout=5) == (
            402, '{"error": {"message": "out of credits"}}')
    finally:
        refused.stop()


def test_bytes_that_are_not_text_are_replaced():
    odd = Endpoint(status=400, body=b"\xffnot text")
    try:
        status, body = pa.ask(odd.url, model="m", key="k", timeout=5)
    finally:
        odd.stop()
    assert status == 400 and body.startswith("\ufffd")


def test_a_closed_port_is_an_answer_not_an_exception():
    status, body = pa.ask("http://localhost:1", model="m", key="k", timeout=1)
    assert status == 0 and body
    assert pa.classify(status, body) == "unreachable"


@pytest.mark.parametrize("url", ["ftp://example.net", "file:///etc/passwd", "example.net"])
def test_a_url_that_is_not_http_is_refused(url):
    with pytest.raises(ValueError):
        pa.ask(url, model="m", key="k", timeout=1)


def test_the_module_holds_only_the_phrases_and_the_three_functions():
    assert set(pa.OUT_OF_CREDIT) == {
        "credit balance is too low", "insufficient balance", "insufficient_quota",
        "credit_balance_exhausted", "used all available credits", "out of credits", "no credits remaining",
        "prepayment credits are depleted"}
    assert set(pa.MAYBE_OUT_OF_CREDIT) == {"quota", "payment required", "billing"}
    assert pa.__all__ == ["OUT_OF_CREDIT", "MAYBE_OUT_OF_CREDIT", "out_of_credit", "classify", "ask"]
