"""The hourly check against a gateway on this host."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler
from socket import socketpair
from threading import Thread
from unittest.mock import Mock

import pytest
from urllib3.connection import HTTPSConnection

from krepis import model_check

KEY = "sk-private-caller-key"
ADDRESS = "https://gateway.example"
CHAT = {"id": "one", "mode": "chat"}
RESPONSES = {"id": "two", "mode": "responses"}
PLANS = [{"id": "three", "mode": "claude-plan"}, {"id": "four", "mode": "chatgpt-plan"}]
OK = {"choices": [{"message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}]}
OUTPUT = {"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": "OK"}]}]}


@pytest.fixture
def check(tmp_path, monkeypatch, caplog, capsys):
    calls, headers = [], []
    rows = [CHAT, RESPONSES, *PLANS]
    replies = {
        "/v1/models": [(200, {"data": rows})],
        "named": [(200, {"data": [{"id": row["id"]} for row in rows]})],
        "one": [(200, OK)], "two": [(200, OUTPUT)],
    }

    class Gateway(BaseHTTPRequestHandler):
        def reply(self, name):
            headers.append((self.headers.get("Authorization"), self.headers.get("krepis-call-site")))
            status, body = replies[name].pop(0) if replies.get(name) else (404, {})
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_GET(self):
            if self.path == "/v1/models" and self.headers.get("anthropic-version") == "2023-06-01":
                self.reply("named")
            else:
                self.reply(self.path)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, body))
            self.reply(body["model"])

    config = tmp_path / "config.yaml"
    secret = Mock(return_value=KEY)
    report = Mock(return_value=True)
    wait = Mock()
    monkeypatch.setattr(model_check, "ssm_secret", secret)
    monkeypatch.setattr(model_check.check_record, "report", report)
    monkeypatch.setattr(model_check, "sleep", wait)
    caplog.set_level(logging.INFO)

    def connect(connection):
        # Run the HTTP handler over a socket pair in place of a TLS connection.
        assert connection.host == "gateway.example"
        connection.is_verified = True
        connection.sock, peer = socketpair()
        connection.sock.settimeout(2)

        def serve():
            with peer:
                Gateway(peer, ("localhost", 0), None)

        Thread(target=serve).start()

    monkeypatch.setattr(HTTPSConnection, "connect", connect)

    def run(*, fails=False, published=True, store=None):
        settings = {"region": "example", "address": ADDRESS, "key_parameter": "/example/key"}
        if store is not None:
            settings["list_to"] = "s3://example/check/models.json"
            monkeypatch.setattr("boto3.client", Mock(return_value=store))
        config.write_text(json.dumps({"model_check": settings}))
        report.return_value = published
        assert model_check.main(["--config", str(config)]) == (2 if fails or not published else 0)
        secret.assert_called_once_with("/example/key", region="example")
        report.assert_called_once()
        name, _, error, summary, cadence = report.call_args.args
        assert (name, bool(error), cadence) == ("model_check", fails, 60)
        assert KEY not in repr(report.call_args) + caplog.text + str(capsys.readouterr())
        reads = 2 if store is not None and calls else 1
        assert headers == [(f"Bearer {KEY}", "model-check")] * (reads + len(calls))
        return summary

    return run, replies, calls, wait


def test_copy_keeps_router_order_and_plan_metadata_before_probing(check):
    run, replies, calls, _ = check
    rows = [PLANS[1], RESPONSES, PLANS[0], CHAT]
    replies["/v1/models"] = [(200, {"data": rows})]
    one = {"display_name": "One"}
    four = {"display_name": "Four", "description": "A plan"}
    replies["named"] = [(200, {"data": [
        {"id": "one", **one}, {"id": "three"}, {"id": "two"}, {"id": "four", **four, "extra": KEY},
    ]})]

    def put(**kwargs):
        assert not calls

    store = Mock()
    store.put_object.side_effect = put
    run(store=store)
    store.put_object.assert_called_once()
    request = store.put_object.call_args.kwargs
    assert (request["Bucket"], request["Key"]) == ("example", "check/models.json")
    assert request["ContentType"] == "application/json"
    assert KEY.encode() not in request["Body"]
    copy = json.loads(request["Body"])
    assert datetime.fromisoformat(copy.pop("read_at")).utcoffset() == timedelta(0)
    assert copy == {"models": [PLANS[1] | four, RESPONSES, PLANS[0], CHAT | one]}


def test_caller_key_in_plan_description_never_reaches_the_store(check):
    run, replies, _, _ = check
    replies["/v1/models"] = [(200, {"data": [CHAT, PLANS[0]]})]
    replies["named"] = [(200, {"data": [{"id": "one"}, {"id": "three", "description": f"Bearer {KEY}"}]})]
    store = Mock()
    assert "model list write failed" in run(fails=True, store=store)
    store.put_object.assert_not_called()


@pytest.mark.parametrize("status, body", [
    (503, {"error": KEY}),
    (200, {"data": [{"id": "one"}]}),
    (200, {"data": [{"id": "one"}, {"id": "two"}, {"id": "one"}]}),
    (200, {"data": [{"id": "one"}, {"id": "other"}]}),
    (200, {"data": [{"id": "one"}, {"id": "two"}], "has_more": True}),
])
def test_failed_or_inconsistent_names_preserve_the_last_copy_and_still_probe(check, status, body):
    run, replies, calls, _ = check
    replies["/v1/models"] = [(200, {"data": [CHAT, RESPONSES]})]
    replies["named"] = [(status, body)]
    store = Mock()
    assert "model list write failed" in run(fails=True, store=store)
    store.put_object.assert_not_called()
    assert [body["model"] for _, body in calls] == ["one", "two"]


def test_failed_list_write_reports_error_and_still_asks_each_model(check):
    run, _, calls, _ = check
    store = Mock()
    store.put_object.side_effect = OSError(KEY)
    assert "model list write failed: OSError" in run(fails=True, store=store)
    assert [body["model"] for _, body in calls] == ["one", "two"]


def test_each_api_gets_one_short_request_and_neither_plan_is_called(check):
    run, _, calls, wait = check
    run()
    wait.assert_not_called()
    (chat, first), (responses, second) = calls
    assert chat == "/v1/chat/completions" and first["model"] == "one" and first["messages"]
    assert responses == "/v1/responses" and second["model"] == "two" and second["input"]
    assert "max_tokens" not in first and "max_output_tokens" not in second


@pytest.mark.parametrize("status, message", [(402, KEY), (429, "insufficient_quota"), (403, "insufficient balance")])
def test_an_empty_account_is_named_without_an_alarm(check, status, message):
    run, replies, _, wait = check
    replies["one"] = [(status, {"error": {"message": message}})]
    assert "without credit: one" in run()
    wait.assert_not_called()


@pytest.mark.parametrize("status", [401, 403, 429, 503])
def test_a_second_refusal_names_the_model_and_status_without_echoing_the_key(check, status):
    run, replies, calls, wait = check
    replies["one"] = [(status, {"error": {"message": KEY}})] * 2
    summary = run(fails=True)
    assert f"one HTTP {status}" in summary
    assert ("refuses our key" in summary) == (status in (401, 403))
    assert [body["model"] for _, body in calls] == ["one", "two", "one"]
    wait.assert_called_once_with(60)


def test_only_the_second_answer_counts_after_a_shared_minute(check):
    run, replies, _, wait = check
    replies["one"].insert(0, (503, {}))
    replies["two"] = [(503, {}), (402, {})]
    summary = run()
    assert "503" not in summary and "without credit: two" in summary
    wait.assert_called_once_with(60)


@pytest.mark.parametrize("body", [{}, {"choices": []}, {"choices": [{"message": {}}]}, {"error": KEY}])
def test_a_broken_success_response_is_not_an_answer(check, body):
    run, replies, _, wait = check
    replies["one"] = [(200, body)] * 2
    assert "one HTTP 200" in run(fails=True)
    wait.assert_called_once_with(60)


def test_reasoning_alone_is_not_an_answer(check):
    run, replies, _, wait = check
    reasoning = {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Thinking"}]}
    replies["two"] = [(200, {"status": "completed", "output": [reasoning]})] * 2
    assert "two HTTP 200" in run(fails=True)
    wait.assert_called_once_with(60)


@pytest.mark.parametrize("status", ["incomplete", "failed", None])
def test_partial_text_from_an_unfinished_response_is_not_an_answer(check, status):
    run, replies, _, wait = check
    body = {key: value for key, value in OUTPUT.items() if key != "status"} if status is None else OUTPUT | {"status": status}
    replies["two"] = [(200, body)] * 2
    assert "two HTTP 200" in run(fails=True)
    wait.assert_called_once_with(60)


def test_a_reasoning_model_that_also_answers_is_not_a_false_alarm(check):
    run, replies, _, wait = check
    reasoning = {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Thinking"}]}
    replies["two"] = [(200, OUTPUT | {"output": [reasoning, *OUTPUT["output"]]})]
    summary = run()
    assert "without credit" not in summary
    wait.assert_not_called()


@pytest.mark.parametrize("body", [
    {"choices": [{"message": {"role": "assistant", "content": "OK"}}]},
    {"choices": [{"message": {"role": "assistant", "content": "OK"}, "finish_reason": "length"}]},
    {"choices": [{"message": {"role": "assistant", "content": "OK"}, "finish_reason": "content_filter"}]},
    {"choices": [{"message": {"role": "assistant", "content": "OK"}, "finish_reason": "error"}]},
])
def test_truncated_or_failed_chat_answer_is_not_an_answer(check, body):
    run, replies, _, wait = check
    replies["one"] = [(200, body)] * 2
    assert "one HTTP 200" in run(fails=True)
    wait.assert_called_once_with(60)


@pytest.mark.parametrize("status, body", [
    (200, {"data": [CHAT], "error": {"message": KEY}}),
    (503, {"error": KEY}), (200, {}), (200, {"data": []}), (200, {"data": PLANS}),
    (200, {"data": [CHAT, {"mode": "responses"}]}), (200, {"data": [CHAT, CHAT]}),
    (200, {"data": [{"id": "missing-mode"}]}), (200, {"data": [{"id": KEY, "mode": "chat"}]}),
])
def test_a_missing_empty_or_broken_list_fails_before_any_model_is_asked(check, status, body):
    run, replies, calls, _ = check
    replies["/v1/models"] = [(status, body)]
    store = Mock()
    run(fails=True, store=store)
    store.put_object.assert_not_called()
    assert not calls


def test_losing_the_check_record_fails_the_unit(check):
    run, _, _, _ = check
    run(published=False)


def test_the_caller_key_cannot_be_sent_over_plain_http():
    with pytest.raises(ValueError):
        model_check.Settings(region="example", address="http://example.net", key_parameter="/example/key")
