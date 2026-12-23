"""Offline replay of the credit route: resolve_target -> custodial proxy -> Messages, at $0.

A loopback fake of the custodial proxy serves the health document and replays a cassette:
each exchange names the exact request body the client must send and the response to return.
A request that differs from the cassette fails the test, so the wire shape is pinned.
"""
from __future__ import annotations

import io
import json
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager, redirect_stdout
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional

import pytest

from krepis import credit_messages as cm
from krepis import model_registry, router

FIXTURES = Path(__file__).parent / "fixtures" / "credit_messages"
MODEL = "claude-sonnet-4-6"


def open_credit(**overrides: Any) -> Dict[str, Any]:
    state = {"route": "api", "available_microusd": 50_000_000, "reserve_microusd": 2_000_000,
             "expires_at": (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()}
    state.update(overrides)
    return state


class FakeProxy:
    """The custodial proxy's two surfaces: health, and Messages replaying a cassette."""

    def __init__(self, exchanges: List[Dict[str, Any]], credit: Optional[Dict[str, Any]] = None) -> None:
        self.exchanges = list(exchanges)
        self.health = {"credit_budget": credit or open_credit(), "credit_upstream_retry_allowed": False}
        self.seen: List[Dict[str, Any]] = []
        self.headers: List[Dict[str, str]] = []
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return None

            def reply(self, status: int, body: object) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path == "/__proxy_health__":
                    self.reply(200, proxy.health)
                else:
                    self.reply(404, {})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                proxy.seen.append(body)
                proxy.headers.append(dict(self.headers))
                if not proxy.exchanges:
                    self.reply(500, {"error": {"message": "cassette exhausted"}})
                    return
                exchange = proxy.exchanges.pop(0)
                if exchange.get("request") is not None and body != exchange["request"]:
                    self.reply(418, {"error": {"message": "request differs from the cassette"}})
                    return
                self.reply(exchange.get("status", 200), exchange["response"])

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    @contextmanager
    def running(self) -> Iterator["FakeProxy"]:
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        try:
            yield self
        finally:
            self.server.shutdown()
            self.server.server_close()


def cassette(name: str) -> List[Dict[str, Any]]:
    return json.loads((FIXTURES / name).read_text())["exchanges"]


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    """A registry with the credit plan's native entry; its endpoint is set per test."""
    row = {"id": "claude-credit", "native_egress": True, "provider": "anthropic", "route": "egress_proxy",
           "status": "active", "reachable_from": ["ec2"], "model": MODEL, "endpoints": {},
           "params": {"max_tokens": 16384}, "cost_per_1m_input": 3.0, "cost_per_1m_output": 15.0,
           "cost_per_1m_cache_read": 0.3}
    agents = SimpleNamespace(plans={"claude-api": "claude-credit"}, agents={}, groups={})
    monkeypatch.setattr(router, "_find_registry", lambda: "fixture")
    monkeypatch.setattr(model_registry, "load_registry", lambda path: SimpleNamespace(
        models={"claude-credit": row}, groups={}, doc={"agent_registry": {}}))
    monkeypatch.setattr(model_registry, "load_agents", lambda registry: agents)
    return row


def resolve(registry: Dict[str, Any], proxy: FakeProxy) -> Dict[str, Any]:
    registry["endpoints"] = {"anthropic": proxy.url}
    return router.resolve_target("claude-api", exec_context="ec2")


TOOLS = cassette("tool_loop.json")[0]["request"]["tools"]


def test_resolve_target_answers_the_custodial_route_with_prices(registry):
    with FakeProxy([]).running() as proxy:
        route = resolve(registry, proxy)
    assert route["plan"] == "claude-api" and route["wire"] == "anthropic" and route["route"] == "egress_proxy"
    assert route["deployment_id"] == MODEL and route["upstream_host"] == "api.anthropic.com"
    assert cm.endpoint(route)["messages_url"] == proxy.url + "/v1/messages"


def test_a_tool_loop_repeats_each_turn_unchanged_with_caching_on(registry):
    """Turn 2 repeats turn 1's blocks exactly as returned, provider fields included, and every
    request turns on automatic prompt caching (the cassette pins the exact bodies)."""
    with FakeProxy(cassette("tool_loop.json")).running() as proxy:
        route = resolve(registry, proxy)
        messages: List[Dict[str, Any]] = [{"role": "user", "content": "Set example.txt to 2, then finish."}]
        first = cm.send(route, cm.build_request(route, messages, max_tokens=1024, tools=TOOLS,
                                                user_id="replay:run-1:draft"), reserve_microusd=2_000_000)
        assert first["stop_reason"] == "tool_use"
        messages += [{"role": "assistant", "content": first["content"]},
                     {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_replay_01",
                                                   "content": "written", "is_error": False}]}]
        second = cm.send(route, cm.build_request(route, messages, max_tokens=1024, tools=TOOLS,
                                                 user_id="replay:run-1:draft"), reserve_microusd=2_000_000)
    assert second["stop_reason"] == "end_turn" and second["content"][0]["text"].startswith("Done")
    assert not proxy.exchanges, "every recorded exchange was replayed"
    assert proxy.headers[0]["X-Upstream-Host"] == "api.anthropic.com"
    assert first["usage"] == {"input_tokens": 412, "output_tokens": 61, "cache_read_input_tokens": 0,
                              "cache_creation_input_tokens": 0}
    assert first["cost_usd"] == pytest.approx((412 * 3.0 + 61 * 15.0) / 1e6)


def answer(**overrides: Any) -> Dict[str, Any]:
    body = {"id": "msg_replay", "model": MODEL, "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn", "usage": {"input_tokens": 10, "output_tokens": 2}}
    body.update(overrides)
    return body


def call(registry: Dict[str, Any], exchanges: List[Dict[str, Any]], *, credit: Optional[Dict[str, Any]] = None,
         reserve: int = 2_000_000) -> Any:
    with FakeProxy(exchanges, credit).running() as proxy:
        route = resolve(registry, proxy)
        body = cm.build_request(route, [{"role": "user", "content": "hi"}], max_tokens=64)
        try:
            return cm.send(route, body, reserve_microusd=reserve), proxy
        except cm.CreditRefusal as exc:
            return exc, proxy


@pytest.mark.parametrize("stop", ["end_turn", "tool_use", "max_tokens", "stop_sequence"])
def test_every_complete_stop_reason_is_an_answer(registry, stop):
    result, _ = call(registry, [{"response": answer(stop_reason=stop)}])
    assert result["stop_reason"] == stop


@pytest.mark.parametrize("response,reason", [
    (answer(stop_reason="pause_turn"), "incomplete provider response"),
    (answer(stop_reason=None), "incomplete provider response"),
    (answer(model="claude-other"), "incomplete or unexpected provider receipt"),
    (answer(id=""), "incomplete or unexpected provider receipt"),
    (answer(usage={"output_tokens": 2}), "unknown token usage"),
    (answer(usage={"input_tokens": -1, "output_tokens": 2}), "unknown token usage"),
])
def test_an_answer_that_cannot_be_used_as_sent_is_refused_by_name(registry, response, reason):
    result, _ = call(registry, [{"response": response}])
    assert isinstance(result, cm.CreditRefusal) and result.reason == reason


@pytest.mark.parametrize("credit", [
    open_credit(available_microusd=0), open_credit(available_microusd=2_000_000),
    open_credit(route="hold"), open_credit(expires_at="2020-01-01T00:00:00+00:00"), {"route": "api"}])
def test_refusal_at_zero_sends_nothing(registry, credit):
    result, proxy = call(registry, [{"response": answer()}], credit=credit)
    assert isinstance(result, cm.CreditRefusal) and result.reason == "credit is closed or at its reserve; nothing sent"
    assert proxy.seen == []


def test_the_callers_reserve_is_honoured_above_the_proxys(registry):
    result, proxy = call(registry, [{"response": answer()}], reserve=60_000_000)
    assert isinstance(result, cm.CreditRefusal) and proxy.seen == []


@pytest.mark.parametrize("message,reason", [
    ("LLM egress proxy could not reach upstream: credit admission refused; no upstream request sent",
     "HTTP 502: credit proxy refused admission; no upstream request sent"),
    ("BLOCKED by LLM egress proxy: secret pattern", "HTTP 502: credit proxy DLP blocked the request"),
    ("upstream said: overloaded, secret detail", "HTTP 502: credit call failed; outcome reconciled by the proxy ledger"),
])
def test_proxy_errors_become_fixed_reasons_and_are_never_retried(registry, message, reason):
    result, proxy = call(registry, [{"status": 502, "response": {"error": {"message": message}}},
                                    {"response": answer()}])
    assert isinstance(result, cm.CreditRefusal) and result.reason == reason
    assert len(proxy.seen) == 1, "one attempt only"
    assert "secret" not in result.reason


def test_cost_is_unknown_never_zero_when_a_billed_class_is_unpriced(registry):
    result, _ = call(registry, [{"response": answer(usage={"input_tokens": 10, "output_tokens": 2,
                                                            "cache_creation_input_tokens": 5})}])
    assert result["cost_usd"] is None
    result, _ = call(registry, [{"response": answer(usage={"input_tokens": 250_000, "output_tokens": 2})}])
    assert result["cost_usd"] is None


def test_turns_and_tools_pass_through_with_automatic_caching():
    turns = [{"role": "user", "content": [{"type": "text", "text": "a"}]},
             {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "n", "input": {}, "caller": {}}]},
             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "x"}]}]
    tools = [{"name": "n", "description": "d", "input_schema": {}, "strict": True}]
    body = cm.build_request(ROUTE, turns, max_tokens=8, tools=tools)
    assert body["messages"] == turns and body["tools"] == tools
    assert body["cache_control"] == {"type": "ephemeral"}
    with pytest.raises(ValueError):
        cm.build_request(ROUTE, [{"role": "assistant", "content": "prefill"}], max_tokens=8)


def test_the_cli_runs_the_whole_chain_and_names_refusals(registry, monkeypatch):
    with FakeProxy([{"response": answer()}]).running() as proxy:
        registry["endpoints"] = {"anthropic": proxy.url}
        out = io.StringIO()
        with redirect_stdout(out):
            code = router._messages_cli(["claude-api", "--exec-context", "ec2", "--reserve-microusd", "2000000"],
                                        json.dumps({"messages": [{"role": "user", "content": "hi"}],
                                                    "max_tokens": 64, "user_id": "smoke:1:draft"}))
        assert code == 0 and json.loads(out.getvalue())["stop_reason"] == "end_turn"
        assert proxy.seen[0]["metadata"] == {"user_id": "smoke:1:draft"}
        proxy.health["credit_budget"] = open_credit(route="hold")
        out = io.StringIO()
        with redirect_stdout(out):
            code = router._messages_cli(["claude-api", "--exec-context", "ec2"],
                                        json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}))
        assert code == 3 and json.loads(out.getvalue()) == {"refused": "credit is closed or at its reserve; nothing sent"}


ROUTE = {"route": "egress_proxy", "wire": "anthropic", "api_base_url": "http://127.0.0.1:9",
         "deployment_id": MODEL, "upstream_host": "api.anthropic.com"}


@pytest.mark.parametrize("change", [{"wire": "openai"}, {"api_base_url": "https://api.anthropic.com"},
                                    {"api_base_url": "http://127.0.0.1"}, {"deployment_id": ""},
                                    {"upstream_host": "a b"}, {"kind": "agent"}])
def test_only_a_bare_loopback_anthropic_route_is_callable(change):
    with pytest.raises(ValueError):
        cm.endpoint({**ROUTE, **change})


@pytest.mark.parametrize("kwargs", [{"max_tokens": 0}, {"max_tokens": 8, "tool_choice": {"type": "auto"}},
                                    {"max_tokens": 8, "user_id": "x" * 257}])
def test_malformed_requests_are_refused_before_any_call(kwargs):
    with pytest.raises(ValueError):
        cm.build_request(ROUTE, [{"role": "user", "content": "a"}], **kwargs)


@pytest.mark.parametrize("message", [{"role": "system", "content": "a"}, "not a turn"])
def test_a_request_that_is_not_a_conversation_is_refused(message):
    with pytest.raises(ValueError):
        cm.build_request(ROUTE, [message], max_tokens=8)


def test_system_and_tool_choice_are_carried():
    body = cm.build_request(ROUTE, [{"role": "user", "content": "a"}], max_tokens=8, system="s",
                            tools=[{"name": "n", "description": "d", "input_schema": {}}],
                            tool_choice={"type": "auto"})
    assert body["system"] == "s" and body["tool_choice"] == {"type": "auto"}


def test_credit_open_needs_a_parseable_expiry():
    assert not cm.credit_open(open_credit(expires_at="soon"), reserve_microusd=0)
    assert not cm.credit_open(open_credit(), reserve_microusd=-1)


class Canned:
    """A response object for the opener seam: fixed bytes, or a raised error."""

    def __init__(self, data: bytes) -> None:
        self.data = data

    def read(self, limit: int) -> bytes:
        return self.data[:limit]

    def __enter__(self) -> "Canned":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def opener_for(health: bytes, answer_bytes: bytes = b"{}") -> Any:
    def opener(request: Any, timeout: float) -> Canned:
        return Canned(health if isinstance(request, str) else answer_bytes)
    return opener


HEALTH = json.dumps({"credit_budget": open_credit(), "credit_upstream_retry_allowed": False}).encode()


def opener_failing_post(error: OSError) -> Any:
    def opener(request: Any, timeout: float) -> Canned:
        if isinstance(request, str):
            return Canned(HEALTH)
        assert isinstance(request, urllib.request.Request)
        raise error
    return opener


def test_a_proxy_that_dies_after_its_health_read_is_reported_as_nothing_sent():
    with pytest.raises(cm.CreditRefusal) as caught:
        cm.send(ROUTE, {"model": MODEL}, reserve_microusd=0,
                opener=opener_failing_post(urllib.error.URLError(ConnectionRefusedError())))
    assert caught.value.reason == f"credit proxy refused the connection; {cm.NOTHING_SENT}"
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__


def test_a_reset_after_connecting_is_not_reported_as_nothing_sent():
    error = urllib.error.URLError(ConnectionResetError())
    with pytest.raises(urllib.error.URLError) as caught:
        cm.send(ROUTE, {"model": MODEL}, reserve_microusd=0, opener=opener_failing_post(error))
    assert caught.value is error


@pytest.mark.parametrize("error", [urllib.error.URLError(TimeoutError()), TimeoutError()])
def test_a_timeout_on_the_call_is_not_reported_as_nothing_sent(error):
    with pytest.raises(type(error)) as caught:
        cm.send(ROUTE, {"model": MODEL}, reserve_microusd=0, opener=opener_failing_post(error))
    assert caught.value is error


def test_the_cli_reports_a_refused_connection_as_a_refusal_not_a_crash(monkeypatch):
    reason = f"credit proxy refused the connection; {cm.NOTHING_SENT}"

    def refused(*args, **kwargs):
        raise cm.CreditRefusal(reason)

    monkeypatch.setattr(router, "resolve_target", lambda *args, **kwargs: ROUTE)
    monkeypatch.setattr(cm, "send", refused)
    out = io.StringIO()
    with redirect_stdout(out):
        code = router._messages_cli(["claude-api", "--exec-context", "ec2"], json.dumps({
            "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}))
    assert code == 3
    assert json.loads(out.getvalue()) == {"refused": reason}


@pytest.mark.parametrize("opener", [
    opener_for(b"not json"),
    opener_for(json.dumps({"credit_budget": open_credit(available_microusd=0),
                           "credit_upstream_retry_allowed": False}).encode()),
    opener_failing_post(urllib.error.URLError(ConnectionRefusedError())),
])
def test_every_certain_refusal_carries_the_nothing_sent_marker(opener):
    with pytest.raises(cm.CreditRefusal) as caught:
        cm.send(ROUTE, {"model": MODEL}, reserve_microusd=0, opener=opener)
    assert cm.NOTHING_SENT in caught.value.reason


@pytest.mark.parametrize("health,answer_bytes,reason", [
    (b"not json", b"{}", "credit proxy health unreadable; nothing sent"),
    (b"[]", b"{}", "credit proxy health unreadable; nothing sent"),
    (HEALTH, b"x" * (cm.RESPONSE_LIMIT + 2), "credit response too large"),
    (HEALTH, b"not json", "credit response is not JSON"),
])
def test_unreadable_bodies_are_named_refusals(health, answer_bytes, reason):
    body = cm.build_request(ROUTE, [{"role": "user", "content": "a"}], max_tokens=8)
    with pytest.raises(cm.CreditRefusal) as caught:
        cm.send(ROUTE, body, reserve_microusd=0, opener=opener_for(health, answer_bytes))
    assert caught.value.reason == reason


def test_a_request_for_another_model_is_refused():
    with pytest.raises(cm.CreditRefusal):
        cm.send(ROUTE, {"model": "other", "messages": []}, reserve_microusd=0, opener=opener_for(HEALTH))


def test_the_cli_rejects_a_malformed_request(registry):
    assert router._messages_cli([], "{}") == 2
    assert router._messages_cli(["claude-api"], "[]") == 2
    assert router._messages_cli(["claude-api"], json.dumps({"messages": "x", "max_tokens": 8})) == 2


def test_check_answers_open_or_refuses_without_sending(registry):
    with FakeProxy([]).running() as proxy:
        registry["endpoints"] = {"anthropic": proxy.url}
        out = io.StringIO()
        with redirect_stdout(out):
            code = router._messages_cli(["claude-api", "--exec-context", "ec2", "--check"], "")
        assert code == 0 and json.loads(out.getvalue()) == {"open": True}
        proxy.health["credit_budget"] = open_credit(available_microusd=0)
        out = io.StringIO()
        with redirect_stdout(out):
            code = router._messages_cli(["claude-api", "--exec-context", "ec2", "--check"], "")
        assert code == 3 and proxy.seen == []


def test_a_request_that_is_not_a_conversation_is_a_named_refusal_at_the_cli(registry):
    with FakeProxy([]).running() as proxy:
        registry["endpoints"] = {"anthropic": proxy.url}
        out = io.StringIO()
        with redirect_stdout(out):
            code = router._messages_cli(["claude-api", "--exec-context", "ec2"], json.dumps({
                "messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}],
                "max_tokens": 8}))
        assert code == 3 and proxy.seen == []
        assert json.loads(out.getvalue()) == {"refused": "request is not a user-ending conversation; nothing sent"}
