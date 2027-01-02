"""krepis.gateway_trial: a trial that calls out, or that says "ok" about a gateway that isn't."""
import copy
import json
import sys
import time
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest
import yaml

from krepis import gateway_trial
from krepis.gateway_trial import Result, SettingsError, judged, rewired

SETTINGS = {
    "config": {"adminAddr": "0.0.0.0:15000", "tracing": {"otlpEndpoint": "logs.example.com:4317"}, "storage": {"mode": "readOnly"}},
    "gateways": {"default": {"bindAddress": "0.0.0.0", "port": 300}},
    "llm": {
        "policies": {"apiKey": {"keys": [{"keyHash": "$ONE"}]}, "extAuthz": {"host": "unix:/run/x.sock"}},
        "providers": [{"name": "maker", "provider": "openai", "params": {"baseUrl": "https://api.example.com/v1"},
                       "defaults": {"auth": {"key": {"value": {"file": "/run/x/openai"}}}}}],
        "models": [{"name": "a", "provider": {"reference": "maker"}}],
    },
    "routes": [{"backends": [{"host": "search.example.com:443"}]}],
}
LOCAL = {"port": 4000, "provider": "http://127.0.0.1:9555", "scan": Path("/tmp/s"), "keys": Path("/tmp/k")}


def test_a_trial_calls_out_or_changes_the_settings_it_was_given() -> None:
    before = copy.deepcopy(SETTINGS)
    local = rewired(SETTINGS, **LOCAL)
    assert before == SETTINGS
    assert local["config"] == {"adminAddr": "off", "statsAddr": "off", "readinessAddr": "off"}
    assert local["gateways"] == {"default": {"bindAddress": "127.0.0.1", "port": 4000}}
    assert local["llm"]["policies"]["extAuthz"]["host"] == "unix:/tmp/s"
    [maker] = local["llm"]["providers"]
    assert maker["params"]["baseUrl"] == "http://127.0.0.1:9555/v1"
    assert maker["defaults"]["auth"]["key"]["value"] == {"file": "/tmp/k/openai"}
    assert local["routes"] == [{"backends": [{"host": "127.0.0.1:9555"}]}]


@pytest.mark.parametrize("more, why", [
    ({"binds": [{"port": 300}]}, "the top"),
    ({"backends": [{"ai": {"provider": {"openAI": {}}}}]}, "backends"),
    ({"routes": [{"backends": [{"ai": {}}]}]}, "routes.backends"),
    ({"llm": {"port": 300}}, "llm"),
    ({"llm": {"policies": {"promptGuard": {"request": []}}}}, "llm.policies"),
    ({"llm": {"policies": {"apiKey": {"metadata": {"sk-the-key": {"url": ""}}}}}}, "llm.policies.apiKey.metadata"),
    ({"gateways": {}}, "no gateway"),
    ({"llm": {"providers": [{"name": "maker", "provider": "openai"}]}}, "baseUrl"),  # the program knows the maker's address itself
    ({"llm": {"models": [{"name": "a", "provider": "anthropic", "params": {"baseUrl": None}}]}}, "baseUrl"),
])
def test_a_part_that_opens_a_port_or_calls_out_is_tried(more: dict[str, object], why: str) -> None:
    with pytest.raises(SettingsError, match=f"{why}$"):
        rewired({**SETTINGS, **more}, **LOCAL)


REFUSED = [Result("no key", 401, 401, 0), Result("an unknown key", 401, 401, 0), Result("an unknown model", 404, 404, 0), Result("a planted secret", 400, 400, 0)]
GOOD = [Result(f"{model} {how}", 200, 200, 1) for model in "ab" for how in ("whole", "streamed")]


@pytest.mark.parametrize("results, failed", [
    (GOOD + REFUSED, []),
    ([*GOOD[:3], Result("b streamed", 200, 503, 1), *REFUSED], [{"call": "b streamed", "expected": 200, "seen": 503}]),
    ([*GOOD[:3], Result("b streamed", 200, 0, 0), *REFUSED], [{"call": "b streamed", "expected": 200, "seen": 0}]),
    (GOOD + REFUSED[:3] + [Result("a planted secret", 400, 400, 1)],
     [{"call": "a planted secret", "expected": 400, "seen": 400, "provider_asked": 1}]),
    ([*GOOD[:3], Result("b streamed", 200, 200, 2), *REFUSED], [{"call": "b streamed", "expected": 200, "seen": 200, "provider_asked": 2}]),
])
def test_a_failed_call_reads_as_ok(results: list[Result], failed: list[dict[str, object]]) -> None:
    assert judged(results) == {"event": "gateway_trial", "outcome": "failed" if failed else "ok", "calls": 8, "failed": failed}


#: A small gateway in place of agentgateway: one key, the scan, and every model at one provider.
GATEWAY = """
import hashlib, http.client, json, os, socket, sys, yaml
from http.server import BaseHTTPRequestHandler, HTTPServer
settings = yaml.safe_load(open(sys.argv[2]))
MODELS = {models}
if "--validate-only" in sys.argv: sys.exit("//?" in settings["llm"]["providers"][0]["params"]["baseUrl"])
assert set(os.environ) <= {{"ONE", "LC_CTYPE"}}
class Gateway(BaseHTTPRequestHandler):
    def log_message(self, *_): pass
    def say(self, status, body=b"", kind="application/json"):
        self.send_response(status); self.send_header("content-type", kind); self.end_headers(); self.wfile.write(body)
    def do_GET(self): self.say(200, json.dumps({{"data": MODELS}}).encode())
    def do_POST(self):
        key = self.headers.get("x-litellm-api-key") or self.headers.get("authorization", "")
        if "sha256:" + hashlib.sha256(key.removeprefix("Bearer ").encode()).hexdigest() != os.environ["ONE"]: return self.say(401)
        body = self.rfile.read(int(self.headers["content-length"]))
        scan = http.client.HTTPConnection("scan")
        scan.sock = socket.socket(socket.AF_UNIX); scan.sock.connect(settings["llm"]["policies"]["extAuthz"]["host"][5:])
        scan.request("POST", "/", body)
        if (status := scan.getresponse().status) != 200: return self.say(status)
        if json.loads(body)["model"] not in [one.get("id") for one in MODELS]: return self.say(404)
        [maker] = settings["llm"]["providers"]
        provider = http.client.HTTPConnection(maker["params"]["baseUrl"].split("/")[2])
        provider.request("POST", self.path, body, {{"authorization": open(maker["defaults"]["auth"]["key"]["value"]["file"]).read()}})
        answer = provider.getresponse()
        self.say(answer.status, answer.read(), answer.headers["content-type"])
HTTPServer(("127.0.0.1", settings["gateways"]["default"]["port"]), Gateway).serve_forever()
"""
#: The last event without its end, one part of the words, or an event that is no JSON.
LOST = ("answer.read().removesuffix(b'\\n')", "answer.read().replace(b'Good-', b'', 1) if answer.headers['content-type'] == 'text/event-stream' else answer.read()",
        "answer.read().replace(b'data: {{', b'data: ', 1)".replace("{{", "{"))
MODELS = [{"id": name, "mode": mode} for name, mode in (("a", "chat"), ("b", "responses"), ("c", "claude-plan"), ("d", "chatgpt-plan"))]


@pytest.mark.parametrize("program, failed", [
    (GATEWAY.format(models=MODELS), []),
    (GATEWAY.format(models=[*MODELS, {"id": "e"}, {"id": "", "mode": "claude-plan"}, {"id": None, "mode": "claude-plan"}]),
     [{"call": name, "expected": 200, "seen": 0} for name in ("e", "model 6 of the list", "model 7 of the list")]),
    (GATEWAY.format(models=[]), [{"call": "the list of models", "why": "it is empty"}]),
    # It answers, but not with what the provider said.
    (GATEWAY.format(models=MODELS[:1]).replace("answer.read()", "b'oh'"), [{"call": f"a {how}", "expected": 200, "seen": 0} for how in ("whole", "streamed")]),
    # It loses the wish for a stream, or a stream breaks off after the words.
    (GATEWAY.format(models=MODELS).replace("request(\"POST\", self.path, body", "request(\"POST\", self.path, body.replace(b'true', b'false')"),
     [{"call": f"{model} streamed", "expected": 200, "seen": 0} for model in "abcd"]),
    *((GATEWAY.format(models=MODELS).replace("answer.read()", lost), [{"call": f"{model} streamed", "expected": 200, "seen": 0} for model in "abcd"])
      for lost in LOST),
    # A refused call reaches the provider in a form of its own.
    (GATEWAY.format(models=MODELS[:1]).replace("return self.say(404)", "body = b'no'; self.path = '/x'; status = 404").replace(
        "self.say(answer.status", "self.say(404 if body == b'no' else answer.status"),
     [{"call": "an unknown model", "expected": 404, "seen": 404, "provider_asked": 1}]),
    ("import sys; sys.exit('sk-the-key' if len(sys.argv) < 4 else 0)", "RuntimeError"),
    ("import signal, sys, time; len(sys.argv) < 4 or sys.exit(); signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)", "TimeoutError"),
], ids=["good", "no-mode", "no-models", "other-words", "no-stream", "no-end", "no-delta", "no-json", "asked", "ends", "never-answers"])
def test_a_gateway_that_fails_passes_stays_running_or_shows_its_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], program: str, failed: object
) -> None:
    monkeypatch.setattr(gateway_trial, "PATIENCE", 5 if "SIG_IGN" not in program else 1)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-the-key")
    providers = []
    provider = gateway_trial.Provider
    monkeypatch.setattr(gateway_trial, "Provider", lambda: providers.append(provider()) or providers[-1])
    started = []
    popen = gateway_trial.subprocess.Popen
    monkeypatch.setattr(gateway_trial.subprocess, "Popen", lambda *args, **more: started.append(popen(*args, **more)) or started[-1])
    (tmp_path / "gateway").write_text(f"#!{sys.executable}\n{program}")
    (tmp_path / "gateway").chmod(0o755)
    (tmp_path / "settings.yaml").write_text(yaml.safe_dump(SETTINGS))
    status = gateway_trial.main(str(tmp_path / "settings.yaml"), "--program", str(tmp_path / "gateway"))
    said = capfd.readouterr()
    line = json.loads(said.out)
    assert "sk-the-key" not in said.out + said.err
    assert (status, line["outcome"]) == ((1, "failed") if failed else (0, "ok"))
    if isinstance(failed, str):
        assert line["failed"][0]["why"].startswith(failed)
    else:
        assert line["failed"] == failed
    assert [one.poll() is not None for one in started] == [True, True]
    if not failed:
        assert [(one["path"], one["model"], one["key"][:6]) for one in providers[0].asked[::2]] == [
            ("/v1/chat/completions", "a", "trial-"), ("/v1/responses", "b", "trial-"),
            ("/anthropic/v1/messages", "c", "trial-"), ("/backend-api/codex/responses", "d", "trial-")]


def test_an_answer_that_never_ends_is_waited_for(monkeypatch: pytest.MonkeyPatch) -> None:
    class Drips(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            with suppress(OSError):
                while True:
                    self.wfile.write(b": still here\n\n")
                    time.sleep(0.05)

    monkeypatch.setattr(gateway_trial, "PATIENCE", 0.5)
    with ThreadingHTTPServer(("127.0.0.1", 0), Drips) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        with pytest.raises(TimeoutError):
            gateway_trial._ask(server.server_port, "GET", "/", {})
        server.shutdown()


def test_the_calls_after_a_silent_one_are_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each would wait as long again."""
    asked = []

    def silent(*call: object) -> tuple[int, bytes]:
        asked.append(call)
        raise TimeoutError

    monkeypatch.setattr(gateway_trial, "_ask", silent)
    with gateway_trial.Provider() as provider:
        results = gateway_trial._made(1, gateway_trial.calls(MODELS, "sk-k"), provider)
    assert ([one.seen for one in results], len(asked)) == ([0] * 12, 1)


def test_a_wrong_address_is_made_a_right_one(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    settings = copy.deepcopy(SETTINGS)
    settings["llm"]["providers"][0]["params"]["baseUrl"] = "https://?x"
    (tmp_path / "gateway").write_text(f"#!{sys.executable}\n{GATEWAY.format(models=MODELS)}")
    (tmp_path / "gateway").chmod(0o755)
    (tmp_path / "settings.yaml").write_text(yaml.safe_dump(settings))
    assert gateway_trial.main(str(tmp_path / "settings.yaml"), "--program", str(tmp_path / "gateway")) == 1
    assert json.loads(capsys.readouterr().out)["failed"] == [{"call": "the settings", "why": "the program refuses the settings"}]


CHUNK, END = {"object": "chat.completion.chunk", "choices": [{"delta": {"content": gateway_trial.ANSWER}}]}, {"type": "message_stop"}


@pytest.mark.parametrize("path, events", [
    ("/v1/chat/completions", [{"object": "chat.completion", "choices": [{"message": {"content": gateway_trial.ANSWER}}]}]),
    ("/v1/chat/completions", [CHUNK, {"error": {"message": "over"}}]),
    ("/anthropic/v1/messages", [CHUNK, END]),
    ("/anthropic/v1/messages", [{"type": "message", "content": [{"text": gateway_trial.ANSWER}]}, END]),
    ("/anthropic/v1/messages", [{"type": "content_block_delta", "delta": {"text": gateway_trial.ANSWER}}, {"type": "error"}, END]),
    ("/v1/responses", [CHUNK, {"type": "response.completed"}]),
    ("/v1/responses", [{"type": "response.output_text.delta", "delta": gateway_trial.ANSWER}, {"type": "response.failed"}, {"type": "response.completed"}]),
])
def test_a_stream_that_no_client_of_the_route_can_read_passes(path: str, events: list[dict[str, object]]) -> None:
    text = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + ("data: [DONE]\n\n" if path.endswith("completions") else "")
    assert not gateway_trial._holds(gateway_trial.Answer(200, "text/event-stream", text.encode()), path, streamed=True)
