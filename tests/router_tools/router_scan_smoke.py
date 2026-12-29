"""Send a planted secret through the real litellm of the published lock, started by `serve`, to a fake
provider, and spend that provider's budget.

A new litellm that moves the hook, or a route past it, would send secrets on without an error, and one that
counts cost under another name would go on past a budget. None of it shows elsewhere: the test suite's own
environment has an older litellm without its proxy.
"""
import atexit
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests
import yaml
from backports import zstd

from krepis.router_host.serve import qualify, serve
from krepis.router_host.settings import Router
from krepis.session_dlp import MADE_UP_SECRET

SECRET = MADE_UP_SECRET
MASTER = {"Authorization": "Bearer sk-smoke-master"}
#: Codex keeps its ChatGPT login in Authorization. Its address is fixed in litellm, so the start changes it.
CHATGPT = {"Authorization": "Bearer chatgpt-login", "x-litellm-api-key": "Bearer sk-smoke-master"}
#: Claude Code keeps its Claude plan's login there too. Without a key store no key has a name for the config to allow.
PLAN = "sk-ant-oat01-" + "smoke-login"
CLAUDE_CODE = {"Authorization": f"Bearer {PLAN}", "x-litellm-api-key": "sk-smoke-master",
               "User-Agent": "claude-cli/2.1.358 (external, sdk-cli)", "anthropic-beta": "oauth-2025-04-20,smoke"}
START = ("import os, sys; import litellm.proxy.pass_through_endpoints.codex_passthrough_endpoints as codex;"
         " codex.CHATGPT_API_BASE = os.environ['ANTHROPIC_API_BASE'] = sys.argv.pop(1);"
         " import krepis.router_host.request_scan as scan; scan.CALLERS = {plan: [None if name == 'smoke' else name for name in names] for plan, names in scan.CALLERS.items()}; from litellm.proxy.proxy_cli import run_server; run_server()")
ANSWER = {"id": "x", "model": "m", "object": "chat.completion", "created": 1, "created_at": 1, "status": "completed",
          "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
          "output": [], "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}], "tools": [],
          "tool_choice": "auto", "parallel_tool_calls": True,
          "usage": {"prompt_tokens": 1, "completion_tokens": 1, "input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}
#: What an Anthropic model answers, at two dollars.
ANTHROPIC = {"id": "x", "type": "message", "role": "assistant", "model": "m", "stop_reason": "end_turn", "stop_sequence": None,
             "content": [{"type": "text", "text": "ok"}], "usage": {"input_tokens": 1, "output_tokens": 1}}
LIMITED = "limited.example.com"
SAID = f"use {SECRET} here"
TOOL = {"type": "function", "function": {"name": "f", "description": SAID, "parameters": {"type": "object"}}}
CHAT = {"model": "one", "tools": [TOOL], "messages": [
    {"role": "user", "content": SAID},
    {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function",
                                          "function": {"name": "f", "arguments": json.dumps({"a": SECRET})}}]},
    {"role": "tool", "tool_call_id": "c1", "content": SAID}]}
MESSAGES = {"model": "one", "max_tokens": 9, "system": SAID, "messages": [
    {"role": "user", "content": [{"type": "text", "text": SAID}]}]}
RESPONSES = {"model": "one", "instructions": SAID, "input": [
    {"role": "user", "content": [{"type": "input_text", "text": SAID}]}]}
SENT = [("/v1/chat/completions", CHAT, MASTER, 4), ("/v1/messages", MESSAGES, MASTER, 2),
        ("/v1/responses", RESPONSES, MASTER, 2), ("/v1/embeddings", {"model": "one", "input": [SAID]}, MASTER, 1),
        ("/backend-api/codex/responses", RESPONSES | {"model": "m"}, CHATGPT, 2),
        ("/backend-api/codex/responses", RESPONSES | {"model": "m"}, CHATGPT | {"Content-Encoding": "zstd"}, 2)]
#: A field that can't change, routes that never call the hook, and routes that send a body litellm does not decode.
REFUSED = [("/v1/chat/completions", {"model": "one", "messages": [{"role": "tool", "tool_call_id": SECRET, "content": ""}]}, 400),
           ("/v1/messages/count_tokens", MESSAGES, 403), ("/v1/responses/input_tokens", RESPONSES, 403),
           ("/openai/v1/chat/completions", CHAT, 403), ("/anthropic/v1/messages", MESSAGES, 403)]
#: Bodies that litellm sends on without showing them to the hook, by what the caller calls them.
FORM = b'--b\r\nContent-Disposition: form-data; name="%s"\r\n\r\n' + SECRET.encode() + b"\r\n--b--\r\n"
FORMS = [(b"multipart/form-data; boundary=b", b"a"), (b"multipart/form-data; boundary=b", b'a"; filename="a.txt'),
         (b"application/json, multipart/form-data; boundary=b", b"a"),
         (b"application/json; a=multipart/form-data; boundary=b", b"a")]
received = []
arrived = []
failing = None  # the model that the provider has trouble with
provider_status = 200


class Provider(BaseHTTPRequestHandler):
    def do_POST(self):
        arrived.append({name.lower(): value for name, value in self.headers.items()})
        received.append(self.rfile.read(int(self.headers["content-length"])).decode())
        if failing and json.loads(received[-1])["model"] == failing:
            return self.send_error(500)
        empty = json.loads(received[-1]).get("model") == "empty" if provider_status != 200 else False
        if provider_status != 200:
            code = "insufficient_quota" if empty else "fixture"  # OpenAI's message does not hold the code
            text = json.dumps({"error": {"message": "fixture failure", "type": code, "code": code}}).encode()
            self.send_response(429 if empty else provider_status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(text)))
            if provider_status == 429 and not empty:
                self.send_header("retry-after", "30")
            self.end_headers()
            self.wfile.write(text)
            return
        self.do_GET()

    def do_GET(self):  # litellm also asks for models when it starts
        text = json.dumps(ANTHROPIC if self.path == "/v1/messages" else ANSWER).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(text)))
        self.end_headers()
        self.wfile.write(text)

    def log_message(self, *_):
        pass


def check(condition, what):
    if not condition:
        sys.exit(f"FAILED: {what}")
    print(f"ok: {what}")


def start(root, environment, **plan):
    """litellm as the unit starts it, and its address."""
    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as free:
        port = free.server_port
    router = Router.model_validate({
        "user": "x", "path": os.environ["PATH"].split(":"), "venv": "/x", "region": "us-east-1",
        "listen": {"host": "127.0.0.1", "port": port}, "secrets": {"master_key": "/x/key"}, "scan_requests": True,
        "upstreams": {LIMITED: {"address": provider, "key": "/x/limited", "budget": {"usd": 3, "per": "1d"}}},
        "inputs": {"registry": "models.yaml", "provider_rpm": "rpm.json", "proxy_settings": "settings.json"},
        "environment": {"OPENAI_API_KEY": "x", **({} if plan else {"ANTHROPIC_API_KEY": "x"}), **environment}, **plan})
    started = []

    def execve(program, argv, env):
        log = (root / "log").open("ab")
        started.append(subprocess.Popen([sys.executable, "-c", START, provider, *argv[1:]], env=env, stdout=log, stderr=log))
        atexit.register(started[0].kill)

    if not environment and not plan:
        qualify(router, root, fetch=lambda _name: "sk-smoke-master")
    serve(router, root, fetch=lambda _name: "sk-smoke-master", execve=execve)
    address = f"http://127.0.0.1:{port}"
    for _ in range(120):
        time.sleep(1)
        try:
            if requests.get(f"{address}/health/liveliness", timeout=5).ok:
                return started[0], address
        except requests.ConnectionError:
            pass
    sys.exit((root / "log").read_text())


server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
threading.Thread(target=server.serve_forever, daemon=True).start()
provider = f"http://127.0.0.1:{server.server_port}"
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    os.environ["RUNTIME_DIRECTORY"] = folder
    (root / "models.yaml").write_text(yaml.safe_dump({"schema_version": 1, "model_groups": {"low": ["one"], "med": ["two", "one"]}, "old_ids": ["one", "three", "own-plan"], "keywords": {
        name: {"offers": "a/" + name, "versions": [{"model": model, "offered_as": "a/" + name, "since": date(2026, 1, 1)}]}
        for name, model in (("two", "two"), ("gpt", "responses/six"))}, "models": [
        {"id": "gpt", "name": "GPT (API)", "provider": "openai", "model": "responses/six", "status": "active", "route": "egress_proxy"},
        *({"id": name, "name": name.title() + " (API)", "provider": "anthropic", "model": name, "status": "active", "route": "egress_proxy",
           "api_base": provider, "endpoints": {"anthropic": provider}, "upstream_host": LIMITED,
           "capabilities": {"prompt_caching": True}, "cost_per_1m_input": 1e6, "cost_per_1m_output": 1e6} for name in ("two", "three")),
        {"id": "own-plan", "provider": "openai", "model": "own", "status": "active", "route": "egress_proxy", "api_base": provider},
        *({"id": name, "provider": "openai", "model": model, "status": "active", "route": "egress_proxy", "api_base": provider,
           "cost_per_1m_input": 1.0, "cost_per_1m_output": 2.0} for name, model in (("one", "m"), ("four", "empty")))]}))
    for name in ("rpm.json", "settings.json"):
        (root / name).write_text("{}")
    router, address = start(root, {})
    for path, body, headers, secrets in SENT:
        data = json.dumps(body).encode()
        received.clear()
        answer = requests.post(address + path, timeout=60, headers={"Content-Type": "application/json", **headers},
                               data=zstd.compress(data) if "Content-Encoding" in headers else data)
        check(answer.ok and len(received) == 1 and SECRET not in received[0]
              and received[0].count("[proxy-redacted:") == secrets, f"{path} is redacted and sent")
    received.clear()
    for path, body, status in REFUSED:
        check(requests.post(address + path, json=body, headers=MASTER, timeout=60).status_code == status, f"{path}: {status}")
    for kind, name in FORMS:
        status = requests.post(f"{address}/backend-api/codex/responses", data=FORM % name, timeout=60,
                               headers={**CHATGPT, "Content-Type": kind.decode()}).status_code
        check(status == 415, f"Codex with {kind.decode()} and {name.decode()}: {status}")
    # The router as its own proxy: the request line then holds the whole address, as from a client in a sandbox.
    with requests.Session() as sandboxed:
        sandboxed.trust_env = False
        sandboxed.proxies = {"http": address}
        for path, body, headers, _secrets in SENT[:1] + SENT[4:5]:
            received.clear()
            answer = sandboxed.post(address + path, json=body, headers=headers, timeout=60)
            check(answer.ok and len(received) == 1 and SECRET not in received[0], f"{path} by its whole address is redacted and sent")
        received.clear()
        path, body, status = REFUSED[-1]
        check(sandboxed.post(address + path, json=body, headers=MASTER, timeout=60).status_code == status and not received,
              f"{path} by its whole address: {status}")
    query = requests.get(f"{address}/openai/v1/models", params={"q": SECRET}, headers=MASTER, timeout=60)
    check(query.status_code == 403 and not received, "nothing that was refused reached the provider")
    models = requests.get(f"{address}/backend-api/codex/models", params={"client_version": "1"}, headers=CHATGPT, timeout=60)
    check(models.status_code == 200 and "data" in models.json(), "Codex gets its list of models")
    ask = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 9}
    for model, served in (("two", True), ("three", True), ("two", False), ("three", False), ("med", True), ("one", True)):
        received.clear()
        answer = requests.post(f"{address}/v1/chat/completions", headers=MASTER, timeout=60,
                               json={"model": model, "no-log": True, **ask})  # the caller asks not to be counted
        check((answer.status_code, len(received)) == ((200, 1) if served else (429, 0)),
              f"{model}, when two and three share $3: {answer.status_code}")
        check(received == [] or ("cache_control" in received[0]) == (model != "one" and model != "med"),
              f"{model}: only what goes to Claude is marked to be cached")
        time.sleep(1)  # litellm adds the cost up after it has answered
    for route, asked in (("/v1/chat/completions", ask), ("/v1/messages", ask), ("/v1/responses", {"input": "hello"})):
        for provider_status, expected in ((429, 429), (402, 402), (500, 503), (502, 503), (400, 400)):
            for stream in (False, True):
                answer = requests.post(address + route, headers=MASTER, json={**asked, "model": "one", "stream": stream}, timeout=60)
                check(answer.status_code == expected, f"{route} stream={stream}, provider HTTP {provider_status} becomes {expected}: "
                      f"{answer.status_code}")
                check(answer.headers.get("retry-after") == ("30" if provider_status == 429 else None),
                      f"{route}: the provider's retry-after reaches the caller: {answer.headers.get('retry-after')}")
    provider_status = 429
    for model, expected in ("four", 402), ("one", 429):
        answer = requests.post(f"{address}/v1/chat/completions", headers=MASTER, timeout=60,
                               json={**ask, "model": model, "fallbacks": ["four"] if model == "one" else []})
        check(answer.status_code == expected and (model == "four" or "also failed" in answer.text),
              f"an empty account is {expected} if it is {model}'s own error: {answer.status_code}")
    provider_status = 200
    received.clear()
    for content in "hello", None:  # a message that is no object breaks litellm itself
        answer = requests.post(f"{address}/v1/chat/completions", headers=MASTER, json={"model": "one", "messages": [content]}, timeout=60)
        check(answer.status_code == 400, f"a malformed request is not a model that is down: {answer.status_code}")
    received.clear()
    for headers, model, expected in (({"Authorization": "Bearer invented-invalid-key"}, "one", 401),
                                     (MASTER, "not-listed", 400)):
        answer = requests.post(f"{address}/v1/chat/completions", headers=headers, json={**ask, "model": model}, timeout=60)
        check(answer.status_code == expected and not received, f"router HTTP {expected}: {answer.status_code}")
    known = requests.get(f"{address}/v1/model/info", headers=MASTER, timeout=60).json()["data"]
    for name in (row["model_info"]["id"] for row in known):  # one of them falls back to "one"
        requests.post(f"{address}/v1/chat/completions", json={"model": name, **ask}, headers=MASTER, timeout=60)
    check(received and not any(f'"{name}"' in body for body in received for name in ("two", "three")),
          "a deployment's id is no way past the budget")
    router.terminate()
    router.wait()
    router, address = start(root, {"KREPIS_DLP_DISABLED": "1"})
    received.clear()
    answer = requests.post(f"{address}/v1/chat/completions", json=CHAT, headers=MASTER, timeout=60)
    check(answer.status_code == 503 and not received, "nothing is sent while the scan does not work")
    router.terminate()
    router.wait()
    router, address = start(root, {}, claude_plan_callers=["smoke"], chatgpt_plan_callers=["another"], plan_usage={
        "limits": str(root / "missing.toml"), "meters": {"claude-plan": str(root / "missing.yaml")}})
    received.clear()
    arrived.clear()
    route = f"{address}/anthropic/v1/messages"
    answer = requests.post(route, params={"beta": "true"}, json=MESSAGES, headers=CLAUDE_CODE, timeout=60)
    check(answer.ok and len(received) == 1 and SECRET not in received[0] and received[0].count("[proxy-redacted:") == 2,
          "Claude Code's request is redacted and sent")
    check(all(arrived[0].get(name.lower()) == value for name, value in CLAUDE_CODE.items() if name != "x-litellm-api-key"),
          "Anthropic gets Claude Code's own login and headers")
    check("smoke-master" not in str(arrived), "Anthropic does not get the router's key")
    for name, value in ("Authorization", "Bearer sk-ant-api03-x"), ("User-Agent", "python-httpx"), ("x-api-key", "sk-ant-api03-x"):
        status = requests.post(route, json=MESSAGES, headers={**CLAUDE_CODE, name: value}, timeout=60).status_code
        check(status == 403 and len(received) == 1, f"the Claude plan with another {name}: {status}")
    listed = {row["id"]: row.get("mode") for row in requests.get(f"{address}/v1/models", headers=MASTER, timeout=60).json()["data"]}
    check([name for name, mode in listed.items() if mode == "claude-plan"] == ["two-plan"] and "two" in listed, f"the plan's model is in the list: {listed}")
    for headers, said in (MASTER, '{"claude-plan": {"open": null}}'), ({}, None):
        answer = requests.get(f"{address}/v1/models", headers=headers, timeout=60)
        check(answer.headers.get("krepis-plan-usage") == said, f"the list says how the plan stands to a caller with a key: {answer.status_code}")
    named = {row["id"]: (row["display_name"], row["description"]) for row in requests.get(
        f"{address}/v1/models", headers={**MASTER, "anthropic-version": "2023-06-01"}, timeout=60).json()["data"] if "description" in row}
    check(named == {"gpt": ("GPT (API)", "gpt"), "two": ("Two (API)", "two"), "two-plan": ("Two (subscription)", "two")}, f"a person can choose only a name, with its version: {named}")
    [(version, deployment)] = [(row["litellm_params"]["model"], row["model_info"]["id"]) for row in requests.get(f"{address}/v1/model/info", headers=MASTER, timeout=60).json()["data"]
                 if row["model_name"] == "two-plan"]
    check(version == "anthropic/claude-plan/two", f"it names its version: {version}")
    received.clear()
    arrived.clear()
    failing = "own"
    for body, refused in (({"model": "two-plan"}, 400), ({"model": deployment}, None), ({"model": version}, None),
                          ({"model": "own-plan", "fallbacks": ["two-plan"]}, None)):
        for path in "/v1/chat/completions", "/v1/messages":
            answer = requests.post(address + path, json={**ask, **body}, headers=MASTER, timeout=60)
            check(answer.status_code == refused if refused else not answer.ok, f"{path} with {body}: {answer.status_code}")
    check({json.loads(body)["model"] for body in received} == {"own"}, "no program but Claude Code gets an answer from the plan")
    answer = requests.post(f"{address}/v1/chat/completions", json={**ask, "model": "own-plan", "fallbacks": ["three"]}, headers=MASTER, timeout=60)
    failing = None
    check(answer.ok, f"though a fallback to another model does: {answer.status_code}")
    answer = requests.post(f"{address}/v1/chat/completions", json={**ask, "model": "own-plan"}, headers=MASTER, timeout=60)
    check(answer.ok, f"a model that only sounds like the plan is served: {answer.status_code}")
    router.terminate()
    router.wait()
    # Our key works, but isn't the one that is named for the Claude plan.
    router, address = start(root, {}, claude_plan_callers=["another"], chatgpt_plan_callers=["smoke"])
    received.clear()
    for path in "/v1/models", "/v1/model/info":
        names = {row.get("id") or row["model_name"] for row in requests.get(address + path, headers=MASTER, timeout=60).json()["data"]}
        check({"two", "own-plan"} <= names and "two-plan" not in names and "gpt-plan" in names, f"{path} hides a plan from another plan's caller: {names}")
    listed = {row["id"]: row.get("mode") for row in requests.get(f"{address}/v1/models", headers=MASTER, timeout=60).json()["data"]}
    check(listed["gpt-plan"] == "chatgpt-plan", f"a ChatGPT plan's model is there: {listed}")
    status = requests.post(f"{address}/v1/chat/completions", json={**ask, "model": "gpt-plan"}, headers=MASTER, timeout=60).status_code
    check(status == 400 and not received, f"and works only through krepis-agent: {status}")
    status = requests.get(f"{address}/v1/models/two-plan", headers=MASTER, timeout=60).status_code
    check(status == 404, f"nor can that caller ask for it by name: {status}")
    status = requests.post(f"{address}/anthropic/v1/messages", json=MESSAGES, headers=CLAUDE_CODE, timeout=60).status_code
    check(status == 403 and not received, f"nor use it: {status}")
    router.terminate()
    router.wait()
    check(SECRET not in (root / "log").read_text(), "the secret is not in the router's log")
    check(PLAN not in (root / "log").read_text(), "the Claude plan's login is not in the router's log")
