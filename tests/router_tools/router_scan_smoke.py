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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests
import yaml
from backports import zstd

from krepis.router_host.serve import qualify, serve
from krepis.router_host.settings import Router

SECRET = "sk-ant-api03-" + "planted" * 3
MASTER = {"Authorization": "Bearer sk-smoke-master"}
#: Codex keeps its ChatGPT login in Authorization. Its address is fixed in litellm, so the start changes it.
CHATGPT = {"Authorization": "Bearer chatgpt-login", "x-litellm-api-key": "Bearer sk-smoke-master"}
START = ("import sys; import litellm.proxy.pass_through_endpoints.codex_passthrough_endpoints as codex;"
         " codex.CHATGPT_API_BASE = sys.argv.pop(1); from litellm.proxy.proxy_cli import run_server; run_server()")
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


class Provider(BaseHTTPRequestHandler):
    def do_POST(self):
        received.append(self.rfile.read(int(self.headers["content-length"])).decode())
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


def start(root, environment):
    """litellm as the unit starts it, and its address."""
    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as free:
        port = free.server_port
    router = Router.model_validate({
        "user": "x", "path": os.environ["PATH"].split(":"), "venv": "/x", "region": "us-east-1",
        "listen": {"host": "127.0.0.1", "port": port}, "secrets": {"master_key": "/x/key"}, "scan_requests": True,
        "upstreams": {LIMITED: {"address": provider, "key": "/x/limited", "budget": {"usd": 3, "per": "1d"}}},
        "inputs": {"registry": "models.yaml", "provider_rpm": "rpm.json", "proxy_settings": "settings.json"},
        "environment": {"OPENAI_API_KEY": "x", "ANTHROPIC_API_KEY": "x", **environment}})
    started = []

    def execve(program, argv, env):
        log = (root / "log").open("ab")
        started.append(subprocess.Popen([sys.executable, "-c", START, provider, *argv[1:]], env=env, stdout=log, stderr=log))
        atexit.register(started[0].kill)

    if not environment:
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
    (root / "models.yaml").write_text(yaml.safe_dump({"schema_version": 1, "model_groups": {"low": ["one"], "med": ["two", "one"]}, "models": [
        *({"id": name, "provider": "anthropic", "model": name, "status": "active", "route": "egress_proxy",
           "api_base": provider, "endpoints": {"anthropic": provider}, "upstream_host": LIMITED,
           "cost_per_1m_input": 1e6, "cost_per_1m_output": 1e6} for name in ("two", "three")),
        {"id": "one", "provider": "openai", "model": "m", "status": "active", "route": "egress_proxy", "api_base": provider,
         "cost_per_1m_input": 1.0, "cost_per_1m_output": 2.0}]}))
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
        time.sleep(1)  # litellm adds the cost up after it has answered
    received.clear()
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
    check(SECRET not in (root / "log").read_text(), "the secret is not in the router's log")
