"""Run the installed router probes in a venv that holds only their extras.

An SDK missing there makes a probe fail every day and shows nowhere else: the test suite's own
environment has them all. An SDK is imported only once a model can be reached, so a stub answers
for two of them, one through each SDK. The router and the stores are a closed port, so every run
ends unmeasured (exit 2), and the libraries log those failures with text that must not get out.
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

#: One answer that both SDKs accept.
ANSWER = {"id": "x", "model": "m", "object": "chat.completion", "created": 1, "type": "message", "role": "assistant",
          "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "391"}}],
          "content": [{"type": "text", "text": "391"}], "stop_reason": "end_turn",
          "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "input_tokens": 1, "output_tokens": 1}}


class Stub(BaseHTTPRequestHandler):
    def do_GET(self):
        self.answer({})  # the proxy's health

    def do_POST(self):
        self.rfile.read(int(self.headers["content-length"]))
        self.answer(ANSWER)

    def answer(self, body):
        text = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(text)))
        self.end_headers()
        self.wfile.write(text)

    def log_message(self, *_):
        pass


server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
threading.Thread(target=server.serve_forever, daemon=True).start()
proxy = f"http://127.0.0.1:{server.server_port}"
root = Path(tempfile.mkdtemp())
row = {"status": "active", "reachable_from": ["ec2"], "model": "m", "route": "egress_proxy", "native_egress": True,
       "api_key_env": "SMOKE_KEY", "api_base": proxy, "cost_per_1m_input": 1.0, "cost_per_1m_output": 2.0}
(root / "registry.yaml").write_text(yaml.safe_dump({"schema_version": 1, "model_groups": {"low": ["one", "two"]}, "models": [
    {**row, "id": "chaos", "provider": "p1", "native_egress": False, "chaos_probe": True, "api_base": "http://127.0.0.1:1"},
    {**row, "id": "one", "provider": "p1", "upstream_host": "localhost"},
    {**row, "id": "two", "provider": "anthropic", "endpoints": {"anthropic": proxy}}]}))
(root / "settings.yaml").write_text(yaml.safe_dump({"router_probes": {
    "region": "us-east-1", "exec_context": "ec2", "registry_path": str(root / "registry.yaml"),
    "router_url": "https://localhost:1", "router_credential_secret": "SMOKE_KEY", "metrics_dsn_parameter": "/x/DSN",
    "results_bucket": "bucket-x", "funded_depth_prefix": "fd", "spend_export_prefix": "spend", "router_calls_table": "x.call",
    "state_dir": str(root),
    "request_timeout_s": 5}}))
for name in ("requests", "spend"):
    (root / name).mkdir(mode=0o755)
environment = {"PATH": os.environ["PATH"], "HOME": str(root), "SMOKE_KEY": "x", "ALPHA_ENGINE_SECRETS_SOURCE": "env",
               "AWS_ENDPOINT_URL": "https://localhost:1", "AWS_MAX_ATTEMPTS": "1", "AWS_EC2_METADATA_DISABLED": "true",
               "AWS_ACCESS_KEY_ID": "x", "AWS_SECRET_ACCESS_KEY": "x"}
for argv, code, summary in (
        (["model_probe_host", "prepare"], 0, "1 of 1 ok"),
        (["model_probe_host", "publish"], 2, "2 of 2 ok; NOT MEASURED: delivery of "),
        (["funded_depth"], 2, "0 of 1 ok; NOT MEASURED: input ("),
        (["declared_routes"], 2, "4 of 4 ok; NOT MEASURED: delivery of check"),
        (["spend_export"], 2, "0 of 1 ok; NOT MEASURED: input (RuntimeError at metrics.py")):
    done = subprocess.run([sys.executable, "-I", "-m", f"krepis.router_probes.{argv[0]}", "--config", root / "settings.yaml",
                           *argv[1:]], env=environment, capture_output=True, text=True, check=False)
    lines = done.stderr.splitlines() or [""]
    bad = [text for text in ("Traceback", "Could not connect", "ModuleNotFound") if text in done.stdout + done.stderr]
    if done.returncode != code or summary not in lines[-1] or bad:
        sys.exit(f"{' '.join(argv)} exited {done.returncode}, expected {code} and {summary!r}, with {bad}:\n{done.stdout}{done.stderr}")
    print(lines[-1])
