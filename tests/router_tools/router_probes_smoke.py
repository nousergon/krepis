"""Run the installed router probes against a stub router, in a venv that holds only their extras.

An SDK missing there makes a probe fail every day and shows nowhere else: the test suite's own
environment has them all. The stores are a closed port, so every run must end unmeasured (exit 2)
for its deliveries alone, and the libraries log that failure with its text, which must not get out.
"""
import json
import os
import ssl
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
        self.answer({"data": [{"id": "routed"}]})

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


def serve(context=None):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    if context:
        server.socket = context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server.server_port


root = Path(tempfile.mkdtemp())
subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", root / "key", "-out", root / "cert",
                "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost"], check=True, capture_output=True)
tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
tls.load_cert_chain(root / "cert", root / "key")
row = {"status": "active", "reachable_from": ["ec2"], "cost_per_1m_input": 1.0, "cost_per_1m_output": 2.0}
proxy = f"http://127.0.0.1:{serve()}"
(root / "registry.yaml").write_text(yaml.safe_dump({"schema_version": 1, "model_groups": {"low": ["routed"]}, "models": [
    {**row, "id": "routed", "provider": "p1", "model": "m", "route": "direct"},
    {**row, "id": "native", "provider": "anthropic", "model": "m", "route": "egress_proxy", "native_egress": True,
     "api_key_env": "SMOKE_KEY", "api_base": proxy, "endpoints": {"anthropic": proxy}}]}))
(root / "settings.yaml").write_text(yaml.safe_dump({
    "region": "us-east-1", "exec_context": "ec2", "registry_path": str(root / "registry.yaml"),
    "router_url": f"https://localhost:{serve(tls)}", "router_credential_secret": "SMOKE_KEY", "metrics_dsn_parameter": "/x/DSN",
    "results_bucket": "bucket-x", "funded_depth_prefix": "fd", "spend_export_prefix": "spend", "state_dir": str(root),
    "request_timeout_s": 5}))
for name in ("requests", "spend"):
    (root / name).mkdir(mode=0o755)
environment = {"PATH": os.environ["PATH"], "HOME": str(root), "SMOKE_KEY": "x", "ALPHA_ENGINE_SECRETS_SOURCE": "env",
               "SSL_CERT_FILE": str(root / "cert"), "REQUESTS_CA_BUNDLE": str(root / "cert"),
               "AWS_ENDPOINT_URL": "https://localhost:1", "AWS_MAX_ATTEMPTS": "1", "AWS_EC2_METADATA_DISABLED": "true",
               "AWS_ACCESS_KEY_ID": "x", "AWS_SECRET_ACCESS_KEY": "x"}
for argv, code, summary in (
        (["model_probe_host", "prepare"], 0, "1 of 1 ok"),
        (["model_probe_host", "publish"], 2, "2 of 2 ok; NOT MEASURED: delivery of "),
        (["funded_depth"], 2, "1 of 2 ok; NOT MEASURED: delivery of "),
        (["spend_export"], 2, "0 of 1 ok; NOT MEASURED: input (RuntimeError at metrics.py")):
    done = subprocess.run([sys.executable, "-I", "-m", f"krepis.router_probes.{argv[0]}", "--config", root / "settings.yaml",
                           *argv[1:]], env=environment, capture_output=True, text=True, check=False)
    lines = done.stderr.splitlines() or [""]
    leaked = [text for text in ("Traceback", "Could not connect") if text in done.stdout + done.stderr]
    if done.returncode != code or summary not in lines[-1] or leaked:
        sys.exit(f"{' '.join(argv)} exited {done.returncode}, expected {code} and {summary!r}, leaked {leaked}:\n{done.stdout}{done.stderr}")
    print(lines[-1])
