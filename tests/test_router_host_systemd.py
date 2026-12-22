"""The rendered router unit under a real systemd, with a stub litellm and a stub parameter store.

Runs where systemd and passwordless sudo exist, which every GitHub-hosted Linux runner has.
"""

from __future__ import annotations

import getpass
import json
import os
import re
import site
import socket
import subprocess
import sys
import threading
import time
import venv
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from .test_router_host import document, main, release

# On one Python only: it tests the unit and the steps' commands, and takes most of a minute.
pytestmark = pytest.mark.skipif(not os.environ.get("GITHUB_ACTIONS") or sys.version_info[:2] != (3, 12),
                                reason="needs a disposable host with systemd")

UNIT = "litellm-proxy.service"
SECRET = "sk-stub-master-value"
LITELLM = f"""#!{{python}}
import os, signal, socket, sys, time
assert os.environ["LITELLM_MASTER_KEY"] == "{SECRET}"
assert open(sys.argv[2]).read()
def stop(*_):
    time.sleep(0.5)
    open("{{drained}}", "a").write("drained\\n")
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
time.sleep(1)
with socket.create_server(("127.0.0.1", int(sys.argv[4]))):
    while True:
        time.sleep(0.1)
"""


class Store(ThreadingHTTPServer):
    up: bool = True
    calls: int = 0
    router_port: int = 0


class Parameters(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        store = self.server
        assert isinstance(store, Store)
        store.calls += 1
        self.rfile.read(int(self.headers["Content-Length"]))
        body = {"Parameter": {"Name": "x", "Value": SECRET}} if store.up else {"__type": "AccessDeniedException"}
        data = json.dumps(body).encode()
        self.send_response(200 if store.up else 400)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:
        pass


def systemctl(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["sudo", "systemctl", *args], capture_output=True, text=True, timeout=90, check=False)


def journal() -> str:
    return subprocess.run(["sudo", "journalctl", "-o", "cat", "-u", UNIT],
                          capture_output=True, text=True, check=True).stdout


def show(name: str) -> str:
    return systemctl("show", "--value", "-p", name, UNIT).stdout.strip()


def listening(port: int) -> bool:
    with socket.socket() as probe:
        return probe.connect_ex(("127.0.0.1", port)) == 0


def wait_until_active(seconds: float = 40) -> None:
    deadline = time.monotonic() + seconds
    while show("ActiveState") != "active":
        assert time.monotonic() < deadline, show("ActiveState")
        time.sleep(0.5)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Store]:
    """Installs the unit, unchanged, beside a drop-in that points the AWS SDK at the stub store."""
    environment = tmp_path / "venv"
    venv.create(environment, symlinks=True)
    packages = next((environment / "lib").glob("python*")) / "site-packages"
    lines = [f"import site; site.addsitedir({folder!r})" for folder in site.getsitepackages()]
    (packages / "host.pth").write_text("\n".join(lines) + "\n")
    litellm = environment / "bin" / "litellm"
    litellm.write_text(LITELLM.format(python=environment / "bin" / "python", drained=tmp_path / "drained"))
    litellm.chmod(0o755)
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    doc = document()
    router, systemd = doc["router"], doc["systemd"]
    assert isinstance(router, dict) and isinstance(systemd, dict)
    router.update(user=getpass.getuser(), venv=str(environment), listen={"host": "127.0.0.1", "port": port})
    systemd.update(config_path=str(tmp_path / "config" / "config.yaml"), restart_s=1)
    aws = tmp_path / "aws"
    aws.write_text(f'#!/bin/sh\necho "$@" >> {tmp_path / "metrics"}\nexit 1\n')  # a refused metric changes nothing
    aws.chmod(0o755)
    systemd["restart_metric"].update(aws=str(aws))
    config = release(tmp_path, doc)
    assert main(["deploy", "--config", str(config), "--render", str(tmp_path / "units")]) == 0

    server = Store(("127.0.0.1", 0), Parameters)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    drop_in = tmp_path / "stub.conf"
    drop_in.write_text("[Service]\nEnvironment=AWS_ENDPOINT_URL_SSM=http://127.0.0.1:"
                       f"{server.server_port} AWS_ACCESS_KEY_ID=x AWS_SECRET_ACCESS_KEY=x AWS_MAX_ATTEMPTS=1\n")
    root = Path("/run/systemd/system")
    subprocess.run(["sudo", "install", "-D", "-m644", str(tmp_path / "units" / UNIT), str(root / UNIT)], check=True)
    subprocess.run(["sudo", "install", "-D", "-m644", str(drop_in), str(root / f"{UNIT}.d" / "stub.conf")], check=True)
    assert systemctl("daemon-reload").returncode == 0
    server.router_port = port
    yield server
    systemctl("stop", UNIT)
    subprocess.run(["sudo", "rm", "-rf", str(root / UNIT), str(root / f"{UNIT}.d")], check=True)
    systemctl("daemon-reload")
    server.shutdown()


def test_the_unit_starts_restarts_recovers_and_stops_cleanly(store: Store, tmp_path: Path) -> None:
    port = store.router_port
    started = systemctl("start", UNIT)
    assert started.returncode == 0, journal()
    assert listening(port)  # start returned only once litellm listened

    # Two restarts at once end as one new, listening proxy.
    first = show("MainPID")
    with ThreadPoolExecutor() as pool:
        _ = list(pool.map(lambda _: systemctl("restart", UNIT), range(2)))
    assert show("ActiveState") == "active" and listening(port) and show("MainPID") != first
    assert "drained" in (tmp_path / "drained").read_text()  # litellm was asked to stop, not killed

    # A failed start is reported to whoever asked for it, and nothing keeps running.
    store.up = False
    assert systemctl("restart", UNIT).returncode != 0
    assert not listening(port)
    # It retries for longer than systemd's default limit of five starts, then recovers with nobody acting.
    calls, deadline = store.calls, time.monotonic() + 60
    while store.calls < calls + 7:
        assert time.monotonic() < deadline, store.calls
        time.sleep(0.5)
    store.up = True
    wait_until_active()
    assert listening(port)

    # A crash is restarted.
    crashed = show("MainPID")
    subprocess.run(["sudo", "kill", "-9", crashed], check=True)
    time.sleep(0.5)
    wait_until_active()
    assert show("MainPID") != crashed

    assert systemctl("stop", UNIT).returncode == 0
    assert (show("ActiveState"), show("Result")) == ("inactive", "success")
    assert not listening(port) and not Path("/run/litellm-proxy").exists()
    # Sent after a clean stop, failed starts and a crash, with the configured dimensions alone.
    sent = (tmp_path / "metrics").read_text().splitlines()
    assert len(sent) >= 5 and all(re.search(r" --dimensions Host=example --region ", line) for line in sent)
    logged = journal()
    assert '"outcome": "failed", "reason": "AccessDeniedException at' in logged and SECRET not in logged
