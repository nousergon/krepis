"""krepis.edge_secrets against a real nginx and a real upstream."""
from __future__ import annotations

import http.client
import json
import os
import shutil
import socket
import stat
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import yaml

from krepis import edge_secrets

NGINX = shutil.which("nginx", path=f"{os.environ.get('PATH', '')}:/usr/sbin")
STORE = {"/example/alpha": "alpha.token+one/x==", "/example/beta": "beta-token_two~", "/example/up": "upstream-key"}


@pytest.fixture
def store(monkeypatch):
    """Secrets by parameter name; a missing one raises like the SDK, with the request in its text."""
    values = dict(STORE)

    def fetch(parameter, *, region):
        if parameter not in values:
            raise LookupError(f"request text {parameter}")
        return values[parameter]

    monkeypatch.setattr(edge_secrets, "ssm_secret", fetch)
    return values


@pytest.fixture
def edge(tmp_path, store):
    """A config whose test and reload commands record that they ran. ``edge(**changes)`` runs the CLI."""
    calls = tmp_path / "calls"
    document = {
        "region": "example-region-1",
        "consumers": [{"name": "alpha", "parameter": "/example/alpha"}, {"name": "beta", "parameter": "/example/beta"}],
        "upstream_parameter": "/example/up",
        "map_path": str(tmp_path / "secrets" / "consumers.map"),
        "upstream_path": str(tmp_path / "secrets" / "upstream.conf"),
        "test_command": ["sh", "-c", f"echo test >> {calls}"],
        "reload_command": ["sh", "-c", f"echo reload >> {calls}"],
    }

    def run(**changes):
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump({**document, **changes}))
        calls.write_text("")
        return edge_secrets.main(["--config", str(path)])

    run.document = document
    run.calls = lambda: calls.read_text().split()
    run.files = lambda: {p.name: p.read_bytes() for p in (tmp_path / "secrets").glob("*") if p.suffix != ".pending"}
    return run


def test_real_nginx_admits_only_exact_tokens_and_stops_serving_a_rotated_one(tmp_path, store, edge):
    """An edge that admits a near-miss token, leaks a consumer's token upstream or keeps serving a revoked one."""
    if NGINX is None:
        assert not os.environ.get("CI"), "CI must run this against a real nginx"
        pytest.skip("nginx is not installed")
    seen = []

    class Upstream(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.headers["Authorization"], self.headers["X-Consumer"]))
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    upstream = HTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    conf = tmp_path / "nginx.conf"
    temp = "\n".join(f"{kind}_temp_path {tmp_path}/{kind};"
                     for kind in ("client_body", "proxy", "fastcgi", "uwsgi", "scgi"))
    conf.write_text(f"""
pid {tmp_path}/pid;
error_log {tmp_path}/error.log;
events {{}}
http {{
  access_log off;
  {temp}
  include {edge.document["map_path"]};
  server {{
    listen 127.0.0.1:{port};
    location / {{
      if ($router_consumer = "") {{ return 401; }}
      include {edge.document["upstream_path"]};
      proxy_set_header X-Consumer $router_consumer;
      proxy_pass http://127.0.0.1:{upstream.server_port};
    }}
  }}
}}""")
    base = [NGINX, "-p", str(tmp_path), "-c", str(conf)]

    def status(authorization):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            connection.request("GET", "/", headers={"Authorization": authorization} if authorization else {})
            return connection.getresponse().status
        finally:
            connection.close()

    assert edge(test_command=[*base, "-t"]) == 0
    subprocess.run(base, check=True, capture_output=True)  # daemonises once it listens
    try:
        old = STORE["/example/alpha"]
        assert status(f"Bearer {old}") == status(f"Bearer {STORE['/example/beta']}") == 200
        assert seen == [("Bearer upstream-key", "alpha"), ("Bearer upstream-key", "beta")]
        for wrong in (None, "Bearer ", f"Bearer {old}x", f"Bearer x{old}", f"Bearer {old.upper()}",
                      f"Bearer {old.replace('.', 'X')}", old, "Bearer upstream-key"):
            assert status(wrong) == 401, wrong
        store["/example/alpha"] = "alpha-rotated"
        assert edge(test_command=[*base, "-t"], reload_command=[*base, "-s", "reload"]) == 0
        deadline = time.monotonic() + 10
        while status("Bearer alpha-rotated") != 200 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert status("Bearer alpha-rotated") == 200
        # Old workers close their listening socket shortly after the new ones start.
        while status(f"Bearer {old}") != 401 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert status(f"Bearer {old}") == 401
    finally:
        subprocess.run([*base, "-s", "stop"], check=True, capture_output=True)
        upstream.shutdown()


@pytest.mark.parametrize("parameter, value", [
    ("/example/beta", None),
    ("/example/beta", ""),
    ("/example/beta", "beta\n"),
    ("/example/beta", 'x"; "~.*" "alpha'),
    ("/example/beta", "x$http_host"),
    ("/example/beta", "x\\"),
    ("/example/beta", STORE["/example/alpha"]),
    ("/example/up", ""),
    ("/example/up", STORE["/example/alpha"]),
])
def test_unusable_secret_changes_nothing_and_is_not_printed(edge, store, capfd, parameter, value):
    """An empty, shared or quote-breaking secret opening the edge or taking every site on the host down."""
    assert edge() == 0
    before = edge.files()
    if value is None:
        del store[parameter]
    else:
        store[parameter] = value
    capfd.readouterr()
    assert edge() == 2
    output = "".join(capfd.readouterr())
    assert json.loads(output)["outcome"] == "refused"
    assert not [v for v in [*store.values(), "request text"] if v and v in output]
    assert edge.files() == before
    assert edge.calls() == []


@pytest.mark.parametrize("changes", [
    {"consumers": []},
    {"consumers": [{"name": "alpha", "parameter": "/example/alpha"}, {"name": "alpha", "parameter": "/example/beta"}]},
    {"consumers": [{"name": 'a" "b', "parameter": "/example/alpha"}]},
    {"consumers": [{"name": "alpha", "parameter": "pasted-secret"}]},
    {"upstream_path": None},
    {"test_command": []},
    {"unknown": 1},
])
def test_unusable_config_exits_2_before_any_write(edge, capfd, changes):
    """A malformed config reported as an updated edge, or a token pasted into it reaching the journal."""
    assert edge(**changes) == 2
    assert "pasted-secret" not in "".join(capfd.readouterr())
    assert edge.files() == {}


def test_unreadable_config_exits_2(tmp_path):
    """A missing or empty config file reported as an updated edge."""
    assert edge_secrets.main(["--config", str(tmp_path / "absent.yaml")]) == 2
    (tmp_path / "empty.yaml").write_text("")
    assert edge_secrets.main(["--config", str(tmp_path / "empty.yaml")]) == 2


def test_nginx_is_reloaded_only_for_a_change_and_files_stay_private(edge, tmp_path):
    """A timer that drops streaming requests on every run, or a file any local account can read."""
    assert edge() == 0
    assert edge.calls() == ["test", "reload"]
    assert edge() == 0
    assert edge.calls() == []
    target = Path(edge.document["map_path"])
    target.chmod(0o644)
    assert edge() == 0
    modes = {stat.S_IMODE(p.stat().st_mode) for p in target.parent.iterdir()}
    assert (len(list(target.parent.iterdir())), modes) == (2, {0o600})


def test_failed_nginx_test_restores_files_and_hides_its_text(edge, store, capfd):
    """A rejected configuration left on disk, so the next nginx restart fails; or its error quoting a token."""
    failing = ["sh", "-c", "echo 'nginx: [emerg] bad \"alpha-new\" in /example/site.conf:7' >&2; exit 1"]
    assert edge(test_command=failing) == 2
    assert edge.files() == {}
    assert edge() == 0
    before = edge.files()
    store["/example/alpha"] = "alpha-new"
    capfd.readouterr()
    assert edge(test_command=failing) == 2
    output = "".join(capfd.readouterr())
    assert "alpha-new" not in output
    assert "/example/site.conf:7" in output
    assert edge.files() == before
    assert edge.calls() == []


def test_failed_reload_is_retried_though_the_files_already_match(edge):
    """New files on disk that nginx never loaded, reported as unchanged for ever after."""
    assert edge(reload_command=["false"]) == 2
    assert edge() == 0
    assert edge.calls() == ["test", "reload"]
    assert edge() == 0
    assert edge.calls() == []
