"""krepis.edge_secrets against a real nginx, and against a stand-in that can fail at any step."""
from __future__ import annotations

import http.client
import json
import os
import re
import shutil
import socket
import stat
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
import yaml

from krepis import edge_secrets

NGINX = shutil.which("nginx", path=f"{os.environ.get('PATH', '')}:/usr/sbin")
STORE = {"/example/alpha": "alpha.token+one/x==", "/example/beta": "beta-token_two~", "/example/up": "upstream-key"}


def serve(answer):
    """A local HTTP server; ``answer(headers)`` returns the body."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = answer(self.headers)
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    return server


@pytest.fixture
def store(monkeypatch):
    """Secrets by parameter name; a missing one raises like the SDK, with the request in its text."""
    values = dict(STORE)

    def fetch(parameter, *, region):
        if parameter not in values:
            raise LookupError("request text")
        return values[parameter]

    monkeypatch.setattr(edge_secrets, "ssm_secret", fetch)
    return values


class Edge:
    """Runs the CLI. The stand-in nginx loads the file when, and only when, its reload command copies it."""

    def __init__(self, root):
        self.root, self.directory = root, root / "secrets"
        self.live, self.confirmed = self.directory / "edge.conf", self.directory / "confirmed.conf"
        self.loaded, self.calls_file = root / "loaded", root / "calls"
        self.server = serve(lambda headers: (edge_secrets._generation(edge_secrets._read(self.loaded)) or "").encode())
        self.document = {
            "region": "example-region-1",
            "consumers": [{"name": "alpha", "parameter": "/example/alpha"},
                          {"name": "beta", "parameter": "/example/beta"}],
            "upstream_parameter": "/example/up",
            "directory": str(self.directory),
            "status_url": f"http://127.0.0.1:{self.server.server_port}/generation",
            "test_command": ["sh", "-c", f"echo test >> {self.calls_file}"],
            "reload_command": ["sh", "-c", f"echo reload >> {self.calls_file}; cp {self.live} {self.loaded}"],
            "confirm_seconds": 0.2,
        }

    def __call__(self, **changes):
        path = self.root / "config.yaml"
        path.write_text(yaml.safe_dump({**self.document, **changes}))
        self.calls_file.write_text("")
        return edge_secrets.main(["--config", str(path)])

    def calls(self):
        return self.calls_file.read_text().split()

    def settled(self):
        """The generation that disk, record and nginx agree on."""
        content = self.live.read_bytes()
        assert content == self.confirmed.read_bytes() == self.loaded.read_bytes()
        return content


@pytest.fixture
def edge(tmp_path, store, monkeypatch):
    monkeypatch.setattr(edge_secrets, "INTERVAL", 0.002)  # the stand-in has no old workers
    monkeypatch.setattr(edge_secrets, "OVERLAP_SECONDS", 0.05)
    edge = Edge(tmp_path)
    yield edge
    edge.server.shutdown()
    edge.server.server_close()


def refusal(capfd, store):
    """The one log line of a refused run, which holds no secret and no foreign text."""
    output = "".join(capfd.readouterr())
    for text in [*store.values(), *STORE.values(), "request text", "pasted-secret", "Traceback"]:
        assert not text or text not in output
    record = json.loads(output)
    assert record["outcome"] == "refused"
    return record


def test_real_nginx_admits_only_exact_tokens_and_confirms_each_change(tmp_path, store, edge, capfd, monkeypatch):
    """An edge that admits a near-miss token, leaks a consumer's token upstream or keeps serving a revoked one."""
    if NGINX is None:
        assert not os.environ.get("CI"), "CI must run this against a real nginx"
        pytest.skip("nginx is not installed")
    monkeypatch.setattr(edge_secrets, "INTERVAL", 0.05)
    monkeypatch.setattr(edge_secrets, "OVERLAP_SECONDS", 0.5)
    seen = []
    upstream = serve(lambda headers: seen.append((headers["Authorization"], headers["X-Consumer"])) or b"")
    ports = []
    for _ in range(2):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            ports.append(s.getsockname()[1])
    port, status_port = ports
    conf, broken = tmp_path / "nginx.conf", tmp_path / "broken"
    broken.write_text("")
    temp = "\n".join(f"{kind}_temp_path {tmp_path}/{kind};"
                     for kind in ("client_body", "proxy", "fastcgi", "uwsgi", "scgi"))
    conf.write_text(f"""
pid {tmp_path}/pid;
error_log {tmp_path}/error.log info;
events {{}}
http {{
  access_log off;
  {temp}
  include {edge.live};
  include {broken};
  server {{
    listen 127.0.0.1:{status_port};
    location = /generation {{ return 200 $router_generation; }}
  }}
  server {{
    listen 127.0.0.1:{port};
    location / {{
      if ($router_consumer = "") {{ return 401; }}
      proxy_set_header Authorization $router_upstream_authorization;
      proxy_set_header X-Consumer $router_consumer;
      proxy_pass http://127.0.0.1:{upstream.server_port};
    }}
  }}
}}""")
    base = [NGINX, "-p", str(tmp_path), "-c", str(conf)]
    settings = {"status_url": f"http://127.0.0.1:{status_port}/generation", "test_command": [*base, "-t"],
                "reload_command": [*base, "-s", "reload"], "confirm_seconds": 10}

    def status(authorization):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            connection.request("GET", "/", headers={"Authorization": authorization} if authorization else {})
            return connection.getresponse().status
        finally:
            connection.close()

    def always(authorization, expected):
        assert {status(authorization) for _ in range(20)} == {expected}

    assert edge(**{**settings, "reload_command": base}) == 0  # first start; it daemonises once it listens
    try:
        old = STORE["/example/alpha"]
        assert status(f"Bearer {old}") == status(f"bEARER {STORE['/example/beta']}") == 200
        assert seen == [("Bearer upstream-key", "alpha"), ("Bearer upstream-key", "beta")]
        for wrong in (None, "Bearer ", f"Bearer {old}x", f"Bearer x{old}", f"Bearer {old.upper()}",
                      f"Bearer {old.replace('.', 'X')}", old, "Bearer upstream-key"):
            assert status(wrong) == 401, wrong
        assert edge(**{**settings, "reload_command": ["false"]}) == 0, "unchanged needs no reload"

        store["/example/alpha"] = "alpha-rotated"
        assert edge(**settings) == 0
        always("Bearer alpha-rotated", 200)
        always(f"Bearer {old}", 401)
        assert edge(**{**settings, "reload_command": ["false"]}) == 0, "a run right after a reload changes nothing"

        # A first generation that nginx serves but no run recorded, then a refused run.
        edge.confirmed.unlink()
        del store["/example/beta"]
        assert edge(**settings) == 2
        subprocess.run([*base, "-t"], check=True, capture_output=True)
        store["/example/beta"] = STORE["/example/beta"]
        assert edge(**{**settings, "reload_command": ["false"]}) == 0
        assert edge.confirmed.read_bytes() == edge.live.read_bytes()

        confirmed = edge.live.read_bytes()
        store["/example/alpha"] = "alpha-third"
        # The configuration breaks after the test, so nginx rejects a reload whose command returned 0.
        breaking = ["sh", "-c", f"kill -HUP $(cat {tmp_path}/pid)"]
        testing = ["sh", "-c", f"echo 'no_such_directive;' > {broken}"]
        capfd.readouterr()
        assert edge(**{**settings, "test_command": testing, "reload_command": breaking, "confirm_seconds": 1}) == 2
        assert refusal(capfd, store)["code"] == "generation_not_served"
        assert edge(**settings) == 2
        assert refusal(capfd, store)["code"] == "nginx_test_failed"
        assert edge.live.read_bytes() == confirmed
        assert status("Bearer alpha-rotated") == 200
        assert status("Bearer alpha-third") == 401

        # The generated file included where it does not belong, twice.
        broken.write_text(f"include {edge.live};\nserver {{ include {edge.live}; }}\n")
        assert edge(**settings) == 2
        broken.write_text("")
        assert edge(**settings) == 0
        always("Bearer alpha-third", 200)
        log = (tmp_path / "error.log").read_text()
        assert "no_such_directive" in log
        assert not [value for value in [*STORE.values(), "alpha-rotated", "alpha-third"] if value in log]
    finally:
        broken.write_text("")
        subprocess.run([*base, "-s", "stop"], check=True, capture_output=True)
        upstream.shutdown()
        upstream.server_close()


@pytest.mark.parametrize("parameter, value, code", [
    ("/example/beta", None, "secret_unresolved"),
    ("/example/beta", "", "secret_not_a_token"),
    ("/example/beta", "beta\n", "secret_not_a_token"),
    ("/example/beta", 'x"; "~.*" "alpha', "secret_not_a_token"),
    ("/example/beta", "x$http_host", "secret_not_a_token"),
    ("/example/beta", "x\\", "secret_not_a_token"),
    ("/example/beta", "x" * 513, "secret_not_a_token"),
    ("/example/beta", STORE["/example/alpha"], "secret_shared"),
    ("/example/up", "", "secret_not_a_token"),
    ("/example/up", STORE["/example/alpha"], "secret_shared"),
])
def test_unusable_secret_changes_nothing(edge, store, capfd, parameter, value, code):
    """An empty, shared or quote-breaking secret opening the edge or taking every site on the host down."""
    assert edge() == 0
    before = edge.settled()
    if value is None:
        del store[parameter]
    else:
        store[parameter] = value
    capfd.readouterr()
    assert edge() == 2
    record = refusal(capfd, store)
    assert (record["code"], record["previous_served"]) == (code, True)
    assert record["consumer"] == ("beta" if parameter == "/example/beta" else "(upstream)")
    assert edge.settled() == before
    assert edge.calls() == []


@pytest.mark.parametrize("changes", [
    {"consumers": []},
    {"consumers": [{"name": "alpha", "parameter": "/example/alpha"}, {"name": "alpha", "parameter": "/example/beta"}]},
    {"consumers": [{"name": 'a" "b', "parameter": "/example/alpha"}]},
    {"consumers": [{"name": "alpha", "parameter": "pasted-secret"}]},
    {"status_url": "http://example.com:80/generation"},
    {"status_url": "http://127.0.0.1:65536/generation"},
    {"status_url": "http://127.0.0.1:0/generation"},
    {"confirm_seconds": float("inf")},
    {"confirm_seconds": float("nan")},
    {"test_command": []},
    {"unknown": 1},
])
def test_unusable_config_exits_2_before_any_write(edge, store, capfd, changes):
    """A malformed config reported as an updated edge, or a token pasted into it reaching the journal."""
    assert edge(**changes) == 2
    assert refusal(capfd, store)["code"] == "config_unusable"
    assert not edge.directory.exists()


def test_unreadable_config_exits_2(tmp_path):
    """A missing or empty config file reported as an updated edge."""
    assert edge_secrets.main(["--config", str(tmp_path / "absent.yaml")]) == 2
    (tmp_path / "empty.yaml").write_text("")
    assert edge_secrets.main(["--config", str(tmp_path / "empty.yaml")]) == 2


@pytest.mark.parametrize("changes, missing", [
    ({}, "/example/alpha"), ({"test_command": ["false"]}, None), ({"reload_command": ["false"]}, None),
])
def test_refusal_chains_no_other_exception(store, edge, changes, missing):
    """A caller's traceback or error reporter reading the SDK's or a command's error behind a refusal."""
    store.pop(missing, None)
    config = edge_secrets.Config.model_validate({**edge.document, **changes})
    with pytest.raises(edge_secrets.Refused) as caught:
        edge_secrets.apply(config, store.__getitem__)
    assert (caught.value.__cause__, caught.value.__context__) == (None, None)


def test_files_are_private_and_a_shared_directory_is_refused(edge, store, capfd):
    """Tokens that any account on the host can read."""
    assert edge() == 0
    assert stat.S_IMODE(edge.directory.stat().st_mode) == 0o700
    assert {stat.S_IMODE(p.stat().st_mode) for p in (edge.live, edge.confirmed)} == {0o600}
    edge.directory.chmod(0o755)
    capfd.readouterr()
    assert edge() == 2
    assert refusal(capfd, store)["code"] == "directory_not_private"


def test_reloads_only_when_the_store_or_the_served_generation_differs(edge, store):
    """A timer that drops streaming requests on every run, or a stale nginx reported as unchanged."""
    assert edge() == 0
    first = edge.settled()
    assert edge.calls() == ["test", "reload"]
    assert edge() == 0
    assert edge.calls() == []
    assert edge.settled() == first
    edge.loaded.write_text("")
    assert edge() == 0
    assert edge.calls() == ["test", "reload"]
    assert edge.settled() != first


@pytest.mark.parametrize("changes, code, kept", [
    ({"test_command": ["false"]}, "nginx_test_failed", False),
    ({"reload_command": ["false"]}, "nginx_reload_failed", True),
    ({"reload_command": ["true"]}, "generation_not_served", True),
])
def test_failed_activation_never_leaves_a_worse_file(edge, store, capfd, changes, code, kept):
    """A rejected or missing file at the next nginx restart, or a reload's exit 0 taken as serving."""
    def refused():
        capfd.readouterr()
        assert edge(**changes) == 2
        record = refusal(capfd, store)
        assert record["code"] == code
        return record["previous_served"]

    assert not refused()
    assert edge.live.exists() is kept, "with no predecessor, only a file that nginx rejected is removed"
    assert not edge.confirmed.exists()
    assert edge() == 0
    before = edge.settled()
    store["/example/alpha"] = "alpha-new"
    assert refused(), "nginx went on serving the confirmed generation"
    assert edge.settled() == before
    edge.confirmed.unlink()
    refused()
    assert edge.live.read_bytes() == before, "with no confirmed generation, the file found is put back"
    assert edge() == 0
    assert b"alpha\\-new" in edge.settled()


@pytest.mark.parametrize("established", [True, False])
def test_unwritable_record_is_refused_and_settled_later(edge, store, capfd, monkeypatch, established):
    """A full disk after activation deleting the file that nginx serves."""
    if established:
        assert edge() == 0
        before = edge.settled()
        store["/example/alpha"] = "alpha-new"
        capfd.readouterr()
    write = edge_secrets._write

    def full(path, content):
        if path == edge.confirmed:
            raise OSError("full")
        write(path, content)

    monkeypatch.setattr(edge_secrets, "_write", full)
    assert edge() == 2
    assert refusal(capfd, store)["code"] == "record_unwritable"
    if established:
        assert edge.settled() == before
    else:
        assert edge.live.read_bytes() == edge.loaded.read_bytes()
        assert edge() == 2
        assert edge.calls() == []
    monkeypatch.setattr(edge_secrets, "_write", write)
    assert edge() == 0
    assert edge.calls() == (["test", "reload"] if established else [])
    edge.settled()


def test_a_second_run_waits_for_the_first(edge, store):
    """A timer run and a deploy run interleaving, so that one records what the other replaced."""
    entered, release = edge.root / "entered", edge.root / "release"
    slow = ["sh", "-c", f"touch {entered}; while [ ! -e {release} ]; do sleep 0.01; done"]
    first = threading.Thread(target=edge, kwargs={"test_command": slow})
    first.start()
    while not entered.exists():
        time.sleep(0.01)
    config = edge_secrets.Config.model_validate(edge.document)
    results = []
    second = threading.Thread(target=lambda: results.append(edge_secrets.apply(config, store.__getitem__)))
    second.start()
    second.join(0.2)
    assert second.is_alive()
    release.touch()
    first.join()
    second.join()
    assert results == [False]
    edge.settled()


def killed_at(edge, point, when, **changes):
    """Run in a child that dies, with no cleanup, at its ``point``-th step. False if it finished first."""
    child = os.fork()
    if child == 0:
        try:
            left = [point]

            def dying(step):
                def call(*args, **kwargs):
                    left[0] -= 1
                    due = left[0] == 0
                    if due and when == "before":
                        os._exit(9)
                    try:
                        return step(*args, **kwargs)
                    finally:
                        if due:
                            os._exit(9)
                return call

            os.replace = dying(os.replace)
            edge_secrets._run = dying(edge_secrets._run)
            edge_secrets._settles = dying(edge_secrets._settles)
            edge(**changes)
        finally:
            os._exit(0)
    return os.WEXITSTATUS(os.waitpid(child, 0)[1]) == 9


@pytest.mark.parametrize("when", ["before", "after"])
@pytest.mark.parametrize("established, changes, steps", [
    (True, {}, 5),  # swap, test, reload, confirm, record
    (True, {"test_command": ["false"]}, 4),  # swap, test, swap back, confirm
    (True, {"reload_command": ["true"]}, 7),  # swap, test, reload, confirm, swap back, reload, confirm
    (False, {}, 5),
    (False, {"test_command": ["false"]}, 2),  # the rejected file is removed
    (False, {"reload_command": ["true"]}, 4),  # the tested file stays
])
def test_killed_run_then_refused_run_then_healthy_run(edge, store, established, changes, steps, when):
    """A run killed at any step, and refusals after it, leaving no file for nginx to start with or no way back."""
    for point in range(1, steps + 2):
        shutil.rmtree(edge.directory, ignore_errors=True)
        edge.loaded.unlink(missing_ok=True)
        store["/example/alpha"] = "alpha-old"
        before = None
        if established:
            assert edge() == 0
            before = edge.settled()
        store["/example/alpha"] = token = f"alpha-{point}"
        assert killed_at(edge, point, when, **changes) == (point <= steps)
        left = edge_secrets._read(edge.live)
        confirmed = edge_secrets._read(edge.confirmed)
        assert confirmed in (before, left)

        store["/example/alpha"] = ""
        assert edge() == 2
        assert edge_secrets._read(edge.live) == left, "a run that wrote nothing touches nothing"
        store["/example/alpha"] = "alpha-later"
        assert edge(test_command=["false"]) == 2
        assert edge_secrets._read(edge.live) == (confirmed or left)
        assert edge_secrets._read(edge.confirmed) == confirmed

        store["/example/alpha"] = token
        assert edge() == 0
        assert re.escape(token).encode() in edge.settled()
