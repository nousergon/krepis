"""krepis.edge_secrets against a real nginx, and against a model of one that can fail at any step."""
from __future__ import annotations

import http.client
import json
import logging
import os
import shutil
import socket
import stat
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest
import yaml

from krepis import edge_secrets

NGINX = shutil.which("nginx", path=f"{os.environ.get('PATH', '')}:/usr/sbin")
STORE = {"/example/alpha": "alpha.token+one/x==", "/example/beta": "beta-token_two~", "/example/up": "upstream-key"}


def serve(answer, status=200):
    """A local HTTP server; ``answer(headers)`` returns the body."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = answer(self.headers)
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    return server


@pytest.fixture(autouse=True)
def root_logger():
    """main() replaces the root logger's handlers and level; put them back."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers[:], root.level = handlers, level


@pytest.fixture
def store(monkeypatch):
    """Secrets by parameter name; a missing one raises like the SDK, with the request in its text."""
    values = dict(STORE)

    def fetch(parameter, *, region):
        if parameter not in values:
            try:
                raise LookupError("request text")
            except LookupError:
                logging.getLogger("sdk").exception("request text")
                raise
        return values[parameter]

    monkeypatch.setattr(edge_secrets, "ssm_secret", fetch)
    return values


class Edge:
    """Runs the CLI against a modelled nginx.

    ``reload`` loads edge.conf and ``ignored`` returns 0 without loading it. ``dark`` loads it, but
    nginx reports nothing until the next reload; ``dark-once`` ignores that next one. ``test`` fails
    if a documented site finds no $router_generation, ``picky`` also for any candidate, and
    ``false`` always fails.
    A reload loads the site file too, if there is one.
    """

    def __init__(self, root):
        self.root, self.directory = root, root / "secrets"
        self.live, self.journal = self.directory / "edge.conf", self.directory / "previous.conf"
        self.site, self.loaded_site = root / "site.conf", root / "loaded_site"
        self.loaded, self.calls, self.now, self.request_seconds = root / "loaded", [], 0.0, 0.0
        self.documented, self.dark = True, False
        self.path = root / "config.yaml"
        self.document = {
            "region": "example-region-1",
            "consumers": [{"name": "alpha", "parameter": "/example/alpha"},
                          {"name": "beta", "parameter": "/example/beta"}],
            "upstream_parameter": "/example/up",
            "directory": str(self.directory),
            "status_url": "http://127.0.0.1:1/generation",
            "test_command": ["test"],
            "reload_command": ["reload"],
            "confirm_seconds": 1,
        }

    def __call__(self, **changes):
        self.configure(**changes)
        self.calls.clear()
        return edge_secrets.main(["--config", str(self.path)])

    def configure(self, **changes):
        self.path.write_text(yaml.safe_dump({"edge_secrets": {**self.document, **changes}}))

    def run(self, command):
        self.calls.append(command[0])
        content = edge_secrets._read(self.live)
        again = self.calls.count(command[0]) > 1
        self.dark = command[0].startswith("dark") and not again
        if command[0] in ("reload", "dark") or self.dark:
            if self.site.exists():
                self.loaded_site.write_bytes(self.site.read_bytes())
            if content is not None:
                self.loaded.write_bytes(content)
            elif self.loaded.exists():
                os.remove(self.loaded)  # os.unlink is where Fault counts steps
        if command[0] in ("test", "picky") and self.documented and not edge_secrets._generation(content):
            return False
        return command[0] != "false" and not (command[0] == "picky" and b"fresh" in (content or b""))

    def served(self, config, timeout):
        self.timeout = timeout
        self.now += self.request_seconds
        return None if self.dark else edge_secrets._generation(edge_secrets._read(self.loaded))

    def sleep(self, seconds):
        self.now += seconds

    def settled(self):
        """The generation that disk and nginx agree on, with no change under way."""
        content = self.live.read_bytes()
        assert content == self.loaded.read_bytes()
        assert not self.journal.exists()
        return content


@pytest.fixture
def edge(tmp_path, store, monkeypatch):
    edge = Edge(tmp_path)
    monkeypatch.setattr(edge_secrets, "_run", edge.run)
    monkeypatch.setattr(edge_secrets, "_served", edge.served)
    monkeypatch.setattr(edge_secrets, "time", SimpleNamespace(monotonic=lambda: edge.now, sleep=edge.sleep))
    return edge


@pytest.fixture
def refused_path(monkeypatch, store):
    requests, responses = [], []

    class Connection:
        def __init__(self, host, port, *, timeout):
            self.address = host, port, timeout

        def request(self, method, path, *, headers):
            requests.append((self.address, method, path, headers))

        def getresponse(self):
            status = responses.pop(0)
            if status is None:
                raise TimeoutError(store["/example/alpha"])
            return SimpleNamespace(status=status)

        def close(self):
            pass

    monkeypatch.setattr(edge_secrets.http.client, "HTTPSConnection", Connection)
    return "https://edge.invalid/admin", requests, responses


@pytest.mark.parametrize("status", [200, 302, 404, 500])
def test_an_admin_path_that_answers_a_consumer_fails_the_run(edge, refused_path, capfd, status):
    url, requests, responses = refused_path
    responses.append(status)
    assert edge(refused_url=url) == 2
    assert len(requests) == 1
    assert edge.settled()
    assert {"step": "refused_path", "status": status, "consumer": "alpha"}.items() <= _path_record(capfd).items()


def _path_record(capfd):
    return next(record for line in capfd.readouterr().err.splitlines()
                if (record := json.loads(line)).get("step") == "refused_path")


def test_an_edge_that_does_not_answer_on_the_refused_path_fails_the_run(edge, refused_path, capfd):
    url, requests, responses = refused_path
    responses.append(None)
    assert edge(refused_url=url) == 2
    assert len(requests) == 1 and _path_record(capfd)["status"] is None


def test_the_token_never_reaches_the_log_of_the_refused_path(edge, refused_path, store, capfd):
    url, requests, responses = refused_path
    edge.configure(refused_url=url)
    assert edge_secrets.main(["--config", str(edge.path), "--check"]) == 0
    assert not requests
    responses.extend([403, 401])
    assert edge(refused_url=url) == 0
    assert edge(refused_url=url) == 0 and not edge.calls  # probe even when reload was unnecessary
    assert requests == [(("edge.invalid", None, 10), "GET", "/admin",
                         {"Authorization": "Bearer " + store["/example/alpha"]})] * 2
    output = capfd.readouterr()
    assert all(token not in output.out + output.err for token in store.values())
    records = [json.loads(line) for line in output.err.splitlines()]
    assert [record["status"] for record in records if record.get("step") == "refused_path"] == [403, 401]


def refusal(capfd, store):
    """The last log line of a refused run. The whole output holds no secret and no foreign text."""
    output = "".join(capfd.readouterr())
    for text in [*store.values(), *STORE.values(), "request text", "pasted-secret", "Traceback"]:
        assert not text or text not in output
    record = json.loads(output.splitlines()[-1])
    assert record["outcome"] == "refused"
    return record


def test_real_nginx_admits_only_exact_tokens_and_confirms_each_change(tmp_path, store, capfd):
    """An edge that admits a near-miss token, leaks a consumer's token upstream or keeps serving a revoked one."""
    if NGINX is None:
        assert not os.environ.get("CI"), "CI must run this against a real nginx"
        pytest.skip("nginx is not installed")
    edge = Edge(tmp_path)
    seen = []
    upstream = serve(lambda headers: seen.append((headers["Authorization"], headers["X-Consumer"])) or b"")
    ports = []
    for _ in range(3):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            ports.append(s.getsockname()[1])
    port, status_port, site_port = ports
    conf, broken = tmp_path / "nginx.conf", tmp_path / "broken"
    broken.write_text("")
    edge.site.write_text("")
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
  include {edge.site};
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
                "reload_command": [*base, "-s", "reload"], "confirm_seconds": 10, "site_files": [str(edge.site)]}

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

        # A first generation that nginx serves but no run committed, then a refused run.
        edge.journal.write_bytes(edge_secrets.ABSENT)
        del store["/example/beta"]
        assert edge(**settings) == 2
        subprocess.run([*base, "-t"], check=True, capture_output=True)
        store["/example/beta"] = STORE["/example/beta"]
        assert edge(**{**settings, "reload_command": ["false"]}) == 0
        assert not edge.journal.exists()

        confirmed = edge.live.read_bytes()
        assert not edge.journal.exists()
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

        # A release with a new site file, then one whose site nginx refuses, then the release before it again.
        def says():
            connection = http.client.HTTPConnection("127.0.0.1", site_port, timeout=5)
            connection.request("GET", "/")
            return connection.getresponse().read()

        good = f"server {{ listen 127.0.0.1:{site_port}; location / {{ return 200 one; }} }}\n"
        edge.site.write_text(good)
        assert edge(**settings) == 0 and says() == b"one"
        assert edge(**{**settings, "reload_command": ["false"]}) == 0, "an unchanged site needs no reload"
        edge.site.write_text("no_such_directive;")
        capfd.readouterr()
        assert edge(**settings) == 2
        record = refusal(capfd, store)
        assert (record["code"], record["rollback"]) == ("nginx_test_failed", "site_test_failed")
        assert says() == b"one" and status("Bearer alpha-third") == 200
        edge.site.write_text(good)
        assert edge(**settings) == 0 and says() == b"one" and not edge.journal.exists()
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
    ("/example/beta", " \n", "secret_not_a_token"),
    ("/example/beta", "be\nta", "secret_not_a_token"),
    ("/example/beta", 'x"; "~.*" "alpha', "secret_not_a_token"),
    ("/example/beta", "x$http_host", "secret_not_a_token"),
    ("/example/beta", "x\\", "secret_not_a_token"),
    ("/example/beta", "x" * 513, "secret_not_a_token"),
    ("/example/beta", STORE["/example/alpha"], "secret_shared"),
    ("/example/beta", STORE["/example/alpha"] + "\n", "secret_shared"),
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
    assert (record["code"], record["rollback"]) == (code, "served")
    assert record["consumer"] == ("beta" if parameter == "/example/beta" else "(upstream)")
    assert edge.settled() == before
    assert edge.calls == []


@pytest.mark.parametrize("flags", [[], ["--check"]])
def test_every_unusable_secret_is_named_in_one_run(edge, store, capfd, flags):
    """A switch that stops at one bad token, is repaired, and stops at the next one."""
    store.update({"/example/alpha": "", "/example/up": "no token"})
    edge.configure()
    assert edge_secrets.main(["--config", str(edge.path), *flags]) == 2
    record = refusal(capfd, store)
    assert (record["consumer"], record["code"]) == ("alpha", "secret_not_a_token")
    assert record["also_refused"] == ["(upstream): secret_not_a_token"]
    assert os.listdir(edge.root) == ["config.yaml"]


def test_a_check_changes_nothing(edge, store, capfd):
    """A release check that opens or reloads the live edge before the release is active."""
    edge.configure()
    assert edge_secrets.main(["--config", str(edge.path), "--check"]) == 0
    assert json.loads(capfd.readouterr().err)["outcome"] == "usable"
    assert os.listdir(edge.root) == ["config.yaml"]
    assert edge.calls == []


def test_space_around_a_stored_token_is_not_part_of_it(edge, store):
    """One token that was stored with a line end keeping the whole edge from starting."""
    assert edge() == 0
    before = edge.settled()
    store.update({name: f" {value}\r\n" for name, value in STORE.items()})
    assert edge() == 0
    assert edge.settled() == before


@pytest.mark.parametrize("changes", [
    {"consumers": []},
    {"consumers": [{"name": "alpha", "parameter": "/example/alpha"}, {"name": "alpha", "parameter": "/example/beta"}]},
    {"consumers": [{"name": 'a" "b', "parameter": "/example/alpha"}]},
    {"consumers": [{"name": "alpha", "parameter": "pasted-secret"}]},
    {"status_url": "http://example.com:80/generation"},
    {"status_url": "http://127.0.0.1:65536/generation"},
    {"status_url": "http://127.0.0.1:0/generation"},
    {"confirm_seconds": float("inf")},
    {"confirm_seconds": 0.1},
    {"confirm_seconds": float("nan")},
    {"test_command": []},
    {"unknown": 1},
])
def test_unusable_config_exits_2_before_any_write(edge, store, capfd, changes):
    """A malformed config reported as an updated edge, or a token pasted into it reaching the journal."""
    assert edge(**changes) == 2
    assert refusal(capfd, store)["code"] == "config_unusable"
    assert os.listdir(edge.root) == ["config.yaml"]


@pytest.mark.parametrize("again", ["  upstream_parameter: /example/beta\n", "  - {name: gamma, name: delta, parameter: /example/up}\n"])
def test_a_config_that_gives_a_setting_twice_is_refused(edge, store, capfd, again):
    """The other of two credentials served, with exit 0 on every run."""
    edge.configure()
    text = edge.path.read_text()
    edge.path.write_text(text + again if "- " not in again else text.replace("consumers:\n", "consumers:\n" + again))
    assert edge_secrets.main(["--config", str(edge.path)]) == 2
    assert refusal(capfd, store)["code"] == "config_unusable"
    assert os.listdir(edge.root) == ["config.yaml"]


def test_a_refused_argument_is_not_repeated(capfd):
    """A token typed into the command, kept by the journal of the unit."""
    with pytest.raises(SystemExit) as ended:
        edge_secrets.main(["--config", "x", "pasted-secret"])
    assert ended.value.code == 2
    assert "pasted-secret" not in "".join(capfd.readouterr())


@pytest.mark.parametrize("value", ["", None])
def test_unusable_secret_leaves_no_trace_on_a_first_run(edge, store, value):
    """A half-made directory that later looks like an installed edge."""
    store["/example/alpha"] = value
    if value is None:
        del store["/example/alpha"]
    assert edge() == 2
    assert os.listdir(edge.root) == ["config.yaml"]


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
    edge.configure(**changes)
    with pytest.raises(edge_secrets.Refused) as caught:
        edge_secrets.apply(edge.path)
    assert (caught.value.__cause__, caught.value.__context__) == (None, None)


def test_files_are_private_and_a_shared_directory_is_refused(edge, store, capfd):
    """Tokens that any account on the host can read."""
    assert edge() == 0
    assert stat.S_IMODE(edge.directory.stat().st_mode) == 0o700
    assert {p.name: stat.S_IMODE(p.stat().st_mode) for p in edge.directory.iterdir()} == {"edge.conf": 0o600}
    edge.directory.chmod(0o755)
    capfd.readouterr()
    assert edge() == 2
    record = refusal(capfd, store)
    assert (record["code"], record["rollback"]) == ("directory_not_private", "not_run")


def test_reloads_only_when_the_store_or_the_served_generation_differs(edge, store):
    """A timer that drops streaming requests on every run, or a stale nginx reported as unchanged."""
    assert edge() == 0
    first = edge.settled()
    assert edge.calls == ["test", "reload"]
    assert edge() == 0
    assert edge.calls == []
    assert edge.settled() == first
    edge.loaded.write_text("")
    assert edge() == 0
    assert edge.calls == ["test", "reload"]
    assert edge.settled() != first


def test_a_stale_nginx_is_reported_when_a_bad_secret_stops_the_run(edge, store, capfd):
    """A refusal that says nothing is wrong with the served file while nginx serves another."""
    begin(edge, store, "confirmed")
    edge.loaded.write_text("")
    store["/example/alpha"] = ""
    capfd.readouterr()
    assert edge() == 2
    assert refusal(capfd, store)["rollback"] == "unconfirmed"


@pytest.mark.parametrize("status, body, expected", [
    (200, b"0123456789abcdef", "0123456789abcdef"), (404, b"0123456789abcdef", None), (200, b"", None),
    (200, b"<html>", None), (200, b"\xff" * 16, None), (200, b"0123456789abcdef" * 9, None), (None, b"", None),
])
def test_only_a_well_formed_answer_names_a_generation(tmp_path, status, body, expected):
    """An error page, another service on the port or a refused connection taken as a generation."""
    server = serve(lambda headers: body, status or 200)
    config = edge_secrets.Config.model_validate(
        {**Edge(tmp_path).document, "status_url": f"http://127.0.0.1:{server.server_port}/generation"})
    if status is None:
        server.shutdown()
        server.server_close()
    assert edge_secrets._served(config, 2) == expected
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("window", [0.01, 1])
def test_confirmation_never_outlasts_its_window(edge, store, window):
    """A slow nginx confirmed after the deadline that the unit's own timeout was sized from."""
    assert edge() == 0
    config = edge_secrets.Config.model_validate(edge.document)
    generation = edge_secrets._generation(edge.settled())
    for request_seconds in (0.0, 0.05, 0.15, 0.18, 0.2, 5.0):  # 0.18: the last answer is late
        edge.request_seconds, start = request_seconds, edge.now
        confirmed = edge_secrets._settles(config, generation, window)
        assert confirmed is (window == 1 and request_seconds <= 0.15)
        assert not confirmed or edge.now - start < window
        assert 0 < edge.timeout <= window + 1e-9


@pytest.mark.parametrize("start, documented, changes, code, rollback", [
    ("confirmed", True, {"test_command": ["picky"]}, "nginx_test_failed", "restored"),
    ("confirmed", True, {"test_command": ["false"]}, "nginx_test_failed", "site_test_failed"),
    ("confirmed", True, {"reload_command": ["false"]}, "nginx_reload_failed", "unconfirmed"),
    ("confirmed", True, {"reload_command": ["ignored"]}, "generation_not_served", "restored"),
    ("foreign", True, {"test_command": ["picky"]}, "nginx_test_failed", "site_test_failed"),
    ("foreign", True, {"reload_command": ["ignored"]}, "generation_not_served", "candidate_kept"),
    ("foreign", False, {"test_command": ["picky"]}, "nginx_test_failed", "unconfirmed"),
    ("foreign", False, {"reload_command": ["ignored"]}, "generation_not_served", "unconfirmed"),
    ("absent", True, {"test_command": ["picky"]}, "nginx_test_failed", "site_test_failed"),
    ("absent", True, {"reload_command": ["ignored"]}, "generation_not_served", "candidate_kept"),
    ("absent", False, {"test_command": ["picky"]}, "nginx_test_failed", "unconfirmed"),
    ("absent", False, {"reload_command": ["ignored"]}, "generation_not_served", "unconfirmed"),
])
def test_refused_activation_reports_how_it_was_undone(edge, store, capfd, start, documented, changes, code, rollback):
    """A fault elsewhere in the site read as a bad secret, or a rollback claimed that nginx never loaded."""
    original = begin(edge, store, start, documented)
    capfd.readouterr()
    assert edge(**changes) == 2
    record = refusal(capfd, store)
    assert (record["code"], record["rollback"]) == (code, rollback)
    left = edge_secrets._read(edge.live)
    assert left == original or rollback == "candidate_kept" and b"fresh" in left
    assert edge.journal.exists() is not rollback.startswith("restored")
    if rollback.startswith("restored") or not documented:
        assert edge.calls[-1] == changes.get("reload_command", ["reload"])[0]
        assert edge_secrets._read(edge.loaded) == original
    assert edge() == 0
    assert b"fresh" in edge.settled()


@pytest.mark.parametrize("reload, rolled_back", [("dark", True), ("dark-once", False)])
@pytest.mark.parametrize("start", ["confirmed", "foreign", "absent"])
def test_rollback_reloads_nginx_that_loaded_the_candidate(edge, store, capfd, start, reload, rolled_back):
    """A rollback on disk only, while nginx goes on with a candidate that was never confirmed."""
    original = begin(edge, store, start, documented=False)
    capfd.readouterr()
    assert edge(reload_command=[reload]) == 2
    confirmed = rolled_back and start == "confirmed"
    assert refusal(capfd, store)["rollback"] == ("restored" if confirmed else "unconfirmed")
    assert edge_secrets._read(edge.live) == original
    assert (edge_secrets._read(edge.loaded) == original) is rolled_back
    assert edge.journal.exists() is not confirmed


@pytest.mark.parametrize("start", ["confirmed", "foreign", "absent"])
def test_a_status_page_that_does_not_answer_never_ends_a_rollback(edge, store, capfd, start):
    """The way back deleted while nginx, unseen, still serves the candidate."""
    original = begin(edge, store, start, documented=False)
    with pytest.MonkeyPatch.context() as patch:  # the run ends as soon as nginx has loaded the candidate
        patch.setattr(edge_secrets, "_settles", lambda *_: edge.calls.count("reload") and sys.exit(9))
        with pytest.raises(SystemExit):
            edge()
    assert b"fresh" in edge.loaded.read_bytes() and edge.journal.exists()
    store["/example/alpha"] = ""
    for _ in range(2):
        capfd.readouterr()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(edge_secrets, "_served", lambda config, timeout: None)
            assert edge(reload_command=["ignored"]) == 2
        assert refusal(capfd, store)["rollback"] == "unconfirmed"
        assert edge_secrets._read(edge.live) == original
        assert edge.journal.read_bytes() == (edge_secrets.ABSENT if original is None else original)
    store["/example/alpha"] = "fresh-2"
    assert edge() == 0
    assert b"fresh\\-2" in edge.settled()


@pytest.mark.parametrize("start", ["confirmed", "foreign", "absent"])
def test_a_file_that_a_person_put_there_is_not_undone(edge, store, capfd, start):
    """A repair made by hand after a refused run, deleted by the next refused run."""
    begin(edge, store, start, documented=False)
    assert edge(reload_command=["false"]) == 2 and edge.journal.exists()
    repair = b"# a repair by hand\n"
    edge.live.write_bytes(repair)
    store["/example/alpha"] = ""
    capfd.readouterr()
    assert edge() == 2
    assert refusal(capfd, store)["rollback"] == "unconfirmed"
    assert edge.live.read_bytes() == repair
    store["/example/alpha"] = "fresh-2"
    capfd.readouterr()
    assert edge(reload_command=["false"]) == 2  # it was replaced, so it is what the way back restores
    assert refusal(capfd, store)["rollback"] == "unconfirmed"
    assert edge.live.read_bytes() == edge.journal.read_bytes() == repair
    assert edge() == 0
    assert b"fresh\\-2" in edge.settled()


def test_a_library_log_line_never_reaches_the_journal_of_the_unit(tmp_path):
    """The SDK logs the request it sent, secret names and all, in a real process."""
    edge = Edge(tmp_path)
    edge.configure()
    code = ("import logging, sys; from krepis import edge_secrets\n"
            "def fetch(parameter, *, region):\n"
            "    logging.getLogger('sdk').error('request text')\n"
            "    raise LookupError('request text')\n"
            "edge_secrets.ssm_secret = fetch\n"
            "sys.exit(edge_secrets.main(['--config', sys.argv[1]]))")
    done = subprocess.run([sys.executable, "-c", code, str(edge.path)], capture_output=True, text=True, check=False)
    assert (done.returncode, "secret_unresolved" in done.stderr) == (2, True)
    assert "request text" not in done.stdout + done.stderr


@pytest.mark.parametrize("start", ["confirmed", "foreign", "absent"])
def test_failed_commit_keeps_the_file_that_nginx_confirmed(edge, store, capfd, start):
    """A full or read-only disk at the last step undoing a rotation that nginx already serves."""
    begin(edge, store, start)
    unlink = os.unlink

    def full(path):
        if path == edge.journal:
            raise OSError("injected")
        unlink(path)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(edge_secrets.os, "unlink", full)
        capfd.readouterr()
        assert edge() == 2
    record = refusal(capfd, store)
    assert (record["code"], record["rollback"]) == ("files_unusable", "served")
    assert edge.live.read_bytes() == edge.loaded.read_bytes()
    assert edge.journal.exists()
    assert edge() == 0
    assert edge.calls == [], "the next run only commits"
    assert b"fresh" in edge.settled()


def test_half_written_files_are_private_ignored_and_removed(edge, store, monkeypatch):
    """A journal cut short by a crash restored as if whole, or staged secrets that others can read."""
    begin(edge, store, "confirmed")
    before, modes = edge.settled(), []
    for name in ("previous.new", "edge.new"):
        (edge.directory / name).write_bytes(before[:40])
    store["/example/alpha"] = ""
    assert edge() == 2
    assert edge.settled() == before
    assert os.listdir(edge.directory) == ["edge.conf"]
    replace = os.replace

    def observed(source, target):
        modes.append((os.path.basename(source), stat.S_IMODE(os.stat(source).st_mode)))
        replace(source, target)

    monkeypatch.setattr(edge_secrets.os, "replace", observed)
    store["/example/alpha"] = "fresh"
    assert edge() == 0
    assert modes == [("previous.new", 0o600), ("edge.new", 0o600)]


def test_a_second_run_waits_for_the_first_and_reads_its_config_then(edge, monkeypatch):
    """A timer run and a deploy run interleaving, or the one that waited applying a replaced config."""
    entered, release, results = threading.Event(), threading.Event(), []
    run = edge.run

    def slow(command):
        entered.set()
        assert release.wait(10)
        return run(command)

    monkeypatch.setattr(edge_secrets, "_run", slow)
    edge.configure()
    threads = [threading.Thread(target=lambda: results.append(edge_secrets.apply(edge.path))) for _ in range(2)]
    threads[0].start()
    assert entered.wait(10)
    threads[1].start()
    threads[1].join(0.2)
    assert threads[1].is_alive()
    newer = edge.root / "newer.yaml"
    newer.write_text(yaml.safe_dump({"edge_secrets": {**edge.document, "consumers": edge.document["consumers"][:1]}}))
    newer.replace(edge.path)
    release.set()
    for thread in threads:
        thread.join()
    assert results == [True, True]
    assert b"beta" not in edge.settled()


FOREIGN = b"# written by hand, with no generation id\n"


def begin(edge, store, start, documented=True):
    """Reset to a starting state, then put a new token in the store. Returns the live file."""
    shutil.rmtree(edge.directory, ignore_errors=True)
    edge.loaded.unlink(missing_ok=True)
    edge.documented = documented
    if start == "confirmed":
        store["/example/alpha"] = "alpha-old"
        assert edge() == 0
    elif start == "foreign":
        edge.directory.mkdir(mode=0o700)
        edge.live.write_bytes(FOREIGN)
        edge.loaded.write_bytes(FOREIGN)
    store["/example/alpha"] = "fresh"
    return edge_secrets._read(edge.live)


class Fault:
    """Ends the process, or fails the call, before or after the ``point``-th step of a run."""

    def __init__(self, edge, monkeypatch, point, kind, when):
        self.edge, self.left, self.kind, self.when = edge, point, kind, when
        self.predecessor = edge_secrets._read(edge.live)
        steps = [(edge_secrets.os, "replace"), (edge_secrets.os, "unlink"), (edge_secrets, "_sync")]
        if kind == "kill":
            steps += [(edge_secrets, "_run"), (edge_secrets, "_settles")]
        for owner, name in steps:
            monkeypatch.setattr(owner, name, self.wrap(getattr(owner, name)))

    def check(self):
        """The predecessor's exact bytes are in the journal, or the live file is it or is served."""
        live, journal = (edge_secrets._read(path) for path in (self.edge.live, self.edge.journal))
        kept = edge_secrets.ABSENT if self.predecessor is None else self.predecessor
        served = live == edge_secrets._read(self.edge.loaded)
        if not (journal == kept or journal is None and (live == self.predecessor or served)):
            print("the predecessor is lost", file=sys.stderr)
            os._exit(8) if self.kind == "kill" else pytest.fail("the predecessor is lost")

    def strike(self):
        if self.kind == "kill":
            os._exit(9)
        raise OSError("injected")

    def wrap(self, step):
        def call(*args, **kwargs):
            self.left -= 1
            due = self.left == 0
            self.check()
            if due and self.when == "before":
                self.strike()
            result = step(*args, **kwargs)
            self.check()
            if due:
                self.strike()
            return result
        return call


def test_a_site_file_is_loaded_when_it_changes_and_only_then(edge, store, capfd):
    """A deployed site file that nginx never loads, or a reload on every deploy run."""
    edge.document["site_files"] = [str(edge.site)]
    edge.site.write_bytes(b"one")
    assert edge() == 0
    before = edge.settled()
    assert edge() == 0 and edge.calls == []
    edge.site.write_bytes(b"two")
    assert edge() == 0 and edge.calls == ["test", "reload"]
    assert edge.loaded_site.read_bytes() == b"two" and edge.settled() != before
    assert edge() == 0 and edge.calls == []


@pytest.mark.parametrize("site", [None, "directory", "dangling"])
def test_a_site_file_that_cannot_be_read_changes_nothing(edge, store, capfd, site):
    """A site that is not deployed taken for an unchanged one."""
    edge.document["site_files"] = [str(edge.site)]
    edge.site.write_bytes(b"one")
    assert edge() == 0
    before = edge.settled()
    edge.site.unlink()
    if site == "directory":
        edge.site.mkdir()
    elif site == "dangling":
        edge.site.symlink_to(edge.root / "absent")
    capfd.readouterr()
    assert edge() == 2
    record = refusal(capfd, store)
    assert (record["code"], record["rollback"]) == ("site_file_unreadable", "served")
    assert edge.calls == [] and edge.settled() == before


def test_a_site_file_that_changes_during_a_run_is_loaded_by_that_run(edge, store, monkeypatch):
    """A deploy that swaps the site under a run of the timer, then puts it back: nginx keeps the one in between."""
    edge.document["site_files"] = [str(edge.site)]
    edge.site.write_bytes(b"one")
    assert edge() == 0
    run = edge.run

    def swapping(command):
        if len(edge.calls) < 2:
            edge.site.write_bytes(b"two")
        return run(command)

    monkeypatch.setattr(edge_secrets, "_run", swapping)
    store["/example/alpha"] = "fresh"
    assert edge() == 0
    monkeypatch.setattr(edge_secrets, "_run", run)
    edge.site.write_bytes(b"one")
    assert edge() == 0
    assert edge.loaded_site.read_bytes() == b"one"


def faulted(edge, point, kind, when, **changes):
    """Run with one fault. False if the run ended before reaching it."""
    if kind == "error":
        with pytest.MonkeyPatch.context() as patch:
            fault = Fault(edge, patch, point, kind, when)
            code = edge(**changes)
        # Without a fault to report, only an unusable activation is refused.
        assert code == (2 if changes or fault.left <= 0 else 0)
        return fault.left <= 0
    child = os.fork()
    if child == 0:
        try:
            Fault(edge, pytest.MonkeyPatch(), point, kind, when)
            edge(**changes)
        finally:
            os._exit(0)
    code = os.WEXITSTATUS(os.waitpid(child, 0)[1])
    assert code in (0, 9)
    return code == 9


@pytest.mark.parametrize("refusal_changes", [None, {"test_command": ["false"]}], ids=["bad-secret", "failed-test"])
@pytest.mark.parametrize("when", ["before", "after"])
@pytest.mark.parametrize("kind", ["kill", "error"])
@pytest.mark.parametrize("changes", [{}, {"test_command": ["picky"]}, {"test_command": ["false"]},
                                     {"reload_command": ["ignored"]}],
                         ids=["activates", "rejected", "broken-site", "not-loaded"])
@pytest.mark.parametrize("start, documented", [
    ("confirmed", True), ("foreign", True), ("foreign", False), ("absent", True), ("absent", False)])
def test_faulted_run_then_refused_run_then_healthy_run(
        edge, store, start, documented, changes, kind, when, refusal_changes):
    """Any interruption or write failure losing the file nginx last ran with, or leaving no way back to health."""
    point, reached = 0, True
    while reached:
        point += 1
        original = begin(edge, store, start, documented)
        reached = faulted(edge, point, kind, when, **changes)

        live, journal = edge_secrets._read(edge.live), edge_secrets._read(edge.journal)
        assert journal in (None, edge_secrets.ABSENT if original is None else original)
        served = live is not None and live == edge_secrets._read(edge.loaded)
        store["/example/alpha"] = "fresh-2" if refusal_changes else ""
        assert edge(**refusal_changes or {}) == 2
        after = edge_secrets._read(edge.live)
        if served:
            assert after == live, "a file that nginx serves is never lost"
        elif start != "confirmed" and documented and not refusal_changes:
            assert after == live, "a site that rejects the earlier state keeps the tested file"
        else:
            assert after == original
        if not refusal_changes and not edge.journal.exists():
            assert after == edge_secrets._read(edge.loaded)

        store["/example/alpha"] = "fresh-3"
        assert edge() == 0
        assert b"fresh\\-3" in edge.settled()
        assert os.listdir(edge.directory) == ["edge.conf"]
    assert point > 4


@pytest.mark.parametrize("next_release", [b"one", b"two"], ids=["put-back", "tried-again"])
@pytest.mark.parametrize("kind, when", [("kill", "before"), ("kill", "after"), ("error", "before"), ("error", "after")])
@pytest.mark.parametrize("changes, rollback", [
    ({}, None), ({"test_command": ["false"]}, "site_test_failed"), ({"reload_command": ["false"]}, "unconfirmed"),
    ({"reload_command": ["ignored"]}, "unconfirmed"), ({"reload_command": ["dark-once"]}, "unconfirmed"),
    ({"reload_command": ["dark"]}, "unconfirmed"),
], ids=["loads", "refused-by-the-test", "reload-fails", "not-loaded", "loaded-unseen", "loaded-unseen-then-seen"])
def test_nginx_ends_on_the_deployed_site_however_a_site_change_failed(
        edge, store, capfd, changes, rollback, kind, when, next_release):
    """A site put back by the deployer while nginx goes on with the refused one, with exit 0 on every run."""
    edge.document["site_files"] = [str(edge.site)]
    point, reached = 0, True
    while reached:
        point += 1
        edge.site.write_bytes(b"one")
        original = begin(edge, store, "confirmed")
        store["/example/alpha"] = "alpha-old"  # only the site changes
        edge.site.write_bytes(b"two")
        capfd.readouterr()
        reached = faulted(edge, point, kind, when, **changes)
        if not reached and rollback and kind == "error":
            assert refusal(capfd, store)["rollback"] == rollback
            assert edge.live.read_bytes() == original

        edge.site.write_bytes(next_release)
        assert edge() == 0
        assert edge.loaded_site.read_bytes() == next_release
        edge.settled()
        assert edge() == 0 and edge.calls == []
    assert point > 4
