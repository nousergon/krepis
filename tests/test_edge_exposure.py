"""krepis.edge_exposure against a real local TLS edge and real sockets."""
from __future__ import annotations

import json
import socket
import ssl
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer

import boto3
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from krepis import edge_exposure as probe


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def published(monkeypatch):
    sent = []
    monkeypatch.setenv("AWS_REGION", "us-east-1")

    class Client:
        def put_metric_data(self, *, Namespace, MetricData):
            sent.extend((Namespace, m["MetricName"], m["Value"]) for m in MetricData)

    monkeypatch.setattr(boto3, "client", lambda name, region_name: Client())
    return sent


@pytest.fixture
def edge(tmp_path, monkeypatch):
    """Start a TLS edge: ``edge(answer, days, trusted)`` returns its config."""
    servers = []

    def start(answer=lambda authorization: 401, days=60, trusted=True, ready=200):
        key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
        now = datetime.now(timezone.utc)
        cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
                .public_key(key.public_key()).serial_number(1)
                .not_valid_before(now - timedelta(days=90)).not_valid_after(now + timedelta(days=days))
                .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]), False)
                .add_extension(x509.BasicConstraints(ca=True, path_length=None), True)
                .sign(key, hashes.SHA256()))
        ca, chain = tmp_path / "ca.pem", tmp_path / "chain.pem"
        public = cert.public_bytes(serialization.Encoding.PEM)
        ca.write_bytes(public if trusted else b"")
        chain.write_bytes(public + key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
        monkeypatch.setenv("SSL_CERT_FILE", str(ca))
        monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path / "none"))

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(ready if self.path == "/ready" else answer(self.headers.get("Authorization")))
                self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(chain)
        server.socket = context.wrap_socket(server.socket, server_side=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return _config(server.server_port)

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def _config(edge_port, **changes):
    return {"edge_url": f"https://localhost:{edge_port}/health", "backend_host": "127.0.0.1",
            "backend_port": _free_port(), "certificate_floor_days": 21, "metric_namespace": "Test",
            "metric_name": "edge_exposure_violations", "timeout_seconds": 5, **changes}


def _main(tmp_path, config):
    path = tmp_path / "edge.json"
    path.write_text(config if isinstance(config, str) else json.dumps(config), encoding="utf-8")
    return probe.main(["--config", str(path)])


def test_shut_door_publishes_an_explicit_zero(edge, published, tmp_path):
    """Without the 0, the missing-data alarm would page on a healthy edge."""
    assert _main(tmp_path, edge()) == 0
    assert published == [("Test", "edge_exposure_violations", 0.0)]


@pytest.mark.parametrize("setup, violated", [
    ({"answer": lambda authorization: 200}, {"missing_credential", "unrecognised_credential"}),
    ({"answer": lambda authorization: 200 if authorization else 401}, {"unrecognised_credential"}),
    ({"answer": lambda authorization: 502}, {"missing_credential", "unrecognised_credential"}),
    ({"days": 5}, {"certificate"}),
    ({"days": -1}, {"certificate"}),
    ({"trusted": False}, {"certificate"}),
], ids=["open", "any-bearer-accepted", "passed-to-dead-backend", "expiring", "expired", "untrusted"])
def test_open_edge_or_bad_certificate_is_counted(edge, published, tmp_path, setup, violated):
    config = edge(**setup)
    assert set(probe.handler(config, None)["violations"]) == violated
    assert _main(tmp_path, config) == 1
    assert [value for _, _, value in published] == [len(violated)] * 2


def test_backend_listening_past_the_edge_is_counted(edge, published):
    with socket.create_server(("127.0.0.1", 0)) as backend:
        report = probe.handler({**edge(), "backend_port": backend.getsockname()[1]}, None)
    assert set(report["violations"]) == {"backend"}
    assert published[0][2] == 1.0


@pytest.mark.parametrize("break_it", [
    lambda config: {**config, "edge_url": f"https://localhost:{_free_port()}/"},
    lambda config: {**config, "backend_host": "backend.invalid"},
    lambda config: {},
    lambda config: [],
    lambda config: "",
    lambda config: "{not json",
    lambda config: {**config, "backend_port": "8080"},
    lambda config: {**config, "backend_port": 70000},
    lambda config: {**config, "certificate_floor_days": 0},
    lambda config: {**config, "certificate_floor_days": True},
    lambda config: {**config, "edge_url": "http://localhost/"},
    lambda config: {**config, "certificate_floor": 21},
], ids=["edge-down", "backend-unresolvable", "empty", "not-object", "empty-file", "not-json", "string-port",
        "port-range", "zero-floor", "bool-floor", "plaintext-edge", "unknown-field"])
def test_unexaminable_input_is_never_a_pass(edge, published, tmp_path, break_it):
    """A connection failure or bad config must exit 2 and publish no 0."""
    config = break_it(edge())
    assert _main(tmp_path, config) == 2
    if not isinstance(config, str):
        with pytest.raises((RuntimeError, TypeError, ValueError)):
            probe.handler(config, None)
    assert published == []


def test_failed_publish_is_not_reported_as_a_violation(edge, monkeypatch, tmp_path):
    def refuse(name, region_name):
        raise RuntimeError("no credentials")

    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setattr(boto3, "client", refuse)
    assert _main(tmp_path, edge()) == 2


def test_backend_timeout_counts_as_closed_only_if_the_edge_answered(edge, monkeypatch):
    """A probe with no network path times out exactly like a firewalled port."""
    def time_out(self, address):
        raise socket.timeout("timed out")

    config = probe.Config.parse(edge())
    monkeypatch.setattr(probe, "_edge", lambda config, authorization: (401, None, 60.0))
    monkeypatch.setattr(probe.socket.socket, "connect", time_out)
    assert probe.measure(config) == probe.Report(certificate_days=60.0)
    monkeypatch.undo()
    monkeypatch.setattr(probe.socket.socket, "connect", time_out)
    report = probe.measure(config)
    assert not report.violations
    assert set(report.unmeasured) == {"missing_credential", "unrecognised_credential", "certificate", "backend"}


def _faked_edge(monkeypatch, answer):
    """Fake ``_edge``: ``answer(authorization)`` returns ``(status, location)``."""
    monkeypatch.setattr(probe, "_edge",
                        lambda config, authorization: (*answer(authorization), 60.0))


def _login_config(edge, **changes):
    return probe.Config.parse({**edge(), "login_url_prefix": "https://login.example/", **changes})


def test_a_redirect_to_the_configured_login_is_a_refusal(edge, monkeypatch):
    """The identity-aware proxy answers 30x to its login page; that is a shut door."""
    _faked_edge(monkeypatch, lambda authorization: (302, "https://login.example/auth?next=%2Fhealth"))
    config = _login_config(edge)
    monkeypatch.setattr(probe, "_backend_accepts", lambda config: False)
    assert probe.measure(config) == probe.Report(certificate_days=60.0)


def test_a_redirect_elsewhere_is_a_violation_even_with_a_login_prefix(edge, monkeypatch, published, capsys):
    """Only the one named login prefix refuses; any other door is open, and its URL may carry tokens."""
    _faked_edge(monkeypatch, lambda authorization: (302, "https://elsewhere.example/x?token=secret-value"))
    config = _login_config(edge)
    monkeypatch.setattr(probe, "_backend_accepts", lambda config: False)
    report = probe.measure(config)
    assert report.violations == {
        "missing_credential": "edge redirected HTTP 302 outside the login prefix",
        "unrecognised_credential": "edge redirected HTTP 302 outside the login prefix",
    }
    probe.run(config)
    logged = capsys.readouterr().out
    assert "edge redirected HTTP 302 outside the login prefix" in logged
    assert "elsewhere.example" not in logged and "secret-value" not in logged
    assert published == [("Test", "edge_exposure_violations", 2.0)]


def test_a_redirect_is_a_violation_when_no_login_prefix_is_configured(edge, monkeypatch):
    """Without the key the config behaves exactly as today: only 401/403 are refusals."""
    _faked_edge(monkeypatch, lambda authorization: (302, "https://login.example/auth"))
    config = probe.Config.parse(edge())
    monkeypatch.setattr(probe, "_backend_accepts", lambda config: False)
    report = probe.measure(config)
    assert report.violations == {
        "missing_credential": "edge redirected HTTP 302 outside the login prefix",
        "unrecognised_credential": "edge redirected HTTP 302 outside the login prefix",
    }


def test_a_200_behind_a_login_prefix_is_still_a_violation(edge, monkeypatch):
    """A proxy that hands out 200 to a credential-less request has an open door, prefix or not."""
    _faked_edge(monkeypatch, lambda authorization: (200, None))
    config = _login_config(edge)
    monkeypatch.setattr(probe, "_backend_accepts", lambda config: False)
    assert probe.measure(config).violations == {
        "missing_credential": "edge answered HTTP 200",
        "unrecognised_credential": "edge answered HTTP 200",
    }


@pytest.mark.parametrize("prefix", ["http://login.example/", "https://login.example/auth", "https://login.example/?a=1"],
                         ids=["plaintext", "no-trailing-slash", "query"])
def test_a_login_prefix_that_is_not_an_https_prefix_is_refused(edge, published, tmp_path, prefix):
    """A prefix that cannot match the proxy's login URL would quietly turn every refusal into a violation."""
    with pytest.raises(ValueError):
        probe.Config.parse({**edge(), "login_url_prefix": prefix})
    assert _main(tmp_path, {**edge(), "login_url_prefix": prefix}) == 2
    assert published == []


def test_each_log_line_names_the_metric_of_the_door_it_measured(edge, published, capsys, monkeypatch):
    """One function runs with several configs, so a line must say which door it measured."""
    monkeypatch.setattr(probe, "_backend_accepts", lambda config: False)
    _faked_edge(monkeypatch, lambda authorization: (401, None))
    for door, metric in ((edge(), "door_a_violations"), (edge(), "door_b_violations")):
        probe.run(probe.Config.parse({**door, "metric_name": metric}))
        assert json.loads(capsys.readouterr().out)["metric"] == metric
    assert published == [("Test", "door_a_violations", 0.0), ("Test", "door_b_violations", 0.0)]


def _ready_config(config):
    return {**config, "ready_url": config["edge_url"].replace("/health", "/ready"), "unready_metric_name": "unready"}


@pytest.mark.parametrize("status, unready", [(200, None), (503, "HTTP 503"), (502, "HTTP 502"), (401, "HTTP 401")])
def test_a_shut_door_with_a_dead_service_behind_it_is_reported(edge, published, tmp_path, status, unready):
    """The edge refuses by itself, so the exposure count stays 0 while every real call fails."""
    config = _ready_config(edge(ready=status))
    assert probe.handler(config, None)["unready"] == unready
    assert published == [("Test", "edge_exposure_violations", 0.0), ("Test", "unready", float(unready is not None))]
    assert _main(tmp_path, config) == (0 if unready is None else 1)


def test_an_edge_that_does_not_answer_still_publishes_not_ready(published):
    """With the host down no exposure can be measured; the outage must not wait for the missing-data alarm."""
    with pytest.raises(RuntimeError):
        probe.handler(_ready_config(_config(_free_port())), None)
    assert published == [("Test", "unready", 1.0)]


@pytest.mark.parametrize("change", [
    {"unready_metric_name": ""}, {"ready_url": ""}, {"unready_metric_name": "edge_exposure_violations"},
    {"ready_url": "http://localhost/ready"},
], ids=["no-metric", "no-url", "same-metric", "plaintext"])
def test_a_readiness_config_that_would_report_nothing_is_refused(edge, published, tmp_path, change):
    config = _ready_config(edge())
    assert probe.Config.parse(config).ready_url
    assert _main(tmp_path, {**config, **change}) == 2
    assert published == []
