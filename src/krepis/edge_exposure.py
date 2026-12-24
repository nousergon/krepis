"""Check, from another network, that an authenticated service's door is shut.

Three facts are measured: the TLS edge refuses a request with no credential and
one with an unrecognised credential (401 or 403, or a redirect to the configured
login prefix), the backend's own port does not accept connections, and the edge
certificate is trusted and has enough days left. No secret is needed, because
every credential check is a refusal check.

Each fact ends in one of three states: conformant, violated, or not measured.
Reaching nothing is never evidence of a refusal, so an edge that cannot be
reached is "not measured". The metric is the violation count, and ``0`` is
published only when every fact was measured. An alarm on ``> 0`` that also
treats missing data as breaching therefore covers an open door, a blind probe
and a dead probe.

With ``ready_url`` it also asks whether the service behind the door answers: the
backend's readiness route, reached through the edge without a credential. A shut
door says nothing about that, because the edge refuses on its own. The metric
``unready_metric_name`` is ``0`` for HTTP 200 and ``1`` for anything else, no
answer included, and is published on every run. Alarm on two periods in a row, so
that one restart of the backend pages nobody.

Run it off the probed host and outside its private network::

    python -m krepis.edge_exposure --config edge.json   # 0 shut and ready, 1 violated or not ready, 2 not measured

or as a Lambda with handler ``krepis.edge_exposure.handler`` and the same JSON
as the schedule's constant input. The handler raises when nothing was violated
but something was not measured, so the platform's retries and error metric apply.
"""

from __future__ import annotations

import argparse
import http.client
import json
import socket
import ssl
import sys
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Protocol, cast
from urllib.parse import urlsplit

import boto3  # pyright: ignore[reportMissingTypeStubs]

from krepis.aws_region import resolve_region

REFUSALS = (401, 403)
#: A status that can carry a login redirect. Which one is a refusal depends on the config.
REDIRECTS = (301, 302, 303, 307, 308)
#: Not a credential: tests that an unknown bearer value is refused, not only a missing one.
UNRECOGNISED = "Bearer unrecognised-probe-value"


@dataclass(frozen=True)
class Config:
    """One probed service. Unknown, missing or mistyped fields are refused."""

    edge_url: str
    #: Prefer the DNS name of the backend's public address: a stale literal IP times out like a closed port.
    backend_host: str
    backend_port: int
    certificate_floor_days: int
    metric_namespace: str
    metric_name: str
    timeout_seconds: int = 10
    #: When set, a 301/302/303/307/308 whose Location starts with this https URL prefix is a refusal.
    login_url_prefix: str = ""
    #: When set, this https URL on the edge must answer 200. It and ``unready_metric_name`` are given together.
    ready_url: str = ""
    unready_metric_name: str = ""

    @classmethod
    def parse(cls, raw: object) -> Config:
        if not isinstance(raw, dict):
            raise TypeError("config must be a JSON object")
        values = cast("dict[str, object]", raw)
        known = {f.name: int if f.type == "int" else str for f in fields(cls)}
        optional = {"timeout_seconds", "login_url_prefix", "ready_url", "unready_metric_name"}
        required = set(known) - optional
        if set(values) - set(known) or required - set(values):
            raise ValueError(f"config needs {sorted(required)} and may set {sorted(optional)}")
        for name, value in values.items():
            # An optional text field may be given empty, meaning "not configured".
            if name in optional and value == "":
                continue
            if type(value) is not known[name] or not value or (isinstance(value, int) and value < 0):
                raise ValueError(f"{name} must be a non-empty {known[name].__name__}")
        config = cls(**values)  # pyright: ignore[reportArgumentType]  # types checked just above
        for name in ("edge_url", "ready_url") if config.ready_url else ("edge_url",):
            url = urlsplit(cast(str, getattr(config, name)))
            if url.scheme != "https" or not url.hostname or url.username or url.query or url.port == 0:
                raise ValueError(f"{name} must be an https URL with a host and no credentials or query")
        if bool(config.ready_url) != bool(config.unready_metric_name) or config.unready_metric_name == config.metric_name:
            raise ValueError("ready_url and unready_metric_name go together, and the metric is not metric_name")
        if config.login_url_prefix:
            login = urlsplit(config.login_url_prefix)
            if (login.scheme != "https" or not login.hostname or login.username or login.password
                    or login.query or login.fragment or login.port == 0 or not login.path.endswith("/")):
                raise ValueError("login_url_prefix must be an https URL with a host, a path ending in /, "
                                 "and no credentials or query")
        if config.backend_port > 65535:
            raise ValueError("backend_port must be a TCP port")
        return config


@dataclass
class Report:
    violations: dict[str, str] = field(default_factory=dict[str, str])
    unmeasured: dict[str, str] = field(default_factory=dict[str, str])
    certificate_days: float | None = None
    #: Why the service behind the edge is not ready; None when it is, or when no ``ready_url`` is configured.
    unready: str | None = None


def _edge(config: Config, authorization: str | None, target: str = "") -> tuple[int, str | None, float]:
    """``(status, location, certificate days left)`` of one verified request, to ``edge_url`` unless given a target."""
    url = urlsplit(target or config.edge_url)
    connection = http.client.HTTPSConnection(
        str(url.hostname), url.port or 443, timeout=config.timeout_seconds,
        context=ssl.create_default_context())
    try:
        connection.connect()
        # Read before the request: the socket is gone once a response closes it.
        certificate = cast(ssl.SSLSocket, connection.sock).getpeercert() or {}
        days = (ssl.cert_time_to_seconds(str(certificate["notAfter"])) - time.time()) / 86400
        connection.request("GET", url.path or "/", headers={"Authorization": authorization} if authorization else {})
        response = connection.getresponse()
        # Read before the connection closes, like the certificate above.
        return response.status, response.getheader("Location"), days
    finally:
        connection.close()


def _backend_accepts(config: Config) -> bool:
    """True if any address accepts. Any failure other than refused or timed out raises."""
    for family, kind, protocol, _, address in socket.getaddrinfo(
            config.backend_host, config.backend_port, type=socket.SOCK_STREAM):
        with socket.socket(family, kind, protocol) as probe:
            probe.settimeout(config.timeout_seconds)
            try:
                probe.connect(address)
                return True
            except (ConnectionRefusedError, socket.timeout, TimeoutError):
                continue
    return False


def _is_refusal(config: Config, status: int, location: str | None) -> bool:
    """Does this answer shut the door? A redirect only when it points at the named login."""
    if status in REFUSALS:
        return True
    return bool(config.login_url_prefix) and status in REDIRECTS and location is not None \
        and location.startswith(config.login_url_prefix)


def _unready(config: Config) -> str | None:
    """Why ``ready_url`` does not answer 200. From outside, a silent edge is a service that is down."""
    try:
        status, _, _ = _edge(config, None, config.ready_url)
    except (OSError, http.client.HTTPException, KeyError) as exc:
        return f"no answer: {type(exc).__name__}"
    return None if status == 200 else f"HTTP {status}"


def measure(config: Config) -> Report:
    """Measure every configured fact. Never raises for an unreachable target."""
    report = Report()
    edge_answered = False
    for check, authorization in (("missing_credential", None), ("unrecognised_credential", UNRECOGNISED)):
        try:
            status, location, report.certificate_days = _edge(config, authorization)
        except ssl.SSLCertVerificationError as exc:
            report.violations["certificate"] = exc.verify_message
            report.unmeasured[check] = "certificate not trusted"
        except (OSError, http.client.HTTPException, KeyError) as exc:
            report.unmeasured[check] = f"{type(exc).__name__}: {exc}"
        else:
            edge_answered = True
            if not _is_refusal(config, status, location):
                # The URL is never printed: a Location can carry tokens.
                if status in REDIRECTS:
                    report.violations[check] = f"edge redirected HTTP {status} outside the login prefix"
                else:
                    report.violations[check] = f"edge answered HTTP {status}"
    if report.certificate_days is None:
        if "certificate" not in report.violations:
            report.unmeasured["certificate"] = "no TLS session"
    elif report.certificate_days < config.certificate_floor_days:
        report.violations["certificate"] = f"expires in {report.certificate_days:.1f} days"
    try:
        if _backend_accepts(config):
            report.violations["backend"] = "backend port accepted a connection"
        elif not edge_answered:
            # A probe with no network path times out exactly like a closed port.
            report.unmeasured["backend"] = "closed or unreachable: the edge did not answer either"
    except OSError as exc:
        report.unmeasured["backend"] = f"{type(exc).__name__}: {exc}"
    if config.ready_url:
        report.unready = _unready(config)
    return report


class _CloudWatch(Protocol):
    def put_metric_data(self, *, Namespace: str, MetricData: list[dict[str, object]]) -> object: ...


def run(config: Config) -> Report:
    """Measure, log one JSON line, and publish: the violation count unless it would be a false 0, readiness always."""
    report = measure(config)
    print(json.dumps({"event": "edge_exposure", "metric": config.metric_name, **asdict(report)}, sort_keys=True))
    counts: dict[str, int] = {}
    if report.violations or not report.unmeasured:
        counts[config.metric_name] = len(report.violations)
    if config.ready_url:
        counts[config.unready_metric_name] = int(report.unready is not None)
    if counts:
        client = cast(_CloudWatch, boto3.client(  # pyright: ignore[reportUnknownMemberType]  # untyped SDK
            "cloudwatch", region_name=resolve_region()))
        client.put_metric_data(Namespace=config.metric_namespace, MetricData=[
            {"MetricName": name, "Value": float(count), "Unit": "Count"} for name, count in counts.items()])
    return report


def handler(event: Mapping[str, object], context: object) -> dict[str, object]:
    """Lambda entry point; ``event`` is the config."""
    report = run(Config.parse(event))
    if report.unmeasured and not report.violations:
        raise RuntimeError(f"not measured: {sorted(report.unmeasured)}")
    return asdict(report)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m krepis.edge_exposure", description="Is the edge's door shut?")
    parser.add_argument("--config", type=Path, required=True)
    path = cast(Path, parser.parse_args(argv).config)
    try:
        report = run(Config.parse(json.loads(path.read_text(encoding="utf-8"))))
    except Exception as exc:  # noqa: BLE001 - any failure here means nothing was measured or recorded
        print(f"edge exposure not measured: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 1 if report.violations or report.unready else 2 if report.unmeasured else 0


if __name__ == "__main__":
    raise SystemExit(main())
