"""
Structured fleet alert-event emission — the overseer intake feed.

Every operator alert the fleet sends (SNS email, Telegram push/silent) is
human-facing and fire-and-forget: once delivered, nothing owns follow-through.
This module adds a machine-readable side-channel: the two alert chokepoints
(:func:`krepis.alerts.publish` and :func:`krepis.telegram.send_message`) also
emit a versioned, structured **alert event** onto an EventBridge custom bus,
where the overseer response plane consumes it.
With handover enabled, an acknowledged event can take the place of a
local Telegram send.

**Public API:**

- :func:`emit_alert_event` — best-effort, never raises. Primary transport is
  EventBridge ``PutEvents`` to the bus named by ``NOUSERGON_ALERTS_BUS``
  (default ``nousergon-alerts``); on any failure it falls back to an S3
  drop-zone write (roles fleet-wide already hold write on the shared research
  bucket, so events flow even before an IAM ``events:PutEvents`` grant reaches
  a given role). If both transports fail, a WARNING with the stable marker
  ``NOUSERGON_ALERT_EVENT_EMIT_FAILED`` is logged at **ERROR** and
  ``False`` is returned; the alert's human delivery is unaffected, but
  ``alerts.publish`` raises :class:`~krepis.alerts.AlertDeliveryError` when
  that return coincides with every human channel having failed too.
- :func:`suppress_emission` — context manager used by ``alerts.publish`` so
  its nested ``telegram.send_message`` call does not double-emit; the publish
  call emits one rich event itself.
- :func:`normalize_severity` — maps the fleet's free-form severity strings
  onto the closed v1 enum (``info``/``warning``/``error``/``critical``).

**Event contract.** ``Source="nousergon.krepis"``,
``DetailType="nousergon.alert.v1"``, detail per
:file:`fleet_event_schema_v1.json` (shipped as package data; additive-only
evolution — new optional fields bump the minor semantics, a breaking change
requires ``nousergon.alert.v2`` alongside v1 per the S3-contract-safety rule).

**Test-environment guard.** Mirrors ``alerts.publish``: when
``PYTEST_CURRENT_TEST`` is set, emission is a no-op unless
``NOUSERGON_ALLOW_TEST_EVENTS=1`` (used only by this module's own test suite
against mocked transports), so no consumer test can feed the production
intake queue.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Dict, Final, List, Optional, Protocol, TypedDict, cast
from krepis import s3_surface

logger = logging.getLogger(__name__)

SCHEMA_VERSION: Final[int] = 1
EVENT_SOURCE: Final[str] = "nousergon.krepis"
DETAIL_TYPE: Final[str] = "nousergon.alert.v1"

BUS_ENV: Final[str] = "NOUSERGON_ALERTS_BUS"
DEFAULT_BUS_NAME: Final[str] = "nousergon-alerts"

FALLBACK_BUCKET_ENV: Final[str] = "NOUSERGON_ALERTS_FALLBACK_BUCKET"
DEFAULT_FALLBACK_BUCKET: Final[str] = "alpha-engine-research"
FALLBACK_PREFIX: Final[str] = "overseer/intake-fallback"

#: Declared S3 surface (``krepis.s3_surface``).
#: The EventBridge-intake fallback writes ``overseer/intake-fallback/...``
#: whenever the bus put fails, so any process emitting fleet events needs
#: ``overseer`` granted readwrite even though the happy path never touches S3.
S3_SURFACE = (s3_surface.literal("overseer", s3_surface.MODE_READWRITE),)

#: Kept for back-compat (public module constant) — the real default, and the
#: full fallback chain, now live in :mod:`krepis.aws_region`.
DEFAULT_REGION: Final[str] = "us-east-1"
MAX_BODY_CHARS: Final[int] = 4000

SEVERITIES: Final[frozenset[str]] = frozenset({"info", "warning", "error", "critical"})

# Set by alerts.publish around its Telegram fan-out so send_message's
# auto-emit hook stays quiet — publish emits one rich event itself.
_emission_suppressed: ContextVar[bool] = ContextVar("_emission_suppressed", default=False)


@contextmanager
def suppress_emission() -> Generator[None, None, None]:
    """Suppress auto-emission from nested chokepoints within this context."""
    token = _emission_suppressed.set(True)
    try:
        yield
    finally:
        _emission_suppressed.reset(token)


def emission_suppressed() -> bool:
    """True when a caller higher on the stack owns event emission."""
    return _emission_suppressed.get()


def normalize_severity(raw: Optional[str]) -> str:
    """Map a free-form severity string onto the closed v1 enum.

    ``warn`` folds into ``warning``; anything unrecognized maps to
    ``warning`` (the original string travels in ``severity_raw``, so no
    information is lost — the drain sees both).
    """
    if not raw:
        return "info"
    lowered = raw.strip().lower()
    if lowered == "warn":
        return "warning"
    if lowered in SEVERITIES:
        return lowered
    return "warning"


def _systemd_source_name(unit: str) -> Optional[str]:
    """The systemd unit without its ``.service`` / ``.timer`` suffix, or ``None`` if empty."""
    for suffix in (".service", ".timer"):
        if unit.endswith(suffix):
            name = unit[: -len(suffix)]
            return name or None
    return unit or None


def _workflow_source_path(workflow_ref: str) -> Optional[str]:
    """The workflow file path from ``GITHUB_WORKFLOW_REF``, without the ``@ref``."""
    path = workflow_ref.split("@", 1)[0]
    return path or None


def _resolve_source(explicit: Optional[str]) -> Optional[str]:
    """Attribute the event.

    Order: explicit arg > ``KREPIS_EVENT_SOURCE`` > Lambda name > systemd unit
    (without ``.service`` / ``.timer``) > launchd label > workflow file path
    (without ``@ref``) > null.
    """
    resolved = (
        explicit
        or os.environ.get("KREPIS_EVENT_SOURCE")
        or os.environ.get("AWS_LAMBDA_FUNCTION_NAME")
    )
    if resolved:
        return resolved
    runtime = _runtime(None)
    unit = runtime["systemd_unit"]
    if unit:
        name = _systemd_source_name(unit)
        if name:
            return name
    label = runtime["launchd_label"]
    if label:
        return label
    workflow_ref = runtime["github_workflow_ref"]
    if workflow_ref:
        return _workflow_source_path(workflow_ref)
    return None


def _region() -> str:
    """Thin back-compat wrapper. Real resolution: :func:`krepis.aws_region.resolve_region`."""
    from krepis.aws_region import resolve_region

    return resolve_region()


def _build_detail(
    *,
    origin: str,
    body: str,
    severity_raw: Optional[str],
    source: Optional[str],
    dedup_key: Optional[str],
    channels: Optional[Dict[str, Optional[bool]]],
    disable_notification: Optional[bool],
    state: Optional[str] = None,
    identity_key: Optional[str] = None,
    delivery_tier: Optional[str] = None,
    alert_class: Optional[str] = None,
    registry_drift: Optional[bool] = None,
    registry_unreadable: Optional[bool] = None,
    send: Optional[str] = None,
    send_rule: Optional[str] = None,
) -> Dict[str, object]:
    hostname: Optional[str]
    try:
        hostname = socket.gethostname()
    except Exception:  # pragma: no cover - hostname resolution is best-effort
        hostname = None
    severity = normalize_severity(severity_raw)
    return {
        "schema_version": SCHEMA_VERSION,
        "occurred_at": datetime.now(timezone.utc).isoformat(),
        "origin": origin,
        "source": _resolve_source(source),
        "severity": severity,
        "severity_raw": severity_raw,
        "body": body,
        "dedup_key": dedup_key,
        # Condition lifecycle. Optional and additive: origins with no
        # lifecycle concept (direct Telegram sends) carry null, which is
        # exactly "this producer does not track a condition", not "the
        # condition is open".
        "state": state,
        "identity_key": identity_key,
        "channels": channels,
        # Delivery tier. Carried onto the bus so the response plane and the
        # notifications/incidents ratio can count deliveries BY TIER without
        # parsing prose, and so a `registry_drift` emission — a source with no
        # alert-class row, which pages as the fail-upward default — is
        # countable rather than merely survivable.
        "delivery_tier": delivery_tier,
        "alert_class": alert_class,
        "registry_drift": registry_drift,
        # Distinguishes "registry could not be read" from "readable registry,
        # no row for this source"; both set registry_drift and both page.
        "registry_unreadable": registry_unreadable,
        # The component row's send decision and how it was reached
        # (krepis.alert_send): `row`, `unset` or `unreadable`, so the sends
        # no row decided are countable.
        "send": send,
        "send_rule": send_rule,
        "disable_notification": disable_notification,
        "runtime": _runtime(hostname),
    }


#: Where Linux names the control group of this process. Under systemd its last ``*.service``
#: path component is the unit that runs it (``0::/system.slice/box-health.service``).
CGROUP_PATH: Final[str] = "/proc/self/cgroup"


def _systemd_unit(path: Optional[str] = None) -> Optional[str]:
    """The systemd service unit running this process, or ``None`` outside systemd."""
    try:
        with open(path or CGROUP_PATH, encoding="utf-8") as handle:
            text = handle.read()
    except (OSError, UnicodeDecodeError):
        # Not Linux, no procfs, or a cgroup path that is not UTF-8: no unit to attribute,
        # recorded as null. Emitting the event never fails on runtime identity.
        return None
    for line in text.splitlines():
        for part in reversed(line.rpartition(":")[2].split("/")):
            if part.endswith(".service") and not part.startswith("user@"):
                return part
    return None


def _runtime(hostname: Optional[str]) -> Dict[str, Optional[str]]:
    """The runtime resource that emitted the event, in the fields its scheduler sets.

    Consumers resolve these to the emitting component through their own service catalog
    (the OpenTelemetry resource model: the producer states what it runs as; it never names
    an owner). One field per scheduler, each null when that scheduler is not the one:
    a Lambda function, a systemd service unit, a launchd job label, a GitHub Actions
    workflow ref. No sender passes any of them, so every sender carries them unedited.
    """
    label = os.environ.get("XPC_SERVICE_NAME")
    return {
        "lambda_function_name": os.environ.get("AWS_LAMBDA_FUNCTION_NAME"),
        "systemd_unit": _systemd_unit(),
        # launchd sets XPC_SERVICE_NAME to the job label; "0" outside a launchd job.
        "launchd_label": label if label and label != "0" else None,
        "github_workflow_ref": os.environ.get("GITHUB_WORKFLOW_REF"),
        "hostname": hostname,
    }


class _PutEventsResultEntry(TypedDict, total=False):
    EventId: str
    ErrorCode: str
    ErrorMessage: str


class _PutEventsResponse(TypedDict):
    FailedEntryCount: int
    Entries: List[_PutEventsResultEntry]


class _EventsClient(Protocol):
    """The one boto3 EventBridge client method this module calls (boto3 ships no stubs)."""

    def put_events(self, *, Entries: List[Dict[str, str]]) -> _PutEventsResponse: ...


class _S3FallbackClient(Protocol):
    """The one boto3 S3 client method :func:`_write_fallback` calls (boto3 ships no stubs)."""

    def put_object(
        self, *, Bucket: str, Key: str, Body: bytes, ContentType: str
    ) -> object: ...


def _put_event(detail: Dict[str, object]) -> None:
    import boto3  # pyright: ignore[reportMissingTypeStubs]  # boto3 ships no stubs

    client = cast("_EventsClient", boto3.client("events", region_name=_region()))  # pyright: ignore[reportUnknownMemberType]  # boto3 ships no stubs
    resp = client.put_events(
        Entries=[
            {
                "Source": EVENT_SOURCE,
                "DetailType": DETAIL_TYPE,
                "Detail": json.dumps(detail),
                "EventBusName": os.environ.get(BUS_ENV, DEFAULT_BUS_NAME),
            }
        ]
    )
    if detail.get("handed_over"):
        entries = resp["Entries"]
        if (
            type(resp["FailedEntryCount"]) is not int or resp["FailedEntryCount"] != 0
            or len(entries) != 1 or not entries[0].get("EventId", "").strip()
            or "ErrorCode" in entries[0] or "ErrorMessage" in entries[0]
        ):
            raise RuntimeError("PutEvents did not acknowledge handover")
    elif resp.get("FailedEntryCount"):
        raise RuntimeError("PutEvents rejected")


def _write_fallback(detail: Dict[str, object]) -> None:
    import boto3  # pyright: ignore[reportMissingTypeStubs]  # boto3 ships no stubs

    bucket = os.environ.get(FALLBACK_BUCKET_ENV, DEFAULT_FALLBACK_BUCKET)
    now = datetime.now(timezone.utc)
    key = (
        f"{FALLBACK_PREFIX}/{now:%Y-%m-%d}/"
        f"{now:%H%M%S}-{uuid.uuid4().hex[:8]}.json"
    )
    client = cast("_S3FallbackClient", boto3.client("s3", region_name=_region()))  # pyright: ignore[reportUnknownMemberType]  # boto3 ships no stubs
    client.put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(
            {"source": EVENT_SOURCE, "detail_type": DETAIL_TYPE, "detail": detail}
        ).encode("utf-8"),
        ContentType="application/json",
    )


class ChatOptions(TypedDict, total=False):
    """Optional chat arguments to emit_alert_event."""

    handed_over: bool
    parse_mode: str
    disable_notification: Optional[bool]


def emit_alert_event(
    *,
    origin: str,
    body: str,
    severity_raw: Optional[str] = None,
    source: Optional[str] = None,
    dedup_key: Optional[str] = None,
    channels: Optional[Dict[str, Optional[bool]]] = None,
    disable_notification: Optional[bool] = None,
    state: Optional[str] = None,
    identity_key: Optional[str] = None,
    delivery_tier: Optional[str] = None,
    alert_class: Optional[str] = None,
    registry_drift: Optional[bool] = None,
    registry_unreadable: Optional[bool] = None,
    send: Optional[str] = None,
    send_rule: Optional[str] = None,
    handed_over: bool = False,
    parse_mode: Optional[str] = None,
) -> bool:
    """Emit one structured alert event to the overseer intake. Never raises.

    For ordinary events: EventBridge ``PutEvents`` → S3 drop-zone fallback →
    WARNING log. Returns ``True`` when either transport accepted the event
    (``False`` on total failure or guard suppression) so chokepoint callers
    can observe outcomes without branching on them.

    :param handed_over: Ask the sorter to send the full body. Only a bus
        acknowledgement counts. On failure the caller sends locally and
        emits its ordinary event with the usual S3 fallback.
    :param parse_mode: Telegram markup for a handed-over body, omitted for plain text.
    :param origin: Emitting chokepoint (``alerts.publish`` /
        ``telegram.send_message``).
    :param body: Human-facing alert text, capped at 4000 chars except on handover.
    :param severity_raw: The caller's free-form severity string; the event
        carries both this and its :func:`normalize_severity` mapping.
    :param source: Origin identifier; falls back to ``KREPIS_EVENT_SOURCE``,
        then ``AWS_LAMBDA_FUNCTION_NAME``, then the systemd unit, launchd
        label, or workflow file path already recorded on the runtime.
    :param dedup_key: The alert's dedup key when the caller used one.
    :param channels: Per-channel delivery outcomes, e.g.
        ``{"sns": True, "telegram": False}``; ``None`` values mean the
        channel was not attempted.
    :param disable_notification: Telegram silent-delivery flag when known.
    :param state: Condition lifecycle — ``opened`` / ``still_open`` /
        ``cleared``, or ``None`` when the origin tracks no condition. This is
        what lets a consumer tell a live outage from a page whose condition
        already ended.
    :param identity_key: Stable identity of the condition, carried by both a
        page and its later clear so the two correlate onto one incident.
    """
    # Same defense-in-depth as alerts.publish: a consumer test that reaches
    # this path un-stubbed must not feed the production intake queue.
    if os.environ.get("PYTEST_CURRENT_TEST") and not os.environ.get(
        "NOUSERGON_ALLOW_TEST_EVENTS"
    ):
        return False

    detail = _build_detail(
        origin=origin,
        body=body if handed_over else body[:MAX_BODY_CHARS],
        severity_raw=severity_raw,
        source=source,
        dedup_key=dedup_key,
        channels=channels,
        disable_notification=disable_notification,
        state=state,
        identity_key=identity_key,
        delivery_tier=delivery_tier,
        alert_class=alert_class,
        registry_drift=registry_drift,
        registry_unreadable=registry_unreadable,
        send=send,
        send_rule=send_rule,
    )

    if handed_over:
        detail["handed_over"] = True
        if parse_mode is not None:
            detail["parse_mode"] = parse_mode

    try:
        _put_event(detail)
        return True
    except Exception as exc:
        if handed_over:
            logger.warning("fleet_events._put_event: handover failed error=%s", type(exc).__name__)
            return False
        # Swallowed by design: emission is a side-channel and must never
        # block or fail the human alert path. Recording surface: the S3
        # fallback write below (drained by the overseer alongside the queue).
        logger.warning("fleet_events._put_event: PutEvents failed, using S3 fallback error=%s", type(exc).__name__)

    try:
        _write_fallback(detail)
        return True
    except Exception as exc:
        # Still swallowed here — this IS the side channel, and it must not
        # be able to fail the human alert path. What changed is the level and
        # who acts on it.
        #
        # WHY ERROR, NOT WARNING. For the whole time both transports were
        # IAM-denied on the operator's laptop, this exact line was written at
        # WARNING every run, in a log file, and read by nobody. A WARNING is
        # the level this failure wore while it was invisible.
        #
        # RECORDING SURFACE (the thing a swallow owes): two, now, not just
        # this marker.
        # 1. `alerts.publish` reads this function's False return and raises
        #    `AlertDeliveryError` when the human channels ALSO failed — so a
        #    caller can no longer continue as if it had paged.
        # 2. A scheduled liveness probe emits a real synthetic event and
        #    verifies it ARRIVED at the intake rule, publishing a check
        #    envelope whose absence the console renders MISSED. That is the
        #    detector; this marker is only the evidence it points at.
        logger.error(
            "fleet_events._write_fallback: emission failed on both transports "
            "[NOUSERGON_ALERT_EVENT_EMIT_FAILED] error=%s",
            type(exc).__name__,
        )
    return False


__all__ = [
    "DETAIL_TYPE",
    "DEFAULT_BUS_NAME",
    "EVENT_SOURCE",
    "SCHEMA_VERSION",
    "SEVERITIES",
    "emission_suppressed",
    "emit_alert_event",
    "normalize_severity",
    "suppress_emission",
]
