"""Whether an alert reaches a person, read from its component's registry row.

Each component row in the fleet registry may give an ``alerts:`` entry a
``send`` field: ``page`` (the chat, with a buzz), ``silent`` (the chat, no
buzz) or ``stored`` (the alert log and the console only). The row publisher
compiles every entry into one JSON object, and this module reads that object.
The rows are the one home of the decision; the object is generated from them
and never edited.

An emission's KIND is the ``alert_class`` its sender names, or else its
``source``. A kind with no entry, or an index that cannot be read, leaves the
sender's behaviour exactly as it was (:attr:`SendDecision.rule` says which), so
nothing goes quiet for want of a row. The unreadable case logs an ERROR once
per cache period and marks every emission, so it is countable on the bus.

Where the index lives is deployment configuration, never code: the
operator sets :data:`INDEX_ENV` to an ``s3://bucket/key`` address or a local
path (on a host, one systemd drop-in for every service). Where it is unset the
gate is off for that process and every emission says so (``send_rule``
``unconfigured``), so a host without it is countable rather than silent.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final, Protocol, cast

from krepis import fleet_events, s3_surface

logger = logging.getLogger(__name__)

S3_SURFACE = (
    s3_surface.caller_supplied(
        "the index address comes from the operator's KREPIS_ALERT_SEND_INDEX; this module names no bucket or key"
    ),
)

#: The index's address: ``s3://bucket/key``, or a local path (an offline replay, a test).
INDEX_ENV: Final[str] = "KREPIS_ALERT_SEND_INDEX"
HAND_OVER_ENV: Final[str] = "KREPIS_ALERT_HAND_OVER"
SUPPORTED_SCHEMA_VERSION: Final[int] = 1
CACHE_TTL_SEC: Final[float] = 300.0

SEND_PAGE: Final[str] = "page"
SEND_SILENT: Final[str] = "silent"
SEND_STORED: Final[str] = "stored"
SENDS: Final[frozenset[str]] = frozenset({SEND_PAGE, SEND_SILENT, SEND_STORED})

#: How the decision was reached, carried on the bus event as ``send_rule``.
RULE_ROW: Final[str] = "row"
RULE_UNSET: Final[str] = "unset"
#: The kind has an entry, but its ``send`` is not one of the three words.
RULE_MALFORMED: Final[str] = "malformed"
RULE_UNREADABLE: Final[str] = "unreadable"
#: No :data:`INDEX_ENV` in this process: the gate is off here.
RULE_UNCONFIGURED: Final[str] = "unconfigured"


@dataclass(frozen=True)
class SendDecision:
    """``send`` is ``None`` unless ``rule`` is :data:`RULE_ROW`."""

    rule: str
    send: str | None = None
    kind: str | None = None
    component_id: str | None = None


def try_hand_over(
    row: SendDecision | None, destination: str | int | None, body: str, emit: Callable[[bool], bool],
) -> bool:
    """Let the sorter send only after the bus acknowledges the default-chat alert.

    If the put raises after the bus took the event, the sender also sends it.
    That can mean two messages, never a missing one. An event holds no more
    than ``MAX_BODY_CHARS``, so the sender keeps a longer text.
    """
    if (
        destination is not None or row is None or row.rule != RULE_ROW
        or row.send not in (SEND_PAGE, SEND_SILENT) or os.environ.get(HAND_OVER_ENV) != "1"
        or len(body) > fleet_events.MAX_BODY_CHARS
    ):
        return False
    return emit(True)


_cache: dict[str, object] = {"at": None, "kinds": None, "address": None}


class _Body(Protocol):
    def read(self) -> bytes: ...


class _Client(Protocol):
    def get_object(self, *, Bucket: str, Key: str) -> Mapping[str, _Body]: ...


def _read_index(address: str) -> Mapping[str, object] | None:
    """The ``kinds`` map, or ``None`` when the index can't be used. Logs why, without the exception text."""
    try:
        if address.startswith("s3://"):
            bucket, _, key = address[len("s3://"):].partition("/")
            if not bucket or not key:
                raise ValueError("address")
            import boto3  # pyright: ignore[reportMissingTypeStubs]  # boto3 ships no stubs

            client = cast("_Client", boto3.client("s3"))  # pyright: ignore[reportUnknownMemberType]
            raw = client.get_object(Bucket=bucket, Key=key)["Body"].read().decode()
        else:
            with open(address, encoding="utf-8") as handle:
                raw = handle.read()
        doc = cast(object, json.loads(raw))
    except Exception as exc:  # noqa: BLE001 - absent, denied, network or JSON: recorded by this ERROR and send_rule
        logger.error(
            "ALERT_SEND_INDEX_UNREADABLE error=%s at=alert_send._read_index: every alert keeps its sender's "
            "behaviour until the index is readable.", type(exc).__name__,
        )
        return None
    if not isinstance(doc, dict) or cast("dict[str, object]", doc).get("schema_version") != SUPPORTED_SCHEMA_VERSION:
        logger.error("ALERT_SEND_INDEX_UNREADABLE error=schema_version: every alert keeps its sender's behaviour.")
        return None
    kinds = cast("dict[str, object]", doc).get("kinds")
    if not isinstance(kinds, dict):
        logger.error("ALERT_SEND_INDEX_UNREADABLE error=kinds: every alert keeps its sender's behaviour.")
        return None
    return cast("dict[str, object]", kinds)


def _kinds(address: str) -> Mapping[str, object] | None:
    """The cached index. A failed read is cached too, so a missing index costs one read per period."""
    now = time.monotonic()
    at = _cache["at"]
    if isinstance(at, float) and now - at < CACHE_TTL_SEC and _cache.get("address") == address:
        return cast("Mapping[str, object] | None", _cache["kinds"])
    kinds = _read_index(address)
    _cache["at"], _cache["kinds"], _cache["address"] = now, kinds, address
    return kinds


def decide(source: str | None, alert_class: str | None = None) -> SendDecision:
    """The row's decision for one emission. Never raises."""
    kind = alert_class or source
    if not kind:
        return SendDecision(rule=RULE_UNSET)
    address = os.environ.get(INDEX_ENV, "").strip()
    if not address:
        return SendDecision(rule=RULE_UNCONFIGURED, kind=kind)
    kinds = _kinds(address)
    if kinds is None:
        return SendDecision(rule=RULE_UNREADABLE, kind=kind)
    entry = kinds.get(kind)  # the index is generated, but its JSON is not trusted to be well formed
    if entry is None:
        return SendDecision(rule=RULE_UNSET, kind=kind)
    if not isinstance(entry, Mapping):
        return SendDecision(rule=RULE_MALFORMED, kind=kind)
    entry = cast("Mapping[str, object]", entry)
    send = entry.get("send")
    # Any value that is not one of the three words, of any type, is a malformed row: today's behaviour, and
    # counted apart from an absent row.
    if not isinstance(send, str) or send not in SENDS:
        return SendDecision(rule=RULE_MALFORMED, kind=kind)
    component = entry.get("component_id")
    return SendDecision(
        rule=RULE_ROW, send=send, kind=kind,
        component_id=component if isinstance(component, str) else None,
    )
