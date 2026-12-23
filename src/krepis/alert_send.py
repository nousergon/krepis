"""Whether an alert reaches a person, read from its component's registry row.

Each component row in the fleet registry may give an ``alerts:`` entry a
``send`` field: ``page`` (the chat, with a buzz), ``silent`` (the chat, no
buzz) or ``stored`` (the alert log and the console only). The row publisher
compiles every entry into one JSON object, and this module reads that object.
The rows are the one home of the decision; the object is generated from them
and never edited.

An emission's KIND is the ``alert_class`` its sender names, or else its
``source``. A kind with no entry, or an index that cannot be read, pages
(:attr:`SendDecision.rule` says which), so nothing goes quiet for want of a
row. The index also names each alert topic's muted sibling. The unreadable case logs an ERROR once
per cache period and marks every emission, so it is countable on the bus.

The object sits under ``overseer/`` in the research bucket, which every
identity that publishes alerts can already read (see :data:`S3_SURFACE`), so
the gate needs no new grant.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Final, Mapping, Protocol, cast

from krepis import s3_surface

logger = logging.getLogger(__name__)

S3_SURFACE = (s3_surface.literal("overseer", mode=s3_surface.MODE_READ),)

INDEX_BUCKET: Final[str] = "alpha-engine-research"
INDEX_OBJECT: Final[str] = "overseer/alert_send.json"
#: A local file used instead of the S3 object, for an offline replay.
INDEX_PATH_ENV: Final[str] = "KREPIS_ALERT_SEND_PATH"
SUPPORTED_SCHEMA_VERSION: Final[int] = 1
CACHE_TTL_SEC: Final[float] = 300.0

SEND_PAGE: Final[str] = "page"
SEND_SILENT: Final[str] = "silent"
SEND_STORED: Final[str] = "stored"
SENDS: Final[frozenset[str]] = frozenset({SEND_PAGE, SEND_SILENT, SEND_STORED})

#: How the decision was reached, carried on the bus event as ``send_rule``.
RULE_ROW: Final[str] = "row"
RULE_UNSET: Final[str] = "unset"
RULE_UNREADABLE: Final[str] = "unreadable"


@dataclass(frozen=True)
class SendDecision:
    """``send`` is ``None`` unless ``rule`` is :data:`RULE_ROW`."""

    rule: str
    send: str | None = None
    kind: str | None = None
    component_id: str | None = None


_cache: dict[str, object] = {"at": None, "doc": None}


class _Body(Protocol):
    def read(self) -> bytes: ...


class _Client(Protocol):
    def get_object(self, *, Bucket: str, Key: str) -> Mapping[str, _Body]: ...


def _read_index() -> dict[str, object] | None:
    """The index document, or ``None`` when it can't be used. Logs why, without the exception text."""
    local = os.environ.get(INDEX_PATH_ENV)
    try:
        if local:
            with open(local, encoding="utf-8") as handle:
                raw = handle.read()
        else:
            import boto3  # pyright: ignore[reportMissingTypeStubs]  # boto3 ships no stubs

            client = cast("_Client", boto3.client("s3"))  # pyright: ignore[reportUnknownMemberType]
            raw = client.get_object(Bucket=INDEX_BUCKET, Key=INDEX_OBJECT)["Body"].read().decode()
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
    return cast("dict[str, object]", doc)


def _doc() -> dict[str, object] | None:
    """The cached index. A failed read is cached too, so a missing index costs one read per period."""
    now = time.monotonic()
    at = _cache["at"]
    if isinstance(at, float) and now - at < CACHE_TTL_SEC:
        return cast("dict[str, object] | None", _cache["doc"])
    doc = _read_index()
    _cache["at"], _cache["doc"] = now, doc
    return doc


def _kinds() -> Mapping[str, Mapping[str, object]] | None:
    doc = _doc()
    return None if doc is None else cast("Mapping[str, Mapping[str, object]]", doc["kinds"])


def muted_sibling(topic_name: str | None) -> str | None:
    """The declared topic with no email subscriber beside ``topic_name``, or ``None`` when none is declared."""
    doc = _doc()
    muted = doc.get("muted_topics") if doc is not None and topic_name else None
    sibling = cast("Mapping[str, object]", muted).get(cast(str, topic_name)) if isinstance(muted, dict) else None
    return sibling if isinstance(sibling, str) and sibling else None


def decide(source: str | None, alert_class: str | None = None) -> SendDecision:
    """The row's decision for one emission. Never raises."""
    kind = alert_class or source
    if not kind:
        return SendDecision(rule=RULE_UNSET)
    kinds = _kinds()
    if kinds is None:
        return SendDecision(rule=RULE_UNREADABLE, kind=kind)
    entry = kinds.get(kind)
    send = entry.get("send") if isinstance(entry, Mapping) else None
    if send not in SENDS:
        return SendDecision(rule=RULE_UNSET, kind=kind)
    component = entry.get("component_id") if isinstance(entry, Mapping) else None
    return SendDecision(
        rule=RULE_ROW, send=cast(str, send), kind=kind,
        component_id=component if isinstance(component, str) else None,
    )
