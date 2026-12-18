"""Versioned single-request framing for a trusted local subscription worker."""
from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

VERSION = 1
MAX_FRAME_BYTES = 512 * 1024
_ROUTE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}")


def valid_route_id(value: object) -> bool:
    """The one subscription route id contract: qualification, resolution and the
    wire all ask this, so a route that resolves can always be called."""
    return isinstance(value, str) and _ROUTE.fullmatch(value) is not None


_EXECUTION = re.compile(r"[0-9a-f]{32}")
# A busy worker's refusal, sent before it accepts any request. It carries no
# execution id because nothing was admitted, so nothing can have been sent.
BUSY: Mapping[str, object] = {"version": VERSION, "error": "subscription_unavailable"}
# A definite policy refusal before any CLI ran: nothing was sent upstream.
REFUSED = "subscription_refused"


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields: dict[str, object] = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError("duplicate subscription field")
        fields[key] = value
    return fields


def frame(value: Mapping[str, object]) -> bytes:
    data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
    if len(data) > MAX_FRAME_BYTES:
        raise ValueError("subscription frame exceeds bound")
    return data


async def read_frame(reader: asyncio.StreamReader) -> dict[str, object]:
    data = await reader.readline()
    if not data.endswith(b"\n") or len(data) > MAX_FRAME_BYTES:
        raise ValueError("incomplete or oversized subscription frame")
    decoded: object = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
    # object_pairs_hook builds every JSON object, so its keys are str.
    value = cast("dict[str, object]", decoded) if isinstance(decoded, dict) else {}
    version = value.get("version")
    if type(version) is not int or version != VERSION:
        raise ValueError("unsupported subscription frame version")
    return value


def remaining(deadline_ns: int) -> float:
    # Both peers are on the same host and use its monotonic clock. An absolute
    # deadline charges time spent connecting or waiting in the listen backlog.
    seconds = (deadline_ns - time.monotonic_ns()) / 1e9
    if seconds <= 0:
        raise TimeoutError("subscription deadline expired")
    return seconds


@dataclass(frozen=True)
class SubscriptionRequest:
    route_id: str
    execution_id: str
    deadline_ns: int
    text: str

    @classmethod
    def parse(cls, value: Mapping[str, object]) -> SubscriptionRequest:
        if set(value) != {"version", "route_id", "execution_id", "deadline_ns", "text"}:
            raise ValueError("invalid subscription request fields")
        route_id, execution_id, deadline_ns, text = (
            value["route_id"], value["execution_id"], value["deadline_ns"], value["text"])
        if (not isinstance(route_id, str) or not valid_route_id(route_id)
                or not isinstance(execution_id, str) or not _EXECUTION.fullmatch(execution_id)
                or type(deadline_ns) is not int or not 0 < deadline_ns < 2**63
                or not isinstance(text, str) or not text.strip()):
            raise ValueError("invalid subscription request values")
        text.encode("utf-8")
        return cls(route_id, execution_id, deadline_ns, text)
