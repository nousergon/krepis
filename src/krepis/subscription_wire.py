"""Versioned single-request framing for a trusted local subscription worker."""
from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass

VERSION = 1
MAX_FRAME_BYTES = 512 * 1024
_ROUTE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}")
_EXECUTION = re.compile(r"[0-9a-f]{32}")


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields: dict[str, object] = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError("duplicate subscription field")
        fields[key] = value
    return fields


def frame(value: dict) -> bytes:
    data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
    if len(data) > MAX_FRAME_BYTES:
        raise ValueError("subscription frame exceeds bound")
    return data


async def read_frame(reader: asyncio.StreamReader) -> dict:
    data = await reader.readline()
    if not data.endswith(b"\n") or len(data) > MAX_FRAME_BYTES:
        raise ValueError("incomplete or oversized subscription frame")
    value = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(value, dict) or type(value.get("version")) is not int or value["version"] != VERSION:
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
    def parse(cls, value: dict) -> SubscriptionRequest:
        if set(value) != {"version", "route_id", "execution_id", "deadline_ns", "text"}:
            raise ValueError("invalid subscription request fields")
        route_id, execution_id, deadline_ns, text = (
            value["route_id"], value["execution_id"], value["deadline_ns"], value["text"])
        if (not isinstance(route_id, str) or not _ROUTE.fullmatch(route_id)
                or not isinstance(execution_id, str) or not _EXECUTION.fullmatch(execution_id)
                or type(deadline_ns) is not int or not 0 < deadline_ns < 2**63
                or not isinstance(text, str) or not text.strip()):
            raise ValueError("invalid subscription request values")
        text.encode("utf-8")
        return cls(route_id, execution_id, deadline_ns, text)
