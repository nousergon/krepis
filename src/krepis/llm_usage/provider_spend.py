"""Read DeepInfra's own billed total for the month. A router or trace estimate cannot see other callers of the key."""
from __future__ import annotations

import fcntl
import json
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, cast

import requests

from krepis.http_retry import request_with_retry

from .daily import Busy, Unmeasured

USAGE_URL = "https://api.deepinfra.com/payment/usage"


class Response(Protocol):
    status_code: int

    def json(self) -> object: ...


Get = Callable[[str, str], Response]


def http_get(period: str, key: str) -> Response:
    with requests.Session() as session:
        session.headers["Authorization"] = f"Bearer {key}"
        return cast(Response, request_with_retry(USAGE_URL, params={"from": period}, session=session,
                                                 timeout=30, label="DeepInfra billing"))


@contextmanager
def lock(path: Path) -> Generator[None, None, None]:
    """Hold the reading, or raise Busy: a run that waited could otherwise publish last month's total last."""
    with path.open("ab") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Busy("another run holds the billing reading; nothing was measured") from None
        yield


def run(key: str, publish: Callable[[bytes], None], *, now: datetime, get: Get = http_get) -> str:
    """Publish {period, total_cents, fetched_at}. On any failure the last reading stays and ages out at its reader."""
    period = now.astimezone(timezone.utc).strftime("%Y.%m")
    response = get(period, key)
    if response.status_code != 200:
        hint = {401: "; the key was refused", 403: "; the key may lack billing:read"}.get(response.status_code, "")
        raise Unmeasured(f"billed spend unknown: HTTP {response.status_code}{hint}")
    cents: object = None
    with suppress(ValueError, KeyError, TypeError, AttributeError, StopIteration):
        months = cast("dict[str, list[dict[str, object]]]", response.json())["months"]
        cents = next(month["total_cost"] for month in months if month["period"] == period)
    if type(cents) is not int or cents < 0:
        # Raised outside the handler: a parse error keeps the whole body, and would stay attached as context.
        raise Unmeasured(f"billed spend unknown: the response has no whole-cent total for {period}")
    publish(json.dumps({"period": period, "total_cents": cents, "fetched_at": now.isoformat()}).encode())
    return f"{period}: {cents} cents billed"
