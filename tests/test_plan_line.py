"""New work starts on a subscription only while its use is below its line, and never when that can't be told."""
from __future__ import annotations

import asyncio
import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from krepis.router_host.plan_line import PlanLine
from krepis.router_host.settings import PlanUsage

START = datetime(2030, 1, 7, 4, tzinfo=timezone.utc)
LIMITS = "write = ['a']\n[x-usage-line]\npercent = 98\nhours = 153\n"


def _record(used: float | None, *, written: datetime, start: datetime = START) -> bytes:
    return json.dumps({"utc": written.isoformat(), "reason": None, "weekly": used is not None and {
        "used_percent": used, "week_start": start.isoformat(), "resets_at": (start + timedelta(days=7)).isoformat()}}).encode()


class Store:
    def __init__(self, *bodies: bytes | None) -> None:
        self.bodies, self.asked = list(bodies), 0

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        assert (Bucket, Key) == ("example", "plan/current.json")
        self.asked += 1
        body = self.bodies.pop(0) if len(self.bodies) > 1 else self.bodies[0]
        if body is None:
            raise OSError("no such object")
        return {"Body": io.BytesIO(body)}


def _line(folder: Path, store: Store, now: datetime, limits: str | None = LIMITS) -> PlanLine:
    file = folder / "models.conf"
    if limits is not None:
        file.write_text(limits, encoding="utf-8")
    usage = PlanUsage(limits=str(file), records={"claude-plan": "s3:" + "//example/plan/current.json"})
    return PlanLine(usage, lambda: store, lambda: now)


def _said(line: PlanLine) -> dict[str, object]:
    name, value = line.header()
    assert name == b"krepis-plan-usage"
    return json.loads(value)["claude-plan"]


CASES = json.loads((Path(__file__).parent / "plan_line_cases.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_new_work_starts_only_below_the_line_and_never_when_that_is_unknown(tmp_path: Path, case: dict[str, Any]) -> None:
    body = json.dumps(case["record"]).encode() if case["record"] else None
    assert _said(_line(tmp_path, Store(body), datetime.fromisoformat(case["now"]), case["limits"])) == case["said"]


@pytest.mark.parametrize(("body", "limits"), [
    (b"{", LIMITS), (_record(None, written=START), LIMITS), (_record(0, written=START + timedelta(hours=1)), None),
], ids=["half a record", "a meter that failed", "no limits file"])
def test_no_work_starts_when_the_use_or_the_line_is_unknown(tmp_path: Path, body: bytes, limits: str | None) -> None:
    assert _said(_line(tmp_path, Store(body), START + timedelta(hours=2), limits)) == {"open": None}


def test_a_record_is_kept_for_minutes_and_a_failure_for_seconds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [1000.0]
    monkeypatch.setattr("krepis.router_host.plan_line.time.monotonic", lambda: clock[0])
    store = Store(None, _record(1, written=START + timedelta(hours=2)))
    line = _line(tmp_path, store, START + timedelta(hours=2))
    seen = []
    for clock[0] in (1000.0, 1029.0, 1031.0, 1330.0, 1332.0):
        seen.append((_said(line)["open"], store.asked))
    assert seen == [(None, 1), (None, 1), (True, 2), (True, 2), (True, 3)]


@pytest.mark.parametrize(("written", "hours", "limits", "outcome"), [
    (0, 7, LIMITS, "stale"), (168, 168, LIMITS, "another_week"), (2, 2, "", "failed")])
def test_what_is_wrong_is_logged_once_for_each_read_and_not_for_each_request(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
        written: int, hours: int, limits: str, outcome: str) -> None:
    clock = [1000.0]
    monkeypatch.setattr("krepis.router_host.plan_line.time.monotonic", lambda: clock[0])
    line = _line(tmp_path, Store(_record(0, written=START + timedelta(hours=written))), START + timedelta(hours=hours), limits)
    for clock[0] in (1000.0, 1001.0, 1029.0, 1301.0):
        assert _said(line) == {"open": None}
    assert [json.loads(row)["outcome"] for row in capsys.readouterr().err.splitlines()] == [outcome] * 2


@pytest.mark.parametrize(("path", "status", "told"), [("/v1/models", 200, True), ("/v1/models", 401, False), ("/v1/model/info", 200, False)])
def test_the_model_list_says_it_to_a_caller_that_was_let_in(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str, status: int, told: bool) -> None:
    pytest.importorskip("litellm")
    from krepis.router_host import request_scan

    now = START + timedelta(hours=2)
    monkeypatch.setattr(request_scan, "LINE", _line(tmp_path, Store(_record(1, written=now)), now))
    sent: list[Any] = []

    async def app(_scope: object, _receive: object, send: Any) -> None:
        await send({"type": "http.response.start", "status": status, "headers": [(b"a", b"b")]})
        await send({"type": "http.response.body", "body": b"{}"})

    async def send(message: Any) -> None:
        sent.append(message)

    scope: Any = {"type": "http", "method": "GET", "path": path, "headers": []}
    asyncio.run(request_scan._Gate(app)(scope, None, send))  # type: ignore[arg-type]
    assert sent[0]["headers"] == [(b"a", b"b"), *([(b"krepis-plan-usage", b'{"claude-plan": {"open": true}}')] if told else [])]
