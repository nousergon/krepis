"""The spend that waits in litellm's memory is written before the key store closes at a stop."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from krepis.router_host import spend_flush

#: What each fake write and the original shutdown append, in the order they run.
EVENTS: list[str] = []
OBJECTS = {"prisma_client": "prisma", "db_writer_client": "writer", "proxy_logging_obj": "logging"}
#: ``update_spend`` lives in the last of these; the modules above it exist so the import finds it.
MODULES = ("litellm", "litellm.proxy", "litellm.proxy.proxy_server", "litellm.proxy.db",
           "litellm.proxy.db.db_transaction", "litellm.proxy.db.db_transaction.commit_daily_activity")
LEAKED = "leaked-dsn-value"
ARGS = "('prisma', 'writer', 'logging')"
SHUT = "shutdown()[('worker_heartbeat', 'beat')]"


@pytest.fixture
def litellm(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., types.SimpleNamespace]]:
    """Stands in for what the flush imports: ``proxy_server`` with its objects and its shutdown, and
    ``db_transaction.commit_daily_activity.update_spend``, litellm's own write that its timer calls."""
    proxy_server = types.ModuleType("litellm.proxy.proxy_server")
    transactions = types.ModuleType("litellm.proxy.db.db_transaction")
    daily = types.ModuleType("litellm.proxy.db.db_transaction.commit_daily_activity")

    async def shutdown(*args: object, **kwargs: object) -> str:
        EVENTS.append(f"shutdown{args}{sorted(kwargs.items())}")
        return "closed"

    def install(update_spend: Callable[..., Any], **objects: object) -> types.SimpleNamespace:
        proxy_server.__dict__.update({**OBJECTS, "proxy_shutdown_event": shutdown, **objects})
        daily.__dict__["update_spend"] = update_spend
        return proxy_server

    package = types.ModuleType("litellm.proxy")
    package.__dict__["proxy_server"] = proxy_server
    module = types.ModuleType("litellm")
    module.__dict__["proxy"] = package
    database = types.ModuleType("litellm.proxy.db")
    for name, made in zip(MODULES, (module, package, proxy_server, database, transactions, daily), strict=True):
        monkeypatch.setitem(sys.modules, name, made)
    EVENTS.clear()
    yield install
    EVENTS.clear()


def _run(body: Callable[[], Any]) -> Any:
    """In an event loop of its own, as litellm's lifespan runs the shutdown."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, body()).result()


async def _stop(proxy_server: types.SimpleNamespace) -> Any:
    await spend_flush.flush.async_setup_proxy()
    return await proxy_server.proxy_shutdown_event(worker_heartbeat="beat")


def _line(captured: str) -> dict[str, Any]:
    [line] = [json.loads(text) for text in captured.splitlines()]
    return line


def test_a_restart_writes_the_calls_that_wait(
    litellm: Callable[..., types.SimpleNamespace], capsys: pytest.CaptureFixture[str],
) -> None:
    async def update_spend(*args: object) -> None:
        await asyncio.sleep(0)  # a write that yields: whatever runs it must wait for it
        EVENTS.append(f"write{args}")

    server = litellm(update_spend)
    assert _run(lambda: _stop(server)) == "closed"
    assert EVENTS == [f"write{ARGS}", SHUT]
    line = _line(capsys.readouterr().err)
    assert (line["step"], line["target"], line["outcome"]) == ("flush_spend", "litellm-proxy.service", "ok")


def test_the_original_shutdown_gets_its_arguments_after_the_write(
    litellm: Callable[..., types.SimpleNamespace],
) -> None:
    """litellm's lifespan calls ``proxy_shutdown_event(worker_heartbeat=worker_heartbeat)``."""

    async def update_spend(*_: object) -> None:
        EVENTS.append("write")

    server = litellm(update_spend)
    assert _run(lambda: _stop(server)) == "closed"
    assert EVENTS == ["write", SHUT]


@pytest.mark.parametrize("timeout", [spend_flush.WRITE_TIMEOUT_S, 0.05], ids=["raises", "hangs"])
def test_a_database_that_is_gone_does_not_stop_the_shutdown(
    litellm: Callable[..., types.SimpleNamespace], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str], timeout: float,
) -> None:
    hanging = timeout != spend_flush.WRITE_TIMEOUT_S
    monkeypatch.setattr(spend_flush, "WRITE_TIMEOUT_S", timeout)

    async def update_spend(*args: object) -> None:
        EVENTS.append(f"entered{args}")
        if hanging:
            await asyncio.sleep(60)
        raise RuntimeError(f"{LEAKED} is not connected to the query engine")

    server = litellm(update_spend)
    assert _run(lambda: _stop(server)) == "closed"
    assert EVENTS == [f"entered{ARGS}", SHUT]
    captured = capsys.readouterr().err
    line = _line(captured)
    assert (line["step"], line["target"], line["outcome"]) == ("flush_spend", "litellm-proxy.service", "failed")
    assert line["reason"] and LEAKED not in captured


def test_a_proxy_without_a_key_store_writes_nothing(
    litellm: Callable[..., types.SimpleNamespace], capsys: pytest.CaptureFixture[str],
) -> None:
    async def update_spend(*_: object) -> None:
        EVENTS.append("write")

    server = litellm(update_spend, prisma_client=None)
    assert _run(lambda: _stop(server)) == "closed"
    assert EVENTS == [SHUT]
    assert _line(capsys.readouterr().err)["outcome"] == "no_key_store"
