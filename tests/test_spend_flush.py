"""The spend that waits in litellm's memory is written before the key store closes at a stop."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from collections.abc import Awaitable, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from krepis.router_host import spend_flush

#: What every stand-in appends, in the order the flush and the stop run.
EVENTS: list[str] = []
#: litellm's objects as the write gets them, and what each stands for in the events.
OBJECTS = {"prisma_client": "prisma", "db_writer_client": "writer", "proxy_logging_obj": "logging"}
CALLED = "write(prisma, writer, logging)"
SHUTDOWN = "shutdown"
LEAKED = "leaked-dsn-value"


@pytest.fixture
def litellm(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., types.ModuleType]]:
    """Stands in for what the flush imports: ``litellm.proxy.proxy_server`` with litellm's
    ``update_spend`` and its ``proxy_shutdown_event``, which the replacement wraps."""
    module = types.ModuleType("litellm.proxy.proxy_server")

    async def shutdown(*_args: object, **_kwargs: object) -> str:
        EVENTS.append(SHUTDOWN)
        return "closed"

    def install(update_spend: Callable[..., Awaitable[None]], **changes: object) -> types.ModuleType:
        module.__dict__.clear()
        module.__dict__.update({**OBJECTS, "update_spend": update_spend, "proxy_shutdown_event": shutdown, **changes})
        return module

    package = types.ModuleType("litellm.proxy")
    package.__dict__["proxy_server"] = module
    top = types.ModuleType("litellm")
    top.__dict__["proxy"] = package
    for name, made in (("litellm", top), ("litellm.proxy", package), ("litellm.proxy.proxy_server", module)):
        monkeypatch.setitem(sys.modules, name, made)
    EVENTS.clear()
    yield install
    EVENTS.clear()


def _stop(module: types.ModuleType) -> Any:
    """The stop, in an event loop of its own, as litellm's lifespan runs it."""
    async def run() -> Any:
        await spend_flush.flush.async_setup_proxy()
        return await module.proxy_shutdown_event(worker_heartbeat="beat")

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, run()).result()


def _line(captured: str) -> dict[str, Any]:
    [line] = [json.loads(text) for text in captured.splitlines()]
    return line


def test_a_restart_writes_the_calls_that_wait(
    litellm: Callable[..., types.ModuleType], capsys: pytest.CaptureFixture[str],
) -> None:
    async def update_spend(prisma: object, writer: object, logging: object) -> None:
        await asyncio.sleep(0)  # a write that yields: whatever runs it must wait for it
        EVENTS.append(f"write({prisma}, {writer}, {logging})")

    assert _stop(litellm(update_spend)) == "closed"
    assert EVENTS == [CALLED, SHUTDOWN]  # the write first, and the stop after it
    line = _line(capsys.readouterr().err)
    assert (line["step"], line["target"], line["outcome"]) == ("flush_spend", "litellm-proxy.service", "ok")


def test_the_original_shutdown_gets_its_arguments_after_the_write(
    litellm: Callable[..., types.ModuleType],
) -> None:
    """litellm's lifespan calls ``proxy_shutdown_event(worker_heartbeat=worker_heartbeat)``."""
    received: list[tuple[tuple[object, ...], dict[str, object]]] = []

    async def update_spend(*_: object) -> None:
        EVENTS.append("write")

    module = litellm(update_spend)

    async def shutdown(*args: object, **kwargs: object) -> str:
        received.append((args, kwargs))  # what the replacement passes on, not what the fixture records
        EVENTS.append(SHUTDOWN)
        return "closed"

    module.__dict__["proxy_shutdown_event"] = shutdown
    assert _stop(module) == "closed"
    assert (EVENTS, received) == (["write", SHUTDOWN], [((), {"worker_heartbeat": "beat"})])


@pytest.mark.parametrize("timeout", [spend_flush.WRITE_TIMEOUT_S, 0.05], ids=["raises", "hangs"])
def test_a_database_that_is_gone_does_not_stop_the_shutdown(
    litellm: Callable[..., types.ModuleType], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str], timeout: float,
) -> None:
    monkeypatch.setattr(spend_flush, "WRITE_TIMEOUT_S", timeout)
    hanging = timeout != spend_flush.WRITE_TIMEOUT_S

    async def update_spend(*_: object) -> None:
        EVENTS.append("entered")
        if hanging:
            await asyncio.sleep(60)
        raise RuntimeError(f"{LEAKED} is not connected to the query engine")

    assert _stop(litellm(update_spend)) == "closed"
    assert EVENTS == ["entered", SHUTDOWN]
    captured = capsys.readouterr().err
    line = _line(captured)
    assert (line["step"], line["target"], line["outcome"]) == ("flush_spend", "litellm-proxy.service", "failed")
    assert line["reason"] and LEAKED not in captured


def test_a_proxy_without_a_key_store_writes_nothing(
    litellm: Callable[..., types.ModuleType], capsys: pytest.CaptureFixture[str],
) -> None:
    async def update_spend(*_: object) -> None:
        EVENTS.append("write")

    assert _stop(litellm(update_spend, prisma_client=None)) == "closed"
    assert EVENTS == [SHUTDOWN]
    assert _line(capsys.readouterr().err)["outcome"] == "no_key_store"
