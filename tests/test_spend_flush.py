"""Spend must be written before the proxy disconnects its key store."""
from __future__ import annotations

import ast
import asyncio
import json
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import litellm
import litellm.proxy
import pytest
from litellm.integrations.custom_logger import CustomLogger

from krepis.router_host import spend_flush


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    events: list[object] = []

    async def shutdown(*args: object, **kwargs: object) -> str:
        events.append(("shutdown", args, kwargs))
        return "closed"

    async def update_spend(*args: object) -> None:
        await asyncio.sleep(0)
        events.append(("write", args))

    proxy = SimpleNamespace(prisma_client=object(), db_writer_client=object(), proxy_logging_obj=object(),
                            proxy_shutdown_event=shutdown, update_spend=update_spend, events=events)
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", proxy)
    monkeypatch.setattr(litellm.proxy, "proxy_server", proxy, raising=False)
    return proxy


def run(body: Callable[[], Any]) -> Any:
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, body()).result()


async def stop(server: SimpleNamespace) -> object:
    await spend_flush.flush.async_setup_proxy()
    return await server.proxy_shutdown_event("positional", worker_heartbeat="beat")


def test_a_restart_writes_the_calls_that_wait(server: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    async def restart() -> object:
        assert isinstance(spend_flush.flush, CustomLogger)
        await spend_flush.flush.async_setup_proxy()
        # Read state at shutdown, not setup; setup can also be called twice.
        server.prisma_client = object()
        return await stop(server)

    assert run(restart) == "closed"
    assert server.events == [
        ("write", (server.prisma_client, server.db_writer_client, server.proxy_logging_obj)),
        ("shutdown", ("positional",), {"worker_heartbeat": "beat"}),
    ]
    line = json.loads(capsys.readouterr().err)
    assert (line["step"], line["target"], line["outcome"]) == ("flush_spend", "litellm-proxy.service", "ok")
    assert line["run_id"]


@pytest.mark.parametrize("hangs", [False, True], ids=["raises", "hangs"])
def test_a_database_that_is_gone_does_not_stop_the_shutdown(
    server: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], hangs: bool,
) -> None:
    async def unavailable(*_: object) -> None:
        server.events.append("write")
        if hangs:
            await asyncio.sleep(60)
        raise RuntimeError("secret-database-value")

    server.update_spend = unavailable
    monkeypatch.setattr(spend_flush, "WRITE_TIMEOUT_S", 0.01)
    assert run(lambda: stop(server)) == "closed"
    assert server.events == ["write", ("shutdown", ("positional",), {"worker_heartbeat": "beat"})]
    captured = capsys.readouterr().err
    line = json.loads(captured)
    assert (line["step"], line["target"], line["outcome"]) == ("flush_spend", "litellm-proxy.service", "failed")
    assert line["reason"] and "secret-database-value" not in captured


def test_without_a_key_store_shutdown_does_not_write(server: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    server.prisma_client = None
    assert run(lambda: stop(server)) == "closed"
    assert server.events == [("shutdown", ("positional",), {"worker_heartbeat": "beat"})]
    assert json.loads(capsys.readouterr().err)["outcome"] == "no_key_store"


def test_installed_litellm_exposes_the_timer_writer_and_looks_up_shutdown() -> None:
    """Check the actual installed source, without requiring a generated Prisma client.

    A fake alone cannot catch an invented import path or a lifespan that stops looking
    up the wrapped module name. LiteLLM's proxy dependencies are optional in the test environment.
    """
    package = Path(litellm.__file__).parent
    proxy = ast.parse((package / "proxy" / "proxy_server.py").read_text())
    imports = [node for node in proxy.body if isinstance(node, ast.ImportFrom)
               and any(alias.name == "update_spend" and alias.asname is None for alias in node.names)]
    assert len(imports) == 1
    module = imports[0].module
    assert module is not None and module.startswith("litellm.")
    writer = ast.parse(package.joinpath(*module.split(".")[1:]).with_suffix(".py").read_text())
    assert any(isinstance(node, ast.AsyncFunctionDef) and node.name == "update_spend" for node in writer.body)
    assert any(isinstance(node, ast.Await) and isinstance(node.value, ast.Call)
               and ast.unparse(node.value) == "proxy_shutdown_event(worker_heartbeat=worker_heartbeat)"
               for node in ast.walk(proxy))
    assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_job"
               and any(isinstance(child, ast.Name) and child.id == "update_spend" for child in ast.walk(node))
               and any(keyword.arg == "args" and ast.unparse(keyword.value)
                       == "[prisma_client, db_writer_client, proxy_logging_obj]" for keyword in node.keywords)
               for node in ast.walk(proxy))
