"""Write the spend litellm holds before its key store closes at a stop.

litellm keeps each key's spend and the spend rows in memory and writes them on a timer
(``litellm_settings.spend_update_interval``, which an operator can set to half an hour so the
database can sleep). On stop it runs ``proxy_server.proxy_shutdown_event``, which disconnects
Prisma and leaves those calls unwritten: the journal then says ``Not connected to the query
engine``, and spend, a consumer's limit and the traffic checks miss them after every deploy.

The object below is a litellm ``CustomLogger``, which litellm calls once before it serves
(``async_setup_proxy``, exactly as ``request_scan.Scan``). It installs itself as a callback from
``litellm_settings.callbacks``. That call replaces ``proxy_shutdown_event`` in
``litellm.proxy.proxy_server`` with a function that writes first and then calls the original.
litellm's lifespan looks the name up in the module when it stops
(``await proxy_shutdown_event(worker_heartbeat=worker_heartbeat)``), so the replacement runs.

The write is litellm's own ``update_spend``, the function its timer calls. It never decides
whether the shutdown goes on: the original runs after it, whatever happened, and an error or a
timeout is one line whose reason comes from ``krepis.safe_errors`` and never from the exception.
"""
from __future__ import annotations

import asyncio
import importlib
from functools import partial
from typing import TYPE_CHECKING

from krepis.safe_errors import failure

from .render import PROXY_UNIT
from .serve import log

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

#: The step name of the one line this writes, and the unit it names as the target of every other line.
SPEND_STEP = "flush_spend"
#: How long a stop waits for the write. systemd's TimeoutStopSec bounds the whole stop, so a key store
#: that is gone fails this step instead of delaying the restart past it.
WRITE_TIMEOUT_S = 30.0
#: litellm's own write, the function its spend timer calls, and where it lives in litellm.
UPDATE_SPEND = "litellm.proxy.db.db_transaction.commit_daily_activity"
MARKER = "_krepis_flushes_spend"


def _log(outcome: str, **detail: object) -> None:
    log(SPEND_STEP, PROXY_UNIT, outcome, **detail)


async def _write() -> str:
    """litellm's own ``update_spend``, given what the proxy holds now. ``no_key_store`` if it has none."""
    from litellm.proxy import proxy_server

    # Read as the stop runs: a proxy that opens its key store late still writes what it holds.
    prisma_client, db_writer_client = proxy_server.prisma_client, proxy_server.db_writer_client
    if prisma_client is None:
        return "no_key_store"
    # Imported by name: only litellm's environment has litellm, and this has to load there.
    update_spend = importlib.import_module(UPDATE_SPEND).update_spend
    write: Callable[[], Awaitable[object]] = partial(update_spend, prisma_client, db_writer_client,
                                                     proxy_server.proxy_logging_obj)
    await asyncio.wait_for(write(), WRITE_TIMEOUT_S)
    return "ok"


class SpendFlush:
    """Installs the shutdown hook. litellm calls ``async_setup_proxy`` once, before it serves."""

    async def async_setup_proxy(self) -> None:
        from litellm.proxy import proxy_server

        if getattr(proxy_server.proxy_shutdown_event, MARKER, False):
            return  # a second setup must not wrap the hook again, and so write twice
        # litellm's shutdown takes keyword arguments that only litellm knows: they are passed on, unchanged.
        original: Callable[..., Awaitable[object]] = getattr(proxy_server, "proxy_shutdown_event")

        async def flush_spend_then_shut_down(*args: object, **kwargs: object) -> object:
            try:
                _log(await _write())
            except Exception as error:  # noqa: BLE001 - a stop goes on whatever the key store did
                _log("failed", reason=failure(error))
            # The original closes Prisma: after a failed or a timed-out write the stop still stops.
            return await original(*args, **kwargs)

        setattr(flush_spend_then_shut_down, MARKER, True)
        proxy_server.proxy_shutdown_event = flush_spend_then_shut_down


flush = SpendFlush()
