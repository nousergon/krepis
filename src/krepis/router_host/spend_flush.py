"""Write the spend that litellm holds before its key store closes at a stop.

litellm keeps the spend of each key, and the spend rows, in memory, and writes them on a timer
(``litellm_settings.spend_update_interval``, which an operator may set to half an hour so the
database can sleep). On stop it runs ``proxy_server.proxy_shutdown_event``, which disconnects
Prisma and leaves those writes undone: the journal then says ``Not connected to the query engine``,
and spend, a consumer's limit and the traffic checks miss them after every deploy.

The object below is the callback that litellm calls once before it serves: ``async_setup_proxy``,
exactly as ``request_scan.scan``. ``serve.proxy_config`` names it in ``litellm_settings.callbacks``.
That call replaces ``proxy_shutdown_event`` in ``litellm.proxy.proxy_server`` with a function that
writes first and then calls the original with the same arguments. litellm's lifespan looks the name
up in the module when it stops, so the replacement runs.

The write is ``update_spend``, the function litellm's own timer calls, given the three objects that
``proxy_server`` holds at that moment. It never decides whether the stop goes on: the original runs
after it whatever happened, and a failure is one line whose reason comes from ``krepis.safe_errors``
and never from the exception.
"""
from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from litellm.integrations.custom_logger import CustomLogger

from krepis.safe_errors import failure

from .render import PROXY_UNIT
from .serve import log

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

#: The step of the one line this writes, and the unit it names, as every other line of the host does.
STEP = "flush_spend"
#: How long a stop waits for the write. systemd's TimeoutStopSec bounds the whole stop, so a key store
#: that is gone fails this step instead of delaying the restart past it.
WRITE_TIMEOUT_S = 30.0
#: Set on the replacement, so a second setup wraps the original once and not the hook.
MARKER = "_krepis_spend_flush"


async def _flush() -> str:
    """litellm's write, given what the proxy holds now. ``no_key_store`` if it holds none."""
    from litellm.proxy import proxy_server

    # Read off the module: litellm does not export its write, and its three objects are whatever this
    # litellm's version holds. Read as the stop runs, so it is what waits now.
    module: Any = proxy_server  # pyright: ignore[reportExplicitAny] - a module litellm exports no type for
    update_spend: Callable[..., Awaitable[object]] = module.update_spend
    prisma_client, writer = module.prisma_client, module.db_writer_client
    if prisma_client is None:
        return "no_key_store"
    await asyncio.wait_for(update_spend(prisma_client, writer, module.proxy_logging_obj), WRITE_TIMEOUT_S)
    return "ok"


class SpendFlush(CustomLogger):  # litellm does not start with a callback that is no CustomLogger
    """Installs the shutdown hook. litellm calls ``async_setup_proxy`` once, before it serves."""

    async def async_setup_proxy(self) -> None:
        from litellm.proxy import proxy_server

        module: Any = proxy_server  # pyright: ignore[reportExplicitAny] - a module litellm exports no type for
        current = module.proxy_shutdown_event
        if getattr(current, MARKER, False):
            return  # a second setup must not wrap the hook again, and so write twice
        # litellm's shutdown takes arguments that only litellm knows: they go on, unchanged.
        original: Callable[..., Awaitable[object]] = current

        async def flush_then_shut_down(*args: object, **kwargs: object) -> object:
            try:
                log(STEP, PROXY_UNIT, await _flush())
            except Exception as error:  # noqa: BLE001 - the stop goes on whatever the key store did
                log(STEP, PROXY_UNIT, "failed", reason=failure(error))
            # The original closes Prisma: after a failed or a timed-out write the stop still stops.
            return await original(*args, **kwargs)

        setattr(flush_then_shut_down, MARKER, True)
        # Its signature is litellm's own, keyword-for-keyword: whatever it is called with goes on unchanged.
        setattr(module, "proxy_shutdown_event", flush_then_shut_down)


flush = SpendFlush()
