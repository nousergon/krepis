"""Write buffered spend with LiteLLM's timer function before shutdown closes Prisma.

Verified in installed LiteLLM 1.114.2, proxy_server.py:2320:
``await proxy_shutdown_event(worker_heartbeat=worker_heartbeat)``.
Its timer at lines 11803-11807 uses ``update_spend`` with
``args=[prisma_client, db_writer_client, proxy_logging_obj]``. Use that module's
binding directly, rather than guessing where the writer is implemented.
"""
from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from litellm.integrations.custom_logger import CustomLogger

from krepis.safe_errors import failure

from .render import PROXY_UNIT
from .serve import log

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

WRITE_TIMEOUT_S = 30.0
MARKER = "_krepis_flushes_spend"


async def _write() -> str:
    from litellm.proxy import proxy_server

    if proxy_server.prisma_client is None:
        return "no_key_store"
    update_spend: Callable[..., Awaitable[object]] = getattr(proxy_server, "update_spend")
    await asyncio.wait_for(update_spend(proxy_server.prisma_client, proxy_server.db_writer_client,
                                        proxy_server.proxy_logging_obj), WRITE_TIMEOUT_S)
    return "ok"


class SpendFlush(CustomLogger):
    async def async_setup_proxy(self) -> None:
        """Wrap the module name the lifespan looks up at stop; repeated setup is harmless."""
        from litellm.proxy import proxy_server

        original: Callable[..., Awaitable[None]] = getattr(proxy_server, "proxy_shutdown_event")
        if getattr(original, MARKER, False):
            return

        async def shutdown(*args: object, **kwargs: object) -> None:
            try:
                log("flush_spend", PROXY_UNIT, await _write())
            except Exception as error:  # noqa: BLE001 - shutdown proceeds without exposing exception text
                log("flush_spend", PROXY_UNIT, "failed", reason=failure(error))
            finally:
                # Also close the original resources when the stop task is cancelled.
                result = await original(*args, **kwargs)
            return result

        setattr(shutdown, MARKER, True)
        proxy_server.proxy_shutdown_event = shutdown


flush = SpendFlush()
