"""Dispatch to qualified native content runners over a local socket."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
import json
import logging
import threading
import time
from typing import Optional

from .claude_adapter import ClaudeAdapter, ClaudeSpec
from .codex_adapter import CodexAdapter, CodexSpec, ServedEvidence
from .content_service import NativeRoute, WorkloadBinding
from .native_cli import NativeExecutionError
from .native_receipts import ReceiptStore, TransportReceipt
from .native_runners import RUNNERS
from .subscription_wire import BUSY, VERSION, SubscriptionRequest, frame, read_frame, remaining
from .workload_admission import ContentRequest, admit_content

_LOG = logging.getLogger(__name__)
_WINDOW_MARKERS = frozenset({"Claude AI usage limit reached", "usage_limit_reached",
                             "You've hit your usage limit"})


class SubscriptionUnavailable(ValueError):
    """Admission refused before CLI invocation."""


class SubscriptionWindowExhausted(RuntimeError):
    """A qualified CLI supplied an explicit seat usage-window reason."""


@dataclass(frozen=True)
class SubscriptionDeployment:
    route: NativeRoute
    spec: ClaudeSpec | CodexSpec
    binding: WorkloadBinding


def dispatch(request: SubscriptionRequest, deployment: SubscriptionDeployment, *,
             writer: ReceiptStore, reader: ReceiptStore,
             cancelled: Callable[[], bool]) -> SubscriptionResult:
    """Spend one durable claim and release text only with correlated evidence."""
    route, spec, binding = deployment.route, deployment.spec, deployment.binding
    candidate, profile = route.candidate, binding.profile
    if (request.route_id != candidate.registry_id or route.model != spec.model
            or candidate.adapter_id != spec.adapter_id
            or candidate.qualification_ref != spec.qualification_ref
            or writer.db is reader.db):
        raise SubscriptionUnavailable("deployment or independent receipt reader mismatch")
    deadline = time.monotonic() + min(profile.timeout_seconds, remaining(request.deadline_ns))
    timeout = int(deadline - time.monotonic())
    if timeout < 1 or cancelled():
        raise SubscriptionUnavailable("insufficient execution budget")
    content_request = ContentRequest(
        request_id=request.execution_id, execution_id=request.execution_id,
        profile_revision=profile.revision, group=profile.group, data_class=binding.data_class,
        trigger=binding.trigger, input_bytes=len(request.text.encode("utf-8")),
        output_bytes=profile.max_output_bytes, timeout_seconds=timeout,
    )
    admit_content(profile, content_request, candidate, authenticated_consumer=profile.consumer_id)
    observed: Optional[TransportReceipt] = None

    def evidence(execution: str, thread: str, budget: float) -> Optional[ServedEvidence]:
        nonlocal observed
        observed = reader.read(execution, thread, min(budget, remaining(request.deadline_ns)))
        if observed is None or observed.served_model not in route.served_models or not observed.response_id:
            return None
        return ServedEvidence(observed.execution_id, observed.thread_id, observed.adapter_id,
                              observed.qualification_ref, observed.served_model, observed.receipt_id)

    runner = next(item for item in RUNNERS.values() if type(spec) is item.spec)
    adapter = (CodexAdapter(spec, served_evidence=evidence, cancelled=cancelled) if isinstance(spec, CodexSpec)
               else ClaudeAdapter(spec, served_evidence=evidence, cancelled=cancelled))
    writer.authorize(request.execution_id, spec.adapter_id, spec.qualification_ref, spec.upstream_host,
                     expires_at=time.time() + deadline - time.monotonic())
    # The existing adapters start their own relative clock. Recompute after the
    # durable write so authorization time never extends the execution deadline.
    timeout = int(deadline - time.monotonic())
    if timeout < 1 or cancelled():
        raise SubscriptionUnavailable("insufficient execution budget after authorization")
    try:
        result = adapter(replace(content_request, timeout_seconds=timeout), candidate, request.text)
    except NativeExecutionError as error:
        # A generic 429 or a marker embedded in generated output is ambiguous.
        if error.diagnostic_markers.intersection(runner.usage_limit_markers).intersection(_WINDOW_MARKERS):
            raise SubscriptionWindowExhausted from None
        raise
    if observed is None or result.trace_id != observed.receipt_id or result.served_model != observed.served_model:
        raise ValueError("adapter result missing correlated completed receipt")
    return SubscriptionResult(observed.receipt_id, observed.served_model, result.text)


@dataclass(frozen=True)
class SubscriptionResult:
    receipt_id: str
    served_model: str
    text: str


class SubscriptionWorker:
    """One active CLI, bounded intake, and cancellation when its peer goes away."""

    def __init__(self, execute: Callable[[SubscriptionRequest, Callable[[], bool]], SubscriptionResult],
                 *, authorize_peer: Callable[[object], None]) -> None:
        self.execute = execute
        self.authorize_peer = authorize_peer
        self.busy = False

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self.busy:
            await self._refuse_busy(reader, writer)
            return
        self.busy = True
        request = None
        payload: dict[str, object] = {}
        reason = "invalid_request"
        start = time.monotonic()
        receipt = None
        try:
            self.authorize_peer(writer.get_extra_info("socket"))
            request = SubscriptionRequest.parse(await asyncio.wait_for(read_frame(reader), timeout=5))
            receipt = await self._run(request, reader)
            payload = asdict(receipt)
            reason = "completed"
        except SubscriptionWindowExhausted:
            reason = "subscription_window_exhausted"
        except SubscriptionUnavailable:
            reason = "subscription_unavailable"
        except Exception:
            if request is not None:
                reason = "subscription_outcome_unknown"
        finally:
            try:
                if request is not None:
                    reply: dict[str, object] = {"version": VERSION, "execution_id": request.execution_id}
                    reply.update(payload if reason == "completed" else {"error": reason})
                    with suppress(OSError, ValueError, TimeoutError, asyncio.TimeoutError):
                        budget = remaining(request.deadline_ns)
                        writer.write(frame(reply))
                        await asyncio.wait_for(writer.drain(), timeout=budget)
            finally:
                self.busy = False
                writer.close()
                _LOG.info("%s", json.dumps({
                    "event": "subscription_request", "reason": reason,
                    "route_id": request.route_id if request else None,
                    "execution_id": request.execution_id if request else None,
                    "receipt_id": receipt.receipt_id if receipt else None,
                    "elapsed_ms": int((time.monotonic() - start) * 1000),
                }))
                try:
                    budget = min(1, remaining(request.deadline_ns)) if request else 1
                    await asyncio.wait_for(writer.wait_closed(), timeout=budget)
                except (OSError, TimeoutError, asyncio.TimeoutError):
                    writer.transport.abort()

    async def _refuse_busy(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """Refuse with the fixed busy frame: nothing was admitted, so nothing was sent."""
        start = time.monotonic()
        reason = "subscription_busy"
        try:
            self.authorize_peer(writer.get_extra_info("socket"))
        except OSError:  # PermissionError, or a failed peer-credential lookup
            reason = "refused_unauthorized_peer"
        try:
            if reason == "subscription_busy":
                # Take the request off the socket first. Closing with unread
                # input resets the connection, and the peer would lose the refusal.
                with suppress(OSError, ValueError, TimeoutError, asyncio.TimeoutError):
                    await asyncio.wait_for(read_frame(reader), timeout=5)
                with suppress(OSError, TimeoutError, asyncio.TimeoutError):
                    writer.write(frame(BUSY))
                    await asyncio.wait_for(writer.drain(), timeout=1)
        finally:
            writer.close()
            _LOG.info("%s", json.dumps({"event": "subscription_request", "reason": reason,
                                        "elapsed_ms": int((time.monotonic() - start) * 1000)}))
            try:
                await asyncio.wait_for(writer.wait_closed(), timeout=1)
            except (OSError, TimeoutError, asyncio.TimeoutError):
                writer.transport.abort()

    async def _run(self, request: SubscriptionRequest, reader: asyncio.StreamReader) -> SubscriptionResult:
        budget = remaining(request.deadline_ns)
        cancelled = threading.Event()
        peer_closed = asyncio.create_task(reader.read(1))
        task = asyncio.create_task(asyncio.to_thread(self.execute, request, cancelled.is_set))
        try:
            done, _ = await asyncio.wait({peer_closed, task}, timeout=budget, return_when=asyncio.FIRST_COMPLETED)
            if peer_closed in done or task not in done:
                raise InterruptedError("subscription connection closed or deadline elapsed")
            return task.result()
        finally:
            cancelled.set()
            peer_closed.cancel()
            # Keep the slot until the shared CLI supervisor reaps its child.
            await asyncio.gather(peer_closed, task, return_exceptions=True)
