"""The custom provider's boundary with the local worker and LiteLLM."""
import asyncio
import socket
import time
import tempfile
import threading

import pytest

from krepis.subscription_wire import MAX_FRAME_BYTES, frame
from krepis.workload_admission import AdmissionRefused
from krepis.subscription_worker import SubscriptionResult, SubscriptionWindowExhausted, SubscriptionWorker


def test_litellm_custom_provider_keeps_verified_model_and_typed_refusal(monkeypatch):
    litellm = pytest.importorskip("litellm")
    from krepis.subscription_provider import SubscriptionProvider

    messages = [{"role": "user", "content": "hello"}]
    calls = []

    def execute(request, cancelled):
        calls.append(request)
        if len(calls) == 2:
            raise SubscriptionWindowExhausted
        if len(calls) == 3:
            raise AdmissionRefused("request exceeds profile bounds")
        if len(calls) == 4:
            raise RuntimeError("CLI died after launch")
        return SubscriptionResult("receipt", "observed-model", "answer")

    async def exercise(path):
        worker = SubscriptionWorker(execute, authorize_peer=lambda peer: None)
        server = await asyncio.start_unix_server(worker.handle, path=path, limit=MAX_FRAME_BYTES)
        provider = SubscriptionProvider(path)
        monkeypatch.setattr(litellm, "custom_provider_map",
                            [{"provider": "krepis_subscription", "custom_handler": provider}])
        from litellm.utils import custom_llm_setup

        custom_llm_setup()
        call = dict(model="krepis_subscription/fixture", messages=messages, timeout=10)
        try:
            result = await litellm.acompletion(**call, tools=[])
            assert result.model == "observed-model"
            assert result.choices[0].message.content == "answer"
            assert calls[0].route_id == "fixture"
            with pytest.raises(litellm.BadRequestError) as rejected:
                await litellm.acompletion(**call, tools=[{"type": "function", "function": {"name": "test"}}])
            assert rejected.value.code == "subscription_unsupported_request"
            with pytest.raises(litellm.RateLimitError) as quota:
                await litellm.acompletion(**call)
            # The proxy's handler uses .code for the HTTP status and
            # serializes to_dict() as the OpenAI envelope's error object.
            assert int(quota.value.code) == 429
            assert quota.value.headers == {}
            assert quota.value.to_dict()["code"] == "subscription_window_exhausted"
            # A definite refusal before any CLI ran and an uncertain execution
            # must stay distinct on the wire.
            with pytest.raises(litellm.BadRequestError) as refused:
                await litellm.acompletion(**call)
            assert refused.value.code == "subscription_refused"
            with pytest.raises(litellm.ServiceUnavailableError) as unknown:
                await litellm.acompletion(**call)
            assert unknown.value.code == "subscription_outcome_unknown"
            assert len(calls) == 4
        finally:
            server.close()
            await server.wait_closed()

    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        asyncio.run(exercise(f"{directory}/test.sock"))


def test_peer_disconnect_cancels_worker_before_releasing_slot():
    entered = threading.Event()
    stopped = threading.Event()

    def execute(request, cancelled):
        entered.set()
        for _ in range(100):
            if cancelled():
                stopped.set()
                raise InterruptedError
            stopped.wait(0.01)
        raise AssertionError("disconnect did not cancel execution")

    async def exercise():
        worker = SubscriptionWorker(execute, authorize_peer=lambda peer: None)
        left, right = socket.socketpair()
        reader, writer = await asyncio.open_connection(sock=left)
        _, client = await asyncio.open_connection(sock=right)
        handling = asyncio.create_task(worker.handle(reader, writer))
        client.write(frame({"version": 1, "route_id": "fixture", "execution_id": "a" * 32,
                            "deadline_ns": time.monotonic_ns() + 5_000_000_000, "text": "hello"}))
        await client.drain()
        assert await asyncio.to_thread(entered.wait, 2)
        client.close()
        await client.wait_closed()
        await asyncio.wait_for(handling, timeout=2)
        assert stopped.is_set()
        assert not worker.busy

    asyncio.run(exercise())


def test_busy_worker_refusal_maps_to_unavailable_not_outcome_unknown():
    # A busy worker admits nothing, so the caller may fall back safely. Closing
    # without a reply read as subscription_outcome_unknown, which forbids it.
    litellm = pytest.importorskip("litellm")
    from krepis.subscription_provider import SubscriptionProvider

    def execute(request, cancelled):
        raise AssertionError("a busy worker must not execute")

    async def exercise(path):
        worker = SubscriptionWorker(execute, authorize_peer=lambda peer: None)
        worker.busy = True
        server = await asyncio.start_unix_server(worker.handle, path=path, limit=MAX_FRAME_BYTES)
        try:
            with pytest.raises(litellm.ServiceUnavailableError) as refused:
                await SubscriptionProvider(path).acompletion(
                    model="krepis_subscription/fixture", messages=[{"role": "user", "content": "hello"}],
                    api_base=None, custom_prompt_dict={}, model_response=None, print_verbose=print,
                    encoding=None, api_key=None, logging_obj=None, optional_params={}, timeout=10)
            assert refused.value.code == "subscription_unavailable"
            assert worker.busy
        finally:
            server.close()
            await server.wait_closed()

    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        asyncio.run(exercise(f"{directory}/test.sock"))
