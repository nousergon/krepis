"""LiteLLM's buffered text-only subscription provider.

LiteLLM is an optional dependency. The proxy imports this module only when
registering the provider. The proxy's deployment config owns the socket path.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import time
from typing import NoReturn, Optional
from uuid import uuid4

from litellm import BadRequestError, CustomLLM, ModelResponse, RateLimitError, ServiceUnavailableError

from .subscription_wire import MAX_FRAME_BYTES, VERSION, SubscriptionRequest, frame, read_frame, remaining

_PROVIDER = "krepis_subscription"


def _window_error(model: str) -> RateLimitError:
    from litellm.proxy._types import ProxyException

    class WindowError(ProxyException, RateLimitError):
        def __init__(self) -> None:
            code = "subscription_window_exhausted"
            RateLimitError.__init__(self, message=code, llm_provider=_PROVIDER, model=model)
            self.openai_code = code
            self.code = str(self.status_code)
            self.headers = self.headers or {}
            self.provider_specific_fields = None

        def to_dict(self) -> dict:
            # The proxy uses .code for HTTP status. Its response hook keeps the
            # OpenAI error code independent, even on versions that conflate them.
            return {**super().to_dict(), "code": self.openai_code}

    return WindowError()


def _fail(code: str, model: str) -> NoReturn:
    if code == "subscription_window_exhausted":
        raise _window_error(model) from None
    error_class = BadRequestError if code == "subscription_unsupported_request" else ServiceUnavailableError
    # Fixed error messages carry no CLI output.
    error = error_class(message=code, llm_provider=_PROVIDER, model=model)
    error.code = code
    raise error from None


def _prompt(messages: list, params: dict, model: str) -> str:
    supported_defaults = {"tools": [], "stream": False, "n": 1}
    if (not isinstance(messages, list) or not messages
            or any(key not in supported_defaults or value != supported_defaults[key]
                   for key, value in params.items() if value is not None)):
        _fail("subscription_unsupported_request", model)
    for message in messages:
        if (not isinstance(message, dict) or set(message) != {"role", "content"}
                or message["role"] not in ("system", "developer", "user", "assistant")
                or not isinstance(message["content"], str)):
            _fail("subscription_unsupported_request", model)
    # JSON quoting keeps ordered role boundaries unambiguous even when the
    # text contains delimiters or looks like another message.
    return ("Answer the conversation below as the assistant. Each message is a JSON object "
            "with its role and text. Return only the answer.\n"
            + json.dumps(messages, ensure_ascii=False, separators=(",", ":")))


async def _exchange(path: str, payload: bytes) -> dict:
    reader, writer = await asyncio.open_unix_connection(path, limit=MAX_FRAME_BYTES)
    try:
        writer.write(payload)
        await writer.drain()
        return await read_frame(reader)
    finally:
        # On timeout the worker may not be reading. Closing gracefully would
        # wait for its buffer to drain after the request budget has expired.
        writer.transport.abort()


class SubscriptionProvider(CustomLLM):
    def __init__(self, socket_path: Optional[str] = None) -> None:
        super().__init__()
        self.socket_path = socket_path

    async def acompletion(
        self, *, model: str, messages: list, optional_params: dict, timeout=None, **kwargs
    ) -> ModelResponse:
        # An unset or nonfinite timeout does not authorize an unbounded call.
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            _fail("subscription_unsupported_request", model)
        deadline = time.monotonic_ns() + int(timeout * 1e9)
        route_id = model.removeprefix(_PROVIDER + "/")
        execution_id = uuid4().hex
        request = {"version": VERSION, "route_id": route_id, "execution_id": execution_id,
                   "deadline_ns": deadline, "text": _prompt(messages, optional_params, model)}
        try:
            SubscriptionRequest.parse(request)
            payload = frame(request)
        except ValueError:
            _fail("subscription_unsupported_request", model)
        path = self.socket_path or os.getenv("KREPIS_SUBSCRIPTION_SOCKET")
        if not path or not os.path.isabs(path):
            _fail("subscription_unavailable", model)
        try:
            reply = await asyncio.wait_for(_exchange(path, payload), timeout=remaining(deadline))
        except (OSError, ValueError, TimeoutError, asyncio.TimeoutError):
            # A partial send has uncertain outcome. Never retry the socket.
            _fail("subscription_outcome_unknown", model)
        if reply.get("execution_id") != execution_id:
            _fail("subscription_outcome_unknown", model)
        if reply.get("error") in ("subscription_window_exhausted", "subscription_unavailable",
                                  "subscription_outcome_unknown"):
            _fail(reply["error"], model)
        if (set(reply) != {"version", "execution_id", "receipt_id", "served_model", "text"}
                or not all(isinstance(reply[field], str) and reply[field].strip()
                           for field in ("receipt_id", "served_model", "text"))):
            _fail("subscription_outcome_unknown", model)
        response = ModelResponse(
            model=reply["served_model"],
            choices=[{"index": 0, "finish_reason": "stop",
                      "message": {"role": "assistant", "content": reply["text"]}}],
        )
        response._hidden_params["subscription_receipt_id"] = reply["receipt_id"]
        return response

    def streaming(self, *, model: str, **kwargs):
        _fail("subscription_unsupported_request", model)

    async def astreaming(self, *, model: str, **kwargs):
        _fail("subscription_unsupported_request", model)
        yield  # LiteLLM consumes this method as an async iterator.


subscription_provider = SubscriptionProvider()
