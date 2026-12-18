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
from collections.abc import Callable
from typing import NoReturn, Optional, Protocol, cast
from uuid import uuid4

from litellm import ModelResponse
from litellm.exceptions import BadRequestError, RateLimitError, ServiceUnavailableError
from litellm.llms.custom_llm import CustomLLM

from .subscription_wire import BUSY, MAX_FRAME_BYTES, VERSION, SubscriptionRequest, frame, read_frame, remaining

_PROVIDER = "krepis_subscription"


class _RateLimitInit(Protocol):
    def __call__(self, error: RateLimitError, *, message: str, llm_provider: str, model: str) -> None: ...


# LiteLLM leaves these three constructor parameters unannotated. This declares
# the keyword contract the window error relies on, in one place.
_rate_limit_init = cast(_RateLimitInit, getattr(RateLimitError, "__init__"))


def _window_error(model: str) -> RateLimitError:
    from litellm.proxy._types import ProxyException

    class WindowError(ProxyException, RateLimitError):
        def __init__(self) -> None:
            code = "subscription_window_exhausted"
            # ProxyException.__init__ is not called: in later releases its
            # super() call reaches RateLimitError without the provider
            # arguments. So every field the proxy's exception handler reads is
            # assigned here and never read back from the base, because which
            # of them RateLimitError sets varies across the supported LiteLLM
            # range (1.83 sets no headers; later releases set None).
            _rate_limit_init(self, message=code, llm_provider=_PROVIDER, model=model)
            self.openai_code = code
            self.code = "429"
            self.param = None
            self.headers = {}
            self.provider_specific_fields = None

        def to_dict(self) -> dict[str, object]:
            # The proxy uses .code for HTTP status. Its response hook keeps the
            # OpenAI error code independent, even on versions that conflate them.
            return {"message": self.message, "type": self.type, "param": self.param, "code": self.openai_code}

    return WindowError()


def _fail(code: str, model: str) -> NoReturn:
    if code == "subscription_window_exhausted":
        raise _window_error(model) from None
    # A definite refusal of this request (nothing ran) is a client error, not an outage.
    error_class = (BadRequestError if code in ("subscription_unsupported_request", "subscription_refused")
                   else ServiceUnavailableError)
    # Fixed error messages carry no CLI output.
    error = error_class(message=code, llm_provider=_PROVIDER, model=model)
    error.code = code
    raise error from None


def _prompt(messages: object, params: dict[str, object], model: str) -> str:
    supported_defaults: dict[str, object] = {"tools": [], "stream": False, "n": 1}
    if (not isinstance(messages, list) or not messages
            or any(key not in supported_defaults or value != supported_defaults[key]
                   for key, value in params.items() if value is not None)):
        _fail("subscription_unsupported_request", model)
    for item in cast("list[object]", messages):
        if not isinstance(item, dict):
            _fail("subscription_unsupported_request", model)
        message = cast("dict[object, object]", item)
        if (set(message) != {"role", "content"}
                or message["role"] not in ("system", "developer", "user", "assistant")
                or not isinstance(message["content"], str)):
            _fail("subscription_unsupported_request", model)
    # JSON quoting keeps ordered role boundaries unambiguous even when the
    # text contains delimiters or looks like another message.
    return ("Answer the conversation below as the assistant. Each message is a JSON object "
            "with its role and text. Return only the answer.\n"
            + json.dumps(messages, ensure_ascii=False, separators=(",", ":")))


async def _exchange(path: str, payload: bytes) -> dict[str, object]:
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

    # LiteLLM passes every argument by keyword. The parameters this provider
    # does not use are named only to keep the override compatible with CustomLLM.
    async def acompletion(
        self,
        model: str,
        messages: list[object],
        api_base: object,
        custom_prompt_dict: object,
        model_response: object,
        print_verbose: Callable[..., object],
        encoding: object,
        api_key: object,
        logging_obj: object,
        optional_params: dict[str, object],
        acompletion: object = None,
        litellm_params: object = None,
        logger_fn: object = None,
        headers: object = None,
        timeout: object = None,
        client: object = None,
    ) -> ModelResponse:
        # An unset or nonfinite timeout does not authorize an unbounded call.
        if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                or not math.isfinite(timeout) or timeout <= 0):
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
        if reply == BUSY:
            # Sent only before the worker admits a request, so nothing was sent upstream.
            _fail("subscription_unavailable", model)
        if reply.get("execution_id") != execution_id:
            _fail("subscription_outcome_unknown", model)
        error = reply.get("error")
        if error in ("subscription_window_exhausted", "subscription_unavailable",
                     "subscription_refused", "subscription_outcome_unknown"):
            _fail(str(error), model)
        receipt_id, served_model, text = reply.get("receipt_id"), reply.get("served_model"), reply.get("text")
        if (set(reply) != {"version", "execution_id", "receipt_id", "served_model", "text"}
                or not isinstance(receipt_id, str) or not receipt_id.strip()
                or not isinstance(served_model, str) or not served_model.strip()
                or not isinstance(text, str) or not text.strip()):
            _fail("subscription_outcome_unknown", model)
        return ModelResponse(
            model=served_model,
            choices=[{"index": 0, "finish_reason": "stop",
                      "message": {"role": "assistant", "content": text}}],
            hidden_params={"subscription_receipt_id": receipt_id},
        )

    def streaming(
        self,
        model: str,
        messages: list[object],
        api_base: object,
        custom_prompt_dict: object,
        model_response: object,
        print_verbose: Callable[..., object],
        encoding: object,
        api_key: object,
        logging_obj: object,
        optional_params: dict[str, object],
        acompletion: object = None,
        litellm_params: object = None,
        logger_fn: object = None,
        headers: object = None,
        timeout: object = None,
        client: object = None,
    ) -> NoReturn:
        _fail("subscription_unsupported_request", model)

    def astreaming(
        self,
        model: str,
        messages: list[object],
        api_base: object,
        custom_prompt_dict: object,
        model_response: object,
        print_verbose: Callable[..., object],
        encoding: object,
        api_key: object,
        logging_obj: object,
        optional_params: dict[str, object],
        acompletion: object = None,
        litellm_params: object = None,
        logger_fn: object = None,
        headers: object = None,
        timeout: object = None,
        client: object = None,
    ) -> NoReturn:
        # LiteLLM calls this without awaiting it, so the refusal raises at the call.
        _fail("subscription_unsupported_request", model)


subscription_provider = SubscriptionProvider()
