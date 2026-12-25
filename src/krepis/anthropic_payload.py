"""Build and check request payloads for Anthropic's ``messages.create()``.

:func:`build_messages_payload` and :func:`build_batches_request_params` return the
keyword arguments for a call and check them with :func:`validate_payload`, so a
request shape that the API always rejects fails before it is sent.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Literal, NotRequired, TypedDict, TypeVar, cast


# Type prefixes of the server-side tools. Their tool loop needs a conversation that
# ends on a user or tool_result turn, so the API rejects them together with a
# trailing assistant message (prefill).
SERVER_TOOL_PREFIXES: tuple[str, ...] = (
    "web_search_",
    "computer_use_",
    "bash_",
    "text_editor_",
)

# A cap against runaway cost: each search is billed, and a request without a cap can
# loop. It is above what a normal request needs.
DEFAULT_WEB_SEARCH_MAX_USES: int = 20

# API limit on ``cache_control`` markers per request, for every model.
MAX_CACHE_BREAKPOINTS: int = 4

# The API looks back at most this many content blocks for a cached prefix, so a
# longer conversation needs markers in between.
_LOOKBACK_WINDOW: int = 20
_INTERMEDIATE_BREAKPOINT_INTERVAL: int = 15


class PayloadInvariantError(ValueError):
    """A ``messages.create()`` payload has a shape that the API always rejects."""


class CacheControl(TypedDict):
    """A prompt-caching marker."""

    type: Literal["ephemeral"]


class TextBlock(TypedDict):
    """A ``system`` text block, with its optional cache marker."""

    type: Literal["text"]
    text: str
    cache_control: NotRequired[CacheControl]


class UserMessage(TypedDict):
    """The one user turn that the builders put in ``messages``."""

    role: Literal["user"]
    content: str


class WebSearchTool(TypedDict):
    """The ``web_search_20250305`` server-tool spec."""

    type: Literal["web_search_20250305"]
    name: str
    max_uses: int


class BatchRequest(TypedDict):
    """One entry of ``client.messages.batches.create(requests=[...])``."""

    custom_id: str
    params: dict[str, object]


_MessagesT = TypeVar("_MessagesT", bound="Iterable[object]")


def _iter_items(value: object) -> Iterable[object]:
    """``value`` as an iterable of objects; any other value raises the ``TypeError`` that iterating it raises."""
    if not isinstance(value, Iterable):
        raise TypeError(f"{type(value).__name__!r} object is not iterable")
    return cast("Iterable[object]", value)


def _has_server_tool(tools: object) -> bool:
    if not tools:
        return False
    for t in _iter_items(tools):
        if not isinstance(t, Mapping):
            raise AttributeError(f"{type(t).__name__!r} object has no attribute 'get'")
        tool_type = cast("Mapping[object, object]", t).get("type", "")
        if not isinstance(tool_type, str):
            raise AttributeError(f"{type(tool_type).__name__!r} object has no attribute 'startswith'")
        if any(tool_type.startswith(p) for p in SERVER_TOOL_PREFIXES):
            return True
    return False


def _has_cache_control(block: object) -> bool:
    return isinstance(block, dict) and "cache_control" in cast("dict[object, object]", block)


def _message_content(msg: object) -> object:
    return cast("dict[object, object]", msg).get("content") if isinstance(msg, dict) else None


def _count_cache_breakpoints(payload: Mapping[str, object]) -> int:
    """Count the ``cache_control`` markers in ``system`` and in all messages.

    A marker counts against the limit also when its segment is too short to cache.
    """
    count = 0
    for block in _iter_items(payload.get("system") or []):
        if _has_cache_control(block):
            count += 1
    for msg in _iter_items(payload.get("messages") or []):
        content = _message_content(msg)
        if isinstance(content, list):
            for block in cast("list[object]", content):
                if _has_cache_control(block):
                    count += 1
        elif _has_cache_control(content):
            count += 1
    return count


def ensure_message_breakpoint_spacing(
    messages: _MessagesT,
    *,
    supports_explicit_breakpoints: bool = True,
) -> _MessagesT:
    """Add ``cache_control`` markers to long ``messages`` and return them.

    The API finds a cached prefix only within :data:`_LOOKBACK_WINDOW` content
    blocks. A block gets a marker when that many blocks have passed without one,
    and then every :data:`_INTERMEDIATE_BREAKPOINT_INTERVAL` blocks.

    Changes the content blocks in place. Does nothing when
    ``supports_explicit_breakpoints`` is false. It does not check the limit of
    :data:`MAX_CACHE_BREAKPOINTS`; :func:`validate_payload` does.
    """
    if not supports_explicit_breakpoints:
        return messages

    blocks_since_breakpoint = 0
    for msg in messages:
        content = _message_content(msg)
        if not isinstance(content, list):
            # Text content is one block and cannot carry a marker.
            if _has_cache_control(content):
                blocks_since_breakpoint = 0
            elif isinstance(content, dict):
                blocks_since_breakpoint += 1
            elif isinstance(content, str):
                blocks_since_breakpoint += 1
            continue

        for item in cast("list[object]", content):
            if not isinstance(item, dict):
                blocks_since_breakpoint += 1
                continue
            block = cast("dict[object, object]", item)
            if "cache_control" in block:
                blocks_since_breakpoint = 0
                continue
            blocks_since_breakpoint += 1
            if (blocks_since_breakpoint >= _LOOKBACK_WINDOW
                    and (blocks_since_breakpoint - _LOOKBACK_WINDOW)
                    % _INTERMEDIATE_BREAKPOINT_INTERVAL == 0):
                block["cache_control"] = {"type": "ephemeral"}

    return messages


def _last_role(messages: object) -> object:
    """The ``role`` of the last message, or ``None`` when there are no messages."""
    if not messages:
        return None
    if not isinstance(messages, Sequence):
        raise TypeError(f"{type(messages).__name__!r} object is not subscriptable")
    last = cast("Sequence[object]", messages)[-1]
    if not isinstance(last, Mapping):
        raise TypeError(f"{type(last).__name__!r} object is not subscriptable")
    return cast("Mapping[object, object]", last)["role"]


def validate_payload(payload: Mapping[str, object]) -> None:
    """Raise :exc:`PayloadInvariantError` on a payload that the API always rejects.

    - A server-side tool (:data:`SERVER_TOOL_PREFIXES`) together with a trailing
      assistant message.
    - More than :data:`MAX_CACHE_BREAKPOINTS` ``cache_control`` markers.
    """
    messages: object = payload.get("messages") or []
    tools: object = payload.get("tools") or []

    if _has_server_tool(tools):
        last_role = _last_role(messages)
        if last_role == "assistant":
            raise PayloadInvariantError(
                "Anthropic payload invariant violated: server-side tools "
                "(types prefixed with any of "
                f"{SERVER_TOOL_PREFIXES}) cannot be combined with a "
                "trailing assistant message (prefill). The API rejects "
                "this with HTTP 400 'This model does not support "
                "assistant message prefill. The conversation must end "
                "with a user message.' Either drop the prefill or drop "
                "the server tool."
            )

    breakpoint_count = _count_cache_breakpoints(payload)
    if breakpoint_count > MAX_CACHE_BREAKPOINTS:
        raise PayloadInvariantError(
            f"Anthropic payload invariant violated: {breakpoint_count} "
            f"cache_control markers exceeds the hard API limit of "
            f"{MAX_CACHE_BREAKPOINTS}. The Anthropic Messages API "
            "rejects requests with more than 4 cache_control markers."
        )


def build_web_search_tool(
    *,
    max_uses: int = DEFAULT_WEB_SEARCH_MAX_USES,
    name: str = "web_search",
) -> WebSearchTool:
    """Return the ``web_search_20250305`` tool spec with a cap on searches."""
    return {
        "type": "web_search_20250305",
        "name": name,
        "max_uses": max_uses,
    }


def build_messages_payload(
    *,
    model: str,
    system_prompt: str,
    user_content: str,
    max_tokens: int,
    tools: Sequence[Mapping[str, object]] | None = None,
    cache_system: bool = True,
    extra: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Return checked keyword arguments for ``client.messages.create()``.

    Put text that changes per call into ``user_content``, so that the system
    prompt stays cacheable. ``cache_system`` marks the system block for prompt
    caching; pass ``False`` for a one-off call. ``extra`` is merged in last and
    can replace any field.

    Raises :exc:`PayloadInvariantError` on a shape that the API always rejects.
    """
    system_block: TextBlock = {"type": "text", "text": system_prompt}
    if cache_system:
        system_block["cache_control"] = {"type": "ephemeral"}

    messages: list[UserMessage] = [{"role": "user", "content": user_content}]
    payload: dict[str, object] = {
        "model": model,
        "max_tokens": max_tokens,
        "system": [system_block],
        "messages": messages,
    }
    if tools:
        payload["tools"] = list(tools)
    if extra:
        payload.update(extra)

    validate_payload(payload)
    return payload


def build_batches_request_params(
    *,
    custom_id: str,
    model: str,
    max_tokens: int,
    user_content: str,
    tools: Sequence[Mapping[str, object]] | None = None,
    tool_choice: Mapping[str, object] | None = None,
    system_prompt: str | None = None,
    cache_system: bool = False,
    extra: Mapping[str, object] | None = None,
) -> BatchRequest:
    """Return one entry for ``client.messages.batches.create(requests=[...])``.

    The result is ``{"custom_id": ..., "params": ...}``. ``custom_id`` must be
    unique within the batch. Without ``system_prompt`` there is no system block,
    and ``cache_system`` then has no effect. ``extra`` is merged in last and can
    replace any field.

    Raises :exc:`PayloadInvariantError` on a shape that the API always rejects.
    """
    messages: list[UserMessage] = [{"role": "user", "content": user_content}]
    params: dict[str, object] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    if system_prompt is not None:
        system_block: TextBlock = {"type": "text", "text": system_prompt}
        if cache_system:
            system_block["cache_control"] = {"type": "ephemeral"}
        params["system"] = [system_block]
    if tools:
        params["tools"] = list(tools)
    if tool_choice is not None:
        params["tool_choice"] = tool_choice
    if extra:
        params.update(extra)

    validate_payload(params)
    return {"custom_id": custom_id, "params": params}
