"""Build and check request payloads for Anthropic's ``messages.create()``.

:func:`build_messages_payload` and :func:`build_batches_request_params` return the
keyword arguments for a call and check them with :func:`validate_payload`, so a
request shape that the API always rejects fails before it is sent.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TypedDict, cast


class CacheControl(TypedDict):
    """A ``cache_control`` marker on a content block."""

    type: str


class SystemBlock(TypedDict, total=False):
    """A ``system`` content block, as the module builds it."""

    type: str
    text: str
    cache_control: CacheControl


class UserMessage(TypedDict):
    """A single-turn user message, as the module builds it."""

    role: str
    content: str


class WebSearchTool(TypedDict):
    """The ``web_search_20250305`` tool spec."""

    type: str
    name: str
    max_uses: int


class MessagesPayload(TypedDict, total=False):
    """Keyword arguments for ``client.messages.create()``, as built here.

    ``extra`` may replace any key with a value of another type, so only the keys
    that this module always writes keep their declared type.
    """

    system: list[SystemBlock]
    messages: list[UserMessage]


class BatchRequestParams(TypedDict, total=False):
    """``params`` of one ``client.messages.batches.create()`` request entry."""

    system: list[SystemBlock]
    messages: list[UserMessage]


class BatchRequestEntry(TypedDict):
    """One entry for ``client.messages.batches.create(requests=[...])``."""

    custom_id: str
    params: Mapping[str, object]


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


def _as_object_list(value: object) -> list[object] | None:
    """Return ``value`` as a list whose items are typed ``object``, or ``None``.

    Casting the list (not the entries) keeps a value of any shape still reachable
    for the ``isinstance`` tests that follow.
    """
    if not isinstance(value, list):
        return None
    return cast("list[object]", value)


def _as_object_mapping(value: object) -> Mapping[str, object] | None:
    """Return ``value`` as a string-keyed mapping, or ``None``."""
    if not isinstance(value, Mapping):
        return None
    return cast("Mapping[str, object]", value)


def _has_server_tool(tools: Mapping[str, object]) -> bool:
    raw = _as_object_list(tools.get("tools"))
    if not raw:
        return False
    for t in raw:
        tool = _as_object_mapping(t)
        if tool is None:
            continue
        tool_type = tool.get("type", "")
        if isinstance(tool_type, str) and any(
            tool_type.startswith(p) for p in SERVER_TOOL_PREFIXES
        ):
            return True
    return False


def _count_cache_breakpoints(payload: Mapping[str, object]) -> int:
    """Count the ``cache_control`` markers in ``system`` and in all messages.

    A marker counts against the limit also when its segment is too short to cache.
    """
    count = 0
    system = _as_object_list(payload.get("system")) or []
    for block in system:
        block_mapping = _as_object_mapping(block)
        if block_mapping is not None and "cache_control" in block_mapping:
            count += 1
    for msg in _as_object_list(payload.get("messages")) or []:
        message = _as_object_mapping(msg)
        if message is None:
            continue
        content = message.get("content")
        content_list = _as_object_list(content)
        if content_list is not None:
            for block in content_list:
                block_mapping = _as_object_mapping(block)
                if block_mapping is not None and "cache_control" in block_mapping:
                    count += 1
        else:
            content_mapping = _as_object_mapping(content)
            if content_mapping is not None and "cache_control" in content_mapping:
                count += 1
    return count


def ensure_message_breakpoint_spacing(
    messages: list[dict[str, object]],
    *,
    supports_explicit_breakpoints: bool = True,
) -> list[dict[str, object]]:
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
        content: object = msg.get("content")
        content_list = _as_object_list(content)
        if content_list is None:
            # Text content is one block and cannot carry a marker.
            content_mapping = _as_object_mapping(content)
            if content_mapping is not None:
                if "cache_control" in content_mapping:
                    blocks_since_breakpoint = 0
                else:
                    blocks_since_breakpoint += 1
            elif isinstance(content, str):
                blocks_since_breakpoint += 1
            continue

        for block in content_list:
            if not isinstance(block, dict):
                blocks_since_breakpoint += 1
                continue
            if "cache_control" in block:
                blocks_since_breakpoint = 0
                continue
            blocks_since_breakpoint += 1
            if (blocks_since_breakpoint >= _LOOKBACK_WINDOW
                    and (blocks_since_breakpoint - _LOOKBACK_WINDOW)
                    % _INTERMEDIATE_BREAKPOINT_INTERVAL == 0):
                block["cache_control"] = {"type": "ephemeral"}

    return messages


def validate_payload(payload: Mapping[str, object]) -> None:
    """Raise :exc:`PayloadInvariantError` on a payload that the API always rejects.

    - A server-side tool (:data:`SERVER_TOOL_PREFIXES`) together with a trailing
      assistant message.
    - More than :data:`MAX_CACHE_BREAKPOINTS` ``cache_control`` markers.
    """
    messages = _as_object_list(payload.get("messages")) or []

    if _has_server_tool(payload):
        last_role = None
        if messages:
            last = _as_object_mapping(messages[-1])
            if last is not None:
                role = last.get("role")
                if isinstance(role, str):
                    last_role = role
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
    tools: list[Mapping[str, object]] | None = None,
    cache_system: bool = True,
    extra: Mapping[str, object] | None = None,
) -> MessagesPayload:
    """Return checked keyword arguments for ``client.messages.create()``.

    Put text that changes per call into ``user_content``, so that the system
    prompt stays cacheable. ``cache_system`` marks the system block for prompt
    caching; pass ``False`` for a one-off call. ``extra`` is merged in last and
    can replace any field.

    Raises :exc:`PayloadInvariantError` on a shape that the API always rejects.
    """
    system_block: SystemBlock = {"type": "text", "text": system_prompt}
    if cache_system:
        system_block["cache_control"] = {"type": "ephemeral"}

    payload: dict[str, object] = {
        "model": model,
        "max_tokens": max_tokens,
        "system": [system_block],
        "messages": [{"role": "user", "content": user_content}],
    }
    if tools:
        payload["tools"] = list(tools)
    if extra:
        payload.update(extra)

    validate_payload(payload)
    return cast("MessagesPayload", payload)


def build_batches_request_params(
    *,
    custom_id: str,
    model: str,
    max_tokens: int,
    user_content: str,
    tools: list[Mapping[str, object]] | None = None,
    tool_choice: Mapping[str, object] | None = None,
    system_prompt: str | None = None,
    cache_system: bool = False,
    extra: Mapping[str, object] | None = None,
) -> BatchRequestEntry:
    """Return one entry for ``client.messages.batches.create(requests=[...])``.

    The result is ``{"custom_id": ..., "params": ...}``. ``custom_id`` must be
    unique within the batch. Without ``system_prompt`` there is no system block,
    and ``cache_system`` then has no effect. ``extra`` is merged in last and can
    replace any field.

    Raises :exc:`PayloadInvariantError` on a shape that the API always rejects.
    """
    params: dict[str, object] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": user_content}],
    }
    if system_prompt is not None:
        system_block: SystemBlock = {"type": "text", "text": system_prompt}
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
