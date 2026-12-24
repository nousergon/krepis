"""Build and check request payloads for Anthropic's ``messages.create()``.

:func:`build_messages_payload` and :func:`build_batches_request_params` return the
keyword arguments for a call and check them with :func:`validate_payload`, so a
request shape that the API always rejects fails before it is sent.
"""

from __future__ import annotations

from typing import Any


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


def _has_server_tool(tools: list[dict] | None) -> bool:
    if not tools:
        return False
    return any(
        any(t.get("type", "").startswith(p) for p in SERVER_TOOL_PREFIXES)
        for t in tools
    )


def _count_cache_breakpoints(payload: dict[str, Any]) -> int:
    """Count the ``cache_control`` markers in ``system`` and in all messages.

    A marker counts against the limit also when its segment is too short to cache.
    """
    count = 0
    for block in (payload.get("system") or []):
        if isinstance(block, dict) and "cache_control" in block:
            count += 1
    for msg in (payload.get("messages") or []):
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and "cache_control" in block:
                    count += 1
        elif isinstance(content, dict) and "cache_control" in content:
            count += 1
    return count


def ensure_message_breakpoint_spacing(
    messages: list[dict[str, Any]],
    *,
    supports_explicit_breakpoints: bool = True,
) -> list[dict[str, Any]]:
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
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            # Text content is one block and cannot carry a marker.
            if isinstance(content, dict) and "cache_control" in content:
                blocks_since_breakpoint = 0
            elif isinstance(content, dict):
                blocks_since_breakpoint += 1
            elif isinstance(content, str):
                blocks_since_breakpoint += 1
            continue

        for block in content:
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


def validate_payload(payload: dict[str, Any]) -> None:
    """Raise :exc:`PayloadInvariantError` on a payload that the API always rejects.

    - A server-side tool (:data:`SERVER_TOOL_PREFIXES`) together with a trailing
      assistant message.
    - More than :data:`MAX_CACHE_BREAKPOINTS` ``cache_control`` markers.
    """
    messages = payload.get("messages") or []
    tools = payload.get("tools") or []

    if _has_server_tool(tools):
        last_role = messages[-1]["role"] if messages else None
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
) -> dict[str, Any]:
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
    tools: list[dict] | None = None,
    cache_system: bool = True,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return checked keyword arguments for ``client.messages.create()``.

    Put text that changes per call into ``user_content``, so that the system
    prompt stays cacheable. ``cache_system`` marks the system block for prompt
    caching; pass ``False`` for a one-off call. ``extra`` is merged in last and
    can replace any field.

    Raises :exc:`PayloadInvariantError` on a shape that the API always rejects.
    """
    system_block: dict[str, Any] = {"type": "text", "text": system_prompt}
    if cache_system:
        system_block["cache_control"] = {"type": "ephemeral"}

    payload: dict[str, Any] = {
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
    return payload


def build_batches_request_params(
    *,
    custom_id: str,
    model: str,
    max_tokens: int,
    user_content: str,
    tools: list[dict] | None = None,
    tool_choice: dict[str, Any] | None = None,
    system_prompt: str | None = None,
    cache_system: bool = False,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return one entry for ``client.messages.batches.create(requests=[...])``.

    The result is ``{"custom_id": ..., "params": ...}``. ``custom_id`` must be
    unique within the batch. Without ``system_prompt`` there is no system block,
    and ``cache_system`` then has no effect. ``extra`` is merged in last and can
    replace any field.

    Raises :exc:`PayloadInvariantError` on a shape that the API always rejects.
    """
    params: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": user_content}],
    }
    if system_prompt is not None:
        system_block: dict[str, Any] = {"type": "text", "text": system_prompt}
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
