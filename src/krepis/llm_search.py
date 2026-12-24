"""Search events and citations of a grounded LLM response, in one format.

Anthropic's ``web_search`` tool returns the queries of the model and the URLs found.
OpenRouter's returns only citations, so it has no :class:`SearchEvent`.
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, TypedDict, cast


class SearchEvent(TypedDict):
    """One web search: the query of the model and the URLs it returned."""

    query: str
    urls: List[str]
    result_count: int
    error: Optional[str]


class Citation(TypedDict, total=False):
    """One source of a grounded response."""

    url: str
    title: Optional[str]
    snippet: Optional[str]


# ── Anthropic (server-side web_search tool) ──────────────────────────────


# ``Any``: callers pass SDK objects, stand-ins or dicts, read by attribute only.
def extract_anthropic_search_events(msg: Any) -> List[SearchEvent]:  # pyright: ignore[reportExplicitAny]
    """Return one :class:`SearchEvent` per search of an Anthropic message, in order.

    ``error`` is set when the search failed. ``urls`` is empty then, and also when
    the message has no result for the search.
    """
    tool_uses: dict[str, dict[str, str]] = {}
    results_by_id: dict[str, List[object]] = {}
    errors_by_id: dict[str, str] = {}
    order: List[str] = []

    blocks: List[object] = getattr(msg, "content", None) or []
    for block in blocks:
        btype = getattr(block, "type", None)
        if btype == "server_tool_use" and getattr(block, "name", None) == "web_search":
            block_id = getattr(block, "id", None)
            if block_id is None:
                continue
            inp: object = getattr(block, "input", None) or {}
            query = (
                cast("dict[str, str]", inp).get("query", "")
                if isinstance(inp, dict)
                else ""
            )
            tool_uses[block_id] = {"query": query}
            order.append(block_id)
        elif btype == "web_search_tool_result":
            tool_use_id = getattr(block, "tool_use_id", None)
            if tool_use_id is None:
                continue
            content = getattr(block, "content", None)
            if isinstance(content, list):
                results_by_id[tool_use_id] = cast("List[object]", content)
            else:
                err_code = getattr(content, "error_code", None)
                errors_by_id[tool_use_id] = err_code or str(content)

    out: List[SearchEvent] = []
    for block_id in order:
        info = tool_uses[block_id]
        results = results_by_id.get(block_id, [])
        urls: List[str] = []
        for r in results:
            url = getattr(r, "url", None)
            if isinstance(url, str):
                urls.append(url)
        out.append(
            SearchEvent(
                query=info["query"],
                urls=urls,
                result_count=len(urls),
                error=errors_by_id.get(block_id),
            )
        )
    return out


def extract_anthropic_citations(msg: Any) -> List[Citation]:  # pyright: ignore[reportExplicitAny]
    """Return every search result of an Anthropic message as a :class:`Citation`."""
    citations: List[Citation] = []
    blocks: List[object] = getattr(msg, "content", None) or []
    for block in blocks:
        if getattr(block, "type", None) != "web_search_tool_result":
            continue
        content = getattr(block, "content", None)
        if not isinstance(content, list):
            continue
        for r in cast("List[object]", content):
            url = getattr(r, "url", None)
            if not isinstance(url, str):
                continue
            citations.append(
                Citation(url=url, title=getattr(r, "title", None), snippet=None)
            )
    return citations


def final_text_after_last_tool(content: Any) -> str:  # pyright: ignore[reportExplicitAny]
    """Return only the text that the model wrote after its last tool use.

    The text before and between searches is narration. Without any text after the
    last tool use, all text is returned, so that an answer is never lost.
    """
    blocks = list(content or [])
    last_tool_idx = -1
    for i, block in enumerate(blocks):
        if getattr(block, "type", None) != "text":
            last_tool_idx = i
    tail = "\n\n".join(
        getattr(b, "text", "")
        for b in blocks[last_tool_idx + 1 :]
        if getattr(b, "type", None) == "text"
    ).strip()
    if tail:
        return tail
    return "\n\n".join(
        getattr(b, "text", "")
        for b in blocks
        if getattr(b, "type", None) == "text"
    ).strip()


# ── OpenRouter (openrouter:web_search server tool) ────────────────────────


def extract_openrouter_citations(completion: Any) -> List[Citation]:  # pyright: ignore[reportExplicitAny]
    """Return the ``url_citation`` annotations of an OpenRouter completion."""
    choices: List[object] = getattr(completion, "choices", None) or []
    if not choices:
        return []
    message = getattr(choices[0], "message", None)
    annotations: List[object] = getattr(message, "annotations", None) or []

    citations: List[Citation] = []
    for ann in annotations:
        get: Callable[[str], object]
        if isinstance(ann, dict):
            ann_dict = cast("dict[str, object]", ann)
            ann_type = ann_dict.get("type")
            payload_dict = cast(
                "dict[str, object]", ann_dict.get("url_citation") or {}
            )
            get = payload_dict.get
        else:
            ann_type = getattr(ann, "type", None)
            payload = getattr(ann, "url_citation", None)
            if payload is None:
                continue

            def _attr_get(key: str, _payload: object = payload) -> object:
                return getattr(_payload, key, None)

            get = _attr_get
        if ann_type != "url_citation":
            continue
        url = get("url")
        if not isinstance(url, str):
            continue
        citations.append(
            Citation(
                url=url,
                title=cast(Optional[str], get("title")),
                snippet=cast(Optional[str], get("content")),
            )
        )
    return citations
