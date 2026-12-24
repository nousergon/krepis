"""One trace record per LLM call (``llm_trace.v1``), with its source citations.

A row says what the model saw, what it answered and which sources it used:

- OpenTelemetry GenAI attribute names (``gen_ai.*``) and W3C trace-context ids, so
  that the calls of one run form one trace;
- latency and routing facts;
- content as sha256 references to blobs, never inline;
- ``citations``: every source in the prompt, with a stable id, the sha256 of the
  injected text and its character offsets in the prompt.

Citations are computed, not judged by a model. :func:`render_sources` records hashes
and offsets while it builds the prompt, and :func:`cited_cids` parses the ``[cid]``
markers in the answer.

The record builder is pure: clock and ids are parameters. :mod:`krepis.trace_sink`
writes the rows.
"""

from __future__ import annotations

import hashlib
import html
import json
import logging
import os
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from krepis.llm_config import ROUTER_EDGE_PROVIDER

logger = logging.getLogger(__name__)

__all__ = [
    "TRACE_SCHEMA_VERSION",
    "EXTENSION_NAMESPACE",
    "row_extension",
    "TRACE_ID_ENV_VAR",
    "TRACEPARENT_ENV_VAR",
    "CAPTURE_ENV_VAR",
    "CAPTURE_FULL",
    "CAPTURE_HASH_ONLY",
    "SOURCE_KINDS",
    "CITATION_INSTRUCTION",
    "TraceBlob",
    "TraceContext",
    "SourceBlock",
    "RenderedSource",
    "RenderedSources",
    "render_sources",
    "bind_sources",
    "cited_cids",
    "canonical_json_bytes",
    "sha256_hex",
    "new_span_id",
    "derive_trace_id",
    "resolve_trace_context",
    "resolve_capture_mode",
    "build_trace_record",
    "usage_unreported",
    "isoformat_utc",
    "emission_failures",
    "record_emission_failure",
]

#: Version of a row. A change to the meaning of a field needs a new version.
TRACE_SCHEMA_VERSION = "llm_trace.v1"

#: Namespace of every field that OpenTelemetry does not define.
EXTENSION_NAMESPACE = "krepis"

#: A W3C trace id set by an orchestrator, so that all calls of its run share a trace.
TRACE_ID_ENV_VAR = "KREPIS_TRACE_ID"
#: The W3C ``traceparent`` as an environment variable. It wins over
#: :data:`TRACE_ID_ENV_VAR`, because it also names the parent span.
TRACEPARENT_ENV_VAR = "TRACEPARENT"
#: ``full`` (default) or ``hash_only``. ``hash_only`` keeps hashes and citations but no
#: content, for text that must not be retained.
CAPTURE_ENV_VAR = "KREPIS_TRACE_CAPTURE"

CAPTURE_FULL = "full"
CAPTURE_HASH_ONLY = "hash_only"
_CAPTURE_MODES = frozenset({CAPTURE_FULL, CAPTURE_HASH_ONLY})

#: Allowed kinds of a source. Closed, so that readers can join on it.
SOURCE_KINDS = frozenset(
    {"rag_chunk", "web", "s3_object", "artifact", "metric", "doc"}
)

#: Text that a caller can add to its prompt, so that the model cites sources in the
#: form that :func:`cited_cids` parses. It is never added automatically.
CITATION_INSTRUCTION = (
    "When a statement relies on a source, cite it inline by its cid in "
    "square brackets, for example [c1] or [c1, c3]."
)

#: The normalized message list is ``[system, user]``; sources are always in the user
#: message.
USER_MESSAGE_INDEX = 1

_CID_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")
_CITE_MARKER_RE = re.compile(
    r"\[\s*([A-Za-z0-9_.\-]{1,64}(?:\s*,\s*[A-Za-z0-9_.\-]{1,64})*)\s*\]"
)
_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
_HEX16_RE = re.compile(r"^[0-9a-f]{16}$")
_TRACEPARENT_RE = re.compile(
    r"^([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$"
)

# ── emission-failure counter ───────────────────────────────────────────────

_failure_count = 0
_FAILURES_LOCK = threading.Lock()


def record_emission_failure() -> int:
    """Count one trace-emission failure. Returns the new process total."""
    global _failure_count
    with _FAILURES_LOCK:
        _failure_count += 1
        return _failure_count


def emission_failures() -> int:
    """Return how many trace records this process failed to build or write.

    A failure never raises into the LLM call; it shows up here, in an ERROR log
    line and in ``LLMResult.trace_emission_error``.
    """
    with _FAILURES_LOCK:
        return _failure_count


# ── hashing and ids ────────────────────────────────────────────────────────


@dataclass(frozen=True)
class TraceBlob:
    """One content-addressed body: the bytes whose sha256 is its address."""

    data: bytes
    media_type: str


def canonical_json_bytes(obj: object) -> bytes:
    """Return the serialization that every content hash is taken over.

    Sorted keys, no extra whitespace, UTF-8. Values that JSON cannot represent
    become their ``str()``.
    """
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")


def sha256_hex(data: object) -> str:
    """sha256 of ``data`` (``str`` is UTF-8 encoded), as lowercase hex."""
    if isinstance(data, str):
        return hashlib.sha256(data.encode("utf-8")).hexdigest()
    if isinstance(data, bytes):
        return hashlib.sha256(data).hexdigest()
    if isinstance(data, bytearray):
        return hashlib.sha256(bytes(data)).hexdigest()
    if isinstance(data, memoryview):
        return hashlib.sha256(data.tobytes()).hexdigest()
    raise TypeError(f"sha256_hex expects str or bytes; got {type(data).__name__}")


def new_span_id(rand: Callable[[int], bytes] = os.urandom) -> str:
    """A fresh W3C span id: 16 lowercase hex, never all zeros."""
    while True:
        value = rand(8).hex()
        if value != "0" * 16:
            return value


def derive_trace_id(run_id: str) -> str:
    """Return a W3C trace id derived from ``run_id``.

    All processes of a run get the same id without passing it on.
    """
    value = hashlib.sha256(f"krepis-trace:{run_id}".encode("utf-8")).hexdigest()[:32]
    return value if value != "0" * 32 else "0" * 31 + "1"


@dataclass(frozen=True)
class TraceContext:
    """Where one call sits: its trace, its parent span, and its run."""

    trace_id: str
    parent_span_id: Optional[str] = None
    run_id: Optional[str] = None
    #: Origin of ``trace_id``: ``traceparent``, ``env``, ``run_id`` or ``random``.
    source: str = "random"


def resolve_trace_context(
    run_id: Optional[str] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
    rand: Callable[[int], bytes] = os.urandom,
) -> TraceContext:
    """Return the trace context for one call.

    Order: a valid ``TRACEPARENT``, a valid ``KREPIS_TRACE_ID``, an id derived from
    ``run_id``, a random id. A malformed value is logged and ignored.
    """
    env = os.environ if environ is None else environ
    traceparent = (env.get(TRACEPARENT_ENV_VAR) or "").strip().lower()
    if traceparent:
        match = _TRACEPARENT_RE.match(traceparent)
        if (
            match
            and match.group(1) != "ff"
            and match.group(2) != "0" * 32
            and match.group(3) != "0" * 16
        ):
            return TraceContext(
                trace_id=match.group(2),
                parent_span_id=match.group(3),
                run_id=run_id,
                source="traceparent",
            )
        logger.warning(
            "llm trace: ignoring malformed %s=%r (W3C traceparent expected)",
            TRACEPARENT_ENV_VAR, traceparent,
        )
    explicit = (env.get(TRACE_ID_ENV_VAR) or "").strip().lower()
    if explicit:
        if _HEX32_RE.match(explicit) and explicit != "0" * 32:
            return TraceContext(trace_id=explicit, run_id=run_id, source="env")
        logger.warning(
            "llm trace: ignoring malformed %s=%r (32 lowercase hex expected)",
            TRACE_ID_ENV_VAR, explicit,
        )
    if run_id:
        return TraceContext(
            trace_id=derive_trace_id(run_id), run_id=run_id, source="run_id"
        )
    while True:
        value = rand(16).hex()
        if value != "0" * 32:
            return TraceContext(trace_id=value, run_id=None, source="random")


def resolve_capture_mode(environ: Optional[Mapping[str, str]] = None) -> str:
    """Return the capture mode from :data:`CAPTURE_ENV_VAR`.

    An unknown value means ``hash_only``, so that a typo does not retain content.
    """
    env = os.environ if environ is None else environ
    raw = (env.get(CAPTURE_ENV_VAR) or "").strip().lower()
    if not raw:
        return CAPTURE_FULL
    if raw in _CAPTURE_MODES:
        return raw
    logger.warning(
        "llm trace: unknown %s=%r — using %r (the restrictive mode)",
        CAPTURE_ENV_VAR, raw, CAPTURE_HASH_ONLY,
    )
    return CAPTURE_HASH_ONLY


def isoformat_utc(moment: datetime) -> str:
    """Format a datetime as ``YYYY-MM-DDTHH:MM:SS.mmmZ``; a naive one is taken as UTC."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    moment = moment.astimezone(timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


# ── sources ────────────────────────────────────────────────────────────────


def _external(value: object) -> object:
    """Return ``value`` with its declared type widened to ``object``.

    ``SourceBlock`` fields are typed ``str`` because that is what a caller passes,
    but :meth:`SourceBlock.from_mapping` fills them from a mapping of data that
    comes from outside this module. The three fields it guards are therefore
    tested with ``isinstance`` rather than trusted.
    """
    return value


@dataclass(frozen=True)
class SourceBlock:
    """One source that a caller puts into a prompt.

    Args:
        cid: The id that the model cites (``c1``). Unique per call; letters, digits
            and ``_ . -``; at most 64 characters.
        kind: One of :data:`SOURCE_KINDS`.
        source_id: The stable id of the source in its own store, such as a chunk
            id, an object key or a URL.
        text: The exact text that the model reads. Its sha256 is recorded.
        document_id: The parent document, when the source is a part of one.
        uri: Where a person can find it.
        version: The version of the source.
        retrieval: How it was found: ``method``, ``rank``, ``score``,
            ``rerank_score``, ``query_sha256``, ``retrieved_at``.
        meta: Anything else, JSON-serializable.
    """

    cid: str
    kind: str
    source_id: str
    text: str
    document_id: Optional[str] = None
    uri: Optional[str] = None
    version: Optional[str] = None
    retrieval: Optional[Mapping[str, object]] = None
    meta: Optional[Mapping[str, object]] = None

    def __post_init__(self) -> None:
        # Each of these three can arrive from `from_mapping`, that is from data
        # outside this module, so it is widened here and tested before use.
        cid = _external(self.cid)
        if not isinstance(cid, str) or not _CID_RE.match(cid):
            raise ValueError(
                f"SourceBlock.cid must match {_CID_RE.pattern}; got {self.cid!r}"
            )
        if self.kind not in SOURCE_KINDS:
            raise ValueError(
                f"SourceBlock.kind must be one of {sorted(SOURCE_KINDS)}; "
                f"got {self.kind!r}"
            )
        source_id = _external(self.source_id)
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("SourceBlock.source_id must be a non-empty string")
        text = _external(self.text)
        if not isinstance(text, str):
            raise ValueError("SourceBlock.text must be a string")

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "SourceBlock":
        """Build a block from a mapping; raises ``ValueError`` for an unknown key."""
        known = {
            "cid", "kind", "source_id", "text", "document_id", "uri",
            "version", "retrieval", "meta",
        }
        unknown = sorted(set(value) - known)
        if unknown:
            raise ValueError(f"SourceBlock.from_mapping: unknown keys {unknown}")
        fields: Dict[str, object] = dict(value)
        # `value` is external data: every key is known and `__post_init__`
        # validates the fields it guards, while a value it does not guard
        # (an optional field, say) is accepted today and stays accepted.
        return cls(**fields)  # pyright: ignore[reportArgumentType]


@dataclass(frozen=True)
class RenderedSource:
    """A source and the place of its text in the prompt."""

    block: SourceBlock
    content_sha256: str
    char_start: int
    char_end: int


@dataclass(frozen=True)
class RenderedSources:
    """The rendered source section and each source's offsets within it."""

    text: str
    sources: Tuple[RenderedSource, ...] = field(default_factory=tuple)


def _open_tag(block: SourceBlock) -> str:
    return f'<source cid="{html.escape(block.cid, quote=True)}">\n'


_CLOSE_TAG = "\n</source>"


def render_sources(
    blocks: Iterable[SourceBlock | Mapping[str, object]], *,
    separator: str = "\n\n",
) -> RenderedSources:
    """Render sources into one prompt section, with hashes and offsets.

    Each source becomes ``<source cid="c1">\\n{text}\\n</source>`` with its text
    unchanged. ``[char_start, char_end)`` are string indices into
    :attr:`RenderedSources.text`.

    Accepts :class:`SourceBlock` objects or mappings. Raises ``ValueError`` for a
    repeated ``cid``.
    """
    parts: List[str] = []
    rendered: List[RenderedSource] = []
    seen: set[str] = set()
    cursor = 0
    for index, raw in enumerate(blocks):
        block = raw if isinstance(raw, SourceBlock) else SourceBlock.from_mapping(raw)
        if block.cid in seen:
            raise ValueError(f"render_sources: duplicate cid {block.cid!r}")
        seen.add(block.cid)
        if index:
            parts.append(separator)
            cursor += len(separator)
        head = _open_tag(block)
        start = cursor + len(head)
        end = start + len(block.text)
        parts.append(head + block.text + _CLOSE_TAG)
        cursor = end + len(_CLOSE_TAG)
        rendered.append(
            RenderedSource(
                block=block,
                content_sha256=sha256_hex(block.text),
                char_start=start,
                char_end=end,
            )
        )
    return RenderedSources(text="".join(parts), sources=tuple(rendered))


def bind_sources(
    user_content: str, sources: object
) -> Tuple[str, Tuple[RenderedSource, ...]]:
    """Put ``sources`` into ``user_content``; return the text and its sources.

    - ``None`` or empty: the text is unchanged.
    - A sequence of :class:`SourceBlock` or mappings: rendered and placed before
      the text.
    - A :class:`RenderedSources` that the caller has already put into the text: it
      must occur exactly once, otherwise ``ValueError``.

    The offsets are relative to the returned text.
    """
    if sources is None:
        return user_content, ()
    if isinstance(sources, RenderedSources):
        if not sources.sources:
            return user_content, ()
        count = user_content.count(sources.text)
        if count != 1:
            raise ValueError(
                f"sources: the rendered source section occurs {count} times in "
                f"user_content; it must occur exactly once for its offsets to "
                f"be exact. Embed RenderedSources.text in the prompt verbatim, "
                f"once."
            )
        base = user_content.index(sources.text)
        return user_content, tuple(
            RenderedSource(
                block=s.block,
                content_sha256=s.content_sha256,
                char_start=base + s.char_start,
                char_end=base + s.char_end,
            )
            for s in sources.sources
        )
    if isinstance(sources, (str, bytes)) or not isinstance(sources, Sequence):
        raise TypeError(
            "sources must be None, a sequence of SourceBlock, or RenderedSources"
        )
    if not sources:
        return user_content, ()
    rendered = render_sources(sources)
    prefix = rendered.text + "\n\n"
    return prefix + user_content, rendered.sources


def cited_cids(text: str, known: Iterable[str]) -> List[str]:
    """Return the ``known`` cids that ``text`` cites as ``[cid]``, in order.

    Other markers are ignored: ``[1]`` can be a list number.
    """
    known_set = set(known)
    found: List[str] = []
    for match in _CITE_MARKER_RE.finditer(text or ""):
        for cid in match.group(1).split(","):
            cid = cid.strip()
            if cid in known_set and cid not in found:
                found.append(cid)
    return found


# ── the record ─────────────────────────────────────────────────────────────


def usage_unreported(usage: object) -> bool:
    """Return True if ``usage`` has no complete count, so its zeros are unknown.

    Accepts a provider's usage block or a :class:`krepis.llm.LLMUsage`. A block is
    complete with an input and an output count, zero included. An accumulated
    usage with no attempt and no tokens is not.
    """
    if usage is None or getattr(usage, "usage_unknown", None) is True:
        return True
    if getattr(usage, "attempts", None) == 0:
        return not (getattr(usage, "input_tokens", 0) or getattr(usage, "output_tokens", 0))
    return not any(
        getattr(usage, given, None) is not None and getattr(usage, made, None) is not None
        for given, made in (
            ("input_tokens", "output_tokens"),
            ("prompt_tokens", "completion_tokens"),
        )
    )


def _usage_fields(usage: object) -> Tuple[Dict[str, object], Dict[str, object]]:
    def _get(name: str) -> int:
        try:
            return int(getattr(usage, name, 0) or 0)
        except (TypeError, ValueError):
            return 0

    gen_ai: Dict[str, object] = {
        "usage.input_tokens": _get("input_tokens"),
        "usage.output_tokens": _get("output_tokens"),
        "usage.cache_read.input_tokens": _get("cache_read_tokens"),
        "usage.cache_creation.input_tokens": _get("cache_create_tokens"),
    }
    extension: Dict[str, object] = {
        "reasoning_tokens": _get("reasoning_tokens"),
        "attempts": _get("attempts"),
        "budget_escalations": _get("budget_escalations"),
        "web_search_requests": _get("web_search_requests"),
        "usage_unknown": usage_unreported(usage),
    }
    return gen_ai, extension


def _json_body(value: object) -> object:
    """Return ``value`` with its declared type widened to ``object``.

    ``result.data`` comes from a client outside this module, and
    :func:`canonical_json_bytes` serializes whatever it holds.
    """
    return value


def _output_body(result: object) -> Dict[str, object]:
    body: Dict[str, object] = {"text": getattr(result, "text", "")}
    data = getattr(result, "data", None)
    if data is not None and hasattr(result, "structured_output_rung"):
        body["data"] = data
    web = getattr(result, "citations", None)
    if web:
        body["web_citations"] = [dict(c) for c in web]
    return body


def _source_entry(
    rendered: RenderedSource, cited: Iterable[str]
) -> Dict[str, object]:
    block = rendered.block
    return {
        "cid": block.cid,
        "kind": block.kind,
        "source_id": block.source_id,
        "document_id": block.document_id,
        "uri": block.uri,
        "version": block.version,
        "content_sha256": rendered.content_sha256,
        "span": {
            "message_index": USER_MESSAGE_INDEX,
            "char_start": rendered.char_start,
            "char_end": rendered.char_end,
        },
        "retrieval": dict(block.retrieval) if block.retrieval else None,
        "meta": dict(block.meta) if block.meta else None,
        "cited_in_output": block.cid in set(cited),
    }


def build_trace_record(
    result: object,
    *,
    callsite_id: str,
    context: TraceContext,
    span_id: str,
    started_at: datetime,
    ended_at: datetime,
    duration_ms: float,
    request_model: str,
    sources: Sequence[RenderedSource] = (),
    system: object = None,
    subject: Optional[Mapping[str, object]] = None,
    prompt_id: Optional[str] = None,
    prompt_version: Optional[str] = None,
    capture: str = CAPTURE_FULL,
    capture_reason: Optional[str] = None,
    library_version: Optional[str] = None,
    error: Optional[BaseException] = None,
) -> Tuple[Dict[str, object], Dict[str, TraceBlob]]:
    """Build one ``llm_trace.v1`` row and the blobs it refers to.

    Returns ``(row, blobs)``; ``blobs`` maps sha256 to :class:`TraceBlob` and is
    empty under ``hash_only``. The function is pure.

    The top level holds what OpenTelemetry and W3C define. Everything else is
    under the ``krepis`` namespace.

    **Failed calls** are traced with ``error``; ``result`` then carries the request
    as far as it was built. ``error.message`` is left out when the DLP scan blocked
    or failed, and under ``hash_only``, because an exception can quote the prompt
    or the output.

    **Content is kept only when it was scanned and passed.** With a
    ``dlp_verdict`` other than ``"ok"`` the row becomes ``hash_only``. The client
    blocks a request and never rewrites it, so ``dlp.redactions`` is empty. A proxy
    further along can redact without this module knowing, hence
    ``proxy_redaction: "unknown"``.

    Raises ``ValueError`` for a malformed ``span_id`` or an unknown ``capture``.
    """
    if not _HEX16_RE.match(span_id or ""):
        raise ValueError(f"span_id must be 16 lowercase hex; got {span_id!r}")
    if capture not in _CAPTURE_MODES:
        raise ValueError(f"capture must be one of {sorted(_CAPTURE_MODES)}")

    dlp_verdict = getattr(result, "dlp_verdict", None)
    if capture == CAPTURE_FULL and dlp_verdict != "ok":
        capture = CAPTURE_HASH_ONLY
        capture_reason = f"dlp_verdict={dlp_verdict}"
    elif capture == CAPTURE_HASH_ONLY and not capture_reason:
        capture_reason = "configured"

    raw_request = _external(getattr(result, "raw_request", None) or {})
    request_bytes = canonical_json_bytes(raw_request)
    # A call that failed before the transport sent nothing.
    input_sha = sha256_hex(request_bytes) if (raw_request or error is None) else None
    output_bytes = canonical_json_bytes(_output_body(result)) if error is None else None
    output_sha = sha256_hex(output_bytes) if output_bytes is not None else None
    system_sha = sha256_hex(system) if isinstance(system, str) else None

    blobs: Dict[str, TraceBlob] = {}
    if capture == CAPTURE_FULL:
        if input_sha is not None:
            blobs[input_sha] = TraceBlob(request_bytes, "application/json")
        if output_sha is not None and output_bytes is not None:
            blobs[output_sha] = TraceBlob(output_bytes, "application/json")
        for rendered in sources:
            blobs[rendered.content_sha256] = TraceBlob(
                rendered.block.text.encode("utf-8"), "text/plain; charset=utf-8"
            )

    known = [s.block.cid for s in sources]
    scan_text = getattr(result, "text", "") or ""
    structured = _json_body(getattr(result, "data", None))
    if structured:
        scan_text += "\n" + canonical_json_bytes(structured).decode("utf-8")
    cited = cited_cids(scan_text, known)
    citations: List[Dict[str, object]] = [_source_entry(s, cited) for s in sources]

    # Web citations come from the answer, not from the prompt, so they have no span.
    for index, web in enumerate(getattr(result, "citations", None) or [], start=1):
        url = (web or {}).get("url") or ""
        snippet = (web or {}).get("snippet")
        snippet_sha = sha256_hex(snippet) if isinstance(snippet, str) else None
        if isinstance(snippet, str) and snippet_sha and capture == CAPTURE_FULL:
            blobs[snippet_sha] = TraceBlob(
                snippet.encode("utf-8"), "text/plain; charset=utf-8"
            )
        citations.append(
            {
                "cid": f"web{index}",
                "kind": "web",
                "source_id": url,
                "document_id": None,
                "uri": url or None,
                "version": None,
                "content_sha256": snippet_sha,
                "span": None,
                "retrieval": {"method": "web_search"},
                "meta": {"title": (web or {}).get("title")},
                "cited_in_output": True,
            }
        )

    gen_usage, usage_ext = _usage_fields(getattr(result, "usage", None))
    if input_sha is None:
        usage_ext["usage_unknown"] = False  # nothing was sent: a true zero
    finish = getattr(result, "finish_reason", None)
    max_tokens = raw_request.get("max_tokens") if isinstance(raw_request, dict) else None
    response_id = getattr(result, "response_id", None)
    provider = getattr(result, "provider", None)
    gen_ai: Dict[str, object] = {
        "operation.name": "chat",
        "provider.name": provider,
        "request.model": request_model,
        "request.max_tokens": max_tokens,
        "response.model": getattr(result, "model", None),
        "response.id": response_id,
        "response.finish_reasons": [finish] if finish else [],
    }
    gen_ai.update(gen_usage)

    error_entry: Optional[Dict[str, Optional[str]]] = None
    if error is not None:
        message: Optional[str] = str(error)[:500]
        if dlp_verdict in ("dlp_block", "scan_error"):
            message = None  # a DLP reason may quote what it matched
        elif capture == CAPTURE_HASH_ONLY:
            # So can any exception text quote the prompt or the output.
            message = None
        error_entry = {"type": type(error).__name__, "message": message}

    extension: Dict[str, object] = {
        "callsite_id": callsite_id,
        "run_id": context.run_id,
        "trace_id_source": context.source,
        "subject": dict(subject) if subject else None,
        "usage": usage_ext,
        "route": {
            "registry_id": getattr(result, "registry_id", None),
            # `default` when the model declares no levels.
            "thinking_level": getattr(result, "thinking_level", None),
            "served_deployment": getattr(result, "served_deployment", None),
            "served_provider": getattr(result, "served_provider", None),
            "fallback_used": getattr(result, "fallback_used", False),
            # LiteLLM keys its spend log on the response id.
            "edge_request_id": (
                response_id if provider == ROUTER_EDGE_PROVIDER else None
            ),
            "streamed": bool(getattr(result, "streamed", False)),
            "stream_chunks": int(getattr(result, "stream_chunks", 0) or 0),
            "dropped_params": list(getattr(result, "dropped_params", None) or []),
            "structured_output_rung": getattr(result, "structured_output_rung", None),
        },
        "prompt": {
            "template_id": prompt_id,
            "template_version": prompt_version,
            "system_sha256": system_sha,
        },
        "content": {
            "capture": capture,
            "capture_reason": capture_reason,
            "input_sha256": input_sha,
            "output_sha256": output_sha,
            "media_type": "application/json",
        },
        "citations": citations,
        "dlp": {
            "verdict": dlp_verdict,
            "redactions": [],
            "proxy_redaction": "unknown",
        },
        "code": {"krepis": library_version},
    }
    row: Dict[str, object] = {
        "schema_version": TRACE_SCHEMA_VERSION,
        "trace_id": context.trace_id,
        "span_id": span_id,
        "parent_span_id": context.parent_span_id,
        "started_at": isoformat_utc(started_at),
        "ended_at": isoformat_utc(ended_at),
        "duration_ms": round(float(duration_ms), 3),
        "gen_ai": gen_ai,
        "error": error_entry,
        EXTENSION_NAMESPACE: extension,
    }
    return row, blobs


def row_extension(row: Mapping[str, object]) -> Mapping[str, object]:
    """The ``krepis`` extension object of a row (empty if absent)."""
    ext = _json_body(row.get(EXTENSION_NAMESPACE))
    return ext if isinstance(ext, Mapping) else {}
