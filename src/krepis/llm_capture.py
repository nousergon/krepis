"""Capture LLM calls as training records for supervised fine-tuning (SFT).

:func:`build_sft_record` turns an :class:`krepis.llm.LLMResult` into a record of
schema version 3, :func:`append_sft_jsonl` appends records to a local file, and
:func:`capture_llm_call` does both. :func:`sft_record_from_trace` builds the same
record from a stored trace.

:func:`capture_llm_call` does nothing unless ``LLM_SFT_CAPTURE_ENABLED`` or
``ALPHA_ENGINE_DECISION_CAPTURE_ENABLED`` is ``1`` or ``true``. A failed write
raises, because an operator who turned capture on must learn that data is missing.

The record is a contract with other writers and readers: ``nousergon_lib.sft`` has
the same schema. Change the two together, and let readers branch on
``schema_version``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Dict,
    List,
    Mapping,
    Optional,
    Protocol,
    TypedDict,
    Union,
    cast,
    runtime_checkable,
)

from krepis.llm_trace import (
    CAPTURE_FULL,
    EXTENSION_NAMESPACE,
    TRACE_SCHEMA_VERSION,
    TraceBlob,
    sha256_hex,
)

logger = logging.getLogger(__name__)

# Keep equal to nousergon_lib.sft.SFT_SCHEMA_VERSION.
SFT_SCHEMA_VERSION = 3

CAPTURE_ENV_VARS = (
    "LLM_SFT_CAPTURE_ENABLED",
    "ALPHA_ENGINE_DECISION_CAPTURE_ENABLED",
)

_TRUTHY = ("1", "true")


class SftCaptureWriteError(RuntimeError):
    """A captured record could not be written."""


class SftProjectionError(ValueError):
    """A trace row cannot be turned into a complete SFT record."""


@runtime_checkable
class _ModelDumpable(Protocol):
    """An SDK object that can render itself as plain data."""

    def model_dump(self) -> object: ...


class SftProvenance(TypedDict):
    """Where a record came from, and the key that removes duplicates."""

    source: str
    content_hash: Optional[str]


class SftTraceRef(TypedDict):
    """The trace and span a projected record came from."""

    trace_id: object
    span_id: object
    callsite_id: object
    run_id: object


class SftUsage(TypedDict):
    """The usage counters a projected record keeps from its trace."""

    input_tokens: object
    output_tokens: object
    cache_read_tokens: object
    cache_create_tokens: object
    reasoning_tokens: object
    budget_escalations: object
    attempts: object
    web_search_requests: object
    usage_unknown: object


class _TraceMeta(TypedDict):
    """The ``meta`` of a projected record."""

    provider: object
    trace: SftTraceRef


class SftRecord(TypedDict):
    """The JSON object of one captured call, as :func:`build_sft_record` gives it.

    The keys, their order and their values are the record contract; a value stays
    ``object`` where it is whatever the call produced.
    """

    schema_version: int
    producer: str
    captured_at: Optional[str]
    model: object
    call_seq: Optional[int]
    input_messages: List[Dict[str, object]]
    invocation_params: Dict[str, object]
    output_message: object
    output_text: object
    structured_output: object
    # The provider's usage object as ``dataclasses.asdict`` gives it, or None when
    # the result carries none.
    usage: object
    cost_usd: Optional[float]
    meta: Dict[str, object]
    provenance: SftProvenance


class TraceSftRecord(TypedDict):
    """The record :func:`sft_record_from_trace` gives: it carries the trace usage."""

    schema_version: int
    producer: str
    captured_at: object
    model: object
    call_seq: Optional[int]
    input_messages: List[Dict[str, object]]
    invocation_params: Dict[str, object]
    output_message: object
    output_text: object
    structured_output: object
    usage: SftUsage
    cost_usd: Optional[float]
    meta: _TraceMeta
    provenance: SftProvenance


def capture_enabled() -> bool:
    """True when either capture flag is set truthy (``1`` / ``true``)."""
    return any(
        os.environ.get(var, "").lower() in _TRUTHY for var in CAPTURE_ENV_VARS
    )


def content_hash(input_messages: object) -> str:
    """Return the SHA-256 of the model input, the key for removing duplicates.

    Must give the same result as ``nousergon_lib.sft.content_hash``, so that the
    same call captured by either library has one key.
    """
    canon = json.dumps(input_messages, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _jsonable(obj: object) -> object:
    """Return a JSON-friendly view of an SDK object.

    Other objects pass through; ``json.dumps(default=str)`` handles them later.
    """
    if obj is None:
        return None
    if isinstance(obj, _ModelDumpable):
        try:
            return obj.model_dump()
        except Exception:  # noqa: BLE001 — capture must not break the call
            return str(obj)
    return obj


def _normalized_input_messages(
    raw_request: Mapping[str, object],
) -> List[Dict[str, object]]:
    """Return the whole prompt as one message list.

    Anthropic requests carry the system prompt in a separate field; it becomes the
    first message. OpenAI requests have it in ``messages`` already.
    """
    messages: List[Dict[str, object]] = []
    raw_messages = raw_request.get("messages")
    if isinstance(raw_messages, list):
        for msg in cast("List[object]", raw_messages):
            messages.append(
                dict(cast("Mapping[str, object]", msg))
                if isinstance(msg, Mapping)
                else cast("Dict[str, object]", msg)
            )
    system = raw_request.get("system")
    if system:
        if isinstance(system, list):
            blocks = cast("List[object]", system)
            text = "\n\n".join(
                blk.get("text", "") if isinstance(blk, Mapping) else str(blk)
                for blk in blocks
            )
        else:
            text = str(system)
        system_message: Dict[str, object] = {"role": "system", "content": text}
        return [system_message] + messages
    return messages


def _invocation_params(raw_request: Mapping[str, object]) -> Dict[str, object]:
    """Return the request fields other than the prompt, made JSON-friendly."""
    return {
        k: _jsonable(v)
        for k, v in raw_request.items()
        if k not in ("messages", "system")
    }


def build_sft_record(
    result: object,
    *,
    producer: str,
    meta: Optional[Mapping[str, object]] = None,
    cost_usd: Optional[float] = None,
    call_seq: Optional[int] = None,
    source: str = "live",
    captured_at: Optional[str] = None,
) -> SftRecord:
    """Return the SFT record of one :class:`krepis.llm.LLMResult`.

    A ``StructuredResult``'s ``data`` becomes ``structured_output``, and the
    searches and citations of a ``GroundedResult`` go into ``meta``.

    ``producer`` names the application, ``meta`` holds its own fields, and
    ``source`` is ``live``, ``replay`` or ``synthetic``. ``captured_at`` is an ISO
    timestamp and defaults to now. Raises ``ValueError`` for an empty ``producer``
    or an unknown ``source``.
    """
    if not str(producer).strip():
        raise ValueError("producer must be a non-empty identifier")
    if source not in ("live", "replay", "synthetic"):
        raise ValueError(f"source must be live|replay|synthetic, got {source!r}")

    raw_request = _as_mapping(getattr(result, "raw_request", None))
    input_messages = _normalized_input_messages(raw_request)
    invocation_params = _invocation_params(raw_request)

    record_meta: Dict[str, object] = dict(meta or {})
    record_meta.setdefault("provider", getattr(result, "provider", None))
    searches = getattr(result, "searches", None)
    citations = getattr(result, "citations", None)
    if searches:
        record_meta["searches"] = searches
    if citations:
        record_meta["citations"] = citations

    usage = getattr(result, "usage", None)
    usage_dict: object = asdict(usage) if usage is not None else None

    return {
        "schema_version": SFT_SCHEMA_VERSION,
        "producer": producer,
        "captured_at": captured_at
        or datetime.now(timezone.utc).isoformat(),
        "model": getattr(result, "model", None),
        "call_seq": call_seq,
        "input_messages": input_messages,
        "invocation_params": invocation_params,
        "output_message": _jsonable(getattr(result, "raw_response", None)),
        "output_text": getattr(result, "text", None),
        "structured_output": getattr(result, "data", None),
        "usage": usage_dict,
        "cost_usd": cost_usd,
        "meta": record_meta,
        "provenance": {
            "source": source,
            "content_hash": content_hash(input_messages)
            if input_messages
            else None,
        },
    }


def append_sft_jsonl(
    path: Union[str, os.PathLike[str]], records: List[Dict[str, object]]
) -> int:
    """Append records to a JSONL file and return how many were written.

    Creates missing parent directories. Raises :exc:`SftCaptureWriteError` on
    failure.
    """
    if not records:
        return 0
    out_path = Path(path)
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("a") as fh:
            for rec in records:
                fh.write(json.dumps(rec, default=str) + "\n")
    except OSError as exc:
        raise SftCaptureWriteError(
            f"SFT capture append failed for {out_path}: {exc}"
        ) from exc
    return len(records)


def capture_llm_call(
    result: object,
    *,
    producer: str,
    sink_path: Union[str, os.PathLike[str]],
    meta: Optional[Mapping[str, object]] = None,
    cost_usd: Optional[float] = None,
    call_seq: Optional[int] = None,
    source: str = "live",
) -> bool:
    """Capture one call: build the record and append it to ``sink_path``.

    Returns False without doing anything when capture is off, else True. Raises
    :exc:`SftCaptureWriteError` when the write fails.
    """
    if not capture_enabled():
        return False
    record = build_sft_record(
        result,
        producer=producer,
        meta=meta,
        cost_usd=cost_usd,
        call_seq=call_seq,
        source=source,
    )
    # A record is a JSON object, which is what ``append_sft_jsonl`` writes.
    append_sft_jsonl(sink_path, [dict(record)])
    return True


# ── projection from an llm_trace.v1 row ────────────────────────────────────

#: ``LLMUsage`` fields and where a trace row keeps them. A trace does not have all of
#: them; the missing ones are left out of the record and not reported as 0.
_TRACE_USAGE_GEN_AI = (
    ("input_tokens", "usage.input_tokens"),
    ("output_tokens", "usage.output_tokens"),
    ("cache_read_tokens", "usage.cache_read.input_tokens"),
    ("cache_create_tokens", "usage.cache_creation.input_tokens"),
)
_TRACE_USAGE_EXTENSION = (
    "reasoning_tokens",
    "budget_escalations",
    "attempts",
    "web_search_requests",
    "usage_unknown",
)


def _as_mapping(value: object) -> Mapping[str, object]:
    """Return ``value`` if it is a mapping, else an empty one."""
    if isinstance(value, Mapping):
        return cast("Mapping[str, object]", value)
    return {}


def _blob_json(
    blobs: Mapping[str, Union[TraceBlob, bytes]], sha: object, what: str
) -> Mapping[str, object]:
    """Return the JSON object stored at ``sha`` after checking its hash."""
    if not isinstance(sha, str) or not sha:
        raise SftProjectionError(f"trace row has no {what} hash")
    blob = blobs.get(sha)
    if blob is None:
        raise SftProjectionError(f"{what} blob {sha} is not in the blobs given")
    data = blob.data if isinstance(blob, TraceBlob) else bytes(blob)
    if sha256_hex(data) != sha:
        raise SftProjectionError(
            f"{what} blob does not hash to its address {sha}"
        )
    try:
        loaded: object = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise SftProjectionError(f"{what} blob {sha} is not JSON: {exc}") from exc
    if not isinstance(loaded, dict):
        raise SftProjectionError(f"{what} blob {sha} is not a JSON object")
    return cast("dict[str, object]", loaded)


def sft_record_from_trace(
    row: Mapping[str, object],
    blobs: Mapping[str, Union[TraceBlob, bytes]],
    *,
    producer: str,
    meta: Optional[Mapping[str, object]] = None,
    cost_usd: Optional[float] = None,
    call_seq: Optional[int] = None,
    source: str = "live",
    captured_at: Optional[str] = None,
) -> TraceSftRecord:
    """Return the SFT record of one ``llm_trace.v1`` row and its blobs.

    It is the record that :func:`build_sft_record` gives for the live call, with
    the same ``content_hash``, except for two fields that a trace does not keep
    in full: ``output_message`` is the traced output and not the provider's raw
    response, and ``usage`` has only the traced counters. ``meta.trace`` names the
    trace and span.

    ``blobs`` maps each sha256 to a :class:`~krepis.llm_trace.TraceBlob` or to the
    decompressed bytes; each body is checked against its hash. ``captured_at``
    defaults to the row's ``ended_at``, so the result is repeatable.

    Raises :exc:`SftProjectionError` for a row of another schema version, a row
    without full content, a call that failed, and a body that is missing, not JSON
    or does not match its hash. Raises ``ValueError`` as :func:`build_sft_record`
    does.
    """
    if not str(producer).strip():
        raise ValueError("producer must be a non-empty identifier")
    if source not in ("live", "replay", "synthetic"):
        raise ValueError(f"source must be live|replay|synthetic, got {source!r}")
    if row.get("schema_version") != TRACE_SCHEMA_VERSION:
        raise SftProjectionError(
            f"not an {TRACE_SCHEMA_VERSION} row: {row.get('schema_version')!r}"
        )
    if row.get("error"):
        raise SftProjectionError("the traced call raised; it has no completion")
    ext = _as_mapping(row.get(EXTENSION_NAMESPACE))
    content = _as_mapping(ext.get("content"))
    if content.get("capture") != CAPTURE_FULL:
        raise SftProjectionError(
            f"content capture is {content.get('capture')!r}, not "
            f"{CAPTURE_FULL!r}: the row carries no bodies to project"
        )

    raw_request = _blob_json(blobs, content.get("input_sha256"), "input")
    output_body = _blob_json(blobs, content.get("output_sha256"), "output")

    input_messages: List[Dict[str, object]] = _normalized_input_messages(raw_request)
    invocation_params = _invocation_params(raw_request)

    gen_ai = _as_mapping(row.get("gen_ai"))
    usage_ext = _as_mapping(ext.get("usage"))
    usage: Dict[str, object] = {
        name: gen_ai.get(key) for name, key in _TRACE_USAGE_GEN_AI
    }
    usage.update({name: usage_ext.get(name) for name in _TRACE_USAGE_EXTENSION})

    record_meta: Dict[str, object] = dict(meta or {})
    record_meta.setdefault("provider", gen_ai.get("provider.name"))
    web = output_body.get("web_citations")
    if web:
        record_meta["citations"] = web
    record_meta["trace"] = {
        "trace_id": row.get("trace_id"),
        "span_id": row.get("span_id"),
        "callsite_id": ext.get("callsite_id"),
        "run_id": ext.get("run_id"),
    }

    # ``usage`` holds exactly the counters of ``_TRACE_USAGE_GEN_AI`` and
    # ``_TRACE_USAGE_EXTENSION`` and ``record_meta`` holds ``provider`` and
    # ``trace`` on every path, so these casts name what was put in.
    output_message = dict(output_body)
    trace_record: TraceSftRecord = {
        "schema_version": SFT_SCHEMA_VERSION,
        "producer": producer,
        "captured_at": captured_at or row.get("ended_at"),
        "model": gen_ai.get("response.model"),
        "call_seq": call_seq,
        "input_messages": input_messages,
        "invocation_params": invocation_params,
        "output_message": output_message,
        "output_text": output_body.get("text"),
        "structured_output": output_body.get("data"),
        "usage": cast("SftUsage", usage),
        "cost_usd": cost_usd,
        "meta": cast("_TraceMeta", record_meta),
        "provenance": {
            "source": source,
            "content_hash": content_hash(input_messages)
            if input_messages
            else None,
        },
    }
    return trace_record
