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
from typing import Dict, Mapping, Optional, Sequence, Union, cast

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
    if hasattr(obj, "model_dump"):
        try:
            return getattr(obj, "model_dump")()
        except Exception:  # noqa: BLE001 — capture must not break the call
            return str(obj)
    return obj


def _normalized_input_messages(raw_request: Mapping[str, object]) -> list[object]:
    """Return the whole prompt as one message list.

    Anthropic requests carry the system prompt in a separate field; it becomes the
    first message. OpenAI requests have it in ``messages`` already.
    """
    # Keep list's runtime iterable/sequence handling, including __getitem__-only
    # objects; validating against Iterable would reject previously accepted input.
    messages = list[object](raw_request.get("messages") or [])  # pyright: ignore[reportArgumentType] -- list validates the dynamic input itself.
    system = raw_request.get("system")
    if system:
        if isinstance(system, list):
            blocks = cast("list[object]", system)
            parts = (
                cast("dict[object, object]", blk).get("text", "")
                if isinstance(blk, dict) else str(blk)
                for blk in blocks
            )
            # Do not stringify dictionary text values: join has always rejected
            # non-strings, while non-dictionary blocks are stringified above.
            text = cast(
                str,
                "\n\n".join(parts),  # pyright: ignore[reportArgumentType, reportCallIssue] -- join validates text values and always returns str; preserve its errors for non-strings.
            )
        else:
            text = str(system)
        messages = [{"role": "system", "content": text}] + messages
    return messages


def build_sft_record(
    result: object,
    *,
    producer: str,
    meta: Optional[Mapping[str, object]] = None,
    cost_usd: Optional[float] = None,
    call_seq: Optional[int] = None,
    source: str = "live",
    captured_at: Optional[str] = None,
) -> dict[str, object]:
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

    raw_request: Mapping[str, object] = getattr(result, "raw_request", None) or {}
    input_messages = _normalized_input_messages(raw_request)
    invocation_params = {
        k: _jsonable(v)
        for k, v in raw_request.items()
        if k not in ("messages", "system")
    }

    record_meta = dict(meta or {})
    record_meta.setdefault("provider", getattr(result, "provider", None))
    searches = getattr(result, "searches", None)
    citations = getattr(result, "citations", None)
    if searches:
        record_meta["searches"] = searches
    if citations:
        record_meta["citations"] = citations

    usage = getattr(result, "usage", None)
    usage_dict = asdict(usage) if usage is not None else None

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
    path: str | os.PathLike[str], records: Sequence[object]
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
    sink_path: str | os.PathLike[str],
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
    append_sft_jsonl(sink_path, [record])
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
) -> Dict[str, object]:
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

    input_messages = _normalized_input_messages(dict(raw_request))
    invocation_params = {
        k: _jsonable(v)
        for k, v in raw_request.items()
        if k not in ("messages", "system")
    }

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

    return {
        "schema_version": SFT_SCHEMA_VERSION,
        "producer": producer,
        "captured_at": captured_at or row.get("ended_at"),
        "model": gen_ai.get("response.model"),
        "call_seq": call_seq,
        "input_messages": input_messages,
        "invocation_params": invocation_params,
        "output_message": dict(output_body),
        "output_text": output_body.get("text"),
        "structured_output": output_body.get("data"),
        "usage": usage,
        "cost_usd": cost_usd,
        "meta": record_meta,
        "provenance": {
            "source": source,
            "content_hash": content_hash(input_messages)
            if input_messages
            else None,
        },
    }
