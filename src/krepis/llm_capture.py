"""Capture LLM calls as training records for supervised fine-tuning (SFT).

:func:`build_sft_record` turns an :class:`krepis.llm.LLMResult` into a record of
schema version 3, :func:`append_sft_jsonl` appends records to a local file, and
:func:`capture_llm_call` does both.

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
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Union, cast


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
            dump: Callable[[], object] = getattr(obj, "model_dump")
            return dump()
        except Exception:  # noqa: BLE001 — capture must not break the call
            return str(obj)
    return obj


def _normalized_input_messages(raw_request: Mapping[str, object]) -> List[object]:
    """Return the whole prompt as one message list.

    Anthropic requests carry the system prompt in a separate field; it becomes the
    first message. OpenAI requests have it in ``messages`` already.
    """
    given: object = raw_request.get("messages") or []
    if not isinstance(given, Iterable):
        raise TypeError(f"messages is not iterable: {type(given).__name__}")
    messages = list(cast("Iterable[object]", given))
    system = raw_request.get("system")
    if system:
        if isinstance(system, list):
            # The ``text`` of a block is a string; ``join`` refuses anything else.
            text = "\n\n".join(
                cast("Dict[str, str]", blk).get("text", "")
                if isinstance(blk, dict)
                else str(blk)
                for blk in cast("List[object]", system)
            )
        else:
            text = str(system)
        messages.insert(0, {"role": "system", "content": text})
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
) -> Dict[str, object]:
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

    record_meta: Dict[str, object] = dict(meta or {})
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


def append_sft_jsonl(path: Union[str, os.PathLike[str]], records: Sequence[Mapping[str, object]]) -> int:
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
    append_sft_jsonl(sink_path, [record])
    return True


# ── projection from an llm_trace.v1 row ────────────────────────────────────
