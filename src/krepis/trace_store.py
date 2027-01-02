"""Validate and store a gzipped OpenTelemetry trace."""
from __future__ import annotations

import contextlib
import gzip
import io
import re
from typing import TYPE_CHECKING, BinaryIO, cast

from . import s3_surface
from .agent_slot import agent_folder
from .strict_config import json_document

if TYPE_CHECKING:
    from .agent_slot.settings import S3Prefix
    from .agent_slot.slot import ObjectStore

S3_SURFACE = (
    s3_surface.caller_supplied("The caller supplies the trace bucket and key prefix in traces."),
)

MAX_TRACE = 16 << 20
MAX_TRACE_EXPANDED = 64 << 20


def _trace_ids(line: object) -> list[object]:
    """The `traceId` of every span in one line of OpenTelemetry's JSON, as Agens writes it (agens src/trace.ts).
    Empty if the line has no span or a part of another type."""
    scopes = cast(dict[str, object], line).get("scopeSpans") if isinstance(line, dict) else None
    if not isinstance(scopes, list):
        return []
    ids: list[object] = []
    for scope in cast(list[object], scopes):
        spans = cast(dict[str, object], scope).get("spans") if isinstance(scope, dict) else None
        if not isinstance(spans, list):
            return []
        for span in cast(list[object], spans):
            if not isinstance(span, dict):
                return []
            ids.append(cast(dict[str, object], span).get("traceId"))
    return ids


def upload_trace(folder: int, name: str, s3: ObjectStore, traces: S3Prefix | None, date: str
                 ) -> tuple[str | None, str | None]:
    """Store the exact bytes of one file in the open folder. Return the validated trace id and a safe finding
    on failure. Without a destination, only validate the trace and return its id."""
    found: str | None = None
    try:
        if "/" in name:
            return None, "ValueError"
        data = agent_folder.read(folder, name, MAX_TRACE)
        trace_id: str | None = None
        size = 0
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
            # Read through the gzip trailer, bounding both a single line and the whole expansion.
            while line := stream.readline(MAX_TRACE + 1):
                size += len(line)
                if len(line) > MAX_TRACE or size > MAX_TRACE_EXPANDED:
                    return None, "trace_too_large"
                ids = _trace_ids(json_document(line.decode()))
                if not ids:
                    return None, "invalid_span"
                for current in ids:
                    # W3C Trace Context: a nonzero 16-byte id, never an arbitrary S3 key component.
                    if not isinstance(current, str) or not re.fullmatch(r"[0-9a-f]{32}", current) or current == "0" * 32:
                        return None, "invalid_trace_id"
                    if trace_id is not None and current != trace_id:
                        return None, "mixed_trace_ids"
                    trace_id = current
        if trace_id is None:
            return None, "empty_trace"
        found = trace_id
        if traces is None:
            return found, None
        key = f"{traces.key_prefix}/date={date}/{trace_id}.jsonl.gz"
        try:
            _ = s3.put_object(Bucket=traces.bucket, Key=key, Body=data, ContentType="application/gzip", IfNoneMatch="*")
        except Exception as error:
            from .agent_slot.backup_state import EXISTS_CODES, error_code

            if error_code(error) not in EXISTS_CODES:
                raise
            # A retry after a lost response is safe only if the existing object is this exact trace.
            body = cast(BinaryIO, s3.get_object(Bucket=traces.bucket, Key=key)["Body"])
            with contextlib.closing(body):
                if body.read(len(data) + 1) != data:
                    return found, "trace_conflict"
    except Exception as error:  # noqa: BLE001 - neither a bad trace nor an S3 failure changes the run
        return found, type(error).__name__
    return found, None
