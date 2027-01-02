"""Store a program's trace only after checking the whole file."""
from __future__ import annotations

import gzip
import io
import json
import os
from types import SimpleNamespace

import pytest
from botocore.exceptions import ClientError

from krepis import trace_store
from krepis.agent_slot import agent_folder
from krepis.agent_slot.settings import S3Prefix

TRACES = S3Prefix(bucket="example-traces", key_prefix="api/runs")
TRACE_ID = "ab" * 16
ROOT = {"traceId": TRACE_ID, "spanId": "01" * 8, "name": "invoke_agent", "kind": 1,
        "startTimeUnixNano": "1767052800000000000", "endTimeUnixNano": "1767052802000000000"}
CHAT = {**ROOT, "spanId": "02" * 8, "parentSpanId": ROOT["spanId"], "name": "chat", "kind": 3}


def trace_line(*spans):
    """A line of OpenTelemetry's JSON, as Agens writes it."""
    return json.dumps({"resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "agens"}}]},
                       "scopeSpans": [{"scope": {"name": "agens"}, "spans": list(spans)}]}).encode() + b"\n"


TRACE = gzip.compress(trace_line(ROOT) + trace_line(CHAT))
DAY = "2026-12-30"
EXPECTED_UPLOAD = {"Bucket": TRACES.bucket, "Key": f"{TRACES.key_prefix}/date={DAY}/{TRACE_ID}.jsonl.gz",
                   "Body": TRACE, "ContentType": "application/gzip", "IfNoneMatch": "*"}


@pytest.fixture
def upload(tmp_path):
    path = tmp_path / "worker.jsonl.gz"

    def execute(store=None, name=path.name):
        if store is None:
            store = SimpleNamespace(put_object=lambda **fields: pytest.fail("unsafe upload"))
        return trace_store.upload_trace(fd, name, store, TRACES, DAY)

    fd = agent_folder.open_folder(tmp_path)
    try:
        yield path, execute
    finally:
        os.close(fd)


def test_a_programs_filename_does_not_determine_the_trace_key(upload):
    path, execute = upload
    path.write_bytes(TRACE)
    uploads = []
    assert execute(SimpleNamespace(put_object=lambda **fields: uploads.append(fields))) == (TRACE_ID, None)
    assert uploads == [EXPECTED_UPLOAD]


def test_an_absolute_path_cannot_bypass_the_open_folder(upload):
    path, execute = upload
    path.write_bytes(TRACE)
    assert execute(name=str(path)) == (None, "ValueError")


@pytest.mark.parametrize("kind, error", [
    ("symlink", "OSError"),
    ("fifo", "ValueError"),
    ("oversize", "ValueError"),
    ("missing", "FileNotFoundError"),
    ("truncated", "EOFError"),
    ("partial_span", "JSONDecodeError"),
])
def test_an_unsafe_or_missing_trace_is_a_finding_and_never_uploaded(upload, kind, error):
    path, execute = upload
    if kind == "symlink":
        target = path.parent / "other"
        target.write_bytes(TRACE)
        path.symlink_to(target)
    elif kind == "fifo":
        os.mkfifo(path)
    elif kind == "oversize":
        with path.open("wb") as handle:
            handle.write(TRACE)
            handle.truncate(trace_store.MAX_TRACE + 1)
    elif kind == "truncated":
        path.write_bytes(TRACE[:-1])
    elif kind == "partial_span":
        path.write_bytes(gzip.compress(gzip.decompress(TRACE) + b'{"partial":'))
    assert execute() == (None, error)


OTHER = {**CHAT, "traceId": "cd" * 16}


@pytest.mark.parametrize("data, error", [
    (b"", "empty_trace"),
    (json.dumps({"trace_id": TRACE_ID}).encode(), "invalid_span"),
    (b"[]", "invalid_span"),
    (b'{"scopeSpans":{}}', "invalid_span"),
    (b'{"scopeSpans":["private"]}', "invalid_span"),
    (b'{"scopeSpans":[{"spans":"private"}]}', "invalid_span"),
    (trace_line(), "invalid_span"),
    (trace_line(ROOT, "private"), "invalid_span"),
    (trace_line(ROOT) + trace_line({"name": "chat"}), "invalid_trace_id"),
    (trace_line({**ROOT, "traceId": "../private"}), "invalid_trace_id"),
    (trace_line({**ROOT, "traceId": "0" * 32}), "invalid_trace_id"),
    (trace_line(ROOT) + trace_line(OTHER), "mixed_trace_ids"),
    (trace_line(ROOT, OTHER), "mixed_trace_ids"),
])
def test_a_trace_without_one_valid_id_in_every_span_is_never_uploaded(upload, data, error):
    path, execute = upload
    path.write_bytes(gzip.compress(data))
    assert execute() == (None, error)


@pytest.mark.parametrize("same", [True, False])
def test_a_retry_only_accepts_an_existing_trace_if_the_bytes_match(upload, same):
    path, execute = upload
    path.write_bytes(TRACE)
    existing = io.BytesIO(TRACE if same else TRACE + b"other")

    def put_object(**fields):
        assert fields["IfNoneMatch"] == "*"
        raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "PutObject")

    store = SimpleNamespace(put_object=put_object, get_object=lambda **fields: {"Body": existing})
    assert execute(store) == (TRACE_ID, None if same else "trace_conflict")
    assert existing.closed
