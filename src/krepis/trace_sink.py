"""Persistence for the ``llm_trace.v1`` records :mod:`krepis.llm_trace` builds.

The sibling of :mod:`krepis.cost_sink`, built on the same three rules:

**Opting in is an environment fact, not a code fact.**
:func:`default_trace_sink_from_env` builds a process-scoped sink from
``KREPIS_TRACE_SINK_BUCKET`` + ``KREPIS_TRACE_SINK_PREFIX``, and
:class:`krepis.llm.LLMClient` consults it whenever the caller passed no
``trace_sink``. Every call site in a configured process is traced by
construction; with neither variable set nothing is traced and a public
consumer pays nothing. Exactly one set raises :exc:`TraceSinkConfigError`,
for the reason :func:`krepis.cost_sink.default_sink_from_env` gives.

**Buffering is the point.** Rows accumulate in memory and flush as one gzip
JSONL object per ``(date, callsite_id)`` group; content blobs flush with
them, or sooner once their bytes pass a threshold.

**Flush failures never raise.** A telemetry fault must not take down the
work it is measuring. Failures are logged at ERROR, counted on
:attr:`S3JsonlTraceSink.flush_errors` / :attr:`S3JsonlTraceSink.blob_errors`,
and the failed records are re-buffered for the next flush, bounded.

Key layout under ``{prefix}`` (nothing fleet-specific is baked in)::

    rows/date=YYYY-MM-DD/callsite=<id>/<run_id>.<writer>.<seq>.jsonl.gz
    blobs/sha256/<ab>/<sha256>.gz
    status/<name>.json          (opt-in; see below)

Rows are hive-partitioned, so a reader can prune by date and call site
(``read_json_auto('s3://…/rows/date=2026-10-*/callsite=*/*.jsonl.gz',
hive_partitioning=true)`` in DuckDB). ``<writer>`` is a per-process token:
two processes sharing one run id — concurrent Lambda containers, say — can
never overwrite each other's rows.

Blobs are content-addressed: the key is the sha256 of the *uncompressed*
bytes, written with ``If-None-Match: *``, so a repeated system prompt or a
re-cited chunk is stored once no matter how many calls reference it. The
object's ``media-type`` metadata says how to read the decompressed bytes.
Gzip is written with ``mtime=0``, so the stored bytes are deterministic too.

**The status pointer is the one fixed key.** Every other key is per-day or
per-run, so nothing can HEAD "the sink's latest state" without listing. A
sink given a ``status_name`` (or :data:`STATUS_ENV_VAR` for the process
default) overwrites ``{prefix}/status/<name>.json`` after every flush that
did work: when it ran, the last rows key it wrote, and its cumulative
counters and last error. One name per producer family, so two families
never overwrite each other's pointer. It is opt-in because a producer whose
grant covers only its own ``rows/…/callsite=<id>/`` partition could not
write it, and would log a failure on every flush.
"""

from __future__ import annotations

import atexit
import gzip
import json
import logging
import os
import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple, cast

from krepis import s3_surface
from krepis._process_default import ProcessDefault
from krepis._s3_sink import (
    DEFAULT_FLUSH_THRESHOLD,
    MAX_RETAINED_MULTIPLE,
    BufferedS3Sink,
    Group,
    P,
    R,
    Record,
    S3Client,
    partition_date,
)
from krepis.cost_sink import resolve_run_id
from krepis.llm_trace import EXTENSION_NAMESPACE, TraceBlob

logger = logging.getLogger(__name__)

__all__ = [
    "S3JsonlTraceSink",
    "InMemoryTraceSink",
    "TraceSinkConfigError",
    "default_trace_sink_from_env",
    "flush_default_trace_sink",
    "flush_traces_on_exit",
    "reset_default_trace_sink_for_tests",
    "BUCKET_ENV_VAR",
    "PREFIX_ENV_VAR",
    "STATUS_ENV_VAR",
    "STATUS_SCHEMA_VERSION",
    "rows_key",
    "blob_key",
    "status_key",
]

#: Environment variables that switch the process-default trace sink on.
BUCKET_ENV_VAR = "KREPIS_TRACE_SINK_BUCKET"
PREFIX_ENV_VAR = "KREPIS_TRACE_SINK_PREFIX"
#: Optional: the producer family's name for the fixed status pointer.
STATUS_ENV_VAR = "KREPIS_TRACE_SINK_STATUS_NAME"
STATUS_SCHEMA_VERSION = "krepis.trace_sink_status.v1"
#: Bound on the recorded error text, so a verbose exception cannot bloat it.
_MAX_ERROR_CHARS = 500

#: Declared S3 surface (``krepis.s3_surface``): the VARIABLE, not a prefix,
#: because where traces go is the consumer's deploy configuration.
S3_SURFACE = (
    s3_surface.from_env_var(PREFIX_ENV_VAR, s3_surface.MODE_READWRITE),
)

#: Flush pending blobs once they hold this many uncompressed bytes, so a run
#: of large prompts does not hold hundreds of megabytes waiting for rows.
DEFAULT_BLOB_FLUSH_BYTES = 8 * 1024 * 1024

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9_.\-]")

TraceSinkCallable = Callable[[Dict[str, Any], Mapping[str, TraceBlob]], None]


class TraceSinkConfigError(ValueError):
    """The default trace-sink environment is half-configured."""


def _safe_segment(value: str) -> str:
    return _SAFE_SEGMENT_RE.sub("_", value or "unknown") or "unknown"


def rows_key(prefix: str, date_str: str, callsite_id: str, run_id: str,
             writer_id: str, seq: int) -> str:
    """Object key for one flushed group of rows."""
    return (
        f"{prefix}/rows/date={date_str}/callsite={_safe_segment(callsite_id)}/"
        f"{_safe_segment(run_id)}.{writer_id}.{seq}.jsonl.gz"
    )


def blob_key(prefix: str, sha256: str) -> str:
    """Object key for one content-addressed blob."""
    return f"{prefix}/blobs/sha256/{sha256[:2]}/{sha256}.gz"


def status_key(prefix: str, name: str) -> str:
    """Object key for one producer family's fixed status pointer."""
    return f"{prefix}/status/{_safe_segment(name)}.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _gzip(data: bytes) -> bytes:
    return gzip.compress(data, mtime=0)


def _is_precondition_failed(exc: BaseException) -> bool:
    response = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return False
    code = str(response.get("Error", {}).get("Code", ""))
    status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return code in ("PreconditionFailed", "412") or status == 412


class InMemoryTraceSink:
    """A trace sink that keeps everything in memory.

    For tests, and for a consumer that wants to inspect the trace of a call
    it just made. Implements the same callable protocol as
    :class:`S3JsonlTraceSink`: ``sink(row, blobs)``.
    """

    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []
        self.blobs: Dict[str, TraceBlob] = {}

    def __call__(self, row: Record, blobs: Mapping[str, TraceBlob]) -> None:
        self.rows.append(row)
        for sha, blob in blobs.items():
            self.blobs.setdefault(sha, blob)


class S3JsonlTraceSink(BufferedS3Sink):
    """Buffer trace rows and content blobs, and flush them to S3.

    Args:
        bucket: Destination bucket.
        prefix: Key prefix, no trailing slash (``llm_traces/v1``, say).
        run_id: Run identifier for rows that carry none. Defaults to
            :func:`krepis.cost_sink.resolve_run_id`.
        s3_client: Injected boto3-style client; built lazily when omitted.
        flush_threshold: Auto-flush once a row group holds this many rows.
        blob_flush_bytes: Auto-flush blobs once pending bytes pass this.
        register_atexit: Flush at interpreter exit. Disable in tests.
        status_name: Producer family name for the fixed status pointer at
            :func:`status_key`; ``None`` (the default) writes none.

    Counters a caller can assert on: ``rows_written``, ``blobs_written``,
    ``blobs_deduplicated`` (already present, in this process or in S3),
    ``flush_errors`` (failed row PUTs), ``blob_errors`` (failed blob PUTs),
    ``rows_dropped`` and ``blobs_dropped`` (permanent loss past the retained
    cap or at :meth:`close`), ``status_errors`` (failed status PUTs).
    """

    label = "trace sink"
    noun = "row"

    def __init__(
        self,
        *,
        bucket: str,
        prefix: str,
        run_id: Optional[str] = None,
        s3_client: Optional[S3Client] = None,
        flush_threshold: int = DEFAULT_FLUSH_THRESHOLD,
        blob_flush_bytes: int = DEFAULT_BLOB_FLUSH_BYTES,
        register_atexit: bool = True,
        status_name: Optional[str] = None,
    ) -> None:
        super().__init__(bucket=bucket, prefix=prefix, run_id=run_id or resolve_run_id(), s3_client=s3_client,
                         flush_threshold=flush_threshold, logger=logger)
        self.prefix = self.prefix.lstrip("/")
        if not self.prefix:
            raise ValueError("S3JsonlTraceSink requires a non-empty prefix")
        self.blob_flush_bytes = max(1, int(blob_flush_bytes))
        self.blobs_written = 0
        self.blobs_deduplicated = 0
        self.blob_errors = 0
        self.blobs_dropped = 0
        self.status_errors = 0
        self.status_key = status_key(self.prefix, status_name) if status_name else None
        self.last_rows_key: Optional[str] = None
        self.last_error: Optional[str] = None
        self._blobs: "OrderedDict[str, TraceBlob]" = OrderedDict()
        self._blob_bytes = 0
        self._stored: set[str] = set()
        self._status_lock = threading.Lock()
        if register_atexit:
            atexit.register(self.close)

    @property
    def rows_written(self) -> int:
        return self._written

    @property
    def rows_dropped(self) -> int:
        return self._dropped

    # ── sink protocol ────────────────────────────────────────────────

    def __call__(self, row: Record, blobs: Mapping[str, TraceBlob]) -> None:
        """Accept one row and the blobs it references."""
        given = row.get(EXTENSION_NAMESPACE)
        ext = cast(Record, given) if isinstance(given, dict) else {}
        row[EXTENSION_NAMESPACE] = ext
        if not ext.get("run_id"):
            ext["run_id"] = self.run_id
        group = (partition_date(row.get("started_at")), str(ext.get("callsite_id") or "unknown"))
        with self._lock:
            for sha, blob in blobs.items():
                if sha in self._stored or sha in self._blobs:
                    self.blobs_deduplicated += 1
                    continue
                self._blobs[sha] = blob
                self._blob_bytes += len(blob.data)
            self._buffers[group].append(row)
            rows_over = len(self._buffers[group]) >= self.flush_threshold
            blobs_over = self._blob_bytes >= self.blob_flush_bytes
        if rows_over:
            self.flush()
        elif blobs_over:
            self._flush_blobs()

    def __enter__(self) -> "S3JsonlTraceSink":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # ── flushing ─────────────────────────────────────────────────────

    def flush(self) -> int:
        """Write pending blobs, then every buffered row group.

        Returns the number of ROW objects written. Blobs go first so that a
        row is never readable before the content it points at; a blob that
        fails is re-buffered and its row is still written — a row pointing
        at a missing blob is detectable by a reader, a missing row is not.
        """
        with self._lock:
            blobs_pending = len(self._blobs)
        self._flush_blobs()
        written, failed = self._write_groups()
        if written or failed or blobs_pending:
            self._put_status(
                row_objects_written=written,
                row_objects_failed=failed,
                blobs_attempted=blobs_pending,
            )
        return written

    def close(self) -> None:
        """Flush, then count anything still buffered as permanently lost."""
        self.flush()
        with self._lock:
            rows_left = self._abandon()
            blobs_left = len(self._blobs)
            self.blobs_dropped += blobs_left
            self._blobs.clear()
            self._blob_bytes = 0
        if rows_left or blobs_left:
            logger.warning(
                "trace sink: close() with %d row(s) and %d blob(s) unflushed "
                "after failed writes — PERMANENTLY LOST (flush_errors=%d, "
                "blob_errors=%d)",
                rows_left, blobs_left, self.flush_errors, self.blob_errors,
            )
            # The flush above already wrote a pointer; rewrite it so the
            # permanent loss counted here is not hidden behind it.
            self._put_status(event="close")

    def _flush_blobs(self) -> int:
        with self._lock:
            pending = list(self._blobs.items())
            self._blobs.clear()
            self._blob_bytes = 0
        written = 0
        failed: List[Tuple[str, TraceBlob]] = []
        for sha, blob in pending:
            outcome = self._put_blob(sha, blob)
            if outcome is None:
                failed.append((sha, blob))
                continue
            with self._lock:
                self._stored.add(sha)
            if outcome:
                written += 1
            else:
                self.blobs_deduplicated += 1
        if failed:
            cap = self.blob_flush_bytes * MAX_RETAINED_MULTIPLE
            with self._lock:
                merged: "OrderedDict[str, TraceBlob]" = OrderedDict(failed)
                for sha, blob in self._blobs.items():
                    merged.setdefault(sha, blob)
                total = sum(len(b.data) for b in merged.values())
                while merged and total > cap:
                    _, dropped = merged.popitem(last=False)
                    total -= len(dropped.data)
                    self.blobs_dropped += 1
                self._blobs = merged
                self._blob_bytes = total
        return written

    def _key(self, group: Group, seq: int) -> str:
        date, callsite_id = group
        return rows_key(self.prefix, date, callsite_id, self.run_id, self.writer_id, seq)

    def _body(self, records: List[Record]) -> bytes:
        lines = (json.dumps(r, sort_keys=True, separators=(",", ":"), default=str) + "\n" for r in records)
        return _gzip("".join(lines).encode("utf-8"))

    def _put(self, key: str, body: bytes) -> None:
        self._client().put_object(Bucket=self.bucket, Key=key, Body=body, ContentType="application/gzip",
                                  Metadata={"media-type": "application/x-ndjson"})

    def _put_done(self, key: str) -> None:
        self.last_rows_key = key

    def _put_blob(self, sha: str, blob: TraceBlob) -> Optional[bool]:
        """PUT one blob if absent. True = written, False = already there,
        None = failed (counted on ``blob_errors``)."""
        object_key = blob_key(self.prefix, sha)
        try:
            self._client().put_object(
                Bucket=self.bucket,
                Key=object_key,
                Body=_gzip(blob.data),
                ContentType="application/gzip",
                Metadata={"media-type": blob.media_type},
                IfNoneMatch="*",
            )
        except Exception as exc:  # noqa: BLE001 — duck-typed boto errors
            if _is_precondition_failed(exc):
                # Content-addressed: an existing object at this key holds
                # these exact bytes. Nothing was lost.
                return False
            # Same deliberate non-raising degradation as for a group of rows; recorded
            # on this ERROR line, `blob_errors`, and the re-buffered blob.
            self.blob_errors += 1
            self._put_failed(exc)
            logger.error(
                "trace sink blob PUT failed for s3://%s/%s (%d bytes): %s",
                self.bucket, object_key, len(blob.data), exc,
            )
            return None
        self.blobs_written += 1
        return True

    def _put_failed(self, error: Exception) -> None:
        self.last_error = f"{type(error).__name__}: {error}"[:_MAX_ERROR_CHARS]

    def status(self, *, event: str = "flush", **last_flush: int) -> Dict[str, object]:
        """The body :meth:`flush` writes to the status pointer."""
        return {
            "schema_version": STATUS_SCHEMA_VERSION,
            "updated_at": _utc_now(),
            "event": event,
            "prefix": self.prefix,
            "run_id": self.run_id,
            "writer_id": self.writer_id,
            "last_rows_key": self.last_rows_key,
            "last_flush": dict(last_flush),
            "counters": {
                "rows_written": self.rows_written,
                "blobs_written": self.blobs_written,
                "blobs_deduplicated": self.blobs_deduplicated,
                "flush_errors": self.flush_errors,
                "blob_errors": self.blob_errors,
                "rows_dropped": self.rows_dropped,
                "blobs_dropped": self.blobs_dropped,
                "status_errors": self.status_errors,
            },
            "last_error": self.last_error,
        }

    def _put_status(self, *, event: str = "flush", **last_flush: int) -> bool:
        """Overwrite the fixed status pointer. Never raises; False = not written."""
        if self.status_key is None:
            return False
        # Serialize pointer snapshots and writes without blocking producers.
        with self._status_lock:
            body = json.dumps(self.status(event=event, **last_flush), sort_keys=True).encode("utf-8")
            try:
                self._client().put_object(
                    Bucket=self.bucket,
                    Key=self.status_key,
                    Body=body,
                    ContentType="application/json",
                    CacheControl="no-cache",
                )
            except Exception as exc:  # noqa: BLE001 — duck-typed boto errors
                # Same deliberate non-raising degradation as for a group of rows; the rows
                # and blobs above are unaffected. Recorded on this ERROR line,
                # `status_errors`, and the pointer's own age, which stops moving.
                self.status_errors += 1
                logger.error(
                    "trace sink status PUT failed for s3://%s/%s: %s",
                    self.bucket, self.status_key, exc,
                )
                return False
            return True


# ── process-default sink ──────────────────────────────────────────────


_DEFAULT: "ProcessDefault[S3JsonlTraceSink]" = ProcessDefault(
    label="trace sink", bucket_var=BUCKET_ENV_VAR, prefix_var=PREFIX_ENV_VAR, error=TraceSinkConfigError,
    without="trace", disable="tracing", logger=logger,
    counter=lambda sink: f"flush_errors={sink.flush_errors}, blob_errors={sink.blob_errors}, "
                         f"rows_dropped={sink.rows_dropped}")


def default_trace_sink_from_env(*, s3_client: Optional[S3Client] = None) -> "Optional[S3JsonlTraceSink]":
    """Return the process-scoped default trace sink, or ``None``.

    Reads :data:`BUCKET_ENV_VAR` and :data:`PREFIX_ENV_VAR`, and the optional
    :data:`STATUS_ENV_VAR` naming the status pointer. Neither of the first two →
    ``None``. Both set → one :class:`S3JsonlTraceSink` per process, shared by
    every :class:`krepis.llm.LLMClient` built in it. Exactly one set raises
    :exc:`TraceSinkConfigError` at client construction, before any spend.
    """
    status_name = os.environ.get(STATUS_ENV_VAR, "").strip()
    return _DEFAULT.get(
        lambda bucket, prefix: S3JsonlTraceSink(
            bucket=bucket, prefix=prefix, s3_client=s3_client, status_name=status_name or None),
        status_name=status_name or None)


def flush_default_trace_sink() -> int:
    """Flush the process-default trace sink now. Returns row objects PUT.

    Required at the end of every AWS Lambda handler that makes LLM calls,
    for the reason :func:`krepis.cost_sink.flush_default_sink` gives: a
    frozen Lambda container never runs ``atexit``. Returns 0 when no default
    sink is configured; never raises.
    """
    return _DEFAULT.flush()


def flush_traces_on_exit(func: Callable[P, R]) -> Callable[P, R]:
    """Decorator: flush the process-default trace sink when ``func`` returns,
    including on the exception path. The Lambda-handler form of
    :func:`flush_default_trace_sink`; never raises."""
    return _DEFAULT.flush_on_exit(func)


def reset_default_trace_sink_for_tests() -> None:
    """Drop the memoized process default. Tests only."""
    _DEFAULT.reset()
