"""Persistence for the cost records :mod:`krepis.cost` produces.

**Why this exists.** :meth:`krepis.llm.LLMClient` builds a priced cost record
for every completed call and hands it to a ``cost_sink`` callable. Something
has to write those records somewhere durable. Left to each consumer, that
"something" gets reimplemented per repo and the copies drift — and a cost
sink that drifts fails the way cost telemetry always fails: silently, with
no wrong answer to notice, discovered on an invoice weeks later.

So the sink ships once, here, next to the record producer.

**Nothing fleet-specific is baked in.** Bucket, key prefix and run id are
constructor arguments. This is a public, pip-installable library; it knows
how to write partitioned JSONL to S3 and nothing about anyone's data layout.

Usage::

    from krepis.cost_sink import S3JsonlCostSink
    from krepis.llm import LLMClient

    with S3JsonlCostSink(bucket="my-bucket", prefix="cost_raw",
                         run_id="2026-07-28T09:00Z-abc123") as sink:
        client = LLMClient(spec, callsite_id="my-callsite", cost_sink=sink)
        client.complete(system="...", user_content="...")
    # one PUT per (date, run_id, callsite_id) on exit

**Buffering is the point, not an optimization.** An agentic loop makes
hundreds of calls; a sink that PUT per record would issue hundreds of S3
writes per run. Records accumulate in memory and flush as one JSONL object
per ``(date, run_id, callsite_id)`` — matching the shape the fleet's
retired per-frame tracker used, so downstream aggregators that glob
``*.jsonl`` under a date prefix need no change.

**Opting in is an environment fact, not a code fact.**
:func:`default_sink_from_env` builds a process-scoped sink from
``KREPIS_COST_SINK_BUCKET`` + ``KREPIS_COST_SINK_PREFIX``, and
:class:`krepis.llm.LLMClient` consults it whenever the caller passed no
``cost_sink``. That inversion is the whole point: while the sink was a
constructor argument, every call site had to remember to pass it, so cost
telemetry covered exactly the call sites whose authors happened to think
of it — measured 2026-08-13, one process (the Think Tank) out of every
LLM-calling stage in the Alpha Engine weekly pipeline
(``alpha-engine-config-I7179``). A new call site now emits by
construction, and *forgetting* is no longer expressible.

Nothing fleet-specific is added by that: with neither variable set the
default is ``None`` and a public consumer pays nothing.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import uuid
from collections.abc import Callable
from typing import Optional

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

logger = logging.getLogger(__name__)

__all__ = [
    "S3JsonlCostSink",
    "resolve_run_id",
    "default_sink_from_env",
    "flush_default_sink",
    "flush_cost_on_exit",
    "reset_default_sink_for_tests",
    "BUCKET_ENV_VAR",
    "PREFIX_ENV_VAR",
    "CostSinkConfigError",
    "DEFAULT_FLUSH_THRESHOLD",
    "MAX_RETAINED_MULTIPLE",
]

#: Environment variables that switch the process-default sink on.
#: Both must be set; either alone is a misconfiguration and raises.
BUCKET_ENV_VAR = "KREPIS_COST_SINK_BUCKET"
PREFIX_ENV_VAR = "KREPIS_COST_SINK_PREFIX"

#: Declared S3 surface (``krepis.s3_surface``): the VARIABLE, not a prefix, because where records go is the
#: consumer's deploy configuration. An unset variable resolves to nothing, as the sink then writes nowhere.
S3_SURFACE = (
    s3_surface.from_env_var(PREFIX_ENV_VAR, s3_surface.MODE_READWRITE),
)


class CostSinkConfigError(ValueError):
    """The default cost-sink environment is half-configured."""


def resolve_run_id(env_var: str = "KREPIS_RUN_ID") -> str:
    """Return a stable run identifier for this process.

    Reads ``env_var`` when set — orchestrators (Step Functions, CI, a
    dispatcher) generally already have a run id worth joining on, and
    inventing a second one destroys that join. Falls back to a random id so
    a sink is never unusable for want of configuration.

    **No format is imposed.** An earlier fleet aggregator required run ids to
    start with an ISO date and silently discarded 100% of production rows for
    17 days when a producer's id format changed
    (alpha-engine-config-I5206). Run ids are opaque here, deliberately.
    """
    value = os.environ.get(env_var, "").strip()
    return value or f"krepis-{uuid.uuid4().hex[:12]}"


class S3JsonlCostSink(BufferedS3Sink):
    """Buffer cost records and flush them as partitioned JSONL to S3.

    Key layout: ``{prefix}/{date}/{run_id}/{callsite_id}.{writer_id}.{seq}.jsonl``

    ``date`` comes from each record's own ``ts`` (UTC, set by :func:`krepis.cost.record_llm_call`), not from flush
    time. ``seq`` increments per flush of a group.

    Args:
        bucket: Destination S3 bucket.
        prefix: Key prefix, no trailing slash.
        run_id: Run identifier. Defaults to :func:`resolve_run_id`.
        s3_client: Injected boto3-style client; built lazily when omitted.
        flush_threshold: Auto-flush a group at this many buffered records.
        register_atexit: Flush at interpreter exit, for callers that forget to close. Disable in tests.

    Flush failures never raise. They are counted on ``flush_errors`` and their records are kept for the next flush.
    ``records_dropped`` counts what is lost for good, so that a run whose every PUT failed is told apart from one
    without a sink.
    """

    label = "cost sink"
    noun = "record"

    def __init__(
        self,
        *,
        bucket: str,
        prefix: str,
        run_id: Optional[str] = None,
        s3_client: Optional[S3Client] = None,
        flush_threshold: int = DEFAULT_FLUSH_THRESHOLD,
        register_atexit: bool = True,
    ) -> None:
        super().__init__(bucket=bucket, prefix=prefix, run_id=run_id or resolve_run_id(), s3_client=s3_client,
                         flush_threshold=flush_threshold, logger=logger)
        if register_atexit:
            atexit.register(self.flush)

    @property
    def records_written(self) -> int:
        return self._written

    @property
    def records_dropped(self) -> int:
        """Records lost for good: past the retained cap, or still buffered at :meth:`close`."""
        return self._dropped

    def __call__(self, record: Record) -> None:
        """Accept one cost record. This is the ``cost_sink`` callable."""
        # On the row too, not only in the key: readers build their tables from rows, and only the sink knows the run.
        # A run_id that the record already has wins.
        record.setdefault("run_id", self.run_id)
        group = (partition_date(record.get("ts")), str(record.get("callsite_id") or "unknown"))
        with self._lock:
            self._buffers[group].append(record)
            over = len(self._buffers[group]) >= self.flush_threshold
        if over:
            self.flush()

    def __enter__(self) -> "S3JsonlCostSink":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def flush(self) -> int:
        """Write every buffered group. Returns the number of objects PUT."""
        return self._write_groups()[0]

    def close(self) -> None:
        """Flush, then count anything still buffered as permanently lost."""
        self.flush()
        with self._lock:
            left = self._abandon()
        if left:
            logger.warning(
                "cost sink: close() with %d unflushed record(s) still buffered after a failed flush: PERMANENTLY LOST "
                "(flush_errors=%d, records_dropped=%d)", left, self.flush_errors, self.records_dropped)

    def _key(self, group: Group, seq: int) -> str:
        date, callsite_id = group
        return f"{self.prefix}/{date}/{self.run_id}/{callsite_id}.{self.writer_id}.{seq}.jsonl"

    def _body(self, records: list[Record]) -> bytes:
        return "\n".join(json.dumps(r, default=str) for r in records).encode("utf-8")

    def _put(self, key: str, body: bytes) -> None:
        self._client().put_object(Bucket=self.bucket, Key=key, Body=body, ContentType="application/x-ndjson")


_DEFAULT: "ProcessDefault[S3JsonlCostSink]" = ProcessDefault(
    label="cost sink", bucket_var=BUCKET_ENV_VAR, prefix_var=PREFIX_ENV_VAR, error=CostSinkConfigError,
    without="emit", disable="cost emission", logger=logger,
    counter=lambda sink: f"flush_errors={sink.flush_errors}, records_dropped={sink.records_dropped}")


def default_sink_from_env(*, s3_client: Optional[S3Client] = None) -> "Optional[S3JsonlCostSink]":
    """Return the process-scoped default sink, or ``None`` when unconfigured.

    Reads :data:`BUCKET_ENV_VAR` and :data:`PREFIX_ENV_VAR`. Neither set → ``None``. Both set → one
    :class:`S3JsonlCostSink` per process, shared by every :class:`krepis.llm.LLMClient` built in it. Exactly one set
    raises :exc:`CostSinkConfigError` at client construction, before the first billable call. The run id comes from
    :func:`resolve_run_id`.
    """
    return _DEFAULT.get(
        lambda bucket, prefix: S3JsonlCostSink(bucket=bucket, prefix=prefix, s3_client=s3_client))


def flush_default_sink() -> int:
    """Flush the process-default sink now. Returns the number of objects PUT.

    **Required at the end of every AWS Lambda handler that makes LLM calls.** A Lambda container is frozen between
    invocations, not exited, so ``atexit`` does not run: a handler that ends below :data:`DEFAULT_FLUSH_THRESHOLD`
    records would write nothing. Returns 0 when no default sink is configured, and never raises, so it can stand in a
    ``finally``.
    """
    return _DEFAULT.flush()


def flush_cost_on_exit(func: Callable[P, R]) -> Callable[P, R]:
    """Decorator: flush the process-default cost sink when ``func`` returns or raises.

    The Lambda-handler form of :func:`flush_default_sink`. It wraps the handler because a flush before each ``return``
    misses the return path that someone adds next. It never raises.

    Usage::

        @flush_cost_on_exit
        def handler(event, context):
            ...
    """
    return _DEFAULT.flush_on_exit(func)


def reset_default_sink_for_tests() -> None:
    """Drop the memoized process default. Tests only."""
    _DEFAULT.reset()
