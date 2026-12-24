"""What the S3 telemetry sinks share: a buffer of records that survives a failed PUT, and one sink per process.

:mod:`krepis.cost_sink` and :mod:`krepis.trace_sink` say what a record is and how an object is named and encoded.
"""

from __future__ import annotations

import functools
import logging
import os
import threading
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable
from typing import ClassVar, Generic, ParamSpec, Protocol, TypeVar, cast

#: The date partition and the call site. One object holds records of one group.
Group = tuple[str, str]
Record = dict[str, object]

#: Flush a group on its own once it holds this many records: one PUT for the usual agentic loop, and a bound on what
#: a process that dies without a clean shutdown loses.
DEFAULT_FLUSH_THRESHOLD = 200
#: What a group keeps after repeated failures, in multiples of the threshold. Past it the oldest are dropped and counted.
MAX_RETAINED_MULTIPLE = 10


class S3Client(Protocol):
    def put_object(self, **kwargs: object) -> object: ...


def partition_date(timestamp: object) -> str:
    """The date of a record's own UTC timestamp, so that it lands on the day of its call.

    ``unknown-date`` when there is none: today's date would be a plausible wrong answer, which is harder to notice.
    """
    if isinstance(timestamp, str) and len(timestamp) >= 10 and timestamp[4] == "-" and timestamp[7] == "-":
        return timestamp[:10]
    return "unknown-date"


class BufferedS3Sink(ABC):
    """Buffer records by group and write each group as one object per flush.

    **A failed PUT never raises**: a telemetry fault must not take down the work it measures. It is logged at ERROR and
    counted on ``flush_errors``, and its records go back to the front of their buffer for the next flush, up to
    :data:`MAX_RETAINED_MULTIPLE` thresholds.
    """

    #: How the log names the sink, such as ``cost sink``, and one of its records.
    label: ClassVar[str]
    noun: ClassVar[str]

    def __init__(self, *, bucket: str, prefix: str, run_id: str, s3_client: S3Client | None, flush_threshold: int,
                 logger: logging.Logger) -> None:
        for name, value in (("bucket", bucket), ("prefix", prefix)):
            if not value or not isinstance(value, str):  # pyright: ignore[reportUnnecessaryIsInstance] - callers are untyped
                raise ValueError(f"{type(self).__name__} requires a non-empty {name}")
        self.bucket: str = bucket
        self.prefix: str = prefix.rstrip("/")
        self.run_id: str = run_id
        #: Part of every key, so two processes that share a run id never overwrite each other's records.
        self.writer_id: str = uuid.uuid4().hex[:8]
        self.flush_threshold: int = max(1, int(flush_threshold))
        #: Failed PUTs of a group. A later flush may still write its records.
        self.flush_errors: int = 0
        self._written: int = 0
        #: Lost for good: past the cap, or still buffered at close.
        self._dropped: int = 0
        self._logger: logging.Logger = logger
        self._s3: S3Client | None = s3_client
        self._buffers: dict[Group, list[Record]] = defaultdict(list)
        self._seq: dict[Group, int] = defaultdict(int)
        self._lock: threading.Lock = threading.Lock()
        self._flush_lock: threading.Lock = threading.Lock()
        self._closed: bool = False

    @abstractmethod
    def _key(self, group: Group, seq: int) -> str:
        """The object key of one flush of a group."""

    @abstractmethod
    def _body(self, records: list[Record]) -> bytes:
        """The object's content."""

    @abstractmethod
    def _put(self, key: str, body: bytes) -> None:
        """Send one object. It stands in the sink's own module, beside the ``S3_SURFACE`` that declares the write."""

    def _put_done(self, key: str) -> None:
        """Called with the lock held after a group was written."""

    def _put_failed(self, error: Exception) -> None:
        """Called after the PUT of a group failed."""

    def _write_groups(self) -> tuple[int, int]:
        """Write every buffered group. Returns how many objects were written and how many failed.

        A sequence number is reserved before its PUT and never used again, also not on a retry, so overlapping flushes
        own different objects. A gap does no harm: readers list by prefix.
        """
        with self._flush_lock, self._lock:
            groups = {group: records for group, records in self._buffers.items() if records}
            self._buffers.clear()
            seqs = {group: self._seq[group] for group in groups}
            for group in groups:
                self._seq[group] += 1
        failed = {group: records for group, records in groups.items()
                  if not self._put_group(group, seqs[group], records)}
        if failed:
            self._requeue(failed)
        return len(groups) - len(failed), len(failed)

    def _put_group(self, group: Group, seq: int, records: list[Record]) -> bool:
        key, body = self._key(group, seq), self._body(records)
        try:
            self._put(key, body)
        except Exception as exc:  # noqa: BLE001 - see the class docstring; a freshness check on the prefix catches sustained loss
            with self._lock:
                self.flush_errors += 1
            self._put_failed(exc)
            self._logger.error("%s PUT failed for s3://%s/%s (%d %s(s)): %s",
                               self.label, self.bucket, key, len(records), self.noun, exc)
            return False
        with self._lock:
            self._written += len(records)
            self._put_done(key)
        return True

    def _requeue(self, failed: dict[Group, list[Record]]) -> None:
        """Put failed groups back in front of what arrived during their PUT, so records stay in order."""
        cap = self.flush_threshold * MAX_RETAINED_MULTIPLE
        with self._lock:
            for group, records in failed.items():
                if self._closed:
                    self._dropped += len(records)
                    continue
                merged = records + self._buffers[group]
                overflow = max(0, len(merged) - cap)
                if overflow:
                    self._dropped += overflow
                    self._logger.error(
                        "%s: dropping %d %s(s) for %s past the retained cap (%d) after repeated flush failures; %d dropped so far",
                        self.label, overflow, self.noun, group, cap, self._dropped)
                self._buffers[group] = merged[overflow:]

    def _abandon(self) -> int:
        """Close the buffer and count what is left as lost, because no flush follows. Call it with the lock held."""
        self._closed = True
        left = sum(map(len, self._buffers.values()))
        self._dropped += left
        self._buffers.clear()
        return left

    def _client(self) -> S3Client:
        if self._s3 is None:
            import boto3  # pyright: ignore[reportMissingTypeStubs]

            self._s3 = cast(S3Client, boto3.client("s3"))  # pyright: ignore[reportUnknownMemberType]
        return self._s3

    @abstractmethod
    def flush(self) -> int:
        """Write what is buffered. Returns the number of record objects written. Never raises."""


S = TypeVar("S", bound=BufferedS3Sink)
P = ParamSpec("P")
R = TypeVar("R")


class ProcessDefault(Generic[S]):
    """The one sink that a process builds from its environment.

    Clients share it, so a program that makes a client per request still writes one object per group.
    """

    def __init__(self, *, label: str, bucket_var: str, prefix_var: str, error: type[ValueError], without: str,
                 disable: str, logger: logging.Logger) -> None:
        self._label: str = label
        self._vars: tuple[str, str] = (bucket_var, prefix_var)
        self._error: type[ValueError] = error
        self._without: str = without
        self._disable: str = disable
        self._logger: logging.Logger = logger
        self._sink: S | None = None
        self._key: tuple[str, ...] | None = None
        self._lock: threading.Lock = threading.Lock()

    def get(self, build: Callable[[str, str], S], *settings: str) -> S | None:
        """The sink, built again only when its environment or *settings* changed, or None when it is not configured.

        One variable without the other raises: with no sink instead, a typo in a deployment would look like a process
        that was never meant to emit.
        """
        bucket, prefix = (os.environ.get(name, "").strip() for name in self._vars)
        if not bucket and not prefix:
            return None
        if not bucket or not prefix:
            missing, present = self._vars if not bucket else self._vars[::-1]
            raise self._error(
                f"{present} is set but {missing} is not. The default {self._label} needs both; a half-configured "
                f"environment would {self._without} nothing while looking exactly like one that was never configured. "
                f"Set {missing}, or unset {present} to disable {self._disable} deliberately.")
        # The declared run id, not the resolved one, which is random at each call when the variable is unset.
        key = (bucket, prefix, os.environ.get("KREPIS_RUN_ID", "").strip(), *settings)
        with self._lock:
            if self._sink is None or self._key != key:
                self._sink = build(bucket, prefix)
                self._key = key
                self._logger.info("%s: process default active -> s3://%s/%s (run_id=%s)",
                                  self._label, bucket, prefix, self._sink.run_id)
            return self._sink

    def current(self) -> S | None:
        with self._lock:
            return self._sink

    def flush(self) -> int:
        """Flush the sink now. 0 when there is none."""
        sink = self.current()
        return 0 if sink is None else sink.flush()

    def flush_on_exit(self, func: Callable[P, R], counts: Callable[[S], str]) -> Callable[P, R]:
        """*func*, followed by a flush whether it returns or raises. The log says what was flushed, also when nothing was."""

        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            try:
                return func(*args, **kwargs)
            finally:
                try:
                    sink = self.current()
                    if sink is None:
                        self._logger.debug("%s: no process-default sink configured, nothing to flush on handler exit", self._label)
                    else:
                        written = sink.flush()
                        self._logger.info("%s: flushed %d object(s) on handler exit (%s)", self._label, written, counts(sink))
                except Exception:  # noqa: BLE001 - telemetry never fails the work
                    self._logger.exception("%s: flush on handler exit failed", self._label)

        return wrapper

    def reset(self) -> None:
        with self._lock:
            self._sink = None
            self._key = None
