"""The process-default sink machinery :mod:`krepis.cost_sink` shares with
:mod:`krepis.trace_sink`.

**Why this exists.** Both sink modules keep exactly one sink per process:
a lock, a memo key naming what the sink was built from, a check that both
environment variables are set or neither is, a ``flush``, a decorator that
flushes when a Lambda handler returns, and a reset for tests. The trace
version was copied from the cost version, so every fix to that machinery —
the unconditional log line, the ``finally`` flush on the exception path —
had to be made twice, and the copy that was not fixed looked correct.

So the machinery ships once, here, and each module keeps only what is
genuinely its own: the environment variable names, the exception it raises
when they are half-set, the sink type it builds, and the counters it names
on its log lines.

**Not public.** The leading underscore says so: consumers import
:func:`krepis.cost_sink.default_sink_from_env` and
:func:`krepis.trace_sink.default_trace_sink_from_env`, and the per-module
functions are thin wrappers that keep their names, signatures, docstrings
and log text.

**The key is the declared configuration, not the resolved one.** Each
module keys its memo on the environment values it read (plus whatever else
distinguishes one sink configuration from another — the trace status name,
say), never on the resolved run id, which is freshly minted on every call
when ``KREPIS_RUN_ID`` is unset. Keying on that would rebuild the sink —
and therefore its buffer — per client, which is exactly the
one-PUT-per-call shape the sinks exist to avoid. Nor does the injected
client join the key: one process has one sink, and a second
``default_sink_from_env()`` call reuses it however it was first built.

**Every read of the memo goes through the lock.** The builder runs under
it too, so a caller can never observe a half-built module state: the memo
holds either a fully constructed sink or none at all.
"""

from __future__ import annotations

import functools
import logging
import os
import threading
from typing import Callable, Generic, Optional, ParamSpec, Protocol, Tuple, TypeVar, cast

_SinkT = TypeVar("_SinkT", bound="_FlushableSink")
_P = ParamSpec("_P")
_F = TypeVar("_F", bound=Callable[..., object])

__all__ = [
    "ProcessDefaultSink",
    "read_both_or_neither",
]


class _FlushableSink(Protocol):
    """What the shared machinery needs of a sink: ``flush`` returning a count.

    A protocol rather than a base class: the two sinks are duck-typed against
    boto3 and must not inherit machinery they do not use.
    """

    def flush(self) -> int:
        """Write what is buffered; return the number of objects written."""
        ...


def read_both_or_neither(
    bucket_var: str,
    prefix_var: str,
    exc_type: "Callable[[str], Exception]",
    message: "Callable[[str, str], str]",
) -> "Optional[Tuple[str, str]]":
    """Read the two environment variables, or raise when only one is set.

    Returns ``(bucket, prefix)`` when both are set, and ``None`` — meaning
    "no sink configured, deliberately" — when neither is. Exactly one set
    raises ``exc_type(message(present, missing))``.

    **Half-configured must raise, not fall through to "no sink".** A
    process that names a bucket and forgets the key prefix (or vice versa)
    reads exactly like a process that was never meant to emit, and the two
    are indistinguishable on every surface until an invoice arrives:
    nothing errors, nothing logs, and the destination prefix simply keeps
    not growing, which looks like a quiet week.
    """
    bucket = os.environ.get(bucket_var, "").strip()
    prefix = os.environ.get(prefix_var, "").strip()
    if not bucket and not prefix:
        return None
    if not bucket or not prefix:
        missing = bucket_var if not bucket else prefix_var
        present = prefix_var if not bucket else bucket_var
        raise exc_type(message(present, missing))
    return bucket, prefix


class ProcessDefaultSink(Generic[_SinkT]):
    """One sink per process, rebuilt only when its configuration changes.

    The sink type must offer ``flush() -> int``; the decorator's counter
    summary comes from :meth:`_counters`, which the owning module overrides
    because it is the only layer that knows what its sink counts.

    Args:
        name: How this module's log lines name themselves, e.g.
            ``"cost sink"``. Every line this class logs is prefixed with it.
        logger: The owning module's logger, passed in rather than derived,
            so each module keeps logging under its own logger name instead
            of both landing under ``krepis._process_default`` and losing
            that distinction in every log filter a consumer wrote.
        bucket_var: Environment variable holding the destination bucket.
        prefix_var: Environment variable holding the key prefix.
        exc_type: Exception class raised when exactly one variable is set.
        exc_message: ``(present, missing)`` → the message that exception
            carries; the owning module words its own.
        build: ``(bucket, prefix)`` → the sink. Called at most once per
            configuration, under the lock, and responsible for the sink's
            own ``atexit`` registration.

    Every public method is safe to call without a sink configured: ``flush``
    returns ``0`` and the decorator only logs, so a caller may invoke them
    unconditionally without knowing whether telemetry is switched on.
    """

    def __init__(
        self,
        *,
        name: str,
        logger: logging.Logger,
        bucket_var: str,
        prefix_var: str,
        exc_type: "Callable[[str], Exception]",
        exc_message: "Callable[[str, str], str]",
        build: "Callable[[str, str], _SinkT]",
    ) -> None:
        self.name = name
        self.logger = logger
        self.bucket_var = bucket_var
        self.prefix_var = prefix_var
        self._exc_type = exc_type
        self._exc_message = exc_message
        self._build = build
        self._lock = threading.Lock()
        self._sink: "Optional[_SinkT]" = None
        self._key: "Optional[Tuple[str, ...]]" = None

    def use_builder(self, build: "Callable[[str, str], _SinkT]") -> None:
        """Point the next build at ``build``. Does not disturb the memo.

        For a caller that injects a collaborator (an S3 client) on the first
        ``default_sink_from_env()`` call it makes. The memo is keyed on the
        declared configuration, not on the builder, because one process has
        one sink: a second call must get the sink the first one built, not a
        second buffer.
        """
        with self._lock:
            self._build = build

    # ── the sink ─────────────────────────────────────────────────────

    def for_key(self, key: "Tuple[str, ...]") -> "Optional[_SinkT]":
        """Return the memoized sink, building it when ``key`` changed.

        ``key`` names whatever distinguishes one configuration from another
        beyond the bucket and prefix (the trace status name, say); the
        bucket and prefix are prepended from the environment.

        ``None`` when :func:`read_both_or_neither` says the environment is
        unconfigured; the memo is then left alone rather than cleared, so a
        later configured call reuses whatever it had.
        """
        env = read_both_or_neither(
            self.bucket_var, self.prefix_var, self._exc_type, self._exc_message
        )
        if env is None:
            return None
        bucket, prefix = env
        with self._lock:
            full_key = (bucket, prefix, *key)
            if self._sink is None or self._key != full_key:
                self._sink = self._build(bucket, prefix)
                self._key = full_key
            return self._sink

    @property
    def current(self) -> "Optional[_SinkT]":
        """The sink this process is using, or ``None`` when none is built."""
        with self._lock:
            return self._sink

    # ── flushing ─────────────────────────────────────────────────────

    def flush(self) -> int:
        """Flush the current sink now. Returns how many objects it wrote.

        **Required at the end of every AWS Lambda handler that emits**:
        a Lambda container is frozen between invocations, not exited, so
        ``atexit`` does not run. A handler that finishes below the buffering
        threshold otherwise writes NOTHING, and the container may be
        reclaimed hours later without ever unfreezing to a normal shutdown.

        Returns 0 when no sink is configured; never raises, because the
        sinks swallow and count their own failures — a telemetry fault must
        not take down the work it was measuring.
        """
        sink = self.current
        if sink is None:
            return 0
        return sink.flush()

    def flush_on_exit(self, func: _F) -> _F:
        """Decorator: flush when ``func`` returns, including on an exception.

        Wrapping the handler rather than flushing before each ``return`` is
        deliberate: a handler grows return paths over time — a dry-run short
        circuit, an early validation bail, an exception branch — and a
        per-return call covers the paths that existed when someone last
        thought about it. The one added next is the one that silently stops
        emitting. Flushing in ``finally`` keeps records that describe spend
        really incurred, even when the handler failed afterwards.

        **Logs the outcome unconditionally, not only ``if n``.** A flush
        that wrote zero objects and a run with no sink configured are
        otherwise indistinguishable: a run whose every PUT failed produced
        no signal from this decorator at all. So a configured sink gets an
        INFO line naming the counters — supplied by the owning module's
        :meth:`_counters` — and an unconfigured one gets a DEBUG line,
        never the same message.

        The flush never raises, so it cannot turn a successful handler into
        a failed one.
        """
        counters = self._counters

        @functools.wraps(func)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> object:
            try:
                return func(*args, **kwargs)
            finally:
                try:
                    sink = self.current
                    if sink is None:
                        self.logger.debug(
                            "%s: no process-default sink configured — "
                            "nothing to flush on handler exit",
                            self.name,
                        )
                    else:
                        n = sink.flush()
                        self.logger.info(
                            "%s: flushed %d object(s) on handler exit (%s)",
                            self.name, n, counters(sink),
                        )
                except Exception:  # noqa: BLE001 — telemetry never fails the work
                    self.logger.exception(
                        "%s: flush on handler exit failed", self.name
                    )

        return cast("_F", wrapper)

    def _counters(self, sink: _SinkT) -> str:
        """The counter summary the decorator's INFO line carries.

        The base form names nothing, because this class does not know what
        its sink counts; the owning modules override it to name their own
        counters.
        """
        return "counters not reported"

    # ── tests ────────────────────────────────────────────────────────

    def reset(self) -> None:
        """Drop the memoized process default. Tests only."""
        with self._lock:
            self._sink = None
            self._key = None
