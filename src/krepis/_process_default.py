"""One process-default sink, shared by the cost and trace sinks.

**Why this exists.** :mod:`krepis.cost_sink` and :mod:`krepis.trace_sink` each keep one sink per process, and the
machinery that does it is the same in both: a lock, the environment key the memoized sink was built for, a test that
both environment variables are set or neither, a flush, a decorator that flushes when a Lambda handler returns, and a
reset for tests. The second module's copy of it was copied from the first, so a fix — the unconditional log line, say
— had to be made twice and the copies drifted.

So the machinery lives here, once. :class:`ProcessDefault` holds the lock, the key and the sink. The two sink modules
each build one instance around their own environment variables, exception, logger and counters, and keep their public
functions as thin wrappers: names, signatures, docstrings and log text unchanged.

The environment alone is the memo key, exactly as in the implementations this replaces: a process has one sink, so a
lane that builds a fresh client per request gets the same buffer back rather than one PUT per call. The builder runs
only when the process's bucket, prefix or extra variable changed.

Nothing here knows what a sink is: :meth:`ProcessDefault.flush` writes through any object with a ``flush`` attribute,
and the modules supply the builder and the counter text.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from typing import Generic, Optional, TypeVar, cast

from krepis._s3_sink import P, R

__all__ = ["ProcessDefault"]

S = TypeVar("S")


class ProcessDefault(Generic[S]):
    """The process-scoped default sink: the lock, the key it was built for, and the sink.

    Args:
        label: What the sink is, for the log lines (``"cost sink"``, ``"trace sink"``).
        bucket_var: Environment variable holding the bucket.
        prefix_var: Environment variable holding the key prefix.
        error: Exception raised when exactly one of the two variables is set.
        without: What a process without the sink does not do, for the notice line (``"emit"``).
        disable: How a consumer silences that notice (``"cost emission"``).
        logger: The module's own logger: each module logs under its own name.
        counter: The module's own counters, as text for the flush line.
    """

    def __init__(
        self,
        *,
        label: str,
        bucket_var: str,
        prefix_var: str,
        error: type[ValueError],
        without: str,
        disable: str,
        logger: logging.Logger,
        counter: Callable[[S], str],
    ) -> None:
        self._label = label
        self._bucket_var = bucket_var
        self._prefix_var = prefix_var
        self._error = error
        self._without = without
        self._disable = disable
        self._logger = logger
        self._counter = counter
        self._lock = threading.Lock()
        # (bucket, prefix, extra variable) the memoized sink was built for; None = nothing memoized.
        self._key: Optional[tuple[str, str, str]] = None
        self._sink: Optional[S] = None
        self._quiet = False

    def get(
        self,
        build: Callable[[str, str], S],
        *,
        status_name: Optional[str] = None,
    ) -> Optional[S]:
        """Return the sink for the current environment, building it with ``build`` when the key changed.

        Reads :attr:`bucket_var` and :attr:`prefix_var`. Neither set -> ``None``. Exactly one set raises
        :attr:`error`, before the first billable call, naming the variable that is set and the one that is not: a
        half-configured process otherwise looks configured in whatever dashboard reads the environment.
        ``status_name`` is the module's one extra variable, if it has one. One sink per process: a caller asking again
        gets the same object back rather than a fresh buffer, which is one PUT per call.
        """
        bucket = os.environ.get(self._bucket_var, "").strip()
        prefix = os.environ.get(self._prefix_var, "").strip()
        if bool(bucket) != bool(prefix):
            set_var = self._bucket_var if bucket else self._prefix_var
            unset_var = self._prefix_var if bucket else self._bucket_var
            raise self._error(
                f"{set_var} is set but {unset_var} is missing: set both to switch the process-default "
                f"{self._label} on, or neither to leave it off"
            )
        if not bucket:
            return None
        key = (bucket, prefix, status_name or "")
        with self._lock:
            if self._sink is not None and self._key == key:
                return self._sink
            sink = build(bucket, prefix)
            self._key = key
            self._sink = sink
            return sink

    def current(self) -> Optional[S]:
        """The sink already built for this process, or ``None``. Never builds one and never raises."""
        with self._lock:
            sink = self._sink
        self._notice(sink is not None)
        return sink

    def flush(self) -> int:
        """Flush the current sink now. Returns the number of objects it wrote; 0 and no raise without a sink."""
        sink = self.current()
        if sink is None:
            return 0
        return self._flush_sink(sink)

    def flush_on_exit(self, func: Callable[P, R]) -> Callable[P, R]:
        """Decorator: flush the process default when ``func`` returns or raises. Never raises.

        The flush is logged on its own line when it fails, because the handler's result has already been produced
        and a crash here would turn a written result into a failed invocation.
        """
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            try:
                return func(*args, **kwargs)
            finally:
                sink = self.current()
                if sink is not None:
                    try:
                        self._flush_sink(sink)
                    except Exception as exc:  # noqa: BLE001 — a telemetry fault must not reach the caller
                        self._logger.error("%s: flush on handler exit failed: %s", self._label, exc)

        wrapper.__name__ = func.__name__
        wrapper.__qualname__ = func.__qualname__
        wrapper.__doc__ = func.__doc__
        wrapper.__module__ = func.__module__
        return wrapper

    def reset(self) -> None:
        """Drop the memoized sink. Tests only."""
        with self._lock:
            self._key = None
            self._sink = None
            self._quiet = False

    def _flush_sink(self, sink: S) -> int:
        flush = getattr(sink, "flush", None)
        written = cast(Callable[[], int], flush)() if callable(flush) else 0
        self._logger.info("%s: flushed %d object(s), %s", self._label, written, self._counter(sink))
        return written

    def _notice(self, configured: bool) -> None:
        """Say once per process that no sink is configured, so a silent telemetry gap is visible in the log."""
        if configured:
            return
        with self._lock:
            if self._quiet:
                return
            self._quiet = True
        self._logger.info(
            "%s: no process-default sink configured (%s / %s); this process will not %s. Set both variables to "
            "enable it, or silence this line by disabling %s.",
            self._label, self._bucket_var, self._prefix_var, self._without, self._disable,
        )
