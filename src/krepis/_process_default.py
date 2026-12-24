"""Shared lifecycle for an optional process-scoped sink."""

import functools
import logging
import os
import threading
from collections.abc import Callable
from typing import Generic, ParamSpec, TypeVar

S = TypeVar("S")
P = ParamSpec("P")
R = TypeVar("R")


class ProcessDefault(Generic[S]):
    def __init__(self, flush: Callable[[S], int]) -> None:
        self._lock = threading.Lock()
        self._key: tuple[str, ...] | None = None
        self._sink: S | None = None
        self._flush = flush

    def environment(self, bucket_var: str, prefix_var: str, error: type[Exception],
        *, kind: str, verb: str, disable: str,
    ) -> tuple[str, str] | None:
        bucket = os.environ.get(bucket_var, "").strip()
        prefix = os.environ.get(prefix_var, "").strip()
        if not bucket and not prefix:
            return None
        if not bucket or not prefix:
            missing, present = (bucket_var, prefix_var) if not bucket else (prefix_var, bucket_var)
            raise error(
                f"{present} is set but {missing} is not. The default {kind} sink "
                f"needs both; a half-configured environment would {verb} nothing "
                f"while looking exactly like one that was never configured. Set "
                f"{missing}, or unset {present} to disable {disable} deliberately."
            )
        return bucket, prefix

    def get(self, key: tuple[str, ...], build: Callable[[], S], activated: Callable[[S], None]) -> S:
        with self._lock:
            if self._sink is None or self._key != key:
                self._sink, self._key = build(), key
                activated(self._sink)
            return self._sink

    @property
    def current(self) -> S | None:
        with self._lock:
            return self._sink

    def flush(self) -> int:
        sink = self.current
        return 0 if sink is None else self._flush(sink)

    def flush_on_exit(self, func: Callable[P, R], *, logger: logging.Logger,
        absent: str, failed: str, log_flushed: Callable[[S, int], None],
    ) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            try:
                return func(*args, **kwargs)
            finally:
                try:
                    sink = self.current
                    if sink is None:
                        logger.debug(absent)
                    else:
                        log_flushed(sink, self._flush(sink))
                except Exception:  # noqa: BLE001 — telemetry never fails the work
                    logger.exception(failed)
        return wrapper

    def reset(self) -> None:
        with self._lock:
            self._sink, self._key = None, None
