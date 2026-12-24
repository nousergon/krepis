"""Replace yfinance's error lines by one coverage record per fetch.

yfinance logs several ERROR lines for each symbol without data, and an alerting log
handler turns each of them into its own report. Run a fetch under
:func:`quiet_yfinance` or :func:`yf_quiet`, then call :func:`log_yf_coverage` once.

This module does not import yfinance.
"""

from __future__ import annotations

import contextlib
import functools
import logging
from collections.abc import Callable, Collection, Generator, Mapping
from typing import TypeVar

__all__ = ["quiet_yfinance", "yf_quiet", "log_yf_coverage"]


@contextlib.contextmanager
def quiet_yfinance() -> Generator[None, None, None]:
    """Silence yfinance's logger below CRITICAL inside the block.

    Report the failures with :func:`log_yf_coverage`. The previous level is
    restored on exit, also after an exception.
    """
    yf_logger = logging.getLogger("yfinance")
    prior_level = yf_logger.level
    yf_logger.setLevel(logging.CRITICAL)
    try:
        yield
    finally:
        yf_logger.setLevel(prior_level)


_R = TypeVar("_R")


def yf_quiet(fn: Callable[..., _R]) -> Callable[..., _R]:
    """Decorator form of :func:`quiet_yfinance`."""

    @functools.wraps(fn)
    def wrapper(*args: object, **kwargs: object) -> _R:
        with quiet_yfinance():
            return fn(*args, **kwargs)

    return wrapper


def log_yf_coverage(
    logger: logging.Logger,
    kind: str,
    requested: Collection[str],
    covered: Collection[str] | Mapping[str, object],
    *,
    error_on_empty: bool = False,
    note: str = "",
) -> None:
    """Log the symbols without data as one record; log nothing if there are none.

    Args:
        logger: The caller's logger.
        kind: Short name of the artifact, for example ``"closes"``.
        requested: Every symbol that was asked for.
        covered: The symbols with data, or a mapping keyed by them.
        error_on_empty: Log at ERROR instead of WARNING when no symbol has data.
        note: Text appended to the message.
    """
    missing = sorted(set(requested) - set(covered))
    if not missing:
        return
    suffix = f" — {note}" if note else ""
    if error_on_empty and not covered:
        logger.error(
            "%s: yfinance returned NO data for any of %d requested symbols (%s) "
            "— full-miss on a load-bearing artifact (provider outage?)%s",
            kind, len(missing), ", ".join(missing), suffix,
        )
        return
    logger.warning(
        "%s: no yfinance data for %d/%d symbols: %s%s",
        kind, len(missing), len(requested), ", ".join(missing), suffix,
    )
