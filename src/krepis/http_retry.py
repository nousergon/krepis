"""Retries with limited exponential backoff and jitter.

- :func:`request_with_retry`: one HTTP request.
- :func:`call_with_retry`: any callable, with :func:`is_transient_google_error` and
  :func:`is_transient_boto_error` as ready-made tests.
- :func:`backoff_delay` and :func:`scrub_api_keys`: the parts, for a caller with its own
  loop.
"""

from __future__ import annotations

import logging as _logging
import random as _random
import re
import time as _time
from typing import Callable, Iterable, Mapping, TypeVar, cast
from urllib.parse import urlsplit

import requests

_DEFAULT_LOGGER = _logging.getLogger(__name__)

_T = TypeVar("_T")

# Other 4xx codes are the caller's error, and a retry cannot help.
DEFAULT_TRANSIENT_STATUS: "frozenset[int]" = frozenset({429, 500, 502, 503, 504})

# ``requests`` puts the whole URL into its exceptions, and with it these parameters.
_API_KEY_RE = re.compile(r"(?:api_key|apiKey)=[^&\s]+")


def scrub_api_keys(msg: object) -> str:
    """Replace the values of ``api_key=`` and ``apiKey=`` with ``***``."""
    return _API_KEY_RE.sub(lambda m: m.group(0).split("=", 1)[0] + "=***", str(msg))


class HttpRetryError(RuntimeError):
    """The request failed on the network after all attempts, or was invalid.

    The original error can quote a key, so it is never attached: ``__cause__`` is
    empty and ``last_exc`` is a stand-in. For a network error the stand-in has the
    same ``requests`` class and a text without URL queries; for any other error it
    is a ``RequestException`` that names only the class.
    """

    def __init__(self, label: str, attempts: int, last_exc: BaseException) -> None:
        self.label = label
        self.attempts = attempts
        self.last_exc = last_exc
        super().__init__(
            scrub_api_keys(
                f"{label or 'request'} failed after {attempts} attempt(s): {last_exc}"
            )
        )


_NETWORK_ERRORS = (requests.Timeout, requests.ConnectionError)


def _stand_in(exc: Exception, scrub: Callable[[object], str]) -> requests.RequestException:
    """A copy of ``exc`` that is safe to raise, log or attach."""
    for cls in type(exc).__mro__:
        if issubclass(cls, _NETWORK_ERRORS) and cls.__module__ == requests.exceptions.__name__:
            return cls(scrub(re.sub(r"\?\S+", "?***", str(exc))))
    return requests.RequestException(type(exc).__name__)


def _origin(url: str) -> str:
    """Scheme and host only: user info, path and query can each hold a credential."""
    try:
        parts = urlsplit(url)
        return f"{parts.scheme}://{parts.hostname}"
    except ValueError:
        return "request"


def backoff_delay(
    attempt: int,
    *,
    base: float = 1.0,
    cap: float = 30.0,
    retry_after: "str | float | None" = None,
    rng: "_random.Random | None" = None,
) -> float:
    """Return a delay in seconds: ``min(base * 2**attempt + U(0, base), cap)``.

    ``attempt`` starts at 0. A numeric ``retry_after`` replaces the exponential
    term; an HTTP date is ignored. ``rng`` is for tests.
    """
    wait: "float | None" = None
    if retry_after is not None:
        try:
            wait = float(retry_after)
        except (TypeError, ValueError):
            wait = None
    if wait is None:
        # Exponentiation's inferred type is imprecise; this product is numeric.
        wait = cast(float, base * (2 ** attempt))
    jitter = (rng or _random).uniform(0, base)
    return min(wait + jitter, cap)


def request_with_retry(
    url: str,
    *,
    method: str = "GET",
    params: Mapping[
        str, str | bytes | int | float | Iterable[str | bytes | int | float] | None
    ] | None = None,
    session: "requests.Session | None" = None,
    timeout: float = 15.0,
    max_attempts: int = 3,
    backoff_base: float = 1.0,
    backoff_cap: float = 30.0,
    transient_status: Iterable[int] = DEFAULT_TRANSIENT_STATUS,
    retry_network: bool = True,
    honor_retry_after: bool = True,
    scrub: Callable[[object], str] = scrub_api_keys,
    logger: "_logging.Logger | None" = None,
    label: str = "",
    sleep: Callable[[float], None] = _time.sleep,
) -> requests.Response:
    """Send a request, retry transient failures and return the last response.

    Retries statuses in ``transient_status`` (honouring ``Retry-After``) and, with
    ``retry_network``, timeouts and connection errors.

    A transient status that remains after ``max_attempts`` is returned and does
    not raise; the caller checks the status.

    Raises :class:`HttpRetryError` for a network error that remains, and at once
    for a request that cannot succeed (bad URL, invalid header, too many
    redirects). Raises ``ValueError`` if ``max_attempts`` is below 1.

    ``scrub`` cleans every error text. A warning holds only ``label`` or, without
    one, the scheme and host of the URL.
    """
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")
    log = logger or _DEFAULT_LOGGER
    tag = label or _origin(url)
    transient = frozenset(transient_status)
    requester = (session or requests).request
    resp: "requests.Response | None" = None
    for attempt in range(max_attempts):
        last = attempt == max_attempts - 1
        failure: "requests.RequestException | None" = None
        try:
            resp = requester(method, url, params=params or {}, timeout=timeout)
        except (requests.RequestException, ValueError) as exc:
            # ValueError: http.client and header encoding raise it unwrapped.
            failure = _stand_in(exc, scrub)
        # Handled outside the except block so that not even __context__ holds
        # the original error.
        if failure is not None:
            # Only a network error is worth a retry.
            if last or not retry_network or not isinstance(failure, _NETWORK_ERRORS):
                raise HttpRetryError(scrub(label), attempt + 1, failure)
            delay = backoff_delay(attempt, base=backoff_base, cap=backoff_cap)
            log.warning(
                "%s transient %s — backing off %.1fs (attempt %d/%d)",
                tag, type(failure).__name__, delay, attempt + 1, max_attempts,
            )
            sleep(delay)
            continue

        assert resp is not None
        if resp.status_code in transient and not last:
            retry_after = resp.headers.get("Retry-After") if honor_retry_after else None
            delay = backoff_delay(
                attempt, base=backoff_base, cap=backoff_cap, retry_after=retry_after,
            )
            log.warning(
                "%s HTTP %d — backing off %.1fs (attempt %d/%d)",
                tag, resp.status_code, delay, attempt + 1, max_attempts,
            )
            sleep(delay)
            continue
        return resp

    # A transient status remained.
    assert resp is not None
    return resp


# ── Retry of any callable ────────────────────────────────────────────────────


# Compared by name, so that the google packages are not needed here.
DEFAULT_TRANSIENT_GOOGLE_EXCEPTIONS: "frozenset[str]" = frozenset({
    "ServiceUnavailable",
    "InternalServerError",
    "DeadlineExceeded",
    "ResourceExhausted",
    "Aborted",
})

DEFAULT_TRANSIENT_BOTO_ERROR_CODES: "frozenset[str]" = frozenset({
    "ThrottlingException",
    "TooManyRequestsException",
    "ServiceUnavailable",
    "InternalFailure",
    "InternalServerError",
    "ProvisionedThroughputExceededException",
})


def is_transient_google_error(
    exc: BaseException,
    *,
    names: Iterable[str] = DEFAULT_TRANSIENT_GOOGLE_EXCEPTIONS,
) -> bool:
    """Return True for a ``google.api_core`` error in ``names``."""
    mod = type(exc).__module__
    return mod.startswith("google.api_core") and type(exc).__name__ in frozenset(names)


def is_transient_boto_error(
    exc: BaseException,
    *,
    codes: Iterable[str] = DEFAULT_TRANSIENT_BOTO_ERROR_CODES,
) -> bool:
    """Return True for a botocore ``ClientError`` whose code is in ``codes``."""
    if type(exc).__name__ != "ClientError" or not type(exc).__module__.startswith("botocore"):
        return False
    # ClientError's untyped response carries the provider's nested error mapping.
    response = cast("dict[str, dict[str, str]]", getattr(exc, "response", None) or {})
    code = (response.get("Error") or {}).get("Code", "")
    return code in frozenset(codes)


def call_with_retry(
    fn: Callable[[], _T],
    *,
    is_retryable: Callable[[BaseException], bool],
    max_attempts: int = 3,
    backoff_base: float = 1.0,
    backoff_cap: float = 30.0,
    retry_after: "Callable[[BaseException], str | float | None] | None" = None,
    label: str = "",
    logger: "_logging.Logger | None" = None,
    sleep: "Callable[[float], None]" = _time.sleep,
) -> _T:
    """Return ``fn()``, retrying when ``is_retryable(exc)`` is true.

    After ``max_attempts`` the original exception is raised. ``retry_after(exc)``
    can return the server's hint in seconds, as in :func:`backoff_delay`. Raises
    ``ValueError`` if ``max_attempts`` is below 1.
    """
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")
    log = logger or _DEFAULT_LOGGER
    tag = label or "call"
    for attempt in range(max_attempts):
        try:
            return fn()
        except BaseException as exc:
            if not is_retryable(exc) or attempt == max_attempts - 1:
                raise
            hint = retry_after(exc) if retry_after is not None else None
            delay = backoff_delay(
                attempt, base=backoff_base, cap=backoff_cap, retry_after=hint,
            )
            log.warning(
                "%s transient %s — backing off %.1fs (attempt %d/%d)",
                tag, type(exc).__name__, delay, attempt + 1, max_attempts,
            )
            sleep(delay)
    raise RuntimeError(f"{tag} failed after {max_attempts} attempts")  # pragma: no cover
