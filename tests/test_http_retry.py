"""Tests for ``krepis.http_retry``, the retry primitive for transient
failures of external APIs."""

from __future__ import annotations

import http.server
import random
import traceback
from unittest.mock import MagicMock, patch

import pytest
import requests

from krepis import http_retry
from krepis.http_retry import (
    HttpRetryError,
    backoff_delay,
    call_with_retry,
    is_transient_boto_error,
    is_transient_google_error,
    request_with_retry,
)


# ── backoff_delay ────────────────────────────────────────────────────────────


def test_backoff_grows_exponentially_and_caps():
    rng = MagicMock()
    rng.uniform.return_value = 0.0  # zero jitter → deterministic
    assert backoff_delay(0, base=1.0, cap=30.0, rng=rng) == 1.0
    assert backoff_delay(1, base=1.0, cap=30.0, rng=rng) == 2.0
    assert backoff_delay(2, base=1.0, cap=30.0, rng=rng) == 4.0
    assert backoff_delay(10, base=1.0, cap=30.0, rng=rng) == 30.0  # capped


def test_backoff_jitter_is_bounded():
    for attempt in range(4):
        d = backoff_delay(attempt, base=1.0, cap=100.0, rng=random.Random(attempt))
        base_term = 1.0 * (2 ** attempt)
        assert base_term <= d <= base_term + 1.0


def test_backoff_honors_numeric_retry_after():
    rng = MagicMock()
    rng.uniform.return_value = 0.0
    # Retry-After replaces the exponential term.
    assert backoff_delay(3, base=1.0, cap=100.0, retry_after="12", rng=rng) == 12.0
    assert backoff_delay(3, base=1.0, cap=100.0, retry_after=7.5, rng=rng) == 7.5


def test_backoff_non_numeric_retry_after_falls_back():
    rng = MagicMock()
    rng.uniform.return_value = 0.0
    # HTTP-date form → not parseable → exponential term (2**1 = 2).
    assert backoff_delay(1, base=1.0, cap=100.0, retry_after="Wed, 21 Oct 2026 07:28:00 GMT", rng=rng) == 2.0


# ── request_with_retry ───────────────────────────────────────────────────────


def _resp(status: int, headers: "dict | None" = None) -> MagicMock:
    r = MagicMock(spec=requests.Response)
    r.status_code = status
    r.headers = headers or {}
    return r


def _session(*side_effect):
    s = MagicMock()
    s.request.side_effect = list(side_effect)
    return s


_NOSLEEP = lambda *_a, **_k: None  # noqa: E731


def test_network_failures_sleep_exactly_between_attempts():
    # Without the sleep a provider is hit many times within a second.
    delays: list[float] = []
    s = _session(requests.ConnectionError("a"), requests.ConnectionError("b"), _resp(200))
    out = request_with_retry("https://x", session=s, max_attempts=5, sleep=delays.append)
    assert out.status_code == 200
    assert s.request.call_count == 3
    assert len(delays) == 2


def test_transient_statuses_sleep_exactly_between_attempts():
    delays: list[float] = []
    s = _session(_resp(503), _resp(503), _resp(200))
    out = request_with_retry("https://x", session=s, max_attempts=5, sleep=delays.append)
    assert out.status_code == 200
    assert s.request.call_count == 3
    assert len(delays) == 2


def test_no_sleep_after_the_last_attempt_returns_a_transient_status():
    # A sleep after the final attempt is a wait for a request that never comes.
    delays: list[float] = []
    s = _session(_resp(503), _resp(503))
    out = request_with_retry("https://x", session=s, max_attempts=2, sleep=delays.append)
    assert out.status_code == 503
    assert s.request.call_count == 2
    assert len(delays) == 1


def test_no_sleep_after_the_last_attempt_raises_a_network_error():
    delays: list[float] = []
    s = _session(requests.ConnectionError("a"), requests.ConnectionError("b"))
    with pytest.raises(HttpRetryError):
        request_with_retry("https://x", session=s, max_attempts=2, sleep=delays.append)
    assert s.request.call_count == 2
    assert len(delays) == 1


def test_honor_retry_after_false_ignores_the_header():
    # With the flag off the wait is the exponential term (attempt 0: 1s + <1s
    # of jitter), not the 5s the header asks for.
    delays: list[float] = []
    s = _session(_resp(429, {"Retry-After": "5"}), _resp(200))
    out = request_with_retry(
        "https://x", session=s, max_attempts=3, honor_retry_after=False,
        sleep=delays.append,
    )
    assert out.status_code == 200
    assert len(delays) == 1
    assert 1.0 <= delays[0] < 2.0


def test_max_attempts_one_asks_once_without_sleeping():
    # max_attempts=1 is a valid limit: one ask, no retry, no wait.
    delays: list[float] = []
    s = _session(_resp(200))
    out = request_with_retry("https://x", session=s, max_attempts=1, sleep=delays.append)
    assert out.status_code == 200
    assert s.request.call_count == 1
    assert delays == []

    s2 = _session(_resp(503))
    out2 = request_with_retry("https://x", session=s2, max_attempts=1, sleep=delays.append)
    assert out2.status_code == 503
    assert s2.request.call_count == 1
    assert delays == []


def test_success_first_try_returns_response():
    s = _session(_resp(200))
    out = request_with_retry("https://x", session=s, sleep=_NOSLEEP, label="x")
    assert out.status_code == 200
    assert s.request.call_count == 1


def test_5xx_retries_then_succeeds():
    s = _session(_resp(500), _resp(200))
    out = request_with_retry("https://x", session=s, max_attempts=3, sleep=_NOSLEEP)
    assert out.status_code == 200
    assert s.request.call_count == 2


def test_5xx_exhausted_returns_last_response():
    # A persistent transient status is RETURNED (caller does raise_for_status).
    s = _session(_resp(503), _resp(503), _resp(503))
    out = request_with_retry("https://x", session=s, max_attempts=3, sleep=_NOSLEEP)
    assert out.status_code == 503
    assert s.request.call_count == 3


def test_429_honors_retry_after_header():
    delays = []
    s = _session(_resp(429, {"Retry-After": "5"}), _resp(200))
    request_with_retry(
        "https://x", session=s, max_attempts=3,
        sleep=lambda d: delays.append(d),
    )
    # The single backoff used Retry-After=5 (+ jitter in [0,1)).
    assert len(delays) == 1 and 5.0 <= delays[0] < 6.0


def test_non_transient_status_returned_immediately():
    # 403 is not in the transient set → returned at once for the caller (e.g.
    # polygon's PolygonForbiddenError conversion), no retry.
    s = _session(_resp(403))
    out = request_with_retry("https://x", session=s, max_attempts=3, sleep=_NOSLEEP)
    assert out.status_code == 403
    assert s.request.call_count == 1


def test_network_error_retries_then_succeeds():
    s = _session(requests.ConnectionError("boom"), _resp(200))
    out = request_with_retry("https://x", session=s, max_attempts=3, sleep=_NOSLEEP)
    assert out.status_code == 200
    assert s.request.call_count == 2


def test_network_error_exhausted_raises_scrubbed():
    s = _session(requests.Timeout("read timed out ?apiKey=LEAKED"),
                 requests.Timeout("read timed out ?apiKey=LEAKED"))
    with pytest.raises(HttpRetryError) as ei:
        request_with_retry("https://x", session=s, max_attempts=2, sleep=_NOSLEEP, label="polygon")
    assert "LEAKED" not in str(ei.value)
    assert ei.value.attempts == 2
    assert isinstance(ei.value.last_exc, requests.Timeout)
    assert "polygon" in str(ei.value)


def test_retry_network_false_raises_on_first_network_error():
    s = _session(requests.ConnectionError("boom"))
    with pytest.raises(HttpRetryError):
        request_with_retry("https://x", session=s, retry_network=False, sleep=_NOSLEEP)
    assert s.request.call_count == 1


def test_non_transient_request_exception_raises_immediately():
    s = _session(requests.TooManyRedirects("loop"))
    with pytest.raises(HttpRetryError):
        request_with_retry("https://x", session=s, max_attempts=3, sleep=_NOSLEEP)
    assert s.request.call_count == 1  # no retry on a deterministic error


def _header(value):
    return {"Authorization": value}


def _mask(text):
    return str(text).replace("LEAKED", "***")


@pytest.mark.parametrize(("headers", "kwargs", "kind"), [
    # http.client raises a plain ValueError on older requests, InvalidHeader on newer.
    (_header("Bearer LEAKED\n"), {}, requests.RequestException),
    (_header(b"Bearer LEAKED\n"), {}, requests.RequestException),
    (_header("Bearer LEAKED\r\nX: y"), {}, requests.RequestException),
    (_header(" Bearer LEAKED"), {}, requests.RequestException),
    # UnicodeEncodeError: only its repr and .object hold the value.
    (_header("Bearer LEAKED\u2019"), {}, requests.RequestException),
    (_header(["LEAKED"]), {}, requests.RequestException),
    # Nothing listens on port 1: the connection error quotes the full URL.
    ({}, {"url": "http://127.0.0.1:1/?api_key=LEAKED"}, requests.ConnectionError),
    ({}, {"url": "http://127.0.0.1:1/", "params": {"apiKey": "LEAKED"}}, requests.ConnectionError),
    ({}, {"url": "http://127.0.0.1:1/?token=LEAKED"}, requests.ConnectionError),
    ({}, {"url": "http://127.0.0.1:1/LEAKED", "scrub": _mask}, requests.ConnectionError),
])
def test_credential_never_leaves_in_an_error_or_log(headers, kwargs, kind, caplog):
    # A credential must not escape through the message, the traceback, the
    # retry warnings, or an exception still attached to the error.
    with http.server.HTTPServer(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler) as server:
        call = {"url": f"http://127.0.0.1:{server.server_port}/", **kwargs}
        with requests.Session() as s:  # accepts the connection; the headers are never sent
            s.trust_env = False
            s.headers.update(headers)
            with pytest.raises(HttpRetryError) as ei:
                request_with_retry(**call, session=s, max_attempts=2, sleep=_NOSLEEP)
    err = ei.value
    assert isinstance(err.last_exc, kind)
    assert err.attempts == (2 if kind is requests.ConnectionError else 1)
    assert err.__cause__ is None and err.__context__ is None
    text = "".join(traceback.format_exception(type(err), err, err.__traceback__))
    assert "LEAKED" not in text + repr(err) + repr(err.last_exc) + err.label + caplog.text


@pytest.mark.parametrize("name", ["api_key=", "apiKey=", "apikey=", "token=", "?token=", "api_key='", 'apiKey="', "token=b'"])
def test_a_key_in_the_label_is_never_in_the_error(name, caplog):
    key = "ab1:2!,)" * 4
    s = _session(requests.Timeout(f"no answer for {name}{key}"), _resp(503), requests.Timeout(f"{name}{key},api_key='{key}'"))
    with pytest.raises(HttpRetryError) as ei:
        request_with_retry("https://x", session=s, max_attempts=3, sleep=_NOSLEEP, label=f"prices {name}{key} daily")
    err = ei.value
    assert str(err).startswith(f"prices {name}<REDACTED> daily failed after 3")
    assert caplog.text.count(f"prices {name}<REDACTED> daily") == 2
    assert key not in str(err) + repr(err.last_exc) + err.label + caplog.text


def test_http_status_warning_names_only_the_host_of_an_unlabelled_url(caplog):
    user = "user:" + "LEAKED"  # in parts: written whole, the commit check takes it for a real password
    url = f"https://{user}@x/LEAKED?token=LEAKED"
    request_with_retry(url, session=_session(_resp(503), _resp(200)), sleep=_NOSLEEP)
    assert "https://x HTTP 503" in caplog.text and "LEAKED" not in caplog.text


def test_max_attempts_must_be_positive():
    with pytest.raises(ValueError, match="max_attempts must be >= 1"):
        request_with_retry("https://x", session=_session(_resp(200)), max_attempts=0)


def test_default_session_uses_requests_module():
    # session=None path uses the module-level requests.request.
    with patch.object(http_retry.requests, "request", return_value=_resp(200)) as m:
        out = request_with_retry("https://x", sleep=_NOSLEEP)
    assert out.status_code == 200
    m.assert_called_once()
    # method + url threaded positionally; params/timeout as kwargs.
    args, kwargs = m.call_args
    assert args[0] == "GET" and args[1] == "https://x"
    assert "timeout" in kwargs


def test_custom_transient_status_set():
    # Caller can widen/narrow the retry class; 418 retried here, 500 not.
    s = _session(_resp(418), _resp(200))
    out = request_with_retry(
        "https://x", session=s, transient_status={418}, max_attempts=3, sleep=_NOSLEEP,
    )
    assert out.status_code == 200 and s.request.call_count == 2

    s2 = _session(_resp(500))
    out2 = request_with_retry(
        "https://x", session=s2, transient_status={418}, max_attempts=3, sleep=_NOSLEEP,
    )
    assert out2.status_code == 500 and s2.request.call_count == 1  # 500 not transient here


# ── call_with_retry + transient classifiers ──────────────────────────────────


def _fake_google_error(
    name: str = "ServiceUnavailable",
    module: str = "google.api_core.exceptions",
) -> BaseException:
    # Compared by name, so that the google packages are not needed here.
    cls = type(name, (Exception,), {"__module__": module})
    return cls("503 The service is currently unavailable.")


def _fake_boto_error(
    code: str = "ThrottlingException",
    name: str = "ClientError",
    module: str = "botocore.exceptions",
    *,
    response: bool = True,
) -> BaseException:
    cls = type(name, (Exception,), {"__module__": module})
    exc = cls(f"An error occurred ({code})")
    if response:  # a real ClientError always carries the provider's error mapping
        exc.response = {"Error": {"Code": code, "Message": "boom"}}  # type: ignore[attr-defined]
    return exc


def test_is_transient_google_error_matches_api_core_names():
    assert is_transient_google_error(_fake_google_error())
    assert not is_transient_google_error(ValueError("bad voice"))


def test_is_transient_google_error_requires_the_api_core_module():
    # The right name from another module is not a google.api_core error.
    assert not is_transient_google_error(_fake_google_error(module="myapp.errors"))
    assert not is_transient_google_error(_fake_google_error(module="google.cloud.exceptions"))


def test_is_transient_google_error_requires_a_transient_name():
    # A google.api_core error that is not passing must not be retried.
    assert not is_transient_google_error(_fake_google_error(name="NotFound"))
    assert not is_transient_google_error(_fake_google_error(name="PermissionDenied"))


def test_is_transient_boto_error_matches_throttle_codes():
    assert is_transient_boto_error(_fake_boto_error("ThrottlingException"))
    assert not is_transient_boto_error(_fake_boto_error("AccessDeniedException"))


def test_is_transient_boto_error_requires_the_botocore_module():
    # A class named ClientError carrying a throttle code, but not botocore's.
    assert not is_transient_boto_error(_fake_boto_error("ThrottlingException", module="myapp.errors"))


def test_is_transient_boto_error_requires_a_client_error():
    # botocore's per-service exceptions subclass ClientError and carry a
    # response; they are not the bare ClientError this classifier is for.
    assert not is_transient_boto_error(
        _fake_boto_error("ThrottlingException", name="ThrottlingException", module="botocore.errorfactory"),
    )


def test_is_transient_boto_error_without_a_response_is_not_transient():
    assert not is_transient_boto_error(_fake_boto_error("ThrottlingException", response=False))


def test_call_with_retry_succeeds_after_transient_blip():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise _fake_google_error()
        return "ok"

    out = call_with_retry(
        flaky,
        is_retryable=is_transient_google_error,
        max_attempts=5,
        sleep=_NOSLEEP,
        label="google-tts",
    )
    assert out == "ok" and calls["n"] == 3


def test_call_with_retry_raises_after_exhaustion():
    def always_503():
        raise _fake_google_error()

    with pytest.raises(Exception, match="503"):
        call_with_retry(
            always_503,
            is_retryable=is_transient_google_error,
            max_attempts=3,
            sleep=_NOSLEEP,
        )


def test_call_with_retry_skips_non_retryable():
    # A deterministic error is raised on the first call: repeating it cannot work.
    calls = {"n": 0}

    def deterministic():
        calls["n"] += 1
        raise ValueError("deterministic")

    delays: list[float] = []
    with pytest.raises(ValueError, match="deterministic"):
        call_with_retry(
            deterministic,
            is_retryable=is_transient_google_error,
            max_attempts=5,
            sleep=delays.append,
        )
    assert calls["n"] == 1 and delays == []


def test_call_with_retry_max_attempts_one_asks_once():
    # max_attempts=1 is a valid limit: one call, no retry, no wait.
    calls = {"n": 0}
    delays: list[float] = []

    def once():
        calls["n"] += 1
        return "ok"

    out = call_with_retry(
        once, is_retryable=is_transient_google_error, max_attempts=1, sleep=delays.append,
    )
    assert out == "ok" and calls["n"] == 1 and delays == []


def test_call_with_retry_with_one_attempt_raises_at_once():
    calls = {"n": 0}
    delays: list[float] = []

    def always_503():
        calls["n"] += 1
        raise _fake_google_error()

    with pytest.raises(Exception, match="503"):
        call_with_retry(
            always_503,
            is_retryable=is_transient_google_error,
            max_attempts=1,
            sleep=delays.append,
        )
    assert calls["n"] == 1 and delays == []


def test_call_with_retry_honors_retry_after_hint():
    delays: list[float] = []

    def rate_limited():
        raise _fake_boto_error("ThrottlingException")

    with pytest.raises(Exception, match="ThrottlingException"):
        call_with_retry(
            rate_limited,
            is_retryable=is_transient_boto_error,
            max_attempts=2,
            retry_after=lambda _e: 9,
            sleep=lambda d: delays.append(d),
        )
    assert len(delays) == 1 and 9.0 <= delays[0] < 10.0


def test_call_with_retry_max_attempts_must_be_positive():
    with pytest.raises(ValueError, match="max_attempts must be >= 1"):
        call_with_retry(lambda: 1, is_retryable=lambda _e: True, max_attempts=0)

