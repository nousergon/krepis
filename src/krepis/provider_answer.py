"""What a provider's refusal of one call means.

Every probe asks a model for one token and reads the answer. A refusal is an
HTTP status and a body, and the meaning of that pair is the same for the daily
model probe, the weekly route probe and the hourly depth probe. This module is
that one reading, so a prepaid account that has run dry reads the same
everywhere: ``unfunded`` here, ``payment_required`` in the model probe.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

__all__ = ["OUT_OF_CREDIT", "MAYBE_OUT_OF_CREDIT", "out_of_credit", "classify", "ask"]

#: Phrases that only mean an empty account.
OUT_OF_CREDIT = (
    "credit balance is too low",
    "insufficient balance",
    "insufficient_quota",
    "credit_balance_exhausted",
    "used all available credits",
    "out of credits",
    "prepayment credits are depleted",
)
#: Phrases a rate limit can use too: a signal of an empty account, never proof of one.
MAYBE_OUT_OF_CREDIT = (
    "quota",
    "payment required",
    "billing",
)


def out_of_credit(status: int, text: str) -> bool:
    """Whether this answer names an empty account.

    ``402`` says so by itself. Any other ``4xx`` says so only when its text
    carries a phrase of :data:`OUT_OF_CREDIT`: a 400 or a 429 with "insufficient
    quota" is an account out of credit, and the status alone would read it as a
    bad request or a rate limit.
    """
    if status == 402:
        return True
    if not 400 <= status <= 499:
        return False
    cause = (text or "").casefold()
    return any(phrase in cause for phrase in OUT_OF_CREDIT)


def classify(status: int, body: str) -> str:
    """The verdict of one answer, in the order that decides it.

    Money comes before ``401``: an empty account answers ``401`` or ``403`` at
    some providers, and an alert that says "unauthorized" sends someone to look
    for a broken key instead of paying. The same is true of ``400`` and ``429``,
    which is why a phrase of either tuple is read before any status rule.

    A whole HTML page, or the opening of one, means the URL reached something
    that is not the model's API; a ``404`` whose body is a page is that, not a
    model that is not served.
    """
    text = (body or "").casefold()
    if status == 200:
        return "servable"
    if status == 0:
        return "timeout" if ("timeout" in text or "timed out" in text) else "unreachable"
    if any(phrase in text for phrase in ("dlp", "secret detected", "blocked by", "gitleaks")):
        return "dlp_blocked"
    if out_of_credit(status, text) or any(phrase in text for phrase in (*OUT_OF_CREDIT, *MAYBE_OUT_OF_CREDIT)):
        return "unfunded"
    if status in (401, 403):
        return "unauthorized"
    if "unknown upstream host" in text:
        return "route_unconfigured"
    if status == 429:
        return "cooled_down"
    head = (body or "").lstrip()[:200].casefold()
    if any(phrase in head for phrase in ("<!doctype", "<html", "<?xml", "<head", "<body")):
        return "wrong_path"
    if status == 404:
        return "not_served"
    return "error"


def ask(url: str, *, model: str, key: str, timeout: float, work: str | None = None) -> tuple[int, str]:
    """One chat completion's ``(status, body text)``; a connection failure is status 0.

    One attempt, never a retry: an answer this reads is a cost, and the probes
    that call it own their own cadence. A connection error is returned, never
    raised: its exception class name and text, under status 0, so a closed port
    is a verdict (``unreachable``) and not a defect of the caller. *work* is the
    kind that a router's rule wants stated for this model.
    """
    scheme = url.split(":", 1)[0].lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"not an http or https URL: {url!r}")
    stated = {"metadata": {"spend_logs_metadata": {"work": work}}} if work else {}
    payload = json.dumps({"model": model, "max_tokens": 1, "messages": [{"role": "user", "content": "ok"}], **stated}).encode()
    request = urllib.request.Request(
        f"{url}/chat/completions", data=payload, method="POST",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return int(resp.status), resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read().decode("utf-8", "replace")
    except urllib.error.URLError as exc:
        return 0, f"{type(exc).__name__}: {exc.reason}"
    except OSError as exc:
        return 0, f"{type(exc).__name__}: {exc}"
