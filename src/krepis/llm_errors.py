"""Tell a rejected LLM request from a provider that is unavailable.

A retry or a fallback helps when the provider is down, throttled or slow. It cannot help
when the request itself is refused, and the error of the fallback then hides the real
cause. So a permanent error is raised at once, as :class:`PermanentContractError`, with
the message of the model that refused the request.

The decision uses the HTTP status only, never a provider or model name.
"""

from __future__ import annotations

import re
from typing import Any, Optional

#: 4xx codes for a temporary condition: timeout, conflict, too early, rate limit.
TRANSIENT_4XX_STATUSES = frozenset({408, 409, 425, 429})

#: Overload, outside the standard codes.
OVERLOADED_STATUSES = frozenset({529})

#: Gateways often keep the upstream status only in the text. The phrase is matched, not
#: any three digits, so that a model id or token count is never read as a status.
_STATUS_IN_TEXT_RE = re.compile(r"[Ee]rror code:\s*(\d{3})\b")

#: LiteLLM appends the fallback's failure to the message of the original error.
_FALLBACK_NOISE_RE = re.compile(
    r"\n?(?:Received Model Group=|Error doing the fallback:|"
    r"Available Model Group Fallbacks=).*",
    re.DOTALL,
)


class PermanentContractError(RuntimeError):
    """The request was refused and will be refused again; do not retry it.

    The text starts with the refusing model's own message.
    """

    def __init__(
        self,
        cause_message: str,
        *,
        status_code: Optional[int],
        deployment: Optional[str] = None,
        model_group: Optional[str] = None,
        suppressed_fallback_error: str = "",
    ) -> None:
        self.cause_message = cause_message
        self.status_code = status_code
        self.deployment = deployment
        self.model_group = model_group
        self.suppressed_fallback_error = suppressed_fallback_error

        where = deployment or model_group or "the addressed deployment"
        message = (
            f"permanent_contract_error: {where} REFUSED this request "
            f"(HTTP {status_code if status_code is not None else '4xx'}). "
            f"Cause, verbatim from the model that rejected it: {cause_message}"
        )
        if model_group and deployment and model_group != deployment:
            message += f" [model_group={model_group}]"
        message += (
            ". This is a request-shape defect, not availability: retrying it "
            "and failing it over to another deployment cannot succeed, so "
            "neither was done."
        )
        if suppressed_fallback_error:
            message += (
                "\n\nNOT THE CAUSE — a fallback was attempted before this "
                "classification could stop it, and reported: "
                f"{suppressed_fallback_error}"
            )
        super().__init__(message)


def http_status_of(exc: BaseException) -> Optional[int]:
    """Return the HTTP status of ``exc``, or None if it cannot be found.

    Looks at the exception, then at its ``response``, then for ``Error code: N``
    in the text.
    """
    for attr in ("status_code", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int) and 100 <= value < 600:
            return value
        if isinstance(value, str) and value.isdigit() and 100 <= int(value) < 600:
            return int(value)

    response: Any = getattr(exc, "response", None)
    value = getattr(response, "status_code", None)
    if isinstance(value, int) and 100 <= value < 600:
        return value

    match = _STATUS_IN_TEXT_RE.search(str(exc))
    if match:
        return int(match.group(1))
    return None


def is_permanent_contract_error(exc: BaseException) -> bool:
    """Return True if ``exc`` is a 4xx refusal of the request itself.

    An error without a known status is not permanent, so it can still be retried.
    """
    if isinstance(exc, PermanentContractError):
        return True
    status = http_status_of(exc)
    if status is None:
        return False
    if status in OVERLOADED_STATUSES or status in TRANSIENT_4XX_STATUSES:
        return False
    return 400 <= status < 500


def split_fallback_noise(message: str) -> tuple[str, str]:
    """Split a message from LiteLLM into ``(cause, fallback_text)``."""
    match = _FALLBACK_NOISE_RE.search(message)
    if not match:
        return message.strip(), ""
    return message[: match.start()].strip(), message[match.start():].strip()


def as_permanent_contract_error(
    exc: BaseException,
    *,
    deployment: Optional[str] = None,
    model_group: Optional[str] = None,
) -> PermanentContractError:
    """Return the :class:`PermanentContractError` that replaces ``exc``."""
    if isinstance(exc, PermanentContractError):
        return exc
    cause, aside = split_fallback_noise(str(exc))
    return PermanentContractError(
        cause or type(exc).__name__,
        status_code=http_status_of(exc),
        deployment=deployment,
        model_group=model_group,
        suppressed_fallback_error=aside,
    )


def raise_if_permanent_contract_error(
    exc: BaseException,
    *,
    deployment: Optional[str] = None,
    model_group: Optional[str] = None,
) -> None:
    """Raise :class:`PermanentContractError` if ``exc`` is permanent, else return."""
    if is_permanent_contract_error(exc):
        raise as_permanent_contract_error(
            exc, deployment=deployment, model_group=model_group
        ) from exc
