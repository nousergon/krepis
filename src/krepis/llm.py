"""One LLM client over two transports.

- **anthropic**: the native Anthropic SDK, for its server-side ``web_search``
  tool, ``cache_control`` prompt caching and forced-tool structured output.
  Payloads are built by :mod:`krepis.anthropic_payload`.
- **openai**: the OpenAI SDK pointed at any OpenAI-compatible ``base_url``.
  Structured output uses strict ``response_format=json_schema`` where the model
  supports it and falls back to instructions plus tolerant extraction.

The transport is configuration: a :class:`~krepis.llm_config.ModelSpec` from
:func:`krepis.llm_config.resolve_model_spec`.

There is no silent change of provider. A failed call raises :exc:`LLMError`, and a
capability that the transport lacks raises :exc:`~krepis.llm_config.LLMConfigError`.
"""

from __future__ import annotations

import functools
from copy import copy
from inspect import getattr_static
import json
import logging
import os
import queue
import random as _random
import re
import threading
import time as _time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import (
    Callable, Iterable, Iterator, List, Mapping, Optional, Protocol, Sequence,
    TypeVar, cast,
)

from krepis.anthropic_payload import (
    build_messages_payload,
    build_web_search_tool,
)
from krepis.cost import openai_cached_tokens, usage_count, usage_field
from krepis.llm_config import (
    ROUTER_EDGE_PROVIDER,
    TRANSPORT_ANTHROPIC,
    LLMConfigError,
    ModelSpec,
)
from krepis.router import served_model_for_deployment
# Names the SSM parameter in the router-edge failure message.
from krepis.secrets import SSM_PREFIX as _SSM_PREFIX
from krepis.llm_search import (
    Citation,
    SearchEvent,
    extract_anthropic_citations,
    extract_anthropic_search_events,
    extract_openrouter_citations,
    final_text_after_last_tool,
)
from krepis.session_dlp import (
    DLP_DISABLED,
    DLP_SCAN_ERROR,
    check_request,
    dlp_enabled,
)

from krepis.llm_trace import (
    TraceContext,
    RenderedSource,
    RenderedSources,
    SourceBlock,
    bind_sources,
    build_trace_record,
    new_span_id,
    record_emission_failure,
    resolve_capture_mode,
    resolve_trace_context,
    usage_unreported,
)

logger = logging.getLogger(__name__)


# PEP 544 protocols describe the SDK surface used here without importing either
# optional provider at module load time. Compatible endpoints and injected clients
# use the same surface; provider extensions remain opaque objects.
class _Message(Protocol):
    content: str | None


class _Choice(Protocol):
    message: _Message


class _CreateEndpoint(Protocol):
    def create(self, **kwargs: object) -> object: ...


class _RawResponse(Protocol):
    def parse(self) -> object: ...


class _Completions(_CreateEndpoint, Protocol):
    with_raw_response: _CreateEndpoint


class _Chat(Protocol):
    completions: _Completions


class _Transport(Protocol):
    messages: _CreateEndpoint
    chat: _Chat


class _SdkModel(Protocol):
    def model_dump(self, *, mode: str, exclude_unset: bool, by_alias: bool) -> dict[str, object]: ...


class _ParsedModel(Protocol):
    def model_dump(self) -> dict[str, object]: ...


class _ModelSchema(Protocol):
    def model_json_schema(self) -> dict[str, object]: ...

    def model_validate(self, obj: object) -> _ParsedModel: ...


_Parsed = _ParsedModel | dict[str, object]


class _AnthropicMessage(Protocol):
    content: list[object]


def _utcnow() -> datetime:
    """The wall clock trace timestamps read. A seam for tests."""
    return datetime.now(timezone.utc)


# Module-level, not per client: a consumer may build a client per request, and
# the condition belongs to the process. Each result records it in `dlp_verdict`.
_DLP_DISABLED_WARNED: bool = False


def _warn_dlp_disabled_once() -> None:
    """Emit the administratively-disabled DLP warning, at most once."""
    global _DLP_DISABLED_WARNED
    if _DLP_DISABLED_WARNED:
        return
    # This legacy name is mutable; callers reset it to re-enable the warning.
    _DLP_DISABLED_WARNED = True  # pyright: ignore[reportConstantRedefinition]
    logger.warning(
        "dlp: DISABLED for this process — KREPIS_DLP_DISABLED is set. "
        "krepis.session_dlp is the only DLP control on paths that cannot "
        "reach the localhost egress proxy (Lambda, spot boxes), so outbound "
        "request bodies are leaving UNSCANNED. Every LLMResult from this "
        "process carries dlp_verdict=%r.",
        DLP_DISABLED,
    )


#: Alert source for a fallback-engaged alert. It needs a row in the alert-tier
#: registry (``krepis.alert_tiers``); without one, the alert pages.
FALLBACK_ALERT_SOURCE = "krepis.llm.fallback"

def _fallback_cause(headers: Mapping[str, str], response_id: str) -> str:
    """Use the first failure's type and code from LiteLLM's error history."""
    try:
        errors = cast(object, json.loads(headers.get("x-litellm-fallback-errors", "[]")))
    except ValueError:
        errors = []
    if isinstance(errors, list) and errors and isinstance(first := cast(object, errors[0]), dict):
        # Use structured fields only. Provider error messages can contain request data.
        error = cast("dict[str, object]", first)
        error_type = error.get("type")
        code = error.get("code")
        if isinstance(error_type, str) and re.fullmatch(r"[\w.-]{1,100}", error_type):
            if isinstance(code, str) and re.fullmatch(r"[\w.-]{1,40}", code):
                return f"{error_type} ({code})"
            return error_type
    return (
        "primary failed; cause not reported by the router. "
        f"Check the LiteLLM proxy error log for call {response_id or '(ID unavailable)'}"
    )


def _check_fallback_transition(
    group: str,
    fallback_used: bool,
    served_model: str,
    primary: str,
    cause: str,
) -> str | None:
    """Claim a group transition across processes and confirm it on delivery."""
    try:
        from krepis import _dedup, alerts

        identity = f"llm-fallback:{group}"
        claimed, _, settle = _dedup.claim_state_marker(
            alerts.DEFAULT_DEDUP_BUCKET,
            _dedup.marker_key(identity, marker_prefix=alerts.DEDUP_MARKER_PREFIX),
            dedup_key=identity,
            state=fallback_used,
        )
        if not claimed:
            return None
        if fallback_used:
            message = (
                f"LLM group {group!r} FALLBACK ENGAGED: configured primary {primary}, "
                f"serving substitute {served_model}, failure cause: {cause}."
            )
            logger.warning("%s", message)
            outcome = alerts.publish(
                message,
                severity="warning",
                source=FALLBACK_ALERT_SOURCE,
                identity_key=identity,
                action="nothing",
                raise_on_total_failure=False,
            )
        else:
            message = f"LLM group {group!r} PRIMARY RESTORED: {primary} is serving again."
            logger.info("%s", message)
            outcome = alerts.publish_clear(
                message, source=FALLBACK_ALERT_SOURCE, identity_key=identity,
            )
        sent = outcome.any_ok
        if settle is not None:
            settle(sent)
        if not sent:
            raise RuntimeError("no delivery surface accepted the alert")
        return None
    except Exception as exc:  # noqa: BLE001 - the LLM call has already succeeded
        detail = f"{type(exc).__name__}: {exc}"
        logger.error("fallback transition for group %r was NOT delivered: %s", group, detail)
        return detail


def _resolve_group_served_model(resp: object, *, spec: ModelSpec) -> str:
    """Return the real model that served a call through a router, or raise.

    ``spec.model`` can be a group alias ("low", "med") or a deployment name
    (``{group}-{model}``). Neither has a price card, so neither may be returned
    as the served model. A deployment name is resolved through the model
    registry to its upstream model id.

    Raises :exc:`~krepis.llm_config.LLMConfigError` when the response names no
    model, echoes an alias whose primary is not known, or names a deployment
    of this group that the local registry does not have.
    """
    served_model = getattr(resp, "model", "") or ""
    if served_model and served_model == spec.model and spec.group_primary_model:
        # LiteLLM echoes the requested group name exactly when no fallback
        # occurred, so the group's primary served the call. A fallback response
        # carries another name and is handled below.
        return spec.group_primary_model
    if served_model and served_model == spec.model and "-" in served_model:
        # The router served the deployment that was addressed. The "-" check
        # keeps bare group names away from the registry, which may not exist
        # on this host.
        upstream = served_model_for_deployment(served_model)
        if upstream:
            return upstream
    if served_model and served_model != spec.model:
        # A server-side fallback. The group is the first "-"-delimited segment
        # of either form of spec.model. An upstream model id reported directly
        # does not share that prefix and is returned as it is.
        group = spec.model.split("-", 1)[0]
        if served_model.startswith(f"{group}-"):
            upstream = served_model_for_deployment(served_model)
            if upstream:
                return upstream
            raise LLMConfigError(
                f"provider={spec.provider!r} group={group!r} "
                f"addressed={spec.model!r}: the router reported served model "
                f"{served_model!r}, which is shaped like a derived deployment "
                f"name for this group but does not resolve through the local "
                f"LLM_MODEL_REGISTRY.yaml. The router and this consumer are "
                f"reading different registries."
            )
        return served_model
    hidden = getattr(resp, "_hidden_params", None)
    raise LLMConfigError(
        f"provider={spec.provider!r} group={spec.model!r}: the router "
        f"response did not report a served model distinct from the group "
        f"alias (model field was {served_model!r}). Refusing to bill or "
        f"record the call under the alias — it is not a real model and "
        f"carries no price card. "
        f"A group-addressed spec must carry `group_primary_model` — set by "
        f"krepis.router.resolve_group_spec() since that resolver returns a group name — so "
        f"an echo of the group name (which litellm sends exactly when NO "
        f"fallback occurred) can be billed to the primary the resolution "
        f"named. This spec does not carry one, so it was hand-built or built "
        f"by an older krepis, and guessing a member is worse than refusing. "
        f"resp._hidden_params={hidden!r}"
    )


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)

# Some open-weight models write their own tool-call protocol tokens into
# ``message.content``, and a gateway does not always intercept them. The pattern
# is generic because each vendor has its own tokens.
_CONTROL_TOKEN_RE = re.compile(r"<\|[a-zA-Z0-9_]{1,60}\|>")

_JSON_INSTRUCTION = (
    "\n\nRespond with ONLY a single JSON object matching this JSON Schema — "
    "no prose, no markdown fences:\n{schema}"
)

# ── structured-output rungs ───────────────────────────────────────────────
#
# native (strict ``response_format=json_schema``)
#   → tool_emulation (a forced single-tool call whose input is the object)
#   → prompt_only (instruction, tolerant extraction, bounded repair)
#
# The caller gets a validated object or an exception, and every result records
# its rung in ``StructuredResult.structured_output_rung``.
_STRUCTURED_RUNG_NATIVE = "native"
_STRUCTURED_RUNG_TOOL_EMULATION = "tool_emulation"
_STRUCTURED_RUNG_PROMPT_ONLY = "prompt_only"

# A provider can refuse ``response_format`` at request time although the registry
# declares support. The call then goes down one rung. Matched on the wording,
# because a 400 can also mean that the schema is malformed, which must raise.
_RESPONSE_FORMAT_REFUSAL_RE = re.compile(
    r"response[_ ]?format",
    re.IGNORECASE,
)
_RESPONSE_FORMAT_REFUSAL_CAUSE_RE = re.compile(
    r"unavailable|unsupported|not supported|not available|not enabled",
    re.IGNORECASE,
)


def _is_response_format_refusal(exc: BaseException) -> bool:
    """True when *exc* is a provider refusing ``response_format`` itself.

    The message must name the parameter and say that it is unavailable. A
    rejected schema is the caller's defect and must keep raising.
    """
    text = str(exc)
    return bool(
        _RESPONSE_FORMAT_REFUSAL_RE.search(text)
        and _RESPONSE_FORMAT_REFUSAL_CAUSE_RE.search(text)
    )

# Backoff between attempts of the retry loops below. The SDK's ``max_retries``
# covers status and connection failures only, not failures inside a 200 body.
_RETRY_BASE_DELAY_S = 2.0
_RETRY_DELAY_CAP_S = 30.0


def _retry_backoff_sleep(attempt: int) -> None:
    """Sleep before re-issuing attempt ``attempt`` (0-indexed, already failed)."""
    delay = min(_RETRY_BASE_DELAY_S * (2**attempt), _RETRY_DELAY_CAP_S)
    _time.sleep(_random.uniform(0, delay))


class NullChoicesError(Exception):
    """A 200 response whose ``choices`` is null or empty.

    Some gateways report an upstream failure in the body of a 200, with an
    ``error`` object beside null ``choices``, and the SDK raises nothing. A
    typed exception lets the retry loops handle it.
    """


def _first_choice(resp: object) -> _Choice:
    """Return ``resp.choices[0]`` or raise :class:`NullChoicesError`."""
    choices = getattr(resp, "choices", None)
    if not choices:
        raise NullChoicesError(
            f"provider returned no choices "
            f"(error={getattr(resp, 'error', None)!r}, "
            f"id={getattr(resp, 'id', None)!r}, "
            f"model={getattr(resp, 'model', None)!r})"
        )
    return cast(_Choice, choices[0])


def _empty_content_diagnostics(resp: object, choice: object) -> str:
    """One line on why ``message.content`` came back empty.

    ``max_tokens`` bounds reasoning and content together, so a reasoning model
    can spend it all on its trace; other causes are a refusal, a filter, or
    content in another field. ``finish_reason`` alone does not separate them,
    the reasoning-token count and the populated field names do.
    """
    # Never raises: reading an SDK object's attributes can raise, and a
    # diagnostic must not break the call it describes.
    try:
        msg = getattr(choice, "message", None)
        usage = getattr(resp, "usage", None)
        details = getattr(usage, "completion_tokens_details", None)
        reasoning = getattr(msg, "reasoning_content", None) or getattr(
            msg, "reasoning", None
        )
        # A provider's non-standard fields, such as `reasoning_content`, live
        # in pydantic's extras and are missing from `vars()`.
        attrs = (
            dict(cast(dict[str, object], vars(msg)))
            if msg is not None and hasattr(msg, "__dict__") else {}
        )
        attrs.update(getattr(msg, "model_extra", None) or {})
        fields = sorted(k for k, v in attrs.items() if v not in (None, "", [], {}))
        return (
            f"finish_reason={getattr(choice, 'finish_reason', None)!r} "
            f"native_finish_reason="
            f"{getattr(choice, 'native_finish_reason', None)!r} "
            f"completion_tokens={getattr(usage, 'completion_tokens', None)!r} "
            f"reasoning_tokens={getattr(details, 'reasoning_tokens', None)!r} "
            f"reasoning_chars="
            f"{len(reasoning) if isinstance(reasoning, str) else None} "
            f"populated_message_fields={fields} "
            f"response_type={type(resp).__name__} "
            f"id={getattr(resp, 'id', None)!r} "
            f"model={getattr(resp, 'model', None)!r}"
        )
    except Exception as exc:  # noqa: BLE001 — see the three-part rationale above
        return (
            f"diagnostics unavailable: introspecting the response raised "
            f"{exc.__class__.__name__}: {exc} "
            f"(response_type={type(resp).__name__})"
        )


def _choice_text(resp: object, *, caller_raises_on_empty: bool = False) -> str:
    """First choice's message content, stripped. Raises on null choices.

    Empty content is logged with its diagnostics and returned as ``""``. The
    level is ERROR by default, because the caller of a plain completion gets no
    other signal. It is WARNING with ``caller_raises_on_empty``, where the
    caller raises with the same diagnostics, and DEBUG when the message has
    tool calls, because empty content is then normal. ``finish_reason`` alone
    does not count as a tool call.
    """
    choice = _first_choice(resp)
    text = (getattr(choice.message, "content", None) or "").strip()
    if not text:
        if caller_raises_on_empty:
            level = logging.WARNING
        elif _has_tool_calls(choice.message):
            level = logging.DEBUG
        else:
            level = logging.ERROR
        logger.log(
            level,
            "llm: EMPTY message.content on a successful response — %s",
            _empty_content_diagnostics(resp, choice),
        )
    return text


def _has_tool_calls(message: object) -> bool:
    """Whether ``message`` carries at least one structured tool call.

    Only a non-empty list or tuple counts.
    """
    tool_calls = getattr(message, "tool_calls", None)
    return (
        isinstance(tool_calls, (list, tuple))
        and len(cast(Sequence[object], tool_calls)) > 0
    )


class LLMError(RuntimeError):
    """A call failed after its bounded retries.

    ``usage`` holds the :class:`LLMUsage` of the failed attempts, which were
    billed too.
    """

    def __init__(self, message: str, *, usage: "Optional[LLMUsage]" = None) -> None:
        super().__init__(message)
        self.usage = usage


class BudgetExhaustedError(LLMError):
    """The completion budget ran out before any content was produced.

    The fix is a larger ``max_tokens``, not another prompt. A retry under the
    same budget cannot succeed, so :meth:`LLMClient.structured` retries once
    under a doubled one (:meth:`LLMClient._escalated_budget`). Empty content
    with ``finish_reason='stop'`` is another fault and is retried normally.
    """


def _budget_exhausted_error(
    *,
    spec: "ModelSpec",
    max_tokens: int,
    stop_signal: str,
    reasoning_tokens: object = None,
    usage: "Optional[LLMUsage]" = None,
) -> "BudgetExhaustedError":
    """Build the error, with one message for every transport."""
    return BudgetExhaustedError(
        f"provider={spec.provider} model={spec.model}: the completion budget "
        f"was exhausted before any content was produced — max_tokens="
        f"{max_tokens}, {stop_signal}, reasoning_tokens={reasoning_tokens!r}. "
        f"On a reasoning model max_tokens bounds reasoning AND content "
        f"together, so the trace consumed the whole budget and nothing was "
        f"left to answer with. Raise the budget for this ask — not the "
        f"prompt, and not the schema.",
        usage=usage,
    )


#: Factor by which an exhausted ``max_tokens`` is raised for the one escalated
#: retry of :meth:`LLMClient.structured`.
#:
#: A larger fixed ceiling would not do: the reasoning tokens of the same prompt
#: vary widely, and calls cut off at the ceiling never show how many they needed.
_BUDGET_ESCALATION_FACTOR = 2.0


def _count_attempt(resp: object, into: "Optional[LLMUsage]") -> "LLMUsage":
    """Count one response into *into*, marking it if its usage is not reported.

    The mark is only ever set, so a later attempt that did report cannot hide
    it.
    """
    usage = into or LLMUsage()
    usage.attempts += 1
    if usage_unreported(getattr(resp, "usage", None)):
        usage.usage_unknown = True
        logger.error(
            "llm: no complete usage arrived from model=%s — this call's "
            "spend is UNKNOWN and will not be priced; it is not a zero-cost "
            "call.",
            getattr(resp, "model", None),
        )
    return usage


def _add_provider_cost(
    usage: "LLMUsage", cost: "Optional[float]", *, attempts_before: int
) -> None:
    """Add one more part's provider-reported *cost* to *usage*.

    The total is kept only while every attempt reported a cost, because a
    partial sum would pass for the price of the whole call. ``None`` sends the
    call to the price card.
    """
    if cost is None or (attempts_before and usage.provider_cost_usd is None):
        usage.provider_cost_usd = None
    else:
        usage.provider_cost_usd = (usage.provider_cost_usd or 0.0) + float(cost)


def _absorb_usage(into: "LLMUsage", other: "Optional[LLMUsage]") -> None:
    """Add *other*'s counters into *into*, in place.

    Used for attempts that raised: their tokens were billed too.
    """
    if other is None:
        return
    if other.attempts:
        # Before the counters change: this needs the earlier attempt count.
        _add_provider_cost(
            into, other.provider_cost_usd, attempts_before=into.attempts
        )
    for name in (
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "cached_in_input_tokens",
        "cache_create_tokens",
        "cache_create_1h_tokens",
        "prompt_cache_miss_tokens",
        "reasoning_tokens",
        "web_search_requests",
        "web_fetch_requests",
        "budget_escalations",
        "attempts",
    ):
        setattr(into, name, getattr(into, name) + getattr(other, name, 0))
    # A maximum, never a sum; see LLMUsage.reasoning_tokens_max_attempt.
    into.reasoning_tokens_max_attempt = max(
        into.reasoning_tokens_max_attempt,
        getattr(other, "reasoning_tokens_max_attempt", 0),
    )
    # Sticky: a merged total with an unreported part must not be priced as
    # complete.
    if getattr(other, "usage_unknown", False):
        into.usage_unknown = True


def _reject_budget_exhausted(
    resp: object,
    text: str,
    *,
    spec: "ModelSpec",
    max_tokens: int,
    usage: "Optional[LLMUsage]" = None,
) -> None:
    """Raise :exc:`BudgetExhaustedError` for an empty, length-capped response.

    No-op unless the content is empty and the provider stopped at the ceiling.
    With content, it is ordinary truncation that the caller may still parse.
    """
    if text:
        return
    choice = _first_choice(resp)
    if getattr(choice, "finish_reason", None) != "length":
        return
    details = getattr(getattr(resp, "usage", None), "completion_tokens_details", None)
    raise _budget_exhausted_error(
        spec=spec,
        max_tokens=max_tokens,
        stop_signal="finish_reason='length'",
        reasoning_tokens=getattr(details, "reasoning_tokens", None),
        usage=usage,
    )


# ── streaming ─────────────────────────────────────────────────────────────

#: Default inter-chunk idle budget for a streamed call, in seconds. It bounds how
#: long the model may be silent, not how long the generation takes.
DEFAULT_STREAM_IDLE_TIMEOUT_S = 90.0


class StreamingUnsupportedError(LLMConfigError):
    """``stream=True`` on a route whose registry entry does not declare it.

    Never a quiet non-streaming call. The fix is ``capabilities.streaming:
    true`` on the registry entry, once streaming is known to work there.
    """

class StreamIdleTimeoutError(LLMError):
    """A stream went silent for longer than its inter-chunk idle budget.

    ``partial_text``, ``chunks``, ``finish_reason`` and ``usage`` hold what had
    arrived.
    """

    def __init__(
        self,
        message: str,
        *,
        usage: "Optional[LLMUsage]" = None,
        partial_text: str = "",
        chunks: int = 0,
        idle_timeout: float = 0.0,
        elapsed: float = 0.0,
        finish_reason: Optional[str] = None,
        reasoning_chars: int = 0,
    ) -> None:
        super().__init__(message, usage=usage)
        self.partial_text = partial_text
        #: Characters of reasoning received. ``partial_text`` holds answer
        #: content only, so this tells a model that is still reasoning from an
        #: empty stream.
        self.reasoning_chars = reasoning_chars
        self.chunks = chunks
        self.idle_timeout = idle_timeout
        self.elapsed = elapsed
        self.finish_reason = finish_reason


class StreamTotalTimeoutError(LLMError):
    """A stream ran longer than its total wall-clock budget.

    Unlike :class:`StreamIdleTimeoutError`, the route kept producing chunks and
    took too long. Retry classifiers tell the two apart by type.
    """

    def __init__(
        self,
        message: str,
        *,
        usage: "Optional[LLMUsage]" = None,
        partial_text: str = "",
        chunks: int = 0,
        total_timeout: float = 0.0,
        elapsed: float = 0.0,
        finish_reason: Optional[str] = None,
        reasoning_chars: int = 0,
    ) -> None:
        super().__init__(message, usage=usage)
        self.partial_text = partial_text
        #: Characters of reasoning received; see :class:`StreamIdleTimeoutError`.
        self.reasoning_chars = reasoning_chars
        self.chunks = chunks
        self.total_timeout = total_timeout
        self.elapsed = elapsed
        self.finish_reason = finish_reason


_STREAM_ITEM = "item"
_STREAM_ERROR = "error"
_STREAM_DONE = "done"


class _StreamIdle(Exception):
    """Internal signal: the pump produced nothing within the idle budget."""


class _StreamTotalExceeded(Exception):
    """Internal signal: the stream ran past its total wall-clock budget."""


def _close_stream(stream: Iterable[object]) -> None:
    """Release an abandoned stream's connection.

    An error on closing is logged at DEBUG, so that it cannot replace the
    timeout that is being raised.
    """
    closer = getattr(stream, "close", None)
    if closer is None:
        return
    try:
        closer()
    except Exception as exc:  # noqa: BLE001 — see the three-part rationale above
        logger.debug("stream close raised while aborting: %s", exc)


def _iter_with_idle_timeout(
    stream: Iterable[object], *, idle_timeout: float, total_timeout: Optional[float] = None
) -> Iterator[object]:
    """Yield items from *stream*, bounding the silence between them.

    *total_timeout* also bounds the whole iteration. Raises
    :class:`_StreamIdle` or :class:`_StreamTotalExceeded`.

    A blocking ``next()`` on a provider stream cannot be interrupted, so a
    daemon thread iterates and the consumer waits on a queue. The thread is not
    joined: the caller closes the stream after an abort, and the pending read
    then fails. Each wait is capped by the remaining total, because a stream
    that keeps producing chunks never goes idle.
    """
    q: queue.Queue[tuple[str, object]] = queue.Queue()

    def _pump() -> None:
        try:
            for item in stream:
                q.put((_STREAM_ITEM, item))
        except BaseException as exc:  # noqa: BLE001 — forwarded verbatim
            q.put((_STREAM_ERROR, exc))
        finally:
            q.put((_STREAM_DONE, None))

    threading.Thread(
        target=_pump, name="krepis-llm-stream", daemon=True
    ).start()

    started = _time.monotonic()
    while True:
        wait = idle_timeout
        if total_timeout is not None:
            remaining = total_timeout - (_time.monotonic() - started)
            if remaining <= 0:
                raise _StreamTotalExceeded() from None
            wait = min(idle_timeout, remaining)
        try:
            kind, payload = q.get(timeout=wait)
        except queue.Empty:
            if total_timeout is not None and (
                _time.monotonic() - started
            ) >= total_timeout:
                raise _StreamTotalExceeded() from None
            raise _StreamIdle() from None
        if kind == _STREAM_ITEM:
            yield payload
        elif kind == _STREAM_ERROR:
            raise cast(BaseException, payload)
        else:
            return


@dataclass
class _StreamedChoice:
    """``ChatCompletion.choices[0]``-shaped view of an accumulated stream."""

    message: object
    finish_reason: Optional[str] = None
    index: int = 0


class _StreamedChatCompletion:
    """An OpenAI stream, accumulated into the ``ChatCompletion`` shape.

    Everything after the transport call reads a ``ChatCompletion``, so streamed
    and plain calls share one path. The ``krepis_*`` attributes are the facts
    that only a stream has; :func:`_finalize_result` puts them on the result.
    """

    def __init__(
        self,
        *,
        text: str,
        finish_reason: Optional[str],
        model: Optional[str],
        usage: object,
        served_provider: Optional[str],
        chunks: int,
        response_id: Optional[str] = None,
    ) -> None:
        # Every chunk of one stream carries the same response id.
        self.id = response_id
        self.choices = [
            _StreamedChoice(
                message=SimpleNamespace(content=text),
                finish_reason=finish_reason,
            )
        ]
        self.model = model
        self.usage = usage
        if served_provider is not None:
            self.provider = served_provider
        self.krepis_streamed = True
        self.krepis_stream_chunks = chunks


class _StreamedAnthropicUsage:
    """``message_start`` usage with ``message_delta``'s final output count.

    The two events are not additive: the output count of ``message_delta`` is
    cumulative. Other fields are delegated to the first usage object, so
    provider extensions stay readable. ``output_tokens`` is ``None`` when the
    final event never arrived, which is not zero.
    """

    def __init__(self, base: object, *, output_tokens: Optional[int]) -> None:
        self._base = base
        self.output_tokens = output_tokens

    def __getattr__(self, name: str) -> object:
        base = self.__dict__.get("_base")
        if base is None:
            raise AttributeError(name)
        return getattr(base, name)


class _StreamedMessage:
    """An Anthropic event stream accumulated into ``Message`` shape.

    The counterpart of :class:`_StreamedChatCompletion`.
    """

    def __init__(
        self,
        *,
        content: List[object],
        model: Optional[str],
        usage: object,
        stop_reason: Optional[str],
        chunks: int,
        message_id: Optional[str] = None,
    ) -> None:
        self.id = message_id
        self.content = content
        self.model = model
        self.usage = usage
        self.stop_reason = stop_reason
        self.krepis_streamed = True
        self.krepis_stream_chunks = chunks


def _reasoning_delta_len(delta: object) -> int:
    """Length of the reasoning text carried by one OpenAI-wire delta.

    Providers use ``reasoning_content`` or ``reasoning`` beside ``content``.
    Only strings count.
    """
    if delta is None:
        return 0
    for attr in ("reasoning_content", "reasoning"):
        value = getattr(delta, attr, None)
        if isinstance(value, str) and value:
            return len(value)
    return 0


def _reasoning_clause(reasoning_chars: int) -> str:
    """``"(+ N reasoning character(s)) "`` when any reasoning arrived, else ``""``.

    Goes after the content-character count: consumers match substrings of the
    existing message.
    """
    if not reasoning_chars:
        return ""
    return f"(+ {reasoning_chars} reasoning character(s)) "


def _stream_timeout(
    exc: _StreamIdle | _StreamTotalExceeded,
    *,
    spec: "ModelSpec",
    unit: str,
    chunks: int,
    partial: str,
    reasoning_chars: int,
    idle_timeout: float,
    total_timeout: Optional[float],
    elapsed: float,
) -> StreamIdleTimeoutError | StreamTotalTimeoutError:
    """Build the error for a stream that went silent or ran too long.

    *unit* names what the stream produced — ``"chunk"`` on the OpenAI wire,
    ``"event"`` on the Anthropic one. Both readers share one text, so a
    consumer matching substrings sees the same words either way.
    """
    if isinstance(exc, _StreamIdle):
        return StreamIdleTimeoutError(
            f"provider={spec.provider} model={spec.model}: the stream produced "
            f"no {unit} for {idle_timeout:.0f}s after {chunks} {unit}(s) and "
            f"{len(partial)} character(s) "
            f"{_reasoning_clause(reasoning_chars)}over {elapsed:.0f}s — aborting on the "
            f"inter-chunk idle budget, not on total duration. The partial "
            f"generation is on this exception as ``partial_text``.",
            partial_text=partial,
            reasoning_chars=reasoning_chars,
            chunks=chunks,
            idle_timeout=idle_timeout,
            elapsed=elapsed,
        )
    return StreamTotalTimeoutError(
        f"provider={spec.provider} model={spec.model}: the stream ran for "
        f"{elapsed:.0f}s, past its total_timeout={total_timeout:.0f}s "
        f"budget, after {chunks} {unit}(s) and {len(partial)} character(s) "
        f"{_reasoning_clause(reasoning_chars)}"
        f"— aborting on TOTAL duration, not on inter-chunk silence (the "
        f"stream kept producing {unit}s). The partial generation is on "
        f"this exception as ``partial_text``.",
        partial_text=partial,
        reasoning_chars=reasoning_chars,
        chunks=chunks,
        total_timeout=total_timeout or 0.0,
        elapsed=elapsed,
    )


def _accumulate_openai_stream(
    stream: Iterable[object],
    *,
    idle_timeout: float,
    total_timeout: Optional[float] = None,
    spec: "ModelSpec",
) -> _StreamedChatCompletion:
    """Drain an OpenAI-wire stream into a ``ChatCompletion``-shaped object."""
    parts: List[str] = []
    finish_reason: Optional[str] = None
    model: Optional[str] = None
    served_provider: Optional[str] = None
    response_id: Optional[str] = None
    usage_obj: object = None
    chunks = 0
    # Counted, never joined into the answer: a structured parse must not see
    # reasoning text.
    reasoning_chars = 0
    started = _time.monotonic()
    try:
        for chunk in _iter_with_idle_timeout(
            stream, idle_timeout=idle_timeout, total_timeout=total_timeout
        ):
            chunks += 1
            model = getattr(chunk, "model", None) or model
            served_provider = getattr(chunk, "provider", None) or served_provider
            response_id = getattr(chunk, "id", None) or response_id
            # The final chunk with the usage has empty ``choices``, so read the
            # usage before any choice.
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage is not None:
                usage_obj = chunk_usage
            for choice in cast(Iterable[object], getattr(chunk, "choices", None) or []):
                delta = getattr(choice, "delta", None)
                piece = getattr(delta, "content", None) if delta is not None else None
                if piece:
                    parts.append(piece)
                reasoning_chars += _reasoning_delta_len(delta)
                reason = getattr(choice, "finish_reason", None)
                if reason:
                    finish_reason = reason
    except (_StreamIdle, _StreamTotalExceeded) as exc:
        _close_stream(stream)
        elapsed = _time.monotonic() - started
        raise _stream_timeout(
            exc,
            spec=spec,
            unit="chunk",
            chunks=chunks,
            partial="".join(parts),
            reasoning_chars=reasoning_chars,
            idle_timeout=idle_timeout,
            total_timeout=total_timeout,
            elapsed=elapsed,
        ) from None
    return _StreamedChatCompletion(
        text="".join(parts),
        finish_reason=finish_reason,
        model=model or spec.model,
        usage=usage_obj,
        served_provider=served_provider,
        chunks=chunks,
        response_id=response_id,
    )


def _wire_block(block: object) -> dict[str, object]:
    """A content block of an answer as the plain JSON that is sent back.

    The scan reads the request as JSON. In the text of an object a newline is
    two letters, which can hide a secret that the SDK then sends.
    """
    if hasattr(block, "model_dump"):
        return cast(_SdkModel, block).model_dump(mode="json", exclude_unset=True, by_alias=True)
    return dict(vars(block))


@dataclass
class _AnthropicEvents:
    """Accumulate Anthropic events until final message assembly."""

    blocks: dict[int, dict[str, object]] = field(default_factory=dict)
    order: List[int] = field(default_factory=list)
    model: Optional[str] = None
    message_id: Optional[str] = None
    stop_reason: Optional[str] = None
    start_usage: object = None
    output_tokens: Optional[int] = None

    def add(self, event: object) -> None:
        """Apply one event to the accumulated message fields."""
        etype = getattr(event, "type", None)
        if etype == "message_start":
            message = getattr(event, "message", None)
            self.model = getattr(message, "model", None) or self.model
            self.start_usage = getattr(message, "usage", None)
            self.message_id = getattr(message, "id", None) or self.message_id
        elif etype == "content_block_start":
            index = int(getattr(event, "index", 0) or 0)
            block = getattr(event, "content_block", None)
            if index not in self.blocks:
                self.order.append(index)
            self.blocks[index] = {
                "type": getattr(block, "type", "text"),
                "name": getattr(block, "name", None),
                "id": getattr(block, "id", None),
                "parts": [],
            }
        elif etype == "content_block_delta":
            index = int(getattr(event, "index", 0) or 0)
            if index not in self.blocks:
                self.order.append(index)
                self.blocks[index] = {
                    "type": "text", "name": None, "id": None, "parts": [],
                }
            delta = getattr(event, "delta", None)
            piece = (
                getattr(delta, "text", None)
                or getattr(delta, "partial_json", None)
            )
            if piece:
                cast(list[str], self.blocks[index]["parts"]).append(piece)
        elif etype == "message_delta":
            self.stop_reason = (
                getattr(getattr(event, "delta", None), "stop_reason", None)
                or self.stop_reason
            )
            delta_usage = getattr(event, "usage", None)
            if delta_usage is not None:
                reported = getattr(delta_usage, "output_tokens", None)
                if reported is not None:
                    self.output_tokens = int(reported)

    def partial_text(self) -> str:
        """Return accumulated text in content-block order."""
        return "".join(
            "".join(cast(list[str], self.blocks[i]["parts"]))
            for i in self.order if self.blocks[i]["type"] == "text"
        )


def _accumulate_anthropic_stream(
    stream: Iterable[object],
    *,
    idle_timeout: float,
    total_timeout: Optional[float] = None,
    spec: "ModelSpec",
) -> _StreamedMessage:
    """Drain an Anthropic event stream into a ``Message``-shaped object.

    A structured call arrives as ``input_json_delta`` fragments that form JSON
    only once the stream has ended, so blocks are parsed at the end.
    """
    events = _AnthropicEvents()
    chunks = 0
    started = _time.monotonic()

    try:
        for event in _iter_with_idle_timeout(
            stream, idle_timeout=idle_timeout, total_timeout=total_timeout
        ):
            chunks += 1
            events.add(event)
    except (_StreamIdle, _StreamTotalExceeded) as exc:
        _close_stream(stream)
        elapsed = _time.monotonic() - started
        raise _stream_timeout(
            exc,
            spec=spec,
            unit="event",
            chunks=chunks,
            partial=events.partial_text(),
            reasoning_chars=0,
            idle_timeout=idle_timeout,
            total_timeout=total_timeout,
            elapsed=elapsed,
        ) from None

    content: List[object] = []
    for index in events.order:
        block = events.blocks[index]
        joined = "".join(cast(list[str], block["parts"]))
        if block["type"] == "tool_use":
            try:
                tool_input: object = json.loads(joined) if joined.strip() else {}
            except json.JSONDecodeError as exc:
                # ``None``, not ``{}``: the structured path treats a missing
                # tool input as a failure and retries.
                logger.error(
                    "llm stream: tool_use block %r did not assemble into JSON "
                    "(%s) — %d character(s) accumulated",
                    block["name"], exc, len(joined),
                )
                tool_input = None
            content.append(
                SimpleNamespace(
                    type="tool_use",
                    name=block["name"],
                    id=block["id"],
                    input=tool_input,
                )
            )
        else:
            content.append(SimpleNamespace(type=block["type"], text=joined))

    usage = (
        _StreamedAnthropicUsage(events.start_usage, output_tokens=events.output_tokens)
        if events.start_usage is not None
        else None
    )
    return _StreamedMessage(
        content=content,
        model=events.model or spec.model,
        usage=usage,
        stop_reason=events.stop_reason,
        chunks=chunks,
        message_id=events.message_id,
    )


def _finish_reason_of(resp: object) -> Optional[str]:
    """The provider's stop signal, on either wire, or ``None``."""
    stop_reason = getattr(resp, "stop_reason", None)
    if stop_reason:
        return str(stop_reason)
    choices = cast(Sequence[object], getattr(resp, "choices", None) or [])
    if not choices:
        return None
    reason = getattr(choices[0], "finish_reason", None)
    return str(reason) if reason else None

# ── Result types ──────────────────────────────────────────────────────────


@dataclass
class LLMUsage:
    """Normalized token/fee usage for one logical call (all attempts)."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_create_tokens: int = 0
    cache_create_1h_tokens: int = 0
    # Input tokens that missed the cache, where the provider reports it
    # (0 = not reported). Hit rate = cache_read / (cache_read + miss).
    prompt_cache_miss_tokens: int = 0
    # The part of ``output_tokens`` spent on reasoning, where the provider
    # reports it (0 = not reported). ``max_tokens`` bounds both together.
    reasoning_tokens: int = 0
    # How often this call was re-issued under a raised ``max_tokens``. A call
    # site where this is often above 0 has too small a budget.
    budget_escalations: int = 0
    # Transport calls made. Every other counter here is a sum over them.
    attempts: int = 0
    # The largest reasoning draw of a single attempt. ``max_tokens`` bounds one
    # attempt, so this is what it must cover; ``reasoning_tokens`` is billed.
    reasoning_tokens_max_attempt: int = 0
    web_search_requests: int = 0
    web_fetch_requests: int = 0
    # USD cost reported by the provider, if any. ``krepis.cost`` prefers it to
    # the price card, because an aggregator knows the backend it used.
    provider_cost_usd: Optional[float] = None
    # True when at least one attempt reported no usage. The counts are then
    # incomplete and ``krepis.cost`` refuses to price the call: unknown, not 0.
    usage_unknown: bool = False
    # Cache reads already included in input_tokens on the OpenAI wire format.
    cached_in_input_tokens: int = 0


@dataclass
class LLMResult:
    """Outcome of :meth:`LLMClient.complete`."""

    text: str
    model: str  # model the provider reports (may differ from spec.model)
    provider: str
    usage: LLMUsage
    # The exact request kwargs and the raw response. Not changed by the client
    # after the call.
    raw_request: dict[str, object]
    raw_response: object = None
    # The backend that served the request behind an aggregator, distinct from
    # ``provider``. ``None`` where the response does not name one.
    served_provider: Optional[str] = None
    # The registry entry that was addressed. Several entries can share one
    # upstream model, so ``model`` does not identify it. ``None`` for a
    # hand-built spec.
    registry_id: Optional[str] = None
    # The thinking level this call sent, or ``default`` when the model declares
    # none.
    thinking_level: Optional[str] = None
    # True when LiteLLM reports a fallback, False for known primary service
    # or a direct transport, and None when the router evidence is unavailable.
    fallback_used: Optional[bool] = False
    # A marker or delivery failure for a known transition. The call still returns.
    fallback_alert_error: Optional[str] = None
    # Model name as the router reported it, for display only.
    served_deployment: Optional[str] = None
    # The DLP verdict for this call's body: ``"ok"``, ``"dlp_block"``,
    # ``"scan_error"``, ``"dlp_disabled"``, or ``None`` where no scan was
    # attempted.
    dlp_verdict: Optional[str] = None
    # Wall-clock milliseconds the last DLP scan on this call took. ``None``
    # when no scan ran (disabled, or a path that does not scan).
    dlp_scan_ms: Optional[float] = None
    # Fraction of the last DLP scan served from the in-process result cache,
    # 0.0-1.0. ``None`` when no scan ran.
    dlp_cache_ratio: Optional[float] = None
    # The group name or model id that was requested.
    model_requested: str = ""
    # Optional parameters that the route could not honor and that were dropped.
    dropped_params: list[str] = field(default_factory=list)
    # Set when the cost record could not be emitted. The call still returns.
    cost_emission_error: Optional[str] = None
    # The provider's stop signal, for example ``stop`` or ``length`` (OpenAI),
    # ``end_turn`` or ``max_tokens`` (Anthropic). ``None`` when not reported.
    finish_reason: Optional[str] = None
    # True when the response was streamed.
    streamed: bool = False
    # Chunks (OpenAI) or events (Anthropic) received; 0 without streaming.
    stream_chunks: int = 0
    # ── trace facts (llm_trace.v1) ──
    # Set on every result, with or without a trace sink.
    #
    # W3C trace id (32 hex), shared by every call in one run.
    trace_id: Optional[str] = None
    # W3C span id (16 hex) — this logical call.
    span_id: Optional[str] = None
    # Wall-clock milliseconds of the whole call, retries included.
    duration_ms: Optional[float] = None
    # The provider's id of the returned response; a LiteLLM proxy files its
    # spend row under it. ``None`` when not reported.
    response_id: Optional[str] = None
    # Set when the trace record could not be emitted. The call still returns.
    trace_emission_error: Optional[str] = None


@dataclass
class StructuredResult(LLMResult):
    """Outcome of :meth:`LLMClient.structured` — validated payload."""

    data: dict[str, object] = field(default_factory=dict)
    # Pydantic instance when ``schema`` was a BaseModel subclass.
    parsed: object = None
    # The structured-output rung that produced this payload: "native",
    # "tool_emulation" or "prompt_only". Always set.
    structured_output_rung: str = ""


@dataclass
class SearchOptions:
    """Grounding options for :meth:`LLMClient.complete_grounded`.

    ``force_first`` forces a web search before any text (Anthropic only). The
    openai transport raises :exc:`~krepis.llm_config.LLMConfigError` for it,
    because the OpenRouter server tool cannot be forced.
    """

    max_uses: int = 20
    force_first: bool = False
    # OpenRouter engine choice ("exa", "parallel", ...); None = provider auto.
    engine: Optional[str] = None
    # OpenRouter per-search result cap; None = provider default.
    max_results: Optional[int] = None


@dataclass
class GroundedResult(LLMResult):
    """Outcome of :meth:`LLMClient.complete_grounded`.

    ``text`` is the answer without the narration between searches. ``searches``
    holds the queries (Anthropic only, OpenRouter does not expose them);
    ``citations`` is filled on both transports.
    """

    searches: List[SearchEvent] = field(default_factory=list)
    citations: List[Citation] = field(default_factory=list)


# ── Client ────────────────────────────────────────────────────────────────


_ResultMethod = TypeVar("_ResultMethod", bound=Callable[..., LLMResult])


class _CallState(Protocol):
    """Client state shared with the result decorator (PEP 544)."""

    _transport_owner: LLMClient | None
    thinking_level: str
    dropped_params: list[str]
    _dlp_facts: dict[str, object]
    _trace_ctx: tuple[TraceContext, str] | None
    _trace_last_request: dict[str, object] | None
    _thinking_params: dict[str, object]

    def _new_trace_context(self) -> tuple[TraceContext, str]: ...

    def _select_thinking(self, level: Optional[str]) -> tuple[str, dict[str, object]]: ...

    def _emit_cost_record(self, result: LLMResult) -> None: ...

    def _emit_failed_call_trace(
        self, error: BaseException, *, trace_ctx: tuple[TraceContext, str],
        started_at: datetime, duration_ms: float, dlp_facts: dict[str, object],
        dropped: list[str], last_request: dict[str, object] | None,
        kwargs: dict[str, object], sources: tuple[RenderedSource, ...],
    ) -> None: ...

    def _emit_trace_record(
        self, result: LLMResult, *, context: TraceContext,
        started_at: datetime, ended_at: datetime,
        sources: tuple[RenderedSource, ...] = (), system: Optional[str] = None,
        subject: Optional[dict[str, object]] = None,
        prompt_id: Optional[str] = None, prompt_version: Optional[str] = None,
        error: Optional[BaseException] = None,
    ) -> None: ...

    @staticmethod
    def finalize_result(method: _ResultMethod) -> _ResultMethod:
        """Wrap a public call: trace context, result facts, cost and trace records.

        Applied to the method and not at each ``return``, so that no return path can
        miss it. Facts kept on the client during a call (``dropped_params``, the DLP
        facts) are cleared afterwards, so they cannot appear on a later result.

        The trace context is created before the call, because a router-edge request
        carries its ids. ``sources`` are rendered here, so that their offsets are
        into the user content that is sent. A call that raises is traced too.
        """

        @functools.wraps(method)
        def _wrapped(self: _CallState, *args: object, **kwargs: object) -> LLMResult:
            # A per-call level must not affect the next call: use a copy that shares
            # the root client's transport.
            requested_thinking = cast(Optional[str], kwargs.get("thinking"))
            if requested_thinking is not None:
                owner = self._transport_owner or cast(LLMClient, self)
                self = copy(self)
                self._transport_owner = owner
                self.thinking_level = requested_thinking
            self.dropped_params = []
            self._dlp_facts = {}
            # Before the method builds a payload, which carries these ids.
            self._trace_ctx = self._new_trace_context()
            rendered_sources: tuple[RenderedSource, ...] = ()
            if kwargs.get("sources") is not None and "user_content" in kwargs:
                kwargs["user_content"], rendered_sources = bind_sources(
                    cast(str, kwargs["user_content"]),
                    cast(
                        RenderedSources | Sequence[SourceBlock | Mapping[str, object]],
                        kwargs["sources"],
                    ),
                )
                kwargs["sources"] = None
            self._trace_last_request = None
            started_at = _utcnow()
            t0 = _time.perf_counter()
            error: Optional[BaseException] = None
            try:
                if requested_thinking is not None:
                    self.thinking_level, self._thinking_params = self._select_thinking(requested_thinking)
                result = method(self, *args, **kwargs)
            except Exception as exc:
                error = exc
                raise
            finally:
                # Cleared also when the call raises, so that its facts do not end up on
                # the next result.
                dropped = self.dropped_params
                self.dropped_params = []
                dlp_facts = self._dlp_facts
                self._dlp_facts = {}
                trace_ctx = self._trace_ctx
                self._trace_ctx = None
                last_request = self._trace_last_request
                self._trace_last_request = None
                if error is not None:
                    self._emit_failed_call_trace(
                        error,
                        trace_ctx=trace_ctx,
                        started_at=started_at,
                        duration_ms=(_time.perf_counter() - t0) * 1000.0,
                        dlp_facts=dlp_facts,
                        dropped=dropped,
                        last_request=last_request,
                        kwargs=kwargs,
                        sources=rendered_sources,
                    )
            duration_ms = (_time.perf_counter() - t0) * 1000.0
            ended_at = _utcnow()
            result.dropped_params = dropped
            result.thinking_level = self.thinking_level
            for _field, _value in dlp_facts.items():
                setattr(result, _field, _value)
            _stamp_response_facts(result)
            context, span_id = trace_ctx
            result.trace_id = context.trace_id
            result.span_id = span_id
            result.duration_ms = round(duration_ms, 3)
            self._emit_cost_record(result)
            self._emit_trace_record(
                result,
                context=context,
                started_at=started_at,
                ended_at=ended_at,
                sources=rendered_sources,
                system=cast(Optional[str], kwargs.get("system")),
                subject=cast(Optional[dict[str, object]], kwargs.get("subject")),
                prompt_id=cast(Optional[str], kwargs.get("prompt_id")),
                prompt_version=cast(Optional[str], kwargs.get("prompt_version")),
            )
            return result

        return cast(_ResultMethod, _wrapped)


_finalize_result = _CallState.finalize_result

def _stamp_response_facts(result: LLMResult) -> None:
    """Copy the transport-level facts off the raw response onto the result."""
    resp = getattr(result, "raw_response", None)
    if resp is None:
        return
    reason = _finish_reason_of(resp)
    if reason is not None:
        result.finish_reason = reason
    response_id = getattr(resp, "id", None)
    if isinstance(response_id, str) and response_id:
        result.response_id = response_id
    if getattr(resp, "krepis_streamed", False):
        result.streamed = True
        result.stream_chunks = getattr(resp, "krepis_stream_chunks", 0)


class LLMClient:
    """One (provider, model) client with a normalized call surface.

    Construct with a resolved :class:`~krepis.llm_config.ModelSpec`. The SDK
    client is created on the first call, so building an ``LLMClient`` per
    request is cheap.

    ``callsite_id`` is required: spend is attributed to it. krepis only checks
    that it is not empty.

    ``client_factory`` replaces the SDK client, for tests: a callable
    ``(spec, api_key)`` returning an object with ``messages.create`` (anthropic
    transport) or ``chat.completions.create`` (openai transport).

    ``cost_sink`` is called with a priced record
    (:func:`krepis.cost.record_llm_call`) after each completed call, and
    ``trace_sink`` with a trace row. Without the argument, each is resolved from
    the environment (:func:`krepis.cost_sink.default_sink_from_env`,
    :func:`krepis.trace_sink.default_trace_sink_from_env`); a half-configured
    environment raises here, before any spend.

    ``trace_capture`` is the call site's declared level. ``"off"`` disables
    tracing; ``"full"`` or ``"hash_only"`` without a sink raises.

    ``timeout`` bounds one read, and on a streamed call each chunk is a read.
    ``stream_idle_timeout`` therefore bounds the silence between chunks, and
    ``stream_total_timeout`` the whole stream; the latter is ``None``
    (unbounded) by default.
    """

    def __init__(
        self,
        spec: ModelSpec,
        *,
        callsite_id: str,
        api_key: Optional[str] = None,
        client_factory: Optional[Callable[[ModelSpec, str], object]] = None,
        timeout: float = 180.0,
        max_retries: int = 3,
        cost_sink: Optional[Callable[[dict[str, object]], None]] = None,
        stream_idle_timeout: float = DEFAULT_STREAM_IDLE_TIMEOUT_S,
        stream_total_timeout: Optional[float] = None,
        budget_escalation_factor: float = _BUDGET_ESCALATION_FACTOR,
        trace_sink: Optional[Callable[..., None]] = None,
        trace_capture: Optional[str] = None,
        thinking: Optional[str] = None,
    ) -> None:
        if not isinstance(cast(object, callsite_id), str) or not callsite_id.strip():
            raise ValueError(
                "LLMClient requires a non-empty callsite_id — it is the join "
                "key between spend and the call site that caused it. Pass the "
                "identifier this call site is registered under."
            )
        self.spec = spec
        self.callsite_id = callsite_id
        # Validated before any spend; an undeclared level raises
        # ThinkingLevelError.
        self.thinking_level, self._thinking_params = self._select_thinking(
            thinking if thinking is not None else spec.thinking
        )
        self._api_key = api_key
        self._client_factory = client_factory
        self._timeout = timeout
        self._max_retries = max_retries
        if stream_idle_timeout <= 0:
            raise ValueError(
                "stream_idle_timeout must be > 0 — it is the inter-chunk "
                "silence a streamed call is allowed before it is declared "
                "hung; there is no 'unbounded' setting, that is the failure "
                "mode streaming exists to remove."
            )
        self._stream_idle_timeout = float(stream_idle_timeout)
        # ``None`` = unbounded: a caller must opt in to a total limit.
        if stream_total_timeout is not None and stream_total_timeout <= 0:
            raise ValueError("stream_total_timeout must be > 0 when set")
        self._stream_total_timeout: Optional[float] = (
            float(stream_total_timeout) if stream_total_timeout is not None else None
        )
        if budget_escalation_factor < 1.0:
            raise ValueError(
                "budget_escalation_factor must be >= 1.0 "
                "(1.0 disables escalation; below 1.0 would SHRINK the ceiling "
                "on the one failure that proves it was already too small)"
            )
        self._budget_escalation_factor = float(budget_escalation_factor)
        if cost_sink is None:
            # Not wrapped: a half-configured environment must raise here, before
            # the first billable call.
            from krepis.cost_sink import default_sink_from_env

            cost_sink = default_sink_from_env()
        self._cost_sink = cost_sink
        if trace_sink is None:
            from krepis.trace_sink import default_trace_sink_from_env

            trace_sink = default_trace_sink_from_env()
        # A declared capture that writes nowhere raises here, before any spend.
        if trace_capture is not None:
            if trace_capture not in ("full", "hash_only", "off"):
                raise ValueError(
                    "trace_capture must be 'full', 'hash_only' or 'off'; "
                    f"got {trace_capture!r}"
                )
            if trace_capture == "off":
                trace_sink = None
            elif trace_sink is None:
                from krepis.trace_sink import TraceSinkConfigError

                raise TraceSinkConfigError(
                    f"callsite_id={callsite_id!r} declares trace capture "
                    f"{trace_capture!r} but no trace sink is configured: set "
                    f"KREPIS_TRACE_SINK_BUCKET and KREPIS_TRACE_SINK_PREFIX, "
                    f"pass trace_sink=, or declare trace_capture='off'."
                )
        self._trace_capture = trace_capture
        self._trace_sink = trace_sink
        self._trace_last_request: dict[str, object] | None = None
        # (TraceContext, span_id) for the in-flight public call, set and
        # cleared by ``_finalize_result``.
        self._trace_ctx: tuple[TraceContext, str] | None = None
        self._client: object = None
        # Per-call thinking views share this client's lazily created transport.
        self._transport_owner: Optional[LLMClient] = None
        if spec.supports_automatic_prefix_caching:
            logger.info(
                "LLMClient(%s/%s): automatic prefix caching is active for this model "
                "(server-side, no client-side cache_control markers needed)",
                spec.provider, spec.model,
            )
        # Parameters that were dropped for the in-flight call.
        self.dropped_params: list[str] = []
        # DLP facts for the in-flight call. `_finalize_result` moves both onto
        # the result.
        self._dlp_facts: dict[str, object] = {}

    # ── cost emission ─────────────────────────────────────────────────

    def _dlp_scan_request(
        self, payload: dict[str, object], *, context: str = "", usage: Optional[LLMUsage] = None
    ) -> None:
        """Scan *payload* (the exact dict about to be sent) for secrets.

        Raises :exc:`LLMError` when the scan blocks, fails, or cannot serialize
        the payload. When DLP is disabled (``KREPIS_DLP_DISABLED=1``), nothing is
        scanned.

        The outcome is recorded on the result in every case, also when disabled.
        When one public call scans several times, the last scan counts.

        *usage* is that of the requests this call already made. The error carries
        it, because they were billed.
        """
        billed = usage if usage is not None and usage.attempts else None
        if not dlp_enabled():
            _warn_dlp_disabled_once()
            self._dlp_facts = {
                "dlp_verdict": DLP_DISABLED,
                "dlp_scan_ms": None,
                "dlp_cache_ratio": None,
            }
            return
        try:
            body = json.dumps(payload, default=str).encode("utf-8")
        except (TypeError, ValueError, UnicodeEncodeError) as exc:
            logger.warning(
                "dlp: could not serialize request payload for scanning (%s) — "
                "failing closed (the request will NOT be forwarded)",
                exc,
            )
            raise LLMError(
                f"DLP scan could not serialize request payload: {exc}",
                usage=billed,
            ) from exc
        try:
            verdict = check_request(body)
        except Exception as exc:
            logger.error(
                "dlp: scan raised for %s request: %s", context, exc
            )
            self._dlp_facts = {
                "dlp_verdict": DLP_SCAN_ERROR,
                "dlp_scan_ms": None,
                "dlp_cache_ratio": None,
            }
            raise LLMError(
                f"DLP scan failed (fail-closed): {exc}",
                usage=billed,
            ) from exc
        self._dlp_facts = {
            "dlp_verdict": verdict.verdict,
            "dlp_scan_ms": verdict.scan_ms,
            "dlp_cache_ratio": verdict.cache_ratio,
        }
        if verdict.should_block:
            logger.warning(
                "dlp: BLOCKED %s request — %s (scan=%.0fms cache=%.0f%%)",
                context,
                verdict.reason,
                verdict.scan_ms,
                verdict.cache_ratio,
            )
            raise LLMError(
                f"DLP scan blocked outbound request: {verdict.reason}",
                usage=billed,
            )
        # INFO, because `krepis.logging.setup_logging` hides DEBUG lines.
        logger.info(
            "dlp: ok %s request (scan=%.0fms cache=%.0f%%)",
            context,
            verdict.scan_ms,
            verdict.cache_ratio,
        )

    def _stamp_fallback_facts(self, result: LLMResult, headers: Mapping[str, str]) -> None:
        """Record the proxy's fallback fact and announce a known transition."""
        if self.spec.provider != ROUTER_EDGE_PROVIDER:
            return
        result.served_deployment = getattr(result.raw_response, "model", None)
        try:
            attempts = int(headers.get("x-litellm-attempted-fallbacks", "-1"))
        except ValueError:
            attempts = -1
        serving_id = headers.get("x-litellm-model-id")
        primary_id = self.spec.primary_deployment_id
        if attempts > 0 or (serving_id and primary_id and serving_id != primary_id):
            result.fallback_used = True
        elif attempts == 0 or (serving_id and primary_id and serving_id == primary_id):
            result.fallback_used = False
        else:
            result.fallback_used = None
            return

        result.fallback_alert_error = _check_fallback_transition(
            self.spec.router_group or self.spec.model.split("-", 1)[0],
            result.fallback_used,
            headers.get("x-litellm-model-group") or result.served_deployment
            or serving_id or "(unknown deployment)",
            self.spec.registry_id or self.spec.model,
            _fallback_cause(
                headers, headers.get("x-litellm-call-id") or getattr(result.raw_response, "id", "")
            ) if result.fallback_used else "",
        )

    def _emit_cost_record(self, result: LLMResult) -> None:
        """Build a priced cost record for *result* and hand it to the sink.

        No-op when no ``cost_sink`` is configured. **Never raises.**
        """
        if self._cost_sink is None:
            return
        try:
            from krepis.cost import record_llm_call

            # Extra columns are passed here; `krepis.cost` decides the shape of
            # the record itself.
            record = record_llm_call(
                result,
                extra_fields={
                    "callsite_id": self.callsite_id,
                    "fallback_used": getattr(result, "fallback_used", False),
                    "dlp_verdict": getattr(result, "dlp_verdict", None),
                    # The join from a cost row to its llm_trace.v1 row.
                    "trace_id": getattr(result, "trace_id", None),
                    "span_id": getattr(result, "span_id", None),
                },
            )
            self._cost_sink(record)
        except Exception as exc:  # noqa: BLE001
            # Not raised: the caller already has its answer. The failure is on
            # this ERROR line and in ``result.cost_emission_error``.
            logger.error(
                "cost emission failed for callsite_id=%s model=%s: %s",
                self.callsite_id,
                getattr(result, "model", "?"),
                exc,
            )
            try:
                result.cost_emission_error = str(exc)
            except Exception:  # noqa: BLE001 — frozen/exotic result type
                pass

    # ── trace emission (llm_trace.v1) ─────────────────────────────────

    def _trace_run_id(self) -> Optional[str]:
        run_id = getattr(getattr(self, "_trace_sink", None), "run_id", None)
        if isinstance(run_id, str) and run_id:
            return run_id
        return os.environ.get("KREPIS_RUN_ID", "").strip() or None

    def _new_trace_context(self) -> tuple[TraceContext, str]:
        """``(TraceContext, span_id)`` for one public call. Never raises.

        A context that cannot be resolved becomes a random one.
        """
        try:
            return resolve_trace_context(self._trace_run_id()), new_span_id()
        except Exception as exc:  # noqa: BLE001 — telemetry never fails the call
            # Counted and logged; the call goes on with a random trace id.
            record_emission_failure()
            logger.error("llm trace: could not resolve trace context: %s", exc)
            return TraceContext(trace_id=os.urandom(16).hex()), new_span_id()

    def _add_edge_headers(self, kwargs: dict[str, object]) -> None:
        """Name to the router which part of a program calls, in which run and trace, for its log.

        Called before the DLP scan, so that the scan sees them.

        In headers and not in the body: a gateway that passes the body on as it came would send
        them to the provider, and OpenAI refuses nested ``metadata``. ``krepis-call-site`` is the
        call site and then the run. LiteLLM logs its own header, which also names the trace.
        """
        if self.spec.provider != ROUTER_EDGE_PROVIDER:
            return
        run_id = self._trace_run_id()
        # One word each, in the characters that the gateway takes.
        words = [re.sub(r"[^A-Za-z0-9._/#:-]+", "-", word) for word in (self.callsite_id, run_id) if word]
        fields: dict[str, str] = {"callsite_id": self.callsite_id}
        if run_id:
            fields["run_id"] = run_id
        trace_ctx = getattr(self, "_trace_ctx", None)
        if trace_ctx is not None:
            context, span_id = trace_ctx
            fields["trace_id"] = context.trace_id
            fields["span_id"] = span_id
        kwargs["extra_headers"] = {
            **cast("Mapping[str, str]", kwargs.get("extra_headers") or {}),
            "krepis-call-site": " ".join(words)[:80],
            "x-litellm-spend-logs-metadata": json.dumps(fields),
        }

    def _emit_failed_call_trace(
        self,
        error: BaseException,
        *,
        trace_ctx: tuple[TraceContext, str],
        started_at: datetime,
        duration_ms: float,
        dlp_facts: dict[str, object],
        dropped: list[str],
        last_request: dict[str, object] | None,
        kwargs: dict[str, object],
        sources: tuple[RenderedSource, ...],
    ) -> None:
        """Trace a call that raised. Never raises."""
        if getattr(self, "_trace_sink", None) is None:
            return
        try:
            context, span_id = trace_ctx
            usage = getattr(error, "usage", None)
            stand_in = LLMResult(
                text="",
                model=self.spec.model,
                provider=self.spec.provider,
                usage=usage if isinstance(usage, LLMUsage) else LLMUsage(),
                raw_request=last_request if isinstance(last_request, dict) else {},
                registry_id=self.spec.registry_id,
                thinking_level=self.thinking_level,
                dropped_params=list(dropped),
                trace_id=context.trace_id,
                span_id=span_id,
                duration_ms=round(duration_ms, 3),
            )
            for _field, _value in dlp_facts.items():
                setattr(stand_in, _field, _value)
            self._emit_trace_record(
                stand_in,
                context=context,
                started_at=started_at,
                ended_at=_utcnow(),
                sources=sources,
                system=cast(Optional[str], kwargs.get("system")),
                subject=cast(Optional[dict[str, object]], kwargs.get("subject")),
                prompt_id=cast(Optional[str], kwargs.get("prompt_id")),
                prompt_version=cast(Optional[str], kwargs.get("prompt_version")),
                error=error,
            )
        except Exception as exc:  # noqa: BLE001 — never mask the call's own error
            # The caller must get its original exception.
            record_emission_failure()
            logger.error(
                "trace emission failed for a raised call callsite_id=%s: %s",
                self.callsite_id, exc,
            )

    def _emit_trace_record(
        self,
        result: LLMResult,
        *,
        context: TraceContext,
        started_at: datetime,
        ended_at: datetime,
        sources: tuple[RenderedSource, ...] = (),
        system: Optional[str] = None,
        subject: Optional[dict[str, object]] = None,
        prompt_id: Optional[str] = None,
        prompt_version: Optional[str] = None,
        error: Optional[BaseException] = None,
    ) -> None:
        """Build the ``llm_trace.v1`` row for *result* and hand it to the sink.

        No-op without a trace sink. **Never raises**, like
        :meth:`_emit_cost_record`.
        """
        sink = getattr(self, "_trace_sink", None)
        if sink is None:
            return
        try:
            from krepis import __version__ as _krepis_version

            capture = resolve_capture_mode()
            capture_reason = None
            if getattr(self, "_trace_capture", None) == "hash_only":
                capture, capture_reason = "hash_only", "callsite declared hash_only"
            row, blobs = build_trace_record(
                result,
                callsite_id=self.callsite_id,
                context=context,
                span_id=cast(str, result.span_id),
                started_at=started_at,
                ended_at=ended_at,
                duration_ms=result.duration_ms or 0.0,
                request_model=self.spec.model,
                sources=sources,
                system=system,
                subject=subject,
                prompt_id=prompt_id,
                prompt_version=prompt_version,
                capture=capture,
                capture_reason=capture_reason,
                library_version=_krepis_version,
                error=error,
            )
            sink(row, blobs)
        except Exception as exc:  # noqa: BLE001
            # Not raised: the call already has its answer. The failure is on this
            # ERROR line, in the process-wide count, and on the result.
            count = record_emission_failure()
            logger.error(
                "trace emission failed for callsite_id=%s model=%s "
                "(failures this process=%d): %s",
                self.callsite_id, getattr(result, "model", "?"), count, exc,
            )
            try:
                result.trace_emission_error = str(exc)
            except Exception:  # noqa: BLE001 — frozen/exotic result type
                pass

    # ── transport plumbing ────────────────────────────────────────────

    def _resolve_api_key(self) -> str:
        if self._api_key:
            return self._api_key
        env_name = self.spec.resolved_api_key_env()
        key = os.environ.get(env_name)
        if not key and self.spec.provider == ROUTER_EDGE_PROVIDER:
            # The router edge identifies a consumer by the value of its
            # credential. That one may live in SSM, so that it never has to enter
            # an environment; other providers use the environment only.
            from krepis.router import resolve_router_credential

            key = resolve_router_credential(env_name)
        if not key:
            # The local egress proxy adds the real key and ignores what the
            # client sends, so any non-empty string will do.
            from krepis import model_registry as _mr

            if env_name == _mr.EGRESS_PLACEHOLDER_ENV:
                key = _mr.EGRESS_PLACEHOLDER_DEFAULT
        if not key:
            if self.spec.provider == ROUTER_EDGE_PROVIDER:
                raise LLMConfigError(
                    f"no router-edge credential {env_name!r}: pass api_key=, "
                    f"set the {env_name} environment variable, or put the "
                    f"value in SSM at {_SSM_PREFIX}{env_name} "
                    "(this consumer's identity at the edge is its credential "
                    "VALUE — do not point it at a shared key)"
                )
            raise LLMConfigError(
                f"no API key for provider {self.spec.provider!r}: pass "
                f"api_key= or set the {env_name} environment variable"
            )
        return key

    def _transport_client(self) -> _Transport:
        if self._transport_owner is not None:
            return self._transport_owner._transport_client()
        if self._client is not None:
            return cast(_Transport, self._client)
        api_key = self._resolve_api_key()
        if self._client_factory is not None:
            self._client = self._client_factory(self.spec, api_key)
        elif self.spec.transport == TRANSPORT_ANTHROPIC:
            # Lazy import: an optional extra (krepis[anthropic]).
            import anthropic

            self._client = anthropic.Anthropic(
                api_key=api_key,
                max_retries=self._max_retries,
                timeout=self._timeout,
                base_url=self.spec.base_url or None,
                default_headers=self._upstream_headers(),
            )
        else:
            # Lazy import: an optional extra (krepis[openai]).
            from openai import OpenAI

            self._client = OpenAI(
                base_url=self.spec.resolved_base_url(),
                api_key=api_key,
                max_retries=self._max_retries,
                timeout=self._timeout,
                default_headers=self._upstream_headers(),
            )
        return cast(_Transport, self._client)

    def _upstream_headers(self) -> "Optional[dict[str, str]]":
        """``X-Upstream-Host`` for a spec that names one, else ``None``."""
        if self.spec.upstream_host is None:
            return None
        return {"X-Upstream-Host": self.spec.upstream_host}

    def _call_transport(self, fn: Callable[..., object], /, **kwargs: object) -> object:
        """Issue one provider call and classify its failure.

        A 4xx that refuses the request is permanent and raises an exception that
        retries and fallbacks recognize; see :mod:`krepis.llm_errors`. Any other
        failure passes through unchanged.
        """
        from .llm_errors import raise_if_permanent_contract_error

        # Kept so that a call that raises can be traced with what it sent.
        self._trace_last_request = kwargs
        try:
            return fn(**kwargs)
        except Exception as exc:
            raise_if_permanent_contract_error(
                exc,
                deployment=self.spec.model,
                model_group=self.spec.registry_id,
            )
            raise

    def _is_openrouter(self) -> bool:
        if self.spec.provider == "openrouter":
            return True
        base_url = self.spec.base_url or ""
        return "openrouter.ai" in base_url

    def _capability_gate(
        self,
        param: str,
        supported: bool,
        *,
        on_unsupported: str,
        detail: str = "",
    ) -> bool:
        """Decide what to do with *param* when the target route can't honor it.

        Returns True when the caller should still send it.

        Raises :exc:`~krepis.llm_config.LLMConfigError` by default. With
        ``on_unsupported="drop"``, the drop is recorded in ``dropped_params``.
        """
        if supported:
            return True
        if on_unsupported == "drop":
            self.dropped_params.append(param)
            logger.info(
                "dropping %s: not supported by %s%s",
                param, self.spec.model, f" ({detail})" if detail else "",
            )
            return False
        raise LLMConfigError(
            f"{param} is not supported by model {self.spec.model!r} "
            f"(transport={self.spec.transport}){f' — {detail}' if detail else ''}. "
            f"Pass on_unsupported='drop' to send the request without it and "
            f"record the drop on the result."
        )

    # ── cache breakpoints ─────────────────────────────────────────────

    def _emit_cache_breakpoints(self, cache_system: bool, *, record: bool = True) -> bool:
        """Whether this call may place explicit ``cache_control`` markers.

        Reads the declared capability of the model
        (:attr:`krepis.llm_config.ModelSpec.explicit_cache_breakpoints`), never
        the transport: an Anthropic model behind an OpenAI-shaped route still
        needs markers, and without them it runs uncached at the full input rate
        with no error.

        When the caller asked for caching and the model takes no markers, the
        strip is recorded in ``dropped_params``. ``record=False`` is for methods
        that ask for caching themselves; recording there would mark healthy calls
        as degraded.
        """
        if not cache_system:
            return False
        if self.spec.explicit_cache_breakpoints:
            return True
        if record:
            self.dropped_params.append("cache_system")
        logger.info(
            "dropping cache_system: model %s (provider=%s, registry_id=%s) "
            "does not declare explicit cache_control breakpoints "
            "(automatic_prefix_caching=%s). Markers are emitted only for a "
            "declared M1 model; sending them to a provider that rejects "
            "unknown fields is an outage.",
            self.spec.model, self.spec.provider, self.spec.registry_id,
            self.spec.supports_automatic_prefix_caching,
        )
        return False

    @staticmethod
    def _openai_system_message(system: str, *, cache_breakpoint: bool) -> dict[str, object]:
        """The system message, in the OpenAI-compatible wire shape.

        With a breakpoint, the content is a list of typed parts with
        ``cache_control``, which LiteLLM and OpenRouter translate for the
        upstream provider. The marker ends the stable part of the prompt; on
        per-turn content it would cache nothing.
        """
        if not cache_breakpoint:
            return {"role": "system", "content": system}
        return {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }

    # ── streaming gates ───────────────────────────────────────────────

    def _require_streaming_route(self) -> None:
        """Raise :exc:`StreamingUnsupportedError` unless the route declares streaming.

        Does not use :meth:`_capability_gate`, which could drop ``stream`` and
        make a non-streaming call. A hand-built spec counts as declared.
        """
        if not getattr(self.spec, "supports_streaming", True):
            raise StreamingUnsupportedError(
                f"stream=True was requested for model {self.spec.model!r} "
                f"(provider={self.spec.provider}, "
                f"registry_id={self.spec.registry_id!r}) but the resolved "
                "route does not declare capabilities.streaming. An undeclared "
                "capability is not a capability — nobody measured it. Declare "
                "it on the registry entry (and address the group with "
                "resolve_group_spec(..., requires=('streaming',)) so the chain "
                "is filtered to members that can serve this call shape), or "
                "call without stream=True. This will NOT silently fall back "
                "to a non-streaming request: that is the request-deadline "
                "failure mode streaming exists to remove."
            )

    def _effective_idle_timeout(self, idle_timeout: Optional[float]) -> float:
        """The inter-chunk budget to enforce. Raises ``ValueError`` unless > 0.

        Warns when the transport's own read timeout is smaller, because the idle
        budget can then never fire.
        """
        value = self._stream_idle_timeout if idle_timeout is None else float(idle_timeout)
        if value <= 0:
            raise ValueError("idle_timeout must be > 0")
        if value >= self._timeout:
            logger.warning(
                "llm stream: idle_timeout=%.0fs is at or above the transport "
                "timeout=%.0fs, so the transport's read deadline binds first "
                "and the inter-chunk budget can never fire. Lower "
                "idle_timeout, or raise LLMClient(timeout=...).",
                value, self._timeout,
            )
        return value

    #: Above this multiple of the transport timeout, a ``total_timeout`` is
    #: probably a unit mistake and gets a warning.
    _TOTAL_TIMEOUT_SANITY_FACTOR = 100.0

    def _effective_total_timeout(
        self, total_timeout: Optional[float], *, idle_timeout: float
    ) -> Optional[float]:
        """The total wall-clock budget to enforce, or ``None`` for unbounded.

        Raises ``ValueError`` unless it is greater than *idle_timeout*, which
        could otherwise never fire.
        """
        value = (
            self._stream_total_timeout if total_timeout is None else float(total_timeout)
        )
        if value is None:
            return None
        if value <= 0:
            raise ValueError("total_timeout must be > 0")
        if value <= idle_timeout:
            raise ValueError(
                f"total_timeout={value:.0f}s must be greater than "
                f"idle_timeout={idle_timeout:.0f}s — at or below it, the total "
                "bound always trips before the idle bound could, making "
                "idle_timeout dead code."
            )
        if value >= self._timeout * self._TOTAL_TIMEOUT_SANITY_FACTOR:
            logger.warning(
                "llm stream: total_timeout=%.0fs is >= %.0fx the transport "
                "timeout=%.0fs. This is not necessarily wrong — total_timeout "
                "legitimately exceeds the per-read transport timeout on a "
                "streamed call — but a value this far out is also the "
                "signature of a units mistake (ms vs s). Confirm the units.",
                value, self._TOTAL_TIMEOUT_SANITY_FACTOR, self._timeout,
            )
        return value

    @staticmethod
    def _openai_stream_kwargs(kwargs: dict[str, object]) -> dict[str, object]:
        """Add ``stream`` and the usage opt-in.

        Without ``stream_options.include_usage``, a streamed response carries no
        usage and cannot be priced.
        """
        kw = dict(kwargs)
        kw["stream"] = True
        options = dict(cast("Mapping[str, object]", kw.get("stream_options") or {}))
        options.setdefault("include_usage", True)
        kw["stream_options"] = options
        return kw

    # The payload is a dict and not **kwargs, because it has a key named
    # ``stream`` itself.
    def _openai_completion(
        self,
        completions: _Completions,
        kwargs: dict[str, object],
        *,
        stream: bool,
        idle_timeout: float,
        total_timeout: Optional[float] = None,
    ) -> tuple[object, Mapping[str, str]]:
        """Return the parsed completion and its transport headers."""
        headers: Mapping[str, str] = {}
        # getattr_static: a mock would synthesize the attribute.
        if (
            self.spec.provider == ROUTER_EDGE_PROVIDER
            and getattr_static(completions, "with_raw_response", None) is not None
        ):
            response = self._call_transport(completions.with_raw_response.create, **kwargs)
            headers = getattr(response, "headers", None) or {}
            raw = cast(_RawResponse, response).parse()
        else:
            raw = self._call_transport(completions.create, **kwargs)
        if stream:
            raw = _accumulate_openai_stream(
                cast(Iterable[object], raw), idle_timeout=idle_timeout, total_timeout=total_timeout, spec=self.spec
            )
        return raw, headers

    def _anthropic_message(
        self,
        create: Callable[..., object],
        payload: dict[str, object],
        *,
        stream: bool,
        idle_timeout: float,
        total_timeout: Optional[float] = None,
    ) -> object:
        """One Anthropic-wire message, streamed or not, same return shape."""
        raw = self._call_transport(create, **payload)
        if not stream:
            return raw
        return _accumulate_anthropic_stream(
            cast(Iterable[object], raw), idle_timeout=idle_timeout, total_timeout=total_timeout, spec=self.spec
        )

    def _select_thinking(self, level: Optional[str]) -> "tuple[str, dict[str, object]]":
        from krepis import thinking as _th

        model = repr(self.spec.registry_id or self.spec.model)
        if self.spec.group_primary_model is not None and level not in (None, _th.DEFAULT):
            raise _th.ThinkingLevelError(
                "thinking_not_per_model",
                f"{model} addresses a model group; thinking levels are declared per "
                f"model, so only {_th.DEFAULT!r} may be passed (got {level!r})",
            )
        declared = _th.parse(self.spec.thinking_levels, owner=f"spec for {model}")
        return _th.select(declared, level, wire=self.spec.transport, model=model)

    def _add_anthropic_thinking(self, payload: "dict[str, object]") -> None:
        """Add the thinking level's Messages fields to a built *payload*.

        Sent through ``extra_body``, so that fields unknown to the installed SDK
        still reach the wire.
        """
        if self._thinking_params:
            prior = cast("Mapping[str, object]", payload.get("extra_body") or {})
            payload["extra_body"] = {**prior, **self._thinking_params}

    def _reject_reasoning_on_anthropic(self) -> None:
        """Raise when ``ModelSpec.reasoning`` is set on the anthropic transport.

        It has no equivalent there and would be dropped silently.
        """
        if self.spec.transport == TRANSPORT_ANTHROPIC and self.spec.reasoning is not None:
            raise LLMConfigError(
                "ModelSpec.reasoning has no anthropic-transport equivalent "
                "— set it only on an openai/openrouter ModelSpec."
            )

    # ── usage extraction ──────────────────────────────────────────────

    @staticmethod
    def _usage_from_anthropic(msg: object, into: Optional[LLMUsage] = None) -> LLMUsage:
        usage = _count_attempt(msg, into)
        _reasoning_before = usage.reasoning_tokens
        u = getattr(msg, "usage", None)
        if u is None:
            return usage
        usage.input_tokens += int(getattr(u, "input_tokens", 0) or 0)
        usage.output_tokens += int(getattr(u, "output_tokens", 0) or 0)
        usage.cache_read_tokens += int(
            getattr(u, "cache_read_input_tokens", None) or 0
        )
        cache_create_total = int(getattr(u, "cache_creation_input_tokens", None) or 0)
        cache_creation = getattr(u, "cache_creation", None)
        cache_1h = (
            int(getattr(cache_creation, "ephemeral_1h_input_tokens", 0) or 0)
            if cache_creation is not None
            else 0
        )
        usage.cache_create_1h_tokens += cache_1h
        usage.cache_create_tokens += max(cache_create_total - cache_1h, 0)
        # DeepSeek's Anthropic-compatible endpoint has its own names for the
        # cache counters.
        ds_hit = int(getattr(u, "prompt_cache_hit_tokens", None) or 0)
        if ds_hit:
            usage.cache_read_tokens += ds_hit
        ds_miss = int(getattr(u, "prompt_cache_miss_tokens", None) or 0)
        if ds_miss:
            usage.prompt_cache_miss_tokens += ds_miss
        stu = getattr(u, "server_tool_use", None)
        if stu is not None:
            usage.web_search_requests += int(
                getattr(stu, "web_search_requests", 0) or 0
            )
            usage.web_fetch_requests += int(
                getattr(stu, "web_fetch_requests", 0) or 0
            )
        # Anthropic counts thinking inside ``output_tokens`` and reports no
        # share; some compatible endpoints do.
        usage.reasoning_tokens += int(getattr(u, "reasoning_tokens", None) or 0)
        usage.reasoning_tokens_max_attempt = max(
            usage.reasoning_tokens_max_attempt,
            usage.reasoning_tokens - _reasoning_before,
        )
        return usage

    @staticmethod
    def _usage_from_openai(resp: object, into: Optional[LLMUsage] = None) -> LLMUsage:
        usage = _count_attempt(resp, into)
        _reasoning_before = usage.reasoning_tokens
        u = getattr(resp, "usage", None)
        if u is None:
            return usage
        usage.input_tokens += int(getattr(u, "prompt_tokens", 0) or 0)
        usage.output_tokens += int(getattr(u, "completion_tokens", 0) or 0)
        # Can be a raw dict behind a proxy, where ``getattr`` would silently
        # return the default.
        completion_details = usage_field(u, "completion_tokens_details")
        usage.reasoning_tokens += usage_count(completion_details, "reasoning_tokens")
        cached = openai_cached_tokens(u)
        usage.cache_read_tokens += cached
        usage.cached_in_input_tokens += cached
        usage.prompt_cache_miss_tokens += int(getattr(u, "prompt_cache_miss_tokens", 0) or 0)
        # OpenRouter's count of server-side searches. The SDK does not declare
        # this field and keeps it as a plain dict, so ``getattr`` alone would
        # always read 0.
        stu = usage_field(u, "server_tool_use_details")
        if stu is not None:
            usage.web_search_requests += usage_count(stu, "web_search_requests")
        else:
            usage.web_search_requests += int(getattr(u, "web_search_requests", 0) or 0)
        _add_provider_cost(
            usage, getattr(u, "cost", None), attempts_before=usage.attempts - 1
        )
        usage.reasoning_tokens_max_attempt = max(
            usage.reasoning_tokens_max_attempt,
            usage.reasoning_tokens - _reasoning_before,
        )
        return usage

    def _escalated_budget(self, exhausted: int) -> Optional[int]:
        """The ceiling for the one escalated retry, or ``None`` to give up.

        ``None`` when the factor would not raise the ceiling.
        """
        if self._budget_escalation_factor <= 1.0:
            return None
        escalated = int(exhausted * self._budget_escalation_factor)
        return escalated if escalated > exhausted else None

    def _effective_max_tokens(self, max_tokens: Optional[int]) -> int:
        """The budget to send. Warns when the caller lowers the registry's.

        A lower value is allowed as a cost control. On a reasoning model it can
        mean no answer at all, because ``max_tokens`` bounds reasoning and
        content together.
        """
        if max_tokens is None:
            return self.spec.max_tokens
        if max_tokens < self.spec.max_tokens:
            logger.warning(
                "llm: caller max_tokens=%d OVERRIDES the registry's %d for "
                "provider=%s model=%s — the wire carries %d. A registry-side "
                "budget change cannot reach this call while the override "
                "stands, and on a reasoning model max_tokens bounds reasoning "
                "+ content together.",
                max_tokens, self.spec.max_tokens, self.spec.provider,
                self.spec.model, max_tokens,
            )
        return max_tokens

    def _openai_extra_body(self) -> Optional[dict[str, object]]:
        body: dict[str, object] = {}
        if self._is_openrouter():
            # OpenRouter reports the billed USD cost only on request.
            body["usage"] = {"include": True}
        if self.spec.reasoning is not None:
            # OpenRouter's reasoning control. Without it, a reasoning model can
            # spend its whole output budget on reasoning and return no content.
            body["reasoning"] = self.spec.reasoning
        for key, value in self._thinking_params.items():
            body[key] = value
        return body or None

    def _choice_text_or_llm_error(self, resp: object) -> str:
        """``_choice_text``, with a null-choices body raised as :exc:`LLMError`."""
        try:
            return _choice_text(resp)
        except NullChoicesError as exc:
            raise LLMError(
                f"provider={self.spec.provider} model={self.spec.model}: {exc}",
                usage=self._usage_from_openai(resp),
            ) from exc

    # ── plain completion ──────────────────────────────────────────────

    @_finalize_result
    def complete(
        self,
        *,
        system: str,
        user_content: str,
        max_tokens: Optional[int] = None,
        cache_system: bool = True,
        extra: Optional[dict[str, object]] = None,
        on_unsupported: str = "raise",
        stream: bool = False,
        idle_timeout: Optional[float] = None,
        total_timeout: Optional[float] = None,
        sources: Optional[RenderedSources | Sequence[SourceBlock | Mapping[str, object]]] = None,
        subject: Optional[dict[str, object]] = None,
        prompt_id: Optional[str] = None,
        prompt_version: Optional[str] = None,
        thinking: Optional[str] = None,
    ) -> LLMResult:
        """One plain text generation. Returns a normalized :class:`LLMResult`.

        Raises :exc:`LLMError` or the transport's own exception on a failed call.

        ``cache_system`` asks for a cache marker on the system prompt. It is
        placed only when the model takes explicit markers; otherwise the drop is
        recorded in ``dropped_params``.

        ``stream=True`` returns the same result, but the call then fails after
        ``idle_timeout`` seconds of silence (:exc:`StreamIdleTimeoutError`) or,
        if set, after ``total_timeout`` seconds in all
        (:exc:`StreamTotalTimeoutError`), not on the duration of one read. Both
        default to the client's values, and both errors carry the partial text.
        A route that does not declare streaming raises
        :exc:`StreamingUnsupportedError`.

        ``thinking`` overrides the client's level for this call. ``None`` keeps
        it, and ``"default"`` sends no thinking fields. An undeclared level
        raises ``ThinkingLevelError`` before anything is sent.

        Trace inputs, which only matter with a trace sink (except that a sequence
        of ``sources`` changes the prompt):

        - ``sources``: what the prompt cites. A sequence of
          :class:`~krepis.llm_trace.SourceBlock` is rendered with
          ``<source cid="…">`` delimiters and put before ``user_content``. A
          :class:`~krepis.llm_trace.RenderedSources` must already occur in
          ``user_content`` exactly once. The trace records which sources the
          answer cites with ``[c1]`` markers.
        - ``subject``: what the call is about, as a typed key
          (``{"kind": "ticker", "id": "QLYS"}``).
        - ``prompt_id`` / ``prompt_version``: the prompt's template.
        """
        del sources, subject, prompt_id, prompt_version, thinking  # bound in _finalize_result
        self._reject_reasoning_on_anthropic()
        limit = self._effective_max_tokens(max_tokens)
        if stream:
            self._require_streaming_route()
        idle = self._effective_idle_timeout(idle_timeout) if stream else 0.0
        total = (
            self._effective_total_timeout(total_timeout, idle_timeout=idle)
            if stream
            else None
        )

        cache_breakpoint = self._emit_cache_breakpoints(cache_system)

        if self.spec.transport == TRANSPORT_ANTHROPIC:
            payload = build_messages_payload(
                model=self.spec.model,
                system_prompt=system,
                user_content=user_content,
                max_tokens=limit,
                cache_system=cache_breakpoint,
                extra=extra,
            )
            self._add_anthropic_thinking(payload)
            if stream:
                payload["stream"] = True
            self._dlp_scan_request(payload, context=f"complete anthropic model={self.spec.model}")
            msg = self._anthropic_message(
                self._transport_client().messages.create,
                payload,
                stream=stream,
                idle_timeout=idle,
                total_timeout=total,
            )
            text = "\n\n".join(
                getattr(b, "text", "")
                for b in getattr(msg, "content", []) or []
                if getattr(b, "type", None) == "text"
            ).strip()
            return LLMResult(
                text=text,
                model=getattr(msg, "model", self.spec.model),
                provider=self.spec.provider,
                registry_id=self.spec.registry_id,
                usage=self._usage_from_anthropic(msg),
                raw_request=payload,
                raw_response=msg,
            )

        kwargs: dict[str, object] = {
            "model": self.spec.model,
            "max_tokens": limit,
            "messages": [
                self._openai_system_message(
                    system, cache_breakpoint=cache_breakpoint
                ),
                {"role": "user", "content": user_content},
            ],
        }
        extra_body = self._openai_extra_body()
        if extra_body:
            kwargs["extra_body"] = extra_body
        if extra:
            kwargs.update(extra)
        self._add_edge_headers(kwargs)
        if stream:
            kwargs = self._openai_stream_kwargs(kwargs)
        # Scanned last, so that the scan sees exactly what is sent.
        self._dlp_scan_request(kwargs, context=f"complete openai model={self.spec.model}")
        resp, headers = self._openai_completion(
            self._transport_client().chat.completions,
            kwargs,
            stream=stream,
            idle_timeout=idle,
            total_timeout=total,
        )
        text = self._choice_text_or_llm_error(resp)
        served_model = (
            _resolve_group_served_model(resp, spec=self.spec)
            if self.spec.provider == ROUTER_EDGE_PROVIDER
            else getattr(resp, "model", self.spec.model)
        )
        result = LLMResult(
            text=text,
            model=served_model,
            provider=self.spec.provider,
            registry_id=self.spec.registry_id,
            served_provider=getattr(resp, "provider", None),
            usage=self._usage_from_openai(resp),
            raw_request=kwargs,
            raw_response=resp,
        )
        self._stamp_fallback_facts(result, headers)
        return result

    # ── structured completion ─────────────────────────────────────────

    @_finalize_result
    def structured(
        self,
        *,
        system: str,
        user_content: str,
        schema: _ModelSchema | Mapping[str, object],
        schema_name: str,
        validate: Optional[Callable[[object], None]] = None,
        attempts: int = 2,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        idle_timeout: Optional[float] = None,
        total_timeout: Optional[float] = None,
        sources: Optional[RenderedSources | Sequence[SourceBlock | Mapping[str, object]]] = None,
        subject: Optional[dict[str, object]] = None,
        prompt_id: Optional[str] = None,
        prompt_version: Optional[str] = None,
        thinking: Optional[str] = None,
    ) -> StructuredResult:
        """One schema-constrained call. Validates or raises :exc:`LLMError`.

        ``schema`` is a Pydantic ``BaseModel`` subclass (the instance is then on
        ``StructuredResult.parsed``) or a JSON-schema dict (only ``data`` is
        set).

        ``validate`` is called with the parsed object. Raise ``ValueError`` in it
        to reject the answer; the error text goes back to the model in a retry,
        as for a schema failure.

        ``attempts`` bounds the model calls: the first plus the corrective
        retries. Two things do not count against it, each at most once per call:

        - When the endpoint refuses ``response_format``, the call goes down to
          ``prompt_only`` and records that in ``dropped_params``.
        - When the budget ran out before any content, the call is re-issued with
          a larger ``max_tokens``.

        The rung that served is always on ``structured_output_rung``: a forced
        tool call on the anthropic transport; on the openai transport a strict
        ``response_format`` when ``spec.structured_outputs`` is set, else
        instructions plus tolerant extraction.

        ``stream``, ``idle_timeout``, ``total_timeout``, ``thinking`` and the
        trace inputs work as in :meth:`complete`. The timeouts apply to each
        attempt, and the body is parsed when the stream has ended.
        """
        del sources, subject, prompt_id, prompt_version, thinking  # bound in _finalize_result
        if attempts < 1:
            raise ValueError("attempts must be >= 1")
        self._reject_reasoning_on_anthropic()
        if stream:
            self._require_streaming_route()
        idle = self._effective_idle_timeout(idle_timeout) if stream else 0.0
        total = (
            self._effective_total_timeout(total_timeout, idle_timeout=idle)
            if stream
            else None
        )

        is_pydantic = hasattr(schema, "model_json_schema")
        schema_dict = (
            cast(_ModelSchema, schema).model_json_schema()
            if is_pydantic else dict(cast(Mapping[str, object], schema))
        )
        limit = self._effective_max_tokens(max_tokens)

        def _parse_and_validate(raw_data: object) -> _Parsed:
            parsed: _Parsed
            if is_pydantic:
                parsed = cast(_ModelSchema, schema).model_validate(raw_data)
            else:
                if not isinstance(raw_data, dict):
                    raise ValueError(
                        f"structured output is not a JSON object: "
                        f"{type(raw_data).__name__}"
                    )
                parsed = cast(dict[str, object], raw_data)
            if validate is not None:
                validate(parsed)
            return parsed

        def _dispatch(budget: int) -> StructuredResult:
            if self.spec.transport == TRANSPORT_ANTHROPIC:
                return self._structured_anthropic(
                    system=system,
                    user_content=user_content,
                    schema_dict=schema_dict,
                    schema_name=schema_name,
                    parse_and_validate=_parse_and_validate,
                    is_pydantic=is_pydantic,
                    attempts=attempts,
                    max_tokens=budget,
                    stream=stream,
                    idle_timeout=idle,
                    total_timeout=total,
                )
            return self._structured_openai(
                system=system,
                user_content=user_content,
                schema_dict=schema_dict,
                schema_name=schema_name,
                parse_and_validate=_parse_and_validate,
                is_pydantic=is_pydantic,
                attempts=attempts,
                max_tokens=budget,
                stream=stream,
                idle_timeout=idle,
                total_timeout=total,
            )

        try:
            return _dispatch(limit)
        except BudgetExhaustedError as exhausted:
            escalated = self._escalated_budget(limit)
            if escalated is None:
                raise
            # Outside ``attempts``, which bounds retries of the same request.
            # Happens at most once.
            logger.warning(
                "llm structured provider=%s model=%s callsite=%s: the "
                "completion budget was exhausted before any content "
                "(max_tokens=%d) — re-issuing ONCE at max_tokens=%d. A "
                "call site that escalates routinely has an undersized base "
                "ceiling; the count is on the cost record as "
                "budget_escalations.",
                self.spec.provider, self.spec.model, self.callsite_id,
                limit, escalated,
            )
            try:
                result = _dispatch(escalated)
            except LLMError as exc:
                # The first attempt was billed even if both failed.
                if exc.usage is None:
                    exc.usage = LLMUsage()
                _absorb_usage(exc.usage, exhausted.usage)
                raise
            result.usage.budget_escalations += 1
            _absorb_usage(result.usage, exhausted.usage)
            return result

    def _structured_anthropic(
        self,
        *,
        system: str,
        user_content: str,
        schema_dict: dict[str, object],
        schema_name: str,
        parse_and_validate: Callable[[object], _Parsed],
        is_pydantic: bool,
        attempts: int,
        max_tokens: int,
        stream: bool = False,
        idle_timeout: float = 0.0,
        total_timeout: Optional[float] = None,
    ) -> StructuredResult:
        tool: dict[str, object] = {
            "name": schema_name,
            "description": f"Emit the {schema_name} payload.",
            "input_schema": schema_dict,
        }
        base_payload = build_messages_payload(
            model=self.spec.model,
            system_prompt=system,
            user_content=user_content,
            max_tokens=max_tokens,
            cache_system=self._emit_cache_breakpoints(True, record=False),
            extra={
                "tools": [tool],
                "tool_choice": {"type": "tool", "name": schema_name},
            },
        )
        self._add_anthropic_thinking(base_payload)
        produced = base_payload["messages"]
        # build_messages_payload puts a list there, and this extra replaces only tools and tool_choice.
        if not isinstance(produced, list):
            raise TypeError(f"build_messages_payload returned messages of type {type(produced).__name__}")
        messages = list(cast("list[object]", produced))
        usage = LLMUsage()
        last_error: Optional[Exception] = None
        client = self._transport_client()

        for attempt in range(attempts):
            payload = dict(base_payload)
            payload["messages"] = messages
            if stream:
                payload["stream"] = True
            self._dlp_scan_request(payload, context=f"structured anthropic model={self.spec.model}", usage=usage)
            msg = self._anthropic_message(
                client.messages.create,
                payload,
                stream=stream,
                idle_timeout=idle_timeout,
                total_timeout=total_timeout,
            )
            self._usage_from_anthropic(msg, into=usage)
            tool_input = self._extract_tool_input(msg, schema_name)
            # The budget ran out before the tool call. Not a validation failure:
            # a retry under the same ceiling would fail too.
            if tool_input is None and getattr(msg, "stop_reason", None) == "max_tokens":
                raise _budget_exhausted_error(
                    spec=self.spec,
                    max_tokens=max_tokens,
                    stop_signal="stop_reason='max_tokens'",
                    usage=usage,
                )
            try:
                if tool_input is None:
                    raise ValueError(
                        f"response contained no {schema_name!r} tool_use block"
                    )
                parsed = parse_and_validate(tool_input)
                return StructuredResult(
                    text="",
                    model=getattr(msg, "model", self.spec.model),
                    provider=self.spec.provider,
                    registry_id=self.spec.registry_id,
                    structured_output_rung=_STRUCTURED_RUNG_TOOL_EMULATION,
                    usage=usage,
                    raw_request=payload,
                    raw_response=msg,
                    data=cast(_ParsedModel, parsed).model_dump() if is_pydantic else cast(dict[str, object], parsed),
                    parsed=parsed if is_pydantic else None,
                )
            except Exception as exc:  # noqa: BLE001 — re-raised loud on exhaustion
                last_error = exc
                logger.warning(
                    "llm structured provider=%s model=%s attempt=%d failed "
                    "validation: %s",
                    self.spec.provider,
                    self.spec.model,
                    attempt + 1,
                    exc,
                )
                messages = messages + [
                    {
                        "role": "assistant",
                        "content": [_wire_block(one) for one in cast(_AnthropicMessage, msg).content],
                    },
                    {
                        "role": "user",
                        "content": (
                            "Your previous response failed validation with: "
                            f"{exc}\nCall the {schema_name} tool again with a "
                            f"corrected payload."
                        ),
                    },
                ]

        raise LLMError(
            f"provider={self.spec.provider} model={self.spec.model}: "
            f"structured output failed validation after {attempts} "
            f"attempt(s): {last_error}",
            usage=usage,
        )

    def _structured_openai(
        self,
        *,
        system: str,
        user_content: str,
        schema_dict: dict[str, object],
        schema_name: str,
        parse_and_validate: Callable[[object], _Parsed],
        is_pydantic: bool,
        attempts: int,
        max_tokens: int,
        stream: bool = False,
        idle_timeout: float = 0.0,
        total_timeout: Optional[float] = None,
    ) -> StructuredResult:
        extra_body = self._openai_extra_body()
        # Decided once per call, so that a descent does not record it twice.
        cache_breakpoint = self._emit_cache_breakpoints(True, record=False)

        def _build(rung: str) -> tuple[List[dict[str, object]], dict[str, object]]:
            """Messages and request kwargs for one structured-output rung."""
            msgs: List[dict[str, object]] = [
                self._openai_system_message(
                    system, cache_breakpoint=cache_breakpoint
                )
            ]
            kw: dict[str, object] = {"model": self.spec.model, "max_tokens": max_tokens}
            if rung == _STRUCTURED_RUNG_NATIVE:
                msgs.append({"role": "user", "content": user_content})
                kw["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "strict": True,
                        "schema": schema_dict,
                    },
                }
            else:
                msgs.append(
                    {
                        "role": "user",
                        "content": user_content
                        + _JSON_INSTRUCTION.format(schema=json.dumps(schema_dict)),
                    }
                )
            if extra_body:
                kw["extra_body"] = extra_body
            self._add_edge_headers(kw)
            if stream:
                kw = self._openai_stream_kwargs(kw)
            return msgs, kw

        rung = (
            _STRUCTURED_RUNG_NATIVE
            if self.spec.structured_outputs
            else _STRUCTURED_RUNG_PROMPT_ONLY
        )
        messages, kwargs = _build(rung)

        usage = LLMUsage()
        last_error: Exception | str | None = None  # Exception (validation) or str (transport decode)
        raw_text = ""
        client = self._transport_client()

        # A descent to the lower rung is another request, not a failed attempt,
        # so it extends the budget. It happens at most once.
        descended = False
        budget = attempts
        attempt = -1
        while attempt + 1 < budget:
            attempt += 1
            payload: dict[str, object] = {"messages": messages, **kwargs}
            # Outside the try below: a scan that refuses ends the call.
            self._dlp_scan_request(payload, context=f"structured openai model={self.spec.model}", usage=usage)
            try:
                resp, headers = self._openai_completion(
                    client.chat.completions,
                    payload,
                    stream=stream,
                    idle_timeout=idle_timeout,
                    total_timeout=total_timeout,
                )
                self._usage_from_openai(resp, into=usage)
                raw_text = _choice_text(resp, caller_raises_on_empty=True)
                # Raises past the retry below: every remaining attempt would run
                # out of budget too.
                _reject_budget_exhausted(
                    resp, raw_text, spec=self.spec,
                    max_tokens=max_tokens, usage=usage,
                )
                # Resolved before validation: an unknown served model is a fault
                # of the router that a corrective retry cannot fix.
                served_model = (
                    _resolve_group_served_model(resp, spec=self.spec)
                    if self.spec.provider == ROUTER_EDGE_PROVIDER
                    else getattr(resp, "model", self.spec.model)
                )
            except (json.JSONDecodeError, NullChoicesError) as exc:
                # Failures inside a 200 body, which the SDK's ``max_retries`` does
                # not see. Each counts as one failed attempt.
                if not isinstance(exc, NullChoicesError):
                    # Answered, but unreadable: its usage is not reported.
                    # A null-choices body was already counted above.
                    self._usage_from_openai(None, into=usage)
                kind = (
                    "a null-choices response body"
                    if isinstance(exc, NullChoicesError)
                    else "a non-JSON response body"
                )
                last_error = (
                    f"transport returned {kind} "
                    f"({exc.__class__.__name__}: {exc})"
                )
                logger.warning(
                    "llm structured provider=%s model=%s attempt=%d/%d: %s",
                    self.spec.provider,
                    self.spec.model,
                    attempt + 1,
                    budget,
                    last_error,
                )
                if attempt < budget - 1:
                    _retry_backoff_sleep(attempt)
                continue
            except Exception as exc:  # noqa: BLE001 — re-raised unless it is a refusal
                # Only a refused ``response_format`` is handled here.
                if not (
                    rung == _STRUCTURED_RUNG_NATIVE
                    and not descended
                    and _is_response_format_refusal(exc)
                ):
                    raise
                descended = True
                budget += 1
                rung = _STRUCTURED_RUNG_PROMPT_ONLY
                self.dropped_params.append("response_format")
                messages, kwargs = _build(rung)
                logger.error(
                    "llm structured provider=%s model=%s: the endpoint REFUSED "
                    "response_format (%s: %s). Falling back from native to prompt_only "
                    "for this call and recording the drop on the result "
                    "(dropped_params, structured_output_rung). The registry "
                    "declares this deployment can serve strict structured "
                    "output and the endpoint disagrees — that contradiction is "
                    "a registry defect to fix, not a condition to live on.",
                    self.spec.provider,
                    self.spec.model,
                    exc.__class__.__name__,
                    exc,
                )
                continue
            try:
                parsed = parse_and_validate(_extract_json(raw_text))
                result = StructuredResult(
                    text=raw_text,
                    model=served_model,
                    provider=self.spec.provider,
                    registry_id=self.spec.registry_id,
                    served_provider=getattr(resp, "provider", None),
                    structured_output_rung=rung,
                    usage=usage,
                    raw_request=payload,
                    raw_response=resp,
                    data=cast(_ParsedModel, parsed).model_dump() if is_pydantic else cast(dict[str, object], parsed),
                    parsed=parsed if is_pydantic else None,
                )
                self._stamp_fallback_facts(result, headers)
                return result
            except Exception as exc:  # noqa: BLE001 — re-raised loud on exhaustion
                last_error = exc
                logger.warning(
                    "llm structured provider=%s model=%s attempt=%d failed "
                    "validation: %s",
                    self.spec.provider,
                    self.spec.model,
                    attempt + 1,
                    exc,
                )
                messages = messages + [
                    {"role": "assistant", "content": raw_text},
                    {
                        "role": "user",
                        "content": (
                            "Your previous response failed validation with: "
                            f"{exc}\nReturn ONLY the corrected JSON object."
                        ),
                    },
                ]

        raise LLMError(
            f"provider={self.spec.provider} model={self.spec.model}: "
            f"structured output failed validation after {budget} "
            f"attempt(s) at rung={rung}: {last_error}",
            usage=usage,
        )

    @staticmethod
    def _extract_tool_input(msg: object, tool_name: str) -> Optional[dict[str, object]]:
        for block in cast(Iterable[object], getattr(msg, "content", None) or []):
            if (
                getattr(block, "type", None) == "tool_use"
                and getattr(block, "name", None) == tool_name
            ):
                tool_input = getattr(block, "input", None)
                if isinstance(tool_input, dict):
                    return cast(dict[str, object], tool_input)
        return None

    # ── grounded completion ───────────────────────────────────────────

    def _grounded_anthropic(
        self,
        *,
        system: str,
        user_content: str,
        search: SearchOptions,
        limit: int,
        cache_system: bool,
    ) -> GroundedResult:
        """Generate a grounded answer using Anthropic web search."""
        extra: dict[str, object] = {
            "tools": [build_web_search_tool(max_uses=search.max_uses)],
        }
        if search.force_first:
            extra["tool_choice"] = {"type": "tool", "name": "web_search"}
        payload = build_messages_payload(
            model=self.spec.model,
            system_prompt=system,
            user_content=user_content,
            max_tokens=limit,
            cache_system=self._emit_cache_breakpoints(cache_system),
            extra=extra,
        )
        self._add_anthropic_thinking(payload)
        self._dlp_scan_request(payload, context=f"grounded anthropic model={self.spec.model}")
        msg = self._call_transport(self._transport_client().messages.create, **payload)
        return GroundedResult(
            text=final_text_after_last_tool(getattr(msg, "content", [])),
            model=getattr(msg, "model", self.spec.model),
            provider=self.spec.provider,
            registry_id=self.spec.registry_id,
            usage=self._usage_from_anthropic(msg),
            raw_request=payload,
            raw_response=msg,
            searches=extract_anthropic_search_events(msg),
            citations=extract_anthropic_citations(msg),
        )

    def _grounded_openrouter(
        self,
        *,
        system: str,
        user_content: str,
        search: SearchOptions,
        limit: int,
        cache_system: bool,
        attempts: int,
    ) -> GroundedResult:
        """Generate a grounded answer with bounded OpenRouter retries."""
        tool_params: dict[str, object] = {}
        if search.engine:
            tool_params["engine"] = search.engine
        if search.max_results is not None:
            tool_params["max_results"] = search.max_results
        web_tool: dict[str, object] = {"type": "openrouter:web_search"}
        if tool_params:
            web_tool["parameters"] = tool_params

        extra_body: dict[str, object] = {**(self._openai_extra_body() or {}), "tools": [web_tool]}
        kwargs: dict[str, object] = {
            "model": self.spec.model,
            "max_tokens": limit,
            "messages": [
                self._openai_system_message(
                    system,
                    cache_breakpoint=self._emit_cache_breakpoints(cache_system),
                ),
                {"role": "user", "content": user_content},
            ],
            "extra_body": extra_body,
        }
        usage = LLMUsage()
        last_error: Optional[str] = None
        for attempt in range(attempts):
            try:
                if attempt == 0:
                    self._dlp_scan_request(kwargs, context=f"grounded openrouter model={self.spec.model}")
                resp = self._call_transport(self._transport_client().chat.completions.create, **kwargs)
                self._usage_from_openai(resp, into=usage)
                choice = _first_choice(resp)
            except (json.JSONDecodeError, NullChoicesError) as exc:
                # Failures inside a 200 body, which the SDK's ``max_retries`` does
                # not see.
                if not isinstance(exc, NullChoicesError):
                    # Answered, but unreadable: its usage is not reported.
                    # A null-choices body was already counted above.
                    self._usage_from_openai(None, into=usage)
                kind = (
                    "a null-choices response body"
                    if isinstance(exc, NullChoicesError)
                    else "a non-JSON response body"
                )
                last_error = (
                    f"transport returned {kind} "
                    f"({exc.__class__.__name__}: {exc})"
                )
                logger.warning(
                    "llm complete_grounded provider=%s model=%s "
                    "attempt=%d/%d: %s",
                    self.spec.provider,
                    self.spec.model,
                    attempt + 1,
                    attempts,
                    last_error,
                )
                if attempt < attempts - 1:
                    _retry_backoff_sleep(attempt)
                continue

            text = (choice.message.content or "").strip()

            # The gateway should have executed the server-side tool. A tool call
            # that is still open, or its raw tokens in the content, is not an
            # answer. A plain retry usually succeeds.
            unresolved_tool_call = getattr(choice.message, "tool_calls", None)
            finish_reason = getattr(choice, "finish_reason", None)
            leak_match = _CONTROL_TOKEN_RE.search(text)
            if unresolved_tool_call or finish_reason == "tool_calls" or leak_match:
                if leak_match:
                    last_error = (
                        f"grounded response leaked raw control-token syntax "
                        f"into content ({leak_match.group()!r}) — almost "
                        f"certainly an unresolved/malformed tool call, not "
                        f"usable text."
                    )
                else:
                    last_error = (
                        f"grounded call returned an unresolved tool call "
                        f"instead of a final answer "
                        f"(finish_reason={finish_reason!r}) — the "
                        f"server-side web_search tool was not honored for "
                        f"this model on this transport."
                    )
                logger.warning(
                    "llm complete_grounded provider=%s model=%s "
                    "attempt=%d/%d: %s",
                    self.spec.provider,
                    self.spec.model,
                    attempt + 1,
                    attempts,
                    last_error,
                )
                continue

            return GroundedResult(
                text=text,
                model=getattr(resp, "model", self.spec.model),
                provider=self.spec.provider,
                registry_id=self.spec.registry_id,
                usage=usage,
                raw_request=kwargs,
                raw_response=resp,
                searches=[],
                citations=extract_openrouter_citations(resp),
            )

        raise LLMError(
            f"provider={self.spec.provider} model={self.spec.model}: "
            f"{last_error} Exhausted {attempts} attempt(s) — this is a "
            f"bounded same-provider retry for known-transient OpenRouter "
            f"failure classes (control-token leak / unresolved tool call "
            f"/ malformed transport response); a persistent failure here "
            f"is the caller's cue to escalate to its own cross-provider "
            f"fallback.",
            usage=usage,
        )

    @_finalize_result
    def complete_grounded(
        self,
        *,
        system: str,
        user_content: str,
        search: SearchOptions,
        max_tokens: Optional[int] = None,
        cache_system: bool = True,
        attempts: int = 2,
        sources: Optional[RenderedSources | Sequence[SourceBlock | Mapping[str, object]]] = None,
        subject: Optional[dict[str, object]] = None,
        prompt_id: Optional[str] = None,
        prompt_version: Optional[str] = None,
        thinking: Optional[str] = None,
    ) -> GroundedResult:
        """One web-search-grounded generation.

        - **anthropic**: the server-side ``web_search`` tool, at most
          ``search.max_uses`` times. ``search.force_first`` forces a search.
        - **openrouter**: the ``openrouter:web_search`` server tool.
          ``searches`` is empty, because the response does not expose queries;
          ``usage.web_search_requests`` has their number. ``force_first`` is not
          supported. Set ``spec.reasoning`` for a reasoning model, which can
          otherwise return an empty text.

        Any other provider has no server-side search. That and ``force_first`` on
        openrouter raise :exc:`~krepis.llm_config.LLMConfigError`.

        On openrouter, two transient faults are retried up to ``attempts`` times:
        a tool call that the gateway did not execute, and a body that is not JSON
        or has no choices. When ``attempts`` is used up, :exc:`LLMError` carries
        the usage of all of them.

        ``thinking`` and the trace inputs work as in :meth:`complete`. The web
        citations are traced too, with ``kind: "web"``.
        """
        del sources, subject, prompt_id, prompt_version, thinking  # bound in _finalize_result
        if attempts < 1:
            raise ValueError("attempts must be >= 1")
        self._reject_reasoning_on_anthropic()
        limit = self._effective_max_tokens(max_tokens)

        if self.spec.transport == TRANSPORT_ANTHROPIC:
            return self._grounded_anthropic(
                system=system, user_content=user_content, search=search,
                limit=limit, cache_system=cache_system,
            )

        if not self._is_openrouter():
            raise LLMConfigError(
                f"complete_grounded is only supported on the anthropic "
                f"provider (server-side web_search tool) or openrouter "
                f"(openrouter:web_search server tool); provider "
                f"{self.spec.provider!r} has neither. Ground the call "
                f"yourself (fetch + inject) or flip the model spec."
            )
        if search.force_first:
            raise LLMConfigError(
                "SearchOptions.force_first is not supported on the "
                "openrouter transport — the openrouter:web_search server "
                "tool cannot be forced via tool_choice. Use a prose "
                "directive plus a citation-count floor instead."
            )

        return self._grounded_openrouter(
            system=system, user_content=user_content, search=search,
            limit=limit, cache_system=cache_system, attempts=attempts,
        )


# ── JSON extraction ───────────────────────────────────────────────────────


def _extract_json(text: str) -> object:
    """Parse a JSON object out of model text.

    Tolerates markdown fences and text around the object. Raises
    ``ValueError`` when there is none.
    """
    cleaned = _FENCE_RE.sub("", text).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise ValueError(f"no JSON object found in response: {text[:200]!r}") from None
