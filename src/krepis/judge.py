"""Building blocks for an LLM judge: rubric rendering, structured output, batch ids.

- :class:`JudgeModelSpec`, :func:`resolve`, :func:`request_model_for`: the
  registry of judge models.
- :func:`render_rubric`: put an input/output pair into a rubric template.
- :func:`build_structured_tool_spec`, :func:`parse_batch_tool_result`: force a
  tool call in a Batches API request and read it back from the result.
- :func:`check_openai_tool_response_for_leak`: reject an OpenAI-transport response
  that holds no usable tool call.
- :func:`encode_custom_id`, :func:`decode_custom_id`: pack
  ``(subject_id, run_id, judge_model)`` into a Batches API ``custom_id``.

Rubrics, prompts, output schemas and storage belong to the caller. For a
synchronous structured call use :meth:`krepis.llm.LLMClient.structured`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, cast

__all__ = [
    "JudgeModelSpec",
    "resolve",
    "request_model_for",
    "render_rubric",
    "build_structured_tool_spec",
    "parse_batch_tool_result",
    "ToolResultNotFoundError",
    "encode_custom_id",
    "decode_custom_id",
    "JudgeToolCallLeakError",
    "check_openai_tool_response_for_leak",
]


# ── Judge-model registry ─────────────────────────────────────────────────
#
# A judge model has three identities. Do not merge them:
#
# - ``logical_key``: stable, used for paths, metrics and the custom_id tag. A new
#   snapshot does not change it, so time series continue.
# - ``request_model``: the exact string sent to the API, a dated snapshot where
#   the provider publishes one.
# - the resolved model: what the response says it ran. It belongs to each call, so
#   the caller records it.
#
# Scores from before and after a change of the resolved model are not comparable.
# On such a change, update ``request_model``, log the date with the old and new
# model, and reset every baseline that is built on the scores.


@dataclass(frozen=True)
class JudgeModelSpec:
    """One judge model in the caller's registry."""

    logical_key: str
    """Stable identity for paths, metric dimensions and the custom_id tag."""

    request_model: str
    """Exact string sent to the provider API."""

    tag: str
    """Short custom_id tag; a ``custom_id`` has at most 64 characters."""

    pinned: bool
    """True if ``request_model`` is an immutable dated snapshot, False if it is an alias."""

    pin_note: str
    """Why this model is or is not pinned."""


def resolve(
    model: str, specs: "tuple[JudgeModelSpec, ...]",
) -> JudgeModelSpec:
    """Return the spec whose logical key, request model or tag is ``model``.

    ``specs`` is the caller's registry. Raises ``KeyError`` for an unknown model.
    """
    by_logical = {s.logical_key: s for s in specs}
    by_request = {s.request_model: s for s in specs}
    by_tag = {s.tag: s for s in specs}
    spec = by_logical.get(model) or by_request.get(model) or by_tag.get(model)
    if spec is None:
        raise KeyError(
            f"Unknown judge model {model!r}; register it in the caller's "
            f"judge-model registry (known logical keys: "
            f"{sorted(by_logical)}). Judge models are a closed, audited "
            f"set — an unrecognized id is a bug, not a fallback."
        )
    return spec


def request_model_for(
    logical_key: str, specs: "tuple[JudgeModelSpec, ...]",
) -> str:
    """Return the API model string for a logical judge-model key.

    Raises ``KeyError`` for an unknown key.
    """
    return resolve(logical_key, specs).request_model


# ── Rubric rendering ──────────────────────────────────────────────────────


# The public entry points below keep ``Any`` where callers hand in arbitrary
# JSON-able values, Pydantic classes or SDK response objects; internals cast.
def render_rubric(
    template: str, *, agent_input: Any, agent_output: Any,  # pyright: ignore[reportExplicitAny]
) -> str:
    """Fill the ``{agent_input}`` and ``{agent_output}`` placeholders of ``template``.

    It is a ``str.format`` template. Both values are written as indented JSON; a
    value that JSON cannot represent is written as its ``str()``.
    """
    return template.format(
        agent_input=json.dumps(agent_input, indent=2, default=str),
        agent_output=json.dumps(agent_output, indent=2, default=str),
    )


# ── Structured output in the Batches API ─────────────────────────────────


def build_structured_tool_spec(
    schema: Any, *, tool_name: str, description: str,  # pyright: ignore[reportExplicitAny]
) -> dict[str, Any]:  # pyright: ignore[reportExplicitAny]
    """Return an Anthropic tool spec that makes the model answer in ``schema``.

    ``schema`` is a Pydantic model class or a JSON-schema dict. Send
    ``tool_choice={"type": "tool", "name": tool_name}`` with it, otherwise the
    model may answer in prose.
    """
    schema_dict = (
        schema.model_json_schema() if hasattr(schema, "model_json_schema")
        else dict(schema)
    )
    return {
        "name": tool_name,
        "description": description,
        "input_schema": schema_dict,
    }


class ToolResultNotFoundError(ValueError):
    """The message has no ``tool_use`` block with the expected name.

    This is a different failure from a tool call whose input does not match the
    schema, which raises ``pydantic.ValidationError``. Both are ``ValueError``.
    """


def parse_batch_tool_result(
    message_payload: Any, *, tool_name: str, schema: Optional[Any] = None,  # pyright: ignore[reportExplicitAny]
) -> Any:  # pyright: ignore[reportExplicitAny]
    """Return the input of the ``tool_name`` call in a batch result's message.

    ``message_payload`` is an SDK ``Message`` or its dict. With a Pydantic class as
    ``schema`` the result is a validated instance; otherwise it is the raw input.

    Raises :exc:`ToolResultNotFoundError` when the model did not call the tool,
    and ``pydantic.ValidationError`` when the input does not match ``schema``.
    """
    content = cast(
        "Iterable[object]",
        message_payload["content"]
        if isinstance(message_payload, dict)
        else message_payload.content,
    )
    for block in content:
        block_type = (
            cast("dict[str, object]", block).get("type")
            if isinstance(block, dict)
            else getattr(block, "type")
        )
        block_name = (
            cast("dict[str, object]", block).get("name")
            if isinstance(block, dict)
            else getattr(block, "name", None)
        )
        if block_type == "tool_use" and block_name == tool_name:
            tool_input = (
                cast("dict[str, object]", block)["input"]
                if isinstance(block, dict)
                else getattr(block, "input")
            )
            if schema is not None and hasattr(schema, "model_validate"):
                return schema.model_validate(tool_input)
            return tool_input
    raise ToolResultNotFoundError(
        f"No tool_use block named {tool_name!r} found in batch result "
        f"message; the judge LLM did not emit the structured output via "
        f"the forced tool — inspect the raw batch result on the "
        f"provider's side."
    )


# ── Unusable tool calls on the OpenAI transport ──────────────────────────
#
# A response can hold no usable tool call in two ways that a plain retry does not
# fix: a reasoning model spends all of ``max_tokens`` before the call, or the
# model's own tool-call tokens arrive as text in ``message.content``.


class JudgeToolCallLeakError(ValueError):
    """An OpenAI-transport response holds no usable structured tool call.

    It was cut off before the call, or the model's tool-call tokens leaked into
    ``content``. It is a ``ValueError``, but not a ``pydantic.ValidationError``, so
    that a caller can count it apart from an ordinary schema mismatch.
    """

    def __init__(
        self, message: str, *, reason: str, finish_reason: Optional[str]
    ) -> None:
        super().__init__(message)
        self.reason = reason
        """One of the two ``REASON_*`` constants below."""
        self.finish_reason = finish_reason
        """The provider's raw ``finish_reason``, if it gave one."""


REASON_TRUNCATED_BEFORE_TOOL_CALL = "truncated_before_tool_call"
REASON_CONTROL_TOKEN_LEAK = "control_token_leak"

_JUDGE_CONTROL_TOKEN_RE = re.compile(r"<\|[a-zA-Z0-9_]{1,60}\|>")
"""Same pattern as ``krepis.llm._CONTROL_TOKEN_RE``."""


def _field(obj: object, name: str) -> object:
    """``obj.get(name)`` for a dict, else ``getattr(obj, name, None)``."""
    if isinstance(obj, dict):
        return cast("dict[str, object]", obj).get(name)
    return getattr(obj, name, None)


def check_openai_tool_response_for_leak(
    choice: Any, *, tool_name: str,  # pyright: ignore[reportExplicitAny]
) -> None:
    """Raise :exc:`JudgeToolCallLeakError` if ``choice`` holds no usable tool call.

    ``choice`` is ``response.choices[0]`` or its dict. Call this before you parse
    the response; it does not replace schema validation, and it does not check the
    name of the called tool.

    Raises for a response that was cut off (``finish_reason == "length"``) without
    ``tool_calls``, and for ``<|...|>`` control tokens in ``message.content``. The
    second one raises even when ``tool_calls`` is present, because the calls of a
    leaking model are not reliable.
    """
    message = _field(choice, "message")
    finish_reason = cast(Optional[str], _field(choice, "finish_reason"))
    tool_calls = _field(message, "tool_calls")
    content = cast(str, _field(message, "content") or "")

    if finish_reason == "length" and not tool_calls:
        raise JudgeToolCallLeakError(
            f"tool={tool_name!r}: response truncated before emitting the "
            f"forced tool call (finish_reason='length', no tool_calls) — "
            f"almost certainly a reasoning-capable model exhausting its "
            f"token budget on internal chain-of-thought before the tool "
            f"call. Raise max_tokens and/or set ModelSpec.reasoning="
            f"{{'exclude': True}} (see krepis.llm_config.ModelSpec.reasoning "
            f"docstring) rather than treating this as an ordinary parse "
            f"retry.",
            reason=REASON_TRUNCATED_BEFORE_TOOL_CALL,
            finish_reason=finish_reason,
        )

    leak_match = _JUDGE_CONTROL_TOKEN_RE.search(content)
    if leak_match:
        raise JudgeToolCallLeakError(
            f"tool={tool_name!r}: judge response leaked raw control-token "
            f"syntax into content ({leak_match.group()!r}) — the model's "
            f"native tool-call dialect was not resolved into a structured "
            f"tool_calls entry by the gateway. Never parse `content` as "
            f"the judge's structured output unconditionally; this is a "
            f"transport/gateway failure, not a scoring input.",
            reason=REASON_CONTROL_TOKEN_LEAK,
            finish_reason=finish_reason,
        )


# ── Batch custom_id codec ─────────────────────────────────────────────────


_CUSTOM_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
"""The ``custom_id`` format of the Message Batches API."""


def encode_custom_id(
    *,
    subject_id: str,
    run_id: str,
    judge_model: str,
    tag_by_logical: Mapping[str, str],
) -> str:
    """Pack ``(subject_id, run_id, judge_model)`` into a batch ``custom_id``.

    ``tag_by_logical`` maps each judge model's logical key to its short tag.
    Characters that the API does not allow become ``-``, and a long
    ``subject_id`` is cut so that the id fits in 64 characters. Neither can be
    undone by :func:`decode_custom_id`.
    """
    tag = tag_by_logical.get(judge_model)
    if tag is None:
        # An unregistered model must not raise. This tag cannot be decoded to the
        # model, and it differs between processes.
        tag = f"x{abs(hash(judge_model)) % 10_000:04d}"
    safe_subject = re.sub(r"[^a-zA-Z0-9_-]", "-", subject_id)
    safe_run = re.sub(r"[^a-zA-Z0-9_-]", "-", run_id)
    # Two "__" separators take 4 characters.
    fixed_overhead = len(safe_run) + len(tag) + 4
    max_subject = max(8, 64 - fixed_overhead)
    if len(safe_subject) > max_subject:
        safe_subject = safe_subject[:max_subject]
    cid = f"{safe_subject}__{safe_run}__{tag}"
    if not _CUSTOM_ID_PATTERN.match(cid):
        # Too long even with a cut subject. This cuts the tail, where the tag is.
        cid = re.sub(r"[^a-zA-Z0-9_-]", "-", cid)[:64]
    return cid


def decode_custom_id(
    custom_id: str, *, tag_by_logical: Mapping[str, str],
) -> tuple[str, str, str]:
    """Return ``(subject_id, run_id, judge_model)`` from a batch ``custom_id``.

    ``subject_id`` and ``run_id`` come back as they were packed, with replaced
    characters and possibly cut. An unknown tag is returned as the judge model.

    Raises ``ValueError`` if the id does not have three ``__``-separated parts.
    """
    tag_reverse = {v: k for k, v in tag_by_logical.items()}
    parts = custom_id.split("__")
    if len(parts) != 3:
        raise ValueError(
            f"Cannot decode batch custom_id={custom_id!r}: expected "
            f"three '__'-separated segments, got {len(parts)}."
        )
    safe_subject, safe_run, tag = parts
    judge_model = tag_reverse.get(tag, tag)
    return safe_subject, safe_run, judge_model
