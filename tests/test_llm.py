"""Tests for ``krepis.llm.LLMClient`` — both transports via fake clients."""

import json
import logging
from datetime import date
from types import SimpleNamespace

import pytest
from dataclasses import replace
from pydantic import BaseModel, Field

import krepis.llm as _llm
from krepis.cost import (
    load_default_pricing,
    metadata_from_openai_completion,
    recompute_cost,
    record_llm_call,
)
from krepis.session_dlp import (
    DLP_BLOCKED,
    DLP_DISABLED,
    DLP_OK,
    DLPVerdict,
)
from krepis.llm import (
    BudgetExhaustedError,
    LLMClient,
    LLMError,
    LLMUsage,
    NullChoicesError,
    SearchOptions,
    _extract_json,
    _first_choice,
)
from krepis.llm_config import ROUTER_EDGE_PROVIDER, LLMConfigError, ModelSpec


# ── fixtures / fakes ──────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _api_keys(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    # DLP is fail-closed when gitleaks is absent (e.g. CI runners); unit
    # tests of LLM transport/retries/structured-output are not exercising
    # the DLP path — session_dlp tests cover that separately, with skips
    # when gitleaks is unavailable.  Disable DLP here so the LLM transport
    # unit tests don't all block on a missing gitleaks binary.
    monkeypatch.setenv("KREPIS_DLP_DISABLED", "1")
    # The disabled-DLP warning fires once per process, on whichever test calls
    # first. Under xdist that is any test, and those asserting "no warning"
    # failed by order. Mark it already given; the DLP-disabled tests reset it.
    monkeypatch.setattr(_llm, "_DLP_DISABLED_WARNED", True, raising=True)


def _text_block(text):
    return SimpleNamespace(type="text", text=text)


def _tool_use_block(name, tool_input, block_id="tu_1"):
    return SimpleNamespace(type="tool_use", name=name, input=tool_input, id=block_id)


def _search_use_block(query, block_id):
    return SimpleNamespace(
        type="server_tool_use", name="web_search", id=block_id,
        input={"query": query},
    )


def _search_result_block(tool_use_id, urls):
    return SimpleNamespace(
        type="web_search_tool_result",
        tool_use_id=tool_use_id,
        content=[SimpleNamespace(url=u, title=f"title:{u}") for u in urls],
    )


def _anthropic_usage(**kw):
    defaults = dict(
        input_tokens=100, output_tokens=50,
        cache_read_input_tokens=0, cache_creation_input_tokens=0,
        cache_creation=None, server_tool_use=None,
    )
    defaults.update(kw)
    return SimpleNamespace(**defaults)


def _anthropic_msg(content, usage=None, model="claude-haiku-4-5"):
    return SimpleNamespace(
        content=content, usage=usage or _anthropic_usage(), model=model
    )


class FakeAnthropic:
    """messages.create fake: pops queued responses, records payloads."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.payloads = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **payload):
        self.payloads.append(payload)
        return self._responses.pop(0)


def _openai_usage(
    prompt=100, completion=50, cached=0, cost=None, searches=None,
    nested_searches=None, nested_searches_obj=None, reasoning=None,
):
    u = SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
    )
    if reasoning is not None:
        # `reasoning` may be an int (typed SDK shape) or a dict, because a
        # proxied provider delivers this as raw decoded JSON — both must read.
        u.completion_tokens_details = (
            reasoning if isinstance(reasoning, dict)
            else SimpleNamespace(reasoning_tokens=reasoning)
        )
    if cost is not None:
        u.cost = cost
    if searches is not None:
        u.web_search_requests = searches
    if nested_searches is not None:
        # The REAL OpenRouter shape: server_tool_use_details is an unmodeled
        # Pydantic "extra" field, so the SDK stores it as a plain dict, NOT an
        # attribute-bearing object, although the equivalent Anthropic field IS a
        # proper nested object.
        u.server_tool_use_details = {"web_search_requests": nested_searches}
    if nested_searches_obj is not None:
        # Belt-and-suspenders: some other OpenAI-compatible provider might
        # report this as a proper attribute-bearing object instead — the
        # extraction code supports both shapes.
        u.server_tool_use_details = SimpleNamespace(
            web_search_requests=nested_searches_obj
        )
    return u


def _openai_resp(
    content, usage=None, model="moonshotai/kimi-k2.6", annotations=None,
    finish_reason=None, tool_calls=None, served_provider=None, headers=None,
):
    message = SimpleNamespace(content=content)
    if annotations is not None:
        message.annotations = annotations
    if tool_calls is not None:
        message.tool_calls = tool_calls
    choice = SimpleNamespace(message=message)
    if finish_reason is not None:
        choice.finish_reason = finish_reason
    resp = SimpleNamespace(
        choices=[choice],
        usage=usage or _openai_usage(),
        model=model,
        test_headers=headers or {},
    )
    if served_provider is not None:
        # Mirrors OpenRouter's non-standard top-level `provider` field, which
        # names the routed upstream backend (e.g. "DeepInfra"), distinct from
        # the static transport name.
        resp.provider = served_provider
    return resp


class FakeOpenAI:
    def __init__(self, responses):
        self._responses = list(responses)
        self.kwargs = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(
                create=self._create,
                with_raw_response=SimpleNamespace(create=self._create_raw),
            )
        )

    def _create(self, **kwargs):
        self.kwargs.append(kwargs)
        nxt = self._responses.pop(0)
        # A queued Exception is RAISED rather than returned, so a test can
        # script a provider-side rejection (a 400) in the same list as normal
        # responses. The SDK raises for these; the fake must too, or the
        # scripted failure silently becomes a success-shaped object.
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt

    def _create_raw(self, **kwargs):
        response = self._create(**kwargs)
        return SimpleNamespace(headers=response.test_headers, parse=lambda: response)


_PRIMARY_HEADERS = {"x-litellm-attempted-fallbacks": "0"}
_FALLBACK_HEADERS = {"x-litellm-attempted-fallbacks": "1"}


def _client(spec, fake):
    return LLMClient(
        spec,
        callsite_id="krepis-test",
        client_factory=lambda _spec, _key: fake,
    )


ANTHROPIC_SPEC = ModelSpec("anthropic", "claude-haiku-4-5", max_tokens=1024)
OPENROUTER_SPEC = ModelSpec("openrouter", "moonshotai/kimi-k2.6", max_tokens=1024)
OPENROUTER_LOOSE_SPEC = ModelSpec(
    "openrouter", "qwen/qwen3.7-plus:floor", max_tokens=1024,
    structured_outputs=False,
)


class Spec(BaseModel):
    name: str
    score: int = Field(ge=0, le=100)


# ── complete ──────────────────────────────────────────────────────────────


class TestComplete:
    def test_anthropic(self):
        fake = FakeAnthropic([
            _anthropic_msg(
                [_text_block("hello"), _text_block("world")],
                usage=_anthropic_usage(
                    cache_read_input_tokens=40,
                    cache_creation_input_tokens=10,
                ),
            )
        ])
        result = _client(ANTHROPIC_SPEC, fake).complete(
            system="sys", user_content="hi"
        )
        assert result.text == "hello\n\nworld"
        assert result.provider == "anthropic"
        assert result.usage.input_tokens == 100
        assert result.usage.cache_read_tokens == 40
        assert result.usage.cache_create_tokens == 10
        payload = fake.payloads[0]
        assert payload["model"] == "claude-haiku-4-5"
        assert payload["max_tokens"] == 1024
        assert payload["system"][0]["cache_control"] == {"type": "ephemeral"}

    def test_anthropic_cache_system_off(self):
        fake = FakeAnthropic([_anthropic_msg([_text_block("x")])])
        _client(ANTHROPIC_SPEC, fake).complete(
            system="sys", user_content="hi", cache_system=False
        )
        assert "cache_control" not in fake.payloads[0]["system"][0]

    def test_anthropic_served_provider_is_none(self):
        # Single-backend transport — no routing ambiguity, no field to read.
        fake = FakeAnthropic([_anthropic_msg([_text_block("x")])])
        result = _client(ANTHROPIC_SPEC, fake).complete(
            system="sys", user_content="hi"
        )
        assert result.served_provider is None

    def test_openrouter_served_provider_captured(self):
        # Jurisdiction and compliance checks read this field instead of
        # parsing raw_response themselves.
        fake = FakeOpenAI([_openai_resp("hey", served_provider="DeepInfra")])
        result = _client(OPENROUTER_SPEC, fake).complete(
            system="sys", user_content="hi"
        )
        assert result.served_provider == "DeepInfra"

    def test_served_provider_absent_when_not_reported(self):
        fake = FakeOpenAI([_openai_resp("hey")])
        result = _client(OPENROUTER_SPEC, fake).complete(
            system="sys", user_content="hi"
        )
        assert result.served_provider is None

    def test_cached_input_is_charged_once(self):
        usage = _openai_usage(prompt=100_000, completion=0, cached=92_000)
        resp = _openai_resp("OK", usage=usage)
        result = _client(OPENROUTER_SPEC, FakeOpenAI([resp])).complete(
            system="s", user_content="u"
        )
        at = date(2026, 7, 3)
        pricing = load_default_pricing()
        card = pricing.get(resp.model, at)
        expected = (8_000 * card.input_per_1m + 92_000 * card.cache_read_per_1m) / 1_000_000
        record = record_llm_call(result, pricing=pricing, at=at)
        assert record["input_tokens"] == 100_000
        assert record["cache_read_tokens"] == record["cached_in_input_tokens"] == 92_000
        assert record["cost_source"] == "price_card"
        assert record["cost_usd"] == pytest.approx(expected)
        md = metadata_from_openai_completion(resp)
        assert recompute_cost(md, pricing, at=at) == pytest.approx(expected)

    def test_openrouter_includes_usage_accounting(self):
        fake = FakeOpenAI([
            _openai_resp("hey", usage=_openai_usage(cached=25, cost=0.00123))
        ])
        result = _client(OPENROUTER_SPEC, fake).complete(
            system="sys", user_content="hi"
        )
        assert result.text == "hey"
        assert result.usage.cache_read_tokens == 25
        assert result.usage.provider_cost_usd == pytest.approx(0.00123)
        kwargs = fake.kwargs[0]
        assert kwargs["extra_body"] == {"usage": {"include": True}}
        assert kwargs["messages"][0] == {"role": "system", "content": "sys"}

    def test_plain_openai_no_extra_body(self):
        fake = FakeOpenAI([_openai_resp("hey")])
        _client(ModelSpec("openai", "gpt-x"), fake).complete(
            system="s", user_content="u"
        )
        assert "extra_body" not in fake.kwargs[0]

    def test_missing_api_key_raises(self, monkeypatch):
        monkeypatch.delenv("OPENROUTER_API_KEY")
        client = LLMClient(OPENROUTER_SPEC, callsite_id="krepis-test")
        with pytest.raises(LLMConfigError, match="OPENROUTER_API_KEY"):
            client.complete(system="s", user_content="u")

    def test_reasoning_forwarded_on_openrouter(self):
        fake = FakeOpenAI([_openai_resp("hey")])
        spec = ModelSpec(
            "openrouter", "moonshotai/kimi-k2.6", max_tokens=1024,
            reasoning={"exclude": True},
        )
        _client(spec, fake).complete(system="s", user_content="u")
        assert fake.kwargs[0]["extra_body"] == {
            "usage": {"include": True}, "reasoning": {"exclude": True},
        }

    def test_reasoning_on_anthropic_raises(self):
        spec = ModelSpec(
            "anthropic", "claude-haiku-4-5", max_tokens=1024,
            reasoning={"effort": "low"},
        )
        client = _client(spec, FakeAnthropic([]))
        with pytest.raises(LLMConfigError, match="reasoning"):
            client.complete(system="s", user_content="u")


# ── structured ────────────────────────────────────────────────────────────


class TestStructuredAnthropic:
    def test_forced_tool_success(self):
        fake = FakeAnthropic([
            _anthropic_msg(
                [_tool_use_block("emit_spec", {"name": "a", "score": 90})]
            )
        ])
        result = _client(ANTHROPIC_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="emit_spec"
        )
        assert result.parsed == Spec(name="a", score=90)
        assert result.data == {"name": "a", "score": 90}
        payload = fake.payloads[0]
        assert payload["tool_choice"] == {"type": "tool", "name": "emit_spec"}
        assert payload["tools"][0]["input_schema"] == Spec.model_json_schema()

    def test_correction_retry_recovers(self):
        bad = _anthropic_msg(
            [_tool_use_block("emit_spec", {"name": "a", "score": 999})]
        )
        good = _anthropic_msg(
            [_tool_use_block("emit_spec", {"name": "a", "score": 50})]
        )
        fake = FakeAnthropic([bad, good])
        result = _client(ANTHROPIC_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="emit_spec"
        )
        assert result.parsed.score == 50
        # usage accumulated across BOTH attempts
        assert result.usage.input_tokens == 200
        # retry conversation carried the assistant turn + correction
        retry_messages = fake.payloads[1]["messages"]
        assert len(retry_messages) == 3
        assert retry_messages[1]["role"] == "assistant"
        assert "failed validation" in retry_messages[2]["content"]

    def test_exhaustion_raises_with_usage(self):
        bad = _anthropic_msg(
            [_tool_use_block("emit_spec", {"name": "a", "score": 999})]
        )
        fake = FakeAnthropic([bad, bad])
        with pytest.raises(LLMError) as exc_info:
            _client(ANTHROPIC_SPEC, fake).structured(
                system="s", user_content="u", schema=Spec,
                schema_name="emit_spec",
            )
        assert exc_info.value.usage.input_tokens == 200

    def test_domain_validate_hook_feeds_retry(self):
        first = _anthropic_msg(
            [_tool_use_block("emit_spec", {"name": "ungrounded", "score": 10})]
        )
        second = _anthropic_msg(
            [_tool_use_block("emit_spec", {"name": "grounded", "score": 10})]
        )
        fake = FakeAnthropic([first, second])

        def check(spec):
            if spec.name != "grounded":
                raise ValueError("name must be grounded in the input")

        result = _client(ANTHROPIC_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec,
            schema_name="emit_spec", validate=check,
        )
        assert result.parsed.name == "grounded"
        assert "grounded in the input" in fake.payloads[1]["messages"][2]["content"]

    def test_missing_tool_block_retries_then_raises(self):
        no_tool = _anthropic_msg([_text_block("I refuse to use tools")])
        fake = FakeAnthropic([no_tool, no_tool])
        with pytest.raises(LLMError, match="no 'emit_spec' tool_use block"):
            _client(ANTHROPIC_SPEC, fake).structured(
                system="s", user_content="u", schema=Spec,
                schema_name="emit_spec",
            )


class TestStructuredOpenAI:
    @pytest.mark.parametrize("exhausted", [False, True])
    def test_cached_input_is_priced_across_both_attempts(self, exhausted):
        first = _openai_resp(
            "" if exhausted else "{}",
            usage=_openai_usage(cached=40, completion=1024 if exhausted else 10),
            finish_reason="length" if exhausted else "stop",
        )
        second = _openai_resp('{"name": "a", "score": 5}', usage=_openai_usage(cached=80))
        fake = FakeOpenAI([first, second])
        result = _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="emit_spec"
        )
        at = date(2026, 7, 3)
        record = record_llm_call(result, at=at)
        assert record["cached_in_input_tokens"] == 120
        expected = sum(record_llm_call(resp, at=at)["cost_usd"] for resp in (first, second))
        assert record["cost_usd"] == pytest.approx(expected)

    def test_strict_json_schema(self):
        fake = FakeOpenAI([_openai_resp('{"name": "a", "score": 5}')])
        result = _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="emit_spec"
        )
        assert result.parsed == Spec(name="a", score=5)
        rf = fake.kwargs[0]["response_format"]
        assert rf["type"] == "json_schema"
        assert rf["json_schema"]["strict"] is True
        assert rf["json_schema"]["schema"] == Spec.model_json_schema()

    def test_no_strict_support_uses_json_instruction_and_fences(self):
        fake = FakeOpenAI([
            _openai_resp('```json\n{"name": "a", "score": 5}\n```')
        ])
        result = _client(OPENROUTER_LOOSE_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="emit_spec"
        )
        assert result.parsed.score == 5
        kwargs = fake.kwargs[0]
        assert "response_format" not in kwargs
        assert "JSON Schema" in kwargs["messages"][1]["content"]

    def test_rung_is_recorded_on_an_undegraded_call(self):
        """A healthy call publishes its rung too: the field must never be the
        empty string on a successful call."""
        fake = FakeOpenAI([_openai_resp('{"name": "a", "score": 5}')])
        result = _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="emit_spec"
        )
        assert result.structured_output_rung == "native"
        assert result.dropped_params == []

        fake2 = FakeOpenAI([_openai_resp('{"name": "a", "score": 5}')])
        loose = _client(OPENROUTER_LOOSE_SPEC, fake2).structured(
            system="s", user_content="u", schema=Spec, schema_name="emit_spec"
        )
        assert loose.structured_output_rung == "prompt_only"

    def test_response_format_refusal_descends_one_rung_and_records_it(self):
        """A provider can answer ``400 This response_format type is unavailable
        now``. That is neither a decode failure nor a validation failure, so the
        retry loop has to know it: the call must descend the ladder, and the
        descent must be recorded."""
        fake = FakeOpenAI([
            RuntimeError(
                "Error code: 400 - {'error': {'message': 'This "
                "response_format type is unavailable now', 'type': "
                "'invalid_request_error'}}"
            ),
            _openai_resp('{"name": "a", "score": 5}'),
        ])
        result = _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="emit_spec"
        )
        assert result.parsed == Spec(name="a", score=5)
        assert result.structured_output_rung == "prompt_only"
        assert result.dropped_params == ["response_format"]
        # The re-issued request is the prompt_only rung, not the same one.
        assert "response_format" in fake.kwargs[0]
        assert "response_format" not in fake.kwargs[1]
        assert "JSON Schema" in fake.kwargs[1]["messages"][1]["content"]

    def test_descent_does_not_spend_the_callers_retry_budget(self):
        """A rung descent is a different request, not a failed attempt. With
        ``attempts=1`` the descent must still get its one call — otherwise the
        ladder exists but can never actually run at the default budget."""
        fake = FakeOpenAI([
            RuntimeError("400 response_format is not supported by this model"),
            _openai_resp('{"name": "a", "score": 5}'),
        ])
        result = _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec,
            schema_name="emit_spec", attempts=1,
        )
        assert result.structured_output_rung == "prompt_only"
        assert len(fake.kwargs) == 2

    def test_descent_happens_at_most_once(self):
        """The ladder has one rung below native on this transport. A second
        refusal is a real failure and must raise, not loop."""
        fake = FakeOpenAI([
            RuntimeError("400 response_format type is unavailable now"),
            RuntimeError("400 response_format type is unavailable now"),
        ])
        with pytest.raises(RuntimeError, match="unavailable now"):
            _client(OPENROUTER_SPEC, fake).structured(
                system="s", user_content="u", schema=Spec,
                schema_name="emit_spec",
            )
        assert len(fake.kwargs) == 2

    def test_a_schema_rejection_still_raises(self):
        """A 400 that names ``response_format`` because the SCHEMA was
        rejected is a caller defect. Degrading it would swap a loud, correct
        failure for a quietly weaker rung — the refusal match requires the
        message to also say the parameter cannot be served."""
        fake = FakeOpenAI([
            RuntimeError(
                "400 Invalid schema for response_format 'emit_spec': "
                "'score' is not of type 'string'"
            ),
            _openai_resp('{"name": "a", "score": 5}'),
        ])
        with pytest.raises(RuntimeError, match="Invalid schema"):
            _client(OPENROUTER_SPEC, fake).structured(
                system="s", user_content="u", schema=Spec,
                schema_name="emit_spec",
            )
        assert len(fake.kwargs) == 1

    def test_an_unrelated_transport_error_still_raises(self):
        """The descent clause must not become a general transport catch-all."""
        fake = FakeOpenAI([RuntimeError("429 rate limited")])
        with pytest.raises(RuntimeError, match="rate limited"):
            _client(OPENROUTER_SPEC, fake).structured(
                system="s", user_content="u", schema=Spec,
                schema_name="emit_spec",
            )
        assert len(fake.kwargs) == 1

    def test_a_loose_spec_never_descends(self):
        """A spec that never claimed native structured output is already at
        ``prompt_only``; there is nothing below it to descend to."""
        fake = FakeOpenAI([RuntimeError("400 response_format is unavailable")])
        with pytest.raises(RuntimeError, match="unavailable"):
            _client(OPENROUTER_LOOSE_SPEC, fake).structured(
                system="s", user_content="u", schema=Spec,
                schema_name="emit_spec",
            )
        assert len(fake.kwargs) == 1

    def test_dropped_params_do_not_leak_into_the_next_call(self):
        """``dropped_params`` lives on the CLIENT and clients are reused. A
        drop recorded on one call must not ride along on the next result and
        misreport a fully-honored call as degraded."""
        fake = FakeOpenAI([
            RuntimeError("400 response_format type is unavailable now"),
            _openai_resp('{"name": "a", "score": 5}'),
            _openai_resp('{"name": "b", "score": 6}'),
        ])
        client = _client(OPENROUTER_SPEC, fake)
        first = client.structured(
            system="s", user_content="u", schema=Spec, schema_name="emit_spec"
        )
        second = client.structured(
            system="s", user_content="u", schema=Spec, schema_name="emit_spec"
        )
        assert first.dropped_params == ["response_format"]
        assert second.dropped_params == []

    def test_anthropic_rung_is_tool_emulation(self):
        fake = FakeAnthropic([
            _anthropic_msg([_tool_use_block("emit_spec", {"name": "a", "score": 5})])
        ])
        result = _client(ANTHROPIC_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="emit_spec"
        )
        assert result.structured_output_rung == "tool_emulation"

    def test_raw_dict_schema(self):
        fake = FakeOpenAI([_openai_resp('{"anything": 1}')])
        result = _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u",
            schema={"type": "object"}, schema_name="blob",
        )
        assert result.data == {"anything": 1}
        assert result.parsed is None

    def test_served_provider_captured(self):
        fake = FakeOpenAI([
            _openai_resp('{"anything": 1}', served_provider="AtlasCloud")
        ])
        result = _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u",
            schema={"type": "object"}, schema_name="blob",
        )
        assert result.served_provider == "AtlasCloud"

    def test_reasoning_forwarded(self):
        fake = FakeOpenAI([_openai_resp('{"name": "a", "score": 5}')])
        spec = ModelSpec(
            "openrouter", "moonshotai/kimi-k2.6", max_tokens=1024,
            reasoning={"max_tokens": 500},
        )
        _client(spec, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="emit_spec"
        )
        assert fake.kwargs[0]["extra_body"]["reasoning"] == {"max_tokens": 500}

    def test_reasoning_on_anthropic_raises(self):
        spec = ModelSpec(
            "anthropic", "claude-haiku-4-5", max_tokens=1024,
            reasoning={"effort": "low"},
        )
        client = _client(spec, FakeAnthropic([]))
        with pytest.raises(LLMConfigError, match="reasoning"):
            client.structured(
                system="s", user_content="u", schema=Spec, schema_name="emit_spec"
            )

    def test_exhaustion_raises(self):
        fake = FakeOpenAI([
            _openai_resp("not json at all"),
            _openai_resp("still not json"),
        ])
        with pytest.raises(LLMError):
            _client(OPENROUTER_SPEC, fake).structured(
                system="s", user_content="u", schema=Spec,
                schema_name="emit_spec",
            )

    def test_non_json_transport_response_retries_then_succeeds(self):
        # The same transport-level non-JSON body as in complete_grounded's guard.
        import json as _json

        calls = {"n": 0}

        def _create(**kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _json.JSONDecodeError("Expecting value", "not json", 0)
            return _openai_resp('{"name": "a", "score": 5}')

        fake = FakeOpenAI([])
        fake.chat.completions.create = _create
        result = _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="emit_spec"
        )
        assert result.parsed == Spec(name="a", score=5)
        assert calls["n"] == 2

    def test_non_json_transport_response_raises_llmerror_after_exhaustion(self):
        import json as _json

        def _create(**kwargs):
            raise _json.JSONDecodeError("Expecting value", "not json", 0)

        fake = FakeOpenAI([])
        fake.chat.completions.create = _create
        with pytest.raises(LLMError, match="non-JSON response body"):
            _client(OPENROUTER_SPEC, fake).structured(
                system="s", user_content="u", schema=Spec,
                schema_name="emit_spec",
            )


# ── complete_grounded ─────────────────────────────────────────────────────


class TestGrounded:
    def test_anthropic_search_events_and_text(self):
        msg = _anthropic_msg(
            [
                _text_block("Let me search."),
                _search_use_block("fed rates", "s1"),
                _search_result_block("s1", ["https://a.example", "https://b.example"]),
                _text_block("The final answer."),
            ],
            usage=_anthropic_usage(
                server_tool_use=SimpleNamespace(
                    web_search_requests=1, web_fetch_requests=0
                )
            ),
        )
        fake = FakeAnthropic([msg])
        result = _client(ANTHROPIC_SPEC, fake).complete_grounded(
            system="s", user_content="u", search=SearchOptions(max_uses=7)
        )
        assert result.text == "The final answer."
        assert result.searches == [
            {
                "query": "fed rates",
                "urls": ["https://a.example", "https://b.example"],
                "result_count": 2,
                "error": None,
            }
        ]
        assert [c["url"] for c in result.citations] == [
            "https://a.example", "https://b.example",
        ]
        assert result.usage.web_search_requests == 1
        tools = fake.payloads[0]["tools"]
        assert tools[0]["type"].startswith("web_search_")
        assert tools[0]["max_uses"] == 7
        assert "tool_choice" not in fake.payloads[0]

    def test_anthropic_force_first_sets_tool_choice(self):
        fake = FakeAnthropic([_anthropic_msg([_text_block("t")])])
        _client(ANTHROPIC_SPEC, fake).complete_grounded(
            system="s", user_content="u",
            search=SearchOptions(force_first=True),
        )
        assert fake.payloads[0]["tool_choice"] == {
            "type": "tool", "name": "web_search",
        }

    def test_openrouter_web_tool_and_citations(self):
        annotations = [
            {
                "type": "url_citation",
                "url_citation": {
                    "url": "https://news.example/x",
                    "title": "X happened",
                    "content": "excerpt",
                },
            }
        ]
        fake = FakeOpenAI([
            _openai_resp(
                "grounded answer",
                usage=_openai_usage(cost=0.002, searches=3),
                annotations=annotations,
            )
        ])
        result = _client(OPENROUTER_SPEC, fake).complete_grounded(
            system="s", user_content="u",
            search=SearchOptions(engine="exa", max_results=5),
        )
        assert result.text == "grounded answer"
        assert result.searches == []  # queries not exposed on this transport
        assert result.citations == [
            {"url": "https://news.example/x", "title": "X happened",
             "snippet": "excerpt"}
        ]
        assert result.usage.web_search_requests == 3
        extra_body = fake.kwargs[0]["extra_body"]
        assert extra_body["tools"] == [
            {
                "type": "openrouter:web_search",
                "parameters": {"engine": "exa", "max_results": 5},
            }
        ]

    def test_openrouter_reads_nested_server_tool_use_details(self):
        # The REAL response shape: the search count lives under
        # usage.server_tool_use_details.web_search_requests, not in a flat
        # usage.web_search_requests field. Reading the flat field gives 0,
        # which breaks a consumer's floor on the number of searches.
        fake = FakeOpenAI([
            _openai_resp(
                "grounded answer",
                usage=_openai_usage(nested_searches=5),
            )
        ])
        result = _client(OPENROUTER_SPEC, fake).complete_grounded(
            system="s", user_content="u", search=SearchOptions()
        )
        assert result.usage.web_search_requests == 5

    def test_openrouter_nested_shape_takes_priority_over_flat(self):
        # If a provider somehow reports both, the real (nested) shape wins.
        fake = FakeOpenAI([
            _openai_resp(
                "grounded answer",
                usage=_openai_usage(searches=1, nested_searches=9),
            )
        ])
        result = _client(OPENROUTER_SPEC, fake).complete_grounded(
            system="s", user_content="u", search=SearchOptions()
        )
        assert result.usage.web_search_requests == 9

    def test_openrouter_nested_shape_as_attribute_object_also_works(self):
        # Belt-and-suspenders: if some other OpenAI-compatible provider
        # reports server_tool_use_details as a proper attribute-bearing
        # object rather than a raw dict, that shape is read too.
        fake = FakeOpenAI([
            _openai_resp(
                "grounded answer",
                usage=_openai_usage(nested_searches_obj=7),
            )
        ])
        result = _client(OPENROUTER_SPEC, fake).complete_grounded(
            system="s", user_content="u", search=SearchOptions()
        )
        assert result.usage.web_search_requests == 7

    def test_force_first_on_openrouter_raises(self):
        client = _client(OPENROUTER_SPEC, FakeOpenAI([]))
        with pytest.raises(LLMConfigError, match="force_first"):
            client.complete_grounded(
                system="s", user_content="u",
                search=SearchOptions(force_first=True),
            )

    def test_plain_openai_provider_raises(self):
        client = _client(ModelSpec("openai", "gpt-x"), FakeOpenAI([]))
        with pytest.raises(LLMConfigError, match="complete_grounded"):
            client.complete_grounded(
                system="s", user_content="u", search=SearchOptions()
            )

    def test_reasoning_forwarded_on_openrouter(self):
        # Without the override a reasoning-capable model can spend its whole
        # budget on reasoning and return an empty ``text`` even at a generous
        # max_tokens. Verifies that it reaches the wire.
        fake = FakeOpenAI([_openai_resp("grounded answer")])
        spec = ModelSpec(
            "openrouter", "moonshotai/kimi-k2.6", max_tokens=1024,
            reasoning={"exclude": True},
        )
        _client(spec, fake).complete_grounded(
            system="s", user_content="u", search=SearchOptions()
        )
        assert fake.kwargs[0]["extra_body"]["reasoning"] == {"exclude": True}

    _LEAKED_RESP = _openai_resp(
        "Welcome to Morning Signal. <|tool_calls_section_begin|>"
        "<|tool_call_begin|>functions.openrouter_web_search:4"
        "<|tool_call_argument_begin|>{\"query\": \"x\"}"
        "<|tool_call_end|><|tool_calls_section_end|>"
    )

    def test_openrouter_leaked_control_tokens_raises_after_exhausting_retries(self):
        # Some models emit their own tool-call token dialect straight into
        # ``message.content`` instead of having the declared server-side
        # ``openrouter:web_search`` tool resolved. Queues the leaked response
        # for BOTH attempts of the default ``attempts=2`` retry budget (see
        # test_openrouter_leak_recovers_on_retry for a retry that succeeds,
        # the common case).
        fake = FakeOpenAI([self._LEAKED_RESP, self._LEAKED_RESP])
        with pytest.raises(LLMError, match="control-token"):
            _client(OPENROUTER_SPEC, fake).complete_grounded(
                system="s", user_content="u", search=SearchOptions()
            )
        assert len(fake.kwargs) == 2

    def test_openrouter_unresolved_tool_calls_field_raises_after_exhausting_retries(self):
        bad = _openai_resp(
            None,
            tool_calls=[SimpleNamespace(id="c1", function=SimpleNamespace(
                name="openrouter_web_search", arguments="{}"
            ))],
        )
        fake = FakeOpenAI([bad, bad])
        with pytest.raises(LLMError, match="unresolved tool call"):
            _client(OPENROUTER_SPEC, fake).complete_grounded(
                system="s", user_content="u", search=SearchOptions()
            )
        assert len(fake.kwargs) == 2

    def test_openrouter_finish_reason_tool_calls_raises_after_exhausting_retries(self):
        bad = _openai_resp("", finish_reason="tool_calls")
        fake = FakeOpenAI([bad, bad])
        with pytest.raises(LLMError, match="unresolved tool call"):
            _client(OPENROUTER_SPEC, fake).complete_grounded(
                system="s", user_content="u", search=SearchOptions()
            )
        assert len(fake.kwargs) == 2

    def test_openrouter_leak_recovers_on_retry(self):
        # A bare retry of the SAME call usually resolves the leak, so a single
        # transient leak must NOT escalate to the caller's cross-provider
        # fallback.
        fake = FakeOpenAI([self._LEAKED_RESP, _openai_resp("grounded answer")])
        result = _client(OPENROUTER_SPEC, fake).complete_grounded(
            system="s", user_content="u", search=SearchOptions()
        )
        assert result.text == "grounded answer"
        assert len(fake.kwargs) == 2

    def test_attempts_below_one_raises(self):
        client = _client(OPENROUTER_SPEC, FakeOpenAI([]))
        with pytest.raises(ValueError, match="attempts must be >= 1"):
            client.complete_grounded(
                system="s", user_content="u", search=SearchOptions(),
                attempts=0,
            )

    def test_openrouter_leak_retry_budget_configurable(self):
        # attempts is a caller-tunable knob, not hardcoded.
        fake = FakeOpenAI([self._LEAKED_RESP, self._LEAKED_RESP, self._LEAKED_RESP])
        with pytest.raises(LLMError, match="control-token"):
            _client(OPENROUTER_SPEC, fake).complete_grounded(
                system="s", user_content="u", search=SearchOptions(),
                attempts=3,
            )
        assert len(fake.kwargs) == 3

    def test_openrouter_non_json_transport_response_retries_then_succeeds(self):
        # A malformed/non-JSON body on what the SDK treats as a successful
        # transaction is invisible to the SDK's own max_retries: parsing only
        # fails after the response is already considered final. It must be
        # retried as an ordinary attempt failure, not crash the caller with a
        # raw JSONDecodeError.
        import json as _json

        calls = {"n": 0}

        def _create(**kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _json.JSONDecodeError("Expecting value", "not json", 0)
            return _openai_resp("grounded answer")

        fake = FakeOpenAI([])
        fake.chat.completions.create = _create
        result = _client(OPENROUTER_SPEC, fake).complete_grounded(
            system="s", user_content="u", search=SearchOptions()
        )
        assert result.text == "grounded answer"
        assert calls["n"] == 2

    def test_openrouter_non_json_transport_response_raises_llmerror_after_exhaustion(self):
        import json as _json

        def _create(**kwargs):
            raise _json.JSONDecodeError("Expecting value", "not json", 0)

        fake = FakeOpenAI([])
        fake.chat.completions.create = _create
        with pytest.raises(LLMError, match="non-JSON response body"):
            _client(OPENROUTER_SPEC, fake).complete_grounded(
                system="s", user_content="u", search=SearchOptions()
            )

    def test_openrouter_clean_text_with_finish_reason_stop_still_works(self):
        # Regression guard: adding the finish_reason/tool_calls checks must
        # not break the ordinary happy path once a transport DOES populate
        # finish_reason="stop".
        fake = FakeOpenAI([
            _openai_resp("grounded answer", finish_reason="stop")
        ])
        result = _client(OPENROUTER_SPEC, fake).complete_grounded(
            system="s", user_content="u", search=SearchOptions()
        )
        assert result.text == "grounded answer"

    def test_reasoning_on_anthropic_raises(self):
        spec = ModelSpec(
            "anthropic", "claude-haiku-4-5", max_tokens=1024,
            reasoning={"effort": "low"},
        )
        client = _client(spec, FakeAnthropic([]))
        with pytest.raises(LLMConfigError, match="reasoning"):
            client.complete_grounded(
                system="s", user_content="u", search=SearchOptions()
            )


# ── _extract_json ─────────────────────────────────────────────────────────


class TestExtractJson:
    def test_plain(self):
        assert _extract_json('{"a": 1}') == {"a": 1}

    def test_fenced(self):
        assert _extract_json('```json\n{"a": 1}\n```') == {"a": 1}

    def test_preamble(self):
        assert _extract_json('Sure! Here you go: {"a": 1}') == {"a": 1}

    def test_no_json_raises(self):
        with pytest.raises(ValueError, match="no JSON object"):
            _extract_json("nothing here")


class TestCallsiteIdAndCostEmission:
    """Cost attribution in LLMClient: attribution cannot be omitted, and
    emission cannot take down a call it observes.
    """

    def test_callsite_id_is_required(self):
        """Omitting it is a TypeError, not a default — an optional
        attribution field is one nobody fills."""
        with pytest.raises(TypeError):
            LLMClient(OPENROUTER_SPEC)

    @pytest.mark.parametrize("bad", ["", "   ", None, 123])
    def test_blank_or_non_string_callsite_id_rejected(self, bad):
        with pytest.raises(ValueError, match="non-empty callsite_id"):
            LLMClient(OPENROUTER_SPEC, callsite_id=bad)

    def test_no_sink_means_no_emission_and_no_error(self):
        """Default client emits nothing — public consumers pay nothing."""
        fake = FakeOpenAI([_openai_resp("hi")])
        client = _client(OPENROUTER_SPEC, fake)
        result = client.complete(system="s", user_content="u")
        assert result.text == "hi"
        assert result.cost_emission_error is None

    def test_sink_receives_record_stamped_with_callsite_id(self):
        records = []
        fake = FakeOpenAI([_openai_resp("hi")])
        client = LLMClient(
            OPENROUTER_SPEC,
            callsite_id="director-plan",
            client_factory=lambda _spec, _key: fake,
            cost_sink=records.append,
        )
        result = client.complete(system="s", user_content="u")

        assert len(records) == 1, "exactly one record per completed call"
        rec = records[0]
        assert rec["callsite_id"] == "director-plan"
        # The G6 input set must be present — this is what a cache-hit-rate
        # metric is computed from downstream.
        for field_name in (
            "input_tokens", "output_tokens", "cache_read_tokens",
            "prompt_cache_miss_tokens", "reasoning_tokens", "cost_usd",
        ):
            assert field_name in rec, f"{field_name} missing from cost record"
        assert result.cost_emission_error is None

    def test_sink_failure_does_not_break_the_call(self):
        """Emission runs AFTER the call succeeded. A telemetry fault must
        not become a production outage — but it must stay visible."""
        def _exploding_sink(_record):
            raise RuntimeError("s3 unavailable")

        fake = FakeOpenAI([_openai_resp("hi")])
        client = LLMClient(
            OPENROUTER_SPEC,
            callsite_id="director-plan",
            client_factory=lambda _spec, _key: fake,
            cost_sink=_exploding_sink,
        )
        result = client.complete(system="s", user_content="u")

        assert result.text == "hi", "the caller still gets its answer"
        assert result.cost_emission_error is not None, (
            "a swallowed emission failure must surface on the artifact, "
            "not only in a log line"
        )
        assert "s3 unavailable" in result.cost_emission_error

    def test_structured_calls_emit_too(self):
        """The decorator sits on the method, not on one return path — so
        every public entry point is covered, not just complete()."""
        records = []
        schema = {
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "required": ["a"],
        }
        fake = FakeOpenAI([_openai_resp('{"a": "b"}')])
        client = LLMClient(
            OPENROUTER_SPEC,
            callsite_id="evaljudge-sync",
            client_factory=lambda _spec, _key: fake,
            cost_sink=records.append,
        )
        client.structured(
            system="s", user_content="u",
            schema=schema, schema_name="Probe",
        )
        assert len(records) == 1
        assert records[0]["callsite_id"] == "evaljudge-sync"


# ── null-choices bodies (the 200 that carries the provider's error) ────────


def _null_choices_resp(choices=None, model="moonshotai/kimi-k2.6"):
    """OpenRouter's shape for an upstream provider failure: HTTP 200, no
    ``choices``, an ``error`` object in the body. The SDK builds this without
    complaint, so nothing is raised until something reads ``choices[0]``."""
    return SimpleNamespace(
        choices=choices,
        error={"message": "upstream provider error", "code": 502},
        id="gen-null-choices",
        model=model,
        usage=None,
    )


class TestNullChoices:
    """A null/empty ``choices`` body is a retryable transport failure, not a
    ``TypeError: 'NoneType' object is not subscriptable``.
    """

    @pytest.mark.parametrize("choices", [None, []])
    def test_first_choice_raises_typed_error_naming_the_provider_error(self, choices):
        with pytest.raises(NullChoicesError) as exc_info:
            _first_choice(_null_choices_resp(choices))
        message = str(exc_info.value)
        assert "upstream provider error" in message, (
            "the provider's own error message must reach the log — the "
            "original TypeError discarded it unread"
        )
        assert "gen-null-choices" in message

    @pytest.mark.parametrize("choices", [None, []])
    def test_structured_retries_a_null_choices_body(self, choices, monkeypatch):
        monkeypatch.setattr("krepis.llm._retry_backoff_sleep", lambda _a: None)
        fake = FakeOpenAI([
            _null_choices_resp(choices),
            _openai_resp('{"name": "ok", "score": 7}'),
        ])
        result = _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="Spec",
        )
        assert result.parsed.name == "ok"
        assert len(fake.kwargs) == 2, "the bad body must cost one attempt, not the call"

    def test_structured_gives_up_with_a_diagnosable_llm_error(self, monkeypatch):
        monkeypatch.setattr("krepis.llm._retry_backoff_sleep", lambda _a: None)
        fake = FakeOpenAI([_null_choices_resp(), _null_choices_resp()])
        with pytest.raises(LLMError) as exc_info:
            _client(OPENROUTER_SPEC, fake).structured(
                system="s", user_content="u", schema=Spec, schema_name="Spec",
            )
        assert "upstream provider error" in str(exc_info.value)

    def test_grounded_retries_a_null_choices_body(self, monkeypatch):
        monkeypatch.setattr("krepis.llm._retry_backoff_sleep", lambda _a: None)
        fake = FakeOpenAI([
            _null_choices_resp(),
            _openai_resp("grounded answer", finish_reason="stop"),
        ])
        result = _client(OPENROUTER_SPEC, fake).complete_grounded(
            system="s", user_content="u", search=SearchOptions(),
        )
        assert result.text == "grounded answer"
        assert len(fake.kwargs) == 2

    def test_complete_converts_it_to_llm_error_not_a_bare_exception(self):
        """``complete`` has no retry loop, so there is nothing to classify the
        failure into — the module contract says a failed call raises LLMError."""
        fake = FakeOpenAI([_null_choices_resp()])
        with pytest.raises(LLMError) as exc_info:
            _client(OPENROUTER_SPEC, fake).complete(system="s", user_content="u")
        assert "upstream provider error" in str(exc_info.value)

    def test_a_healthy_response_is_untouched(self):
        fake = FakeOpenAI([_openai_resp('{"name": "fine", "score": 1}')])
        result = _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="Spec",
        )
        assert result.parsed.name == "fine"
        assert len(fake.kwargs) == 1


class TestRetryBackoff:
    """Body-level retries back off: a tight loop is the worst possible cadence
    against a briefly-unhealthy gateway."""

    def test_structured_sleeps_between_attempts_with_growing_bound(self, monkeypatch):
        slept: list[int] = []
        monkeypatch.setattr("krepis.llm._retry_backoff_sleep", slept.append)
        fake = FakeOpenAI([
            _null_choices_resp(),
            _openai_resp('{"name": "ok", "score": 2}'),
        ])
        _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="Spec",
        )
        assert slept == [0], "one failed attempt, one backoff, keyed by attempt index"

    def test_no_backoff_after_the_final_attempt(self, monkeypatch):
        slept: list[int] = []
        monkeypatch.setattr("krepis.llm._retry_backoff_sleep", slept.append)
        fake = FakeOpenAI([_null_choices_resp(), _null_choices_resp()])
        with pytest.raises(LLMError):
            _client(OPENROUTER_SPEC, fake).structured(
                system="s", user_content="u", schema=Spec, schema_name="Spec",
            )
        assert slept == [0], "never sleep after the attempt that gives up"

    def test_delay_is_bounded_and_jittered(self):
        from krepis.llm import _RETRY_DELAY_CAP_S, _retry_backoff_sleep

        seen: list[float] = []
        import krepis.llm as _mod

        real_sleep = _mod._time.sleep
        _mod._time.sleep = seen.append
        try:
            for attempt in range(8):
                _retry_backoff_sleep(attempt)
        finally:
            _mod._time.sleep = real_sleep
        assert all(0.0 <= d <= _RETRY_DELAY_CAP_S for d in seen), seen


# ── budget ownership + empty-content visibility ─────────────────────────────


class TestEffectiveMaxTokens:
    """`max_tokens` is registry-owned. A caller literal wins — say so.

    `structured`/`complete`/`structured_with_search` all resolve the budget as
    "the caller's if given, else the row's". Raising it is ordinary. LOWERING
    it silently reverses the registry, and on a reasoning model that is not a
    smaller answer: `max_tokens` bounds reasoning + content together, so the
    trace consumes the budget and `content` comes back `''`. Raising the ROW then
    changes nothing, because the literal is what the request carries, so the
    wire value has to be logged.
    """

    def test_the_ADDRESSED_registry_entry_survives_onto_the_result(self):
        """`model` is the upstream name the provider reports; `registry_id` is
        the entry we addressed. They are NOT interchangeable: several registry
        entries can share one upstream model string with different reasoning
        settings, and cost has to be attributed to one of them.
        """
        spec = ModelSpec(
            "openrouter", "deepseek-v4-flash", max_tokens=1024,
            reasoning={"effort": "max"}, registry_id="deepseek-v4-flash-max",
        )
        fake = FakeOpenAI([_openai_resp("hi", model="deepseek-v4-flash")])
        result = _client(spec, fake).complete(system="s", user_content="u")
        assert result.model == "deepseek-v4-flash", "the provider's own name"
        assert result.registry_id == "deepseek-v4-flash-max", "the entry addressed"
        assert result.model != result.registry_id, (
            "the whole point is that these differ — a test asserting them equal "
            "would pass on a spec where the distinction does not exist"
        )

    @pytest.mark.parametrize("spec", [ANTHROPIC_SPEC, OPENROUTER_SPEC], ids=lambda s: s.provider)
    @pytest.mark.parametrize("method, asked", [
        ("complete", {}),
        ("structured", {"schema": Spec, "schema_name": "Spec"}),
        ("complete_grounded", {"search": SearchOptions()}),
    ], ids=["complete", "structured", "complete_grounded"])
    def test_every_result_names_its_registry_entry(self, method, asked, spec):
        answer = {"name": "a", "score": 50}
        if spec is ANTHROPIC_SPEC:
            block = _tool_use_block("Spec", answer) if "schema" in asked else _text_block("hi")
            fake = FakeAnthropic([_anthropic_msg([block])])
        else:
            fake = FakeOpenAI([_openai_resp(json.dumps(answer))])
        client = _client(replace(spec, registry_id="the-entry"), fake)
        result = getattr(client, method)(system="s", user_content="u", **asked)
        assert result.registry_id == "the-entry"

    def test_a_hand_built_spec_records_no_registry_entry(self):
        """`None` means 'not resolved from the registry', which is a different
        statement from 'resolved and unknown'."""
        fake = FakeOpenAI([_openai_resp("hi")])
        result = _client(OPENROUTER_SPEC, fake).complete(system="s", user_content="u")
        assert result.registry_id is None

    def test_the_reasoning_share_is_recorded_on_a_SUCCESSFUL_call(self):
        """Until now the draw was observable only when a call came back EMPTY
        (`_budget_exhausted_error`), i.e. once per outage. A budget floor
        cannot be derived from a quantity recorded only on failure — which is
        why all three instances of this class were remediated by a guess.
        """
        fake = FakeOpenAI([_openai_resp("OK", usage=_openai_usage(
            prompt=17, completion=111, reasoning=108))])
        result = _client(OPENROUTER_SPEC, fake).complete(system="s", user_content="u")
        assert result.usage.reasoning_tokens == 108
        assert result.usage.output_tokens == 111, (
            "reasoning is a SUBSET of output tokens, not an addition"
        )

    def test_the_reasoning_share_reads_from_a_raw_dict_too(self):
        """`getattr` on a dict silently returns the default, so it would read
        0."""
        fake = FakeOpenAI([_openai_resp("OK", usage=_openai_usage(
            prompt=17, completion=111, reasoning={"reasoning_tokens": 108}))])
        result = _client(OPENROUTER_SPEC, fake).complete(system="s", user_content="u")
        assert result.usage.reasoning_tokens == 108

    def test_the_cached_tokens_read_from_a_raw_dict_too(self):
        """`getattr` on a dict silently returns the default, so it would read
        0 and price cached tokens as new ones."""
        usage = _openai_usage()
        usage.prompt_tokens_details = {"cached_tokens": 40}
        fake = FakeOpenAI([_openai_resp("OK", usage=usage)])
        result = _client(OPENROUTER_SPEC, fake).complete(system="s", user_content="u")
        assert result.usage.input_tokens == 100
        assert result.usage.cache_read_tokens == 40

    def test_a_non_reasoning_response_records_zero_not_an_error(self):
        fake = FakeOpenAI([_openai_resp("OK")])
        result = _client(OPENROUTER_SPEC, fake).complete(system="s", user_content="u")
        assert result.usage.reasoning_tokens == 0

    def test_none_uses_the_registry_budget(self):
        fake = FakeOpenAI([_openai_resp('{"name": "a", "score": 1}')])
        _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="Spec",
        )
        assert fake.kwargs[0]["max_tokens"] == 1024

    def test_a_lower_caller_value_reaches_the_wire_and_warns(self, caplog):
        fake = FakeOpenAI([_openai_resp('{"name": "a", "score": 1}')])
        with caplog.at_level(logging.WARNING, logger="krepis.llm"):
            _client(OPENROUTER_SPEC, fake).structured(
                system="s", user_content="u", schema=Spec, schema_name="Spec",
                max_tokens=8,
            )
        assert fake.kwargs[0]["max_tokens"] == 8, (
            "the caller's value is what the request carries — the library "
            "does not overrule it, it only refuses to hide it"
        )
        warned = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warned, "a caller shrinking the registry budget logged nothing"
        assert "1024" in warned[0].getMessage(), (
            "the warning must name the registry value being overridden, or an "
            "operator cannot tell a registry change is inert"
        )

    def test_a_higher_caller_value_does_not_warn(self, caplog):
        fake = FakeOpenAI([_openai_resp('{"name": "a", "score": 1}')])
        with caplog.at_level(logging.WARNING, logger="krepis.llm"):
            _client(OPENROUTER_SPEC, fake).structured(
                system="s", user_content="u", schema=Spec, schema_name="Spec",
                max_tokens=4096,
            )
        assert fake.kwargs[0]["max_tokens"] == 4096
        assert not [r for r in caplog.records if r.levelno == logging.WARNING]

    def test_complete_resolves_the_budget_the_same_way(self, caplog):
        fake = FakeOpenAI([_openai_resp("hello")])
        with caplog.at_level(logging.WARNING, logger="krepis.llm"):
            _client(OPENROUTER_SPEC, fake).complete(
                system="s", user_content="u", max_tokens=8,
            )
        assert fake.kwargs[0]["max_tokens"] == 8
        assert [r for r in caplog.records if r.levelno == logging.WARNING], (
            "the override is invisible on `complete` too — every budget site "
            "goes through the same resolver, or the guard covers some of them"
        )


class TestEmptyContentIsVisible:
    """An empty `message.content` on a 200 must not pass silently.

    The caller-facing symptom actively misdirects: a structured caller reports
    `no JSON object found in response: ''`, which reads as a model that
    answered in prose. Three diagnostic cycles were spent on that reading
    while the response was 30 KB of reasoning trace.
    """

    def _empty_reasoning_resp(self):
        usage = _openai_usage()
        usage.completion_tokens_details = SimpleNamespace(reasoning_tokens=7998)
        resp = _openai_resp("", usage=usage, finish_reason="stop")
        resp.choices[0].message.reasoning_content = "x" * 30000
        return resp

    def test_empty_content_logs_the_reasoning_budget(self, caplog):
        """WARNING, not ERROR, on the structured path — the caller raises with
        the same diagnostics, so an ERROR here is a second report of one event
        (see `_choice_text`). The DIAGNOSTICS are what this test is about and
        they are unchanged; only the level moved."""
        fake = FakeOpenAI([self._empty_reasoning_resp()] * 2)
        with caplog.at_level(logging.WARNING, logger="krepis.llm"):
            with pytest.raises(LLMError):
                _client(OPENROUTER_SPEC, fake).structured(
                    system="s", user_content="u", schema=Spec,
                    schema_name="Spec",
                )
        warnings = [r.getMessage() for r in caplog.records
                    if r.levelno == logging.WARNING]
        assert warnings, "an empty content produced no diagnostic line"
        msg = warnings[0]
        assert "reasoning_tokens=7998" in msg, (
            "without the reasoning-token count, an exhausted budget and a lost "
            "response body are the same log line"
        )
        assert "finish_reason='stop'" in msg
        assert "reasoning_content" in msg, (
            "the populated sibling fields are what say WHERE the output went"
        )

    def test_provider_extra_fields_are_named(self, caplog):
        """The most diagnostic field lives in pydantic's extras, not `vars()`.

        `vars(message)` can report only `['role']` on a message that carries a
        long `reasoning_content`.
        """
        from krepis.llm import _empty_content_diagnostics

        class _Msg:
            def __init__(self):
                self.role = "assistant"
                self.content = ""

            model_extra = {"reasoning_content": "x" * 100, "refusal": None}

        choice = SimpleNamespace(message=_Msg(), finish_reason="length")
        out = _empty_content_diagnostics(
            SimpleNamespace(choices=[choice]), choice
        )
        assert "reasoning_content" in out
        assert "refusal" not in out, "empty fields are noise, not signal"

    def test_non_empty_content_logs_nothing(self, caplog):
        fake = FakeOpenAI([_openai_resp('{"name": "a", "score": 1}')])
        with caplog.at_level(logging.WARNING, logger="krepis.llm"):
            _client(OPENROUTER_SPEC, fake).structured(
                system="s", user_content="u", schema=Spec, schema_name="Spec",
            )
        assert not [r for r in caplog.records
                    if r.levelno >= logging.WARNING]

    def test_whitespace_only_content_counts_as_empty(self, caplog):
        fake = FakeOpenAI([_openai_resp("   \n  ")] * 2)
        with caplog.at_level(logging.WARNING, logger="krepis.llm"):
            with pytest.raises(LLMError):
                _client(OPENROUTER_SPEC, fake).structured(
                    system="s", user_content="u", schema=Spec,
                    schema_name="Spec",
                )
        assert [r for r in caplog.records if r.levelno == logging.WARNING]

    def test_structured_path_does_not_double_report_at_ERROR(self, caplog):
        """One failed call must produce ONE alert-level record.

        Alert handlers attach at ERROR (`krepis.logging.setup_logging`), so an
        ERROR here plus the caller's own report of the raised exception is two
        dispatches for one event.
        """
        fake = FakeOpenAI([self._empty_reasoning_resp()] * 2)
        with caplog.at_level(logging.DEBUG, logger="krepis.llm"):
            with pytest.raises(LLMError):
                _client(OPENROUTER_SPEC, fake).structured(
                    system="s", user_content="u", schema=Spec,
                    schema_name="Spec",
                )
        empties = [r for r in caplog.records
                   if "EMPTY message.content" in r.getMessage()]
        assert empties, "the diagnostic must still be emitted"
        assert not [r for r in empties if r.levelno >= logging.ERROR], (
            "the structured path raises with these same diagnostics — logging "
            "them at ERROR too is a duplicate alert, not extra coverage"
        )

    def test_plain_completion_still_logs_at_ERROR(self, caplog):
        """The default stays ERROR and this is why: `complete()` RETURNS the
        empty string and nothing raises, so this line is the only signal that
        anything happened."""
        fake = FakeOpenAI([_openai_resp("")])
        with caplog.at_level(logging.DEBUG, logger="krepis.llm"):
            result = _client(OPENROUTER_SPEC, fake).complete(
                system="s", user_content="u",
            )
        assert result.text == ""
        assert [r for r in caplog.records
                if "EMPTY message.content" in r.getMessage()
                and r.levelno == logging.ERROR]

    @staticmethod
    def _tool_call():
        return SimpleNamespace(
            id="call_1",
            type="function",
            function=SimpleNamespace(name="lookup", arguments='{"q": "x"}'),
        )

    @pytest.mark.parametrize("content", [None, ""])
    def test_tool_call_response_is_not_logged_at_ERROR(self, caplog, content):
        """Empty content beside populated tool_calls is the normal tool-use
        shape; the payload is in tool_calls, so no ERROR."""
        fake = FakeOpenAI([_openai_resp(
            content, finish_reason="tool_calls", tool_calls=[self._tool_call()],
        )])
        with caplog.at_level(logging.DEBUG, logger="krepis.llm"):
            result = _client(OPENROUTER_SPEC, fake).complete(
                system="s", user_content="u",
                extra={"tools": [{"type": "function"}]},
            )
        assert result.text == ""
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING], (
            "a tool-call turn is not an empty response and must not reach "
            "alert-level logging"
        )

    def test_tool_calls_with_a_stop_finish_are_still_a_tool_call(self, caplog):
        """The discriminator is the populated field, not the finish label:
        some routes report `stop` on a tool-use turn."""
        fake = FakeOpenAI([_openai_resp(
            "", finish_reason="stop", tool_calls=[self._tool_call()],
        )])
        with caplog.at_level(logging.DEBUG, logger="krepis.llm"):
            _client(OPENROUTER_SPEC, fake).complete(system="s", user_content="u")
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    @pytest.mark.parametrize(
        "finish_reason,tool_calls",
        [
            ("stop", None),
            ("length", None),
            # A tool_calls finish that carries no tool call is a genuinely
            # empty response with a tool-use label — still ERROR.
            ("tool_calls", None),
            ("tool_calls", []),
        ],
    )
    def test_genuinely_empty_response_still_logs_at_ERROR(
        self, caplog, finish_reason, tool_calls,
    ):
        fake = FakeOpenAI([_openai_resp(
            "", finish_reason=finish_reason, tool_calls=tool_calls,
        )])
        with caplog.at_level(logging.DEBUG, logger="krepis.llm"):
            _client(OPENROUTER_SPEC, fake).complete(system="s", user_content="u")
        assert [r for r in caplog.records
                if "EMPTY message.content" in r.getMessage()
                and r.levelno == logging.ERROR]

    def test_diagnostics_never_mask_the_fault(self):
        """A response the diagnostic cannot introspect must still return ''."""
        from krepis.llm import _choice_text

        class _Hostile:
            @property
            def message(self):
                return SimpleNamespace(content="")

            def __getattr__(self, name):
                raise RuntimeError("this response resists introspection")

        resp = SimpleNamespace(choices=[_Hostile()])
        assert _choice_text(resp) == ""


class TestBudgetExhaustedIsNotRetried:
    """An exhausted budget is a certainty about every attempt at the SAME ceiling.

    `no JSON object found in response: ''` says *the model returned something
    unparseable*, a prompt or model problem. The actual fault is *max_tokens
    was too small for this ask*, a one-line registry change, so the error has to
    name it. Retrying at the same ceiling bills a second full generation that is
    guaranteed to fail.
    """

    def _length_capped_empty(self):
        usage = _openai_usage()
        usage.completion_tokens_details = SimpleNamespace(reasoning_tokens=7993)
        return _openai_resp("", usage=usage, finish_reason="length")

    def test_it_never_re_issues_at_the_same_ceiling(self):
        """The corrective-retry loop is not entered — only the escalation is.

        ``attempts`` defaults to 2, so without the guard the exhausted call
        would be re-issued at the IDENTICAL ceiling: a second ~100s billed
        generation guaranteed to fail before the first returned. The one
        re-issue that does happen carries a different, larger budget.
        """
        fake = FakeOpenAI([self._length_capped_empty()] * 4)
        client = _client(OPENROUTER_SPEC, fake)
        with pytest.raises(BudgetExhaustedError) as exc:
            client.structured(
                system="s", user_content="u", schema=Spec, schema_name="Spec",
            )
        budgets = [k["max_tokens"] for k in fake.kwargs]
        assert budgets == [1024, 2048], (
            "exactly one re-issue, and at a RAISED ceiling — never a repeat "
            "of the ask that was already proven unfundable"
        )
        msg = str(exc.value)
        assert "max_tokens=2048" in msg, (
            "the error names the budget that was ACTUALLY too small — the "
            "escalated one, not the ceiling the caller declared"
        )
        assert "reasoning_tokens=7993" in msg
        assert "no JSON object" not in msg, (
            "the old message points at the prompt; this fault is the budget"
        )

    def test_it_is_an_llm_error_so_callers_still_catch_it(self):
        fake = FakeOpenAI([self._length_capped_empty()] * 2)
        with pytest.raises(LLMError):
            _client(OPENROUTER_SPEC, fake).structured(
                system="s", user_content="u", schema=Spec, schema_name="Spec",
            )

    def test_it_carries_the_usage_of_the_billed_attempt(self):
        fake = FakeOpenAI([self._length_capped_empty()] * 2)
        with pytest.raises(BudgetExhaustedError) as exc:
            _client(OPENROUTER_SPEC, fake).structured(
                system="s", user_content="u", schema=Spec, schema_name="Spec",
            )
        assert exc.value.usage is not None
        assert exc.value.usage.output_tokens > 0, (
            "the attempt was billed — a failed call still has spend to record"
        )

    def test_empty_with_finish_reason_stop_keeps_the_retry(self):
        """A DIFFERENT fault: a model that answered with nothing.

        A retry can fix that one, so it must keep the corrective-retry path.
        """
        fake = FakeOpenAI([
            _openai_resp("", finish_reason="stop"),
            _openai_resp('{"name": "a", "score": 1}', finish_reason="stop"),
        ])
        result = _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="Spec",
        )
        assert result.parsed.name == "a"
        assert len(fake.kwargs) == 2

    def test_length_capped_WITH_content_is_ordinary_truncation(self):
        """Truncation the caller may still parse — not this fault."""
        fake = FakeOpenAI([
            _openai_resp('{"name": "a", "score": 1}', finish_reason="length"),
        ])
        result = _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="Spec",
        )
        assert result.parsed.score == 1

    def test_anthropic_max_tokens_before_the_tool_block(self):
        msg = _anthropic_msg([_text_block("thinking...")])
        msg.stop_reason = "max_tokens"
        fake = FakeAnthropic([msg, msg, msg, msg])
        with pytest.raises(BudgetExhaustedError) as exc:
            _client(ANTHROPIC_SPEC, fake).structured(
                system="s", user_content="u", schema=Spec, schema_name="Spec",
            )
        assert "stop_reason='max_tokens'" in str(exc.value)
        assert [p["max_tokens"] for p in fake.payloads] == [1024, 2048], (
            "the escalation is a transport-independent property of "
            "structured(), not an openai-path detail"
        )



class TestExhaustedBudgetEscalatesOnce:
    """A ceiling that proves too small is raised and re-issued — once.

    A perfect ceiling cannot be measured: ``reasoning_tokens`` on a SUCCESSFUL
    call is censored at the ceiling, so the draws that would set the tail are
    exactly the ones truncation removes from the sample. These tests pin the
    escalation, its bound, and its visibility.
    """

    def _exhausted(self):
        usage = _openai_usage()
        usage.completion_tokens_details = SimpleNamespace(reasoning_tokens=1024)
        return _openai_resp("", usage=usage, finish_reason="length")

    def test_the_escalated_re_issue_succeeds_and_is_returned(self):
        fake = FakeOpenAI([
            self._exhausted(),
            _openai_resp('{"name": "a", "score": 1}'),
        ])
        result = _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="Spec",
        )
        assert result.parsed.name == "a"
        assert [k["max_tokens"] for k in fake.kwargs] == [1024, 2048]

    def test_the_escalation_is_counted_on_the_usage(self):
        """An escalation nobody can count is indistinguishable from health."""
        fake = FakeOpenAI([
            self._exhausted(),
            _openai_resp('{"name": "a", "score": 1}'),
        ])
        result = _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="Spec",
        )
        assert result.usage.budget_escalations == 1

    def test_a_healthy_call_counts_zero(self):
        fake = FakeOpenAI([_openai_resp('{"name": "a", "score": 1}')])
        result = _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="Spec",
        )
        assert result.usage.budget_escalations == 0

    def test_the_exhausted_attempts_spend_is_absorbed_not_lost(self):
        """``_emit_cost_record`` runs off the RETURNED result only.

        Without absorption the tokens burned by the exhausted attempt are
        absent from the cost record entirely and every budget guard reading it
        sits low by that much.
        """
        fake = FakeOpenAI([
            self._exhausted(),
            _openai_resp('{"name": "a", "score": 1}'),
        ])
        result = _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="Spec",
        )
        # two billed attempts at 50 completion tokens each
        assert result.usage.output_tokens == 100
        assert result.usage.reasoning_tokens == 1024, (
            "the exhausted attempt's reasoning draw is the whole diagnosis — "
            "it must survive into the record"
        )

    def test_the_escalation_does_not_spend_the_callers_retry_budget(self):
        """``attempts`` bounds corrective retries against the SAME request."""
        fake = FakeOpenAI([
            self._exhausted(),
            _openai_resp("not json"),
            _openai_resp('{"name": "a", "score": 1}'),
        ])
        result = _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="Spec",
            attempts=2,
        )
        assert result.parsed.name == "a"
        assert [k["max_tokens"] for k in fake.kwargs] == [1024, 2048, 2048]

    def test_it_escalates_at_most_once(self):
        fake = FakeOpenAI([self._exhausted()] * 6)
        with pytest.raises(BudgetExhaustedError):
            _client(OPENROUTER_SPEC, fake).structured(
                system="s", user_content="u", schema=Spec, schema_name="Spec",
            )
        assert [k["max_tokens"] for k in fake.kwargs] == [1024, 2048], (
            "a second exhaustion at double the budget is a pathological ask; "
            "paging on it is correct, escalating forever is not"
        )

    def test_a_factor_of_one_disables_it(self):
        fake = FakeOpenAI([self._exhausted()])
        client = LLMClient(
            OPENROUTER_SPEC, callsite_id="krepis-test",
            client_factory=lambda _s, _k: fake,
            budget_escalation_factor=1.0,
        )
        with pytest.raises(BudgetExhaustedError):
            client.structured(
                system="s", user_content="u", schema=Spec, schema_name="Spec",
            )
        assert len(fake.kwargs) == 1

    def test_a_shrinking_factor_is_refused_at_construction(self):
        with pytest.raises(ValueError, match="budget_escalation_factor"):
            LLMClient(
                OPENROUTER_SPEC, callsite_id="krepis-test",
                client_factory=lambda _s, _k: FakeOpenAI([]),
                budget_escalation_factor=0.5,
            )

    def test_a_caller_max_tokens_is_what_escalates(self):
        """The escalation is off the budget on the WIRE, not the registry row."""
        fake = FakeOpenAI([
            self._exhausted(),
            _openai_resp('{"name": "a", "score": 1}'),
        ])
        _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="Spec",
            max_tokens=4000,
        )
        assert [k["max_tokens"] for k in fake.kwargs] == [4000, 8000]

    def test_a_non_budget_failure_on_the_escalated_call_keeps_both_spends(self):
        fake = FakeOpenAI([
            self._exhausted(),
            _openai_resp("not json"),
            _openai_resp("still not json"),
        ])
        with pytest.raises(LLMError) as exc:
            _client(OPENROUTER_SPEC, fake).structured(
                system="s", user_content="u", schema=Spec, schema_name="Spec",
            )
        assert exc.value.usage is not None
        assert exc.value.usage.output_tokens == 150, (
            "three billed attempts — the exhausted one included"
        )



class TestAttemptsAndPerAttemptReasoningAreRecorded:
    """A per-call SUM cannot answer what a per-attempt ceiling asks.

    Every counter on `LLMUsage` is a sum over attempts, and one cost record is
    emitted per LOGICAL call. Without an attempt count, a 4-attempt row and a
    1-attempt row are indistinguishable. `max_tokens` bounds ONE attempt, so the
    MAX is the figure a ceiling must clear; the SUM is what was billed.
    """

    def _resp(self, content, reasoning):
        usage = _openai_usage(reasoning=reasoning)
        return _openai_resp(content, usage=usage)

    def test_a_clean_call_counts_one_attempt(self):
        fake = FakeOpenAI([self._resp('{"name": "a", "score": 1}', 400)])
        result = _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="Spec",
        )
        assert result.usage.attempts == 1
        assert result.usage.reasoning_tokens == 400
        assert result.usage.reasoning_tokens_max_attempt == 400

    def test_the_sum_and_the_max_diverge_across_a_corrective_retry(self):
        fake = FakeOpenAI([
            self._resp("not json", 900),
            self._resp('{"name": "a", "score": 1}', 300),
        ])
        result = _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="Spec",
        )
        assert result.usage.attempts == 2
        assert result.usage.reasoning_tokens == 1200, "the SUM is what was billed"
        assert result.usage.reasoning_tokens_max_attempt == 900, (
            "the MAX is what a max_tokens ceiling actually had to clear — no "
            "single attempt drew 1200"
        )

    def test_an_escalation_takes_the_MAX_across_both_budgets(self):
        """The absorbed exhausted attempt must not be summed into the max.

        Adding it would report a per-attempt draw no attempt made, which is
        exactly the confusion this field exists to end.
        """
        exhausted_usage = _openai_usage(reasoning=1024)
        exhausted_usage.completion_tokens_details = SimpleNamespace(reasoning_tokens=1024)
        fake = FakeOpenAI([
            _openai_resp("", usage=exhausted_usage, finish_reason="length"),
            self._resp('{"name": "a", "score": 1}', 700),
        ])
        result = _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="Spec",
        )
        assert result.usage.attempts == 2
        assert result.usage.budget_escalations == 1
        assert result.usage.reasoning_tokens == 1724, "billed across both"
        assert result.usage.reasoning_tokens_max_attempt == 1024, (
            "a MAX, never a sum, across the escalation boundary too"
        )

    def test_a_response_carrying_no_usage_still_counts_as_an_attempt(self):
        """It was a call on the wire; the record must not lose it."""
        usage = LLMUsage()
        LLMClient._usage_from_openai(SimpleNamespace(usage=None), into=usage)
        assert usage.attempts == 1
        assert usage.reasoning_tokens_max_attempt == 0

    def test_the_anthropic_transport_counts_the_same_way(self):
        fake = FakeAnthropic([
            _anthropic_msg([_tool_use_block("Spec", {"name": "a", "score": 1})]),
        ])
        result = _client(ANTHROPIC_SPEC, fake).structured(
            system="s", user_content="u", schema=Spec, schema_name="Spec",
        )
        assert result.usage.attempts == 1


# ── Router-edge credential resolution at CALL time ──────────────────────────


class TestRouterEdgeCredentialAtCallTime:
    """The edge credential resolves on the full chain, not the environment.

    ``resolve_group_spec`` names a per-consumer credential and the supported
    home for its value is SSM, precisely so the secret never enters an
    environment, a Lambda config, a CloudWatch log, or an SSM command string.
    Route admission and the call itself must both use that chain; otherwise a
    consumer is ADMITTED to the route and then fails the call. The class-level
    test below exercises that SEAM rather than either side of it.
    """

    ROUTER_SPEC = ModelSpec(
        provider="litellm_proxy",
        model="med",
        base_url="https://router.example.invalid:8443",
        api_key_env="ROUTER_CONSUMER_THINKTANK",
    )

    def test_credential_only_in_ssm_resolves(self, monkeypatch):
        """The live failure, reproduced: nothing in the environment, value in SSM."""
        monkeypatch.delenv("ROUTER_CONSUMER_THINKTANK", raising=False)
        monkeypatch.setattr(
            "krepis.router._litellm_master_key_from_ssm",
            lambda name="LITELLM_MASTER_KEY": (
                "sk-from-ssm" if name == "ROUTER_CONSUMER_THINKTANK" else None
            ),
        )
        client = LLMClient(spec=self.ROUTER_SPEC, callsite_id="t")
        assert client._resolve_api_key() == "sk-from-ssm"

    def test_ssm_lookup_uses_this_consumers_name_not_the_shared_key(self, monkeypatch):
        """The edge identifies a consumer BY its credential value, so resolving
        the shared name would collapse this consumer into the director."""
        seen = []
        monkeypatch.delenv("ROUTER_CONSUMER_THINKTANK", raising=False)
        monkeypatch.setattr(
            "krepis.router._litellm_master_key_from_ssm",
            lambda name="LITELLM_MASTER_KEY": seen.append(name) or "sk",
        )
        LLMClient(spec=self.ROUTER_SPEC, callsite_id="t")._resolve_api_key()
        assert seen == ["ROUTER_CONSUMER_THINKTANK"]
        assert "LITELLM_MASTER_KEY" not in seen

    def test_environment_still_wins_when_set(self, monkeypatch):
        monkeypatch.setenv("ROUTER_CONSUMER_THINKTANK", "sk-from-env")
        monkeypatch.setattr(
            "krepis.router._litellm_master_key_from_ssm",
            lambda name="LITELLM_MASTER_KEY": "sk-from-ssm",
        )
        client = LLMClient(spec=self.ROUTER_SPEC, callsite_id="t")
        assert client._resolve_api_key() == "sk-from-env"

    def test_unresolvable_edge_credential_names_the_ssm_parameter(self, monkeypatch):
        """Naming only the env var sends an operator to the wrong place on the
        one path whose supported source is SSM."""
        monkeypatch.delenv("ROUTER_CONSUMER_THINKTANK", raising=False)
        with pytest.raises(LLMConfigError) as exc:
            LLMClient(spec=self.ROUTER_SPEC, callsite_id="t")._resolve_api_key()
        message = str(exc.value)
        # All three sources, so the message matches the chain that was walked.
        # Naming the environment variable ALONE would point at the one source
        # a correctly-configured consumer deliberately does not use.
        assert "/alpha-engine/ROUTER_CONSUMER_THINKTANK" in message
        assert "environment variable" in message
        assert "api_key=" in message

    def test_non_router_providers_stay_environment_only(self, monkeypatch):
        """Every other provider authenticates from a key that is deliberately in
        the environment. This change must not quietly give them an SSM read."""
        called = []
        monkeypatch.setattr(
            "krepis.router._litellm_master_key_from_ssm",
            lambda name="LITELLM_MASTER_KEY": called.append(name) or "sk",
        )
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        spec = ModelSpec(provider="openrouter", model="m")
        with pytest.raises(LLMConfigError) as exc:
            LLMClient(spec=spec, callsite_id="t")._resolve_api_key()
        assert called == []
        assert "OPENROUTER_API_KEY environment variable" in str(exc.value)

    def test_explicit_api_key_still_short_circuits(self, monkeypatch):
        monkeypatch.delenv("ROUTER_CONSUMER_THINKTANK", raising=False)
        client = LLMClient(
            spec=self.ROUTER_SPEC, callsite_id="t", api_key="sk-explicit"
        )
        assert client._resolve_api_key() == "sk-explicit"

    def test_the_two_halves_agree_on_the_credential_name(self, monkeypatch):
        """THE SEAM. Route admission and the call must look up the same name.

        Each half can pass its own tests while they disagree about the
        credential, so this walks the whole path: the name the admission check
        resolves is the name the client authenticates with.
        """
        import krepis.router as _router

        monkeypatch.setenv(
            _router.ROUTER_CREDENTIAL_SECRET_ENV, "ROUTER_CONSUMER_THINKTANK"
        )
        monkeypatch.delenv("ROUTER_CONSUMER_THINKTANK", raising=False)
        seen = []
        monkeypatch.setattr(
            "krepis.router._litellm_master_key_from_ssm",
            lambda name="LITELLM_MASTER_KEY": seen.append(name) or "sk-shared",
        )

        admission = _router._resolve_litellm_master_key()
        spec = ModelSpec(
            provider=_router.ROUTER_EDGE_PROVIDER,
            model="med",
            base_url="https://router.example.invalid:8443",
            api_key_env=_router.router_credential_secret_name(),
        )
        call = LLMClient(spec=spec, callsite_id="t")._resolve_api_key()

        assert admission == call == "sk-shared"
        assert seen == ["ROUTER_CONSUMER_THINKTANK", "ROUTER_CONSUMER_THINKTANK"]


class TestEgressPlaceholderCredentialFallback:
    """A direct egress_proxy spec (``resolve_group_spec`` falling through past
    the router edge onto e.g. a ``deepseek``/``xai`` entry) authenticates with
    a literal placeholder: the local proxy holds the real upstream key and
    ignores whatever this client sends.

    ``EGRESS_PROXY_PLACEHOLDER`` is exported into the PROXY process's own
    environment, not into every consumer's, so a consumer must not be blocked by
    its absence.
    """

    def test_unset_placeholder_env_falls_back_to_the_literal_default(self, monkeypatch):
        from krepis import model_registry as _mr

        monkeypatch.delenv(_mr.EGRESS_PLACEHOLDER_ENV, raising=False)
        fake = FakeOpenAI([_openai_resp("hey")])
        spec = ModelSpec(
            provider="deepseek",
            model="deepseek-v4-flash",
            base_url="http://127.0.0.1:8990",
            api_key_env=_mr.EGRESS_PLACEHOLDER_ENV,
        )
        client = _client(spec, fake)
        assert client._resolve_api_key() == _mr.EGRESS_PLACEHOLDER_DEFAULT

    def test_set_placeholder_env_wins_over_the_default(self, monkeypatch):
        from krepis import model_registry as _mr

        monkeypatch.setenv(_mr.EGRESS_PLACEHOLDER_ENV, "sk-from-proxy-env")
        spec = ModelSpec(
            provider="deepseek",
            model="deepseek-v4-flash",
            base_url="http://127.0.0.1:8990",
            api_key_env=_mr.EGRESS_PLACEHOLDER_ENV,
        )
        client = LLMClient(spec=spec, callsite_id="t")
        assert client._resolve_api_key() == "sk-from-proxy-env"

    def test_other_providers_get_no_default_and_still_raise(self, monkeypatch):
        """The fallback is scoped to the named placeholder env var only — it
        must not quietly paper over a genuinely missing provider key."""
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        spec = ModelSpec(provider="openrouter", model="m")
        with pytest.raises(LLMConfigError, match="OPENROUTER_API_KEY"):
            LLMClient(spec=spec, callsite_id="t")._resolve_api_key()


# ── Group alias must never masquerade as a served model ─────────────────────


class TestGroupServedModelNeverAliasesToTheGroupName:
    """A group-addressed spec's ``model`` is a synthetic name ("low" / "med"
    / "high" / "ultra") that is never itself a billable model and carries no
    price card. When the router response's ``model`` field comes back empty
    or equal to the alias, the client must raise rather than report the
    alias as the served model.
    """

    ROUTER_SPEC = ModelSpec(
        provider=ROUTER_EDGE_PROVIDER,
        model="low",
        base_url="https://router.example.invalid:8443",
        api_key_env="ROUTER_CONSUMER_THINKTANK",
    )

    @staticmethod
    def _router_client(fake):
        # The router edge resolves its credential on the full SSM chain; an
        # explicit api_key short-circuits that so these tests exercise
        # served-model resolution, not credential resolution.
        return LLMClient(
            TestGroupServedModelNeverAliasesToTheGroupName.ROUTER_SPEC,
            callsite_id="krepis-test",
            client_factory=lambda _spec, _key: fake,
            api_key="sk-router-test",
        )

    def test_structured_raises_when_response_model_is_the_alias(self):
        fake = FakeOpenAI([_openai_resp('{"anything": 1}', model="low")])
        with pytest.raises(LLMConfigError, match="group='low'"):
            self._router_client(fake).structured(
                system="s", user_content="u",
                schema={"type": "object"}, schema_name="blob",
            )
        # Not retried: an alias echo is a data-integrity problem, not a
        # transient validation failure a corrective retry could fix.
        assert len(fake.kwargs) == 1

    def test_structured_raises_when_response_model_is_empty(self):
        fake = FakeOpenAI([_openai_resp('{"anything": 1}', model="")])
        with pytest.raises(LLMConfigError, match="did not report a served model"):
            self._router_client(fake).structured(
                system="s", user_content="u",
                schema={"type": "object"}, schema_name="blob",
            )

    def test_structured_accepts_a_real_served_model(self):
        fake = FakeOpenAI([
            _openai_resp('{"anything": 1}', model="deepseek/deepseek-v4-flash")
        ])
        result = self._router_client(fake).structured(
            system="s", user_content="u",
            schema={"type": "object"}, schema_name="blob",
        )
        assert result.model == "deepseek/deepseek-v4-flash"

    def test_complete_raises_when_response_model_is_the_alias(self):
        fake = FakeOpenAI([_openai_resp("hello", model="low")])
        with pytest.raises(LLMConfigError, match="group='low'"):
            self._router_client(fake).complete(system="s", user_content="u")

    def test_complete_accepts_a_real_served_model(self):
        fake = FakeOpenAI([_openai_resp("hello", model="deepseek/deepseek-v4-flash")])
        result = self._router_client(fake).complete(
            system="s", user_content="u"
        )
        assert result.model == "deepseek/deepseek-v4-flash"

    def test_non_router_provider_is_unaffected_by_alias_matching_model(self):
        """A pinned (non-group-addressed) spec legitimately requests and
        receives the SAME model name back — that must never raise. The
        strict check is scoped to ``ROUTER_EDGE_PROVIDER`` only."""
        fake = FakeOpenAI([
            _openai_resp('{"anything": 1}', model="moonshotai/kimi-k2.6")
        ])
        result = _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u",
            schema={"type": "object"}, schema_name="blob",
        )
        assert result.model == "moonshotai/kimi-k2.6"

    # ── qualified {group}-{mid} deployment names (0.39.0 derivation) ──

    _STRIP_REGISTRY = """
model_groups:
  low:
    - deepseek-v4-flash
    - gpt-oss-120b

models:
  - id: deepseek-v4-flash
    provider: deepseek
    route: egress_proxy
    api_base: http://127.0.0.1:8972/v1
    model: deepseek-v4-flash
    status: active
  - id: gpt-oss-120b
    provider: openrouter
    route: openrouter
    model: openai/gpt-oss-120b
    status: active
"""

    @pytest.fixture
    def strip_registry(self, tmp_path, monkeypatch):
        reg = tmp_path / "LLM_MODEL_REGISTRY.yaml"
        reg.write_text(self._STRIP_REGISTRY)
        monkeypatch.setenv("LLM_MODEL_REGISTRY_PATH", str(reg))

    def test_qualified_primary_name_passes_the_guard_and_resolves(
        self, strip_registry
    ):
        """A wire response whose ``model`` is the qualified primary
        deployment name ``{group}-{mid}`` must pass the guard and
        come back as the registry entry's upstream model, the identifier
        the price cards are keyed on."""
        fake = FakeOpenAI([_openai_resp("hello", model="low-deepseek-v4-flash")])
        result = self._router_client(fake).complete(system="s", user_content="u")
        assert result.model == "deepseek-v4-flash"

    def test_qualified_fallback_name_resolves_to_its_route_correct_slug(
        self, strip_registry
    ):
        fake = FakeOpenAI([
            _openai_resp('{"anything": 1}', model="low-gpt-oss-120b")
        ])
        result = self._router_client(fake).structured(
            system="s", user_content="u",
            schema={"type": "object"}, schema_name="blob",
        )
        assert result.model == "openai/gpt-oss-120b"

    # ── deployment-ADDRESSED calls (the wire shape since router.py emits
    # deployment_id = _qualified_primary on the litellm_proxy route) ──

    _DEPLOYMENT_SPEC = ModelSpec(
        provider=ROUTER_EDGE_PROVIDER,
        model="low-deepseek-v4-flash",
        base_url="https://router.example.invalid:8443",
        api_key_env="ROUTER_CONSUMER_THINKTANK",
    )

    def _deployment_client(self, fake):
        return LLMClient(
            self._DEPLOYMENT_SPEC,
            callsite_id="krepis-test",
            client_factory=lambda _spec, _key: fake,
            api_key="sk-router-test",
        )

    def test_echoed_qualified_deployment_name_is_not_masquerade(
        self, strip_registry
    ):
        """The consumer addressed a concrete deployment; LiteLLM stamps the
        model AS ADDRESSED back, so served == spec.model on every HEALTHY
        call and must not be rejected."""
        fake = FakeOpenAI([_openai_resp("hello", model="low-deepseek-v4-flash")])
        result = self._deployment_client(fake).complete(system="s", user_content="u")
        assert result.model == "deepseek-v4-flash"

    def test_echoed_deployment_name_resolves_in_structured_too(
        self, strip_registry
    ):
        fake = FakeOpenAI([
            _openai_resp('{"anything": 1}', model="low-gpt-oss-120b")
        ])
        spec = ModelSpec(
            provider=ROUTER_EDGE_PROVIDER,
            model="low-gpt-oss-120b",
            base_url="https://router.example.invalid:8443",
            api_key_env="ROUTER_CONSUMER_THINKTANK",
        )
        client = LLMClient(
            spec, callsite_id="krepis-test",
            client_factory=lambda _spec, _key: fake, api_key="sk-router-test",
        )
        result = client.structured(
            system="s", user_content="u",
            schema={"type": "object"}, schema_name="blob",
        )
        assert result.model == "openai/gpt-oss-120b"

    def test_echoed_bare_group_raises_without_touching_the_registry(self):
        """No ``strip_registry`` fixture on purpose: a bare group echo must
        produce the precise masquerade error even where no registry exists
        on disk (this repo's own CI). Asking the registry about "low" turned
        that into a FileNotFoundError."""
        fake = FakeOpenAI([_openai_resp("hello", model="low")])
        with pytest.raises(LLMConfigError, match="did not report a served model"):
            self._router_client(fake).complete(system="s", user_content="u")

    def test_echoed_bare_group_still_raises(self, strip_registry):
        """The masquerade this guard exists for is UNCHANGED: a bare group
        name is not a derived deployment name, does not resolve through the
        registry, and must never be billed or recorded."""
        fake = FakeOpenAI([_openai_resp("hello", model="low")])
        with pytest.raises(LLMConfigError, match="group='low'"):
            self._router_client(fake).complete(system="s", user_content="u")

    def test_echoed_unresolvable_deployment_name_still_raises(
        self, strip_registry
    ):
        """An echoed name the registry cannot resolve is indistinguishable
        from masquerade — the registry, never the string's shape, is what
        licenses the pass."""
        spec = ModelSpec(
            provider=ROUTER_EDGE_PROVIDER,
            model="low-model-we-never-heard-of",
            base_url="https://router.example.invalid:8443",
            api_key_env="ROUTER_CONSUMER_THINKTANK",
        )
        fake = FakeOpenAI([_openai_resp("hello", model="low-model-we-never-heard-of")])
        client = LLMClient(
            spec, callsite_id="krepis-test",
            client_factory=lambda _spec, _key: fake, api_key="sk-router-test",
        )
        with pytest.raises(LLMConfigError, match="did not report a served model"):
            client.complete(system="s", user_content="u")

    def test_unresolvable_group_prefixed_name_raises(self, strip_registry):
        """A ``{group}-``-prefixed served model the local registry cannot
        resolve means the router and this consumer read different
        registries — fail loud, not at the price-card lookup downstream."""
        fake = FakeOpenAI([_openai_resp("hello", model="low-model-we-never-heard-of")])
        with pytest.raises(LLMConfigError, match="does not resolve through"):
            self._router_client(fake).complete(system="s", user_content="u")


class TestGroupAddressedCallsAreStillPriceable:
    """The accounting half of group addressing.

    The wire carries a model GROUP, because that is the only name LiteLLM
    applies a fallback chain to. LiteLLM restamps the requested model onto
    every response that did NOT fall back, so a healthy group-addressed call
    reports the GROUP as its served model, which carries no price card. The
    resolution already named the primary; the spec carries it, and that is
    what gets billed.
    """

    _REGISTRY = """
model_groups:
  ultra:
    - glm-5.2-direct
    - deepseek-v4-pro

models:
  - id: glm-5.2-direct
    provider: zhipu
    route: egress_proxy
    api_base: http://127.0.0.1:8981/v1
    model: glm-5.2
    status: active
  - id: deepseek-v4-pro
    provider: deepseek
    route: egress_proxy
    api_base: http://127.0.0.1:8972/v1
    model: deepseek/deepseek-v4-pro
    status: active
"""

    SPEC = ModelSpec(
        provider=ROUTER_EDGE_PROVIDER,
        model="ultra",
        base_url="https://router.example.invalid:8443",
        api_key_env="ROUTER_CONSUMER_THINKTANK",
        group_primary_model="glm-5.2",
    )

    @pytest.fixture(autouse=True)
    def _registry(self, tmp_path, monkeypatch):
        reg = tmp_path / "LLM_MODEL_REGISTRY.yaml"
        reg.write_text(self._REGISTRY)
        monkeypatch.setenv("LLM_MODEL_REGISTRY_PATH", str(reg))

    pytestmark = pytest.mark.usefixtures("fallback_marker")

    def _client(self, fake, spec=None, sink=None):
        return LLMClient(
            spec or self.SPEC,
            callsite_id="krepis-test",
            client_factory=lambda _spec, _key: fake,
            api_key="sk-router-test",
            cost_sink=sink,
        )

    def test_group_echo_is_billed_to_the_declared_primary(self):
        fake = FakeOpenAI([_openai_resp("hello", model="ultra", headers=_PRIMARY_HEADERS)])
        result = self._client(fake).complete(system="s", user_content="u")
        assert result.model == "glm-5.2"
        assert result.fallback_used is False

    def test_a_fallback_response_is_used_verbatim(self):
        fake = FakeOpenAI([_openai_resp("hello", model="deepseek/deepseek-v4-pro", headers=_FALLBACK_HEADERS)])
        result = self._client(fake).complete(system="s", user_content="u")
        assert result.model == "deepseek/deepseek-v4-pro"
        assert result.fallback_used is True

    def test_capability_group_echo_is_billed_to_the_declared_primary(self):
        spec = replace(self.SPEC, model="ultra-cap-streaming")
        fake = FakeOpenAI([_openai_resp("hello", model="ultra-cap-streaming")])
        result = self._client(fake, spec=spec).complete(system="s", user_content="u")
        assert result.model == "glm-5.2"

    def test_a_group_echo_with_no_declared_primary_raises(self):
        """Fail LOUD rather than bill a group name. Reached when a spec
        addressed a group but was built by something that did not set
        `group_primary_model` — a hand-built spec, or a krepis older than the
        resolver that produced the route."""
        spec = replace(self.SPEC, group_primary_model=None)
        fake = FakeOpenAI([_openai_resp("hello", model="ultra", headers=_PRIMARY_HEADERS)])
        with pytest.raises(LLMConfigError, match="group_primary_model"):
            self._client(fake, spec=spec).complete(system="s", user_content="u")


class TestServerSideFallbackIsVisibleAndPriceable:
    """A proxy fallback must be observable and its usage must still be priced."""

    _REGISTRY = """
model_groups:
  med:
    - deepseek-v4-flash-max
    - qwen3-max

models:
  - id: deepseek-v4-flash-max
    provider: deepseek
    route: egress_proxy
    api_base: http://127.0.0.1:8972/v1
    model: deepseek/deepseek-v4-flash
    status: active
  - id: qwen3-max
    provider: openrouter
    route: openrouter
    model: qwen/qwen3-max
    status: active
"""

    # The wire shape since router.py emits deployment_id = _qualified_primary
    # on the litellm_proxy route: the consumer addresses `{group}-{mid}`.
    SPEC = ModelSpec(
        provider=ROUTER_EDGE_PROVIDER,
        model="med-deepseek-v4-flash-max",
        base_url="https://router.example.invalid:8443",
        api_key_env="ROUTER_CONSUMER_THINKTANK",
    )

    @pytest.fixture(autouse=True)
    def _registry(self, tmp_path, monkeypatch):
        reg = tmp_path / "LLM_MODEL_REGISTRY.yaml"
        reg.write_text(self._REGISTRY)
        monkeypatch.setenv("LLM_MODEL_REGISTRY_PATH", str(reg))

    pytestmark = pytest.mark.usefixtures("fallback_marker")

    def _client(self, fake, sink=None):
        return LLMClient(
            self.SPEC,
            callsite_id="krepis-test",
            client_factory=lambda _spec, _key: fake,
            api_key="sk-router-test",
            cost_sink=sink,
        )

    # ── deliverable 1: the fallback deployment resolves ──────────────────

    def test_fallback_deployment_resolves_to_its_upstream_model(self):
        """Addressed `med-deepseek-v4-flash-max`, served `med-qwen3-max`: the
        registry resolves the name of the fallback deployment."""
        fake = FakeOpenAI([_openai_resp("hello", model="med-qwen3-max", headers=_FALLBACK_HEADERS)])
        result = self._client(fake).complete(system="s", user_content="u")
        assert result.model == "qwen/qwen3-max"

    def test_fallback_deployment_resolves_on_the_structured_path_too(self):
        fake = FakeOpenAI([
            _openai_resp('{"anything": 1}', model="med-qwen3-max", headers=_FALLBACK_HEADERS)
        ])
        result = self._client(fake).structured(
            system="s", user_content="u",
            schema={"type": "object"}, schema_name="blob",
        )
        assert result.model == "qwen/qwen3-max"

    def test_a_real_upstream_model_still_passes_through_unresolved(self):
        """The bare return this fix narrowed is still reachable and still
        right: a served model that is not a `{group}-` deployment name is a
        real upstream model the router reported directly."""
        fake = FakeOpenAI([
            _openai_resp("hello", model="deepseek/deepseek-v4-flash", headers=_PRIMARY_HEADERS)
        ])
        result = self._client(fake).complete(system="s", user_content="u")
        assert result.model == "deepseek/deepseek-v4-flash"
        assert result.fallback_used is False

    def test_unresolvable_group_prefixed_fallback_raises(self):
        """Registry drift is loud. A `{group}-`-shaped name the local
        registry cannot resolve means the router and this consumer read
        different registries."""
        fake = FakeOpenAI([_openai_resp("hello", model="med-not-in-registry")])
        with pytest.raises(LLMConfigError, match="does not resolve through"):
            self._client(fake).complete(system="s", user_content="u")

    # ── deliverable 1: the cost row EXISTS and is priced ─────────────────

    def test_fallback_call_produces_a_priced_cost_row(self):
        records = []
        fake = FakeOpenAI([_openai_resp("hello", model="med-qwen3-max", headers=_FALLBACK_HEADERS)])
        result = self._client(fake, sink=records.append).complete(
            system="s", user_content="u"
        )
        assert result.cost_emission_error is None
        assert len(records) == 1, (
            "no cost row exists for a fallback-served call — the deployment "
            "name reached the price-card lookup, PriceCardLookupError "
            "propagated, and _emit_cost_record swallowed it"
        )
        assert records[0]["model"] == "qwen/qwen3-max"
        assert records[0]["cost_usd"] is not None
        assert records[0]["fallback_used"] is True

    def test_healthy_call_cost_row_is_not_marked_as_fallback(self):
        records = []
        fake = FakeOpenAI([
            _openai_resp("hello", model="med-deepseek-v4-flash-max", headers=_PRIMARY_HEADERS)
        ])
        self._client(fake, sink=records.append).complete(
            system="s", user_content="u"
        )
        assert records[0]["model"] == "deepseek/deepseek-v4-flash"
        assert records[0]["fallback_used"] is False

    # ── deliverable 2: the result says a fallback served ─────────────────

    def test_fallback_used_is_true_when_a_non_primary_deployment_served(self):
        fake = FakeOpenAI([_openai_resp("hello", model="med-qwen3-max", headers=_FALLBACK_HEADERS)])
        result = self._client(fake).complete(system="s", user_content="u")
        assert result.fallback_used is True
        assert result.served_deployment == "med-qwen3-max"

    def test_fallback_used_is_false_on_a_healthy_call(self):
        fake = FakeOpenAI([
            _openai_resp("hello", model="med-deepseek-v4-flash-max", headers=_PRIMARY_HEADERS)
        ])
        result = self._client(fake).complete(system="s", user_content="u")
        assert result.fallback_used is False
        assert result.served_deployment == "med-deepseek-v4-flash-max"

    def test_fallback_flag_does_not_ride_along_to_the_next_call(self):
        """The `dropped_params` failure mode: a flag set on one call that
        attaches itself to every later result from the same client."""
        fake = FakeOpenAI([
            _openai_resp("hello", model="med-qwen3-max", headers=_FALLBACK_HEADERS),
            _openai_resp("hello", model="med-deepseek-v4-flash-max", headers=_PRIMARY_HEADERS),
        ])
        client = self._client(fake)
        first = client.complete(system="s", user_content="u")
        second = client.complete(system="s", user_content="u")
        assert first.fallback_used is True
        assert second.fallback_used is False

    def test_non_router_transport_never_reports_a_fallback(self):
        fake = FakeOpenAI([_openai_resp("hi")])
        result = _client(OPENROUTER_SPEC, fake).complete(
            system="s", user_content="u"
        )
        assert result.fallback_used is False
        assert result.served_deployment is None

    # ── deliverable 2: the transition is announced ───────────────────────

    def test_fallback_engagement_warns(self, caplog):
        fake = FakeOpenAI([_openai_resp("hello", model="med-qwen3-max", headers=_FALLBACK_HEADERS)])
        with caplog.at_level(logging.WARNING, logger="krepis.llm"):
            self._client(fake).complete(system="s", user_content="u")
        assert any(
            "FALLBACK ENGAGED" in r.getMessage() and "med-qwen3-max" in r.getMessage()
            for r in caplog.records
            if r.levelno >= logging.WARNING
        ), "serving from a fallback is an ALERT"

    def test_primary_recovery_is_announced(self, caplog):
        fake = FakeOpenAI([
            _openai_resp("hello", model="med-qwen3-max", headers=_FALLBACK_HEADERS),
            _openai_resp("hello", model="med-deepseek-v4-flash-max", headers=_PRIMARY_HEADERS),
        ])
        client = self._client(fake)
        client.complete(system="s", user_content="u")
        with caplog.at_level(logging.INFO, logger="krepis.llm"):
            client.complete(system="s", user_content="u")
        assert any(
            "PRIMARY RESTORED" in r.getMessage() for r in caplog.records
        )

    def test_a_steady_fallback_does_not_re_announce_every_call(self, caplog):
        """`_check_fallback_transition` is a TRANSITION detector; a group
        stuck on its fallback must not page once per call."""
        fake = FakeOpenAI([
            _openai_resp("hello", model="med-qwen3-max", headers=_FALLBACK_HEADERS),
            _openai_resp("hello", model="med-qwen3-max", headers=_FALLBACK_HEADERS),
        ])
        client = self._client(fake)
        with caplog.at_level(logging.WARNING, logger="krepis.llm"):
            client.complete(system="s", user_content="u")
            client.complete(system="s", user_content="u")
        engaged = [
            r for r in caplog.records if "FALLBACK ENGAGED" in r.getMessage()
        ]
        assert len(engaged) == 1, "one transition, two calls"


class TestFallbackEntryAlert:
    """Entering a fallback episode publishes ONE alert."""

    SPEC = TestServerSideFallbackIsVisibleAndPriceable.SPEC

    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path, monkeypatch, fallback_marker):
        reg = tmp_path / "LLM_MODEL_REGISTRY.yaml"
        reg.write_text(TestServerSideFallbackIsVisibleAndPriceable._REGISTRY)
        monkeypatch.setenv("LLM_MODEL_REGISTRY_PATH", str(reg))
        self.calls = []
        self.clears = []

        def fake_publish(message, **kwargs):
            self.calls.append((message, kwargs))
            return SimpleNamespace(any_ok=True)

        def fake_clear(message, **kwargs):
            self.clears.append((message, kwargs))
            return SimpleNamespace(any_ok=True)

        monkeypatch.setattr("krepis.alerts.publish", fake_publish)
        monkeypatch.setattr("krepis.alerts.publish_clear", fake_clear)

    def _client(self, fake):
        return LLMClient(
            self.SPEC,
            callsite_id="krepis-test",
            client_factory=lambda _spec, _key: fake,
            api_key="sk-router-test",
        )

    def test_entry_alerts_with_group_primary_substitute_and_unknown_cause(self):
        fake = FakeOpenAI([_openai_resp("hello", model="med-qwen3-max", headers=_FALLBACK_HEADERS)])
        result = self._client(fake).complete(system="s", user_content="u")
        assert len(self.calls) == 1
        message, kwargs = self.calls[0]
        assert "'med'" in message
        assert "med-deepseek-v4-flash-max" in message and "med-qwen3-max" in message
        assert "primary failed; cause not reported by the router" in message
        assert "LiteLLM proxy error log" in message
        assert kwargs["source"] == _llm.FALLBACK_ALERT_SOURCE
        assert kwargs["identity_key"] == "llm-fallback:med"
        assert result.fallback_alert_error is None

    def test_available_cause_is_named(self):
        resp = _openai_resp("hello", model="med-qwen3-max", headers=_FALLBACK_HEADERS)
        resp.test_headers = {
            **_FALLBACK_HEADERS,
            "x-litellm-fallback-errors": '[{"type":"RateLimitError","code":"429"},'
            '{"type":"Timeout","code":"504"}]',
        }
        self._client(FakeOpenAI([resp])).complete(system="s", user_content="u")
        assert "failure cause: RateLimitError (429)" in self.calls[0][0]
        assert "Timeout" not in self.calls[0][0]

    def test_repeat_calls_do_not_re_alert_and_recovery_rearms(self):
        fake = FakeOpenAI([
            _openai_resp("a", model="med-qwen3-max", headers=_FALLBACK_HEADERS),
            _openai_resp("b", model="med-qwen3-max", headers=_FALLBACK_HEADERS),
            _openai_resp("c", model="med-deepseek-v4-flash-max", headers=_PRIMARY_HEADERS),
            _openai_resp("d", model="med-qwen3-max", headers=_FALLBACK_HEADERS),
        ])
        client = self._client(fake)
        for _ in range(4):
            client.complete(system="s", user_content="u")
        assert len(self.calls) == 2, "episode 1 once, recovery, episode 2 once"
        assert len(self.clears) == 1
        assert "PRIMARY RESTORED" in self.clears[0][0]
        assert self.clears[0][1]["identity_key"] == self.calls[0][1]["identity_key"]

    def test_healthy_call_publishes_nothing(self):
        fake = FakeOpenAI([_openai_resp("a", model="med-deepseek-v4-flash-max", headers=_PRIMARY_HEADERS)])
        self._client(fake).complete(system="s", user_content="u")
        assert self.calls == []

    def test_publish_raising_does_not_break_the_call_and_is_observable(
        self, monkeypatch, caplog
    ):
        def boom(message, **kwargs):
            raise RuntimeError("transport down")

        monkeypatch.setattr("krepis.alerts.publish", boom)
        fake = FakeOpenAI([_openai_resp("hello", model="med-qwen3-max", headers=_FALLBACK_HEADERS)])
        with caplog.at_level(logging.ERROR, logger="krepis.llm"):
            result = self._client(fake).complete(system="s", user_content="u")
        assert result.text == "hello"
        assert result.fallback_used is True
        assert "transport down" in (result.fallback_alert_error or "")
        assert any("NOT delivered" in r.getMessage() for r in caplog.records)

    def test_total_delivery_failure_is_observable(self, monkeypatch):
        monkeypatch.setattr(
            "krepis.alerts.publish", lambda m, **k: SimpleNamespace(any_ok=False)
        )
        fake = FakeOpenAI([_openai_resp("hello", model="med-qwen3-max", headers=_FALLBACK_HEADERS)])
        result = self._client(fake).complete(system="s", user_content="u")
        assert result.text == "hello"
        assert result.fallback_alert_error


class TestEveryStructuredRequestIsScanned:
    """A corrective retry and the form without ``response_format`` are new texts, so each is scanned before it is sent."""

    _ANSWERS = {"name": "a", "score": 999}, {"name": "a", "score": 50}

    def _bad_then_good(self, spec):
        if spec is ANTHROPIC_SPEC:
            return FakeAnthropic([_anthropic_msg([_tool_use_block("Spec", one)]) for one in self._ANSWERS])
        return FakeOpenAI([_openai_resp(json.dumps(one)) for one in self._ANSWERS])

    def _scans(self, monkeypatch, *, refuse=0):
        """The texts that were scanned. The scan with the number *refuse* blocks; 0 blocks none."""
        seen = []

        def check(body):
            seen.append(body.decode())
            if len(seen) == refuse:
                # Words that look like an endpoint refusing response_format.
                return DLPVerdict(DLP_BLOCKED, "response_format is not supported", 1.0, 0.0)
            return DLPVerdict(DLP_OK, "", 1.0, 0.0)

        monkeypatch.delenv("KREPIS_DLP_DISABLED", raising=False)
        monkeypatch.setattr(_llm, "check_request", check)
        return seen

    def _ask(self, spec, fake):
        return _client(spec, fake).structured(system="s", user_content="u", schema=Spec, schema_name="Spec")

    @pytest.mark.parametrize("spec", [ANTHROPIC_SPEC, OPENROUTER_SPEC, OPENROUTER_LOOSE_SPEC], ids=lambda s: s.model)
    def test_every_request_of_a_structured_call_is_scanned(self, spec, monkeypatch):
        seen = self._scans(monkeypatch)
        fake = self._bad_then_good(spec)
        assert self._ask(spec, fake).parsed.score == 50
        assert len(fake.payloads if spec is ANTHROPIC_SPEC else fake.kwargs) == len(seen) == 2
        assert ["failed validation" in one for one in seen] == [False, True]

    @pytest.mark.parametrize("of_a_stream", [False, True])
    def test_a_newline_in_an_earlier_answer_hides_a_secret_from_the_scan(self, of_a_stream, monkeypatch):
        """The SDK's blocks are objects; the scan must see the text that the SDK makes of them."""
        types = pytest.importorskip("anthropic").types
        seen = self._scans(monkeypatch)
        bad = {"name": "line\nZQ-secret", "score": 999}
        block = types.ToolUseBlock(type="tool_use", id="tu_1", name="Spec", input=bad)
        if of_a_stream:
            block = SimpleNamespace(**block.model_dump(exclude_unset=True))
        fake = FakeAnthropic([
            _anthropic_msg([block]), _anthropic_msg([_tool_use_block("Spec", self._ANSWERS[1])]),
        ])
        self._ask(ANTHROPIC_SPEC, fake)
        sent = {"type": "tool_use", "id": "tu_1", "name": "Spec", "input": bad}
        assert json.loads(seen[1])["messages"][1]["content"] == [sent]
        assert fake.payloads[1]["messages"][1]["content"] == [sent]

    def test_the_form_without_response_format_is_scanned(self, monkeypatch):
        seen = self._scans(monkeypatch)
        fake = FakeOpenAI([
            RuntimeError("400 response_format is not supported by this model"),
            _openai_resp(json.dumps(self._ANSWERS[1])),
        ])
        self._ask(OPENROUTER_SPEC, fake)
        assert ["JSON Schema" in one for one in seen] == [False, True]

    @pytest.mark.parametrize("spec", [ANTHROPIC_SPEC, OPENROUTER_SPEC], ids=lambda s: s.model)
    def test_a_refused_retry_keeps_the_usage(self, spec, monkeypatch):
        self._scans(monkeypatch, refuse=2)
        fake = self._bad_then_good(spec)
        with pytest.raises(LLMError, match="DLP scan blocked") as refused:
            self._ask(spec, fake)
        assert len(fake.payloads if spec is ANTHROPIC_SPEC else fake.kwargs) == 1
        assert (refused.value.usage.input_tokens, refused.value.usage.attempts) == (100, 1)

    def test_a_refused_second_budget_keeps_the_usage_of_the_first(self, monkeypatch):
        self._scans(monkeypatch, refuse=2)
        fake = FakeOpenAI([_openai_resp("", finish_reason="length")])
        with pytest.raises(LLMError, match="DLP scan blocked") as refused:
            self._ask(OPENROUTER_SPEC, fake)
        assert refused.value.usage.attempts == 1

    def test_a_refused_first_request_has_no_usage(self, monkeypatch):
        self._scans(monkeypatch, refuse=1)
        fake = self._bad_then_good(OPENROUTER_SPEC)
        with pytest.raises(LLMError, match="DLP scan blocked") as refused:
            self._ask(OPENROUTER_SPEC, fake)
        assert not fake.kwargs and refused.value.usage is None


class TestDLPVerdictReachesTheArtifact:
    """The DLP scan's OUTCOME must be observable.

    `krepis.session_dlp` is the in-process DLP tier, the only control on
    paths that cannot reach the localhost egress proxy (Lambda, spot boxes). A
    process with `KREPIS_DLP_DISABLED=1` must be distinguishable from one that
    scans cleanly, at a log level that `setup_logging` lets through.
    """

    @pytest.fixture(autouse=True)
    def _rearm_the_once_per_process_warning(self, monkeypatch):
        monkeypatch.setattr(_llm, "_DLP_DISABLED_WARNED", False, raising=True)

    # ── administratively disabled ────────────────────────────────────────

    def test_disabled_stamps_the_verdict_on_every_result(self, monkeypatch):
        monkeypatch.setenv("KREPIS_DLP_DISABLED", "1")
        fake = FakeOpenAI([_openai_resp("hi")])
        result = _client(OPENROUTER_SPEC, fake).complete(
            system="s", user_content="u"
        )
        assert result.dlp_verdict == DLP_DISABLED

    def test_disabled_warns_exactly_once_per_process(self, monkeypatch, caplog):
        monkeypatch.setenv("KREPIS_DLP_DISABLED", "1")
        fake = FakeOpenAI([_openai_resp("hi"), _openai_resp("hi")])
        client = _client(OPENROUTER_SPEC, fake)
        with caplog.at_level(logging.WARNING, logger="krepis.llm"):
            client.complete(system="s", user_content="u")
            client.complete(system="s", user_content="u")
        warnings = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING
            and "KREPIS_DLP_DISABLED" in r.getMessage()
        ]
        assert len(warnings) == 1, (
            "an administratively-disabled security control is an event, not "
            "a no-op — and not one line per call either"
        )

    # ── a clean scan is observable ───────────────────────────────────────

    def test_clean_scan_is_recorded_on_the_result(self, monkeypatch):
        """A machine without the gitleaks ruleset cannot run a real scan, so the
        scanner is injected rather than invoked. `check_request` is patched on
        `krepis.llm`, which is where the name is bound."""
        monkeypatch.delenv("KREPIS_DLP_DISABLED", raising=False)
        monkeypatch.setattr(
            _llm, "check_request",
            lambda _body: DLPVerdict(DLP_OK, "", 12.5, 0.75),
        )
        fake = FakeOpenAI([_openai_resp("hi")])
        result = _client(OPENROUTER_SPEC, fake).complete(
            system="s", user_content="u"
        )
        assert result.dlp_verdict == DLP_OK
        assert result.dlp_scan_ms == 12.5
        assert result.dlp_cache_ratio == 0.75

    def test_clean_scan_is_visible_at_info_not_only_debug(
        self, monkeypatch, caplog
    ):
        """`krepis.logging.setup_logging` pins the root logger at INFO with no
        override, so the DEBUG line this replaced emitted nothing at all in
        every deployed environment."""
        monkeypatch.delenv("KREPIS_DLP_DISABLED", raising=False)
        monkeypatch.setattr(
            _llm, "check_request",
            lambda _body: DLPVerdict(DLP_OK, "", 12.5, 0.75),
        )
        fake = FakeOpenAI([_openai_resp("hi")])
        with caplog.at_level(logging.INFO, logger="krepis.llm"):
            _client(OPENROUTER_SPEC, fake).complete(system="s", user_content="u")
        assert any(
            r.levelno >= logging.INFO and "dlp: ok" in r.getMessage()
            for r in caplog.records
        )

    # ── the cost row carries coverage ────────────────────────────────────

    def test_cost_record_carries_the_dlp_verdict(self, monkeypatch):
        """Coverage is queryable from the cost partitions that already exist,
        rather than needing a surface of its own."""
        monkeypatch.delenv("KREPIS_DLP_DISABLED", raising=False)
        monkeypatch.setattr(
            _llm, "check_request",
            lambda _body: DLPVerdict(DLP_OK, "", 3.0, 0.0),
        )
        records = []
        fake = FakeOpenAI([_openai_resp("hi")])
        LLMClient(
            OPENROUTER_SPEC,
            callsite_id="krepis-test",
            client_factory=lambda _spec, _key: fake,
            cost_sink=records.append,
        ).complete(system="s", user_content="u")
        assert records[0]["dlp_verdict"] == DLP_OK

    def test_cost_record_says_when_dlp_was_administratively_off(
        self, monkeypatch
    ):
        monkeypatch.setenv("KREPIS_DLP_DISABLED", "1")
        records = []
        fake = FakeOpenAI([_openai_resp("hi")])
        LLMClient(
            OPENROUTER_SPEC,
            callsite_id="krepis-test",
            client_factory=lambda _spec, _key: fake,
            cost_sink=records.append,
        ).complete(system="s", user_content="u")
        assert records[0]["dlp_verdict"] == DLP_DISABLED

    # ── no ride-along ────────────────────────────────────────────────────

    def test_a_blocked_verdict_does_not_ride_along_to_the_next_result(
        self, monkeypatch
    ):
        """The `dropped_params` failure mode, on the most audit-relevant field
        there is: a verdict from a call that never reached the wire attaching
        itself to the next result from the same client."""
        monkeypatch.delenv("KREPIS_DLP_DISABLED", raising=False)
        verdicts = [
            DLPVerdict(DLP_BLOCKED, "aws-access-key-id", 40.0, 0.0),
            DLPVerdict(DLP_OK, "", 5.0, 1.0),
        ]
        monkeypatch.setattr(
            _llm, "check_request", lambda _body: verdicts.pop(0)
        )
        fake = FakeOpenAI([_openai_resp("hi")])
        client = _client(OPENROUTER_SPEC, fake)
        with pytest.raises(LLMError, match="DLP scan blocked"):
            client.complete(system="s", user_content="u")
        result = client.complete(system="s", user_content="u")
        assert result.dlp_verdict == DLP_OK
        assert result.dlp_scan_ms == 5.0
        assert result.dlp_cache_ratio == 1.0

    def test_a_scan_verdict_does_not_ride_along_from_call_to_call(
        self, monkeypatch
    ):
        monkeypatch.delenv("KREPIS_DLP_DISABLED", raising=False)
        verdicts = [
            DLPVerdict(DLP_OK, "", 50.0, 0.0),
            DLPVerdict(DLP_OK, "", 1.0, 1.0),
        ]
        monkeypatch.setattr(
            _llm, "check_request", lambda _body: verdicts.pop(0)
        )
        fake = FakeOpenAI([_openai_resp("hi"), _openai_resp("hi")])
        client = _client(OPENROUTER_SPEC, fake)
        first = client.complete(system="s", user_content="u")
        second = client.complete(system="s", user_content="u")
        assert (first.dlp_scan_ms, first.dlp_cache_ratio) == (50.0, 0.0)
        assert (second.dlp_scan_ms, second.dlp_cache_ratio) == (1.0, 1.0)

    def test_verdict_reaches_the_structured_path_too(self, monkeypatch):
        """Stamped by `_finalize_result`, the ONE public-method boundary, so a
        return path cannot escape it."""
        monkeypatch.delenv("KREPIS_DLP_DISABLED", raising=False)
        monkeypatch.setattr(
            _llm, "check_request",
            lambda _body: DLPVerdict(DLP_OK, "", 2.0, 0.5),
        )
        fake = FakeOpenAI([_openai_resp('{"anything": 1}')])
        result = _client(OPENROUTER_SPEC, fake).structured(
            system="s", user_content="u",
            schema={"type": "object"}, schema_name="blob",
        )
        assert result.dlp_verdict == DLP_OK

    def test_a_call_path_that_does_not_scan_carries_no_verdict(
        self, monkeypatch
    ):
        """What the snapshot-and-clear in `_finalize_result` is actually for.

        Every public method scans today, so a stale verdict cannot survive the
        current call's scan overwriting it. A future return path that does NOT
        scan would report an earlier call's verdict as this one's. Simulated
        here by neutralising the scan on the second call.
        """
        monkeypatch.delenv("KREPIS_DLP_DISABLED", raising=False)
        monkeypatch.setattr(
            _llm, "check_request",
            lambda _body: DLPVerdict(DLP_OK, "", 7.0, 0.25),
        )
        fake = FakeOpenAI([_openai_resp("hi"), _openai_resp("hi")])
        client = _client(OPENROUTER_SPEC, fake)
        first = client.complete(system="s", user_content="u")
        assert first.dlp_verdict == DLP_OK

        monkeypatch.setattr(
            LLMClient, "_dlp_scan_request",
            lambda _self, _payload, context="": None,
        )
        second = client.complete(system="s", user_content="u")
        assert second.dlp_verdict is None, (
            "the previous call's verdict rode along onto a result whose own "
            "body was never scanned"
        )
        assert second.dlp_scan_ms is None
        assert second.dlp_cache_ratio is None
