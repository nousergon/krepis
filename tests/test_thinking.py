"""Thinking levels (aec#15760): declared per model, chosen per call, translated once.

The registry declares each model's ordered levels and the request-body fields
each level sends; :func:`krepis.thinking.select` is the one translation. These
tests pin one mapping per provider shape, every refusal reason, and the
medium default and explicit provider-default selection.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from krepis import model_registry, router
from krepis import thinking as th
from krepis import trace_sink as ts
from krepis.llm import LLMClient
from krepis.llm_config import ModelSpec

from tests.test_llm import FakeAnthropic, FakeOpenAI, _anthropic_msg, _openai_resp

SOURCE = "https://provider.example/docs/thinking"

#: One declaration per provider shape the registry uses.
GEMINI = {
    "wire": "openai", "default": "medium", "levels": ["minimal", "low", "medium", "high"],
    "params": {lvl: {"extra_body": {"google": {"thinking_config": {"thinking_level": lvl}}}}
               for lvl in ("minimal", "low", "medium", "high")},
    "source": SOURCE,
}
ANTHROPIC = {
    "wire": "anthropic", "default": "off", "levels": ["off", "low", "high"],
    "params": {"off": {},
               "low": {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}},
               "high": {"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}},
    "source": SOURCE,
}
EFFORT = {
    "wire": "openai", "default": "high", "levels": ["low", "medium", "high", "xhigh"],
    "params": {lvl: {"reasoning_effort": lvl} for lvl in ("low", "medium", "high", "xhigh")},
    "source": SOURCE,
}
DEEPSEEK = {
    "wire": "openai", "default": "high", "levels": ["off", "low", "high", "max"],
    "params": {"off": {"thinking": {"type": "disabled"}},
               "low": {"reasoning_effort": "low"},
               "high": {"reasoning_effort": "high"},
               "max": {"reasoning_effort": "max"}},
    "source": SOURCE,
}
ZHIPU = {
    "wire": "openai", "default": "on", "levels": ["off", "on"],
    "params": {"off": {"thinking": {"type": "disabled"}}, "on": {"thinking": {"type": "enabled"}}},
    "source": SOURCE,
}


# ── the one translation, per provider shape ─────────────────────────────


@pytest.mark.parametrize("block,level,fields", [
    (GEMINI, "low", {"extra_body": {"google": {"thinking_config": {"thinking_level": "low"}}}}),
    (GEMINI, "minimal", {"extra_body": {"google": {"thinking_config": {"thinking_level": "minimal"}}}}),
    (EFFORT, "xhigh", {"reasoning_effort": "xhigh"}),
    (DEEPSEEK, "off", {"thinking": {"type": "disabled"}}),
    (DEEPSEEK, "max", {"reasoning_effort": "max"}),
    (ZHIPU, "off", {"thinking": {"type": "disabled"}}),
])
def test_each_openai_wire_provider_maps_its_level_to_its_own_fields(block, level, fields):
    assert th.select(th.parse(block), level, wire="openai") == (level, fields)


def test_anthropic_level_sends_adaptive_thinking_and_an_effort():
    assert th.select(th.parse(ANTHROPIC), "high", wire="anthropic") == (
        "high", {"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}})


# ── no level: the router's default, medium (Brian 2026-12-09) ────────────


@pytest.mark.parametrize("block", [GEMINI, EFFORT])
def test_no_level_sends_medium_on_a_model_that_declares_it(block):
    level, fields = th.select(th.parse(block), None, wire="openai")
    assert (level, fields) == ("medium", block["params"]["medium"])


def test_no_level_sends_medium_even_where_the_provider_default_is_lower():
    block = {**GEMINI, "default": "minimal"}
    assert th.select(th.parse(block), None, wire="openai")[0] == "medium"


@pytest.mark.parametrize("block,levels,chosen", [
    # Nearest on the scale; a tie takes the deeper level.
    (DEEPSEEK, None, "high"),
    (ANTHROPIC, None, "high"),
    (EFFORT, ["low", "high", "xhigh"], "high"),
    (GEMINI, ["minimal", "low", "high"], "high"),
    (GEMINI, ["minimal", "low"], "low"),
    (EFFORT, ["xhigh", "high"], "high"),
    # Only off-scale thinking levels: the first that is not `off`.
    (ZHIPU, None, "on"),
    ({**ZHIPU, "levels": ["on"], "params": {"on": {}}}, None, "on"),
    # Only `off`: nothing else to choose.
    ({**ZHIPU, "levels": ["off"], "params": {"off": {}}, "default": "off"}, None, "off"),
])
def test_a_model_without_medium_gets_its_nearest_declared_level(block, levels, chosen):
    if levels is not None:
        block = {**block, "levels": levels, "default": levels[0],
                 "params": {lvl: block["params"].get(lvl, {}) for lvl in levels}}
    declared = th.parse(block)
    assert declared is not None
    assert th.router_level(declared) == chosen
    assert th.select(declared, None, wire=block["wire"]) == (chosen, dict(declared.params[chosen]))


@pytest.mark.parametrize("level", ["low", "high", "minimal"])
def test_a_caller_level_overrides_the_router_default(level):
    assert th.select(th.parse(GEMINI), level, wire="openai")[0] == level


def test_explicit_default_sends_nothing_and_records_the_provider_default():
    assert th.select(th.parse(EFFORT), "default", wire="openai") == ("high", {})


def test_no_level_on_another_wire_sends_nothing_rather_than_refusing():
    assert th.select(th.parse(ANTHROPIC), None, wire="openai") == ("default", {})


@pytest.mark.parametrize("raw", ["unknown", None])
def test_an_unknown_model_takes_only_default(raw):
    assert th.select(th.parse(raw), None, wire="openai") == ("default", {})
    assert th.select(th.parse(raw), "default", wire="openai") == ("default", {})


# ── refusals, each with a named reason ────────────────────────────────────


def test_thinking_unknown_for_model_refuses_a_named_level():
    with pytest.raises(th.ThinkingLevelError) as exc:
        th.select(th.parse("unknown"), "low", wire="openai", model="'m'")
    assert exc.value.reason == "thinking_unknown_for_model"


def test_thinking_level_not_declared_names_the_declared_levels():
    with pytest.raises(th.ThinkingLevelError, match=r"\['minimal', 'low', 'medium', 'high'\]") as exc:
        th.select(th.parse(GEMINI), "max", wire="openai")
    assert exc.value.reason == "thinking_level_not_declared"


def test_thinking_wire_mismatch_refuses_fields_written_for_another_wire():
    with pytest.raises(th.ThinkingLevelError) as exc:
        th.select(th.parse(ANTHROPIC), "low", wire="openai")
    assert exc.value.reason == "thinking_wire_mismatch"


@pytest.mark.parametrize("change", [
    {"wire": "grpc"},
    {"levels": []},
    {"levels": ["low", "low"]},
    {"levels": ["default", "low"], "params": {"default": {}, "low": {}}, "default": "low"},
    {"default": "max"},
    {"params": {"low": {}}},
    {"source": "http://insecure.example"},
    {"extra": 1},
])
def test_thinking_declaration_invalid_refuses_a_malformed_block(change):
    block = {**EFFORT, **change}
    with pytest.raises(th.ThinkingLevelError) as exc:
        th.parse(block)
    assert exc.value.reason == "thinking_declaration_invalid"


# ── resolution: the route carries the declaration and the choice ──────────


@pytest.fixture
def chat_entry(monkeypatch):
    row = {"id": "chat-fixture", "native_egress": True, "provider": "gemini", "route": "egress_proxy",
           "status": "active", "reachable_from": ["ec2"], "model": "gemini-fixture",
           "upstream_host": "generativelanguage.googleapis.com",
           "endpoints": {"openai": "http://127.0.0.1:8990"}, "params": {"max_tokens": 100},
           "thinking": GEMINI}
    monkeypatch.setattr(router, "_find_registry", lambda: "fixture")
    monkeypatch.setattr(model_registry, "load_registry", lambda path: SimpleNamespace(
        models={"chat-fixture": row}, groups={"low": ["other"]}, doc={}))
    monkeypatch.setattr(router, "_probe_egress_proxy", lambda url: True)
    return row


def test_resolve_target_carries_the_levels_and_the_chosen_fields(chat_entry):
    got = router.resolve_target("chat-fixture", exec_context="ec2", thinking="low")
    assert got["thinking_levels"]["levels"] == ["minimal", "low", "medium", "high"]
    assert got["thinking"] == {
        "level": "low",
        "params": {"extra_body": {"google": {"thinking_config": {"thinking_level": "low"}}}},
    }


def test_resolve_target_without_a_level_sends_medium(chat_entry):
    assert router.resolve_target("chat-fixture", exec_context="ec2")["thinking"] == {
        "level": "medium",
        "params": {"extra_body": {"google": {"thinking_config": {"thinking_level": "medium"}}}},
    }


def test_resolve_target_default_sends_nothing(chat_entry):
    assert router.resolve_target("chat-fixture", exec_context="ec2", thinking="default")["thinking"] == {
        "level": "medium", "params": {}}


def test_resolve_target_refuses_an_undeclared_level(chat_entry):
    with pytest.raises(th.ThinkingLevelError, match="thinking_level_not_declared"):
        router.resolve_target("chat-fixture", exec_context="ec2", thinking="xhigh")


def test_thinking_not_per_model_refuses_a_level_on_a_group(chat_entry, monkeypatch):
    monkeypatch.setattr(router, "resolve_group_structured", lambda *a, **k: {"wire": "openai"})
    assert router.resolve_target("low", thinking="default")["thinking"] == {"level": "default", "params": {}}
    with pytest.raises(th.ThinkingLevelError) as exc:
        router.resolve_target("low", thinking="low")
    assert exc.value.reason == "thinking_not_per_model"


def test_a_pinned_model_gets_the_level_it_declares_when_no_wire_is_named(chat_entry, monkeypatch):
    """The default wire did not match the row's, so the level was dropped without a word."""
    chat_entry["native_egress"] = False
    monkeypatch.setattr(router, "_litellm_edge_admission", lambda: (True, "https://router.example:8443", []))
    spec, _ = router.resolve_model_spec("chat-fixture", exec_context="ec2")
    assert (spec.transport, spec.thinking) == ("openai", "medium")


# ── LLMClient sends the fields and records the level ──────────────────────


@pytest.fixture(autouse=True)
def _no_dlp_binary(monkeypatch):
    # Transport tests, not DLP tests: see tests/test_llm.py's `_api_keys`.
    monkeypatch.setenv("KREPIS_DLP_DISABLED", "1")


def _spec(transport_provider: str, block: object, level: "str | None" = None) -> ModelSpec:
    return ModelSpec(transport_provider, "m", max_tokens=64, registry_id="m-id",
                     thinking_levels=block, thinking=level)


def test_llm_client_sends_the_spec_level_on_the_openai_wire_and_traces_it():
    sink = ts.InMemoryTraceSink()
    fake = FakeOpenAI([_openai_resp("ok")])
    client = LLMClient(_spec("openrouter", EFFORT, "low"), callsite_id="krepis-test",
                       client_factory=lambda _s, _k: fake, api_key="k", trace_sink=sink)
    result = client.complete(system="s", user_content="u")
    assert fake.kwargs[0]["extra_body"]["reasoning_effort"] == "low"
    assert result.thinking_level == "low"
    assert sink.rows[0]["krepis"]["route"]["thinking_level"] == "low"


def test_llm_client_thinking_argument_overrides_the_spec_level():
    fake = FakeOpenAI([_openai_resp("ok")])
    LLMClient(_spec("openrouter", DEEPSEEK, "low"), callsite_id="krepis-test",
              client_factory=lambda _s, _k: fake, api_key="k", thinking="off").complete(
        system="s", user_content="u")
    assert fake.kwargs[0]["extra_body"]["thinking"] == {"type": "disabled"}


def test_llm_client_sends_anthropic_fields_through_extra_body():
    fake = FakeAnthropic([_anthropic_msg([SimpleNamespace(type="text", text="ok")])])
    result = LLMClient(_spec("anthropic", ANTHROPIC), callsite_id="krepis-test",
                       client_factory=lambda _s, _k: fake, api_key="k", thinking="high").complete(
        system="s", user_content="u")
    assert fake.payloads[0]["extra_body"] == {
        "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}
    assert result.thinking_level == "high"


def test_llm_client_with_no_level_sends_medium():
    fake = FakeOpenAI([_openai_resp("ok")])
    result = LLMClient(_spec("openrouter", EFFORT), callsite_id="krepis-test",
                       client_factory=lambda _s, _k: fake, api_key="k").complete(
        system="s", user_content="u")
    assert fake.kwargs[0]["extra_body"]["reasoning_effort"] == "medium"
    assert result.thinking_level == "medium"


def test_llm_client_without_declared_levels_sends_nothing_and_records_default():
    fake = FakeOpenAI([_openai_resp("ok")])
    result = LLMClient(ModelSpec("openrouter", "m", max_tokens=64), callsite_id="krepis-test",
                       client_factory=lambda _s, _k: fake, api_key="k").complete(
        system="s", user_content="u")
    assert "reasoning_effort" not in (fake.kwargs[0].get("extra_body") or {})
    assert result.thinking_level == "default"


def test_llm_client_refuses_an_undeclared_level_before_any_call():
    with pytest.raises(th.ThinkingLevelError, match="thinking_level_not_declared"):
        LLMClient(_spec("openrouter", EFFORT), callsite_id="krepis-test", thinking="max")


def test_llm_client_refuses_a_level_on_a_group_spec():
    spec = ModelSpec("openrouter", "low", max_tokens=64, group_primary_model="upstream")
    with pytest.raises(th.ThinkingLevelError) as exc:
        LLMClient(spec, callsite_id="krepis-test", thinking="low")
    assert exc.value.reason == "thinking_not_per_model"


# A call override must affect its payload and trace without leaking to the next call.
@pytest.mark.parametrize("method", ["complete", "structured", "complete_grounded"])
def test_each_call_can_override_thinking_without_changing_the_client(method):
    from krepis.llm import SearchOptions

    sink = ts.InMemoryTraceSink()
    text = '{"answer": "ok"}' if method == "structured" else "ok"
    fake = FakeOpenAI([_openai_resp(text), _openai_resp(text)])
    client = LLMClient(_spec("openrouter", EFFORT, "low"), callsite_id="krepis-test",
                       client_factory=lambda _s, _k: fake, api_key="k", trace_sink=sink)
    kwargs = {"system": "s", "user_content": "u"}
    if method == "structured":
        kwargs.update(schema={"type": "object"}, schema_name="answer")
    if method == "complete_grounded":
        kwargs["search"] = SearchOptions()
    call = getattr(client, method)
    first = call(**kwargs, thinking="high")
    second = call(**kwargs)
    assert [row["extra_body"]["reasoning_effort"] for row in fake.kwargs] == ["high", "low"]
    assert [first.thinking_level, second.thinking_level] == ["high", "low"]
    assert [row["krepis"]["route"]["thinking_level"] for row in sink.rows] == ["high", "low"]
    assert client.thinking_level == "low"


def test_call_level_refusal_happens_before_transport_and_does_not_change_default():
    fake = FakeOpenAI([_openai_resp("ok")])
    client = LLMClient(_spec("openrouter", EFFORT), callsite_id="krepis-test",
                       client_factory=lambda _s, _k: fake, api_key="k")
    with pytest.raises(th.ThinkingLevelError) as exc:
        client.complete(system="s", user_content="u", thinking="max")
    assert exc.value.reason == "thinking_level_not_declared"
    assert fake.kwargs == []
    assert client.complete(system="s", user_content="u").thinking_level == "medium"


def test_call_level_default_sends_no_thinking_fields():
    fake = FakeOpenAI([_openai_resp("ok")])
    client = LLMClient(_spec("openrouter", EFFORT), callsite_id="krepis-test",
                       client_factory=lambda _s, _k: fake, api_key="k")
    result = client.complete(system="s", user_content="u", thinking="default")
    assert "reasoning_effort" not in fake.kwargs[0].get("extra_body", {})
    assert result.thinking_level == "high"


def test_anthropic_call_override_reaches_the_wire_and_does_not_stick():
    fake = FakeAnthropic([_anthropic_msg([SimpleNamespace(type="text", text="ok")])
                          for _ in range(2)])
    client = LLMClient(_spec("anthropic", ANTHROPIC, "off"), callsite_id="krepis-test",
                       client_factory=lambda _s, _k: fake, api_key="k")
    assert client.complete(system="s", user_content="u", thinking="high").thinking_level == "high"
    assert client.complete(system="s", user_content="u").thinking_level == "off"
    assert fake.payloads[0]["extra_body"] == {
        "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}
    assert not fake.payloads[1].get("extra_body")


def test_streamed_call_override_is_recorded_in_the_trace():
    from tests.test_llm_streaming import _text_stream

    fake = FakeOpenAI([_text_stream(["ok"])])
    sink = ts.InMemoryTraceSink()
    client = LLMClient(_spec("openrouter", EFFORT), callsite_id="krepis-test",
                       client_factory=lambda _s, _k: fake, api_key="k", trace_sink=sink)
    result = client.complete(system="s", user_content="u", thinking="low", stream=True)
    assert result.text == "ok"
    assert result.thinking_level == "low"
    assert fake.kwargs[0]["extra_body"]["reasoning_effort"] == "low"
    assert sink.rows[0]["krepis"]["route"]["thinking_level"] == "low"


def test_transport_failure_does_not_change_the_next_calls_level():
    fake = FakeOpenAI([RuntimeError("transport failed"), _openai_resp("ok")])
    sink = ts.InMemoryTraceSink()
    client = LLMClient(_spec("openrouter", EFFORT), callsite_id="krepis-test",
                       client_factory=lambda _s, _k: fake, api_key="k", trace_sink=sink)
    with pytest.raises(RuntimeError, match="transport failed"):
        client.complete(system="s", user_content="u", thinking="low")
    assert client.complete(system="s", user_content="u").thinking_level == "medium"
    assert [row["krepis"]["route"]["thinking_level"] for row in sink.rows] == ["low", "medium"]


def test_override_first_call_keeps_the_clients_lazy_transport_cache():
    created = []

    def factory(spec, key):
        transport = FakeOpenAI([_openai_resp("ok"), _openai_resp("ok")])
        created.append(transport)
        return transport

    client = LLMClient(_spec("openrouter", EFFORT), callsite_id="krepis-test",
                       client_factory=factory, api_key="k")
    assert created == []
    client.complete(system="s", user_content="u", thinking="low")
    client.complete(system="s", user_content="u")
    assert len(created) == 1
    assert [row["extra_body"]["reasoning_effort"] for row in created[0].kwargs] == ["low", "medium"]


def test_refused_call_is_traced_with_its_requested_level():
    sink = ts.InMemoryTraceSink()
    client = LLMClient(_spec("openrouter", EFFORT), callsite_id="krepis-test",
                       api_key="k", trace_sink=sink)
    with pytest.raises(th.ThinkingLevelError):
        client.complete(system="s", user_content="u", thinking="max")
    assert len(sink.rows) == 1
    assert sink.rows[0]["krepis"]["route"]["thinking_level"] == "max"
    assert client.thinking_level == "medium"
