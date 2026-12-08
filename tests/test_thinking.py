"""Thinking levels (aec#15760): declared per model, chosen per call, translated once.

The registry declares each model's ordered levels and the request-body fields
each level sends; :func:`krepis.thinking.select` is the one translation. These
tests pin one mapping per provider shape, every refusal reason, and the
default, which sends nothing.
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


# ── the default sends nothing ─────────────────────────────────────────────


@pytest.mark.parametrize("level", [None, "default"])
def test_default_sends_nothing_and_records_the_declared_default(level):
    assert th.select(th.parse(GEMINI), level, wire="openai") == ("medium", {})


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


def test_resolve_target_without_a_level_sends_nothing(chat_entry):
    assert router.resolve_target("chat-fixture", exec_context="ec2")["thinking"] == {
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


def test_llm_client_default_sends_nothing_and_records_default():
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
