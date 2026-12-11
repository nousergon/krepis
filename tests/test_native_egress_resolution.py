from types import SimpleNamespace
from pathlib import Path

import pytest

from krepis import model_registry, router


@pytest.fixture
def entry(monkeypatch):
    row = {"id": "native-fixture", "native_egress": True, "provider": "anthropic",
           "route": "egress_proxy", "status": "active", "reachable_from": ["ec2"],
           "model": "fixture", "endpoints": {"anthropic": "http://127.0.0.1:8991"},
           "params": {"max_tokens": 100}}
    monkeypatch.setattr(router, "_find_registry", lambda: "fixture")
    monkeypatch.setattr(model_registry, "load_registry", lambda path: SimpleNamespace(models={"native-fixture": row}))
    monkeypatch.setattr(router, "_probe_egress_proxy", lambda url: True)
    return row


def test_native_route_uses_only_registered_custodial_endpoint(entry):
    spec, route = router.resolve_native_egress_spec("native-fixture", exec_context="ec2")
    assert spec.transport == "anthropic"
    assert spec.base_url == "http://127.0.0.1:8991"
    assert spec.api_key_env == model_registry.EGRESS_PLACEHOLDER_ENV
    assert route["deployment_id"] == "fixture"


@pytest.mark.parametrize("field,value", [("native_egress", False), ("route", "direct"),
    ("provider", "openrouter"), ("status", "unavailable"), ("reachable_from", ["laptop"])])
def test_undeclared_or_unavailable_routes_refuse(entry, field, value):
    entry[field] = value
    with pytest.raises(ValueError):
        router.resolve_native_egress_spec("native-fixture", exec_context="ec2")


def test_proxy_failure_does_not_fall_back(entry, monkeypatch):
    monkeypatch.setattr(router, "_probe_egress_proxy", lambda url: False)
    with pytest.raises(RuntimeError):
        router.resolve_native_egress_spec("native-fixture", exec_context="ec2")


@pytest.mark.parametrize("url", ["https://provider.example", "http://127.0.0.1:123@evil.example",
    "http://127.0.0.1:8991?redirect=1", "http://127.0.0.1:8991/arbitrary"])
def test_non_loopback_or_ambiguous_endpoints_refuse(entry, url):
    entry["endpoints"]["anthropic"] = url
    with pytest.raises(ValueError):
        router.resolve_native_egress_spec("native-fixture", exec_context="ec2")


def test_native_only_model_is_excluded_from_general_models_and_groups(entry):
    registry = model_registry.Registry(Path("fixture"), {"models": [entry], "model_groups": {"low": ["native-fixture"]}})
    assert registry.live_models == {}
    assert registry.live_group_ids("low") == []


def test_anthropic_route_carries_registry_prices(entry):
    entry.update(cost_per_1m_input=3.0, cost_per_1m_output=15.0, cost_per_1m_cache_read=0.3)
    _spec, route = router.resolve_native_egress_spec("native-fixture", exec_context="ec2")
    assert route["wire"] == "anthropic"
    assert route["upstream_host"] == "api.anthropic.com"
    assert route["cache_pricing"] == {"cost_per_1m_input": 3.0, "cost_per_1m_output": 15.0,
                                      "cost_per_1m_cache_read": 0.3}


@pytest.fixture
def chat_entry(entry):
    entry.update(provider="deepseek", model="deepseek-flash", upstream_host="api.deepseek.com",
                 endpoints={"openai": "http://127.0.0.1:8990", "anthropic": "http://127.0.0.1:8971"},
                 cost_per_1m_input=0.3, cost_per_1m_output=1.2, cost_per_1m_cache_read=0.006)
    return entry


def test_chat_wire_route_is_the_openai_loopback_with_host_and_prices(chat_entry):
    _entry, route = router._native_egress_route("native-fixture", exec_context="ec2")
    assert route == {"registry_id": "native-fixture", "route": "egress_proxy", "provider": "deepseek",
                     "api_base_url": "http://127.0.0.1:8990", "deployment_id": "deepseek-flash",
                     "wire": "openai", "upstream_host": "api.deepseek.com",
                     "thinking_levels": "unknown",
                     "cache_pricing": {"cost_per_1m_input": 0.3, "cost_per_1m_output": 1.2,
                                       "cost_per_1m_cache_read": 0.006}}


def test_resolve_target_answers_the_chat_wire_route(chat_entry, monkeypatch):
    monkeypatch.setattr(model_registry, "load_registry",
                        lambda path: SimpleNamespace(models={"native-fixture": chat_entry}, groups={},
                                                     doc={}))
    got = router.resolve_target("native-fixture", exec_context="ec2")
    assert (got["kind"], got["wire"], got["upstream_host"]) == ("api", "openai", "api.deepseek.com")


def test_chat_wire_entry_gets_an_openai_spec_that_names_its_upstream(chat_entry):
    spec, route = router.resolve_native_egress_spec("native-fixture", exec_context="ec2")
    assert spec.transport == "openai"
    assert (spec.provider, spec.model, spec.base_url) == ("deepseek", "deepseek-flash", "http://127.0.0.1:8990")
    assert spec.api_key_env == model_registry.EGRESS_PLACEHOLDER_ENV
    assert spec.upstream_host == route["upstream_host"] == "api.deepseek.com"
    assert spec.registry_id == "native-fixture"


def test_chat_wire_spec_carries_declared_thinking(chat_entry):
    chat_entry["thinking"] = {"wire": "openai", "default": "high", "levels": ["off", "high"],
                              "params": {"off": {"thinking": {"type": "disabled"}},
                                         "high": {"reasoning_effort": "high"}},
                              "source": "https://example.invalid/thinking"}
    spec, _route = router.resolve_native_egress_spec("native-fixture", exec_context="ec2")
    assert isinstance(spec.thinking_levels, dict) and spec.thinking_levels["levels"] == ["off", "high"]


def test_client_sends_the_upstream_host_header_on_the_chat_wire(chat_entry, monkeypatch):
    import openai
    from krepis.llm import LLMClient

    seen = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    spec, _route = router.resolve_native_egress_spec("native-fixture", exec_context="ec2")
    LLMClient(spec, callsite_id="test.native-chat-wire")._transport_client()
    assert seen["default_headers"] == {"X-Upstream-Host": "api.deepseek.com"}
    assert seen["base_url"] == "http://127.0.0.1:8990"


def test_anthropic_native_egress_400_from_missing_upstream_header(entry):
    spec, _route = router.resolve_native_egress_spec("native-fixture", exec_context="ec2")
    assert spec.upstream_host == "api.anthropic.com"


@pytest.mark.parametrize("host", ["", "a b", "h/x", "u@h", "h:1"])
def test_spec_refuses_a_non_bare_upstream_host(host):
    from krepis.llm_config import LLMConfigError, ModelSpec

    with pytest.raises(LLMConfigError):
        ModelSpec(provider="deepseek", model="m", base_url="http://127.0.0.1:8990",
                  api_key_env="X", upstream_host=host)


@pytest.mark.parametrize("host", [None, "", "api.deepseek.com/v1", "user@api.deepseek.com", "a b"])
def test_chat_wire_entry_must_name_a_bare_upstream_host(chat_entry, host):
    if host is None:
        del chat_entry["upstream_host"]
    else:
        chat_entry["upstream_host"] = host
    with pytest.raises(ValueError, match="upstream host"):
        router._native_egress_route("native-fixture", exec_context="ec2")


def test_chat_wire_entry_without_an_openai_endpoint_refuses(chat_entry):
    chat_entry["endpoints"] = {"anthropic": "http://127.0.0.1:8971"}
    with pytest.raises(ValueError):
        router._native_egress_route("native-fixture", exec_context="ec2")


@pytest.mark.parametrize("url", ["https://api.deepseek.com", "http://10.0.0.5:8990", "http://127.0.0.1:8990/v1"])
def test_chat_wire_endpoint_must_be_a_bare_loopback(chat_entry, url):
    chat_entry["endpoints"]["openai"] = url
    with pytest.raises(ValueError):
        router._native_egress_route("native-fixture", exec_context="ec2")


def test_anthropic_client_egress_400_from_missing_upstream_header(entry, monkeypatch):
    import sys
    from krepis.llm import LLMClient

    seen = {}

    class FakeAnthropic:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    # The SDK is an optional extra, absent from the dev-only CI installation.
    # Exercise our transport construction at its SDK boundary without a call.
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=FakeAnthropic))
    spec, _route = router.resolve_native_egress_spec("native-fixture", exec_context="ec2")
    LLMClient(spec, callsite_id="test.native-messages")._transport_client()
    assert seen["default_headers"] == {"X-Upstream-Host": "api.anthropic.com"}
    assert seen["base_url"] == "http://127.0.0.1:8991"


def test_native_egress_call_to_its_own_upstream_is_not_a_fallback(chat_entry, monkeypatch):
    from krepis import llm
    from tests.test_llm import FakeOpenAI, _openai_resp

    monkeypatch.setenv("KREPIS_DLP_DISABLED", "1")
    published = []

    def publish(message, **kwargs):
        published.append(message)
        return SimpleNamespace(any_ok=True)

    monkeypatch.setattr("krepis.alerts.publish", publish)
    spec, _route = router.resolve_native_egress_spec("native-fixture", exec_context="ec2")
    fake = FakeOpenAI([_openai_resp("ok", model=chat_entry["model"])])
    result = llm.LLMClient(spec, callsite_id="test.native-primary", api_key="fixture",
                           client_factory=lambda _s, _k: fake).complete(system="s", user_content="u")
    assert result.fallback_used is False
    assert published == []


@pytest.mark.parametrize("wire", ["anthropic", "openai"])
@pytest.mark.parametrize("streaming,modes", [(False, [False]), (None, [False]), (True, [False, True])])
def test_native_egress_probe_respects_non_streaming_route(entry, wire, streaming, modes):
    from krepis import model_probe

    if wire == "openai":
        entry.update(provider="fixture-provider", upstream_host="provider.example",
                     endpoints={"openai": "http://127.0.0.1:8991"})
    if streaming is not None:
        entry["capabilities"] = {"streaming": streaming}
    entry["thinking"] = {"wire": wire, "default": "medium", "levels": ["medium"],
                         "params": {"medium": {"thinking": {"type": "adaptive"}} if wire == "anthropic"
                                    else {"reasoning_effort": "medium"}},
                         "source": "https://example.invalid/thinking"}

    class Client:
        def complete(self, **kwargs):
            # Stand in only for the billed transport. Resolution and grading are real.
            return SimpleNamespace(text="391", model="fixture", thinking_level="medium",
                                   usage=SimpleNamespace(output_tokens=3, reasoning_tokens=1))

    result = model_probe.probe_api_model("native-fixture", entry, exec_context="ec2",
                                         client_factory=lambda spec: Client())
    assert [call["stream"] for call in result.calls] == modes
    assert (result.status, result.thinking) == ("ok", "observed")
