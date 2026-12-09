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


def test_chat_wire_entry_has_no_model_spec(chat_entry):
    with pytest.raises(ValueError, match="no ModelSpec"):
        router.resolve_native_egress_spec("native-fixture", exec_context="ec2")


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
