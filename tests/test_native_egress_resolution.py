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
