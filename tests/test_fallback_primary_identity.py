"""Deployment names and their own upstream IDs both identify the primary."""

from types import SimpleNamespace

import pytest

from krepis import llm, router
from krepis.llm import LLMClient
from tests.test_llm import FakeOpenAI, _openai_resp


@pytest.fixture
def resolved_deployment(monkeypatch):
    route = {
        "schema_version": router.RESOLVE_SCHEMA_VERSION,
        "provider": "litellm", "route": "litellm_proxy",
        "api_base_url": "https://router.example.invalid:8443",
        "deployment_id": "low-primary-fixture", "wire_addressing": "deployment",
        "auth_token_type": "litellm_master_key", "group": "low",
        "registry_id": "primary-fixture", "primary_registry_id": "primary-fixture",
        "primary_model": "vendor/primary-model", "params": {"max_tokens": 64},
        "capabilities": {},
    }
    monkeypatch.setattr(router, "resolve_model_structured", lambda *args, **kwargs: route)
    monkeypatch.setattr(llm, "served_model_for_deployment",
                        lambda name: {"low-primary-fixture": "vendor/primary-model"}.get(name))
    monkeypatch.setattr(llm, "_fallback_state", {})
    monkeypatch.setenv("KREPIS_DLP_DISABLED", "1")
    published = []

    def publish(message, **kwargs):
        published.append((message, kwargs))
        return SimpleNamespace(any_ok=True)

    monkeypatch.setattr("krepis.alerts.publish", publish)
    spec, _route = router.resolve_model_spec("primary-fixture", exec_context="lambda")
    return spec, published


@pytest.mark.parametrize("served", ["low-primary-fixture", "vendor/primary-model"],
                         ids=["litellm-echo", "native-egress-upstream"])
def test_deployment_addressed_call_to_its_own_upstream_is_not_a_fallback(
    resolved_deployment, served,
):
    spec, published = resolved_deployment
    fake = FakeOpenAI([_openai_resp("ok", model=served)])
    result = LLMClient(spec, callsite_id="test.primary-identity", api_key="fixture",
                       client_factory=lambda _s, _k: fake).complete(system="s", user_content="u")
    assert result.model == "vendor/primary-model"
    assert result.served_deployment == served
    assert result.fallback_used is False
    assert published == []
    assert spec.primary_upstream_model == "vendor/primary-model"


def test_deployment_addressed_call_to_a_different_upstream_still_alerts(resolved_deployment):
    spec, published = resolved_deployment
    fake = FakeOpenAI([_openai_resp("ok", model="vendor/fallback-model")])
    result = LLMClient(spec, callsite_id="test.primary-identity", api_key="fixture",
                       client_factory=lambda _s, _k: fake).complete(system="s", user_content="u")
    assert result.fallback_used is True
    assert result.served_deployment == "vendor/fallback-model"
    assert len(published) == 1
    assert "serving from a fallback" in published[0][0]
    assert "vendor/fallback-model" in published[0][0]


def test_another_deployment_sharing_the_upstream_is_still_a_fallback(
    resolved_deployment, monkeypatch,
):
    spec, published = resolved_deployment
    monkeypatch.setattr(llm, "served_model_for_deployment", lambda name: "vendor/primary-model")
    fake = FakeOpenAI([_openai_resp("ok", model="low-other-fixture")])
    result = LLMClient(spec, callsite_id="test.primary-identity", api_key="fixture",
                       client_factory=lambda _s, _k: fake).complete(system="s", user_content="u")
    assert result.model == "vendor/primary-model"
    assert result.fallback_used is True
    assert len(published) == 1
