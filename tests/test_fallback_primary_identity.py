"""Proxy evidence identifies the primary independently of response names."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from krepis import llm, router
from krepis.llm import LLMClient
from tests.test_llm import FakeOpenAI, _openai_resp, fallback_marker  # noqa: F401


@pytest.fixture
def resolved_deployment(monkeypatch, fallback_marker):
    route = {
        "schema_version": router.RESOLVE_SCHEMA_VERSION,
        "provider": "litellm", "route": "litellm_proxy",
        "api_base_url": "https://router.example.invalid:8443",
        "deployment_id": "low-primary-fixture", "wire_addressing": "deployment",
        "auth_token_type": "litellm_master_key", "group": "low",
        "registry_id": "primary-fixture", "primary_registry_id": "primary-fixture",
        "primary_deployment_id": "opaque-primary",
        "primary_model": "vendor/primary-model", "params": {"max_tokens": 64},
        "capabilities": {"streaming": True},
    }
    monkeypatch.setattr(router, "resolve_model_structured", lambda *args, **kwargs: route)
    monkeypatch.setattr(llm, "served_model_for_deployment",
                        lambda name: {"low-primary-fixture": "vendor/primary-model"}.get(name))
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
    fake = FakeOpenAI([_openai_resp("ok", model=served, headers={"x-litellm-model-id": "opaque-primary"})])
    result = LLMClient(spec, callsite_id="test.primary-identity", api_key="fixture",
                       client_factory=lambda _s, _k: fake).complete(system="s", user_content="u")
    assert result.model == "vendor/primary-model"
    assert result.served_deployment == served
    assert result.fallback_used is False
    assert published == []
    assert spec.primary_deployment_id == "opaque-primary"


def test_deployment_addressed_call_to_a_different_upstream_still_alerts(resolved_deployment):
    spec, published = resolved_deployment
    fake = FakeOpenAI([_openai_resp("ok", model="vendor/fallback-model",
                                     headers={"x-litellm-attempted-fallbacks": "1"})])
    result = LLMClient(spec, callsite_id="test.primary-identity", api_key="fixture",
                       client_factory=lambda _s, _k: fake).complete(system="s", user_content="u")
    assert result.fallback_used is True
    assert result.served_deployment == "vendor/fallback-model"
    assert len(published) == 1
    assert "FALLBACK ENGAGED" in published[0][0]
    assert "vendor/fallback-model" in published[0][0]


def test_another_deployment_sharing_the_upstream_is_still_a_fallback(
    resolved_deployment, monkeypatch,
):
    spec, published = resolved_deployment
    monkeypatch.setattr(llm, "served_model_for_deployment", lambda name: "vendor/primary-model")
    fake = FakeOpenAI([_openai_resp("ok", model="low-other-fixture",
                                     headers={"x-litellm-model-id": "opaque-backup"})])
    result = LLMClient(spec, callsite_id="test.primary-identity", api_key="fixture",
                       client_factory=lambda _s, _k: fake).complete(system="s", user_content="u")
    assert result.model == "vendor/primary-model"
    assert result.fallback_used is True
    assert len(published) == 1


def test_transport_without_headers_reports_unknown_and_leaves_episode_alone(resolved_deployment):
    spec, published = resolved_deployment
    fake = FakeOpenAI([
        _openai_resp("ok", model="vendor/fallback-model",
                     headers={"x-litellm-attempted-fallbacks": "1"}),
        _openai_resp("ok", model="vendor/primary-model"),
        _openai_resp("ok", model="vendor/fallback-model",
                     headers={"x-litellm-attempted-fallbacks": "1"}),
    ])
    client = LLMClient(spec, callsite_id="test.primary-identity", api_key="fixture",
                       client_factory=lambda _s, _k: fake)
    assert client.complete(system="s", user_content="u").fallback_used is True
    raw_completions = fake.chat.completions
    fake.chat.completions = MagicMock()
    fake.chat.completions.create = fake._create
    assert client.complete(system="s", user_content="u").fallback_used is None
    fake.chat.completions = raw_completions
    assert client.complete(system="s", user_content="u").fallback_used is True
    assert len(published) == 1


@pytest.mark.parametrize("stream", [False, True])
def test_openai_sdk_preserves_proxy_headers_on_chat_completions(resolved_deployment, stream):
    import json

    import httpx
    from openai import OpenAI

    spec, published = resolved_deployment
    body = {"id": "completion", "created": 123, "model": "vendor/primary-model"}
    headers = {
        "X-LiteLLM-Attempted-Fallbacks": "1",
        "X-LiteLLM-Model-Group": "low-backup-fixture",
        "X-LiteLLM-Model-ID": "opaque-backup",
    }

    def respond(request):
        if not stream:
            return httpx.Response(200, headers=headers, json={
                **body,
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                             "finish_reason": "stop"}],
            })
        chunks = [
            {**body, "object": "chat.completion.chunk",
             "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]},
            {**body, "object": "chat.completion.chunk", "choices": [],
             "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}},
        ]
        return httpx.Response(
            200,
            headers={**headers, "Content-Type": "text/event-stream"},
            text="".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
            + "data: [DONE]\n\n",
        )

    transport = httpx.MockTransport(respond)
    with OpenAI(api_key="fixture", base_url=spec.base_url,
                http_client=httpx.Client(transport=transport)) as sdk:
        client = LLMClient(spec, callsite_id="test.primary-identity", api_key="fixture",
                           client_factory=lambda _s, _k: sdk)
        result = client.complete(system="s", user_content="u", stream=stream)

    assert result.text == "ok"
    assert result.model == "vendor/primary-model"
    assert result.fallback_used is True
    assert "low-backup-fixture" in published[0][0]
