"""An explicitly resolved endpoint must reach the native SDK unchanged."""
import sys
from types import SimpleNamespace

import pytest

from krepis.llm import LLMClient
from krepis.llm_config import LLMConfigError, ModelSpec


@pytest.mark.parametrize("endpoint", [None, "https://messages.example.invalid"])
def test_native_sdk_honors_explicit_endpoint(monkeypatch, endpoint):
    captured = {}

    def construct(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=construct))
    client = LLMClient(ModelSpec(provider="anthropic", model="test-model", base_url=endpoint, upstream_host="messages.example"),
                       callsite_id="test.endpoint", api_key="test-placeholder", max_retries=0,
                       cost_sink=lambda row: None, trace_capture="off")
    client._transport_client()
    assert captured.get("base_url") == endpoint
    assert captured["max_retries"] == 0
    assert captured["default_headers"] == {"X-Upstream-Host": "messages.example"}


@pytest.mark.parametrize("host", ["", "a b", "h/x", "u@h", "h:1"])
def test_a_spec_refuses_an_upstream_host_that_is_not_a_bare_name(host):
    with pytest.raises(LLMConfigError):
        ModelSpec(provider="anthropic", model="test-model", upstream_host=host)
