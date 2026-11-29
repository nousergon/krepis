"""An explicitly resolved endpoint must reach the native SDK unchanged."""
import sys
from types import SimpleNamespace

import pytest

from krepis.llm import LLMClient
from krepis.llm_config import ModelSpec


@pytest.mark.parametrize("endpoint", [None, "https://messages.example.invalid"])
def test_native_sdk_honors_explicit_endpoint(monkeypatch, endpoint):
    captured = {}

    def construct(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=construct))
    client = LLMClient(ModelSpec(provider="anthropic", model="test-model", base_url=endpoint),
                       callsite_id="test.endpoint", api_key="test-placeholder", max_retries=0,
                       cost_sink=lambda row: None, trace_capture="off")
    client._transport_client()
    assert captured.get("base_url") == endpoint
    assert captured["max_retries"] == 0
    if endpoint is None:
        assert "base_url" not in captured
