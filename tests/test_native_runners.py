"""The egress picks its receipt decoder by the one response path that it serves."""
from __future__ import annotations

import pytest

from krepis.anthropic_receipts import AnthropicReceiptDecoder
from krepis.codex_receipts import CodexReceiptDecoder
from krepis.native_runners import for_response_path


def test_egress_selects_the_decoder_by_its_one_response_path() -> None:
    assert for_response_path("/backend-api/codex/responses").decoder is CodexReceiptDecoder
    assert for_response_path("/v1/messages?beta=true").decoder is AnthropicReceiptDecoder
    with pytest.raises(ValueError, match="response path"):
        for_response_path("/v1/messages")
