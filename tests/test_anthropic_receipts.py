"""The Anthropic Messages stream yields observed model and message id, or refuses."""
import json

import pytest
from krepis.anthropic_receipts import AnthropicReceiptDecoder


def sse(kind, named=True, **body):
    return ((f"event: {kind}\n" if named else "") + "data: " + json.dumps({"type": kind, **body}) + "\n\n").encode()


START = sse("message_start", message={"id": "msg_1", "model": "served", "content": []})
BODY = (sse("content_block_start", index=0, content_block={"type": "text", "text": ""})
        + sse("ping") + sse("content_block_delta", index=0, delta={"type": "text_delta", "text": "hi"})
        + sse("content_block_stop", index=0))
DELTA = sse("message_delta", delta={"stop_reason": "end_turn"}, usage={"output_tokens": 1})
STOP = sse("message_stop")


def test_chunked_stream_returns_observed_model_and_message():
    parser = AnthropicReceiptDecoder()
    for byte in START + BODY + DELTA + STOP:
        parser.feed(bytes([byte]))
    assert parser.finish() == ("served", "msg_1")


@pytest.mark.parametrize("data", [
    b"",
    START + BODY,
    START + BODY + STOP,
    START + BODY + sse("message_delta", delta={"stop_reason": "tool_use"}) + STOP,
    START + sse("error", error={"type": "overloaded_error"}),
    START + BODY + DELTA + STOP + sse("ping"),
    BODY + START + DELTA + STOP,
    START + START + DELTA + STOP,
    sse("message_start", message={"id": "", "model": "served"}) + DELTA + STOP,
    sse("message_start", message={"id": "msg_1"}) + DELTA + STOP,
    START + sse("unknown_event") + DELTA + STOP,
    START + DELTA + DELTA + STOP,
    b"event: message_stop\n" + START + DELTA + STOP,
])
def test_incomplete_failed_or_malformed_stream_is_not_a_receipt(data):
    parser = AnthropicReceiptDecoder()
    with pytest.raises(ValueError):
        parser.feed(data)
        parser.finish()


def test_duplicate_model_field_refused():
    parser = AnthropicReceiptDecoder()
    with pytest.raises(ValueError):
        parser.feed(b'data: {"type":"message_start","message":{"id":"m","model":"a","model":"b"}}\n\n')
