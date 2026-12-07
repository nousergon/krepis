"""Bounded decoder for model evidence in a native Anthropic Messages SSE stream.

The Messages stream names its served model and message id once, in
``message_start``; ``message_delta`` carries the stop reason and ``message_stop``
ends the message. A completed message is necessary but not sufficient: finish
only after clean EOF. An ``error`` event, a stop reason other than a finished
text turn, or data after ``message_stop`` refuses the stream. Framing, bounds and
the (served model, response id) result are shared with every native decoder
(sse_receipts.SseReceiptDecoder). Request model names are never input.
"""
from typing import Optional, cast

from .sse_receipts import SseReceiptDecoder, event_object, observed_identity

#: A text turn that ended normally. tool_use, pause_turn and refusal are not a
#: finished answer for a content worker whose tools are disabled.
FINISHED_STOP_REASONS = frozenset({"end_turn", "max_tokens", "stop_sequence"})
_STREAM_EVENTS = frozenset({"ping", "content_block_start", "content_block_delta", "content_block_stop"})


class AnthropicReceiptDecoder(SseReceiptDecoder):
    _stop_reason: Optional[str] = None

    def _consume(self) -> None:
        if not self._event:
            return
        if self._completed:
            raise ValueError("data follows completed message")
        kind, event = event_object(b'\n'.join(self._event))
        if self._event_name is not None and self._event_name != kind:
            raise ValueError('contradictory named event')
        if kind == 'error':
            raise ValueError("upstream did not complete")
        if kind == 'message_start':
            message = event.get('message')
            if self._response_id is not None or not isinstance(message, dict):
                raise ValueError("one message_start with metadata required")
            metadata = cast(dict[str, object], message)
            self._response_id = observed_identity(metadata.get('id'))
            self._model = observed_identity(metadata.get('model'))
        elif self._response_id is None:
            raise ValueError("message_start must come first")
        elif kind == 'message_delta':
            delta = event.get('delta')
            reason = cast(dict[str, object], delta).get('stop_reason') if isinstance(delta, dict) else None
            if reason is not None:
                if not isinstance(reason, str) or self._stop_reason is not None:
                    raise ValueError("invalid stop reason")
                self._stop_reason = reason
        elif kind == 'message_stop':
            if self._stop_reason not in FINISHED_STOP_REASONS:
                raise ValueError("message did not finish a text turn")
            self._completed = True
            self._done = True
        elif kind not in _STREAM_EVENTS:
            raise ValueError("unsupported message event")
