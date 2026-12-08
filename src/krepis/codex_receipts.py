"""Bounded A6 decoder for model evidence in a native Responses SSE stream.

Feed only bytes read from the qualified upstream's successful, uncompressed
text/event-stream response. HTTP status, content type/encoding and TLS identity
are the egress boundary's responsibility. Request model names are never input.
Only LF and CRLF framing is accepted; bare CR is refused.
The observer does not modify the stream; it retains at most one bounded event.
A completed event is necessary but not sufficient: finish only after clean EOF.
"""
from typing import cast

from .sse_receipts import SseReceiptDecoder, event_object, observed_identity


class CodexReceiptDecoder(SseReceiptDecoder):
    def _consume(self) -> None:
        if not self._event:
            return
        data = b'\n'.join(self._event)
        if data == b'[DONE]':
            if not self._completed or self._done or self._event_name is not None:
                raise ValueError("unexpected end marker")
            self._done = True
            return
        if self._completed or self._done:
            raise ValueError("data follows completed response")
        kind, event = event_object(data)
        if self._event_name is not None and self._event_name != kind:
            raise ValueError('contradictory named event')
        if kind in {'error', 'response.failed', 'response.incomplete'}:
            raise ValueError("upstream did not complete")
        response = event.get('response')
        if kind in {'response.created', 'response.in_progress', 'response.completed'}:
            if not isinstance(response, dict):
                raise ValueError("missing response metadata")
            metadata = cast(dict[str, object], response)
            if (metadata.get('status') in ('failed', 'incomplete', 'cancelled')
                    or metadata.get('error') is not None
                    or metadata.get('incomplete_details') is not None):
                raise ValueError('unsuccessful lifecycle metadata')
            observed_id = observed_identity(metadata.get('id'))
            if self._response_id is not None and observed_id != self._response_id:
                raise ValueError("conflicting response identities")
            self._response_id = observed_id
            if 'model' in metadata or kind == 'response.completed':
                model = observed_identity(metadata.get('model'))
                if self._model is not None and model != self._model:
                    raise ValueError("conflicting served models")
                self._model = model
            if kind == 'response.completed':
                if metadata.get('status') != 'completed' or metadata.get('error') is not None:
                    raise ValueError("unsuccessful completed response")
                self._completed = True
