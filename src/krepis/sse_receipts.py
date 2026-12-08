"""Bounded framing for model evidence in a native upstream's SSE response.

The shared half of every native receipt decoder: LF/CRLF event framing, event and
stream bounds, closed-after-failure, and the observed (served model, response id)
pair a completed stream must yield. A provider's decoder adds only ``_consume``,
which reads one framed event and sets ``_model``, ``_response_id``, ``_completed``
and ``_done``. Feed only bytes read from the qualified upstream's successful,
uncompressed text/event-stream response; finish only after clean EOF.
"""
import json
from typing import Optional, cast


def unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate response field")
        result[key] = value
    return result


def reject_constant(value: str) -> None:
    raise ValueError("nonfinite response constant")


def observed_identity(value: object) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 512 or any(ord(c) < 32 for c in value):
        raise ValueError("missing or invalid observed identity")
    return value


def event_object(data: bytes) -> tuple[str, dict[str, object]]:
    """One SSE event's JSON object and its ``type``: duplicate fields and
    non-finite constants are refused, so a stream cannot hide a second identity."""
    raw: object = json.loads(data.decode('utf-8'), object_pairs_hook=unique_fields,
                             parse_constant=reject_constant)
    if not isinstance(raw, dict):
        raise ValueError("stream event must be an object")
    event = cast(dict[str, object], raw)
    kind = event.get('type')
    if not isinstance(kind, str):
        raise ValueError("missing stream event type")
    return kind, event


class SseReceiptDecoder:
    def __init__(self, *, max_event_bytes: int = 262_144, max_total_bytes: int = 2_097_152) -> None:
        if (type(max_event_bytes) is not int or type(max_total_bytes) is not int
                or not 1 <= max_event_bytes <= max_total_bytes <= 16_777_216):
            raise ValueError("bounded stream limits required")
        self.max_event_bytes = max_event_bytes
        self.max_total_bytes = max_total_bytes
        self._buffer = bytearray()
        self._event: list[bytes] = []
        self._event_name: Optional[str] = None
        self._event_bytes = 0
        self._total = 0
        self._failed = False
        self._finished = False
        self._done = False
        self._model: Optional[str] = None
        self._response_id: Optional[str] = None
        self._completed = False

    def _consume(self) -> None:
        raise NotImplementedError

    def feed(self, chunk: bytes) -> None:
        if self._failed or self._finished:
            raise ValueError("receipt decoder is closed")
        try:
            self._total += len(chunk)
            if self._total > self.max_total_bytes:
                raise ValueError("response exceeds receipt stream bound")
            # Iterate lines without retaining a caller-supplied oversized event.
            offset = 0
            while offset < len(chunk):
                newline = chunk.find(b'\n', offset)
                end = newline + 1 if newline >= 0 else len(chunk)
                if self._event_bytes + len(self._buffer) + end - offset > self.max_event_bytes:
                    raise ValueError("response exceeds receipt event bound")
                self._buffer.extend(chunk[offset:end])
                offset = end
                if not self._buffer.endswith(b'\n'):
                    continue
                line = bytes(self._buffer[:-1]).removesuffix(b'\r')
                if b'\r' in line:
                    raise ValueError('bare CR framing is unsupported')
                self._event_bytes += len(self._buffer)
                self._buffer.clear()
                if not line:
                    self._consume()
                    self._event.clear()
                    self._event_bytes = 0
                    self._event_name = None
                elif line.startswith(b'data:'):
                    data = line[5:]
                    self._event.append(data[1:] if data.startswith(b' ') else data)
                elif line.startswith(b'event:'):
                    name = line[6:].removeprefix(b' ').decode('utf-8')
                    if self._event_name is not None and name != self._event_name:
                        raise ValueError('conflicting event names')
                    self._event_name = name
                elif not (line.startswith(b':') or line.startswith(b'id:')):
                    raise ValueError("unsupported event stream field")
        except (ValueError, UnicodeError):
            self._failed = True
            self._buffer.clear()
            self._event.clear()
            raise ValueError("invalid native receipt stream") from None

    def finish(self) -> tuple[str, str]:
        """Called after clean upstream EOF, never on disconnect or read failure."""
        self._finished = True
        if (self._failed or self._buffer or self._event or not self._completed
                or self._model is None or self._response_id is None):
            raise ValueError("complete observed response identity required")
        return self._model, self._response_id
