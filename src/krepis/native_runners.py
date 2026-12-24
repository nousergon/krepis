"""The native runner kinds, one row each: the single place a CLI family is named.

The table maps a runner kind (``codex``, ``claude``) to the response path its CLI
posts to and the receipt decoder for its provider's response stream. The egress
selects by path from here, so a new CLI family is one row.
"""
from __future__ import annotations

from dataclasses import dataclass

from .anthropic_receipts import AnthropicReceiptDecoder
from .codex_receipts import CodexReceiptDecoder
from .sse_receipts import SseReceiptDecoder


@dataclass(frozen=True)
class NativeRunner:
    kind: str
    decoder: type[SseReceiptDecoder]
    response_path: str


RUNNERS = (
    NativeRunner(kind="codex", decoder=CodexReceiptDecoder, response_path="/backend-api/codex/responses"),
    NativeRunner(kind="claude", decoder=AnthropicReceiptDecoder, response_path="/v1/messages?beta=true"),
)


def for_response_path(path: str) -> NativeRunner:
    """The runner whose CLI posts to exactly ``path``: the egress picks its receipt
    decoder by the one response path its instance serves."""
    matches = [row for row in RUNNERS if row.response_path == path]
    if len(matches) != 1:
        raise ValueError("no native runner posts to this response path")
    return matches[0]
