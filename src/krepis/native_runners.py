"""The native runner kinds, one row each: the single place a CLI family is named.

A deployment row names a runner kind (``codex``, ``claude``); this table maps
that kind to its spec and adapter (the CLI invocation and output grammar), the
egress receipt decoder for its provider's response stream, and the response path
the egress must decode. Operators and the egress select by kind from here, so a
new CLI family is one row plus its runner, never a fork of the caller.
"""
from __future__ import annotations

from dataclasses import dataclass
from .anthropic_receipts import AnthropicReceiptDecoder
from .claude_adapter import USAGE_LIMIT_MARKERS as CLAUDE_USAGE_LIMIT_MARKERS
from .claude_adapter import ClaudeAdapter, ClaudeSpec
from .codex_adapter import USAGE_LIMIT_MARKERS as CODEX_USAGE_LIMIT_MARKERS
from .codex_adapter import CodexAdapter, CodexSpec
from .codex_receipts import CodexReceiptDecoder
from .sse_receipts import SseReceiptDecoder


@dataclass(frozen=True)
class NativeRunner:
    kind: str
    spec: type[CodexSpec] | type[ClaudeSpec]
    adapter: type[CodexAdapter] | type[ClaudeAdapter]
    decoder: type[SseReceiptDecoder]
    response_path: str
    usage_limit_markers: tuple[str, ...]


RUNNERS: dict[str, NativeRunner] = {runner.kind: runner for runner in (
    NativeRunner("codex", CodexSpec, CodexAdapter, CodexReceiptDecoder,
                 "/backend-api/codex/responses", CODEX_USAGE_LIMIT_MARKERS),
    NativeRunner("claude", ClaudeSpec, ClaudeAdapter, AnthropicReceiptDecoder,
                 "/v1/messages?beta=true", CLAUDE_USAGE_LIMIT_MARKERS),
)}


def for_response_path(path: str) -> NativeRunner:
    """The runner whose CLI posts to exactly ``path``: the egress picks its receipt
    decoder by the one response path its instance serves."""
    matches = [row for row in RUNNERS.values() if row.response_path == path]
    if len(matches) != 1:
        raise ValueError("no native runner posts to this response path")
    return matches[0]


def runner(kind: str) -> NativeRunner:
    """The runner for ``kind``, or ValueError naming the known kinds."""
    try:
        return RUNNERS[kind]
    except KeyError:
        raise ValueError("unknown native runner kind; known: " + ", ".join(sorted(RUNNERS))) from None
