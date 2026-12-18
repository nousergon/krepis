"""The native runner kinds, one row each: the single place a CLI family is named.

A deployment row names a runner kind (``codex``, ``claude``); this table maps
that kind to its spec and adapter (the CLI invocation and output grammar), the
egress receipt decoder for its provider's response stream, and the response path
the egress must decode. Operators and the egress select by kind from here, so a
new CLI family is one row plus its runner, never a fork of the caller.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, Optional, Protocol, TypeVar, Union

from .anthropic_receipts import AnthropicReceiptDecoder
from .claude_adapter import USAGE_LIMIT_MARKERS as CLAUDE_USAGE_LIMIT_MARKERS
from .claude_adapter import WINDOW_MARKERS as CLAUDE_WINDOW_MARKERS
from .claude_adapter import ClaudeAdapter, ClaudeSpec
from .codex_adapter import USAGE_LIMIT_MARKERS as CODEX_USAGE_LIMIT_MARKERS
from .codex_adapter import WINDOW_MARKERS as CODEX_WINDOW_MARKERS
from .codex_adapter import CodexAdapter, CodexSpec, ServedEvidence
from .codex_receipts import CodexReceiptDecoder
from .content_dispatch import ContentResult
from .sse_receipts import SseReceiptDecoder
from .workload_admission import ContentCandidate, ContentRequest

NativeSpec = Union[CodexSpec, ClaudeSpec]
_Spec = TypeVar("_Spec", CodexSpec, ClaudeSpec)
_SpecIn = TypeVar("_SpecIn", bound=NativeSpec, contravariant=True)


class NativeAdapter(Protocol):
    def __call__(self, request: ContentRequest, candidate: ContentCandidate,
                 content: str) -> ContentResult: ...


class _AdapterFactory(Protocol[_SpecIn]):
    def __call__(self, spec: _SpecIn, *,
                 served_evidence: Callable[[str, str, float], Optional[ServedEvidence]],
                 cancelled: Callable[[], bool]) -> NativeAdapter: ...


@dataclass(frozen=True)
class NativeRunner(Generic[_Spec]):
    kind: str
    spec: type[_Spec]
    adapter: _AdapterFactory[_Spec]
    decoder: type[SseReceiptDecoder]
    response_path: str
    usage_limit_markers: tuple[str, ...]
    #: The subset of usage_limit_markers that names the seat's usage window; the adapter owns it.
    window_markers: tuple[str, ...]

    def build(self, spec: NativeSpec, *,
              served_evidence: Callable[[str, str, float], Optional[ServedEvidence]],
              cancelled: Callable[[], bool]) -> NativeAdapter:
        """This row's adapter for ``spec``; a spec of another family is refused."""
        if not isinstance(spec, self.spec):
            raise ValueError("spec does not belong to native runner " + self.kind)
        return self.adapter(spec, served_evidence=served_evidence, cancelled=cancelled)


AnyRunner = Union[NativeRunner[CodexSpec], NativeRunner[ClaudeSpec]]

RUNNERS: dict[str, AnyRunner] = {runner.kind: runner for runner in (
    NativeRunner(kind="codex", spec=CodexSpec, adapter=CodexAdapter, decoder=CodexReceiptDecoder,
                 response_path="/backend-api/codex/responses", usage_limit_markers=CODEX_USAGE_LIMIT_MARKERS, window_markers=CODEX_WINDOW_MARKERS),
    NativeRunner(kind="claude", spec=ClaudeSpec, adapter=ClaudeAdapter, decoder=AnthropicReceiptDecoder,
                 response_path="/v1/messages?beta=true", usage_limit_markers=CLAUDE_USAGE_LIMIT_MARKERS, window_markers=CLAUDE_WINDOW_MARKERS),
)}


def for_spec(spec: NativeSpec) -> AnyRunner:
    """The one runner registered for ``spec``'s family."""
    matches = [row for row in RUNNERS.values() if type(spec) is row.spec]
    if len(matches) != 1:
        raise ValueError("no native runner is registered for this spec")
    return matches[0]


def for_response_path(path: str) -> AnyRunner:
    """The runner whose CLI posts to exactly ``path``: the egress picks its receipt
    decoder by the one response path its instance serves."""
    matches = [row for row in RUNNERS.values() if row.response_path == path]
    if len(matches) != 1:
        raise ValueError("no native runner posts to this response path")
    return matches[0]


def runner(kind: str) -> AnyRunner:
    """The runner for ``kind``, or ValueError naming the known kinds."""
    try:
        return RUNNERS[kind]
    except KeyError:
        raise ValueError("unknown native runner kind; known: " + ", ".join(sorted(RUNNERS))) from None
