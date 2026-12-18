"""Native runner for the Claude subscription CLI (``claude -p``) on a qualified route.

The Claude counterpart of codex_adapter.CodexAdapter: no selection, registry,
credential issuance or fallback lives here. Operated configuration supplies the
binary, the isolated worker, credential (``CLAUDE_CONFIG_DIR``) and work
directories, the egress URL and upstream host, model and qualification
reference. The deployment must pin/verify the binary, compel network egress and
bound OS resources; CLI flags are defense in depth, not host isolation.

The CLI runs one print-mode turn with every built-in tool, MCP server, slash
command and session file disabled, and answers in stream-json. Its base URL and
request headers travel in ``--settings`` (argv), not the environment, so a
launcher that clears the environment still routes every request through the
qualified egress, tagged with the router's execution id and this run's session
id, which the egress records as the receipt's thread. Success requires
independent transport evidence (served model and receipt) matched to that
execution and session; the requested model is never reported as served.
Process supervision and the failure report are shared (native_cli).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
import time
import uuid
from typing import Callable, Optional, cast

from .codex_adapter import ServedEvidence
from .content_dispatch import ContentResult
from .native_cli import run_supervised, validate_worker
from .workload_admission import ContentCandidate, ContentRequest

#: Fixed texts the Claude CLI prints when the subscription's usage is exhausted.
#: The subset that names the subscription's usage WINDOW explicitly (a seat limit that resets),
#: as opposed to a generic rate limit.
WINDOW_MARKERS = ("Claude AI usage limit reached",)
USAGE_LIMIT_MARKERS = (*WINDOW_MARKERS, "You've hit your limit", "rate_limit_error")


@dataclass(frozen=True)
class ClaudeSpec:
    binary: Path
    home: Path
    credential_home: Path
    workdir: Path
    model: str
    egress_url: str
    upstream_host: str
    adapter_id: str
    qualification_ref: str
    #: Fixed texts the deployment's launcher or sandbox prints on failure (see
    #: native_cli.run_supervised); only the marker is ever reported.
    diagnostic_markers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        validate_worker(binary=self.binary, home=self.home, credential_home=self.credential_home,
                        workdir=self.workdir, identities=(self.model, self.adapter_id, self.qualification_ref),
                        egress_url=self.egress_url, upstream_host=self.upstream_host,
                        diagnostic_markers=self.diagnostic_markers)


def _not_cancelled() -> bool:
    return False


class ClaudeAdapter:
    def __init__(self, spec: ClaudeSpec, *,
                 served_evidence: Callable[[str, str, float], Optional[ServedEvidence]],
                 cancelled: Callable[[], bool] = _not_cancelled,
                 session_id: Callable[[], str] = lambda: str(uuid.uuid4())) -> None:
        self.spec = spec
        self.served_evidence = served_evidence
        self.cancelled = cancelled
        self.session_id = session_id

    def command(self, request: ContentRequest, session: str) -> list[str]:
        """Translate trusted resolution into flags; the prompt travels only on stdin."""
        headers = "\n".join(f"{name}: {value}" for name, value in (
            ("X-Upstream-Host", self.spec.upstream_host),
            ("X-Router-Execution-ID", str(request.execution_id)),
            ("thread-id", session)))
        settings = {"env": {
            "ANTHROPIC_BASE_URL": self.spec.egress_url, "ANTHROPIC_CUSTOM_HEADERS": headers,
            # One physical send per execution: the egress receipt is once-only, and the
            # CLI otherwise retries a failed request up to ten times.
            "CLAUDE_CODE_MAX_RETRIES": "0",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_AUTOUPDATER": "1",
            "DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1"}}
        return [str(self.spec.binary), "-p", "--output-format", "stream-json", "--verbose",
                "--model", self.spec.model, "--session-id", session, "--no-session-persistence",
                "--tools", "", "--strict-mcp-config", "--disable-slash-commands",
                "--setting-sources", "user", "--settings", json.dumps(settings, sort_keys=True)]

    def __call__(self, request: ContentRequest, candidate: ContentCandidate,
                 content: str) -> ContentResult:
        deadline = time.monotonic() + request.timeout_seconds
        if not request.execution_id:
            raise ValueError("durably minted execution identity required")
        if os.name != "posix":
            raise ValueError("qualified POSIX worker required")
        if (candidate.adapter_id != self.spec.adapter_id
                or candidate.qualification_ref != self.spec.qualification_ref
                or candidate.execution_class != "content" or candidate.billing != "subscription"):
            raise ValueError("candidate does not match qualified native adapter")
        if len(content.encode("utf-8")) != request.input_bytes:
            raise ValueError("complete input size mismatch")
        if self.cancelled():
            raise InterruptedError("native execution cancelled")
        session = self.session_id()
        with tempfile.TemporaryDirectory(dir=self.spec.workdir) as directory:
            environment = {"PATH": "/usr/bin:/bin", "HOME": str(self.spec.home),
                           "CLAUDE_CONFIG_DIR": str(self.spec.credential_home), "TMPDIR": directory}
            with tempfile.TemporaryFile(dir=directory) as source:
                _ = source.write(content.encode("utf-8"))
                _ = source.seek(0)
                output = run_supervised(self.command(request, session), cwd=Path(directory),
                                        environment=environment, stdin=source.fileno(), deadline=deadline,
                                        cancelled=self.cancelled,
                                        markers=(*self.spec.diagnostic_markers, *USAGE_LIMIT_MARKERS))
        text = _parse(output, request.output_bytes, session)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("native execution deadline exceeded before receipt")
        if self.cancelled():
            raise InterruptedError("native execution cancelled before receipt")
        evidence = self.served_evidence(request.execution_id, session, remaining)
        if time.monotonic() >= deadline:
            raise TimeoutError("served-route evidence deadline exceeded")
        if self.cancelled():
            raise InterruptedError("native execution cancelled during receipt")
        if (evidence is None or evidence.execution_id != request.execution_id
                or evidence.thread_id != session
                or evidence.adapter_id != candidate.adapter_id
                or evidence.qualification_ref != candidate.qualification_ref):
            raise ValueError("matching served-route evidence required")
        return ContentResult(text, evidence.served_model, evidence.receipt_id)


#: Events the pinned CLI (2.1.337) writes around one print turn that report
#: state and carry neither an answer nor an effect. Measured 2026-12-08 with
#: `-p --output-format stream-json --verbose`: `active_goal` and
#: `autocompact_state` before `system/init`, then `system/status`,
#: `stream_event` deltas, `rate_limit_event` and `system/post_turn_summary`
#: around the answer. A strict parser that knew only init/assistant/result
#: refused every real turn (the Gen qualification drill, 00:48Z, line 173).
#: A turn in which the model thinks also writes `system/thinking_tokens` progress
#: frames between `system/init` and the answer: the CLI stamps them on a headless
#: stream-json turn so a consumer can see thinking progress before any reply frame.
#: The measured turn above did not think, so the list missed it, and Gen's first
#: answer that thought was refused at 2026-12-08T22:28Z (aec#14905).
#: Anything else still refuses: a `user` event (a tool result), `system/api_retry`
#: (a second send), an unknown type from a CLI that was not qualified.
INFORMATIONAL_EVENTS = frozenset({"active_goal", "autocompact_state", "stream_event", "rate_limit_event"})
INFORMATIONAL_SYSTEM = frozenset({"status", "post_turn_summary", "thinking_tokens"})


def _event_name(value: object) -> str:
    """A CLI event type or subtype for an error message: the name when it is a short
    lowercase identifier, else "other". The CLI's output is data and may hold content,
    so nothing else of it is copied into a message."""
    if isinstance(value, str) and 0 < len(value) <= 40 and all(c.islower() or c == "_" for c in value):
        return value
    return "other"


def _parse(output: bytes, limit: int, session: str) -> str:
    """The answer of one stream-json print turn that used no tool, or ValueError."""
    started = False
    result: Optional[str] = None
    for line in output.decode("utf-8", errors="strict").splitlines():
        value: object = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError("invalid native event")
        event = cast(dict[str, object], value)
        kind = event.get("type")
        if event.get("session_id") != session:
            raise ValueError("native event from another session")
        if kind in INFORMATIONAL_EVENTS or (kind == "system" and event.get("subtype") in INFORMATIONAL_SYSTEM):
            continue
        if result is not None:
            raise ValueError("event after terminal result")
        if kind == "system":
            # Only the session start; api_retry or any other notice means the turn
            # was not one clean send.
            if event.get("subtype") != "init" or started:
                # Name the subtype so the refusal says which event it was (the router
                # records this fixed-shape text); api_retry means a second upstream send.
                raise ValueError(f"unexpected or repeated native system event: {_event_name(event.get('subtype'))}")
            started = True
        elif kind == "assistant":
            message = event.get("message")
            blocks = cast(dict[str, object], message).get("content") if isinstance(message, dict) else None
            if not started or not isinstance(blocks, list) or any(
                    not isinstance(block, dict) or cast(dict[str, object], block).get("type")
                    not in {"text", "thinking", "redacted_thinking"} for block in cast(list[object], blocks)):
                raise ValueError("effectful or erroneous native message")
        elif kind == "result":
            answer = event.get("result")
            if (event.get("subtype") != "success" or event.get("is_error") is not False
                    or not isinstance(answer, str) or not started):
                raise ValueError("unsuccessful native result")
            result = answer
        else:
            raise ValueError(f"unsupported or failed native event: {_event_name(kind)}")
    if result is None or not result.strip() or len(result.encode("utf-8")) > limit:
        raise ValueError("incomplete or oversized native result")
    return result
