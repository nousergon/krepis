"""Run a router-resolved Cursor subscription as the calling lane's OS user.

No login, sudo, credential lookup, provider fallback or retry happens here.
The operator starts the caller as the signed-in lane user. Supervision and
capture bounds are shared with the other subscription CLIs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Callable, Dict, List, Mapping, Optional, cast

from .native_cli import run_supervised

_AUTH = ("Please sign in", "Not authenticated", "Authentication required", "not logged in")
_RATE = ("Rate limit", "rate limit", "usage limit", "quota exceeded")


@dataclass(frozen=True)
class AgentResult:
    status: str
    reason: Optional[str] = None
    text: str = ""
    usage: Dict[str, int] = field(default_factory=dict)
    usage_unknown: bool = True
    elapsed_ms: int = 0


def _failure(text: str) -> str:
    if any(marker in text for marker in _AUTH):
        return "authentication_required"
    if any(marker in text for marker in _RATE):
        return "rate_limited"
    return "agent_failed"


def parse_result(stdout: bytes) -> AgentResult:
    """Interpret one bounded Cursor JSON result, never retaining error content."""
    try:
        raw: object = json.loads(stdout)
        if not isinstance(raw, dict):
            raise ValueError("not an object")
        doc = cast("Dict[str, object]", raw)
        if doc.get("is_error") or doc.get("type") == "error" or doc.get("subtype") in ("error", "error_during_execution"):
            return AgentResult("fail", _failure(str(doc.get("result", doc.get("error", "")))))
        text = doc.get("result")
        if not isinstance(text, str):
            raise ValueError("no result text")
        usage_raw = doc.get("usage")
        usage: Dict[str, int] = {}
        if usage_raw is not None:
            if not isinstance(usage_raw, dict):
                raise ValueError("invalid usage")
            fields = cast("Dict[str, object]", usage_raw)
            for key in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                if key in fields:
                    value = fields[key]
                    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                        raise ValueError("invalid token count")
                    usage[key] = value
        return AgentResult("ok", text=text, usage=usage, usage_unknown=not bool(usage))
    except (ValueError, UnicodeDecodeError):
        return AgentResult("fail", "agent_output_unreadable")


def run_resolved(answer: Mapping[str, object], prompt: str, *, cwd: Optional[Path] = None,
                 deadline_s: float = 300.0,
                 run: Optional[Callable[[List[str], bytes, float], bytes]] = None) -> AgentResult:
    """Execute the registry argv, preserving its model and prompt channel."""
    if answer.get("kind") != "agent" or answer.get("provider") != "cursor" or answer.get("prompt") != "arg":
        raise ValueError("Cursor runner requires a resolved Cursor agent with an argument prompt")
    raw_argv = answer.get("argv")
    if not isinstance(raw_argv, list) or not raw_argv or not all(isinstance(a, str) for a in cast("List[object]", raw_argv)):
        raise ValueError("resolved argv required")
    argv = [*cast("List[str]", raw_argv), prompt]
    started = time.monotonic()
    try:
        if run is not None:
            stdout = run(argv, b"", deadline_s)
        else:
            with tempfile.TemporaryDirectory() as work, tempfile.TemporaryFile() as stdin:
                stdout = run_supervised(argv, cwd=cwd or Path(work), environment=dict(os.environ),
                                        stdin=stdin.fileno(), deadline=started + deadline_s,
                                        cancelled=lambda: False, markers=(*_AUTH, *_RATE))
        result = parse_result(stdout)
    except FileNotFoundError:
        result = AgentResult("unavailable", "cli_not_installed")
    except (RuntimeError, TimeoutError, ValueError, InterruptedError) as exc:
        # run_supervised includes only fixed markers, never raw stderr.
        result = AgentResult("fail", _failure(str(exc)))
    from dataclasses import replace
    return replace(result, elapsed_ms=int((time.monotonic() - started) * 1000))
