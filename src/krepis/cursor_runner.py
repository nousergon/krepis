"""Run a router-resolved Cursor subscription as the calling lane's OS user.

No login, sudo, credential lookup, provider fallback or retry happens here.
The operator starts the caller as the signed-in lane user. Supervision and
capture bounds are shared with the other subscription CLIs.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, cast

from .native_cli import run_supervised

_AUTH = ("Please sign in", "Not authenticated", "Authentication required", "not logged in")
# Subscription calls use the CLI default service and the lane user's saved login.
_CREDENTIAL_OVERRIDES = frozenset((
    "CURSOR_API_KEY", "GROK_BUILD_API_KEY", "CURSOR_AUTH_TOKEN",
    "CURSOR_TOKEN_COMMAND", "CURSOR_API_ENDPOINT", "CURSOR_WEBSITE_URL",
))
_RATE = ("Rate limit", "rate limit", "usage limit", "quota exceeded")


@dataclass(frozen=True)
class AgentResult:
    status: str
    reason: str | None = None
    text: str = ""
    usage: dict[str, int] = field(default_factory=dict)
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
            raise TypeError("not an object")
        doc = cast("dict[str, object]", raw)
        if doc.get("is_error") or doc.get("type") == "error" or doc.get("subtype") in ("error", "error_during_execution"):
            return AgentResult("fail", _failure(str(doc.get("result", doc.get("error", "")))))
        text = doc.get("result")
        if not isinstance(text, str):
            raise TypeError("no result text")
        usage_raw = doc.get("usage")
        usage: dict[str, int] = {}
        if usage_raw is not None:
            if not isinstance(usage_raw, dict):
                raise ValueError("invalid usage")
            fields = cast("dict[str, object]", usage_raw)
            for key in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                if key in fields:
                    value = fields[key]
                    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                        raise ValueError("invalid token count")
                    usage[key] = value
        return AgentResult("ok", text=text, usage=usage, usage_unknown=not bool(usage))
    except (TypeError, ValueError, UnicodeDecodeError):
        return AgentResult("fail", "agent_output_unreadable")


def run_resolved(answer: Mapping[str, object], prompt: str, *, cwd: Path | None = None,
                 deadline_s: float = 300.0,
                 run: Callable[[list[str], bytes, float], bytes] | None = None) -> AgentResult:
    """Execute the registry argv, preserving its model and prompt channel."""
    if answer.get("kind") != "agent" or answer.get("provider") != "cursor" or answer.get("prompt") != "arg":
        raise ValueError("Cursor runner requires a resolved Cursor agent with an argument prompt")
    raw_argv = answer.get("argv")
    if not isinstance(raw_argv, list) or not raw_argv or not all(isinstance(a, str) for a in cast("list[object]", raw_argv)):
        raise ValueError("resolved argv required")
    argv = list(cast("list[str]", raw_argv))
    if prompt.startswith("-"):
        # Keep option-like prompts positional.
        argv.extend(("--", prompt))
    else:
        # Cursor's headless form puts its prompt immediately after --print.
        prompt_index = next((i + 1 for i, arg in enumerate(argv[1:], start=1)
                             if arg in ("-p", "--print")), len(argv))
        argv.insert(prompt_index, prompt)
    started = time.monotonic()
    try:
        if run is not None:
            stdout = run(argv, b"", deadline_s)
        else:
            with tempfile.TemporaryDirectory() as work, tempfile.TemporaryFile() as stdin:
                stdout = run_supervised(argv, cwd=cwd or Path(work), environment={k: v for k, v in os.environ.items()
                                                     if k not in _CREDENTIAL_OVERRIDES},
                                        stdin=stdin.fileno(), deadline=started + deadline_s,
                                        cancelled=lambda: False, markers=(*_AUTH, *_RATE))
        result = parse_result(stdout)
    except FileNotFoundError:
        result = AgentResult("unavailable", "cli_not_installed")
    except TimeoutError:
        result = AgentResult("fail", "call_timeout")
    except (RuntimeError, ValueError, InterruptedError) as exc:
        # run_supervised includes only fixed markers, never raw stderr.
        result = AgentResult("fail", _failure(str(exc)))
    except OSError:
        result = AgentResult("fail", "cli_launch_failed")
    return replace(result, elapsed_ms=int((time.monotonic() - started) * 1000))
