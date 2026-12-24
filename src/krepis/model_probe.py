"""One probe per registry model, through the router, with thinking on.

Answers one question per model the registry lists as active: does a call
addressed to it through :mod:`krepis.router` come back with a correct answer,
with its declared thinking engaged, without the thinking eating the answer or
breaking the stream? A route table entry, a capability flag and a one-token
"servable" probe each say less than that; this sends the call a real consumer
sends.

What is probed, per kind:

* **API models** (registry ``models``, ``status`` not excluded, reachable from
  this execution context, not a ``chaos_probe`` row). Resolved with
  :func:`krepis.router.resolve_model_spec`, or
  :func:`krepis.router.resolve_native_egress_spec` for a ``native_egress``
  row, and called through :class:`krepis.llm.LLMClient` at the router's
  default thinking level (:data:`krepis.thinking.ROUTER_DEFAULT`) on the
  registry row's own ``max_tokens``. A model that declares thinking levels is
  called twice, once buffered and once streamed, because thinking frames
  arrive on a different path in each.
* **Agent CLIs** (``agent_registry``, active). Resolved with
  :func:`krepis.router.resolve_agent_structured` and run exactly as the
  answer says (``argv``, prompt on ``stdin`` or as the last argument) under
  :func:`krepis.native_cli.run_supervised`'s deadline and capture bound. A
  CLI's thinking is internal to it, so only the answer is graded.

Grading is fixed logic (:func:`grade_text`), never a model: the prompt has one
correct answer, and the reply must contain it. Thinking is recorded as
``observed`` (reasoning tokens reported), ``not_observed`` or ``not_declared``.

A declared model whose thinking is never observed in the graded calls is asked
one more question, the positive control (:data:`STEPS_SYSTEM`,
:data:`STEPS_USER`), because an adaptive model decides for itself how much to
think and a one-line multiplication may need none. That answer is not graded:
it decides only whether thinking happened, so a missing count means unknown,
never healthy, while a model that thinks when it must solve something is not
reported every day.

Outcomes: ``ok``, ``fail`` (a named reason), ``unavailable`` (the route or CLI
could not be reached from here, or the provider refused every call for want of
credit: a known external state, reported, never counted as proof) and ``skipped`` (not probeable from this context). The record
is the fleet check-record shape (``schema_version``, ``check_id``, ``status``,
``summary``, ``findings``) plus ``results``; :func:`main` writes it to a file
the operator's scheduler publishes. Nothing here names a host, bucket or
account: those are operator configuration.

Real calls are billed. :func:`main` refuses to run without ``--live``.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, cast

from .llm_trace import usage_unreported
from .provider_answer import out_of_credit

if TYPE_CHECKING:
    from .llm import LLMResult
    from .llm_config import ModelSpec

__all__ = [
    "CHECK_ID",
    "PROMPT_SYSTEM",
    "PROMPT_USER",
    "STEPS_SYSTEM",
    "STEPS_USER",
    "EXPECTED",
    "REASONS",
    "ProbeResult",
    "grade_text",
    "error_reason",
    "agent_answer_text",
    "probe_api_model",
    "probe_agent",
    "probe_all",
    "build_record",
    "main",
]

CHECK_ID = "router-model-probe"
PROMPT_SYSTEM = "You are a calculator. Reply with only the final number."
PROMPT_USER = "What is 17 multiplied by 23?"
#: The positive control, asked once when a declared model reports no thinking:
#: a problem that has no one-step answer, so a model that thinks at all thinks here.
STEPS_SYSTEM = "Reply with only the final number."
STEPS_USER = "How many integers from 1 to 2000 are divisible by 6 or 10 but not by 15?"
#: The control's answer (401). Not graded: the call is asked only to see thinking.
EXPECTED_STEPS = "401"
EXPECTED = "391"
#: Agent CLI wall-clock bound per probe, seconds.
AGENT_DEADLINE_S = 300.0
#: Every fail reason a result can carry.
REASONS = (
    "thinking_ate_output",
    "empty_answer",
    "wrong_answer",
    "stream_broken",
    "call_failed",
    "resolve_failed",
    "agent_failed",
    "agent_output_unreadable",
    "authentication_required",
    "rate_limited",
    "invalid_request",
    "payment_required",
    "permission_denied",
    "model_not_found",
    "call_timeout", "upstream_server_error", "http_error", "dependency_unavailable",
    "route_unavailable", "context_unreachable", "synthetic_target", "native_transport_required",
    "probe_configuration_invalid", "probe_error", "probe_not_run", "probe_not_configured",
    "cli_not_installed", "cli_launch_failed",
    "no_qualified_route", "capacity_unavailable", "native_socket_unavailable",
    "native_response_unavailable", "readiness_invalid", "readiness_stale",
    "readiness_observation_failed", "readiness_reason_unavailable",
    "lane_result_missing", "lane_result_invalid", "lane_not_run_this_cycle",
    "unsupported_probe_transport", "agent_lane_unavailable", "native_lane_unavailable",
)


@dataclass
class ProbeResult:
    """One model's outcome: reason codes, exception class names and HTTP status, never a provider body."""

    id: str
    kind: str  # "api" | "agent" | "native"
    billing: str  # "api" | "subscription"
    status: str  # "ok" | "fail" | "unavailable" | "skipped"
    reason: Optional[str] = None
    detail: str = ""
    thinking: str = "not_declared"  # "observed" | "not_observed" | "not_declared" | "cli_internal"
    thinking_level: Optional[str] = None
    calls: List[Dict[str, object]] = field(default_factory=list)

    @property
    def measured(self) -> bool:
        """Every call got an answer that could be graded. Anything less is unknown, not failed."""
        return bool(self.calls) and all(call.get("measured") is True for call in self.calls)


def grade_text(text: str, *, finish_reason: Optional[str] = None) -> Tuple[str, Optional[str]]:
    """``(status, reason)`` for one reply. Pure; the whole grading rule."""
    body = (text or "").strip()
    if not body:
        if finish_reason in ("length", "max_tokens"):
            return "fail", "thinking_ate_output"
        return "fail", "empty_answer"
    if EXPECTED not in body.replace(",", ""):
        return "fail", "wrong_answer"
    return "ok", None


def agent_answer_text(argv: Sequence[str], stdout: bytes) -> Optional[str]:
    """The reply text in an agent CLI's stdout, or ``None`` when unreadable.

    A CLI asked for ``--output-format json`` prints one JSON object whose
    ``result`` is the reply; any other CLI prints the reply as text.
    """
    text = stdout.decode("utf-8", "replace")
    args = list(argv)
    if "--output-format" in args:
        index = args.index("--output-format")
        if index + 1 < len(args) and args[index + 1] == "json":
            try:
                doc = json.loads(text)
            except ValueError:
                return None
            if not isinstance(doc, dict):
                return None
            result = cast("dict[str, object]", doc).get("result")
            return result if isinstance(result, str) else None
    return text


class Completer(Protocol):
    """The one :class:`krepis.llm.LLMClient` method the probe calls."""

    def complete(self, *, system: str, user_content: str, max_tokens: Optional[int] = None,
                 cache_system: bool = True, stream: bool = False) -> "LLMResult": ...


def error_reason(exc: BaseException) -> Tuple[str, str]:
    """Classify a failed model call without returning upstream text.

    An empty account is asked about first (:func:`krepis.provider_answer.out_of_credit`),
    before the table of statuses: a provider whose balance has run out answers
    ``400``, ``401``, ``403`` or ``429`` depending on the vendor, and the status
    alone would call that a bad request, a lost key or a rate limit instead of
    the bill that it is.
    """
    from .llm import BudgetExhaustedError
    from .llm_errors import split_fallback_noise

    if isinstance(exc, BudgetExhaustedError):
        return "thinking_ate_output", type(exc).__name__
    if isinstance(exc, ImportError):
        return "dependency_unavailable", type(exc).__name__
    if isinstance(exc, TimeoutError):
        return "call_timeout", type(exc).__name__
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and not isinstance(status, bool):
        if out_of_credit(status, split_fallback_noise(str(exc))[0]):
            return "payment_required", type(exc).__name__
        if status == 429:
            return "rate_limited", type(exc).__name__
        reasons = {400: "invalid_request", 401: "authentication_required",
                   402: "payment_required", 403: "permission_denied", 404: "model_not_found",
                   408: "call_timeout", 422: "invalid_request"}
        return reasons.get(status, "upstream_server_error" if 500 <= status < 600 else "http_error"), type(exc).__name__
    if isinstance(exc, ConnectionError):
        return "route_unavailable", type(exc).__name__
    return "call_failed", type(exc).__name__


def _one_call(client: Completer, *, system: str, user: str, stream: bool, max_tokens: int,
              question: Optional[str] = None) -> Dict[str, object]:
    """One completion of *system*/*user*; a dict describing it, with ``status``/``reason``."""
    from .llm import BudgetExhaustedError, NullChoicesError, StreamIdleTimeoutError, StreamTotalTimeoutError

    started = time.monotonic()
    try:
        result = client.complete(
            system=system, user_content=user, max_tokens=max_tokens,
            cache_system=False, stream=stream)
    except Exception as exc:  # noqa: BLE001 - every failure is a graded outcome
        reason, name = error_reason(exc)
        if stream and reason == "call_failed":
            reason = "stream_broken"
        status = getattr(exc, "status_code", None)
        diagnostic: Dict[str, object] = {"http_status": status} if isinstance(status, int) else {}
        # A status or a judged stream is an answer; an import, configuration or connection error is not.
        measured = isinstance(status, int) or isinstance(
            exc, (BudgetExhaustedError, NullChoicesError, StreamIdleTimeoutError, StreamTotalTimeoutError))
        return {**diagnostic, "measured": measured, "stream": stream, "status": "fail", "reason": reason,
                "error": name, "elapsed_ms": int((time.monotonic() - started) * 1000),
                **({"question": question} if question else {})}
    usage = result.usage
    # The control's answer is not graded: only `thinking` is read from it.
    status, reason = ("ok", None) if question else grade_text(result.text)
    return {"measured": True, "stream": stream, "status": status, "reason": reason,
            "thinking_level": result.thinking_level, "text": result.text or "",
            "output_tokens": int(usage.output_tokens or 0),
            "reasoning_tokens": int(usage.reasoning_tokens or 0),
            "usage_unknown": usage_unreported(usage),
            "elapsed_ms": int((time.monotonic() - started) * 1000),
            **({"question": question} if question else {})}


def _thought(call: Mapping[str, object]) -> bool:
    """Whether *call* shows thinking: reported reasoning tokens, or output tokens the reply's text cannot explain.

    A provider can bill for thinking it neither shows nor counts, so a reply
    whose ``output_tokens`` runs past its own UTF-8 length (plus a margin for
    the chat framing) is thinking too.
    """
    if cast(int, call.get("reasoning_tokens", 0) or 0) > 0:
        return True
    text = call.get("text")
    if not isinstance(text, str):
        return False
    return cast(int, call.get("output_tokens", 0) or 0) > len(text.encode("utf-8")) + 16


def probe_api_model(model_id: str, entry: Mapping[str, object], *, exec_context: str,
                    client_factory: Optional[Callable[["ModelSpec"], Completer]] = None) -> ProbeResult:
    """Resolve and call one API model at the router's default thinking level."""
    from . import router
    from . import thinking as _th
    from .llm import LLMClient

    out = ProbeResult(id=model_id, kind="api", billing="api", status="ok")
    spec: "ModelSpec"
    try:
        if entry.get("native_egress") is True:
            spec, _route = router.resolve_native_egress_spec(model_id, exec_context=exec_context)
        else:
            resolve = cast("Callable[..., tuple[ModelSpec, object]]", router.resolve_model_spec)
            spec = resolve(model_id, exec_context=exec_context)[0]
    except (RuntimeError, FileNotFoundError, ConnectionError) as exc:
        out.status, out.reason, out.detail = "unavailable", "route_unavailable", f"resolve: {type(exc).__name__}"
        return out
    except Exception as exc:  # noqa: BLE001 - a refusal to resolve is a finding
        out.status, out.reason, out.detail = "fail", "resolve_failed", type(exc).__name__
        return out

    def _default_client(s: "ModelSpec") -> Completer:
        return LLMClient(s, callsite_id="krepis.model_probe", max_retries=0)

    try:
        declared = _th.parse(spec.thinking_levels, owner=model_id) if spec.thinking_levels else None
        max_tokens = int(spec.max_tokens)
        client = (client_factory or _default_client)(spec)
    except ImportError as exc:
        out.status, out.reason, out.detail = "unavailable", "dependency_unavailable", type(exc).__name__
        return out
    except Exception as exc:  # noqa: BLE001 - configuration failure belongs to this target
        out.status, out.reason, out.detail = "fail", "probe_configuration_invalid", type(exc).__name__
        return out
    modes = [False, True] if declared is not None and spec.supports_streaming else [False]
    out.calls = [_one_call(client, system=PROMPT_SYSTEM, user=PROMPT_USER,
                           stream=mode, max_tokens=max_tokens) for mode in modes]
    out.thinking_level = next((str(c["thinking_level"]) for c in out.calls if c.get("thinking_level")), None)
    if declared is not None:
        observed = any(_thought(c) for c in out.calls)
        out.thinking = "observed" if observed else "not_observed"
    failed = [c for c in out.calls if c["status"] != "ok"]
    if failed:
        # An account out of credit is a known external state, not a defect of the route.
        out.status = "unavailable" if all(c["reason"] == "payment_required" for c in failed) else "fail"
        out.reason = str(failed[0]["reason"])
        out.detail = ", ".join(_call_detail(c) for c in failed)
    if declared is not None and not failed and out.thinking == "not_observed":
        control = _steps_call(client, max_tokens=max_tokens)
        out.calls.append(control)
        if control.get("steps_reason") is None:
            out.thinking = "observed" if _thought(control) else "not_observed"
        else:
            # A raised control names its fixed reason; never the provider's text.
            out.detail = ", ".join(d for d in (out.detail, _call_detail(control)) if d)
    return out


def _steps_call(client: Completer, *, max_tokens: int) -> Dict[str, object]:
    """The positive control, one buffered call on the same client and budget.

    It decides only ``thinking``: the reply itself is never graded, so a wrong
    or empty answer, or a raise, leaves the model's ``status`` and ``reason``
    alone (the raise is recorded as ``steps: <fixed reason>``).
    """
    call = _one_call(client, system=STEPS_SYSTEM, user=STEPS_USER, stream=False,
                     max_tokens=max_tokens, question="steps")
    # The control never grades the model: a raise is kept as `steps_reason`, and
    # the call itself still counts as the measured call it was.
    return {**call, "measured": True, "status": "ok", "steps_reason": call["reason"]}


def _question(call: Mapping[str, object]) -> str:
    """The prompt a call asked: ``steps`` for the positive control, else its transport mode."""
    question = call.get("question")
    return str(question) if question else ("stream" if call["stream"] else "buffered")


def _call_detail(call: Mapping[str, object]) -> str:
    """``buffered: call_failed (ModuleNotFoundError)``: the mode, the reason and,
    for a raised call, the exception's class name and HTTP status.

    The class name tells one shared cause from many: a run where every model
    fails ``call_failed`` reads the same whether a provider is down or the
    client could not import its transport SDK, and only the class says which.
    """
    mode = _question(call)
    error = call.get("error")
    detail = f"{mode}: {call['reason']}" + (f" ({error})" if error else "")
    if call.get("http_status") is not None:
        detail += f" HTTP {call['http_status']}"
    return detail


def probe_agent(agent_id: str, *, run: Optional[Callable[[List[str], bytes, float], bytes]] = None,
                deadline_s: float = AGENT_DEADLINE_S) -> ProbeResult:
    """Resolve one agent CLI and run it exactly as the router answers."""
    from . import router

    out = ProbeResult(id=agent_id, kind="agent", billing="subscription", status="ok",
                      thinking="cli_internal")
    try:
        answer = router.resolve_agent_structured(agent_id)
    except Exception as exc:  # noqa: BLE001
        out.status, out.reason, out.detail = "fail", "resolve_failed", type(exc).__name__
        return out
    if answer.get("provider") == "cursor":
        from .cursor_runner import run_resolved

        result = run_resolved(answer, f"{PROMPT_SYSTEM} {PROMPT_USER}".strip(),
                              deadline_s=deadline_s, run=run)
        out.status, out.reason = result.status, result.reason
        if result.status == "ok":
            out.status, out.reason = grade_text(result.text)
        out.calls = [{"measured": result.status == "ok", "stream": False, "status": out.status, "reason": out.reason,
                      "elapsed_ms": result.elapsed_ms, "usage_unknown": result.usage_unknown,
                      **result.usage}]
        return out
    argv = [str(a) for a in cast("list[object]", answer["argv"])]
    prompt = f"{PROMPT_SYSTEM} {PROMPT_USER}".encode()
    if answer.get("prompt") == "arg":
        argv, stdin = [*argv, prompt.decode()], b""
    else:
        stdin = prompt
    started = time.monotonic()
    try:
        stdout = (run or run_cli)(argv, stdin, deadline_s)
    except FileNotFoundError:
        out.status, out.reason, out.detail = "unavailable", "cli_not_installed", "cli not installed on this host"
        return out
    except Exception as exc:  # noqa: BLE001 - bounded: run_supervised never reports output
        out.status, out.reason, out.detail = "fail", "agent_failed", type(exc).__name__
        return out
    text = agent_answer_text(argv, stdout)
    elapsed = int((time.monotonic() - started) * 1000)
    if text is None:
        out.status, out.reason = "fail", "agent_output_unreadable"
    else:
        out.status, reason = grade_text(text)
        out.reason = reason
    out.calls = [{"measured": text is not None, "stream": False, "status": out.status, "reason": out.reason, "elapsed_ms": elapsed}]
    return out


def run_cli(argv: List[str], stdin: bytes, deadline_s: float = AGENT_DEADLINE_S) -> bytes:
    """Run *argv* with *stdin* under the supervised bound and return its stdout."""
    from .native_cli import run_supervised

    with tempfile.TemporaryDirectory() as work, tempfile.TemporaryFile() as handle:
        handle.write(stdin)
        handle.seek(0)
        return run_supervised(argv, cwd=Path(work), environment=dict(os.environ),
                              stdin=handle.fileno(), deadline=time.monotonic() + deadline_s,
                              cancelled=lambda: False, markers=())


def probe_all(registry: object, *, exec_context: str,
              api: Callable[..., ProbeResult] = probe_api_model,
              agent: Callable[..., ProbeResult] = probe_agent,
              only: Optional[Sequence[str]] = None,
              kinds: Sequence[str] = ("api", "agent")) -> List[ProbeResult]:
    """Probe every active API model and agent CLI in *registry*, in id order.

    *kinds* limits the run to ``api`` or ``agent``: a host that holds no
    subscription sign-in for the identity it runs as probes ``api`` only.
    """
    from . import model_registry as mr

    results: List[ProbeResult] = []
    models: Mapping[str, Mapping[str, object]] = getattr(registry, "models")
    for model_id in sorted(models if "api" in kinds else ()):
        entry = models[model_id]
        if only and model_id not in only:
            continue
        if entry.get("status") in mr.EXCLUDED_STATUSES:
            continue
        if entry.get("chaos_probe"):
            results.append(ProbeResult(id=model_id, kind="api", billing="api", status="skipped",
                                       reason="synthetic_target"))
            continue
        if entry.get("execution_transport", "api") != "api":
            results.append(ProbeResult(id=model_id, kind="native", billing="subscription",
                                       status="unavailable", reason="native_transport_required"))
            continue
        reachable = entry.get("reachable_from")
        if isinstance(reachable, list) and exec_context not in reachable:
            results.append(ProbeResult(id=model_id, kind="api", billing="api", status="skipped", reason="context_unreachable",
                                       detail=f"not reachable from {exec_context}"))
            continue
        try:
            results.append(api(model_id, entry, exec_context=exec_context))
        except Exception as exc:  # noqa: BLE001 - never lose later targets to one broken probe
            results.append(ProbeResult(model_id, "api", "api", "fail",
                                       reason="probe_error", detail=type(exc).__name__))
    doc: Mapping[str, object] = getattr(registry, "doc", {}) or {}
    if "agent" in kinds and "agent_registry" in doc:
        agents = mr.load_agents(cast("mr.Registry", registry))
        for agent_id in sorted(agents.agents):
            if only and agent_id not in only:
                continue
            if agents.agents[agent_id]["status"] in mr.EXCLUDED_STATUSES:
                continue
            try:
                results.append(agent(agent_id))
            except Exception as exc:  # noqa: BLE001 - same per-target boundary as API probes
                results.append(ProbeResult(agent_id, "agent", "subscription", "fail",
                                           reason="probe_error", detail=type(exc).__name__))
    return results


def _finding_detail(r: ProbeResult) -> str:
    """One finding line: the reason, with the per-call detail when it says more."""
    head = f"{r.status}: {r.reason or r.detail or r.thinking}"
    return f"{head} [{r.detail}]" if r.reason and r.detail else head


def _normalized(result: ProbeResult) -> ProbeResult:
    """No positive observation without a successful call; every other row has a code."""
    if result.status == "ok":
        if not result.calls:
            return replace(result, status="unavailable", reason="probe_not_run")
        if any(call.get("status") != "ok" for call in result.calls):
            reason = next((str(c.get("reason")) for c in result.calls if c.get("status") != "ok"), "")
            return replace(result, status="fail", reason=reason if reason in REASONS else "call_failed")
        return replace(result, reason=None)
    reason = result.reason
    if reason is None:
        reason = {"fail": "call_failed", "unavailable": "route_unavailable",
                  "skipped": "probe_not_configured"}.get(result.status, "probe_error")
    return replace(result, reason=reason if reason in REASONS else "probe_error")


def build_record(results: Sequence[ProbeResult], *, ran_at: Optional[str] = None,
                 cadence_minutes: int = 1440) -> Dict[str, object]:
    """The check record for one run, with evidence-backed call_ok and fixed outcomes."""
    results = [_normalized(r) for r in results]
    counts: Dict[str, int] = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    failed = [r for r in results if r.status == "fail"]
    unproven = [r for r in results if r.status in ("unavailable", "skipped") or r.thinking == "not_observed"]
    if not results:
        status = "error"
    elif failed:
        status = "error"
    elif unproven:
        status = "attention"
    else:
        status = "ok"
    summary = "; ".join(f"{n} {s}" for s, n in sorted(counts.items())) or "nothing probed"
    if failed:
        summary += "; failing: " + ", ".join(f"{r.id} ({r.reason})" for r in failed)
    findings = [{"key": r.id, "detail": _finding_detail(r)}
                for r in results if r.status != "ok" or r.thinking == "not_observed"]
    return {
        "schema_version": 1,
        "check_id": CHECK_ID,
        "label": "Router model probe: every model answers, thinking on",
        "ran_at": ran_at or _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "status": status,
        "summary": summary,
        "cadence_minutes": cadence_minutes,
        "deep_link": None,
        "findings": findings,
        "results": [{**asdict(r), "call_ok": r.status == "ok",
                     "outcome": "call_ok" if r.status == "ok" else r.reason} for r in results],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    from . import model_registry as mr
    from . import router

    ap = argparse.ArgumentParser(description="Probe every registry model through the router, thinking on.")
    ap.add_argument("--live", action="store_true", help="required: the probe makes billed calls")
    ap.add_argument("--out", required=True, help="path the check record is written to")
    ap.add_argument("--only", action="append", default=None, help="probe only this id (repeatable)")
    ap.add_argument("--kind", action="append", choices=("api", "agent"), default=None,
                    help="probe only this kind (repeatable; default both)")
    args = ap.parse_args(argv)
    if not args.live:
        print("refusing to make billed calls without --live", file=sys.stderr)
        return 2
    path = router._find_registry()  # pyright: ignore[reportPrivateUsage]
    if not path:
        print("LLM_MODEL_REGISTRY.yaml not found; set LLM_MODEL_REGISTRY_PATH", file=sys.stderr)
        return 2
    exec_context = router._resolve_exec_context(None)  # pyright: ignore[reportPrivateUsage]
    results = probe_all(mr.load_registry(path), exec_context=exec_context, only=args.only,
                        kinds=tuple(args.kind or ("api", "agent")))
    record = build_record(results)
    tmp = Path(args.out).with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    tmp.replace(args.out)
    for r in results:
        print(f"{r.status:<11} {r.kind:<5} {r.id:<40} thinking={r.thinking:<12} {r.reason or r.detail}")
    print(record["summary"])
    return 1 if record["status"] == "error" else 0


if __name__ == "__main__":
    sys.exit(main())
