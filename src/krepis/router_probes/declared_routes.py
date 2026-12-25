"""Does the live deployment do what the registry declares, where no other probe asks?

Weekly, and stateless. Two questions, both asked by the client that consumers use:

* **Capabilities.** Every live model that the router serves from here and whose row declares
  ``capabilities.tool_choice`` or ``params.structured_outputs`` is sent one forced tool call or
  one strict JSON request. The router narrows a group by the first flag and
  :meth:`krepis.llm.LLMClient.structured` builds its request from the second, so a wrong flag
  fails, or quietly degrades, every such call. Streaming is asked daily by
  :mod:`krepis.model_probe`. The other flags are not asked: the edge serves no web search or
  batch, and caching changes a price, not an answer.
* **Fallbacks.** When the router fails its health check, :mod:`krepis.router` answers a group with
  its first member the registry declares reachable from here, or refuses. This process takes the
  registry's always-failing endpoint (a ``chaos_probe`` row's) for the router, resolves every
  production group and sends one question to the direct route it is given, which must answer with
  text: once per group, because groups that share a model still send different settings. For every
  other context where the registry declares no direct member, and on a host whose settings say
  that it has no direct routes, resolving must refuse. The router keeps running.

An answer without the declared shape, a refusal (400 or 422) of a capability, any refusal by a
fallback and a wrong resolution are findings. Whatever else stops an answer leaves its item
unmeasured: an empty answer, a lost connection or a busy provider says nothing about a declaration.
An account without credit needs attention, but does not fail this check or send a duplicate alert.
"""
from __future__ import annotations

import hashlib
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import TYPE_CHECKING, Optional, cast

from pydantic import BaseModel

from krepis import router
from krepis.llm_config import provider_transport
from krepis.llm_errors import http_status_of
from krepis.model_probe import error_reason
from krepis.model_registry import (
    Registry,
    entry_declares_capability,
    entry_reachable_from,
    entry_transport,
)
from krepis.safe_arguments import ArgumentParser
from krepis.safe_errors import start_logging
from krepis.strict_config import json_document

from ._common import (
    Account,
    HostIO,
    Unmeasured,
    cause,
    live_io,
    load_registry,
    log_step,
    run_stamp,
)
from .settings import RouterProbeSettings

if TYPE_CHECKING:
    from krepis.llm import LLMResult
    from krepis.llm_config import ModelSpec

logger = logging.getLogger("krepis.router_probes.declared_routes")

COMPONENT_ID = "router-declared-routes"
LABEL = "Router declared routes (capabilities and fallbacks do what the registry says)"
CADENCE_MINUTES = 7 * 1440
#: Room for a capability's short answer after some thinking; one cut off here is unmeasured.
MAX_TOKENS = 4096
#: One deploy during the run is ordinary and must not leave a weekly check red.
ATTEMPTS = 2
#: No question starts later than this. The unit's limit leaves room after it for one that waits its
#: longest (to connect, send and read) and for the check, so a slow run still says that it was slow.
BUDGET_S = 1500
#: Names neither the tool nor JSON: only a flag that is honoured gives the declared shape.
QUESTION = "What is the capital of France?"
TOOL = "record_value"


class _Function(BaseModel):
    name: str
    arguments: str


class _ToolCall(BaseModel):
    function: _Function


class _Message(BaseModel):
    content: Optional[str] = None
    tool_calls: Optional[list[_ToolCall]] = None


class _Choice(BaseModel):
    message: _Message
    finish_reason: Optional[str] = None


class _Completion(BaseModel):
    choices: list[_Choice]


def _fits(text: str, field: str) -> bool:
    """Whether *text* is one JSON object as :func:`_object` declares it."""
    try:
        document = json_document(text)
    except ValueError:
        return False
    if not isinstance(document, dict):
        return False
    fields = cast("dict[str, object]", document)
    return list(fields) == [field] and isinstance(fields[field], str)


@dataclass(frozen=True)
class Capability:
    extra: Mapping[str, object]
    shown: Callable[[_Message], bool]


def _object(field: str) -> dict[str, object]:
    return {"type": "object", "properties": {field: {"type": "string"}}, "required": [field], "additionalProperties": False}


FLAGS = {
    "tool_choice": Capability({
        "tools": [{"type": "function", "function": {"name": TOOL, "description": "Record a value.", "parameters": _object("value")}}],
        "tool_choice": {"type": "function", "function": {"name": TOOL}}},
        lambda message: any(call.function.name == TOOL and _fits(call.function.arguments, "value") for call in message.tool_calls or [])),
    "structured_outputs": Capability({
        "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": _object("answer")}}},
        lambda message: _fits(message.content or "", "answer")),
}


class Finding(Exception):
    """The deployment does not do what the registry declares. The text is ours."""


def ask(spec: ModelSpec, prompt: str, *, timeout: float, extra: Mapping[str, object] | None = None) -> LLMResult:
    from krepis.llm import LLMClient

    client = LLMClient(spec, callsite_id="krepis.router_probes", timeout=timeout, max_retries=0)
    return client.complete(system="Answer briefly.", user_content=prompt, cache_system=False, extra=dict(extra or {}))


def chat_answer(spec: ModelSpec, result: LLMResult) -> tuple[_Choice, bool]:
    """The router's answer, and whether the token limit cut it off."""
    choice = _Completion.model_validate(result.raw_response, from_attributes=True).choices[0]
    # Some routes report "stop" when thinking used up the limit.
    return choice, choice.finish_reason == "length" or (result.usage.output_tokens or 0) >= spec.max_tokens


def declared(registry: Registry, context: str) -> list[tuple[str, str]]:
    """Every ``(capability, model)`` the registry declares of a model the router serves from here."""
    out: list[tuple[str, str]] = []
    for mid, row in registry.live_models.items():
        if (row.get("chaos_probe") is True or row.get("native_egress") is True or entry_transport(row) != "api"
                or not entry_reachable_from(row, context)):
            continue
        params = cast("Mapping[str, object]", row.get("params") or {})
        flags = {"tool_choice": entry_declares_capability(row, "tool_choice"),
                 "structured_outputs": params.get("structured_outputs") is True}
        out += [(name, mid) for name in FLAGS if flags[name]]
    return out


def ask_capability(name: str, mid: str, settings: RouterProbeSettings) -> None:
    capability = FLAGS[name]
    # A group route sends no thinking level, so neither does this.
    resolve = cast("Callable[..., tuple[ModelSpec, object]]", router.resolve_model_spec)
    spec = resolve(mid, exec_context=settings.exec_context, wire=router.WIRE_OPENAI, max_tokens=MAX_TOKENS, thinking="default")[0]
    try:
        choice, cut_off = chat_answer(spec, ask(spec, QUESTION, timeout=settings.request_timeout_s, extra=capability.extra))
    except Exception as exc:
        if http_status_of(exc) in (400, 422):
            raise Finding(f"declared, but refused: {cause(exc)}") from exc
        raise
    if not capability.shown(choice.message):
        if cut_off:
            raise Unmeasured("the answer was cut off at the token limit")
        raise Finding("declared, but the answer does not have it")


def endpoint(row: Mapping[str, object]) -> str | None:
    """Where ``LLMClient`` calls the row on a direct route: ``""`` is the provider's default, None is nowhere."""
    # The rule's one home; the walk over a group's members is what this module checks.
    rule = cast("Callable[[Mapping[str, object], str], str]", router._entry_endpoint)  # pyright: ignore[reportPrivateUsage]
    try:
        return rule(row, provider_transport(cast("str", row.get("provider", ""))))
    except ValueError:
        return None


def failing_endpoint(registry: Registry, context: str) -> str:
    for row in registry.live_models.values():
        if row.get("chaos_probe") is True and entry_reachable_from(row, context) and (url := endpoint(row)):
            return url
    raise Unmeasured("the registry declares no always-failing endpoint (chaos_probe) reachable from here")


def has_direct_route(registry: Registry, group: str, context: str) -> bool:
    """Whether the registry lets a client in *context* reach a member of *group* without the router."""
    return any(entry_reachable_from(registry.models[mid], context) and endpoint(registry.models[mid]) is not None
               for mid in registry.live_group_ids(group))


def ask_fallback(group: str, context: str, expected: bool, settings: RouterProbeSettings) -> None:
    """*expected*: the registry declares a direct route."""
    resolve = cast("Callable[..., tuple[ModelSpec, Mapping[str, object]]]", router.resolve_group_spec)
    try:
        spec, route = resolve(group, exec_context=context)  # with the limits a consumer gets
    except ValueError as exc:  # how the resolver fails closed
        if expected:
            raise Finding("refused, though the registry declares a direct route") from exc
        return
    if route["route"] == "litellm_proxy":
        raise Unmeasured("the endpoint that must fail passed for a healthy router")
    if not expected:
        raise Finding("given a direct route that is not declared")
    try:
        text = ask(spec, QUESTION, timeout=settings.request_timeout_s).text
    except Exception as exc:
        if error_reason(exc)[0] != "payment_required" and http_status_of(exc):
            raise Finding(f"the direct route did not answer: {cause(exc)}") from exc
        raise
    if not (text or "").strip():
        raise Unmeasured("the direct route's answer has no text")


def examine(settings: RouterProbeSettings, run_id: str, stop: float) -> tuple[Account, list[str]]:
    """Ask, until *stop*, all that the registry at ``settings.registry_path`` declares; also what cannot be asked from here."""
    here = settings.exec_context
    capabilities: dict[str, tuple[str, str]] = {}
    fallbacks: dict[str, tuple[str, str, bool]] = {}
    failing, elsewhere = "", list[str]()
    try:
        registry = load_registry(settings)
        failing = failing_endpoint(registry, here)
        capabilities = {f"{name}:{mid}": (name, mid) for name, mid in declared(registry, here)}
        chaos = {mid for mid, row in registry.models.items() if row.get("chaos_probe") is True}
        for group in (g for g, members in registry.groups.items() if not set(members) <= chaos):
            for context in router.EXEC_CONTEXTS:
                expected = has_direct_route(registry, group, context) and (settings.direct_routes or context != here)
                if expected and context != here:
                    elsewhere.append(f"{group}:{context}")
                else:
                    fallbacks[f"{'fallback' if expected else 'refusal'}:{group}:{context}"] = (group, context, expected)
        account = Account(logger, run_id, [*capabilities, *fallbacks])
    except Exception as exc:  # noqa: BLE001 - what is owed is unknown: unmeasurable, reported
        account, capabilities, fallbacks = Account.refused(logger, run_id, exc), {}, {}

    def end(item: str, step: Callable[[], None]) -> None:
        try:
            if monotonic() >= stop:
                raise Unmeasured("not asked: the run was out of time")
            step()
        except Finding as exc:
            account.find(item, str(exc), failing=True)
        except Exception as exc:  # noqa: BLE001 - no answer to grade: recorded as unmeasured
            if error_reason(exc)[0] == "payment_required":
                account.find(item, "the provider account has no credit, so this was not checked")
            else:
                account.unmeasured(item, cause(exc))
        else:
            account.ok(item)

    settings.export_router_env()
    for item, (name, mid) in capabilities.items():
        end(item, lambda name=name, mid=mid: ask_capability(name, mid, settings))
    settings.model_copy(update={"router_url": failing}).export_router_env()
    for item, (group, context, expected) in fallbacks.items():
        end(item, lambda group=group, context=context, expected=expected: ask_fallback(group, context, expected, settings))
    return account, elsewhere


def _content(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError:
        return None


def run(settings: RouterProbeSettings, io: HostIO | None, *, now: datetime | None = None) -> int:
    """One run; *io* is None for a dry run, which asks everything and publishes nothing.

    The resolver reads the registry again on every call, so each attempt gives it a private copy. A
    deploy meanwhile makes the answers about a registry that is gone: they are dropped and the new
    one is asked. The last attempt's answers count only if its registry is still the deployed one.
    """
    run_id = f"{settings.exec_context}/{run_stamp(now or datetime.now(timezone.utc))}"
    stop = monotonic() + BUDGET_S
    with TemporaryDirectory() as folder:
        attempt = 0
        while True:
            attempt += 1
            copy, content = Path(folder, f"{attempt}.yaml"), _content(settings.registry_path)
            if content is not None:
                _ = copy.write_bytes(content)
            account, elsewhere = examine(settings.model_copy(update={"registry_path": copy}), run_id, stop)
            if _content(settings.registry_path) == content:
                break
            log_step(logger, "registry", run_id=run_id, outcome="replaced during the run", attempt=attempt)
            if attempt == ATTEMPTS:
                account, elsewhere, content = Account(logger, run_id, ["registry"]), [], None
                account.unmeasured("registry", "replaced during every attempt, so the deployed one was not asked")
                break
    return account.finish(io, check_id=COMPONENT_ID, label=LABEL, cadence_minutes=CADENCE_MINUTES,
                          extra={
        "direct_routes_not_reachable_from_here": elsewhere,
        "registry_sha256": None if content is None else hashlib.sha256(content).hexdigest()})


def main(argv: Sequence[str] | None = None, *, io: HostIO | None = None) -> int:
    parser = ArgumentParser(description="Weekly probe of what the registry declares and no other probe asks.")
    _ = parser.add_argument("--config", type=Path, required=True)
    _ = parser.add_argument("--dry-run", action="store_true", help="ask the models, but publish nothing")
    args = parser.parse_args(argv)
    start_logging("krepis.router_probes")
    try:
        settings = RouterProbeSettings.load(cast(Path, args.config))
        return run(settings, None if args.dry_run else io or live_io(settings, "router_declared_routes"))
    except Exception as exc:  # noqa: BLE001 - nothing can be measured without these
        return Account.refused(logger, "", exc).finish()


if __name__ == "__main__":
    sys.exit(main())
