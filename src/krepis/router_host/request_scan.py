"""Scan each request for secrets before litellm sends it to a provider.

`serve` names `scan` in litellm's `callbacks` when the config asks for it, so this module runs inside
litellm. A guardrail would not do: an administrator can switch one off for a key or a team.

- `Scan.async_pre_call_hook` gets the decoded body of a request, replaces each secret in it, and
  refuses the request if that can't be done, or if the scan itself fails.
- `_Gate` refuses every request whose body would not get there: litellm has routes that never call the
  hook, such as the token counters, and it shows the hook an empty body in place of a multipart one.

Run as a program, it proves that a planted secret is found with this release and this environment.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from collections.abc import Awaitable, Callable, Mapping, MutableMapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from email.utils import format_datetime, parsedate_to_datetime
from functools import partial
from typing import TYPE_CHECKING, Protocol, cast

from litellm.exceptions import BudgetExceededError
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import ProxyException

from krepis.llm_errors import split_fallback_noise
from krepis.plan_meter import CLAUDE_PLAN, PLANS
from krepis.provider_answer import out_of_credit
from krepis.safe_errors import failure
from krepis.session_dlp import DLPVerdict, redact_request

from . import identity
from .plan_line import PlanLine
from .scan_alert import Told
from .serve import Refused, log
from .settings import PLAN_CALLERS, PLAN_USAGE, PlanUsage

if TYPE_CHECKING:
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy._types import UserAPIKeyAuth

#: These routes forward the caller's metadata and put litellm's own fields in litellm_metadata.
SEPARATE_METADATA = frozenset({"/v1/messages", "/responses", "/v1/responses"})
#: The routes that give the hook their whole body. The last one is for a ChatGPT login.
ORDINARY = SEPARATE_METADATA | {"/chat/completions", "/v1/chat/completions", "/embeddings", "/v1/embeddings"}
SCANNED = ORDINARY | {"/backend-api/codex/responses"}
#: For a Claude plan's sign-in, in service only while the config names the keys that may use it.
CLAUDE_CODES = "/anthropic/v1/messages"
#: By plan, the names of the keys that may use it.
CALLERS: dict[str, list[str]] = json.loads(os.environ.get(PLAN_CALLERS, "{}"))
#: Anthropic lets a plan pay for its own Claude Code program alone. An API key would be billed, past the registry.
PLAN_SIGN_IN = re.compile(rb"Bearer sk-ant-oat[\w-]+")
CLAUDE_CODE = b"claude-cli/"
NOT_THE_PLAN = "this route takes only Claude Code with a Claude plan's sign-in, for the callers in the router's config"
PLAN_BY_AGENT = "a model of a plan works only through krepis-agent"
MODELS = "/v1/models"
LINE = PlanLine(PlanUsage.model_validate_json(os.environ[PLAN_USAGE])) if PLAN_USAGE in os.environ else None
#: Read only: a Codex client asks for its models here.
CODEX_MODELS = "/backend-api/codex/models"
#: Keys and budgets. No route below these sends anything to a provider.
ADMINISTRATION = ("/key/", "/team/", "/user/", "/budget/", "/customer/")
#: Requests that wait at once for `session_dlp`'s one gitleaks process, which scans all of them together.
SCANS = ThreadPoolExecutor(32, thread_name_prefix="request-scan")
TOLD = Told()
#: Seconds for a scan and its wait: only a scanner that hangs takes this long.
SCAN_S = 60
#: The whole header: litellm takes a body as multipart if that word is anywhere in it.
JSON = re.compile(rb'application/json(\s*;\s*charset="?[\w-]+"?)?\s*', re.IGNORECASE)
NOT_JSON = "the router can only scan JSON for secrets: send one Content-Type, application/json"
NOT_SCANNED = "the router does not scan this route for secrets, so it is not served"

Scope = MutableMapping[str, object]
Receive = Callable[[], Awaitable[Scope]]
Send = Callable[[Scope], Awaitable[None]]
App = Callable[[Scope, Receive, Send], Awaitable[None]]


class _Registry(Protocol):
    def group(self, name: str, *, field: str) -> object: ...


class _Router(Protocol):
    def registry(self) -> _Registry: ...


class _Served(Protocol):
    middleware_stack: App


class Refusal(Exception):
    """The answer to a request that is not sent. litellm takes the status from `status_code`."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def _from_claude_code(headers: list[tuple[bytes, bytes]]) -> bool:
    sent = [(name.lower(), value) for name, value in headers]
    agents, sign_ins = ([value for name, value in sent if name == wanted] for wanted in (b"user-agent", b"authorization"))
    return (len(agents) == len(sign_ins) == 1 and agents[0].startswith(CLAUDE_CODE)
            and PLAN_SIGN_IN.fullmatch(sign_ins[0]) is not None and all(name != b"x-api-key" for name, _ in sent))


def _plan_of(name: str) -> str | None:
    from litellm.proxy import proxy_server

    router = cast("_Router | None", getattr(proxy_server, "llm_router"))
    mode = router.registry().group(name, field="mode") if router else None
    return mode if isinstance(mode, str) and mode in PLANS else None


#: Where the failure hook leaves the request's error, for the gate.
FINAL: ContextVar[list[Exception]] = ContextVar("final")


def _with_error_kind(send: Send) -> Send:
    """Give an error the status of its kind. The status that litellm answers with decides, for it can know better than the
    error: a request that broke litellm itself is a 400. An answer that has begun, or a fallback's, is no error."""
    final: list[Exception] = []
    FINAL.set(final)

    async def sent(message: MutableMapping[str, object]) -> None:
        if message["type"] == "http.response.start" and (status := cast(int, message["status"])) >= 400:
            if status == 408 or status >= 500:
                message["status"] = 503
            elif final and _no_credit(status, final[-1]):
                message["status"] = 402
            elif status == 429 and final and (retry := _retry_after(final[-1])):
                headers = cast("list[tuple[bytes, bytes]]", message.get("headers") or [])
                message["headers"] = [pair for pair in headers if pair[0].lower() != b"retry-after"] + [(b"retry-after", retry.encode())]
        await send(message)

    return sent


async def _with_plan_usage(send: Send, line: PlanLine) -> Send:
    """Say on the model list whether work may start on a plan. Only a caller that litellm lets in sees it."""
    said = await asyncio.get_running_loop().run_in_executor(None, line.header)

    async def sent(message: MutableMapping[str, object]) -> None:
        if message["type"] == "http.response.start" and message["status"] == 200:
            message["headers"] = [*cast("list[tuple[bytes, bytes]]", message.get("headers") or []), said]
        await send(message)

    return sent


class _Gate:
    """Serve reads, administration and the scanned routes only. A read that litellm would pass on to a
    provider still meets the hook, which refuses its route."""

    def __init__(self, app: App) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "websocket":
            return await send({"type": "websocket.close", "code": 1008, "reason": NOT_SCANNED})
        path = str(scope.get("path"))
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = cast("list[tuple[bytes, bytes]]", scope["headers"])
        kinds = [value for name, value in headers if name.lower() == b"content-type"]
        if path == CLAUDE_CODES and CLAUDE_PLAN in CALLERS:
            served, message = scope["method"] == "POST" and _from_claude_code(headers), NOT_THE_PLAN
        else:
            served, message = (scope["method"] in {"GET", "HEAD", "OPTIONS"} or path in SCANNED
                               or path.startswith(ADMINISTRATION)), NOT_SCANNED
        if not served:
            status = 403
        elif len(kinds) > 1 or not all(JSON.fullmatch(kind) for kind in kinds):
            status, message = 415, NOT_JSON
        else:
            if path == MODELS and LINE:
                send = await _with_plan_usage(send, LINE)
            return await self.app(scope, receive, _with_error_kind(send) if path in ORDINARY else send)
        await send({"type": "http.response.start", "status": status, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": json.dumps({"error": {"message": message}}).encode()})


def _record_scan(data: dict[str, object], block: str | None, seconds: float, failed: bool, *, refused: bool) -> None:
    """Put the scan's time and outcome on litellm's metadata block, and before a refusal on the block
    that litellm builds the refused call's row from too. A pass-through route has no block of its own."""
    if block is None:
        return
    value = data.get(block)
    if not isinstance(value, dict) or "user_api_key_hash" not in value:
        return
    own = cast("dict[str, object]", value)
    existing = own.get("spend_logs_metadata")
    logs: dict[str, object] = cast("dict[str, object]", existing) if isinstance(existing, dict) else {}
    logs["scan_seconds"] = round(seconds, 3)
    logs["scan_failed"] = failed
    own["spend_logs_metadata"] = logs
    if refused and block != "metadata":
        existing_metadata = data.get("metadata")
        if isinstance(existing_metadata, dict):
            metadata = cast("dict[str, object]", existing_metadata)
        else:
            metadata = {}
            data["metadata"] = metadata
        metadata["spend_logs_metadata"] = logs


def _redact(data: dict[str, object], block: str | None) -> DLPVerdict:
    """Redact what the caller sent. litellm adds facts of its own beside it and does not send them on: the hash
    of the caller's key looks like a secret, and a new call id would cost a scan each time. It adds none
    on a pass-through route."""
    if block is None:
        return redact_request(data)
    own = data.get(block)
    added_key = isinstance(own, dict) and "user_api_key_hash" in own

    def added(path: tuple[str | int, ...]) -> bool:
        return (path[0] in {"secret_fields", "proxy_server_request", "litellm_call_id"}
                or len(path) > 1 and added_key and path[0] == block and str(path[1]).startswith("user_api_key"))

    return redact_request(data, ignore=added)


def _retry_after(error: Exception) -> str | None:
    """The provider's Retry-After, if it is a valid one. Where litellm keeps it depends on the route."""
    places: tuple[object, ...] = (getattr(error, "litellm_response_headers", None), getattr(error, "headers", None),
                                  getattr(getattr(error, "response", None), "headers", None))
    for headers in places:
        retry = cast("Mapping[str, object]", headers).get("retry-after") if isinstance(headers, Mapping) else None
        if not isinstance(retry, str):
            continue
        if re.fullmatch("[0-9]{1,9}", retry):
            return retry
        try:
            return format_datetime(parsedate_to_datetime(retry), usegmt=True)
        except (TypeError, ValueError):
            continue
    return None


def _no_credit(status: int, error: Exception) -> bool:
    """Our budget is spent, or the provider's account is empty: some providers say that with a 400 or a 429, and OpenAI
    only in the code of its answer. litellm writes a fallback's error behind the first one's, which has the status."""
    if isinstance(error, BudgetExceededError) or isinstance(error, ProxyException) and error.type == "budget_exceeded":
        return True
    body = getattr(error, "body", None)
    code = cast("Mapping[str, object]", body).get("code") if isinstance(body, Mapping) else None
    return out_of_credit(status, f"{code} {split_fallback_noise(str(error))[0]}")


class Scan(CustomLogger):
    async def async_setup_proxy(self) -> None:
        """litellm calls this once before it serves, and does not start if it fails. Starlette takes no
        more middleware by then, so the gate goes in front of the finished stack."""
        from litellm.proxy import proxy_server

        app = cast(_Served, getattr(proxy_server, "app"))
        app.middleware_stack = _Gate(app.middleware_stack)
        identity.install()

    async def async_filter_listed_models(self, user_api_key_dict: UserAPIKeyAuth, model_names: Sequence[str]) -> Sequence[str]:
        """Show the models of a plan only to a caller that may use it."""
        return [name for name in model_names
                if (plan := _plan_of(name)) is None or user_api_key_dict.key_alias in CALLERS.get(plan, ())]

    async def async_pre_call_hook(self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache,
                                  data: dict[str, object], call_type: str) -> dict[str, object]:
        route = user_api_key_dict.request_route
        if route == CLAUDE_CODES and CLAUDE_PLAN in CALLERS:
            if user_api_key_dict.key_alias not in CALLERS[CLAUDE_PLAN]:
                raise Refusal(403, NOT_THE_PLAN)
        elif route not in SCANNED and route != CODEX_MODELS:
            raise Refusal(403, NOT_SCANNED)
        elif isinstance(model := data.get("model"), str) and _plan_of(model):
            raise Refusal(400, PLAN_BY_AGENT)
        report = partial(log, "scan_request", route, caller=user_api_key_dict.key_alias)
        # A caller can put user_api_key_hash in the provider's metadata too.
        block = None
        if call_type != "pass_through_endpoint":
            block = "litellm_metadata" if route in SEPARATE_METADATA else "metadata"
        started = time.monotonic()
        try:
            verdict = await asyncio.wait_for(
                asyncio.get_running_loop().run_in_executor(SCANS, _redact, data, block), SCAN_S)
        except Exception as error:  # noqa: BLE001 - its text can quote the request
            _record_scan(data, block, time.monotonic() - started, True, refused=True)
            report("failed", reason=failure(error))
            raise Refusal(503, "the router could not scan the request for secrets") from None
        seconds = time.monotonic() - started
        _record_scan(data, block, seconds, not (verdict.ok or verdict.blocked), refused=not verdict.ok)
        if verdict.ok:
            if verdict.rules:
                report("redacted", rules=verdict.rules)
                TOLD.found(user_api_key_dict.key_alias, route, verdict.rules)
            return data
        report("refused" if verdict.blocked else "failed", reason=verdict.reason)
        if verdict.blocked:
            TOLD.found(user_api_key_dict.key_alias, route, verdict.rules or ("unknown",))
            raise Refusal(400, "the request holds a secret that the router can't remove")
        raise Refusal(503, "the router could not scan the request for secrets")

    async def async_post_call_failure_hook(self, request_data: dict[str, object], original_exception: Exception,
                                           user_api_key_dict: UserAPIKeyAuth, traceback_str: str | None = None) -> None:
        """litellm calls this once it has no retry or fallback left. The gate sends the status: litellm takes a new
        error from here on some routes, and on /v1/messages it does not."""
        if (final := FINAL.get(None)) is not None:
            final.append(original_exception)


scan = Scan()


def main() -> None:
    secret = "sk-ant-api03-" + "planted" * 3
    data: dict[str, object] = {"messages": [{"role": "user", "content": f"before {secret} after"}]}
    planted, clean = _redact(data, "metadata"), _redact({"input": "nothing to hide"}, "metadata")
    if not planted.ok or secret in json.dumps(data) or not clean.ok or clean.rules:
        raise Refused(f"the scan is not in effect: {planted.verdict}, {clean.verdict}")


if __name__ == "__main__":
    main()
