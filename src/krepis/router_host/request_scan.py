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
import re
import time
from collections.abc import Awaitable, Callable, MutableMapping
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING, Protocol, cast

from litellm.integrations.custom_logger import CustomLogger

from krepis.safe_errors import failure
from krepis.session_dlp import DLPVerdict, redact_request

from .scan_alert import Told
from .serve import Refused, log

if TYPE_CHECKING:
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy._types import UserAPIKeyAuth

#: These routes forward the caller's metadata and put litellm's own fields in litellm_metadata.
SEPARATE_METADATA = frozenset({"/v1/messages", "/responses", "/v1/responses"})
#: The routes that give the hook their whole body. The last one is for a ChatGPT login.
SCANNED = SEPARATE_METADATA | {"/chat/completions", "/v1/chat/completions", "/embeddings", "/v1/embeddings",
                              "/backend-api/codex/responses"}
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


class _Served(Protocol):
    middleware_stack: App


class Refusal(Exception):
    """The answer to a request that is not sent. litellm takes the status from `status_code`."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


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
        if not (scope["method"] in {"GET", "HEAD", "OPTIONS"} or path in SCANNED or path.startswith(ADMINISTRATION)):
            status, message = 403, NOT_SCANNED
        elif len(kinds) > 1 or not all(JSON.fullmatch(kind) for kind in kinds):
            status, message = 415, NOT_JSON
        else:
            return await self.app(scope, receive, send)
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


class Scan(CustomLogger):
    async def async_setup_proxy(self) -> None:
        """litellm calls this once before it serves, and does not start if it fails. Starlette takes no
        more middleware by then, so the gate goes in front of the finished stack."""
        from litellm.proxy import proxy_server

        app = cast(_Served, getattr(proxy_server, "app"))
        app.middleware_stack = _Gate(app.middleware_stack)

    async def async_pre_call_hook(self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache,
                                  data: dict[str, object], call_type: str) -> dict[str, object]:
        route = user_api_key_dict.request_route
        if route not in SCANNED and route != CODEX_MODELS:
            raise Refusal(403, NOT_SCANNED)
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
            if verdict.redacted:
                report("redacted", rules=verdict.redacted)
                TOLD.found(user_api_key_dict.key_alias, route, verdict.redacted)
            return data
        report("refused" if verdict.blocked else "failed", reason=verdict.reason)
        if verdict.blocked:
            TOLD.found(user_api_key_dict.key_alias, route, (verdict.reason,))
            raise Refusal(400, "the request holds a secret that the router can't remove")
        raise Refusal(503, "the router could not scan the request for secrets")


scan = Scan()


def main() -> None:
    secret = "sk-ant-api03-" + "planted" * 3
    data: dict[str, object] = {"messages": [{"role": "user", "content": f"before {secret} after"}]}
    planted, clean = _redact(data, "metadata"), _redact({"input": "nothing to hide"}, "metadata")
    if not planted.ok or secret in json.dumps(data) or not clean.ok or clean.redacted:
        raise Refused(f"the scan is not in effect: {planted.verdict}, {clean.verdict}")


if __name__ == "__main__":
    main()
