"""One Messages call on a native custodial credit route: the client every caller shares.

:func:`krepis.router.resolve_target` answers *where* a credit plan is served (a
bare loopback custodial proxy, its upstream host and the registry's prices).
This module makes the call there, so no caller re-implements the wire rules:

- **Shaping.** :func:`build_request` emits only the fields the custodial proxy
  funds, and :func:`funded_turn` cuts a returned assistant turn to the fields a
  request may repeat. A provider-added response field (such as a null
  ``citations`` list) never reaches the next request, where the proxy would
  refuse it before sending anything upstream.
- **Refusal at zero.** :func:`send` reads the proxy's health document first and
  sends nothing unless the credit route is ``api``, unexpired and above the
  retained reserve.
- **One attempt.** No ambient forward proxy, redirect, retry or endpoint
  fallback: an uncertain charge is the proxy ledger's to reconcile, never
  something a caller re-sends.
- **Named refusals.** The proxy's own error text becomes a fixed
  :class:`CreditRefusal` reason; a provider's error body is never forwarded.
- **Receipt and cost.** A response must name the routed model and an id, carry
  integer usage and a known stop reason; its cost is priced from the route's
  registry prices, and is ``None`` (unknown, never zero) when a billed token
  class has no price.

The CLI (``python -m krepis.router messages <plan> --exec-context ec2``) takes a
request on stdin and prints :func:`send`'s answer, so a caller in another
language or process needs no Anthropic client of its own.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from datetime import datetime, timezone
from decimal import Decimal
from email.message import Message
from http.client import HTTPResponse
from typing import IO, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union, cast
from urllib.parse import urlsplit
from uuid import uuid4

Json = Dict[str, object]

#: The block fields the custodial proxy funds, per block type; anything else is refused there.
FUNDED_BLOCK_FIELDS: Mapping[str, Tuple[str, ...]] = {
    "text": ("type", "text"),
    "tool_use": ("type", "id", "name", "input"),
    "tool_result": ("type", "tool_use_id", "content", "is_error"),
}
#: Stop reasons that are a complete, billed answer. ``max_tokens`` is a complete answer cut at
#: the output bound: the caller decides what it means for its task.
STOP_REASONS = ("end_turn", "tool_use", "max_tokens", "stop_sequence")
#: The custodial proxy's own error messages, each with the fixed reason a caller may record.
#: Matched in order: an admission refusal is wrapped inside the proxy's "could not reach" text.
PROXY_REFUSALS = (
    ("credit admission refused", "credit proxy refused admission; no upstream request sent"),
    ("BLOCKED by LLM egress proxy", "credit proxy DLP blocked the request"),
    ("LLM egress proxy could not scan", "credit proxy could not scan the request"),
    ("LLM egress proxy could not reach upstream", "credit proxy could not reach the provider"),
)
RESPONSE_LIMIT = 16 * 1024 * 1024
REQUEST_LIMIT = 1_000_000
LONG_CONTEXT_TOKENS = 200_000
USAGE_FIELDS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
PRICE_FIELDS = {"input_tokens": "cost_per_1m_input", "output_tokens": "cost_per_1m_output",
                "cache_read_input_tokens": "cost_per_1m_cache_read",
                "cache_creation_input_tokens": "cost_per_1m_cache_write"}


class CreditRefusal(RuntimeError):
    """A certain refusal: nothing was billed, or the answer cannot be used as sent.

    ``reason`` is fixed text from this module, safe to record; it never carries
    a provider body, a host diagnostic or a credential.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason: str = reason


def _object(value: object) -> Json:
    return cast(Json, value) if isinstance(value, dict) else {}


def endpoint(route: Mapping[str, object]) -> Dict[str, str]:
    """The Messages and health URLs of a resolved native Anthropic credit route, validated."""
    if route.get("kind", "api") != "api" or route.get("route") != "egress_proxy" or route.get("wire") != "anthropic":
        raise ValueError("not a native Anthropic custodial route")
    base = route.get("api_base_url")
    address = urlsplit(base if isinstance(base, str) else "")
    if (address.scheme != "http" or address.hostname not in ("127.0.0.1", "localhost", "::1")
            or not address.port or address.username or address.password or address.query
            or address.fragment or address.path not in ("", "/")):
        raise ValueError("credit route requires a bare loopback custodial proxy")
    model, host = route.get("deployment_id"), route.get("upstream_host")
    for value in (model, host):
        if not isinstance(value, str) or not value or any(c.isspace() for c in value):
            raise ValueError("incomplete credit route")
    root = cast(str, base).rstrip("/")
    return {"model": cast(str, model), "messages_url": root + "/v1/messages",
            "health_url": root + "/__proxy_health__", "upstream_host": cast(str, host)}


def _funded_block(block: object, *, turn: bool) -> Json:
    item = _object(block)
    kind = item.get("type")
    fields = FUNDED_BLOCK_FIELDS.get(kind) if isinstance(kind, str) else None
    if fields is None or (turn and (kind == "tool_result" or any(f not in item for f in fields))):
        raise (CreditRefusal("unsupported response block in an assistant turn") if turn
               else ValueError("only text and client tool blocks are funded"))
    kept = {f: item[f] for f in fields if f in item}
    if kind == "tool_result" and not isinstance(kept.get("content"), str):
        raise ValueError("a tool result is text")
    return kept


def funded_turn(content: object) -> List[Json]:
    """A returned assistant turn as a later request may repeat it: each block cut to its funded
    fields. A block type the proxy does not fund is refused here, by name, before any call."""
    if not isinstance(content, list):
        raise CreditRefusal("assistant turn is not a list of blocks")
    return [_funded_block(block, turn=True) for block in cast(List[object], content)]


def _funded_message(message: object) -> Json:
    item = _object(message)
    role, content = item.get("role"), item.get("content")
    if role not in ("user", "assistant"):
        raise ValueError("a message is a user or assistant turn")
    if isinstance(content, str):
        return {"role": role, "content": content}
    if not isinstance(content, list) or not content:
        raise ValueError("message content is text or a nonempty list of blocks")
    return {"role": role, "content": [_funded_block(b, turn=False) for b in cast(List[object], content)]}


def build_request(route: Mapping[str, object], messages: Sequence[object], *, max_tokens: int,
                  system: Optional[str] = None, tools: Optional[Sequence[object]] = None,
                  tool_choice: Optional[Mapping[str, object]] = None, user_id: Optional[str] = None) -> Json:
    """The request body, in the proxy's funded vocabulary only."""
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    turns = [_funded_message(m) for m in messages]
    if not turns or turns[-1]["role"] != "user":
        raise ValueError("a request ends with a user turn")
    body: Json = {"model": endpoint(route)["model"], "max_tokens": max_tokens, "messages": turns}
    if system:
        body["system"] = system
    if tools:
        body["tools"] = [{k: v for k, v in _object(t).items() if k in ("name", "description", "input_schema")}
                         for t in tools]
    if tool_choice:
        if not tools:
            raise ValueError("tool choice requires declared tools")
        body["tool_choice"] = dict(tool_choice)
    if user_id:
        if len(user_id) > 256:
            raise ValueError("user_id is at most 256 characters")
        body["metadata"] = {"user_id": user_id}
    return body


def credit_open(state: object, *, reserve_microusd: int, now: Optional[datetime] = None) -> bool:
    """The proxy's credit snapshot is on the API route, unexpired and above the retained reserve."""
    snapshot = _object(state)
    available, held, expires = (snapshot.get("available_microusd"), snapshot.get("reserve_microusd", 0),
                                snapshot.get("expires_at"))
    if (snapshot.get("route") != "api" or type(available) is not int or type(held) is not int
            or type(reserve_microusd) is not int or reserve_microusd < 0 or not isinstance(expires, str)):
        return False
    try:
        expiry = datetime.fromisoformat(expires.replace("Z", "+00:00"))
    except ValueError:
        return False
    return (expiry.tzinfo is not None and (now or datetime.now(timezone.utc)) < expiry
            and available > max(reserve_microusd, held))


def price(route: Mapping[str, object], usage: Mapping[str, int]) -> Optional[float]:
    """USD for one response from the route's registry prices; None when any billed class is unpriced
    (or the input reached the long-context tier, which a single registry price does not cover)."""
    rates = _object(route.get("cache_pricing"))
    if sum(usage[k] for k in USAGE_FIELDS if k != "output_tokens") > LONG_CONTEXT_TOKENS:
        return None
    total = Decimal(0)
    for field, key in PRICE_FIELDS.items():
        if usage[field]:
            rate = rates.get(key)
            if not isinstance(rate, (int, float)) or isinstance(rate, bool) or rate < 0:
                return None
            total += Decimal(usage[field]) * Decimal(str(rate)) / Decimal(1_000_000)
    return float(total)


def worst_case_usd(route: Mapping[str, object], body: bytes, max_tokens: int) -> Optional[float]:
    """The most one request can cost, bounded the way the custodial proxy bounds its reservation:
    input at twice the wire bytes plus 8192 framing tokens at the highest input-class rate, and
    the whole output ceiling. None when the route carries no input or output price."""
    rates = _object(route.get("cache_pricing"))
    inputs = [r for k in ("cost_per_1m_input", "cost_per_1m_cache_read", "cost_per_1m_cache_write")
              for r in (rates.get(k),) if isinstance(r, (int, float)) and not isinstance(r, bool)]
    output = rates.get("cost_per_1m_output")
    if not inputs or not isinstance(output, (int, float)) or isinstance(output, bool):
        return None
    tokens = 2 * len(body) + 8192
    return (tokens * max(inputs) + max_tokens * output) / 1_000_000


Opener = Callable[[Union[str, urllib.request.Request], float], HTTPResponse]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: urllib.request.Request, fp: IO[bytes], code: int, msg: str,
                         headers: Message, newurl: str) -> Optional[urllib.request.Request]:
        raise urllib.error.HTTPError(req.full_url, code, "credit redirects refused", headers, fp)


def _open(request: Union[str, urllib.request.Request], timeout: float) -> HTTPResponse:
    # No ambient forward proxy and no redirects: the loopback proxy is the only hop.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    return cast(HTTPResponse, opener.open(request, timeout=timeout))


def _read_json(response: HTTPResponse) -> Json:
    data = response.read(RESPONSE_LIMIT + 1)
    if len(data) > RESPONSE_LIMIT:
        raise CreditRefusal("credit response too large")
    try:
        result: object = json.loads(data)
    except ValueError:
        raise CreditRefusal("credit response is not JSON") from None
    if not isinstance(result, dict):
        raise CreditRefusal("credit response is not a JSON object")
    return cast(Json, result)


def proxy_refusal(exc: urllib.error.HTTPError) -> CreditRefusal:
    """An HTTP error from the proxy as a fixed reason: the proxy's own refusal by name, else the
    bare status (an uncertain provider failure the proxy ledger reconciles)."""
    try:
        body: object = json.loads(exc.read(65536) or b"{}")
    except (ValueError, OSError):
        body = {}
    message = _object(_object(body).get("error")).get("message")
    for marker, text in PROXY_REFUSALS:
        if isinstance(message, str) and marker in message:
            return CreditRefusal(f"HTTP {exc.code}: {text}")
    return CreditRefusal(f"HTTP {exc.code}: credit call failed; outcome reconciled by the proxy ledger")


def check(route: Mapping[str, object], *, reserve_microusd: int, timeout: float = 30,
          opener: Opener = _open) -> None:
    """Refuse unless the proxy's health says the credit route is open above the reserve. Sends
    nothing upstream: a caller may ask this before taking work it would spend credit on."""
    try:
        with opener(endpoint(route)["health_url"], timeout) as response:
            health = _read_json(response)
    except (OSError, CreditRefusal):
        raise CreditRefusal("credit proxy health unreadable; nothing sent") from None
    if health.get("credit_upstream_retry_allowed") is not False or not credit_open(
            health.get("credit_budget"), reserve_microusd=reserve_microusd):
        raise CreditRefusal("credit is closed or at its reserve; nothing sent")


def send(route: Mapping[str, object], body: Mapping[str, object], *, reserve_microusd: int,
         timeout: float = 600, trace_id: Optional[str] = None, max_usd: Optional[float] = None,
         opener: Opener = _open) -> Json:
    """One Messages call through the custodial proxy. Returns ``{"id", "model", "content",
    "stop_reason", "usage", "cost_usd"}``; raises :class:`CreditRefusal` for every certain
    refusal and for any answer that cannot be used as sent. ``max_usd`` refuses, before anything
    is sent, a request whose worst case (:func:`worst_case_usd`) exceeds it or cannot be priced."""
    target = endpoint(route)
    data = json.dumps(body).encode()
    if len(data) > REQUEST_LIMIT:
        raise CreditRefusal("credit request too large")
    if body.get("model") != target["model"]:
        raise CreditRefusal("request names a model the route does not serve")
    if max_usd is not None:
        ceiling = body.get("max_tokens")
        worst = worst_case_usd(route, data, ceiling) if type(ceiling) is int else None
        if worst is None or worst > max_usd:
            raise CreditRefusal("request worst case exceeds the per-call cap; nothing sent")
    check(route, reserve_microusd=reserve_microusd, timeout=timeout, opener=opener)
    request = urllib.request.Request(target["messages_url"], method="POST", data=data, headers={
        "Content-Type": "application/json", "anthropic-version": "2023-06-01",
        "x-api-key": "custodial-placeholder", "X-Upstream-Host": target["upstream_host"],
        "x-llm-trace-id": trace_id or uuid4().hex})
    try:
        with opener(request, timeout) as response:
            result = _read_json(response)
    except urllib.error.HTTPError as exc:
        raise proxy_refusal(exc) from None
    receipt = result.get("id")
    if result.get("model") != target["model"] or not isinstance(receipt, str) or not receipt:
        raise CreditRefusal("incomplete or unexpected provider receipt")
    raw = _object(result.get("usage"))
    usage: Dict[str, int] = {}
    for field in USAGE_FIELDS:
        value = raw.get(field, 0 if field.startswith("cache_") else None)
        if type(value) is not int or value < 0:
            raise CreditRefusal("unknown token usage")
        usage[field] = value
    content, stop = result.get("content"), result.get("stop_reason")
    if stop not in STOP_REASONS or not isinstance(content, list):
        raise CreditRefusal("incomplete provider response")
    return {"id": receipt, "model": target["model"], "content": cast(List[object], content),
            "stop_reason": stop, "usage": usage, "cost_usd": price(route, usage)}
