"""Probe declared LLM capabilities against router responses.

Set LLM_MODEL_REGISTRY_PATH and LITELLM_MASTER_KEY for the target deployment.
For egress-routed models, set LITELLM_EGRESS_ROUTE_TABLE to the deployment's
table name in the installed nousergon-lib egress contract.

The probe checks structured outputs, forced tools, web search, and streaming.
Prompt caching and batch capabilities require separate multi-request checks.
Exit status 0 means observed, 1 means a mismatch, and 2 means unavailable."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from importlib import import_module
from pathlib import Path
from typing import Callable, cast

from krepis import model_registry as _mr
from krepis._registry_check_inputs import model_document, read_input
from krepis.model_registry import RegistryMapping
from krepis.router import resolve_router_credential

DEFAULT_TIMEOUT = 120

_INCONCLUSIVE_HTTP = frozenset({429, 500, 502, 503, 504})
_INCONCLUSIVE_RETRY_S = 5.0


def _inconclusive(exc: BaseException) -> bool:
    return isinstance(exc, urllib.error.HTTPError) and exc.code in _INCONCLUSIVE_HTTP


def _urlopen_retrying(
    req: urllib.request.Request, timeout: int
) -> http.client.HTTPResponse:
    """`urlopen` with ONE retry on a quota/availability answer."""
    try:
        return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310 — scheme validated by _validate_url
    except urllib.error.HTTPError as exc:
        if not _inconclusive(exc):
            raise
        exc.read()  # drain so the connection can be reused
        time.sleep(_INCONCLUSIVE_RETRY_S)
        return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310 — see above


PHASE_1_CAPABILITIES = (
    "structured_outputs",
    "tool_choice",
    "web_search",
    "streaming",
)

PHASE_2_DEFERRED_CAPABILITIES = (
    "prompt_caching",
    "automatic_prefix_caching",
    "batches",
)

_SCHEMA_NAME = "capability_probe_response"
_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}
_STRUCTURED_MAX_TOKENS = 64
_STRUCTURED_PROMPT = (
    'Reply with a JSON object containing one field, "answer", whose value '
    'is the single word "ok".'
)

_TOOL_NAME = "capability_probe_tool"
_TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": _TOOL_NAME,
        "description": "Record a single probe value.",
        "parameters": {
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        },
    },
}
_TOOL_CHOICE_MAX_TOKENS = 64
_TOOL_CHOICE_PROMPT = f'Call the {_TOOL_NAME} function with value set to "ok".'

_WEB_SEARCH_MAX_TOKENS = 600
_WEB_SEARCH_PROMPT = (
    "Search the web and tell me: what is today's date? Cite your source."
)
_WEB_SEARCH_MECHANISM_PROVIDERS = ("openrouter", "anthropic")

_STREAMING_MAX_TOKENS = 64
_STREAMING_PROMPT = (
    "Count from one to ten, one number per line, using words not digits."
)

_STREAMING_MIN_CHUNKS = 2

_STREAMING_MAX_FRAMES = 200


class ProbeError(RuntimeError):
    """The probe could not run — distinct from a capability failing it."""


_ALLOWED_SCHEMES = ("http", "https")


def _validate_url(url: str) -> str:
    scheme = urllib.parse.urlparse(url).scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise ProbeError(
            f"refusing to open {url!r}: scheme {scheme!r} is not one of "
            f"{_ALLOWED_SCHEMES}"
        )
    return url


def _post(
    url: str, payload: RegistryMapping, api_key: str, timeout: int
) -> RegistryMapping:
    _validate_url(url)  # scheme allowlisted above
    req = urllib.request.Request(  # noqa: S310 — scheme validated by _validate_url
        url,
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with _urlopen_retrying(req, timeout) as resp:
        return read_input(url, lambda: resp.read().decode(), model_document, format="json")


def _post_stream(
    url: str, payload: RegistryMapping, api_key: str, timeout: int
) -> tuple[int, str | None]:
    """POST expecting `text/event-stream`; return (delta chunk count, finish)."""
    _validate_url(url)  # scheme allowlisted above
    req = urllib.request.Request(  # noqa: S310 — scheme validated by _validate_url
        url,
        data=json.dumps({**payload, "stream": True}).encode(),
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    chunks = 0
    finish: str | None = None
    with _urlopen_retrying(req, timeout) as resp:
        for frame_no, raw in enumerate(resp):
            if frame_no >= _STREAMING_MAX_FRAMES:
                break
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:") :].strip()
            if data == "[DONE]":
                break
            try:
                frame = cast("RegistryMapping", json.loads(data))
            except json.JSONDecodeError:
                continue
            for choice in cast("list[RegistryMapping]", frame.get("choices") or []):
                delta = cast("RegistryMapping", choice.get("delta") or {})
                if delta.get("content") or delta.get("reasoning_content"):
                    chunks += 1
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
            if chunks >= _STREAMING_MIN_CHUNKS:
                break
    return chunks, finish


def resolve_api_key() -> str:
    """Resolve the key through the shared router credential chain."""
    key = resolve_router_credential()
    if not key:
        raise ProbeError(
            "LITELLM_MASTER_KEY is required to authenticate with the router"
        )
    return key


def _configured_upstream_hosts() -> frozenset[str]:
    table = os.environ.get("LITELLM_EGRESS_ROUTE_TABLE")
    if not table:
        raise ProbeError(
            "set LITELLM_EGRESS_ROUTE_TABLE to the deployment's egress-proxy route table"
        )
    try:
        routes = import_module("nousergon_lib.egress.routes")
        upstream_hosts = cast(Callable[[str], frozenset[str]], routes.upstream_hosts)
        hosts = upstream_hosts(table)
    except (
        AttributeError,
        ImportError,
        KeyError,
        OSError,
        RuntimeError,
        ValueError,
    ) as exc:
        raise ProbeError(
            f"could not derive this host's egress-proxy route table: {exc}"
        ) from exc
    if not hosts:
        raise ProbeError(f"published egress-proxy route table {table!r} is empty")
    return hosts


def _find_registry() -> Path:
    try:
        return _mr.find_registry(configured_only=True)
    except FileNotFoundError as exc:
        raise ProbeError(str(exc)) from exc


def _matches_schema(value: object, schema: RegistryMapping) -> bool:
    expected_type = schema.get("type")
    if expected_type == "object":
        if not isinstance(value, dict):
            return False
        obj = cast("dict[object, object]", value)
        for req in schema.get("required", []):
            if req not in obj:
                return False
        props = cast("dict[str, RegistryMapping]", schema.get("properties", {}))
        if schema.get("additionalProperties") is False:
            if any(k not in props for k in obj):
                return False
        for key, subschema in props.items():
            if key in obj and not _matches_schema(obj[key], subschema):
                return False
        return True
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type in ("integer",):
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "array":
        return isinstance(value, list)
    return True  # unknown/unconstrained type keyword — do not fail on it


def probe_structured_outputs(
    entry_id: str, *, router_url: str, api_key: str, timeout: int
) -> RegistryMapping:
    result: RegistryMapping = {"applicable": True, "observed": False, "detail": ""}
    try:
        body = _post(
            f"{router_url.rstrip('/')}/v1/chat/completions",
            {
                "model": entry_id,
                "max_tokens": _STRUCTURED_MAX_TOKENS,
                "messages": [{"role": "user", "content": _STRUCTURED_PROMPT}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": _SCHEMA_NAME,
                        "strict": True,
                        "schema": _SCHEMA,
                    },
                },
            },
            api_key,
            timeout,
        )
    except urllib.error.HTTPError as exc:
        result["detail"] = (
            f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:300]}"
        )
        result["inconclusive"] = _inconclusive(exc)
        return result
    except Exception as exc:  # noqa: BLE001 — any transport failure is reportable
        result["detail"] = f"{type(exc).__name__}: {exc}"
        return result

    try:
        content = body["choices"][0]["message"]["content"] or ""
        parsed = json.loads(content)
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        result["detail"] = (
            f"response was not parseable JSON matching the schema "
            f"({type(exc).__name__}: {exc}); raw content started: "
            f"{str(body.get('choices', [{}])[0].get('message', {}).get('content', ''))[:120]!r}"
        )
        return result

    if not _matches_schema(parsed, _SCHEMA):
        result["detail"] = f"parsed JSON did not match the declared schema: {parsed!r}"
        return result

    result["observed"] = True
    result["detail"] = "json_schema request returned parseable, schema-matching JSON"
    return result


def probe_tool_choice(
    entry_id: str, *, router_url: str, api_key: str, timeout: int
) -> RegistryMapping:
    result: RegistryMapping = {"applicable": True, "observed": False, "detail": ""}
    try:
        body = _post(
            f"{router_url.rstrip('/')}/v1/chat/completions",
            {
                "model": entry_id,
                "max_tokens": _TOOL_CHOICE_MAX_TOKENS,
                "messages": [{"role": "user", "content": _TOOL_CHOICE_PROMPT}],
                "tools": [_TOOL_SPEC],
                "tool_choice": {"type": "function", "function": {"name": _TOOL_NAME}},
            },
            api_key,
            timeout,
        )
    except urllib.error.HTTPError as exc:
        result["detail"] = (
            f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:300]}"
        )
        result["inconclusive"] = _inconclusive(exc)
        return result
    except Exception as exc:  # noqa: BLE001
        result["detail"] = f"{type(exc).__name__}: {exc}"
        return result

    try:
        message = body["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        result["detail"] = f"unrecognised response shape ({type(exc).__name__}: {exc})"
        return result

    tool_calls = cast("list[RegistryMapping]", message.get("tool_calls") or [])
    called = any(
        cast("RegistryMapping", tc.get("function") or {}).get("name") == _TOOL_NAME
        for tc in tool_calls
    )
    if called:
        result["observed"] = True
        result["detail"] = "forced tool_choice produced the named tool call"
    else:
        result["detail"] = (
            f"forced tool_choice={_TOOL_NAME!r} was accepted (200) but the "
            f"response carried no matching tool_calls — "
            f"finish_reason={body['choices'][0].get('finish_reason')!r}, "
            f"content={str(message.get('content'))[:120]!r}"
        )
    return result


def probe_web_search(
    entry: RegistryMapping, *, router_url: str, api_key: str, timeout: int
) -> RegistryMapping:
    provider = entry.get("provider", "")
    entry_id = entry["id"]
    if provider not in _WEB_SEARCH_MECHANISM_PROVIDERS:
        return {
            "applicable": False,
            "observed": False,
            "detail": (
                f"no known wire-level web_search mechanism for provider "
                f"{provider!r} — nothing to probe"
            ),
        }

    result: RegistryMapping = {"applicable": True, "observed": False, "detail": ""}
    if provider == "anthropic":
        tool = {"type": "web_search_20250305", "name": "web_search", "max_uses": 1}
        extra: RegistryMapping = {
            "tools": [tool],
            "tool_choice": {"type": "tool", "name": "web_search"},
        }
    else:  # openrouter — force is not supported on this transport (krepis.llm)
        tool = {"type": "openrouter:web_search"}
        extra = {"tools": [tool], "usage": {"include": True}}

    payload = {
        "model": entry_id,
        "max_tokens": _WEB_SEARCH_MAX_TOKENS,
        "messages": [{"role": "user", "content": _WEB_SEARCH_PROMPT}],
        **extra,
    }
    try:
        body = _post(
            f"{router_url.rstrip('/')}/v1/chat/completions", payload, api_key, timeout
        )
    except urllib.error.HTTPError as exc:
        result["detail"] = (
            f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:300]}"
        )
        result["inconclusive"] = _inconclusive(exc)
        return result
    except Exception as exc:  # noqa: BLE001
        result["detail"] = f"{type(exc).__name__}: {exc}"
        return result

    usage = cast("RegistryMapping", body.get("usage") or {})
    search_count = int(usage.get("web_search_requests", 0) or 0)
    choices = cast("list[RegistryMapping]", body.get("choices") or [{}])
    message = cast("RegistryMapping", choices[0].get("message") or {})
    annotations = cast("list[RegistryMapping | None]", message.get("annotations") or [])
    has_citation = any(a and a.get("type") == "url_citation" for a in annotations)
    if search_count > 0 or has_citation:
        result["observed"] = True
        result["detail"] = (
            f"web_search tool was actually invoked "
            f"(web_search_requests={search_count}, citation={has_citation})"
        )
    else:
        result["detail"] = (
            f"web_search tool was declared (200, no error) but nothing "
            f"indicates it ran — web_search_requests=0, no url_citation "
            f"annotations; finish_reason="
            f"{choices[0].get('finish_reason')!r}"
        )
    return result


def probe_streaming(
    entry_id: str, *, router_url: str, api_key: str, timeout: int
) -> RegistryMapping:
    """Observe whether this row's route delivers a real incremental stream."""
    result: RegistryMapping = {"applicable": True, "observed": False, "detail": ""}
    try:
        chunks, finish = _post_stream(
            f"{router_url.rstrip('/')}/v1/chat/completions",
            {
                "model": entry_id,
                "max_tokens": _STREAMING_MAX_TOKENS,
                "messages": [{"role": "user", "content": _STREAMING_PROMPT}],
            },
            api_key,
            timeout,
        )
    except urllib.error.HTTPError as exc:
        result["detail"] = (
            f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:300]}"
        )
        result["inconclusive"] = _inconclusive(exc)
        return result
    except Exception as exc:  # noqa: BLE001
        result["detail"] = f"{type(exc).__name__}: {exc}"
        return result

    if chunks >= _STREAMING_MIN_CHUNKS:
        result["observed"] = True
        result["detail"] = (
            f"stream delivered {chunks} incremental content chunks "
            f"(finish_reason={finish!r})"
        )
    elif chunks == 1:
        result["detail"] = (
            "`stream: true` was accepted (200, well-formed SSE) but the whole "
            "completion arrived as ONE chunk — a buffered response wearing a "
            "stream's envelope. An `idle_timeout` against this route measures "
            "nothing, because there is no inter-chunk gap to measure "
            f"(finish_reason={finish!r})."
        )
    else:
        result["detail"] = (
            "`stream: true` was accepted (200) but no frame carried a "
            f"`choices[].delta` with content (finish_reason={finish!r})"
        )
    return result


def probe_entry(
    entry: RegistryMapping, *, router_url: str, api_key: str, timeout: int
) -> RegistryMapping:
    """Probe every phase-1 capability for one registry entry and classify."""
    entry_id = entry["id"]
    params = cast("RegistryMapping", entry.get("params") or {})
    capabilities = cast("RegistryMapping", entry.get("capabilities") or {})
    declared = {
        "structured_outputs": bool(params.get("structured_outputs", False)),
        **{
            cap: bool(capabilities.get(cap, False))
            for cap in ("tool_choice", "web_search", "streaming")
        },
    }

    observations = {
        "structured_outputs": probe_structured_outputs(
            entry_id, router_url=router_url, api_key=api_key, timeout=timeout
        ),
        "tool_choice": probe_tool_choice(
            entry_id, router_url=router_url, api_key=api_key, timeout=timeout
        ),
        "web_search": probe_web_search(
            entry, router_url=router_url, api_key=api_key, timeout=timeout
        ),
        "streaming": probe_streaming(
            entry_id, router_url=router_url, api_key=api_key, timeout=timeout
        ),
    }

    findings: list[RegistryMapping] = []
    for cap in PHASE_1_CAPABILITIES:
        obs = observations[cap]
        if not obs["applicable"]:
            status = "skipped"
        elif declared[cap] and not obs["observed"] and obs.get("inconclusive"):
            status = "inconclusive"
        elif declared[cap] and not obs["observed"]:
            status = "fail"
        elif not declared[cap] and obs["observed"]:
            status = "advisory"
        else:
            status = "ok"
        findings.append(
            {
                "capability": cap,
                "declared": declared[cap],
                "observed": obs["observed"],
                "status": status,
                "detail": obs["detail"],
            }
        )

    return {
        "id": entry_id,
        "findings": findings,
        "healthy": not any(f["status"] == "fail" for f in findings),
    }


def _unservable_from_host(entry: RegistryMapping, served: frozenset[str]) -> str | None:
    """Why *entry* can never be reached from THIS host's egress proxy, or None."""
    if entry.get("route") != "egress_proxy":
        return None
    host = entry.get("upstream_host")
    if host and host not in served:
        return (
            f"upstream_host {host!r} is not in this host's egress proxy route "
            f"table ({sorted(served)}) -- every request to it is refused with "
            f"`unknown upstream host {host!r}`, so it cannot be probed from "
            "here."
        )
    return None


def run(
    router_url: str,
    timeout: int,
    only_ids: list[str] | None = None,
) -> list[RegistryMapping]:
    registry = _mr.load_registry(_find_registry())
    live = registry.live_models
    if not live:
        raise ProbeError("registry has no live models — nothing to probe")

    api_key = resolve_api_key()
    entries = [live[mid] for mid in sorted(live) if not only_ids or mid in only_ids]
    if only_ids and not entries:
        raise ProbeError(f"--only named no live entry: {only_ids}")

    served: frozenset[str] | None = None
    if any(
        e.get("route") == "egress_proxy" and e.get("upstream_host") for e in entries
    ):
        served = _configured_upstream_hosts()

    results: list[RegistryMapping] = []
    for entry in entries:
        reason = _unservable_from_host(entry, served) if served is not None else None
        if reason is not None:
            results.append(
                {
                    "id": entry["id"],
                    "findings": [],
                    "healthy": True,
                    "unservable": reason,
                }
            )
            continue
        results.append(
            probe_entry(entry, router_url=router_url, api_key=api_key, timeout=timeout)
        )
    return results


def _print_report(results: list[RegistryMapping]) -> None:
    for r in results:
        if r.get("unservable"):
            print(f"SKIP {r['id']}")
            print(f"  · unservable from this host -- {r['unservable']}")
            continue
        mark = "OK  " if r["healthy"] else "FAIL"
        print(f"{mark} {r['id']}")
        for f in r["findings"]:
            if f["status"] == "fail":
                icon = "  ❌"
            elif f["status"] == "advisory":
                icon = "  ⚠ "
            elif f["status"] == "skipped":
                icon = "  · "
            elif f["status"] == "inconclusive":
                icon = "  ? "
            else:
                icon = "  ✓ "
            print(
                f"{icon} {f['capability']:<20} declared={f['declared']!s:<5} "
                f"observed={f['observed']!s:<5} [{f['status']}] {f['detail']}"
            )

    print(
        f"\nPhase 2 — NOT probed this run (deferred by design, see module "
        f"docstring): {', '.join(PHASE_2_DEFERRED_CAPABILITIES)}"
    )

    skipped = [r for r in results if r.get("unservable")]
    if skipped:
        print(
            f"\n{len(skipped)} of {len(results)} entr(ies) skipped as "
            f"unservable from this host: "
            f"{', '.join(r['id'] for r in skipped)}"
        )

    probed = [r for r in results if not r.get("unservable")]
    inconclusive = [
        r for r in probed if any(f["status"] == "inconclusive" for f in r["findings"])
    ]
    if inconclusive:
        print(
            f"\n{len(inconclusive)} of {len(probed)} probed entr(ies) answered a "
            f"declared capability with an HTTP quota/availability status "
            f"(inconclusive, retried once): "
            f"{', '.join(r['id'] for r in inconclusive)}",
            file=sys.stderr,
        )
    failing = [r for r in probed if not r["healthy"]]
    if failing:
        names = ", ".join(r["id"] for r in failing)
        print(
            f"\n{len(failing)} of {len(probed)} probed entr(ies) declared a "
            f"capability true that was NOT observed live: {names}",
            file=sys.stderr,
        )
    else:
        print(
            f"\nAll {len(probed)} probed entr(ies): every declared-true "
            f"capability was observed live."
        )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Probe declared LLM capabilities against router responses."
    )
    router_url = os.environ.get("LITELLM_ROUTER_URL")
    ap.add_argument(
        "--router-url",
        default=router_url,
        required=not router_url,
        help="router base URL (defaults to LITELLM_ROUTER_URL)",
    )
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    ap.add_argument(
        "--only",
        action="append",
        default=None,
        help="probe only this registry entry id (repeatable)",
    )
    ap.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="emit machine-readable results",
    )
    ap.add_argument(
        "--warn-only", action="store_true", help="report failures but exit 0"
    )
    args = ap.parse_args()

    try:
        results = run(args.router_url, args.timeout, only_ids=args.only)
    except ProbeError as exc:
        print(f"PROBE COULD NOT RUN: {exc}", file=sys.stderr)
        sys.exit(2)

    if args.as_json:
        print(json.dumps(results, indent=2))
    else:
        _print_report(results)

    if any(not r["healthy"] for r in results):
        sys.exit(0 if args.warn_only else 1)


if __name__ == "__main__":
    main()
