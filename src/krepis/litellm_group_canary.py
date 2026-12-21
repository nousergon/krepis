"""Check LiteLLM group primaries, endpoint availability and admission limits."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from collections.abc import Mapping
from http.client import HTTPException
from pathlib import Path
from typing import Annotated, NamedTuple, Union, cast

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator
from typing_extensions import TypedDict

from krepis import model_registry as _mr
from krepis._registry_check_inputs import (
    CheckResult, InputError, MembershipRegistryInput, Name, load_input, read_input,
    read_source, run_check,
)

# Share the established router HTTP and credential handling.
from krepis.probe_llm_capabilities import _post, _validate_url  # pyright: ignore[reportPrivateUsage]
from krepis.probe_llm_capabilities import ProbeError, resolve_api_key

DEFAULT_TIMEOUT = 120


_CANARY_MESSAGES = [{"role": "user", "content": "ok"}]
_CANARY_MAX_TOKENS = 1


_ANTHROPIC_PROBE_MAX_TOKENS = 1


class _ModelEntry(TypedDict, total=False):
    """The one field of a registry ``models`` entry read here."""

    model: str


class Primaries(NamedTuple):
    """Each in-scope group's declared primary, and the groups with no members."""

    expected: dict[str, str]
    empty: tuple[str, ...]


def load_expected_primaries(registry_path: Path) -> Primaries:
    """Return {group: upstream model string of its DECLARED primary}.

    A group is in scope unless every member declares ``execution_transport:
    native``; the native runtime observer owns those. A group with no members
    cannot be probed, so it is named rather than skipped.
    """

    document = load_input(registry_path, MembershipRegistryInput.model_validate)
    registry = _mr.Registry(registry_path, document.model_dump(exclude_unset=True))

    models = cast(Mapping[str, _ModelEntry], registry.models)
    out: dict[str, str] = {}
    empty: list[str] = []
    for group, chain in registry.groups.items():
        if not chain:
            empty.append(group)
            continue

        unknown = [mid for mid in chain if mid not in models]
        if unknown:
            raise InputError(
                registry_path,
                f"group {group!r} names primary {unknown[0]!r}, which is not in models",
            )

        if all(_mr.entry_transport(registry.models[mid]) == "native" for mid in chain):
            continue

        live = registry.live_group_ids(group)
        if not live:
            raise InputError(
                registry_path,
                f"group {group!r} has no live members — nothing to canary. Every "
                "member is deprecated or unavailable, which is a registry defect "
                "the R2 validator should have caught."
            )
        model = models[live[0]].get("model")
        if not isinstance(model, str) or not model.strip():
            raise InputError(registry_path, f"primary model {live[0]!r} needs a model name")
        out[group] = model
    return Primaries(out, tuple(sorted(empty)))


class _ProbeExtras(TypedDict, total=False):
    endpoint: str
    anthropic_endpoint_healthy: bool
    probe_input_tokens: str
    admission_floor_verified: int


class ProbeResult(_ProbeExtras):
    """One group's canary verdict, as printed and as emitted under ``--json``."""

    group: str
    expected_primary: str
    served_model: str | None
    healthy: bool
    detail: str


class AnthropicProbeResult(TypedDict):
    """The ``/v1/messages`` half of a group's verdict."""

    group: str
    endpoint: str
    healthy: bool
    detail: str


class _LitellmParams(TypedDict, total=False):
    tpm: int | None
    model: str


class _DeploymentParams(TypedDict, total=False):
    litellm_params: _LitellmParams | None


class Deployment(_DeploymentParams):
    """One row of the running router's ``/model/info`` ``data`` list."""

    model_name: Name


_Deployments = Annotated[list[Deployment], Field(min_length=1)]


class _DeploymentResponse(TypedDict):
    data: _Deployments


_DEPLOYMENT_BODY = TypeAdapter(Union[_Deployments, _DeploymentResponse])


class _CompletionResponse(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    model: Name


class _MessagesResponse(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    type: str = ""
    content: list[dict[str, object]] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_message(self) -> _MessagesResponse:
        if "content" not in self.model_fields_set and self.type != "message":
            raise ValueError("expected an Anthropic Messages response")
        return self


class AdmissionFinding(TypedDict):
    """A deployment whose ``tpm`` would refuse a normal-sized prompt."""

    model_name: str
    tpm: int
    must_admit: int
    detail: str


def _http_error_detail(url: str, error: urllib.error.HTTPError) -> str:
    return read_source(url, lambda: error.read().decode(errors="replace"))[:300]


def probe_group(
    group: str, expected_primary: str, *, router_url: str, api_key: str, timeout: int
) -> ProbeResult:
    """Issue one real completion for *group* and report what served it."""

    result: ProbeResult = {
        "group": group,
        "expected_primary": expected_primary,
        "served_model": None,
        "healthy": False,
        "detail": "",
    }
    url = f"{router_url.rstrip('/')}/v1/chat/completions"
    try:
        body = _post(
            url,
            {
                "model": group,
                "messages": _CANARY_MESSAGES,
                "max_tokens": _CANARY_MAX_TOKENS,
            },
            api_key,
            timeout,
        )
    except urllib.error.HTTPError as exc:
        detail = _http_error_detail(url, exc)
        result["detail"] = f"HTTP {exc.code}: {detail}"
        return result
    except InputError:
        raise
    except (OSError, ValueError, ProbeError, HTTPException) as exc:
        raise InputError(url, exc) from exc

    try:
        served = _CompletionResponse.model_validate(body).model
    except ValidationError as exc:
        raise InputError(url, exc) from exc

    result["served_model"] = served

    if served == group or _same_model(served, expected_primary):
        result["healthy"] = True
        result["detail"] = "served by declared primary"
    else:
        result["detail"] = (
            f"DEGRADED — served by {served!r}, not the declared primary "
            f"{expected_primary!r}. The group is answering, so nothing else "
            f"will alarm, but it is on a fallback."
        )
    return result


def _is_admission_refusal(detail: str) -> bool:
    """True when a 429 came from the deployment SELECTOR, not a real limit."""

    return "No deployments available" in detail and "cooldown_list=[]" in detail


def probe_group_anthropic(
    group: str, *, router_url: str, api_key: str, timeout: int
) -> AnthropicProbeResult:
    """Probe *group* over ``/v1/messages`` — the endpoint clients actually use."""

    result: AnthropicProbeResult = {
        "group": group,
        "endpoint": "/v1/messages",
        "healthy": False,
        "detail": "",
    }
    url = f"{router_url.rstrip('/')}/v1/messages"
    try:
        body = _post(
            url,
            {
                "model": group,
                "max_tokens": _ANTHROPIC_PROBE_MAX_TOKENS,
                "messages": [{"role": "user", "content": "ok"}],
            },
            api_key,
            timeout,
        )
    except urllib.error.HTTPError as exc:
        detail = _http_error_detail(url, exc)
        if _is_admission_refusal(detail):
            result["detail"] = (
                f"HTTP {exc.code}: the router ADMITTED NO DEPLOYMENT — this is "
                f"a selector filter, not a cooldown, and it will not clear on "
                f"its own. {detail}"
            )
        else:
            result["detail"] = f"HTTP {exc.code}: {detail}"
        return result
    except InputError:
        raise
    except (OSError, ValueError, ProbeError, HTTPException) as exc:
        raise InputError(url, exc) from exc

    try:
        _MessagesResponse.model_validate(body)
    except ValidationError as exc:
        raise InputError(url, exc) from exc

    result["healthy"] = True
    result["detail"] = "answered on the Anthropic Messages endpoint"
    return result


def audit_admission_limits(
    deployments: list[Deployment], *, must_admit: int
) -> list[AdmissionFinding]:
    """Flag any deployment the router would refuse a normal-sized prompt on."""

    findings: list[AdmissionFinding] = []
    for dep in deployments:
        params = dep.get("litellm_params") or {}
        tpm = params.get("tpm")
        if tpm is None:
            continue
        if tpm < must_admit:
            findings.append(
                {
                    "model_name": dep["model_name"],
                    "tpm": tpm,
                    "must_admit": must_admit,
                    "detail": (
                        f"tpm={tpm} is below the {must_admit}-token floor this "
                        f"fleet sends. usage-based-routing applies tpm as a "
                        f"per-request admission gate, so any prompt above it is "
                        f"refused permanently with 'No deployments available … "
                        f"cooldown_list=[]'."
                    ),
                }
            )
    return findings


def fetch_deployments(router_url: str, api_key: str, timeout: int) -> list[Deployment]:
    """Ask the RUNNING router what deployments it is actually serving."""
    _validate_url(router_url)
    req = urllib.request.Request(  # noqa: S310 — scheme validated above
        f"{router_url.rstrip('/')}/model/info",
        headers={"Authorization": f"Bearer {api_key}"},
        method="GET",
    )
    def read() -> str:
        with urllib.request.urlopen(req, timeout=timeout) as response:  # noqa: S310
            return response.read().decode("utf-8")

    body = read_input(
        req.full_url, read, lambda value: _DEPLOYMENT_BODY.validate_python(value, strict=True),
        format="json",
    )
    return body["data"] if isinstance(body, dict) else body


def _same_model(served: str, expected: str) -> bool:
    """Compare model identifiers across provider-slug formats."""

    return served.rsplit("/", 1)[-1] == expected.rsplit("/", 1)[-1]


def run(
    expected: Mapping[str, str], router_url: str, timeout: int, must_admit: int
) -> list[ProbeResult]:
    try:
        api_key = resolve_api_key()
    except (OSError, ValueError, RuntimeError) as exc:
        raise InputError("router API key", exc) from exc
    results: list[ProbeResult] = []
    for group, primary in sorted(expected.items()):
        r = probe_group(
            group, primary, router_url=router_url, api_key=api_key, timeout=timeout
        )
        r["endpoint"] = "/v1/chat/completions"

        anth = probe_group_anthropic(
            group, router_url=router_url, api_key=api_key, timeout=timeout
        )
        r["anthropic_endpoint_healthy"] = anth["healthy"]
        if not anth["healthy"]:
            r["healthy"] = False
            r["detail"] += f" | /v1/messages FAILED: {anth['detail']}"
        results.append(r)

    deployments = fetch_deployments(router_url, api_key, timeout)

    params_by_name = {d["model_name"]: d.get("litellm_params") for d in deployments}
    for finding in audit_admission_limits(deployments, must_admit=must_admit):
        name = finding["model_name"]
        for r in results:
            if r["group"] == name:
                r["healthy"] = False
                r["detail"] = f"{r['detail']} | ADMISSION: {finding['detail']}"
                break
        else:
            results.append(
                {
                    "group": name,
                    "endpoint": "(static)",
                    "expected_primary": (params_by_name.get(name) or {}).get(
                        "model", ""
                    ),
                    "served_model": None,
                    "healthy": False,
                    "detail": f"ADMISSION: {finding['detail']}",
                }
            )

    for r in results:
        r["probe_input_tokens"] = "minimal"
        r["admission_floor_verified"] = must_admit
    return results


def _print_results(results: list[ProbeResult], must_admit: int, as_json: bool) -> None:
    if as_json:
        print(json.dumps(results, indent=2))
    else:
        for r in results:
            mark = "OK  " if r["healthy"] else "FAIL"
            print(
                f"{mark} {r['group']:<6} served={r['served_model']!r:<40} {r['detail']}"
            )

        print(
            f"\nProbed: /v1/chat/completions + /v1/messages at minimal size; "
            f"admission limits audited statically against a "
            f"{must_admit}-token floor."
        )

    degraded = [r for r in results if not r["healthy"]]
    if degraded:
        names = ", ".join(r["group"] for r in degraded)
        print(
            f"\n{len(degraded)} of {len(results)} group(s) NOT on their declared "
            f"primary: {names}",
            file=sys.stderr,
        )
        return

    summary = f"\nAll {len(results)} group(s) served by their declared primary."
    print(summary, file=sys.stderr if as_json else sys.stdout)


def check(
    registry: Path, router_url: str, timeout: int, must_admit: int, *, as_json: bool = False
) -> CheckResult:
    """Probe every in-scope group; a group with no members is unexamined."""
    primaries = load_expected_primaries(registry)
    given = len(primaries.expected) + len(primaries.empty)
    results: list[ProbeResult] = []
    if given and not primaries.empty:
        results = run(primaries.expected, router_url, timeout, must_admit)
    return CheckResult(
        source=registry,
        item="API model groups",
        given=given,
        examined=len(primaries.expected),
        findings=sum(not r["healthy"] for r in results),
        report=lambda: _print_results(results, must_admit, as_json),
        unexamined=primaries.empty,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--registry", required=True, type=Path)
    ap.add_argument("--router-url", required=True)
    ap.add_argument("--must-admit-input-tokens", required=True, type=int)
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    ap.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="emit machine-readable results",
    )
    args = ap.parse_args(argv)
    if cast(int, args.timeout) <= 0:
        ap.error("--timeout must be positive")
    if cast(int, args.must_admit_input_tokens) <= 0:
        ap.error("--must-admit-input-tokens must be positive")

    return run_check(lambda: check(
        cast(Path, args.registry),
        cast(str, args.router_url),
        cast(int, args.timeout),
        cast(int, args.must_admit_input_tokens),
        as_json=cast(bool, args.as_json),
    ))


if __name__ == "__main__":
    raise SystemExit(main())
