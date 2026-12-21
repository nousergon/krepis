"""Check upstream provider balances and report account headroom.

Each ``provider_billing`` entry whose ``balance_api.available`` is true is one
item. An entry that declares ``available: false`` with a ``reason`` is out of
scope: it is reported as unknown and published, never measured. A provider
whose balance could not be read is unexamined, so the run is unmeasurable;
one below its headroom floor, or exhausted, is a finding.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Optional, Protocol, cast

import boto3  # pyright: ignore[reportMissingTypeStubs]  # dynamic boto3 client

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from krepis._registry_check_inputs import (
    CheckResult, InputError, Name, load_input, model_document, read_input, run_check,
)
from krepis.publish_llm_model_registry_check import Finding

CHECK_ID = "provider_balance"
LABEL = "LLM provider account solvency (per model_groups provider)"
CADENCE_MINUTES = 1440  # daily
STATUS_OK = "ok"
STATUS_LOW = "low"
STATUS_EXHAUSTED = "exhausted"
STATUS_UNKNOWN = "unknown"
STATUS_ERROR = "error"
STATUS_ATTENTION = "attention"


@dataclass
class ProviderBilling:
    provider_id: str
    billing_model: str
    api_available: bool
    endpoint: str | None
    method: str | None
    auth: str | None
    headroom_field: str | None
    reason: str | None  # required when api_available is False
    ssm_key: str | None
    dashboard: str | None
    typical_weekly_usd: float | None
    headroom_floor_multiple: float | None
    headroom_floor_usd_fallback: float | None

    @property
    def headroom_floor_usd(self) -> float | None:
        if (
            self.typical_weekly_usd is not None
            and self.headroom_floor_multiple is not None
        ):
            return self.typical_weekly_usd * self.headroom_floor_multiple
        return self.headroom_floor_usd_fallback


@dataclass
class ProviderResult:
    provider: ProviderBilling
    status: str
    headroom_usd: float | None
    detail: str


class _BalanceInput(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    available: bool
    endpoint: Optional[Name] = None
    method: Optional[Name] = None
    auth: Optional[Name] = None
    headroom_field: Optional[Name] = None
    reason: Optional[Name] = None

    @model_validator(mode="after")
    def require_manual_reason(self) -> _BalanceInput:
        if not self.available and self.reason is None:
            raise ValueError("balance_api.available is false with no reason")
        return self


class _ProviderInput(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True, allow_inf_nan=False)

    billing_model: Name = "unknown"
    balance_api: _BalanceInput
    ssm_key: Optional[Name] = None
    dashboard: Optional[Name] = None
    typical_weekly_usd: Optional[float] = Field(default=None, ge=0)
    headroom_floor_multiple: Optional[float] = Field(default=None, ge=0)
    headroom_floor_usd_fallback: Optional[float] = Field(default=None, ge=0)


class _ProviderRegistry(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    provider_billing: dict[Name, _ProviderInput] = Field(min_length=1)


class _SSMReader(Protocol):
    def get_parameter(
        self, *, Name: str, WithDecryption: bool
    ) -> dict[str, dict[str, str]]: ...


class _Publisher(Protocol):
    def __call__(
        self,
        *,
        check_id: str,
        label: str,
        status: str,
        summary: str,
        cadence_minutes: int,
        findings: list[Finding],
        dry_run: bool,
    ) -> object: ...


def load_provider_billing(registry_path: Path) -> list[ProviderBilling]:
    """Parse ``provider_billing`` out of LLM_MODEL_REGISTRY.yaml."""

    registry = load_input(registry_path, _ProviderRegistry.model_validate)
    providers: list[ProviderBilling] = []
    for provider_id, entry in registry.provider_billing.items():
        balance_api = entry.balance_api
        providers.append(
            ProviderBilling(
                provider_id=provider_id,
                billing_model=entry.billing_model,
                api_available=balance_api.available,
                endpoint=balance_api.endpoint,
                method=balance_api.method,
                auth=balance_api.auth,
                headroom_field=balance_api.headroom_field,
                reason=balance_api.reason,
                ssm_key=entry.ssm_key,
                dashboard=entry.dashboard,
                typical_weekly_usd=entry.typical_weekly_usd,
                headroom_floor_multiple=entry.headroom_floor_multiple,
                headroom_floor_usd_fallback=entry.headroom_floor_usd_fallback,
            )
        )
    return providers


_SSM_VALUE = TypeAdapter(Name)


def _ssm_param(name: str, region: str) -> str:
    ssm = cast(_SSMReader, boto3.client("ssm", region_name=region))  # pyright: ignore[reportUnknownMemberType]  # boto3 generates the client
    response = ssm.get_parameter(Name=name, WithDecryption=True)
    return _SSM_VALUE.validate_python(response["Parameter"]["Value"])
def _get_json(url: str, api_key: str) -> Mapping[str, object]:
    if not url.startswith("https://"):
        raise ValueError(f"refusing non-https URL: {url!r}")
    req = urllib.request.Request(  # noqa: S310 -- scheme validated above
        url,
        headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 -- scheme validated above
        return read_input(url, lambda: resp.read().decode(), model_document, format="json")


def extract_field(payload: Mapping[str, object], dotted_path: str) -> float:
    """Read ``headroom_field`` out of a parsed JSON body."""

    if " - " in dotted_path:
        left, right = dotted_path.split(" - ", 1)
        difference = extract_field(payload, left.strip()) - extract_field(
            payload, right.strip()
        )
        if not math.isfinite(difference):
            raise ValueError(f"expected a finite balance at {dotted_path!r}")
        return difference

    node: object = payload
    for part in dotted_path.split("."):
        m = re.match(r"^([^\[\]]+)((?:\[\d+\])*)$", part)
        if not m:
            raise ValueError(f"unparseable path segment: {part!r} in {dotted_path!r}")
        key, indices = m.group(1), m.group(2)
        if not isinstance(node, Mapping) or key not in cast(
            "Mapping[str, object]", node
        ):
            raise KeyError(f"missing key {key!r} while resolving {dotted_path!r}")
        node = cast("Mapping[str, object]", node)[key]
        for idx in re.findall(r"\[(\d+)\]", indices):
            if not isinstance(node, list):
                raise ValueError(f"expected a list while resolving {dotted_path!r}")
            node = cast("list[object]", node)[int(idx)]
    if isinstance(node, bool) or not isinstance(node, (str, float, int)):
        raise ValueError(f"expected a number at {dotted_path!r}")
    amount = float(node)
    if not math.isfinite(amount):
        raise ValueError(f"expected a finite balance at {dotted_path!r}")
    return amount


def fetch_headroom(
    provider: ProviderBilling, region: str
) -> tuple[float | None, str | None]:
    """``(headroom_usd, error)``. Exactly one is non-None."""

    if not provider.ssm_key:
        return None, "no ssm_key declared for this provider in the registry"
    if not provider.endpoint or not provider.headroom_field:
        return None, "balance_api requires an endpoint and headroom_field"
    try:
        api_key = _ssm_param(provider.ssm_key, region)
    except Exception as exc:  # noqa: BLE001 — a credential failure is a finding
        return None, f"could not read provider credential: {type(exc).__name__}"

    try:
        payload = _get_json(provider.endpoint, api_key)
    except urllib.error.HTTPError as exc:
        return None, f"HTTP {exc.code} from {provider.endpoint}: {exc.reason}"
    except InputError as exc:
        return None, str(exc)
    except Exception as exc:  # noqa: BLE001 — network/parse failure is a finding
        return None, f"balance call failed: {type(exc).__name__}"

    try:
        headroom = extract_field(payload, provider.headroom_field)
    except Exception as exc:  # noqa: BLE001 — schema drift is a finding
        return None, f"could not read {provider.headroom_field!r} from response: {exc}"

    return headroom, None


def classify(
    provider: ProviderBilling, headroom_usd: float | None, error: str | None
) -> ProviderResult:
    if not provider.api_available:
        return ProviderResult(
            provider=provider,
            status=STATUS_UNKNOWN,
            headroom_usd=None,
            detail=provider.reason or "no balance API declared",
        )
    if error is not None:
        return ProviderResult(
            provider=provider,
            status=STATUS_ERROR,
            headroom_usd=None,
            detail=error,
        )
    if headroom_usd is None:
        raise ValueError(
            f"classify({provider.provider_id!r}) called with headroom_usd=None "
            f"and error=None — exactly one must be set"
        )
    if headroom_usd <= 0:
        return ProviderResult(
            provider=provider,
            status=STATUS_EXHAUSTED,
            headroom_usd=headroom_usd,
            detail=f"headroom ${headroom_usd:.2f} <= 0 — the next call 402s",
        )
    floor = provider.headroom_floor_usd
    if floor is not None and headroom_usd < floor:
        return ProviderResult(
            provider=provider,
            status=STATUS_LOW,
            headroom_usd=headroom_usd,
            detail=f"headroom ${headroom_usd:.2f} < floor ${floor:.2f}",
        )
    return ProviderResult(
        provider=provider,
        status=STATUS_OK,
        headroom_usd=headroom_usd,
        detail=f"headroom ${headroom_usd:.2f}"
        + ("" if floor is None else f" >= floor ${floor:.2f}"),
    )


def evaluate(results: list[ProviderResult]) -> tuple[str, str, list[Finding]]:
    """(fleet_check_result status, summary, findings). Pure."""
    findings: list[Finding] = [
        {
            "key": r.provider.provider_id,
            "detail": f"[{r.status}] {r.detail}",
        }
        for r in results
    ]

    exhausted = [
        r.provider.provider_id for r in results if r.status == STATUS_EXHAUSTED
    ]
    errored = [r.provider.provider_id for r in results if r.status == STATUS_ERROR]
    low = [r.provider.provider_id for r in results if r.status == STATUS_LOW]
    unknown = [r.provider.provider_id for r in results if r.status == STATUS_UNKNOWN]

    if exhausted:
        return (
            STATUS_ERROR,
            f"{len(exhausted)} provider(s) EXHAUSTED (headroom <= 0): {', '.join(exhausted)}",
            findings,
        )
    if errored or low:
        parts: list[str] = []
        if errored:
            parts.append(f"{len(errored)} could not be checked: {', '.join(errored)}")
        if low:
            parts.append(f"{len(low)} below headroom floor: {', '.join(low)}")
        summary = "; ".join(parts)
        if unknown:
            summary += f"; {len(unknown)} declared unknown (no balance API): {', '.join(unknown)}"
        return (STATUS_ATTENTION, summary, findings)
    if unknown:
        return (
            STATUS_ATTENTION,
            f"{len(unknown)} provider(s) have no balance API and render as "
            f"unknown (never green): {', '.join(unknown)}",
            findings,
        )
    return (
        STATUS_OK,
        f"all {len(results)} checked provider(s) have headroom above their floor",
        findings,
    )


def _load_publisher(spec: str) -> _Publisher:
    module, separator, function = spec.partition(":")
    if not (module and separator and function):
        raise ValueError("--publisher requires MODULE:FUNCTION")
    publisher: object = getattr(import_module(module), function)
    if not callable(publisher):
        raise ValueError("--publisher must identify a callable")
    return cast(_Publisher, publisher)


def _write_json(path: Path, status: str, summary: str, findings: list[Finding]) -> None:
    try:
        path.write_text(
            json.dumps({"status": status, "summary": summary, "findings": findings}, indent=2),
            encoding="utf-8",
        )
    except OSError as exc:
        raise InputError(path, exc) from exc


def _report(status: str, summary: str, findings: list[Finding]) -> None:
    print(f"PROVIDER_BALANCE status={status} {summary}")
    for f in findings:
        print(f"  {f['key']}: {f['detail']}")


def check(
    registry: Path,
    region: str,
    *,
    wanted: Optional[set[str]] = None,
    publisher: Optional[_Publisher] = None,
    dry_run: bool = False,
    json_path: Optional[Path] = None,
) -> CheckResult:
    providers = load_provider_billing(registry)
    if wanted:
        unknown_ids = wanted - {p.provider_id for p in providers}
        if unknown_ids:
            raise InputError(registry, f"unknown provider id(s) {sorted(unknown_ids)}")
        providers = [p for p in providers if p.provider_id in wanted]

    results: list[ProviderResult] = []
    for p in providers:
        headroom, error = (None, None) if not p.api_available else fetch_headroom(p, region)
        results.append(classify(p, headroom, error))
    status, summary, findings = evaluate(results)

    if publisher is not None:
        try:
            publisher(
                check_id=CHECK_ID, label=LABEL, status=status, summary=summary,
                cadence_minutes=CADENCE_MINUTES, findings=findings, dry_run=dry_run,
            )
        except Exception as exc:  # noqa: BLE001 — external publishers can raise SDK errors
            raise InputError("--publisher", type(exc).__name__) from exc
    if json_path is not None:
        _write_json(json_path, status, summary, findings)

    measured = [r for r in results if r.provider.api_available]
    return CheckResult(
        source=registry,
        item="providers with a balance API",
        given=len(measured),
        examined=sum(r.status != STATUS_ERROR for r in measured),
        findings=sum(r.status in (STATUS_LOW, STATUS_EXHAUSTED) for r in measured),
        report=lambda: _report(status, summary, findings),
        unexamined=tuple(
            f"{r.provider.provider_id} ({r.detail})" for r in measured if r.status == STATUS_ERROR
        ),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--registry", required=True, type=Path)
    ap.add_argument("--ssm-region", required=True)
    ap.add_argument(
        "--publisher",
        metavar="MODULE:FUNCTION",
        help="caller-supplied fleet result publisher, including destination configuration",
    )
    ap.add_argument(
        "--provider",
        action="append",
        dest="providers",
        help="check only this provider id (repeatable); default: all",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="run the checks but do not publish the fleet-check envelope",
    )
    ap.add_argument("--json", help="also write the summary dict here")
    args = ap.parse_args(argv)
    if args.publisher is None and not args.dry_run:
        ap.error("provide --publisher or --dry-run")
    try:
        publisher = _load_publisher(cast(str, args.publisher)) if args.publisher else None
    except (ValueError, ImportError, AttributeError) as exc:
        return InputError(args.publisher, exc).report()
    return run_check(lambda: check(
        cast(Path, args.registry),
        cast(str, args.ssm_region),
        wanted=set(cast("list[str]", args.providers)) if args.providers else None,
        publisher=publisher,
        dry_run=bool(args.dry_run),
        json_path=Path(cast(str, args.json)) if args.json else None,
    ))


if __name__ == "__main__":
    sys.exit(main())
