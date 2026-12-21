"""Check upstream provider balances and report account headroom."""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Protocol, TypedDict, cast

import boto3  # pyright: ignore[reportMissingTypeStubs]  # dynamic boto3 client

import yaml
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


_SEVERITY = {
    STATUS_OK: 0,
    STATUS_UNKNOWN: 1,
    STATUS_LOW: 2,
    STATUS_ERROR: 3,
    STATUS_EXHAUSTED: 4,
}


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


class _BalanceInput(TypedDict, total=False):
    available: bool
    endpoint: str
    method: str
    auth: str
    headroom_field: str
    reason: str


class _ProviderInput(TypedDict, total=False):
    billing_model: str
    balance_api: _BalanceInput
    ssm_key: str
    dashboard: str
    typical_weekly_usd: float
    headroom_floor_multiple: float
    headroom_floor_usd_fallback: float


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

    if not registry_path.exists():
        raise FileNotFoundError(f"registry not found: {registry_path}")
    raw: object = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("model registry must be a mapping")
    section = cast("dict[str, object]", raw).get("provider_billing")
    if not isinstance(section, dict) or not section:
        raise ValueError(
            f"{registry_path} carries no provider_billing section — nothing to check"
        )
    providers: list[ProviderBilling] = []
    for provider_id, entry in cast("dict[str, _ProviderInput]", section).items():
        balance_api = entry.get("balance_api") or {}
        available = bool(balance_api.get("available"))
        reason = balance_api.get("reason")
        if not available and not reason:
            raise ValueError(
                f"provider_billing.{provider_id}.balance_api.available is "
                f"false with no `reason` — an undeclared gap reads as "
                "nobody having checked"
            )
        providers.append(
            ProviderBilling(
                provider_id=provider_id,
                billing_model=entry.get("billing_model", "unknown"),
                api_available=available,
                endpoint=balance_api.get("endpoint"),
                method=balance_api.get("method"),
                auth=balance_api.get("auth"),
                headroom_field=balance_api.get("headroom_field"),
                reason=reason,
                ssm_key=entry.get("ssm_key"),
                dashboard=entry.get("dashboard"),
                typical_weekly_usd=entry.get("typical_weekly_usd"),
                headroom_floor_multiple=entry.get("headroom_floor_multiple"),
                headroom_floor_usd_fallback=entry.get("headroom_floor_usd_fallback"),
            )
        )
    return providers


def _ssm_param(name: str, region: str) -> str:
    ssm = cast(_SSMReader, boto3.client("ssm", region_name=region))  # pyright: ignore[reportUnknownMemberType]  # boto3 generates the client
    return ssm.get_parameter(Name=name, WithDecryption=True)["Parameter"][
        "Value"
    ].strip()


def _get_json(url: str, api_key: str) -> Mapping[str, object]:
    if not url.startswith("https://"):
        raise ValueError(f"refusing non-https URL: {url!r}")
    req = urllib.request.Request(  # noqa: S310 -- scheme validated above
        url,
        headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 -- scheme validated above
        return cast("Mapping[str, object]", json.loads(resp.read().decode()))


def extract_field(payload: Mapping[str, object], dotted_path: str) -> float:
    """Read ``headroom_field`` out of a parsed JSON body."""

    if " - " in dotted_path:
        left, right = dotted_path.split(" - ", 1)
        return extract_field(payload, left.strip()) - extract_field(
            payload, right.strip()
        )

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
    if not isinstance(node, (str, float, int)):
        raise ValueError(f"expected a number at {dotted_path!r}")
    return float(node)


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


def gate_exit_code(results: list[ProviderResult]) -> int:
    worst = max((_SEVERITY[r.status] for r in results), default=0)
    if worst >= _SEVERITY[STATUS_EXHAUSTED]:
        return 2
    if worst >= _SEVERITY[STATUS_LOW]:
        return 1
    return 0


def _load_publisher(spec: str) -> _Publisher:
    module, separator, function = spec.partition(":")
    if not (module and separator and function):
        raise ValueError("--publisher requires MODULE:FUNCTION")
    publisher: object = getattr(import_module(module), function)
    if not callable(publisher):
        raise ValueError("--publisher must identify a callable")
    return cast(_Publisher, publisher)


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

    try:
        publisher = (
            _load_publisher(cast(str, args.publisher)) if args.publisher else None
        )
        if publisher is None and not args.dry_run:
            raise ValueError("provide --publisher or --dry-run")
        providers = load_provider_billing(cast(Path, args.registry))
    except (OSError, ValueError, ImportError, AttributeError, yaml.YAMLError) as exc:
        print(f"PROVIDER_BALANCE usage error: {exc}", file=sys.stderr)
        return 3

    if args.providers:
        wanted = set(cast("list[str]", args.providers))
        unknown_ids = wanted - {p.provider_id for p in providers}
        if unknown_ids:
            print(
                f"PROVIDER_BALANCE usage error: unknown provider id(s) {sorted(unknown_ids)}",
                file=sys.stderr,
            )
            return 3
        providers = [p for p in providers if p.provider_id in wanted]

    results: list[ProviderResult] = []
    for p in providers:
        headroom, error = (
            (None, None)
            if not p.api_available
            else fetch_headroom(p, cast(str, args.ssm_region))
        )
        results.append(classify(p, headroom, error))

    status, summary, findings = evaluate(results)

    if publisher is not None:
        publisher(
            check_id=CHECK_ID,
            label=LABEL,
            status=status,
            summary=summary,
            cadence_minutes=CADENCE_MINUTES,
            findings=findings,
            dry_run=bool(args.dry_run),
        )

    print(f"PROVIDER_BALANCE status={status} {summary}")
    for f in findings:
        print(f"  {f['key']}: {f['detail']}")

    if args.json:
        Path(cast(str, args.json)).write_text(
            json.dumps(
                {"status": status, "summary": summary, "findings": findings}, indent=2
            )
        )

    return gate_exit_code(results)


if __name__ == "__main__":
    sys.exit(main())
