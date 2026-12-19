"""Pure accounting helpers for billing exports and elapsed-period forecasts."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, datetime
from typing import Iterable, Mapping, Optional, Sequence, TypedDict


class _UsageScope(TypedDict, total=False):
    repositoryName: str
    product: str
    unitType: str


class ActionsUsage(_UsageScope):
    date: str
    sku: str
    quantity: float


RepoSku = tuple[str, str]
BilledDays = dict[date, Counter[RepoSku]]


def actions_minutes(
    rows: Iterable[ActionsUsage],
    repositories: Sequence[str],
    sku_multipliers: Mapping[str, int],
) -> BilledDays:
    """Group GitHub Actions minute rows by day, repository, and SKU.

    Standard runner quantities are weighted by the caller's SKU multipliers.
    Unlisted SKUs keep the vendor's raw minute quantity.
    """
    allowed = set(repositories)
    multipliers = {sku.casefold(): weight for sku, weight in sku_multipliers.items()}
    days: dict[date, Counter[RepoSku]] = defaultdict(Counter)
    for row in rows:
        repo = row.get("repositoryName")
        if repo is None or repo not in allowed:
            continue
        if str(row.get("product")).casefold() != "actions" or row.get("unitType") != "Minutes":
            continue
        sku = row["sku"].casefold()
        quantity = row["quantity"]
        whole_minutes = int(quantity)
        if whole_minutes != quantity:
            raise ValueError("GitHub Actions billing export contains a fractional runner minute")
        day = datetime.fromisoformat(row["date"].replace("Z", "+00:00")).date()
        days[day][repo, sku] += whole_minutes * multipliers.get(sku, 1)
    return dict(days)


def forecast_total(
    actual: float,
    elapsed: float,
    remaining: float,
    recent_rate: Optional[float] = None,
) -> float:
    """Add the remaining usage at a recent rate or the elapsed-period mean.

    Express elapsed and remaining in the same units as the rate's denominator.
    """
    rate = actual / elapsed if recent_rate is None else recent_rate
    return actual + remaining * rate
