"""Neon consumption-history requests with caller-supplied HTTP transport."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Iterable, Optional, Sequence, TypedDict
from urllib.parse import urlencode


class Metric(TypedDict):
    metric_name: str
    value: int


class Frame(TypedDict):
    metrics: list[Metric]


class _OptionalPeriod(TypedDict, total=False):
    period_end: Optional[str]
    consumption: list[Frame]


class Period(_OptionalPeriod):
    period_start: str


class Project(TypedDict):
    project_id: str
    periods: list[Period]


class ConsumptionPage(TypedDict, total=False):
    projects: list[Project]


@dataclass
class ProjectConsumption:
    period_start: str
    period_end: Optional[str]
    metrics: dict[str, int]


def billing_period_bounds(now: datetime) -> tuple[datetime, datetime]:
    """Return the UTC start and exclusive end of the calendar billing month."""
    start = now.astimezone(timezone.utc).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if start.month == 12:
        return start, start.replace(year=start.year + 1, month=1)
    return start, start.replace(month=start.month + 1)


def _iso(instant: datetime) -> str:
    return instant.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sum_consumption(
    pages: Iterable[ConsumptionPage], period_start: datetime, metrics: Sequence[str]
) -> dict[str, ProjectConsumption]:
    """Aggregate the requested metrics for a single billing period across pages."""
    totals: dict[str, ProjectConsumption] = {}
    for page in pages:
        for project in page.get("projects") or []:
            project_id = project["project_id"]
            if project_id not in totals:
                totals[project_id] = ProjectConsumption(_iso(period_start), None, dict.fromkeys(metrics, 0))
            entry = totals[project_id]
            for period in project.get("periods") or []:
                start = datetime.fromisoformat(period["period_start"].replace("Z", "+00:00"))
                if start != period_start:
                    raise ValueError(
                        f"Neon returned period {period['period_start']} for {project_id}, expected {entry.period_start}"
                    )
                entry.period_end = period.get("period_end") or entry.period_end
                for frame in period.get("consumption") or []:
                    for metric in frame.get("metrics") or []:
                        name = metric["metric_name"]
                        if name in entry.metrics:
                            entry.metrics[name] += int(metric.get("value") or 0)
    return totals


def fetch_consumption(
    get_json: Callable[[str], ConsumptionPage],
    *,
    api_base: str,
    organization_id: str,
    now: datetime,
    metrics: Sequence[str],
) -> dict[str, ProjectConsumption]:
    """Fetch whole days and today's complete hours from consumption history v2.

    The caller supplies the base URL, account identifier, and authenticated
    JSON transport. A full page raises because the result could be incomplete.
    """
    period_start, period_end = billing_period_bounds(now)
    hour = now.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    day = hour.replace(hour=0)
    pages: list[ConsumptionPage] = []
    for granularity, start, end in (("daily", period_start, day), ("hourly", day, hour)):
        if start >= end:
            continue
        limit = 100
        query = urlencode({
            "org_id": organization_id,
            "from": _iso(start),
            "to": _iso(end),
            "granularity": granularity,
            "metrics": ",".join(metrics),
            "limit": limit,
        })
        page = get_json(f"{api_base.rstrip('/')}/consumption_history/v2/projects?{query}")
        if len(page.get("projects") or []) >= limit:
            raise RuntimeError("Neon returned a full consumption page and the result may be incomplete")
        pages.append(page)

    totals = sum_consumption(pages, period_start, metrics)
    for entry in totals.values():
        entry.period_end = entry.period_end or _iso(period_end)
    return totals
