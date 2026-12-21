"""Validation of model registry group-disjointness exemptions."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime
from typing import NamedTuple, cast


class DisjointnessExemption(NamedTuple):
    """A dated exception for an exact provider and model pair."""

    provider: str
    model: str
    expires: date


def _as_date(value: object) -> date | None:
    if isinstance(value, datetime):
        return None
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            return None
    return None


def parse_disjointness_exemptions(
    registry: Mapping[str, object],
    groups: tuple[str, str],
    errors: list[str],
) -> list[DisjointnessExemption]:
    """Accept only documented, date-bounded exemptions for the selected groups."""
    entries = registry.get("group_disjointness_exemptions")
    if entries is None:
        return []
    if not isinstance(entries, list):
        errors.append("group_disjointness_exemptions must be a list")
        return []

    exemptions: list[DisjointnessExemption] = []
    for index, entry in enumerate(cast("list[object]", entries)):
        where = f"group_disjointness_exemptions[{index}]"
        if not isinstance(entry, dict):
            errors.append(f"{where} must be a mapping")
            continue
        row = cast("dict[str, object]", entry)
        bad = [
            key
            for key in ("provider", "model", "ruled_by", "reason")
            if not isinstance(row.get(key), str) or not cast(str, row[key]).strip()
        ]
        declared_groups = row.get("groups")
        if not isinstance(declared_groups, list) or sorted(
            map(str, cast("list[object]", declared_groups))
        ) != sorted(groups):
            bad.append(f"groups (must contain exactly {sorted(groups)})")
        ruled = _as_date(row.get("ruled"))
        expires = _as_date(row.get("expires"))
        if ruled is None:
            bad.append("ruled (YYYY-MM-DD)")
        if expires is None:
            bad.append("expires (YYYY-MM-DD)")
        if bad:
            errors.append(f"{where}: missing or invalid field(s): {', '.join(bad)}")
            continue
        # A missing date is already a field error above.
        ruled, expires = cast(date, ruled), cast(date, expires)
        if expires < ruled:
            errors.append(f"{where}: expires {expires} precedes ruled {ruled}")
            continue
        exemptions.append(
            DisjointnessExemption(
                cast(str, row["provider"]), cast(str, row["model"]), expires
            )
        )
    return exemptions
