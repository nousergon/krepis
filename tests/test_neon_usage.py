from datetime import datetime, timezone
from urllib.parse import parse_qs, urlsplit

import pytest

from krepis.neon_usage import ConsumptionPage, billing_period_bounds, fetch_consumption, sum_consumption

UTC = timezone.utc
START = datetime(2026, 12, 1, tzinfo=UTC)
END = datetime(2027, 1, 1, tzinfo=UTC)
METRIC = "compute_unit_seconds"


def consumption(start: str = "2026-12-01T00:00:00Z") -> ConsumptionPage:
    return {
        "projects": [{
            "project_id": "test-project",
            "periods": [{
                "period_start": start,
                "consumption": [{"metrics": [
                    {"metric_name": METRIC, "value": 4},
                    {"metric_name": "unused", "value": 20},
                ]}],
            }],
        }],
    }


def test_aggregates_requested_metrics_across_pages() -> None:
    result = sum_consumption([consumption(), consumption()], START, [METRIC])
    assert result["test-project"].metrics == {METRIC: 8}
    assert result["test-project"].period_start == "2026-12-01T00:00:00Z"


def test_refuses_to_mix_billing_periods() -> None:
    with pytest.raises(ValueError, match="expected 2026-12"):
        sum_consumption([consumption("2026-11-01T00:00:00Z")], START, [METRIC])


def test_billing_period_rolls_over_the_new_year() -> None:
    assert billing_period_bounds(datetime(2026, 12, 15, tzinfo=UTC)) == (START, END)


def test_fetch_uses_nonoverlapping_complete_windows() -> None:
    requests: list[dict[str, list[str]]] = []

    def get_json(url: str) -> ConsumptionPage:
        parsed = urlsplit(url)
        assert parsed.path == "/v2/consumption_history/v2/projects"
        requests.append(parse_qs(parsed.query))
        return consumption()

    result = fetch_consumption(
        get_json, api_base="https://example.invalid/v2", organization_id="a+b",
        now=datetime(2026, 12, 3, 6, 45, tzinfo=UTC), metrics=[METRIC],
    )
    assert [r["granularity"] for r in requests] == [["daily"], ["hourly"]]
    assert [r["from"] for r in requests] == [["2026-12-01T00:00:00Z"], ["2026-12-03T00:00:00Z"]]
    assert [r["to"] for r in requests] == [["2026-12-03T00:00:00Z"], ["2026-12-03T06:00:00Z"]]
    assert all(r["org_id"] == ["a+b"] for r in requests)
    assert result["test-project"].period_end == "2027-01-01T00:00:00Z"
    assert result["test-project"].metrics == {METRIC: 8}


def test_fetch_rejects_a_potentially_incomplete_page() -> None:
    def full_page(_url: str) -> ConsumptionPage:
        return {"projects": [{"project_id": "test-project", "periods": []}] * 100}

    with pytest.raises(RuntimeError, match="may be incomplete"):
        fetch_consumption(
            full_page, api_base="https://example.invalid/v2", organization_id="org",
            now=datetime(2026, 12, 1, 6, tzinfo=UTC), metrics=[METRIC],
        )
