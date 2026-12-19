from datetime import date

import pytest

from krepis.billing_usage import ActionsUsage, actions_minutes, forecast_total


def usage(
    *, repo: str = "example", product: str = "Actions", sku: str = "Hosted X",
    quantity: float = 3, unit: str = "Minutes",
) -> ActionsUsage:
    return {
        "date": "2026-01-02T05:00:00Z",
        "repositoryName": repo,
        "product": product,
        "sku": sku,
        "quantity": quantity,
        "unitType": unit,
    }


def test_actions_billing_keeps_raw_larger_runner_minutes() -> None:
    rows = [
        usage(),
        usage(),
        usage(sku="larger"),
        usage(unit="GigabyteHours"),
        usage(repo="another"),
        usage(product="Packages"),
    ]
    assert actions_minutes(rows, ["example"], {"hosted x": 2}) == {
        date(2026, 1, 2): {("example", "hosted x"): 12, ("example", "larger"): 3},
    }


def test_actions_billing_rejects_fractional_runner_minutes() -> None:
    with pytest.raises(ValueError, match="fractional"):
        actions_minutes([usage(quantity=2.5)], ["example"], {})


def test_forecast_uses_recent_rate_or_observed_mean() -> None:
    assert forecast_total(100, 10, 20, 2) == 140
    assert forecast_total(100, 10, 20, 0) == 100
    assert forecast_total(100, 10, 20) == 300
