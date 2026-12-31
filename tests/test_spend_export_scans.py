"""The secret scan's time and outcome, and removed names, in the daily spend export."""
from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path

import pytest

from krepis.model_registry import Registry
from krepis.router_probes import spend_export as se
from krepis.router_probes._common import Account, Route

DAY = date(2026, 12, 20)
REGISTRY = {
    "schema_version": 1,
    "models": [
        {"id": "alpha", "provider": "p1", "model": "m-alpha", "route": "direct", "status": "active",
         "reachable_from": ["ec2"], "cost_per_1m_input": 1.0, "cost_per_1m_output": 2.0},
    ],
    "model_groups": {"low": ["alpha"]},
}
ROUTES = {"low": Route("low", False)}
REG = Registry(Path("registry.yaml"), REGISTRY)
MODELS = se.ServedModels(REG)


def _row(**over: object) -> dict[str, object]:
    return {
        "status": "success",
        "model_group_requested": "low",
        "model_served": "openai/m-alpha",
        "attempted_fallbacks": 0,
        "spend_usd": 1.0,
        "tokens_prompt": 0,
        "tokens_completion": 0,
        "provider": "p1",
        "scan_seconds": 0.5,
        "scan_failed": False,
        **over,
    }


def _grade(rows: list[dict[str, object]]) -> tuple[Account, se.Record]:
    day = se.Day(DAY)
    for row in rows:
        day.add(row, ROUTES, MODELS)
    account = Account(logging.getLogger("test"), "run")
    return account, se.grade_day(account, day)


def test_a_responses_model_matches_by_its_bare_name_only_when_unique():
    alpha = REGISTRY["models"][0]
    responses = {**alpha, "model": "responses/m-alpha"}
    models = se.ServedModels(Registry(REG.path, {**REGISTRY, "models": [responses]}))
    card = models.match("openai/responses/m-alpha")
    assert card is not None and models.match("m-alpha") == card
    assert models.match("") is None
    assert models.match("unknown-model") is None

    models = se.ServedModels(Registry(REG.path, {**REGISTRY, "models": [responses, {**alpha, "id": "other"}]}))
    assert models.match("m-alpha") is None
    assert models.match("openai/responses/m-alpha") == card


def test_scans_are_owed_from_the_traffic_minimum():
    item = f"scans:{DAY}"
    account, record = _grade([_row()] * se.TRAFFIC_MIN_CALLS)
    assert item in account._ends
    assert account._ends[item].outcome == "ok"
    assert account.status == "ok"
    assert record["scans"] == {
        "calls": se.TRAFFIC_MIN_CALLS, "failed": 0, "p99_seconds": 0.5, "max_seconds": 0.5}

    account, record = _grade([_row()] * (se.TRAFFIC_MIN_CALLS - 1))
    assert item not in account._ends
    assert account.status == "ok"
    assert record["scans"] == {
        "calls": se.TRAFFIC_MIN_CALLS - 1, "failed": 0, "p99_seconds": 0.5, "max_seconds": 0.5}


def test_one_refusal_in_a_hundred_is_ok_and_two_is_a_finding():
    item = f"scans:{DAY}"
    account, record = _grade([_row(scan_failed=True)] + [_row()] * 99)
    assert account._ends[item].outcome == "ok"
    assert account.status == "ok"
    assert record["scans"] == {"calls": 100, "failed": 1, "p99_seconds": 0.5, "max_seconds": 0.5}

    account, record = _grade([_row(scan_failed=True)] * 2 + [_row()] * 98)
    end = account._ends[item]
    assert (end.outcome, end.condition) == ("attention", "scans")
    assert account.status == "attention"
    assert [f["key"] for f in account.findings()] == [item]
    assert record["scans"] == {"calls": 100, "failed": 2, "p99_seconds": 0.5, "max_seconds": 0.5}


def test_percentiles_and_max_use_the_days_scan_times():
    account, record = _grade([_row(scan_seconds=seconds) for seconds in range(1, 201)])
    assert account.status == "ok"
    assert record["scans"] == {"calls": 200, "failed": 0, "p99_seconds": 198.0, "max_seconds": 200.0}


def test_a_day_without_scans_has_no_percentiles():
    account, record = _grade([_row(scan_seconds=None, scan_failed=True)] * se.TRAFFIC_MIN_CALLS)
    assert account.status == "ok"
    assert record["scans"] == {"calls": 0, "failed": 0, "p99_seconds": None, "max_seconds": None}


@pytest.mark.parametrize("bad", [True, False, -0.1, float("nan"), float("inf"), float("-inf"), "0.5"])
def test_an_invalid_scan_time_is_not_counted(bad):
    account, record = _grade([_row(scan_seconds=0.5), _row(scan_seconds=bad, scan_failed=True)])
    assert account.status == "ok"
    assert record["scans"] == {"calls": 1, "failed": 0, "p99_seconds": 0.5, "max_seconds": 0.5}


def test_scan_failed_counts_only_when_it_is_exactly_true():
    values = [True, False, 1, 1.0, "true", "True", [1], {"failed": True}]
    account, record = _grade([_row(scan_failed=value) for value in values])
    assert account.status == "ok"
    assert record["scans"] == {
        "calls": len(values), "failed": 1, "p99_seconds": 0.5, "max_seconds": 0.5}


def _grade_days(*rows: dict[str, object]) -> tuple[Account, list[se.Record]]:
    """DAY and the day after it, each with one call for a name the config has, and *rows*."""
    days = [DAY, DAY + timedelta(days=1)]
    grades = se.Grades(days, REG, ROUTES, MODELS)
    for row in [*(_row(started_at=f"{day}T12:00:00+00:00") for day in days), *rows]:
        grades.add(row)
    account = Account(logging.getLogger("test"), "run")
    return account, grades.close(account)


def _old_name(day: date, **over: object) -> dict[str, object]:
    return _row(model_group_requested="gone", started_at=f"{day}T12:00:00+00:00", **over)


def test_a_removed_name_does_not_leave_its_past_day_unmeasured():
    account, (first, second) = _grade_days(_old_name(DAY), _old_name(DAY, spend_usd=0.0, tokens_prompt=5))
    assert account.measured(f"calls:{DAY}")
    assert (first["calls_graded"], first["calls_of_removed_names"], first["calls_ungraded"]) == (3, 2, {})
    assert second["calls_of_removed_names"] == 0
    # Its price is still held against the served model's card.
    assert [f["key"] for f in account.findings()] == [f"zero_priced:openai/m-alpha:{DAY}"]


@pytest.mark.parametrize("days_later", [1, 2])
def test_a_name_still_served_is_not_taken_for_a_removed_one(days_later):
    account, (first, _) = _grade_days(_old_name(DAY + timedelta(days=days_later)), _old_name(DAY))
    assert not account.measured(f"calls:{DAY}")
    assert first["calls_of_removed_names"] == 0
    assert first["calls_ungraded"] == {"requested a name the proxy config does not have": 1}


def test_a_plan_that_still_uses_a_removed_name_leaves_its_past_day_unmeasured():
    account, (first, _) = _grade_days(_old_name(DAY + timedelta(days=1), provider="claude-plan", spend_usd=0.0), _old_name(DAY))
    assert account.measured(f"calls:{DAY}") and first["calls_of_removed_names"] == 1


@pytest.mark.parametrize("gap", [{"model_served": "openai/unknown-x"}, {"attempted_fallbacks": None}])
def test_a_removed_name_does_not_excuse_a_call_that_cannot_be_priced(gap):
    account, (first, _) = _grade_days(_old_name(DAY, **gap))
    assert not account.measured(f"calls:{DAY}")
    assert first["calls_of_removed_names"] == 0
