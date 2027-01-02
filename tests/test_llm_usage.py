"""Usage totals are computed by the packaged SQL on a real PostgreSQL server."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import types
from contextlib import closing, suppress
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from krepis.agent_slot import metrics
from krepis.llm_usage import __main__ as cli
from krepis.llm_usage import daily
from krepis.llm_usage.settings import DailySettings, Settings
from krepis.router_calls.sync import create_table

DAY = date(2030, 3, 9)  # The 23-hour day: New York clocks change on 2030-03-10.
NOW = datetime(2030, 3, 11, 1, 30, tzinfo=timezone.utc)
CONFIG = """
llm_usage:
  region: region-1
  daily:
    dsn_parameter: example-dsn
    table: usage.calls_day
    router_calls_table: usage.router_calls
    timezone: America/New_York
    day_start_hour: 19
    recompute_days: 3
    retention_days: 500
    categories: {reviews: "^review", drafts: "draft"}
    export: {bucket: example-bucket, key: usage.json}
"""


@pytest.fixture
def settings(tmp_path):
    return Settings.load(write(tmp_path))


def write(tmp_path, text=CONFIG):
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return path


def changed(settings, **daily_settings):
    return settings.model_copy(update={"daily": settings.daily.model_copy(update=daily_settings)})


@pytest.fixture
def connection():
    dsn = os.environ.get("KREPIS_TEST_DSN")
    if not dsn:
        if os.environ.get("CI"):
            pytest.fail("KREPIS_TEST_DSN is unset in CI")
        pytest.skip("set KREPIS_TEST_DSN to a scratch PostgreSQL database")
    psycopg = pytest.importorskip("psycopg")
    with closing(psycopg.connect(dsn, cursor_factory=psycopg.ClientCursor)) as conn:
        # One database for every pytest worker: a test waits here until the one before it has closed.
        conn.cursor().execute("SELECT pg_advisory_lock(1)")
        conn.cursor().execute("""
            DROP SCHEMA IF EXISTS usage CASCADE; DROP SCHEMA IF EXISTS console CASCADE; CREATE SCHEMA usage;
            SET timezone = 'Asia/Tokyo'""")
        create_table(conn.cursor(), "usage.router_calls")
        yield conn


START, END = datetime(2030, 3, 10, 0, tzinfo=timezone.utc), datetime(2030, 3, 10, 23, tzinfo=timezone.utc)
MIDDAY = START + timedelta(hours=5)


def router(conn, request_id, *, at=MIDDAY, status="success", tokens=100, out=10, spend=0.5, cache_hit="", model="model-a",
           provider="openai", **columns):
    row = {"request_id": request_id, "started_at": at, "ended_at": at + timedelta(seconds=2), "status": status,
           "call_type": "acompletion", "model": model, "provider": provider, "input_tokens": tokens, "output_tokens": out,
           "total_tokens": tokens + out, "spend_usd": spend, "cache_hit": cache_hit, **columns}
    conn.cursor().execute(f"INSERT INTO usage.router_calls ({', '.join(row)}) VALUES ({', '.join(['%s'] * len(row))})",
                          [*row.values()])


def steady(conn, start=START - timedelta(days=4), end=START + timedelta(days=16)):
    """A failed call without usage every ten hours: it proves the router was up and adds only to the call counts."""
    while start < end:
        router(conn, f"beat-{start}", at=start, status="failure", tokens=0, out=0, spend=0, callsite="beat")
        start += timedelta(hours=10)


def run(conn, settings, *, now=NOW, **kwargs):
    """The exported rows by day, source, category and model, and the error."""
    published, error = [], None
    try:
        daily.run(conn, settings.daily, published.append, now=now, **kwargs)
    except daily.Unmeasured as exc:
        error = str(exc)
        conn.rollback()  # As closing the connection does.
    rows = json.loads(published[-1])["rows"] if published else []
    return {(row["day"], row["source"], row["category"], row["model"]): row for row in rows}, error


def total(rows, day=DAY):
    return rows[str(day), "ALL", "ALL", "ALL"]


def calls(rows, day=DAY):
    """The day's calls without the steady ones."""
    return total(rows, day)["calls"] - sum(row["calls"] for (at, _, category, _), row in rows.items()
                                           if at == str(day) and category == "beat")


def state(rows, day=DAY):
    whole = total(rows, day)["state"]
    assert rows[str(day), "router", "ALL", "ALL"]["state"] == whole
    return whole


def test_failures_and_missing_prices_are_not_misreported(connection, settings):
    steady(connection)
    router(connection, "a", callsite="review.pr", run_id="r1", fallbacks=1, cached_tokens=60)
    router(connection, "b", callsite="review.pr", tokens=300, spend=0)
    router(connection, "c", status="failure", tokens=0, out=0, spend=0)
    router(connection, "d")
    rows, error = run(connection, settings)
    day = str(DAY)

    assert error is None
    reviews = rows[day, "router", "reviews", "model-a"]
    assert (reviews["calls"], reviews["calls_failed"], reviews["calls_unpriced"], reviews["calls_fallback"]) == (2, 0, 1, 1)
    assert (reviews["input_tokens"], reviews["cached_tokens"], reviews["input_tokens_p50"]) == (400, 60, 200)
    assert (reviews["spend_usd"], reviews["latency_ms_p50"], reviews["runs"]) == (0.5, 2000, 1)
    unknown = rows[day, "router", "unattributed", "model-a"]
    assert (unknown["calls"], unknown["calls_failed"], unknown["calls_fallback"], unknown["runs"]) == (2, 1, None, None)
    everything = total(rows)
    assert (everything["runs"], everything["input_tokens_p50"], everything["state"]) == (1, 100, "complete")
    details = [row for (at, _, category, _), row in rows.items() if at == day and category != "ALL"]
    for column in ("calls", "calls_failed", "calls_unknown", "calls_unpriced", "input_tokens", "output_tokens", "spend_usd"):
        assert everything[column] == sum(row[column] or 0 for row in details), column


def test_a_reported_zero_is_kept_and_an_unreported_figure_is_unknown(connection, settings):
    steady(connection)
    router(connection, "zero-output", callsite="zero", out=0)
    router(connection, "with-output", callsite="zero", out=100)
    router(connection, "cached", callsite="cached", spend=0, cache_hit="True")
    router(connection, "no-usage", callsite="none", tokens=0, out=0, spend=0, status=None)
    rows, _ = run(connection, settings)
    day = str(DAY)
    assert rows[day, "router", "zero", "model-a"]["output_tokens_p95"] == 95
    cached = rows[day, "router", "cached", "model-a"]
    assert (cached["spend_usd"], cached["calls_unpriced"]) == (0, 0)
    row = rows[day, "router", "none", "model-a"]
    assert (row["calls_failed"], row["calls_unknown"], row["calls_unpriced"], row["spend_usd"]) == (0, 1, 1, None)
    assert row["input_tokens"] is None


@pytest.mark.parametrize("held", [True, False])
def test_a_call_that_arrives_after_its_day_left_the_recent_ones_is_still_added(connection, settings, held):
    """Once a purge may have reached the day, it stays as stored."""
    steady(connection)
    router(connection, "a")
    kept = changed(settings, retention_days=500 if held else 10)
    stored, _ = run(connection, kept)
    connection.commit()
    router(connection, "late", provider="chatgpt", spend=0)
    for _ in range(2):
        rows, error = run(connection, kept, now=NOW + timedelta(days=8))
        assert (error, calls(rows)) == (None, 1 + held)
        assert (day_rows(rows) == day_rows(stored)) is not held


@pytest.mark.parametrize("neighbour", ["complete", "partial"])
def test_an_earlier_day_that_also_lost_a_call_is_kept_and_named(connection, settings, neighbour):
    """It is picked in every run from then on, so neither it nor a partial day beside it may fail the check."""
    steady(connection)
    router(connection, "a", spend=7)
    if neighbour == "partial":
        connection.cursor().execute("DELETE FROM usage.router_calls WHERE started_at = %s", (START - timedelta(hours=16),))
    stored, _ = run(connection, settings)
    connection.cursor().execute("DELETE FROM usage.router_calls WHERE request_id = 'a'")
    connection.commit()
    router(connection, "late", at=START - timedelta(hours=5))
    summary = daily.run(connection, settings.daily, lambda _: None, now=NOW + timedelta(days=8))
    assert ("partial since earlier: 2030-03-07, 2030-03-08" in summary) == (neighbour == "partial")
    assert summary.endswith("; earlier days kept, the router has fewer calls for them than before: 2030-03-09")
    assert day_rows(run(connection, settings, now=NOW + timedelta(days=8))[0]) == day_rows(stored)


def test_a_day_is_the_configured_local_window(connection, settings):
    steady(connection)
    for name, at in {"before": START - timedelta(seconds=1), "first": START,
                     "last": END - timedelta(seconds=1), "after": END}.items():
        router(connection, name, at=at)
    row = run(connection, settings)[0][str(DAY), "router", "unattributed", "model-a"]
    assert row["calls"] == 2
    assert [datetime.fromisoformat(row[edge]) for edge in ("day_start", "day_end")] == [START, END]


def test_late_rows_are_absorbed_and_an_outage_is_resumed_from_the_table(connection, settings):
    steady(connection)
    router(connection, "a")
    assert calls(run(connection, settings)[0]) == 1
    router(connection, "late")
    assert calls(run(connection, settings)[0]) == 2
    for offset in range(1, 11):
        router(connection, f"day-{offset}", at=MIDDAY + timedelta(days=offset))
    rows, error = run(connection, settings, now=NOW + timedelta(days=10))
    assert error is None
    assert [calls(rows, DAY + timedelta(days=offset)) for offset in range(1, 11)] == [1] * 10


def test_a_quiet_router_is_unknown_in_the_table_and_named_with_every_day_it_touched(connection, settings):
    steady(connection, end=START)
    steady(connection, start=END + timedelta(hours=1))
    rows, error = run(connection, settings)
    assert error == "usage unknown for 2030-03-08, 2030-03-09: no complete record from the router"
    quiet = total(rows)
    assert (quiet["calls"], quiet["calls_failed"], quiet["spend_usd"]) == (None, None, None)
    assert state(rows) == "partial"
    # It fails every run, one that skips it included, while the day is recomputed, then stays named in the summary while it is exported.
    for offset, failing in {1: "2030-03-08, 2030-03-09, 2030-03-10", 2: "2030-03-09, 2030-03-10", 3: "2030-03-10"}.items():
        rows, error = run(connection, settings, now=NOW + timedelta(days=offset))
        assert error.startswith(f"usage unknown for {failing}: no complete record from the router")
        assert state(rows) == "partial"
        assert failing in run(connection, settings, now=NOW + timedelta(days=offset), since=DAY + timedelta(days=offset))[1]
    assert daily.run(connection, settings.daily, lambda _: None, now=NOW + timedelta(days=4)).endswith(
        "; partial since earlier: 2030-03-08, 2030-03-09, 2030-03-10")


@pytest.mark.parametrize(("stopped", "resumed", "partial_days"), [
    (START + timedelta(hours=5), END + timedelta(hours=2), [0, 1]),  # 20 hours across the day's end.
    (START - timedelta(days=3), END - timedelta(hours=1), [-2, -1, 0]),  # Four days, ending within the day.
    (START + timedelta(hours=5), START + timedelta(hours=18), [0]),  # 13 hours inside the day.
    (START + timedelta(hours=5), START + timedelta(hours=16), []),  # 11 hours: within the longest normal gap.
])
def test_an_outage_stays_visible_on_every_day_it_touches(connection, settings, stopped, resumed, partial_days):
    steady(connection, end=stopped)
    router(connection, "last", at=stopped)
    router(connection, "future", at=NOW + timedelta(days=900))  # A wrong clock proves nothing.
    settled = NOW + timedelta(days=2)
    if resumed < NOW:
        steady(connection, start=resumed)
    rows, error = run(connection, settings)
    assert (error is None) == (0 not in partial_days)
    if resumed >= NOW:
        steady(connection, start=resumed)
    for _ in range(2):
        rows, _ = run(connection, settings, now=settled, since=DAY - timedelta(days=2))
        assert [n for n in range(-2, 3) if state(rows, DAY + timedelta(days=n)) == "partial"] == partial_days


def day_rows(rows, day=DAY):
    return {key: {**row, "written_at": None} for key, row in rows.items() if key[0] == str(day)}


def test_a_stored_day_is_never_rewritten_once_the_router_may_have_dropped_a_call(connection, settings):
    """Even when a late call restores the count and the first instant of the day."""
    steady(connection, end=NOW + timedelta(days=30))
    router(connection, "big", at=START + timedelta(hours=1), spend=25)
    kept = changed(settings, retention_days=20)
    stored, error = run(connection, kept)
    assert (error, total(stored)["spend_usd"]) == (None, 25)
    later = END + timedelta(days=20)
    connection.cursor().execute("DELETE FROM usage.router_calls WHERE started_at < %s", (START + timedelta(hours=2),))
    router(connection, "late", at=START, spend=1)
    rows, error = run(connection, kept, now=later, since=DAY)
    assert (rows, error) == ({}, "--since is before router retention; nothing was written")
    rows, error = run(connection, kept, now=later)
    assert (error, day_rows(rows)) == (  # Only the next day, which no run had computed in time.
        "usage unknown for 2030-03-10: no complete record from the router", day_rows(stored))


@pytest.mark.parametrize("lost", ["usage.router_calls", "usage.router_calls WHERE request_id = 'a'"])
@pytest.mark.parametrize("since", [None, DAY - timedelta(days=1)])
def test_a_stored_day_is_kept_when_the_router_loses_calls(connection, settings, lost, since):
    """Within the retention that the config promises: emptied, or one call that leaves no gap."""
    steady(connection)
    router(connection, "a", spend=7)
    stored, _ = run(connection, settings)
    connection.cursor().execute(f"DELETE FROM {lost}")
    connection.commit()
    days = "2030-03-09" if "WHERE" in lost else "2030-03-07, 2030-03-08, 2030-03-09"
    for _ in range(2):
        rows, error = run(connection, settings, since=since)
        assert error == f"stored days kept, the router has fewer calls for them than before: {days}"
        assert day_rows(rows) == day_rows(stored)


def test_a_partial_day_is_kept_too_when_the_router_loses_its_calls(connection, settings):
    steady(connection, end=START)
    router(connection, "a", spend=7)
    stored, error = run(connection, settings)
    unknown = "usage unknown for 2030-03-09: no complete record from the router"
    assert (error, state(stored), total(stored)["spend_usd"]) == (unknown, "partial", 7)
    connection.cursor().execute('DELETE FROM usage.router_calls')
    rows, error = run(connection, settings)
    assert rows == stored
    assert error == (f"{unknown}; stored days kept, the router has fewer calls for them than before: "
                     "2030-03-07, 2030-03-08, 2030-03-09")


def test_a_day_stored_before_its_outage_was_long_enough_to_see_becomes_partial(connection, settings):
    steady(connection, end=END - timedelta(hours=2))
    router(connection, "last", at=END - timedelta(hours=2))
    rows, error = run(connection, settings, now=END + timedelta(minutes=30))
    assert (error, state(rows)) == (None, "complete")
    connection.commit()
    steady(connection, start=END + timedelta(hours=20))
    rows, error = run(connection, settings, now=END + timedelta(days=1, minutes=30))
    assert error == "usage unknown for 2030-03-09, 2030-03-10: no complete record from the router"
    assert [state(rows, day) for day in (DAY, DAY + timedelta(days=1))] == ["partial"] * 2


def test_a_run_from_a_later_day_does_not_hide_a_missed_one(connection, settings):
    steady(connection, end=END)
    run(connection, settings)
    steady(connection, start=END + timedelta(days=1))
    rows, error = run(connection, settings, now=NOW + timedelta(days=2), since=DAY + timedelta(days=2))
    assert state(rows, DAY + timedelta(days=1)) == "partial"
    assert "2030-03-10" in error


def test_a_day_that_has_not_closed_cannot_be_asked_for(connection, settings):
    steady(connection)
    assert run(connection, settings, since=DAY + timedelta(days=1)) == (
        {}, "the requested day has not closed; nothing was measured")


@pytest.mark.parametrize(("after", "held"), [(timedelta(0), True), (timedelta(seconds=1), False)])
def test_a_day_is_held_until_retention_reaches_the_24_hours_before_it(connection, settings, after, held):
    steady(connection)
    _, error = run(connection, changed(settings, retention_days=10), since=DAY, now=START + timedelta(days=9) + after)
    assert error == (None if held else "--since is before router retention; nothing was written")


def test_a_missed_day_that_the_router_may_have_dropped_is_partial(connection, settings):
    steady(connection, end=NOW + timedelta(days=40))
    run(connection, settings)
    rows, error = run(connection, changed(settings, retention_days=10), now=NOW + timedelta(days=30))
    missed = [day for day in {key[0] for key in rows} if state(rows, date.fromisoformat(day)) == "partial"]
    assert (min(missed), max(missed)) == ("2030-03-10", "2030-03-31")
    assert "2030-03-10 to 2030-03-31 (22 days)" in error


def test_fewer_days_of_retention_than_a_run_needs_are_refused(settings):
    with pytest.raises(ValueError, match="retention_days must exceed recompute_days by 3"):
        DailySettings.model_validate({**settings.daily.model_dump(), "retention_days": 5})


@pytest.mark.parametrize("change", [{"day_start_hour": 18}, {"day_start_hour": 20}, {"timezone": "Asia/Tokyo"},
                                    {"timezone": "America/Bogota"}])  # It differs only in the last stored day's end.
@pytest.mark.parametrize("since", [None, DAY + timedelta(days=1)])
def test_a_table_never_holds_days_cut_at_two_hours(connection, settings, change, since):
    """Two cuts would count a call between them on two days, or on none."""
    steady(connection)
    router(connection, "seam", at=END - timedelta(minutes=30))
    stored, _ = run(connection, settings)
    later = NOW + timedelta(days=2)
    rows, error = run(connection, changed(settings, **change), now=later, since=since)
    assert (rows, error) == ({}, "the table holds days with another start or time zone; nothing was written")
    assert day_rows(run(connection, settings, now=later)[0]) == day_rows(stored)
    assert run(connection, changed(settings, table="usage.other_day", **change), now=later)[1] is None


@pytest.mark.parametrize("dies_at", ["the lock", "the schema commit", "the table commit", "the export"])
def test_a_run_that_dies_at_any_step_is_repaired_by_the_next(connection, settings, dies_at):
    steady(connection)
    connection.commit()

    class Dying:
        commits = 0

        def cursor(self):
            return connection.cursor()

        def commit(self):
            self.commits += 1
            if self.commits == ["the lock", "the schema commit", "the table commit"].index(dies_at) + 1:
                connection.rollback()
                raise RuntimeError(dies_at)
            connection.commit()

    def refused(_body):
        raise RuntimeError(dies_at)

    victim = connection if dies_at == "the export" else Dying()
    with pytest.raises(RuntimeError, match=dies_at):
        daily.lock(victim, settings.daily)
        daily.run(victim, settings.daily, refused, now=NOW)
    first, error = run(connection, settings)
    assert (error, state(first)) == (None, "complete")
    again, error = run(connection, settings)
    assert (error, day_rows(again)) == (None, day_rows(first))


@pytest.mark.parametrize("stops", [RuntimeError, SystemExit])  # A step that fails, and a run that is killed there.
@pytest.mark.parametrize("dies_at", ["the start", "the lock", "the schema commit", "the table commit", "the export",
                                     "the check record", None])
@pytest.mark.parametrize("next_run", [1, 6])
def test_the_check_says_what_the_table_says_whichever_run_died(
        connection, monkeypatch, tmp_path, dies_at, stops, next_run):
    """No run is needed to pass an outage on: each one reads it from the table, or computes the day it missed."""
    import psycopg
    steady(connection)
    connection.cursor().execute('DELETE FROM usage.router_calls WHERE started_at BETWEEN %s AND %s',
                                (START, START + timedelta(hours=16)))
    for hour in (1, 16):
        router(connection, f"edge-{hour}", at=START + timedelta(hours=hour))
    connection.commit()
    path = write(tmp_path)
    records, day, commits, dying = [], -1, [], None

    def step(name):
        if name == dying:
            raise stops(name)

    class Store:
        def __init__(self):
            self.real = psycopg.connect(os.environ["KREPIS_TEST_DSN"], cursor_factory=psycopg.ClientCursor)
            self.cursor, self.close = self.real.cursor, self.real.close
            commits.clear()

        def commit(self):
            commits.append(1)
            step(["the lock", "the schema commit", "the table commit"][len(commits) - 1])
            self.real.commit()

    def report(_id, _label, error, summary, _cadence):
        try:
            step("the check record")
        except RuntimeError:
            return False
        records.append((bool(error), str(DAY) in summary))
        return True

    monkeypatch.setattr(cli, "datetime", type("Clock", (), {"now": staticmethod(lambda _: NOW + timedelta(days=day))}))
    monkeypatch.setattr(cli, "connect_store", lambda *_, **__: Store())
    monkeypatch.setattr(cli, "publisher", lambda *_: lambda _body: step("the export"))
    monkeypatch.setattr(cli, "report", report)
    assert cli.main(["daily", "--config", str(path)]) == 0
    day, dying = 0, dies_at
    if dies_at != "the start":
        with suppress(SystemExit):
            assert cli.main(["daily", "--config", str(path)]) == (2 if dies_at else 0)
    dying = None
    stored = dies_at in ("the export", "the check record", None)
    records.clear()
    for day in range(next_run, 9):
        code = cli.main(["daily", "--config", str(path)])
        failing = day < 3 or (day == next_run and not stored)
        assert (code, records.pop()) == (0, (failing, True))  # the record is red, and the job did its work


def test_calls_that_arrive_late_heal_a_partial_day_and_its_check(connection, settings):
    steady(connection, end=START)
    steady(connection, start=END - timedelta(hours=1))
    for _ in range(2):
        assert "2030-03-09: no complete record from the router" in run(connection, settings)[1]
    steady(connection, start=START + timedelta(minutes=1), end=END)
    assert run(connection, settings)[1] is None


def test_a_long_backfill_is_summarised_as_a_range(connection, settings):
    steady(connection)
    error = run(connection, settings, since=DAY - timedelta(days=400))[1]
    assert "2029-02-02 to 2030-03-04 (396 days)" in error
    assert len(error) < 200


def test_the_summary_names_the_days_written(connection, settings):
    steady(connection)
    summary = daily.run(connection, settings.daily, lambda _: None, now=NOW)
    assert summary.startswith("wrote 2030-03-07, 2030-03-08, 2030-03-09; ")


def test_a_call_site_named_all_is_not_a_total(connection, settings):
    steady(connection)
    router(connection, "a", callsite="ALL", model="ALL")
    rows, error = run(connection, settings)
    assert (error, rows[str(DAY), "router", "unattributed", "ALL"]["calls"]) == (None, 1)


def test_a_router_call_without_a_call_site_is_named_by_its_key(connection, settings):
    steady(connection)
    router(connection, "alias-only", app="draft-worker")  # "draft" makes it a draft.
    router(connection, "plain", app="batch")
    router(connection, "tagged", callsite="review", app="batch")
    router(connection, "total", app="ALL")
    rows, error = run(connection, settings)
    day = str(DAY)
    assert error is None
    assert {category: rows[day, "router", category, "model-a"]["calls"]
            for category in ("drafts", "batch", "reviews", "unattributed")} == {
        "drafts": 1, "batch": 1, "reviews": 1, "unattributed": 1}


@pytest.mark.parametrize("day", [0, 29])
def test_a_credit_cannot_start_on_a_day_missing_in_some_months(settings, day):
    credit = dict(source="example", amount_usd=100, day_of_month=day, model_prefix="paid")
    with pytest.raises(ValueError, match="day_of_month"):
        DailySettings.model_validate({**settings.daily.model_dump(), "credits": [credit]})


def test_two_credits_cannot_share_a_daily_source(settings):
    credit = dict(source="example", amount_usd=100, day_of_month=8, model_prefix="paid")
    with pytest.raises(ValueError, match="credit sources must be distinct"):
        DailySettings.model_validate({**settings.daily.model_dump(), "credits": [credit, credit]})


@pytest.fixture
def credited(connection, tmp_path):
    settings = Settings.load(write(tmp_path, CONFIG + """
    credits:
      - {source: example, amount_usd: 100, day_of_month: 8, model_prefix: 'paid_'}
"""))
    start = datetime(2030, 4, 8, tzinfo=timezone.utc)
    steady(connection, start - timedelta(days=2), start + timedelta(days=33))
    router(connection, "first", at=start, model="paid_a", spend=12)
    router(connection, "last", at=start + timedelta(days=14), model="paid_b", spend=8)
    router(connection, "other", at=start, model="paidX", spend=0)
    assert run(connection, changed(settings, timezone="UTC", day_start_hour=0),
               since=start.date(), now=start + timedelta(days=31))[1] is None
    return connection.cursor()


def test_credit_pace_counts_only_matching_details_and_resets_at_renewal(credited):
    credited.execute("SELECT day, source, unit, used, round(even, 2), will_lapse, ends FROM console.credit_day "
                     "WHERE day IN ('2030-04-22', '2030-05-08') ORDER BY day")
    assert credited.fetchall() == [
        (date(2030, 4, 22), "example", "usd", 20, 50, 60, date(2030, 5, 7)),
        (date(2030, 5, 8), "example", "usd", 0, Decimal("3.23"), 100, date(2030, 6, 7)),
    ]


@pytest.mark.parametrize(("damage", "remaining"), [
    ("DELETE FROM usage.calls_day WHERE day = '2030-04-22'", 15),
    ("DELETE FROM usage.calls_day WHERE day = '2030-04-22' AND source = 'router' AND category = 'ALL'", 16),
    ("UPDATE usage.calls_day SET state = 'partial' WHERE day = '2030-04-22' AND source = 'router'", 16),
    ("UPDATE usage.calls_day SET calls_unpriced = 1 WHERE model = 'paid_b'", 16),
    ("UPDATE usage.calls_day SET calls_unpriced = NULL WHERE model = 'paid_b'", 16),
])
def test_missing_partial_or_unpriced_usage_invalidates_the_rest_of_the_credit_period(credited, damage, remaining):
    credited.execute(damage)
    credited.execute("SELECT used, will_lapse FROM console.credit_day WHERE day BETWEEN '2030-04-22' AND '2030-05-07'")
    assert credited.fetchall() == [(None, None)] * remaining
    credited.execute("SELECT used FROM console.credit_day WHERE day IN ('2030-04-21', '2030-05-08') ORDER BY day")
    assert credited.fetchall() == [(12,), (0,)]


def test_a_console_login_that_reads_only_its_schema_sees_each_apps_calls(connection, settings):
    """A call site shared by two apps is split by their keys; without a key the configured category names the app."""
    steady(connection)
    router(connection, "a", callsite="review.pr", app="app-a", spend=1)
    router(connection, "b", callsite="review.pr", app="app-b", spend=2, status="failure")
    router(connection, "c", callsite="review.pr", spend=4)
    router(connection, "d", callsite="other", app="ALL", spend=8)
    cursor = connection.cursor()
    cursor.execute("DROP ROLE IF EXISTS usage_console_read; CREATE ROLE usage_console_read; CREATE SCHEMA console;"
                   "GRANT USAGE ON SCHEMA console TO usage_console_read;"
                   "ALTER DEFAULT PRIVILEGES IN SCHEMA console GRANT SELECT ON TABLES TO usage_console_read")
    connection.commit()
    for _ in range(2):  # A second run replaces the view and keeps the grant.
        assert run(connection, settings)[1] is None
    connection.commit()
    cursor.execute("SET ROLE usage_console_read")
    cursor.execute("SELECT * FROM console.credit_day")
    assert cursor.fetchall() == []
    cursor.execute("SELECT app, category, calls, calls_failed, spend_usd FROM console.calls_day "
                   "WHERE day = %s AND category NOT IN ('ALL', 'beat') ORDER BY spend_usd", (DAY,))
    seen = cursor.fetchall()
    with pytest.raises(Exception, match="permission denied"):
        cursor.execute("SELECT 1 FROM usage.calls_day")
    connection.rollback()
    cursor.execute("RESET ROLE; DROP OWNED BY usage_console_read; DROP ROLE usage_console_read")
    connection.commit()
    assert seen == [("app-a", "reviews", 1, 0, 1), ("app-b", "reviews", 1, 1, 2), ("reviews", "reviews", 1, 0, 4),
                    ("unknown", "other", 1, 0, 8)]


@pytest.fixture
def served(connection, settings):
    """The view over an empty table, and the last midnight UTC by the clock that it reads in this transaction."""
    run(connection, settings)
    cursor = connection.cursor()
    cursor.execute("SELECT now()")
    now = cursor.fetchone()[0].astimezone(timezone.utc)
    return cursor, now.replace(hour=0, minute=0, second=0, microsecond=0)


def test_served_calls_are_summed_by_utc_day_and_provider(connection, served):
    cursor, midnight = served
    before, second = midnight - timedelta(seconds=1), timedelta(seconds=1)
    router(connection, "before", at=before, app="app-a", cached_tokens=60)
    router(connection, "first", at=midnight, app="app-a", cached_tokens=40)
    router(connection, "no-cached", at=midnight + second, app="app-a", spend=0.25)
    router(connection, "no-tokens", at=midnight + 2 * second, app="app-a", tokens=0, out=0, spend=0, cached_tokens=0)
    router(connection, "other-provider", at=midnight, provider="azure", app="app-a")
    router(connection, "no-provider", at=midnight, provider=None, tokens=0, out=0, spend=0, cached_tokens=0)
    router(connection, "empty-provider", at=midnight + second, provider="", tokens=0, out=0, spend=0)
    router(connection, "failed", at=midnight, status="failure", app="app-a")
    router(connection, "no-outcome", at=midnight, status=None, app="app-a")
    cursor.execute("SELECT * FROM console.router_usage_day ORDER BY day, provider")
    assert [column[0] for column in cursor.description] == [
        "day", "provider", "model", "app", "calls", "calls_unreported", "input_tokens", "cached_tokens", "output_tokens",
        "spend_usd", "first_call", "last_call"]
    today = midnight.date()
    assert cursor.fetchall() == [
        (before.date(), "openai", "model-a", "app-a", 1, 0, 100, 60, 10, 0.5, before, before),
        (today, "azure", "model-a", "app-a", 1, 0, 100, None, 10, 0.5, midnight, midnight),
        (today, "openai", "model-a", "app-a", 3, 1, 200, 40, 20, None, midnight, midnight + 2 * second),
        (today, None, "model-a", None, 2, 2, None, None, None, None, midnight, midnight + second)]


def test_an_hour_loses_a_call_at_its_edge_or_the_hours_do_not_add_up_to_their_day(connection, served):
    cursor, midnight = served
    hour, second = timedelta(hours=1), timedelta(seconds=1)
    # In the zone of this session, half an hour off UTC, a row still starts at a full hour UTC.
    cursor.execute("SET LOCAL timezone = 'Asia/Kolkata'")
    router(connection, "last-second", at=midnight - 2 * hour - second, app="app-a", cached_tokens=60, spend=0.25)
    router(connection, "next-second", at=midnight - 2 * hour, app="app-a")
    router(connection, "same-hour", at=midnight - hour - second, app="app-a", tokens=0, out=0)
    router(connection, "other-app", at=midnight - hour, app="app-b", spend=0)
    router(connection, "other-app-priced", at=midnight - 3 * hour, app="app-b")
    router(connection, "other-day", at=midnight, app="app-a")
    router(connection, "failed", at=midnight - hour, status="failure", app="app-a")
    cursor.execute("SELECT * FROM console.router_usage_hour WHERE app = 'app-a' ORDER BY hour")
    assert [column[0] for column in cursor.description] == [
        "hour", "provider", "model", "app", "calls", "calls_unreported", "input_tokens", "cached_tokens", "output_tokens",
        "spend_usd", "first_call", "last_call"]
    group = ("openai", "model-a", "app-a")
    assert cursor.fetchall() == [
        (midnight - 3 * hour, *group, 1, 0, 100, 60, 10, 0.25, *[midnight - 2 * hour - second] * 2),
        (midnight - 2 * hour, *group, 2, 1, 100, None, 10, 1, midnight - 2 * hour, midnight - hour - second),
        (midnight, *group, 1, 0, 100, None, 10, 0.5, midnight, midnight)]
    cursor.execute("SELECT * FROM console.router_usage_day ORDER BY day, app")
    yesterday = (midnight - hour).date()
    assert cursor.fetchall() == [
        (yesterday, *group, 3, 1, 200, 60, 20, 1.25, midnight - 2 * hour - second, midnight - hour - second),
        (yesterday, "openai", "model-a", "app-b", 2, 0, 200, None, 20, None, midnight - 3 * hour, midnight - hour),
        (midnight.date(), *group, 1, 0, 100, None, 10, 0.5, midnight, midnight)]


@pytest.mark.parametrize(("zero", "alone", "with_a_priced_call"), [
    ({}, None, None),
    ({"cache_hit": "True", "tokens": 0, "out": 0}, None, None),
    ({"cache_hit": "True"}, 0, 0.5),
    ({"provider": "chatgpt"}, 0, 0.5),
    ({"provider": "claude-plan"}, 0, 0.5),
])
def test_a_missing_price_is_not_shown_as_free_or_as_a_whole_sum(connection, served, zero, alone, with_a_priced_call):
    cursor, midnight = served
    router(connection, "alone", at=midnight, model="alone", spend=0, **zero)
    router(connection, "zero", at=midnight, model="both", spend=0, **zero)
    router(connection, "priced", at=midnight, model="both", provider=zero.get("provider", "openai"))
    cursor.execute("SELECT model, spend_usd FROM console.router_usage_day")
    assert dict(cursor.fetchall()) == {"alone": alone, "both": with_a_priced_call}


def test_a_failed_call_without_a_reason_is_left_out_or_a_served_one_is_counted(connection, served):
    cursor, midnight = served
    second = timedelta(seconds=1)
    for name, at, failure in (("limit", midnight, "429 rate_limited"), ("limit-again", midnight + second, "429 rate_limited"),
                              ("no-money", midnight, "402 payment_required"), ("no-reason", midnight, None),
                              ("day-before", midnight - second, None)):
        router(connection, name, at=at, status="failure", app="app-a", failure=failure)
    router(connection, "served", at=midnight, app="app-a")
    router(connection, "no-outcome", at=midnight, status=None, app="app-a")
    cursor.execute("SELECT * FROM console.router_failure_day ORDER BY day, failure")
    assert [column[0] for column in cursor.description] == ["day", "app", "failure", "calls", "first_call", "last_call"]
    today = midnight.date()
    assert cursor.fetchall() == [
        ((midnight - second).date(), "app-a", None, 1, *[midnight - second] * 2),
        (today, "app-a", "402 payment_required", 1, midnight, midnight),
        (today, "app-a", "429 rate_limited", 2, midnight, midnight + second),
        (today, "app-a", None, 1, midnight, midnight)]


def test_served_and_failed_calls_cover_35_whole_utc_days(connection, served):
    cursor, midnight = served
    oldest = midnight - timedelta(days=34)
    for name, at in {"too-old": oldest - timedelta(seconds=1), "oldest": oldest,
                     "tomorrow": midnight + timedelta(days=1)}.items():
        router(connection, name, at=at)
        router(connection, f"{name}-failed", at=at, status="failure")
    for view in ("router_usage_day", "router_failure_day"):
        cursor.execute(f"SELECT day, calls FROM console.{view}")
        assert cursor.fetchall() == [(oldest.date(), 1)]


def test_a_console_login_reads_calls_and_no_text_that_a_caller_declared(connection, served):
    cursor, midnight = served
    key = "sk-invented-key"
    declared = dict.fromkeys(("callsite", "trace_id", "span_id", "run_id", "group_asked"), key)
    router(connection, "served", at=midnight, **declared)
    router(connection, "failed", at=midnight, status="failure", **{**declared, "model": key, "provider": key})
    cursor.execute("CREATE ROLE usage_served_read; GRANT USAGE ON SCHEMA console TO usage_served_read;"
                   "GRANT SELECT ON ALL TABLES IN SCHEMA console TO usage_served_read; SET LOCAL ROLE usage_served_read")
    for view in ("router_usage_day", "router_usage_hour", "router_failure_day"):
        cursor.execute(f"SELECT calls, to_jsonb(v)::text FROM console.{view} v")
        [(count, text)] = cursor.fetchall()
        assert (count, key in text) == (1, False)
    with pytest.raises(Exception, match="permission denied"):  # Closing the connection takes the role back.
        cursor.execute("SELECT 1 FROM usage.router_calls")


def test_a_table_stored_before_apps_keeps_its_days_and_gains_them(connection, settings):
    steady(connection)
    router(connection, "a", app="batch")
    stored, _ = run(connection, settings)
    connection.cursor().execute("DROP SCHEMA console CASCADE; ALTER TABLE usage.calls_day DROP app, "
                                "ADD PRIMARY KEY (day, source, category, model)")
    connection.commit()
    rows, error = run(connection, settings, now=NOW + timedelta(days=1))
    recomputed, kept = str(DAY), str(DAY - timedelta(days=2))
    assert (error, day_rows(rows)) == (None, day_rows(stored))
    assert rows[recomputed, "router", "batch", "model-a"]["app"] == "batch"
    apps = {key[1:3]: row["app"] for key, row in rows.items() if key[0] == kept}
    assert apps == {("ALL", "ALL"): "ALL", ("router", "ALL"): "ALL", ("router", "beat"): "unknown"}


def test_a_view_in_place_of_a_table_is_refused(settings):
    with pytest.raises(ValueError, match="console_schema must not be the schema of the tables"):
        DailySettings.model_validate({**settings.daily.model_dump(), "console_schema": "usage"})


def test_days_skipped_by_a_manual_run_are_still_filled(connection, settings):
    steady(connection)
    run(connection, settings)
    later = NOW + timedelta(days=10)
    run(connection, settings, now=later, since=DAY + timedelta(days=10))
    rows, _ = run(connection, settings, now=later)
    assert {date.fromisoformat(day) for day, *_ in rows} == {DAY + timedelta(days=n) for n in range(-2, 11)}


def test_empty_and_literal_unknown_models_share_a_row(connection, settings):
    steady(connection)
    for name, model in {"a": "", "b": "unknown"}.items():
        router(connection, name, model=model)
    assert run(connection, settings)[0][str(DAY), "router", "unattributed", "unknown"]["calls"] == 2


@pytest.mark.parametrize("provider", ["chatgpt", "claude-plan"])
def test_plan_calls_count_tokens_and_only_cost_what_was_billed_past_the_plan(connection, settings, provider):
    steady(connection)
    router(connection, "included", provider=provider, spend=0, callsite="plan")
    router(connection, "no tokens", provider=provider, spend=0, tokens=0, out=0, callsite="plan")
    router(connection, "extra", provider=provider, spend=0.5)
    rows, error = run(connection, settings)
    plan = rows[str(DAY), "router", "plan", "model-a"]
    assert (plan["calls"], plan["input_tokens"], plan["output_tokens"], plan["spend_usd"]) == (2, 100, 10, 0)
    assert (error, calls(rows), total(rows)["calls_unpriced"], total(rows)["spend_usd"]) == (None, 3, 0, 0.5)


def test_only_the_newest_day_can_replace_a_day_with_trace_calls(connection, settings):
    steady(connection)
    stored, _ = run(connection, settings)
    previous = DAY - timedelta(days=1)
    cursor = connection.cursor()
    cursor.execute("INSERT INTO usage.calls_day (day, source, category, model, app, state, day_start, day_end, calls) "
                   "SELECT day, 'trace', category, model, app, state, day_start, day_end, CASE WHEN day >= %s THEN 2 END "
                   "FROM usage.calls_day WHERE source = 'ALL'", (previous,))
    cursor.execute("UPDATE usage.calls_day SET calls = calls + 2 WHERE source = 'ALL' AND day >= %s", (previous,))
    connection.commit()
    for days in range(3):
        router(connection, f"late-{days}", at=MIDDAY - timedelta(days=days))
    rows, error = run(connection, settings, since=DAY - timedelta(days=2))
    assert error is None
    assert total(rows, previous) == {**total(stored, previous), "calls": total(stored, previous)["calls"] + 2}
    assert {day for day, source, *_ in rows if source == "trace"} == {str(previous)}
    assert [calls(rows, DAY - timedelta(days=n)) for n in range(3)] == [1, 2, 1]


def test_the_newest_day_closes_at_its_own_end_when_clocks_go_back(connection, settings):
    steady(connection)
    autumn = changed(settings, day_start_hour=1)
    # New York repeats 01:00 to 02:00 on 2030-11-03, so a day edge at 01:00 is ambiguous.
    for minutes in range(0, 121, 15):
        now = datetime(2030, 11, 3, 5, tzinfo=timezone.utc) + timedelta(minutes=minutes)
        rows, _ = run(connection, autumn, now=now)
        assert max(datetime.fromisoformat(row["day_end"]) for row in rows.values()) <= now


@pytest.mark.parametrize("categories", [{"bad": "("}, {"rest": ".*", "bad": "["}])
def test_a_pattern_postgresql_refuses_fails_the_run(connection, settings, categories):
    """Also behind a rule that matches every call, and with no call to match."""
    broken = changed(settings, categories=categories).daily
    with pytest.raises(Exception) as caught:
        daily.run(connection, broken, lambda _: None, now=NOW)
    assert re.fullmatch(r"InvalidRegularExpression at daily\.py:\d+, SQLSTATE 2201B", cli.failure(caught.value))


def test_overlapping_runs_cannot_publish_out_of_order(connection, settings, monkeypatch, tmp_path, capsys):
    """The first run holds the lock through its check record; a second run stops before it reads or writes."""
    import psycopg

    def connect(*_args, **_kwargs):
        return psycopg.connect(os.environ["KREPIS_TEST_DSN"], cursor_factory=psycopg.ClientCursor, options="-c lock_timeout=100ms")

    steady(connection)
    router(connection, "a")
    connection.commit()
    path = write(tmp_path)
    published, checks, second = [], [], []

    def report(*args):
        checks.append(args[2])
        if len(checks) == 1:
            second.append(cli.main(["daily", "--config", str(path)]))
        return True

    monkeypatch.setattr(cli, "datetime", type("Clock", (), {"now": staticmethod(lambda _zone: NOW)}))
    monkeypatch.setattr(cli, "connect_store", connect)
    monkeypatch.setattr(cli, "publisher", lambda *_: published.append)
    monkeypatch.setattr(cli, "report", report)
    assert cli.main(["daily", "--config", str(path)]) == 0
    assert (second, checks, len(published)) == ([2], [None], 1)
    assert "another run holds the usage table" in capsys.readouterr().err
    assert cli.main(["daily", "--config", str(path)]) == 0


def cli_run(monkeypatch, tmp_path, command, config=CONFIG, *, stored=True):
    """The exit status, the published objects and the check status."""
    path = write(tmp_path, config)
    published, checks = [], []
    monkeypatch.setattr(cli, "publisher", lambda *_: published.append)
    monkeypatch.setattr(cli, "report", lambda _id, _label, error, *_: checks.append(error) or stored)
    try:
        code = cli.main([command, "--config", str(path)])
    except SystemExit as exit_:
        code = exit_.code
    return code, published, checks


@pytest.mark.parametrize(("command", "config"), [
    ("daily", CONFIG),  # The database is unreachable.
    ("daily", ""),
    ("daily", "llm_usage: {region: region-1}"),
    ("daily", CONFIG.replace("daily:", "hidden-value:")),
    ("daily", CONFIG.replace("New_York", "hidden-value")),
    ("check-config", CONFIG.replace('reviews: "^review"', "hidden-value: []")),
    ("daily", CONFIG.replace("usage.router_calls", "usage.router_calls; DROP TABLE x")),
    ("daily", CONFIG.replace("region-1", "[hidden-value")),
    ("check-config", "other: {}"),
    ("check-config", CONFIG.replace("day_start_hour: 19", "check_id: a/hidden-value")),
    ("check-config", CONFIG.replace("reviews:", "ALL:")),
    ("check-config", CONFIG.replace("drafts:", "reviews:")),  # A repeated key would drop the first rule.
    ("check-config", CONFIG.replace("recompute_days: 3", "max_gap_hours: 23")),
    ("check-config", CONFIG.replace("recompute_days: 3", "recompute_days: 1")),
])
def test_input_that_was_not_examined_never_exits_zero(monkeypatch, tmp_path, capsys, command, config):
    def unreachable(*_args, **_kwargs):
        raise RuntimeError("could not connect")
    monkeypatch.setattr(cli, "connect_store", unreachable)
    code, published, checks = cli_run(monkeypatch, tmp_path, command, config)
    assert (code, published) == (2, [])
    assert all(checks)
    assert "hidden-value" not in "".join(capsys.readouterr())


def test_a_refused_argument_is_not_repeated(tmp_path, capsys):
    with pytest.raises(SystemExit) as stopped:
        cli.main(["daily", "--config", str(write(tmp_path)), "--since", "hidden-value"])
    error = capsys.readouterr().err
    assert (stopped.value.code, "--since was refused" in error, "hidden-value" in error) == (2, True, False)


def test_a_lost_check_record_fails_the_run(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "measure", lambda *_: "measured")
    assert cli_run(monkeypatch, tmp_path, "daily")[0] == 0
    assert cli_run(monkeypatch, tmp_path, "daily", stored=False)[0] == 2
    assert cli_run(monkeypatch, tmp_path, "check-config", stored=False)[0] == 0


@pytest.mark.parametrize("emitter", ["present", "broken"])
def test_a_credential_never_reaches_output_logs_or_the_check(monkeypatch, tmp_path, capsys, caplog, emitter):
    """Through the real connect wrapper, with a value that the driver quotes in its error."""
    checks: list[object] = []

    def emit_result(**fields):
        checks.append(fields)
        if emitter == "broken":
            raise ValueError("hidden-value")
        return "stored"

    path = write(tmp_path)
    monkeypatch.setitem(sys.modules, "nousergon_lib", types.ModuleType("nousergon_lib"))
    monkeypatch.setitem(sys.modules, "nousergon_lib.fleet_check_result", types.SimpleNamespace(emit_result=emit_result))
    monkeypatch.setattr(metrics, "ssm_secret", lambda *_, **__: "hidden-value")
    monkeypatch.setattr(cli, "publisher", lambda *_: None)
    assert cli.main(["daily", "--config", str(path)]) == 2
    captured = capsys.readouterr()
    assert checks[0]["status"] == "error"
    assert checks[0]["summary"].startswith("daily failed: ")
    assert ("check record not published" in captured.err) == (emitter == "broken")
    assert "hidden" not in "".join([*map(str, checks), *captured, caplog.text])


def test_a_refusing_store_is_named_by_step_and_never_quoted(connection, tmp_path):
    """The real command and boto3. The export and the check record are refused."""
    connection.commit()
    seen = []

    class Refusing(BaseHTTPRequestHandler):
        def answer(self):
            wants = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            seen.append(self.command)
            granted = self.command == "POST" and b"example-dsn" in wants
            body = (b"<Error><Code>AccessDenied</Code><Message>hidden-value</Message></Error>" if self.command == "PUT"
                    else json.dumps({"Parameter": {"Value": os.environ["KREPIS_TEST_DSN"]}} if granted else
                                    {"__type": "AccessDeniedException", "message": "hidden-value"}).encode())
            self.send_response(200 if granted else 403)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_PUT = do_POST = answer

        def log_message(self, *_args):
            pass

    package = tmp_path / "nousergon_lib"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "fleet_check_result.py").write_text("""
import logging
def emit_result(**_):  # Logs its failure as nousergon-lib does.
    try:
        import boto3
        boto3.client("s3").put_object(Bucket="example-bucket", Key="check.json", Body=b"{}")
    except Exception as exc:
        logging.getLogger(__name__).warning("could not publish: %s", exc, exc_info=True)
""")
    path = write(tmp_path)
    with HTTPServer(("127.0.0.1", 0), Refusing) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        done = subprocess.run(
            [sys.executable, "-m", "krepis.llm_usage", "daily", "--config", str(path)],
            check=False, capture_output=True, text=True, timeout=60, env={
                "PATH": os.environ["PATH"], "PYTHONPATH": os.pathsep.join([str(tmp_path), str(Path(cli.__file__).parents[2])]),
                "AWS_ENDPOINT_URL": f"http://127.0.0.1:{server.server_port}", "AWS_DEFAULT_REGION": "us-east-1",
                "AWS_ACCESS_KEY_ID": "example", "AWS_SECRET_ACCESS_KEY": "example", "NO_PROXY": "127.0.0.1"})
        server.shutdown()
    assert (done.returncode, seen) == (2, ["POST", "PUT", "PUT"])
    assert "hidden-value" not in done.stdout + done.stderr
    assert '"at": "nousergon_lib.fleet_check_result:' in done.stderr
    line = r"^daily failed: \w+ at __main__\.py:\d+(, HTTP 403)?; check record not published$"
    assert re.search(line, done.stderr, re.MULTILINE)
