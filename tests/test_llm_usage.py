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
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from krepis.agent_slot import metrics
from krepis.llm import LLMResult, LLMUsage
from krepis.llm_config import ROUTER_EDGE_PROVIDER
from krepis.llm_trace import TraceContext, build_trace_record
from krepis.llm_usage import __main__ as cli
from krepis.llm_usage import daily
from krepis.llm_usage.settings import DailySettings, Settings

DAY = date(2030, 3, 9)  # The 23-hour day: New York clocks change on 2030-03-10.
NOW = datetime(2030, 3, 11, 1, 30, tzinfo=timezone.utc)
CONFIG = """
llm_usage:
  region: region-1
  daily:
    dsn_parameter: example-dsn
    table: usage.calls_day
    trace_table: usage.traces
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
    psycopg2 = pytest.importorskip("psycopg2")
    with closing(psycopg2.connect(dsn)) as conn:
        # One database for every pytest worker: a test waits here until the one before it has closed.
        conn.cursor().execute("SELECT pg_advisory_lock(1)")
        conn.cursor().execute("""
            DROP SCHEMA IF EXISTS usage CASCADE; DROP SCHEMA IF EXISTS console CASCADE; DROP TABLE IF EXISTS "LiteLLM_SpendLogs"; CREATE SCHEMA usage;
            SET timezone = 'Asia/Tokyo';
            CREATE TABLE "LiteLLM_SpendLogs" (request_id text, model text, "startTime" timestamp, "endTime" timestamp,
                status text, prompt_tokens int, completion_tokens int, spend double precision, metadata jsonb,
                request_tags jsonb, cache_hit text, custom_llm_provider text);
            CREATE TABLE usage.traces (call_id text, trace_id text, span_id text, started_at timestamptz,
                duration_ms double precision, callsite text, request_model text, response_model text, status text,
                tokens_in bigint, tokens_out bigint, tokens_cached bigint, cost_usd_estimate double precision,
                run_id text, record jsonb, provider text DEFAULT 'example')""")
        yield conn


START, END = datetime(2030, 3, 10, 0, tzinfo=timezone.utc), datetime(2030, 3, 10, 23, tzinfo=timezone.utc)
MIDDAY = START + timedelta(hours=5)


def router(conn, request_id, *, at=MIDDAY, status="success", tokens=100, out=10, spend=0.5, caller=None, tags=(),
           cache_hit="", model="model-a", provider="openai", **metadata):
    at = at.replace(tzinfo=None)
    conn.cursor().execute('INSERT INTO "LiteLLM_SpendLogs" VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)', (
        request_id, model, at, at + timedelta(seconds=2), status, tokens, out, spend,
        json.dumps({"spend_logs_metadata": caller, **metadata}), json.dumps(list(tags)), cache_hit, provider))


def trace(conn, span, *, status="success", cost=0.25, edge=None, at=MIDDAY, usage=None, tokens=40, provider="example"):
    """``edge`` is the router's request id. The provider says whether the call went through the router."""
    conn.cursor().execute("INSERT INTO usage.traces VALUES (%s,'t',%s,%s,1000,'draft.write','model-b',%s,%s,%s,4,10,%s,"
                          "'run-1',%s,%s)", (span, span, at, "model-b" if status == "success" else None, status, tokens, cost,
                                          json.dumps({"krepis": {"route": {"edge_request_id": edge}, "usage": usage}}), provider))


def steady(conn, source, start=START - timedelta(days=4), end=START + timedelta(days=16)):
    """A failed call without usage every ten hours: it proves the source was up and adds only to the call counts."""
    while start < end:
        if source == "router":
            router(conn, f"beat-{start}", at=start, status="failure", tokens=0, out=0, spend=0, tags=["callsite:beat"])
        else:
            conn.cursor().execute("INSERT INTO usage.traces VALUES (%s,'t',%s,%s,NULL,'beat','beat',NULL,'failed',0,0,0,"
                                  "NULL,NULL,'{}')", (f"beat-{start}", f"beat-{start}", start))
        start += timedelta(hours=10)


def history(conn):
    """Both sources are up around every day under test."""
    steady(conn, "router")
    steady(conn, "trace")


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


def states(rows, day=DAY):
    return [rows[str(day), source, "ALL", "ALL"]["state"] for source in ("router", "trace", "ALL")]


def test_failures_missing_prices_and_calls_seen_twice_are_not_misreported(connection, settings):
    history(connection)
    router(connection, "a", caller={"callsite_id": "review.pr", "run_id": "r1"}, attempted_fallbacks=1,
           usage_object={"prompt_tokens_details": {"cached_tokens": 60}})
    router(connection, "b", tags=["callsite:review.pr"], tokens=300, spend=0)
    router(connection, "c", status="failure", tokens=0, out=0, spend=0)
    router(connection, "d", caller={"trace_id": "t", "span_id": "same-span"})
    trace(connection, "same-span", provider=ROUTER_EDGE_PROVIDER)
    trace(connection, "same-edge", edge="a", provider=ROUTER_EDGE_PROVIDER)
    trace(connection, "refused", status="failed", cost=None, provider=ROUTER_EDGE_PROVIDER)
    trace(connection, "direct")
    trace(connection, "died", status="failed", cost=None)
    rows, error = run(connection, settings)
    day = str(DAY)

    assert error is None
    reviews = rows[day, "router", "reviews", "model-a"]
    assert (reviews["calls"], reviews["calls_failed"], reviews["calls_unpriced"], reviews["calls_fallback"]) == (2, 0, 1, 1)
    assert (reviews["input_tokens"], reviews["cached_tokens"], reviews["input_tokens_p50"]) == (400, 60, 200)
    assert (reviews["spend_usd"], reviews["latency_ms_p50"], reviews["runs"]) == (0.5, 2000, 1)
    unknown = rows[day, "router", "unattributed", "model-a"]
    assert (unknown["calls"], unknown["calls_failed"], unknown["calls_fallback"], unknown["runs"]) == (2, 1, None, None)
    drafts = rows[day, "trace", "drafts", "model-b"]
    assert (drafts["calls"], drafts["calls_failed"], drafts["spend_usd"]) == (2, 1, 0.25)
    everything = total(rows)
    assert (everything["runs"], everything["input_tokens_p50"], everything["state"]) == (2, 100, "complete")
    details = [row for (at, _, category, _), row in rows.items() if at == day and category != "ALL"]
    for column in ("calls", "calls_failed", "calls_unknown", "calls_unpriced", "input_tokens", "output_tokens", "spend_usd"):
        assert everything[column] == sum(row[column] or 0 for row in details), column


def test_a_reported_zero_is_kept_and_an_unreported_figure_is_unknown(connection, settings):
    history(connection)
    router(connection, "zero-output", tags=["callsite:zero"], out=0)
    router(connection, "with-output", tags=["callsite:zero"], out=100)
    router(connection, "cached", tags=["callsite:cached"], spend=0, cache_hit="True")
    router(connection, "no-usage", tags=["callsite:none"], tokens=0, out=0, spend=0, status=None)
    trace(connection, "never-finished", status="started", cost=None)
    rows, _ = run(connection, settings)
    day = str(DAY)
    assert rows[day, "router", "zero", "model-a"]["output_tokens_p95"] == 95
    cached = rows[day, "router", "cached", "model-a"]
    assert (cached["spend_usd"], cached["calls_unpriced"]) == (0, 0)
    for row in (rows[day, "router", "none", "model-a"], rows[day, "trace", "drafts", "model-b"]):
        assert (row["calls_failed"], row["calls_unknown"], row["calls_unpriced"], row["spend_usd"]) == (0, 1, 1, None)
    assert rows[day, "router", "none", "model-a"]["input_tokens"] is None


@pytest.mark.parametrize("identity", [{"edge": "straddle"}, {}], ids=["request id", "span"])
@pytest.mark.parametrize(("traced", "routed", "day"), [(-1, 0, DAY), (0, -1, DAY - timedelta(days=1))])
def test_a_call_on_two_sides_of_a_boundary_is_counted_once_whenever_its_router_row_arrives(
        connection, settings, identity, traced, routed, day):
    """Before the first run, after it, or once the traced day is no longer recomputed."""
    history(connection)
    settings = changed(settings, recompute_days=2)
    trace(connection, "s", at=START + timedelta(seconds=traced), cost=5, provider=ROUTER_EDGE_PROVIDER, **identity)
    traced_on = DAY if traced == 0 else DAY - timedelta(days=1)

    def arrives():
        router(connection, "straddle", at=START + timedelta(seconds=routed), spend=5,
               caller=None if identity else {"trace_id": "t", "span_id": "s"})

    def counted(rows):
        return {day: calls(rows, day) for day in {date.fromisoformat(key[0]) for key in rows} if calls(rows, day)}

    connection.commit()
    arrives()
    rows, error = run(connection, settings)
    assert (error, counted(rows)) == (None, {day: 1})
    connection.cursor().execute("DROP TABLE usage.calls_day CASCADE; DELETE FROM \"LiteLLM_SpendLogs\" WHERE request_id = 'straddle'")

    rows, error = run(connection, settings)
    assert (error, counted(rows)) == (f"usage unknown for {traced_on}: no complete record from router", {})
    connection.commit()
    arrives()
    rows, error = run(connection, settings, now=NOW + timedelta(days=int(day == DAY)))
    assert counted(rows) == {day: 1}
    assert (error, states(rows, traced_on)) == (None, ["complete"] * 3)


@pytest.mark.parametrize("source", ["router", "trace"])
@pytest.mark.parametrize("held", [True, False])
def test_a_call_that_arrives_after_its_day_left_the_recent_ones_is_still_added(connection, settings, source, held):
    """Traces are spooled for days when their store is down. Once a purge may have reached the day, it stays as stored."""
    history(connection)
    router(connection, "a")
    kept = changed(settings, retention_days=500 if held else 10)
    stored, _ = run(connection, kept)
    connection.commit()
    (router if source == "router" else trace)(connection, "late")
    for _ in range(2):
        rows, error = run(connection, kept, now=NOW + timedelta(days=8))
        assert (error, calls(rows)) == (None, 1 + held)
        assert (day_rows(rows) == day_rows(stored)) is not held


@pytest.mark.parametrize("neighbour", ["complete", "partial"])
def test_an_earlier_day_that_also_lost_a_call_is_kept_and_named(connection, settings, neighbour):
    """It is picked in every run from then on, so neither it nor a partial day beside it may fail the check."""
    history(connection)
    router(connection, "a", spend=7)
    if neighbour == "partial":
        trace(connection, "lost", at=START - timedelta(hours=2), provider=ROUTER_EDGE_PROVIDER)
    stored, _ = run(connection, settings)
    connection.cursor().execute("DELETE FROM \"LiteLLM_SpendLogs\" WHERE request_id = 'a'")
    connection.commit()
    trace(connection, "late")
    summary = daily.run(connection, settings.daily, lambda _: None, now=NOW + timedelta(days=8))
    assert ("partial since earlier: 2030-03-08" in summary) == (neighbour == "partial")
    assert summary.endswith("; earlier days kept, a source has fewer calls for them than before: 2030-03-09")
    assert day_rows(run(connection, settings, now=NOW + timedelta(days=8))[0]) == day_rows(stored)


@pytest.mark.parametrize(("status", "answers", "rows_there", "state"), [
    ("success", 2, 1, "partial"), ("success", 2, 2, "complete"), ("success", None, 0, "partial"),
    ("started", 0, 0, "partial"),  # No outcome is known, so it may have been answered.
    ("failed", 1, 0, "partial"), ("failed", 0, 0, "complete")])
def test_a_traced_call_with_fewer_router_rows_than_answers_is_unrecorded(
        connection, settings, status, answers, rows_there, state):
    history(connection)
    caller = {"trace_id": "t", "span_id": "s"}
    trace(connection, "s", status=status, provider=ROUTER_EDGE_PROVIDER, usage=answers is not None and {"attempts": answers})
    router(connection, "refused", status="failure", spend=0, caller=caller)  # A row, but of no answer.
    for n in range(rows_there):
        router(connection, f"answer-{n}", spend=5, caller=caller)
    rows, _ = run(connection, settings)
    assert (states(rows)[0], calls(rows)) == (state, 1 + rows_there)


@pytest.mark.parametrize("identity", [{"edge": "a"}, {}], ids=["request id", "span"])
def test_a_trace_that_names_the_upstream_provider_is_not_counted_beside_its_router_row(connection, settings, identity):
    history(connection)
    router(connection, "a", spend=5, caller=None if identity else {"trace_id": "t", "span_id": "s"})
    trace(connection, "s", cost=5, **identity)
    rows, error = run(connection, settings)
    assert (error, calls(rows), total(rows)["spend_usd"]) == (None, 1, 5)


@pytest.mark.parametrize("later", [timedelta(0), timedelta(days=2)], ids=["both days", "one left"])
def test_a_router_row_lost_from_the_day_before_does_not_count_its_call_twice(connection, settings, later):
    history(connection)
    router(connection, "straddle", at=START - timedelta(seconds=1), spend=5)
    trace(connection, "s", at=START + timedelta(seconds=1), cost=5, edge="straddle", provider=ROUTER_EDGE_PROVIDER)
    stored, _ = run(connection, settings)
    connection.cursor().execute("DELETE FROM \"LiteLLM_SpendLogs\" WHERE request_id = 'straddle'")
    rows, error = run(connection, settings, now=NOW + later)
    before = DAY - timedelta(days=1)
    assert error == "usage unknown for 2030-03-09: no complete record from router" + (
        "" if later else "; stored days kept, a source has fewer calls for them than before: 2030-03-08")
    assert (calls(rows, before), calls(rows), total(rows, before)["spend_usd"]) == (1, 0, 5)
    assert day_rows(rows, before) == day_rows(stored, before)


def test_a_day_is_the_configured_local_window(connection, settings):
    history(connection)
    for name, at in {"before": START - timedelta(seconds=1), "first": START,
                     "last": END - timedelta(seconds=1), "after": END}.items():
        router(connection, name, at=at)
    row = run(connection, settings)[0][str(DAY), "router", "unattributed", "model-a"]
    assert row["calls"] == 2
    assert [datetime.fromisoformat(row[edge]) for edge in ("day_start", "day_end")] == [START, END]


def test_late_rows_are_absorbed_and_an_outage_is_resumed_from_the_table(connection, settings):
    history(connection)
    router(connection, "a")
    trace(connection, "a")
    assert calls(run(connection, settings)[0]) == 2
    router(connection, "late")
    assert calls(run(connection, settings)[0]) == 3
    for offset in range(1, 11):
        router(connection, f"day-{offset}", at=MIDDAY + timedelta(days=offset))
    rows, error = run(connection, settings, now=NOW + timedelta(days=10))
    assert error is None
    assert [calls(rows, DAY + timedelta(days=offset)) for offset in range(1, 11)] == [1] * 10


def test_a_quiet_source_is_unknown_in_the_table_and_named_with_every_day_it_touched(connection, settings):
    steady(connection, "router")
    steady(connection, "trace", end=START)
    steady(connection, "trace", start=END + timedelta(hours=1))
    rows, error = run(connection, settings)
    assert error == "usage unknown for 2030-03-08, 2030-03-09: no complete record from trace"
    quiet = rows[str(DAY), "trace", "ALL", "ALL"]
    assert (quiet["calls"], quiet["calls_failed"], quiet["spend_usd"]) == (None, None, None)
    assert states(rows) == ["complete", "partial", "partial"]
    # It fails every run, one that skips it included, while the day is recomputed, then stays named in the summary while it is exported.
    for offset, failing in {1: "2030-03-08, 2030-03-09, 2030-03-10", 2: "2030-03-09, 2030-03-10", 3: "2030-03-10"}.items():
        rows, error = run(connection, settings, now=NOW + timedelta(days=offset))
        assert error.startswith(f"usage unknown for {failing}: no complete record from trace")
        assert states(rows) == ["complete", "partial", "partial"]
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
    steady(connection, "trace")
    steady(connection, "router", end=stopped)
    router(connection, "last", at=stopped)
    router(connection, "future", at=NOW + timedelta(days=900))  # A wrong clock proves nothing.
    settled = NOW + timedelta(days=2)
    if resumed < NOW:
        steady(connection, "router", start=resumed)
    rows, error = run(connection, settings)
    assert (error is None) == (0 not in partial_days)
    if resumed >= NOW:
        steady(connection, "router", start=resumed)
    for _ in range(2):
        rows, _ = run(connection, settings, now=settled, since=DAY - timedelta(days=2))
        assert [n for n in range(-2, 3) if "partial" in states(rows, DAY + timedelta(days=n))] == partial_days


def day_rows(rows, day=DAY):
    return {key: {**row, "written_at": None} for key, row in rows.items() if key[0] == str(day)}


@pytest.mark.parametrize("purged", ['"LiteLLM_SpendLogs"', "usage.traces"])
def test_a_stored_day_is_never_rewritten_once_a_source_may_have_dropped_a_call(connection, settings, purged):
    """Even when a late call restores the count and the first instant of the day."""
    steady(connection, "router", end=NOW + timedelta(days=30))
    steady(connection, "trace", end=NOW + timedelta(days=30))
    router(connection, "big", at=START + timedelta(hours=1), spend=25)
    trace(connection, "big", at=START + timedelta(hours=1), cost=25)
    kept = changed(settings, retention_days=20)
    stored, error = run(connection, kept)
    assert (error, total(stored)["spend_usd"]) == (None, 50)
    later = END + timedelta(days=20)
    column = "\"startTime\" AT TIME ZONE 'UTC'" if purged.startswith('"') else "started_at"
    connection.cursor().execute(f"DELETE FROM {purged} WHERE {column} < %s", (START + timedelta(hours=2),))
    router(connection, "late", at=START, spend=1)
    trace(connection, "late", at=START, cost=1)
    rows, error = run(connection, kept, now=later, since=DAY)
    assert (rows, error) == ({}, "--since is before what the sources must still hold; nothing was written")
    rows, error = run(connection, kept, now=later)
    assert (error, day_rows(rows)) == (  # Only the next day, which no run had computed in time.
        "usage unknown for 2030-03-10: no complete record from router, trace", day_rows(stored))


@pytest.mark.parametrize("lost", ['"LiteLLM_SpendLogs"', "usage.traces", "\"LiteLLM_SpendLogs\" WHERE request_id = 'a'",
                                  "usage.traces WHERE span_id = 'a'"])
@pytest.mark.parametrize("since", [None, DAY - timedelta(days=1)])
def test_a_stored_day_is_kept_when_a_source_loses_calls(connection, settings, lost, since):
    """Within the retention that the config promises: emptied, or one call that leaves no gap."""
    history(connection)
    router(connection, "a", spend=7, caller={"trace_id": "t", "span_id": "a"})
    trace(connection, "a", cost=25)
    stored, _ = run(connection, settings)
    connection.cursor().execute(f"DELETE FROM {lost}")
    connection.commit()
    days = "2030-03-09" if "WHERE" in lost else "2030-03-07, 2030-03-08, 2030-03-09"
    for _ in range(2):
        rows, error = run(connection, settings, since=since)
        assert error == f"stored days kept, a source has fewer calls for them than before: {days}"
        assert day_rows(rows) == day_rows(stored)


def test_a_partial_day_is_kept_too_when_a_source_loses_its_calls(connection, settings):
    steady(connection, "router")
    router(connection, "a", spend=7)
    stored, error = run(connection, settings)
    unknown = "usage unknown for 2030-03-07, 2030-03-08, 2030-03-09: no complete record from trace"
    assert (error, states(stored), total(stored)["spend_usd"]) == (unknown, ["complete", "partial", "partial"], 7)
    connection.cursor().execute('DELETE FROM "LiteLLM_SpendLogs"')
    rows, error = run(connection, settings)
    assert rows == stored
    assert error == (f"{unknown}; stored days kept, a source has fewer calls for them than before: "
                     "2030-03-07, 2030-03-08, 2030-03-09")


@pytest.mark.parametrize("source", ["router", "trace"])
def test_a_day_stored_before_its_outage_was_long_enough_to_see_becomes_partial(connection, settings, source):
    steady(connection, "trace" if source == "router" else "router")
    steady(connection, source, end=END - timedelta(hours=2))
    add = router if source == "router" else trace
    add(connection, "last", at=END - timedelta(hours=2))
    rows, error = run(connection, settings, now=END + timedelta(minutes=30))
    assert (error, states(rows)[2]) == (None, "complete")
    connection.commit()
    steady(connection, source, start=END + timedelta(hours=20))
    rows, error = run(connection, settings, now=END + timedelta(days=1, minutes=30))
    assert error == f"usage unknown for 2030-03-09, 2030-03-10: no complete record from {source}"
    assert [states(rows, day)[2] for day in (DAY, DAY + timedelta(days=1))] == ["partial"] * 2


def test_a_run_from_a_later_day_does_not_hide_a_missed_one(connection, settings):
    steady(connection, "trace")
    steady(connection, "router", end=END)
    run(connection, settings)
    steady(connection, "router", start=END + timedelta(days=1))
    rows, error = run(connection, settings, now=NOW + timedelta(days=2), since=DAY + timedelta(days=2))
    assert states(rows, DAY + timedelta(days=1))[0] == "partial"
    assert "2030-03-10" in error


def test_a_day_that_has_not_closed_cannot_be_asked_for(connection, settings):
    history(connection)
    assert run(connection, settings, since=DAY + timedelta(days=1)) == (
        {}, "the requested day has not closed; nothing was measured")


@pytest.mark.parametrize(("after", "held"), [(timedelta(0), True), (timedelta(seconds=1), False)])
def test_a_day_is_held_until_retention_reaches_the_24_hours_before_it(connection, settings, after, held):
    history(connection)
    _, error = run(connection, changed(settings, retention_days=10), since=DAY, now=START + timedelta(days=9) + after)
    assert error == (None if held else "--since is before what the sources must still hold; nothing was written")


def test_a_missed_day_that_a_source_may_have_dropped_is_partial(connection, settings):
    steady(connection, "router", end=NOW + timedelta(days=40))
    steady(connection, "trace", end=NOW + timedelta(days=40))
    run(connection, settings)
    rows, error = run(connection, changed(settings, retention_days=10), now=NOW + timedelta(days=30))
    missed = [day for day in {key[0] for key in rows} if states(rows, date.fromisoformat(day))[2] == "partial"]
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
    history(connection)
    router(connection, "seam", at=END - timedelta(minutes=30))
    stored, _ = run(connection, settings)
    later = NOW + timedelta(days=2)
    rows, error = run(connection, changed(settings, **change), now=later, since=since)
    assert (rows, error) == ({}, "the table holds days with another start or time zone; nothing was written")
    assert day_rows(run(connection, settings, now=later)[0]) == day_rows(stored)
    assert run(connection, changed(settings, table="usage.other_day", **change), now=later)[1] is None


@pytest.mark.parametrize("dies_at", ["the lock", "the schema commit", "the table commit", "the export"])
def test_a_run_that_dies_at_any_step_is_repaired_by_the_next(connection, settings, dies_at):
    history(connection)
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
    assert (error, states(first)) == (None, ["complete"] * 3)
    again, error = run(connection, settings)
    assert (error, day_rows(again)) == (None, day_rows(first))


@pytest.mark.parametrize("stops", [RuntimeError, SystemExit])  # A step that fails, and a run that is killed there.
@pytest.mark.parametrize("dies_at", ["the start", "the lock", "the schema commit", "the table commit", "the export",
                                     "the check record", None])
@pytest.mark.parametrize("next_run", [1, 6])
def test_the_check_says_what_the_table_says_whichever_run_died(
        connection, monkeypatch, tmp_path, dies_at, stops, next_run):
    """No run is needed to pass an outage on: each one reads it from the table, or computes the day it missed."""
    import psycopg2
    history(connection)
    connection.cursor().execute('DELETE FROM "LiteLLM_SpendLogs" WHERE "startTime" BETWEEN %s AND %s',
                                (START.replace(tzinfo=None), START.replace(tzinfo=None) + timedelta(hours=16)))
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
            self.real = psycopg2.connect(os.environ["KREPIS_TEST_DSN"])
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
            assert cli.main(["daily", "--config", str(path)]) == 2
    dying = None
    stored = dies_at in ("the export", "the check record", None)
    records.clear()
    for day in range(next_run, 9):
        code = cli.main(["daily", "--config", str(path)])
        failing = day < 3 or (day == next_run and not stored)
        assert (code, records.pop()) == (2 if failing else 0, (failing, True))


def test_calls_that_arrive_late_heal_a_partial_day_and_its_check(connection, settings):
    steady(connection, "trace")
    steady(connection, "router", end=START)
    steady(connection, "router", start=END - timedelta(hours=1))
    for _ in range(2):
        assert "2030-03-09: no complete record from router" in run(connection, settings)[1]
    steady(connection, "router", start=START + timedelta(minutes=1), end=END)
    assert run(connection, settings)[1] is None


def test_a_long_backfill_is_summarised_as_a_range(connection, settings):
    history(connection)
    error = run(connection, settings, since=DAY - timedelta(days=400))[1]
    assert "2029-02-02 to 2030-03-04 (396 days)" in error
    assert len(error) < 200


@pytest.mark.parametrize(("status", "failed", "unknown"), [
    ("completed", 0, 0), ("settled", 0, 0), ("overrun", 0, 0), ("error", 1, 0), ("new-status", 0, 1)])
def test_an_answered_call_is_not_counted_as_unknown(connection, settings, status, failed, unknown):
    history(connection)
    trace(connection, "a", status=status)
    row = run(connection, settings)[0][str(DAY), "trace", "drafts", "model-b"]
    assert (row["calls_failed"], row["calls_unknown"]) == (failed, unknown)


def test_the_summary_names_the_days_written(connection, settings):
    history(connection)
    summary = daily.run(connection, settings.daily, lambda _: None, now=NOW)
    assert summary.startswith("wrote 2030-03-07, 2030-03-08, 2030-03-09; ")


def test_a_failed_call_traced_by_krepis_has_unknown_usage(connection, settings):
    record, _ = build_trace_record(
        LLMResult(text="", model="m", provider="openai", usage=LLMUsage(), raw_request={}), callsite_id="draft.x",
        context=TraceContext(trace_id="a" * 32), span_id="b" * 16, started_at=MIDDAY, ended_at=MIDDAY, duration_ms=1.0,
        request_model="m", error=RuntimeError("x"), capture="hash_only", capture_reason="test", library_version="0")
    usage = record["gen_ai"]
    history(connection)
    connection.cursor().execute(
        "INSERT INTO usage.traces VALUES ('c',%s,%s,%s,1,'draft.x','m',NULL,'failed',%s,%s,%s,%s,'r',%s)",
        (record["trace_id"], record["span_id"], MIDDAY, usage["usage.input_tokens"], usage["usage.output_tokens"],
         usage["usage.cache_read.input_tokens"], 0, json.dumps(record, default=str)))
    row = run(connection, settings)[0][str(DAY), "trace", "drafts", "m"]
    assert (row["calls_failed"], row["input_tokens"], row["output_tokens"], row["cached_tokens"], row["spend_usd"]) == (
        1, None, None, None, None)


def test_a_call_site_named_all_is_not_a_total(connection, settings):
    history(connection)
    router(connection, "a", tags=["callsite:ALL"], model="ALL")
    rows, error = run(connection, settings)
    assert (error, rows[str(DAY), "router", "unattributed", "ALL"]["calls"]) == (None, 1)


def test_a_router_call_without_a_call_site_is_named_by_its_key(connection, settings):
    history(connection)
    router(connection, "alias-only", user_api_key_alias="draft-worker")  # "draft" makes it a draft.
    router(connection, "plain", user_api_key_alias="batch")
    router(connection, "tagged", tags=["callsite:review"], user_api_key_alias="batch")
    router(connection, "empty-site", caller={"callsite_id": ""}, user_api_key_alias="batch")
    router(connection, "total", user_api_key_alias="ALL")
    rows, error = run(connection, settings)
    day = str(DAY)
    assert error is None
    assert {category: rows[day, "router", category, "model-a"]["calls"]
            for category in ("drafts", "batch", "reviews", "unattributed")} == {
        "drafts": 1, "batch": 2, "reviews": 1, "unattributed": 1}


def test_a_console_login_that_reads_only_its_schema_sees_each_apps_calls(connection, settings):
    """A call site shared by two apps is split by their keys; without a key the configured category names the app."""
    history(connection)
    router(connection, "a", tags=["callsite:review.pr"], user_api_key_alias="app-a", spend=1)
    router(connection, "b", tags=["callsite:review.pr"], user_api_key_alias="app-b", spend=2, status="failure")
    router(connection, "c", tags=["callsite:review.pr"], spend=4)
    router(connection, "d", tags=["callsite:other"], user_api_key_alias="ALL", spend=8)
    trace(connection, "e", cost=16)
    cursor = connection.cursor()
    cursor.execute("DROP ROLE IF EXISTS usage_console_read; CREATE ROLE usage_console_read; CREATE SCHEMA console;"
                   "GRANT USAGE ON SCHEMA console TO usage_console_read;"
                   "ALTER DEFAULT PRIVILEGES IN SCHEMA console GRANT SELECT ON TABLES TO usage_console_read")
    connection.commit()
    for _ in range(2):  # A second run replaces the view and keeps the grant.
        assert run(connection, settings)[1] is None
    connection.commit()
    cursor.execute("SET ROLE usage_console_read")
    cursor.execute("SELECT app, category, calls, calls_failed, spend_usd FROM console.calls_day "
                   "WHERE day = %s AND category NOT IN ('ALL', 'beat') ORDER BY spend_usd", (DAY,))
    seen = cursor.fetchall()
    with pytest.raises(Exception, match="permission denied"):
        cursor.execute("SELECT 1 FROM usage.calls_day")
    connection.rollback()
    cursor.execute("RESET ROLE; DROP OWNED BY usage_console_read; DROP ROLE usage_console_read")
    connection.commit()
    assert seen == [("app-a", "reviews", 1, 0, 1), ("app-b", "reviews", 1, 1, 2), ("reviews", "reviews", 1, 0, 4),
                    ("unknown", "other", 1, 0, 8), ("drafts", "drafts", 1, 0, 16)]


def test_a_table_stored_before_apps_keeps_its_days_and_gains_them(connection, settings):
    history(connection)
    router(connection, "a", user_api_key_alias="batch")
    stored, _ = run(connection, settings)
    connection.cursor().execute("DROP SCHEMA console CASCADE; ALTER TABLE usage.calls_day DROP app, "
                                "ADD PRIMARY KEY (day, source, category, model)")
    connection.commit()
    rows, error = run(connection, settings, now=NOW + timedelta(days=1))
    recomputed, kept = str(DAY), str(DAY - timedelta(days=2))
    assert (error, day_rows(rows)) == (None, day_rows(stored))
    assert rows[recomputed, "router", "batch", "model-a"]["app"] == "batch"
    apps = {key[1:3]: row["app"] for key, row in rows.items() if key[0] == kept}
    assert apps == {("ALL", "ALL"): "ALL", ("router", "ALL"): "ALL", ("trace", "ALL"): "ALL",
                    ("router", "beat"): "unknown", ("trace", "beat"): "unknown"}


def test_a_view_in_place_of_a_table_is_refused(settings):
    with pytest.raises(ValueError, match="console_schema must not be the schema of the tables"):
        DailySettings.model_validate({**settings.daily.model_dump(), "console_schema": "usage"})


def test_days_skipped_by_a_manual_run_are_still_filled(connection, settings):
    history(connection)
    run(connection, settings)
    later = NOW + timedelta(days=10)
    run(connection, settings, now=later, since=DAY + timedelta(days=10))
    rows, _ = run(connection, settings, now=later)
    assert {date.fromisoformat(day) for day, *_ in rows} == {DAY + timedelta(days=n) for n in range(-2, 11)}


def test_empty_and_literal_unknown_models_share_a_row(connection, settings):
    history(connection)
    for name, model in {"a": "", "b": "unknown"}.items():
        router(connection, name, model=model)
    assert run(connection, settings)[0][str(DAY), "router", "unattributed", "unknown"]["calls"] == 2


def test_a_codex_session_is_not_counted_again_for_each_call_it_makes_through_the_router(connection, settings):
    history(connection)
    trace(connection, "session")
    for number in range(3):
        router(connection, f"turn-{number}", model="gpt-6-astra", tokens=0, out=0, spend=0, provider="chatgpt")
    rows, error = run(connection, settings)
    assert (calls(rows), total(rows)["calls_unpriced"], error) == (1, 0, None)


def test_incomplete_trace_usage_is_unknown_not_zero(connection, settings):
    history(connection)
    trace(connection, "a", usage={"usage_unknown": True}, cost=None)
    row = run(connection, settings)[0][str(DAY), "trace", "drafts", "model-b"]
    assert (row["calls"], row["input_tokens"], row["output_tokens"], row["cached_tokens"]) == (1, None, None, None)


def test_the_newest_day_closes_at_its_own_end_when_clocks_go_back(connection, settings):
    history(connection)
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
    import psycopg2

    def connect(*_args, **_kwargs):
        return psycopg2.connect(os.environ["KREPIS_TEST_DSN"], options="-c lock_timeout=100ms")

    history(connection)
    router(connection, "a")
    trace(connection, "a")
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
    ("daily", CONFIG.replace("usage.traces", "usage.traces; DROP TABLE x")),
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
