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
from krepis.llm_trace import TraceContext, build_trace_record
from krepis.llm_usage import __main__ as cli
from krepis.llm_usage import daily, provider_spend
from krepis.llm_usage.settings import Settings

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
    categories: {reviews: "^review", drafts: "draft"}
    export: {bucket: example-bucket, key: usage.json}
  provider_spend: {key_parameter: example-key, reading: {bucket: example-bucket, key: billed.json}}
"""


@pytest.fixture
def settings(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(CONFIG)
    return Settings.load(path)


@pytest.fixture
def connection():
    dsn = os.environ.get("KREPIS_TEST_DSN")
    if not dsn:
        if os.environ.get("CI"):
            pytest.fail("KREPIS_TEST_DSN is unset in CI")
        pytest.skip("set KREPIS_TEST_DSN to a scratch PostgreSQL database")
    psycopg2 = pytest.importorskip("psycopg2")
    with closing(psycopg2.connect(dsn)) as conn:
        conn.cursor().execute("""
            DROP SCHEMA IF EXISTS usage CASCADE; DROP TABLE IF EXISTS "LiteLLM_SpendLogs"; CREATE SCHEMA usage;
            SET timezone = 'Asia/Tokyo';
            CREATE TABLE "LiteLLM_SpendLogs" (request_id text, model text, "startTime" timestamp, "endTime" timestamp,
                status text, prompt_tokens int, completion_tokens int, spend double precision, metadata jsonb,
                request_tags jsonb, cache_hit text);
            CREATE TABLE usage.traces (call_id text, trace_id text, span_id text, started_at timestamptz,
                duration_ms double precision, callsite text, request_model text, response_model text, status text,
                tokens_in bigint, tokens_out bigint, tokens_cached bigint, cost_usd_estimate double precision,
                run_id text, record jsonb)""")
        yield conn


START, END = datetime(2030, 3, 10, 0, tzinfo=timezone.utc), datetime(2030, 3, 10, 23, tzinfo=timezone.utc)
MIDDAY = START + timedelta(hours=5)


def router(conn, request_id, *, at=MIDDAY, status="success", tokens=100, out=10, spend=0.5, caller=None, tags=(),
           cache_hit="", model="model-a", **metadata):
    at = at.replace(tzinfo=None)
    conn.cursor().execute('INSERT INTO "LiteLLM_SpendLogs" VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)', (
        request_id, model, at, at + timedelta(seconds=2), status, tokens, out, spend,
        json.dumps({"spend_logs_metadata": caller, **metadata}), json.dumps(list(tags)), cache_hit))


def trace(conn, span, *, status="success", cost=0.25, edge=None, at=MIDDAY, usage=None, tokens=40):
    conn.cursor().execute("INSERT INTO usage.traces VALUES (%s,'t',%s,%s,1000,'draft.write','model-b',%s,%s,%s,4,10,%s,"
                          "'run-1',%s)", (span, span, at, "model-b" if status == "success" else None, status, tokens, cost,
                                          json.dumps({"krepis": {"route": {"edge_request_id": edge}, "usage": usage}})))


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


def run(conn, settings, *, now=NOW, recorded=True, **kwargs):
    """The exported rows by day, source, category and model, and the error, which a check record named if `recorded`."""
    published, error = [], None
    try:
        daily.run(conn, settings.daily, published.append, now=now, **kwargs)
    except daily.Unmeasured as exc:
        error = str(exc)
        if recorded:
            exc.confirm()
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
    trace(connection, "same-span")
    trace(connection, "same-edge", edge="a")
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


@pytest.mark.parametrize("identity", [{"edge": "straddle"}, {}])
@pytest.mark.parametrize(("traced", "routed"), [(-1, 0), (0, -1)])
def test_a_call_traced_and_routed_on_two_sides_of_a_boundary_is_counted_once(
        connection, settings, identity, traced, routed):
    history(connection)
    for name, boundary in {"start": START, "end": END}.items():
        span = {"trace_id": "t", "span_id": name} if not identity else None
        router(connection, f"straddle-{name}", at=boundary + timedelta(seconds=routed), caller=span)
        trace(connection, name, at=boundary + timedelta(seconds=traced),
              edge=f"straddle-{name}" if identity else None)
    rows, _ = run(connection, settings, now=NOW + timedelta(days=1))
    # Each call is on its router row's day.
    expected = {DAY: 1, DAY + timedelta(days=1): 1} if routed == 0 else {DAY - timedelta(days=1): 1, DAY: 1}
    assert {day: calls(rows, day) for day in map(date.fromisoformat, {key[0] for key in rows}) if calls(rows, day)} == expected
    assert not [key for key in rows if key[1] == "trace" and key[2] == "drafts"]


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
    rows, error = run(connection, settings, now=NOW + timedelta(days=2))
    assert error == "usage unknown for 2030-03-10: no complete record from trace"
    assert states(rows) == ["complete", "partial", "partial"]
    assert run(connection, settings, now=NOW + timedelta(days=2))[1] is None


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
    return {key: {**row, "written_at": None, "kept_at": None} for key, row in rows.items() if key[0] == str(day)}


@pytest.mark.parametrize("purged", ['"LiteLLM_SpendLogs"', "usage.traces"])
def test_a_day_is_kept_whole_when_either_source_holds_fewer_calls(connection, settings, purged):
    """A traced call is known to be routed only while both rows exist, so rewriting one source counts it twice."""
    history(connection)
    for n in range(5):
        router(connection, f"both-{n}", at=MIDDAY + timedelta(minutes=n))
        trace(connection, f"both-{n}", at=MIDDAY + timedelta(minutes=n), edge=f"both-{n}")
    stored, _ = run(connection, settings)
    assert calls(stored) == 5
    column = '"startTime"' if purged.startswith('"') else "started_at"
    connection.cursor().execute(f"DELETE FROM {purged} WHERE {column} < %s", (MIDDAY + timedelta(hours=1),))
    trace(connection, "late")
    router(connection, "late", at=MIDDAY + timedelta(hours=2))
    rows, error = run(connection, settings)
    assert day_rows(rows) == day_rows(stored)
    assert "stored days kept, a source now holds less of them: " in error and "2030-03-09" in error


@pytest.mark.parametrize("identity", [{"edge": "straddle"}, {}])
@pytest.mark.parametrize("beats", [True, False])
def test_a_purged_router_row_from_the_day_before_does_not_count_its_trace_again(connection, settings, identity, beats):
    """On a complete and on a partial stored day, whose own calls are all still there."""
    if beats:
        history(connection)
    router(connection, "first", at=START)
    router(connection, "straddle", at=START - timedelta(seconds=1), caller={"trace_id": "t", "span_id": "straddle"})
    trace(connection, "straddle", at=START + timedelta(seconds=1), **identity)
    stored, _ = run(connection, settings)
    assert (calls(stored), states(stored)[0]) == (1, "complete" if beats else "partial")
    connection.cursor().execute('DELETE FROM "LiteLLM_SpendLogs" WHERE "startTime" < %s', (START.replace(tzinfo=None),))
    rows, error = run(connection, settings, since=DAY)
    assert day_rows(rows) == day_rows(stored)
    assert "stored days kept" in error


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
@pytest.mark.parametrize(("dies_at", "next_run", "times_named"), [
    ("the lock", 1, 1), ("the schema commit", 1, 1), ("the table commit", 1, 1), ("the export", 1, 1),
    ("the check record", 1, 1), ("the mark", 1, 2), (None, 1, 1), ("the start", 1, 1), ("the start", 6, 1)])
def test_a_partial_day_is_named_by_a_later_run_when_its_own_died_or_was_missed(
        connection, monkeypatch, tmp_path, dies_at, next_run, times_named, stops):
    import psycopg2
    history(connection)
    connection.cursor().execute('DELETE FROM "LiteLLM_SpendLogs" WHERE "startTime" BETWEEN %s AND %s',
                                (START.replace(tzinfo=None), START.replace(tzinfo=None) + timedelta(hours=16)))
    for hour in (1, 16):
        router(connection, f"edge-{hour}", at=START + timedelta(hours=hour))
    connection.commit()
    path = tmp_path / "config.yaml"
    path.write_text(CONFIG)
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
            step(["the lock", "the schema commit", "the table commit", "the mark"][len(commits) - 1])
            self.real.commit()

    def report(_id, _label, error, *_):
        try:
            step("the check record")
        except RuntimeError:
            return False
        records.append(error or "")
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
    codes = []
    for day in range(next_run, next_run + 3):
        codes.append(cli.main(["daily", "--config", str(path)]))
    named = [str(DAY) in record for record in records]
    assert named.count(True) == times_named
    assert (codes[1:], named[-2:]) == ([0, 0], [False, False])
    assert not any("2030-03-10" in record for record in records)


def test_a_day_that_was_complete_in_between_is_named_again(connection, settings):
    steady(connection, "trace")
    steady(connection, "router", end=START)
    steady(connection, "router", start=END - timedelta(hours=1))
    for _ in range(2):  # The newest day never passes while it is partial.
        assert "2030-03-09: no complete record from router" in run(connection, settings)[1]
    steady(connection, "router", start=START + timedelta(minutes=1), end=END)
    assert (run(connection, settings, since=DAY)[1], run(connection, settings, now=NOW + timedelta(days=1))[1]) == (None, None)
    strict = settings.model_copy(update={"daily": settings.daily.model_copy(update={"max_gap_hours": 5})})
    assert "2030-03-09" in run(connection, strict, now=NOW + timedelta(days=1))[1]


def test_a_kept_day_is_named_until_a_check_record_was_published(connection, settings):
    history(connection)
    run(connection, settings)
    connection.cursor().execute('DELETE FROM "LiteLLM_SpendLogs" WHERE "startTime" < %s', (MIDDAY.replace(tzinfo=None),))
    kept = "stored days kept, a source now holds less of them: 2030-03-09"
    assert run(connection, settings, since=DAY, recorded=False)[1] == kept
    later = NOW + timedelta(days=9)
    assert [run(connection, settings, now=later)[1] for _ in range(2)] == [kept, None]


def test_late_calls_do_not_hide_as_many_purged_ones(connection, settings):
    steady(connection, "trace")
    for hour in (1, 2, 18):
        router(connection, f"at-{hour}", at=START + timedelta(hours=hour))
    stored, _ = run(connection, settings)
    connection.cursor().execute("""DELETE FROM "LiteLLM_SpendLogs" WHERE request_id = 'at-1'""")
    router(connection, "late", tokens=1)
    rows, error = run(connection, settings, since=DAY)
    assert day_rows(rows) == day_rows(stored)
    assert "stored days kept" in error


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


@pytest.mark.parametrize(("status", "why"), [(401, "the key was refused"), (403, "the key may lack billing:read")])
def test_a_refused_billing_key_is_not_reported_as_a_missing_scope(status, why):
    with pytest.raises(daily.Unmeasured, match=f"HTTP {status}; {why}"):
        provider_spend.run("key", lambda _: None, now=NOW, get=lambda *_: Reply({}, status))


def test_a_purge_of_the_day_before_does_not_turn_a_complete_day_partial(connection, settings):
    history(connection)
    router(connection, "first", at=START + timedelta(minutes=1))
    stored, _ = run(connection, settings)
    connection.cursor().execute('DELETE FROM "LiteLLM_SpendLogs" WHERE "startTime" < %s', (START.replace(tzinfo=None),))
    rows, _ = run(connection, settings, since=DAY)
    assert states(rows) == ["complete", "complete", "complete"]
    assert day_rows(rows) == day_rows(stored)


def starting_at(settings, hour):
    return settings.model_copy(update={"daily": settings.daily.model_copy(update={"day_start_hour": hour})})


@pytest.mark.parametrize("traces", [True, False])
def test_a_changed_day_start_rewrites_the_stored_days(connection, settings, traces):
    """Also when one source has never been used: it has no history to protect."""
    steady(connection, "router")
    if traces:
        steady(connection, "trace")
    for n in range(5):
        router(connection, f"evening-{n}", at=END - timedelta(minutes=10 + n))
    assert calls(run(connection, settings)[0]) == 5
    rows, error = run(connection, starting_at(settings, 18))
    assert (error is None, calls(rows)) == (traces, 0)
    assert datetime.fromisoformat(total(rows)["day_end"]) == END - timedelta(hours=1)


@pytest.mark.parametrize("hour", [19, 18])
@pytest.mark.parametrize("cut", [True, False])
@pytest.mark.parametrize("stored_calls", ["more", "same", "fewer"])
@pytest.mark.parametrize("stored_state", ["complete", "partial"])
def test_a_stored_day_is_rewritten_only_when_its_source_can_still_hold_all_of_it(
        connection, settings, hour, cut, stored_calls, stored_state):
    history(connection)
    for n in range(3):
        router(connection, f"kept-{n}", at=START + timedelta(hours=10))
    run(connection, settings)
    cursor = connection.cursor()
    if cut:
        cursor.execute('DELETE FROM "LiteLLM_SpendLogs" WHERE "startTime" < %s', (START.replace(tzinfo=None) + timedelta(hours=6),))
    start, end = (at.replace(tzinfo=None) - timedelta(hours=19 - hour) for at in (START, END))
    cursor.execute("""UPDATE usage.calls_day SET state = %s, calls_seen = %s + (
                          SELECT count(*) FROM "LiteLLM_SpendLogs" WHERE "startTime" >= %s AND "startTime" < %s)
                      WHERE day = %s AND source = 'router' AND category = 'ALL'""",
                   (stored_state, {"more": 1, "same": 0, "fewer": -1}[stored_calls], start, end, DAY))
    cursor.execute("UPDATE usage.calls_day SET runs = 99 WHERE day = %s AND source = 'ALL'", (DAY,))
    rows, error = run(connection, starting_at(settings, hour), since=DAY)
    kept = cut or (hour == 19 and stored_calls == "more")
    assert (total(rows)["runs"] == 99, "stored days kept" in (error or "")) == (kept, kept)


@pytest.mark.parametrize("both", [True, False])
@pytest.mark.parametrize(("hour", "purged_to"), [(18, END + timedelta(hours=1)), (20, START + timedelta(minutes=30))])
def test_a_purge_and_a_changed_day_start_do_not_erase_the_stored_day(connection, settings, both, hour, purged_to):
    """The second purge ends between the old and the new start of the day."""
    history(connection)
    for minutes in (10, 45):
        router(connection, f"early-{minutes}", at=START + timedelta(minutes=minutes))
        if both:
            trace(connection, f"early-{minutes}", at=START + timedelta(minutes=minutes), edge=f"early-{minutes}")
    stored, _ = run(connection, settings)
    assert calls(stored) == 2
    connection.cursor().execute('DELETE FROM "LiteLLM_SpendLogs" WHERE "startTime" < %s', (purged_to.replace(tzinfo=None),))
    rows, error = run(connection, starting_at(settings, hour), since=DAY)
    assert day_rows(rows) == day_rows(stored)
    assert "stored days kept, a source now holds less of them: 2030-03-09" in error


@pytest.mark.parametrize("router_up", [True, False])
def test_a_rerun_after_the_sources_were_emptied_reports_that_nothing_was_written(connection, settings, router_up):
    steady(connection, "trace")
    steady(connection, "router", end=START + timedelta(days=16) if router_up else MIDDAY)
    stored, _ = run(connection, settings)
    connection.cursor().execute('DELETE FROM "LiteLLM_SpendLogs"; DELETE FROM usage.traces')
    connection.commit()
    for _ in range(2):  # the second one comes after a check record has named the day
        rows, error = run(connection, settings, since=DAY)
        assert "stored days kept, a source now holds less of them: 2030-03-09" in error
        assert day_rows(rows) == day_rows(stored)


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


def test_incomplete_trace_usage_is_unknown_not_zero(connection, settings):
    history(connection)
    trace(connection, "a", usage={"usage_unknown": True}, cost=None)
    row = run(connection, settings)[0][str(DAY), "trace", "drafts", "model-b"]
    assert (row["calls"], row["input_tokens"], row["output_tokens"], row["cached_tokens"]) == (1, None, None, None)


def test_the_newest_day_closes_at_its_own_end_when_clocks_go_back(connection, settings):
    history(connection)
    autumn = settings.model_copy(update={"daily": settings.daily.model_copy(update={"day_start_hour": 1})})
    # New York repeats 01:00 to 02:00 on 2030-11-03, so a day edge at 01:00 is ambiguous.
    for minutes in range(0, 121, 15):
        now = datetime(2030, 11, 3, 5, tzinfo=timezone.utc) + timedelta(minutes=minutes)
        rows, _ = run(connection, autumn, now=now)
        assert max(datetime.fromisoformat(row["day_end"]) for row in rows.values()) <= now


def test_a_pattern_postgresql_refuses_fails_the_run(connection, settings):
    history(connection)
    router(connection, "a", tags=["callsite:x"])
    broken = settings.daily.model_copy(update={"categories": {"bad": "("}})
    with pytest.raises(Exception) as caught:
        daily.run(connection, broken, lambda _: None, now=NOW)
    assert re.fullmatch(r"InvalidRegularExpression at daily\.py:\d+, SQLSTATE 2201B", cli.failure(caught.value))


def test_a_rejected_billing_body_is_not_kept_on_the_error():
    class Malformed(Reply):
        def json(self):
            return json.loads("hidden-value")
    for reply in (Malformed(None), Reply({"months": "hidden-value"})):
        with pytest.raises(daily.Unmeasured) as caught:
            provider_spend.run("key", lambda _: None, now=NOW, get=lambda *_, reply=reply: reply)
        assert (caught.value.__context__, caught.value.__cause__) == (None, None)


def test_overlapping_runs_cannot_publish_out_of_order(connection, settings, monkeypatch, tmp_path, capsys):
    """The first run holds the lock through its check record; a second run stops before it reads or writes."""
    import psycopg2

    def connect(*_args, **_kwargs):
        return psycopg2.connect(os.environ["KREPIS_TEST_DSN"], options="-c lock_timeout=100ms")

    history(connection)
    router(connection, "a")
    trace(connection, "a")
    connection.commit()
    path = tmp_path / "config.yaml"
    path.write_text(CONFIG)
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


class Reply:
    def __init__(self, body: object, status_code: int = 200) -> None:
        self.body, self.status_code = body, status_code

    def json(self) -> object:
        return self.body


BILLED = {"months": [{"period": "2030.02", "total_cost": 900}, {"period": "2030.03", "total_cost": 125}]}


def cli_run(monkeypatch, tmp_path, command, config=CONFIG, *, reply=None, stored=True):
    """The exit status, the published objects and the check status."""
    path = tmp_path / "config.yaml"
    path.write_text(config)
    published, checks = [], []
    monkeypatch.setattr(cli, "publisher", lambda *_: published.append)
    monkeypatch.setattr(cli, "ssm_secret", lambda *_, **__: "example-key")
    monkeypatch.setattr(provider_spend.run, "__kwdefaults__", {"get": lambda *_: reply})
    monkeypatch.setattr(cli, "report", lambda _id, _label, error, *_: checks.append(error) or stored)
    try:
        code = cli.main([command, "--config", str(path)])
    except SystemExit as exit_:
        code = exit_.code
    return code, published, checks


def test_the_billed_total_is_published_for_the_current_month_only(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "datetime", type("Clock", (), {"now": staticmethod(lambda _zone: NOW)}))
    code, published, checks = cli_run(monkeypatch, tmp_path, "provider-spend", reply=Reply(BILLED))
    assert (code, checks) == (0, [None])
    assert json.loads(published[0]) == {"period": "2030.03", "total_cents": 125, "fetched_at": NOW.isoformat()}


@pytest.mark.parametrize(("command", "config", "reply"), [
    ("provider-spend", CONFIG, Reply({}, 401)),
    ("provider-spend", CONFIG, Reply({}, 500)),
    ("provider-spend", CONFIG, Reply([])),
    ("provider-spend", CONFIG, Reply({"months": [{"period": "2030.02", "total_cost": 900}]})),
    ("provider-spend", CONFIG, Reply({"months": None})),
    ("daily", CONFIG, None),  # The database is unreachable.
    ("daily", "", None),
    ("daily", "llm_usage: {region: region-1}", None),
    ("daily", CONFIG.replace("daily:", "hidden-value:"), None),
    ("daily", CONFIG.replace("New_York", "hidden-value"), None),
    ("check-config", CONFIG.replace('reviews: "^review"', "hidden-value: []"), None),
    ("daily", CONFIG.replace("usage.traces", "usage.traces; DROP TABLE x"), None),
    ("daily", CONFIG.replace("region-1", "[hidden-value"), None),
    ("check-config", "other: {}", None),
    ("check-config", CONFIG.replace("day_start_hour: 19", "check_id: a/hidden-value"), None),
    ("check-config", CONFIG.replace("reviews:", "ALL:"), None),
    ("check-config", CONFIG.replace("recompute_days: 3", "max_gap_hours: 23"), None),
])
def test_input_that_was_not_examined_never_exits_zero(monkeypatch, tmp_path, capsys, command, config, reply):
    def unreachable(*_args, **_kwargs):
        raise RuntimeError("could not connect")
    monkeypatch.setattr(cli, "connect_store", unreachable)
    code, published, checks = cli_run(monkeypatch, tmp_path, command, config, reply=reply)
    assert (code, published) == (2, [])
    assert all(checks)
    assert "hidden-value" not in "".join(capsys.readouterr())


def test_since_is_refused_for_provider_spend(tmp_path):
    with pytest.raises(SystemExit) as stopped:
        cli.main(["provider-spend", "--config", str(tmp_path / "config.yaml"), "--since", "2030-03-01"])
    assert stopped.value.code == 2


def test_a_lost_check_record_fails_the_run(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "datetime", type("Clock", (), {"now": staticmethod(lambda _zone: NOW)}))
    assert cli_run(monkeypatch, tmp_path, "provider-spend", reply=Reply(BILLED), stored=False)[0] == 2
    assert cli_run(monkeypatch, tmp_path, "check-config")[0] == 0


@pytest.mark.parametrize("command", ["daily", "provider-spend"])
@pytest.mark.parametrize("emitter", ["present", "broken"])
def test_a_credential_never_reaches_output_logs_or_the_check(monkeypatch, tmp_path, capsys, caplog, command, emitter):
    """Through the real HTTP adapter and the real connect wrapper, with values both of them quote in errors."""
    checks: list[object] = []

    def emit_result(**fields):
        checks.append(fields)
        if emitter == "broken":
            raise ValueError("hidden-value")
        return "stored"

    path = tmp_path / "config.yaml"
    path.write_text(CONFIG)
    monkeypatch.setitem(sys.modules, "nousergon_lib", types.ModuleType("nousergon_lib"))
    monkeypatch.setitem(sys.modules, "nousergon_lib.fleet_check_result", types.SimpleNamespace(emit_result=emit_result))
    monkeypatch.setattr(cli, "ssm_secret", lambda *_, **__: "hidden\n-value hidden-value")
    monkeypatch.setattr(metrics, "ssm_secret", lambda *_, **__: "hidden-value")
    monkeypatch.setattr(cli, "publisher", lambda *_: None)
    assert cli.main([command, "--config", str(path)]) == 2
    captured = capsys.readouterr()
    assert checks[0]["status"] == "error"
    assert checks[0]["summary"].startswith(f"{command} failed: ")
    assert ("check record not published" in captured.err) == (emitter == "broken")
    assert "hidden" not in "".join([*map(str, checks), *captured, caplog.text])


@pytest.mark.parametrize(("command", "calls"), [("provider-spend", ["POST", "PUT"]), ("daily", ["POST", "PUT", "PUT"])])
def test_a_refusing_store_is_named_by_step_and_never_quoted(connection, tmp_path, command, calls):
    """The real command and boto3. The provider key, the daily export and both check records are refused."""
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
    path = tmp_path / "config.yaml"
    path.write_text(CONFIG)
    with HTTPServer(("127.0.0.1", 0), Refusing) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        done = subprocess.run(
            [sys.executable, "-m", "krepis.llm_usage", command, "--config", str(path)],
            check=False, capture_output=True, text=True, timeout=60, env={
                "PATH": os.environ["PATH"], "PYTHONPATH": os.pathsep.join([str(tmp_path), str(Path(cli.__file__).parents[2])]),
                "AWS_ENDPOINT_URL": f"http://127.0.0.1:{server.server_port}", "AWS_DEFAULT_REGION": "us-east-1",
                "AWS_ACCESS_KEY_ID": "example", "AWS_SECRET_ACCESS_KEY": "example", "NO_PROXY": "127.0.0.1"})
        server.shutdown()
    assert (done.returncode, seen) == (2, calls)
    assert "hidden-value" not in done.stdout + done.stderr
    assert '"at": "nousergon_lib.fleet_check_result:' in done.stderr
    step = "__main__" if command == "daily" else "secret_files"
    line = rf"^{command} failed: \w+ at {step}\.py:\d+(, HTTP 403)?; check record not published$"
    assert re.search(line, done.stderr, re.MULTILINE)
