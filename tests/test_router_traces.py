"""The daily comparison of the router's calls with the traces that are stored for them."""
from __future__ import annotations

import json
import os
from contextlib import closing
from datetime import date, datetime, timedelta, timezone

import pytest
from botocore.exceptions import ClientError

from krepis.router_calls import traces

TODAY = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
DAY = TODAY - timedelta(days=1)
ISSUE = "https://example.com/issues/1"
SECTION = {"region": "region-1", "source_dsn_parameter": "example-router", "dsn_parameter": "example-store", "table": "calls.call"}
TRACES = {"bucket": "example-traces", "apps": {"reviewer": ["traces/reviewer", "traces/old"]}, "untraced": {"chat": ISSUE},
          "ignored": ["probe"]}


class Store:
    """The bucket of the traces and the copy's check record."""

    def __init__(self):
        self.keys, self.denied = {}, False
        self.record = {"status": "ok", "ran_at": (TODAY + timedelta(minutes=11)).isoformat()}

    def put(self, trace_id, stored_at, prefix="traces/reviewer", size=5):
        self.keys[f"{prefix}/date={stored_at.date()}/{trace_id}.jsonl.gz"] = (stored_at, size)

    def get_object(self, *, Bucket, Key):
        import io
        assert Key == "ops/checks/router_calls/latest.json"
        return {"Body": io.BytesIO(json.dumps(self.record).encode())}

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        return self

    def paginate(self, *, Bucket, Prefix):
        assert Bucket == "example-traces"
        if self.denied:
            raise ClientError({"Error": {"Code": "AccessDenied", "Message": "PRIVATE"}}, "ListObjectsV2")
        for key, (at, size) in self.keys.items():  # One key on each page.
            yield {"Contents": [{"Key": key, "LastModified": at.replace(microsecond=0), "Size": size}]} if key.startswith(Prefix) else {}


@pytest.fixture
def store(monkeypatch):
    store = Store()
    monkeypatch.setattr("boto3.client", lambda service, region_name: store)
    return store


@pytest.fixture
def database(monkeypatch):
    dsn = os.environ.get("KREPIS_TEST_DSN")
    if not dsn:
        if os.environ.get("CI"):
            pytest.fail("KREPIS_TEST_DSN is unset in CI")
        pytest.skip("set KREPIS_TEST_DSN to a scratch PostgreSQL database")
    psycopg = pytest.importorskip("psycopg")
    monkeypatch.setattr(traces, "connect_store", lambda *_, **__: psycopg.connect(
        dsn, options="-c timezone=Asia/Tokyo -c lock_timeout=1s", cursor_factory=psycopg.ClientCursor))
    with closing(psycopg.connect(dsn)) as conn:
        conn.autocommit = True
        # One database for every pytest worker: a test waits here until the one before it has closed.
        conn.cursor().execute("SELECT pg_advisory_lock(1)")
        conn.cursor().execute("DROP SCHEMA IF EXISTS calls CASCADE; DROP SCHEMA IF EXISTS console CASCADE")
        from krepis.router_calls.sync import create_table
        create_table(conn.cursor(), "calls.call")
        yield conn


@pytest.fixture
def call(database):
    """Store a call of two seconds that starts at *at*; the two older days always have one with its trace."""
    count = iter(range(1000))

    def add(trace_id, at=DAY + timedelta(hours=9), app="reviewer"):
        database.cursor().execute(
            "INSERT INTO calls.call (request_id, started_at, ended_at, call_type, model, app, trace_id, spend_usd, input_tokens, "
            "output_tokens, total_tokens) VALUES (%s, %s, %s, 'chat', 'example', %s, %s, 0, 0, 0, 0)",
            (str(next(count)), at, at + timedelta(seconds=2), app, trace_id))

    return add


@pytest.fixture
def run(database, store, call, monkeypatch, tmp_path):
    """Run the command; its exit status, the check's status, its summary and the details of its findings."""
    for back in (2, 3):
        at = TODAY - timedelta(days=back)
        call(f"old{back}", at)
        store.put(f"old{back}", at + timedelta(minutes=1))

    def once(*argv, **settings):
        path = tmp_path / "config.yaml"
        path.write_text(json.dumps({"router_calls": {**SECTION, "traces": {**TRACES, **settings}}}))
        records = []

        def report(_id, _label, error, summary, _cadence, *, findings):
            records.append(("error" if error else "attention" if findings else "ok", summary,
                            [(finding["key"], finding["detail"]) for finding in findings]))
            return True

        monkeypatch.setattr(traces, "report", report)
        code = traces.main(["--config", str(path), *argv])
        return (code, *records[0]) if records else code

    return once


def rows(conn, day=DAY, relation="console.trace_day"):
    cursor = conn.cursor()
    cursor.execute("SELECT app, calls, calls_without_trace, traces, traces_missing, traces_early, bytes_stored "
                   f"FROM {relation} WHERE day = %s ORDER BY app", (day.date(),))
    return cursor.fetchall()


def test_a_day_with_every_trace_stored_warns(database, store, call, run):
    call("a")
    call("a", DAY + timedelta(hours=10, microseconds=900_000))
    store.put("a", DAY + timedelta(hours=10, seconds=2))  # The same second as the end of its last call, and the store drops fractions.
    call("b", DAY + timedelta(hours=11))
    store.put("b", DAY + timedelta(hours=12), "traces/old", size=7)
    code, status, summary, findings = run()
    assert (code, status, findings) == (0, "ok", []) and "5 call(s)" in summary and "each has its trace" in summary
    assert rows(database) == [("reviewer", 3, 0, 2, 0, 0, 12)]


def test_a_call_without_a_stored_trace_goes_unseen(database, store, call, run):
    call("a")
    store.put("a", DAY + timedelta(hours=8))  # Before its call.
    call("b")
    call(None)
    call("")
    call(None, app="new")
    call("c", app=None)
    store.put("c", DAY + timedelta(hours=10))  # Of a program that no setting names.
    code, status, summary, findings = run()
    assert (code, status) == (0, "attention") and "traces are missing for new, reviewer, unknown" in summary
    day = DAY.date()
    assert findings == [
        ("new", f"{day}: 1 of 1 calls without a trace id, 0 of 0 traces without a file"),
        ("reviewer", f"{day}: 2 of 4 calls without a trace id, 1 of 2 traces without a file, "
                     "1 with a file from before its last call"),
        ("unknown", f"{day}: 0 of 1 calls without a trace id, 1 of 1 traces without a file")]


def test_a_run_over_midnight_counts_as_missing_or_its_late_calls_go_unseen(database, store, call, run):
    for trace_id in "ab":
        call(trace_id, TODAY - timedelta(minutes=5))
        call(trace_id, TODAY + timedelta(minutes=5))
    store.put("a", TODAY + timedelta(minutes=6))
    store.put("b", TODAY + timedelta(minutes=1))
    assert run()[1] == "attention"
    assert rows(database) == [("reviewer", 2, 0, 2, 0, 1, 10)]


@pytest.mark.parametrize("record", [
    {"status": "ok", "ran_at": (TODAY + timedelta(minutes=9)).isoformat()},  # It may have begun before midnight.
    {"status": "error", "ran_at": (TODAY + timedelta(hours=1)).isoformat()}, {"status": "ok"}, []])
def test_a_day_that_is_not_wholly_copied_gets_a_row_or_reads_as_healthy(database, store, call, run, record):
    call("a")
    store.put("a", DAY + timedelta(hours=10))
    store.record = record
    code, status, *_ = run()
    assert (code, status) == (2, "error") and database_has_no_row(database)


def database_has_no_row(conn):
    cursor = conn.cursor()
    cursor.execute("SELECT to_regclass('calls.trace_day') IS NULL")
    return cursor.fetchone()[0] or not rows(conn)


def test_a_call_that_is_copied_a_day_late_is_never_compared(database, store, call, run):
    call("a")
    store.put("a", DAY + timedelta(hours=10))
    before = TODAY - timedelta(days=3)
    assert run()[1] == "ok" and rows(database, before) == [("reviewer", 1, 0, 1, 0, 0, 5)]
    call("late", before + timedelta(hours=1))
    assert run()[1] == "attention" and rows(database, before) == [("reviewer", 2, 0, 2, 1, 0, 5)]
    store.put("late", before + timedelta(hours=2))
    assert run()[1] == "ok" and rows(database, before) == [("reviewer", 2, 0, 2, 0, 0, 10)]


def test_a_program_without_a_recorder_turns_the_check_red_or_is_forgotten(database, store, call, run):
    call(None, app="chat")
    call(None, app="probe")
    code, status, summary, _ = run()
    assert (code, status) == (0, "ok") and f"no recorder yet: chat ({ISSUE})" in summary
    assert rows(database) == [("chat", 1, 1, 0, 0, 0, 0)]
    assert run(untraced={}, ignored=["chat", "probe"])[1] == "ok" and rows(database) == []


def test_a_day_without_calls_or_a_refused_list_reads_as_healthy(database, store, call, run, capsys, caplog):
    code, status, summary, _ = run()
    assert (code, status) == (2, "error") and f"{DAY.date()} has no call" in summary
    assert rows(database, TODAY - timedelta(days=2)), "the other days are still compared"
    call("a")
    store.denied = True
    code, status, summary, _ = run()
    assert (code, status) == (2, "error") and "ClientError" in summary
    assert "PRIVATE" not in summary + caplog.text + capsys.readouterr().err
    database.cursor().execute("DROP TABLE calls.call")
    store.denied = False
    assert run()[:2] == (2, "error")


def test_an_overlapping_run_overwrites_a_newer_reading_with_its_older_one(database, store, call, run, monkeypatch):
    call("a")
    store.put("a", DAY + timedelta(hours=10))
    other, list_files = [], store.paginate

    def paginate(**where):
        if not other:  # The first run has begun to read.
            other.append(None)
            other[0] = run()[:2]
        return list_files(**where)

    monkeypatch.setattr(store, "paginate", paginate)
    assert run("--day", str(DAY.date())) == 0 and other == [(2, "error")], "the second run has to wait, here until its lock times out"


def test_an_older_day_computed_again_replaces_the_daily_record(database, store, call, run):
    older = TODAY - timedelta(days=9)
    call("a", older)
    assert run("--day", str(older.date())) == 0
    assert rows(database, older) == [("reviewer", 1, 0, 1, 1, 0, 0)]
    assert run("--day", str(date.today() + timedelta(days=2))) == 2


@pytest.mark.parametrize(("settings", "named"), [
    ({"ignored": ["reviewer"]}, "app_named_twice"), ({"console_schema": "calls"}, "trace_day_taken"),
    ({"apps": {"reviewer": ["/traces"]}}, "string_pattern_mismatch"),
    ({"untraced": {"chat": "https://user:PRIVATE@example.com/1"}}, "string_pattern_mismatch"),
    ({"untraced": {"chat": "https://example.com/1?token=PRIVATE"}}, "string_pattern_mismatch")])
def test_a_program_in_two_lists_a_view_over_the_table_or_a_link_with_a_password_is_accepted(run, settings, named):
    code, status, summary, _ = run(**settings)
    assert (code, status) == (2, "error") and named in summary and "PRIVATE" not in summary
