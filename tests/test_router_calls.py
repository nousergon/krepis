"""The copy of the router's calls, on a real PostgreSQL server."""
from __future__ import annotations

import json
import os
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import ANY

import pytest

from krepis.router_calls import __main__ as cli
from krepis.router_calls import sync as sync_module

#: Rows the deployed LiteLLM built for real requests; the file says how they were captured.
FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "litellm_spend_rows.json").read_text())
CAPTURED = FIXTURE["rows"]
DAY = datetime(2026, 3, 9)  # LiteLLM stores its times without a zone.


@pytest.fixture
def router(monkeypatch):
    """The router's database. Ours is on the same server, and neither session runs in UTC."""
    dsn = os.environ.get("KREPIS_TEST_DSN")
    if not dsn:
        if os.environ.get("CI"):
            pytest.fail("KREPIS_TEST_DSN is unset in CI")
        pytest.skip("set KREPIS_TEST_DSN to a scratch PostgreSQL database")
    psycopg2 = pytest.importorskip("psycopg2")
    monkeypatch.setattr(cli, "connect_store", lambda *_, **__: psycopg2.connect(
        dsn, options="-c timezone=Asia/Tokyo"))
    with closing(psycopg2.connect(dsn)) as conn:
        conn.autocommit = True
        # One database for every pytest worker: a test waits here until the one before it has closed.
        conn.cursor().execute("SELECT pg_advisory_lock(1)")
        conn.cursor().execute("""
            DROP SCHEMA IF EXISTS calls CASCADE; DROP TABLE IF EXISTS "LiteLLM_SpendLogs";
            CREATE TABLE "LiteLLM_SpendLogs" (request_id text PRIMARY KEY, call_type text NOT NULL,
                spend double precision NOT NULL, total_tokens int NOT NULL, prompt_tokens int NOT NULL,
                completion_tokens int NOT NULL, "startTime" timestamp(3) NOT NULL, "endTime" timestamp(3) NOT NULL,
                model text NOT NULL, model_group text, custom_llm_provider text, cache_hit text, status text,
                request_tags jsonb, metadata jsonb)""")
        yield conn


def serve(conn, request_id, kind="served", *, at=DAY, row=None, **metadata):
    """Store a captured row as LiteLLM would; *metadata* replaces keys in its own."""
    row = {**(row or CAPTURED[kind]), "request_id": request_id, "startTime": at, "endTime": at + timedelta(seconds=2)}
    row.pop("end_user")
    row["metadata"] = json.dumps({**json.loads(row["metadata"]), **metadata})
    columns = ", ".join(f'"{column}"' for column in row)
    conn.cursor().execute(f'INSERT INTO "LiteLLM_SpendLogs" ({columns}) VALUES ({", ".join(["%s"] * len(row))})', [*row.values()])


@pytest.fixture
def run(router, monkeypatch, tmp_path):
    """Run the command; its exit status and the one check record's error and summary."""
    path = tmp_path / "config.yaml"
    path.write_text("router_calls: {region: region-1, source_dsn_parameter: example-router, dsn_parameter: example-store, "
                    "table: calls.call}")

    def once():
        records = []
        monkeypatch.setattr(cli, "report", lambda _id, _label, error, summary, _cadence: records.append((error, summary)) or True)
        code = cli.main(["--config", str(path)])
        (error, summary), = records
        return code, error, summary

    return once


def ours(conn, columns="request_id"):
    cursor = conn.cursor()
    cursor.execute(f"SELECT {columns} FROM calls.call ORDER BY request_id")
    return cursor.fetchall()


def test_a_call_is_skipped_or_sent_twice_where_one_batch_ends(router, run, monkeypatch):
    monkeypatch.setattr(sync_module, "BATCH", 2)
    for name in "edcba":  # All of one instant.
        serve(router, name)
    counts = "calls of the last closed days, the router's and ours: 2026-03-09 5 and 5"
    assert run() == (0, None, f"sent 5; {counts}")
    assert run() == (0, None, f"sent 0; {counts}")
    assert ours(router) == [(name,) for name in "abcde"]


def test_a_call_that_is_written_late_with_an_old_start_is_never_sent(router, run):
    serve(router, "a")
    run()
    serve(router, "late", at=DAY - timedelta(days=5))
    assert run()[2].startswith("sent 1; ")
    assert ours(router) == [("a",), ("late",)]


def test_the_routers_purge_removes_our_calls_or_fails_the_check(router, run):
    serve(router, "old", at=DAY - timedelta(days=8))
    serve(router, "new")
    run()
    router.cursor().execute("DELETE FROM \"LiteLLM_SpendLogs\" WHERE request_id = 'old'")
    assert run() == (0, None, "sent 0; calls of the last closed days, the router's and ours: 2026-03-09 1 and 1")
    assert ours(router) == [("new",), ("old",)]


def test_a_call_that_reuses_the_id_of_a_cleared_one_is_never_sent(router, run):
    serve(router, "a", at=DAY - timedelta(days=8))
    run()
    router.cursor().execute('DELETE FROM "LiteLLM_SpendLogs"')
    serve(router, "a")
    assert run()[2].startswith("sent 1; ")
    assert len(ours(router)) == 2


def test_a_call_that_the_insert_lost_leaves_the_check_healthy(router, run):
    serve(router, "a")
    run()
    router.cursor().execute("""
        CREATE FUNCTION calls.lose() RETURNS trigger LANGUAGE plpgsql AS 'BEGIN RETURN NULL; END';
        CREATE TRIGGER lose BEFORE INSERT ON calls.call FOR EACH ROW WHEN (NEW.request_id = 'b') EXECUTE FUNCTION calls.lose()""")
    serve(router, "b", at=DAY - timedelta(days=1))
    serve(router, "c")
    code, error, summary = run()
    assert (code, error) == (2, summary)
    assert summary == ("1 call(s) missing from our table, the first of 2026-03-08; sent 1; calls of the last closed days, "
                       "the router's and ours: 2026-03-08 1 and 0, 2026-03-09 2 and 2")


@pytest.mark.parametrize("sql", ['DELETE FROM "LiteLLM_SpendLogs"', 'DROP TABLE "LiteLLM_SpendLogs"'])
def test_a_router_table_that_is_empty_or_gone_reads_as_healthy(router, run, sql):
    serve(router, "a")
    run()
    router.cursor().execute(sql)
    code, error, _ = run()
    assert code == 2 and ("the router's table holds no call" in error or "SQLSTATE 42P01" in error)


CALLER = {"callsite_id": "review.pr", "trace_id": "t", "span_id": "s", "run_id": "r"}


@pytest.mark.parametrize(("kind", "metadata", "tags", "expected"), [
    ("served", {"spend_logs_metadata": CALLER, "usage_object": {"prompt_tokens_details": {"cached_tokens": 6}}}, ["callsite:other"],
     ("success", "openai", "openai/m-alpha", "low", "probe", "review.pr", "t", "s", "r", 0, 6)),
    ("fallback_served", {"spend_logs_metadata": {"callsite_id": ""}, "usage_object": {"cache_read_input_tokens": 7, "prompt_tokens_details": None}}, ["x", "callsite:review.pr"],
     ("success", "openai", "openai/m-beta", "low", "probe", "review.pr", None, None, None, 1, 7)),
    ("fallback_served", {"original_model_group": None}, [],  # The group on the row is the fallback's own.
     ("success", "openai", "openai/m-beta", None, "probe", None, None, None, None, 1, None)),
    ("budget_refused", {}, [], ("failure", "", "low", "low", None, None, None, None, None, None, None)),
    ("chatgpt_served", {}, [], ("success", "chatgpt", "gpt-6-astra", "gpt-6-astra", "praxis", None, None, None, None, None, None)),
    ("name_not_offered", {}, [], ("failure", "", "unknown-model", None, ANY, None, None, None, None, None, None)),
], ids=["success", "fallback", "fallback without its group", "refused", "chatgpt", "no such group"])
def test_a_call_is_filed_under_the_wrong_group_app_or_call_site(router, run, kind, metadata, tags, expected):
    serve(router, "a", row={**CAPTURED[kind], "request_tags": json.dumps(tags)}, **metadata)
    assert run()[0] == 0
    assert ours(router, "status, provider, model, group_asked, app, callsite, trace_id, span_id, run_id, fallbacks, cached_tokens"
                ) == [expected]


def test_the_spend_export_is_tested_with_calls_that_the_copy_never_writes(router, run):
    """To make the file again, write `made` to it."""
    path, made = Path(__file__).parent / "fixtures" / "router_call_rows.json", {}
    for kind in ("rows", "caller_text"):
        router.cursor().execute('DROP SCHEMA IF EXISTS calls CASCADE; DELETE FROM "LiteLLM_SpendLogs"')
        for name, row in FIXTURE[kind].items():
            serve(router, name, row=row)
        assert run()[0] == 0
        made[kind] = {row["request_id"]: {**row, "request_id": FIXTURE[kind][row["request_id"]]["request_id"]}
                      for row, in ours(router, "to_jsonb(call) - 'started_at' - 'ended_at' || '{\"ended_at\": null}'")}
    assert made == json.loads(path.read_text())


def test_a_time_price_or_count_is_changed_on_the_way(router, run):
    at = datetime(2026, 3, 9, 23, 59, 59, 123000)
    serve(router, "a", at=at, row={**CAPTURED["served"], "spend": 4.9999999999999996e-05, "cache_hit": "True"})
    run()
    started = at.replace(tzinfo=UTC)
    assert ours(router, "started_at, ended_at, call_type, spend_usd, input_tokens, output_tokens, total_tokens, cache_hit") == [
        (started, started + timedelta(seconds=2), "acompletion", 4.9999999999999996e-05, 10, 20, 30, "True")]


def test_text_that_a_caller_wrote_where_a_number_belongs_stops_the_copy_or_reaches_its_log(router, run, capsys, caplog):
    caplog.set_level("INFO")
    for name, row in FIXTURE["caller_text"].items():
        serve(router, name, row=row, attempted_fallbacks="SENTINEL", usage_object={"cache_read_input_tokens": "SENTINEL"})
    code, error, summary = run()
    assert (code, error, len(ours(router))) == (0, None, len(FIXTURE["caller_text"]))
    assert '"step": "sync"' in caplog.text and "SENTINEL" not in "".join([summary, caplog.text, *capsys.readouterr()])
