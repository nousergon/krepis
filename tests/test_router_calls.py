"""The copy of the router's calls, on a real PostgreSQL server."""
from __future__ import annotations

import json
import os
import re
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
            DROP SCHEMA IF EXISTS calls CASCADE; DROP TABLE IF EXISTS "LiteLLM_SpendLogs", "LiteLLM_SpendLogToolIndex",
                "LiteLLM_SpendLogGuardrailIndex";
            CREATE TABLE "LiteLLM_SpendLogToolIndex" (request_id text, tool_name text, PRIMARY KEY (request_id, tool_name));
            CREATE TABLE "LiteLLM_SpendLogGuardrailIndex" (request_id text, guardrail_id text, PRIMARY KEY (request_id, guardrail_id));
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

    def once(**settings):
        path.write_text(json.dumps({"router_calls": {"region": "region-1", "source_dsn_parameter": "example-router",
                                                     "dsn_parameter": "example-store", "table": "calls.call", **settings}}))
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


def lose(conn, request_id):
    """Our table silently refuses this call."""
    conn.cursor().execute(f"""
        CREATE FUNCTION calls.lose() RETURNS trigger LANGUAGE plpgsql AS 'BEGIN RETURN NULL; END';
        CREATE TRIGGER lose BEFORE INSERT ON calls.call FOR EACH ROW WHEN (NEW.request_id = '{request_id}')
            EXECUTE FUNCTION calls.lose()""")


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
    lose(router, "b")
    serve(router, "b", at=DAY - timedelta(days=1))
    serve(router, "c")
    code, error, summary = run()
    assert (code, error) == (2, summary)
    assert re.sub(r"[0-9]{3,} hours", "N hours", summary) == (
        "1 call(s) missing from our table, the oldest from N hours ago; sent 1; calls of the last closed days, "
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


@pytest.mark.parametrize("scan_seconds", ["slow", True])
def test_a_scan_time_that_is_not_a_number_is_not_kept_and_stops_nothing(router, run, scan_seconds):
    serve(router, "a", spend_logs_metadata={"scan_seconds": scan_seconds, "scan_failed": True})
    assert run()[0] == 0
    assert ours(router, "scan_seconds, scan_failed") == [(None, True)]


def test_a_scan_time_outside_double_precision_does_not_stop_the_copy(router, run):
    for name in ("a", "b", "c"):
        serve(router, name, spend_logs_metadata={"scan_seconds": 0, "scan_failed": False})
    # Keep the JSON numbers out of Python floats, which would already have lost them.
    router.cursor().execute("""
        UPDATE "LiteLLM_SpendLogs" SET metadata = jsonb_set(metadata, '{spend_logs_metadata,scan_seconds}',
            CASE request_id WHEN 'a' THEN '1e-400'::jsonb ELSE '1e400'::jsonb END)
        WHERE request_id IN ('a', 'b')""")
    assert run()[0] == 0
    assert ours(router, "scan_seconds, scan_failed") == [(None, False), (None, False), (0, False)]


def test_a_scan_failure_that_is_not_a_boolean_is_not_kept_and_stops_nothing(router, run):
    serve(router, "a", spend_logs_metadata={"scan_seconds": 0.25, "scan_failed": "true"})
    assert run()[0] == 0
    assert ours(router, "scan_seconds, scan_failed") == [(0.25, None)]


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


def ago(**since):
    return (datetime.now(UTC) - timedelta(**since)).replace(tzinfo=None)


def left(conn, table="LiteLLM_SpendLogs"):
    cursor = conn.cursor()
    cursor.execute(f'SELECT request_id FROM "{table}" ORDER BY request_id')
    return "".join(name for name, in cursor.fetchall())


def test_clearing_deletes_a_call_that_is_young_or_that_our_table_lacks(router, run):
    serve(router, "a", at=ago(days=7, minutes=5))
    serve(router, "b", at=ago(days=6, hours=23))
    assert run()[0] == 0 and left(router) == "ab"  # Without the setting nothing is old enough.
    lose(router, "c")
    serve(router, "c", at=ago(days=30))
    for table, column in (("Tool", "tool_name"), ("Guardrail", "guardrail_id")):
        router.cursor().execute(f'INSERT INTO "LiteLLM_SpendLog{table}Index" (request_id, {column}) VALUES (\'a\', \'x\'), (\'b\', \'x\')')
    code, error, _ = run(clear_after_days=7)
    assert code == 2 and error.startswith("1 call(s) missing from our table, the oldest from 720 hours ago; ")
    assert [left(router, f"LiteLLM_SpendLog{table}") for table in ("s", "ToolIndex", "GuardrailIndex")] == ["bc", "b", "b"]
    assert ours(router) == [("a",), ("b",)]


def test_clearing_deletes_a_later_call_that_took_the_id_of_a_cleared_one(router, run, monkeypatch):
    serve(router, "a", at=DAY - timedelta(days=9))
    run()
    router.cursor().execute('DELETE FROM "LiteLLM_SpendLogs"')
    real = cli.clear

    def replaced(*args):  # Another run clears the call, and LiteLLM stores a new one under its id.
        router.cursor().execute('DELETE FROM "LiteLLM_SpendLogs"')
        serve(router, "a", at=DAY - timedelta(days=7, hours=20))
        router.cursor().execute("INSERT INTO \"LiteLLM_SpendLogToolIndex\" VALUES ('a', 'tool')")
        real(*args)

    serve(router, "a", at=DAY - timedelta(days=8))
    serve(router, "now")
    monkeypatch.setattr(cli, "clear", replaced)
    assert run(clear_after_days=7)[0] == 0
    cursor = router.cursor()
    cursor.execute('SELECT "startTime" FROM "LiteLLM_SpendLogs" JOIN "LiteLLM_SpendLogToolIndex" USING (request_id)')
    assert cursor.fetchall() == [(DAY - timedelta(days=7, hours=20),)]


def test_a_run_killed_before_or_while_it_clears_loses_a_call(router, run, monkeypatch):
    monkeypatch.setattr(sync_module, "CLEAR_BATCH", 1)
    for name in "abc":
        serve(router, name)
    real, batches = cli.clear, []

    def killed(source, calls, run_id):
        class Dying:
            def fetchall(self):
                return [(1,)]

            def execute(self, sql, params):
                batches.append(params)
                if len(batches) == 2:
                    raise KeyboardInterrupt
                source.cursor().execute(sql, params)

        real(type("Source", (), {"cursor": lambda _: Dying()})(), calls, run_id)

    monkeypatch.setattr(cli, "clear", killed)
    with pytest.raises(KeyboardInterrupt):
        run(clear_after_days=7)
    assert (left(router), ours(router)) == ("bc", [("a",), ("b",), ("c",)])
    monkeypatch.setattr(cli, "clear", real)
    serve(router, "d", at=ago(days=1))
    assert run(clear_after_days=7)[0] == 0
    assert (left(router), len(ours(router))) == ("d", 4)


def test_a_first_clean_up_of_a_large_table_never_ends_or_takes_more_than_its_share(router, run, monkeypatch, caplog):
    caplog.set_level("INFO")
    monkeypatch.setattr(sync_module, "BATCH", 2)
    monkeypatch.setattr(sync_module, "CLEAR_LIMIT", 3)
    for day, name in enumerate("abcde"):
        serve(router, name, at=DAY + timedelta(days=day))
    serve(router, "f", at=ago(days=1))
    assert [(run(clear_after_days=7)[0], left(router)) for _ in range(3)] == [(0, "def"), (0, "f"), (0, "f")]
    assert [json.loads(m)["cleared"] for m in caplog.messages if '"step": "clear"' in m] == [3, 2]


def test_a_refused_clean_up_leaves_the_check_healthy(router, run):
    serve(router, "a")
    router.cursor().execute('DROP TABLE "LiteLLM_SpendLogToolIndex"')
    code, error, _ = run(clear_after_days=7)
    assert code == 2 and error.startswith("clearing the router's table failed: UndefinedTable at sync.py:")
    assert "SQLSTATE 42P01; sent 1; " in error and left(router) == "a"


LOCAL = "postgresql://example@localhost/example?host=/run/example-db"


def test_a_local_router_database_is_read_through_the_secret_store(router, run, monkeypatch):
    addresses, connect = [], cli.connect_store
    monkeypatch.setattr(cli, "connect_dsn", lambda dsn, **_: addresses.append(dsn) or connect())
    serve(router, "a")
    assert run(source_dsn_parameter=None, source_dsn=LOCAL)[0] == 0
    assert addresses == [LOCAL]


@pytest.mark.parametrize("settings", [
    {"source_dsn_parameter": None}, {"source_dsn": LOCAL},
    {"source_dsn_parameter": None, "source_dsn": LOCAL.replace("@", ":SECRET@")},
    {"clear_after_days": 0}, {"clear_after_days": -1}])
def test_a_config_that_names_no_or_two_routers_a_password_or_no_age_is_accepted(router, run, settings):
    serve(router, "a")
    code, error, _ = run(**settings)
    assert code == 2 and error.startswith("config refused: ") and "SECRET" not in error and left(router) == "a"
