"""Usage totals are computed by the packaged SQL on a real PostgreSQL server."""
from __future__ import annotations

import json
import os
from contextlib import closing
from datetime import date, datetime, timedelta, timezone

import pytest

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
    lookback_days: 1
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
                request_tags jsonb);
            CREATE TABLE usage.traces (call_id text, trace_id text, span_id text, started_at timestamptz,
                duration_ms double precision, callsite text, request_model text, response_model text, status text,
                tokens_in bigint, tokens_out bigint, tokens_cached bigint, cost_usd_estimate double precision,
                run_id text, record jsonb)""")
        yield conn


def router(conn, request_id, *, at=NOW - timedelta(hours=20), status="success", tokens=100, spend=0.5, caller=None,
           tags=(), **metadata):
    at = at.replace(tzinfo=None)
    conn.cursor().execute('INSERT INTO "LiteLLM_SpendLogs" VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)', (
        request_id, "model-a", at, at + timedelta(seconds=2), status, tokens, tokens // 10, spend,
        json.dumps({"spend_logs_metadata": caller, **metadata}), json.dumps(list(tags))))


def trace(conn, span, *, status="success", cost=0.25, edge=None, at=NOW - timedelta(hours=20)):
    conn.cursor().execute("INSERT INTO usage.traces VALUES (%s,'t',%s,%s,1000,'draft.write','model-b',%s,%s,40,4,10,%s,"
                          "'run-1',%s)", (span, span, at, "model-b" if status == "success" else None, status, cost,
                                          json.dumps({"krepis": {"route": {"edge_request_id": edge}}})))


def run(conn, settings, **kwargs):
    published: list[bytes] = []
    try:
        daily.run(conn, settings.daily, published.append, now=NOW, **kwargs)
    finally:
        rows = json.loads(published[-1])["rows"] if published else []
    return {(row["source"], row["category"], row["model"]): row for row in rows}


def test_failures_missing_prices_and_calls_seen_twice_are_not_misreported(connection, settings):
    router(connection, "a", caller={"callsite_id": "review.pr", "run_id": "r1"}, attempted_fallbacks=1,
           usage_object={"prompt_tokens_details": {"cached_tokens": 60}})
    router(connection, "b", tags=["callsite:review.pr"], tokens=300, spend=0)
    router(connection, "c", status="failure", tokens=0, spend=0)
    router(connection, "d", caller={"trace_id": "t", "span_id": "same-span"})
    trace(connection, "same-span")
    trace(connection, "same-edge", edge="a")
    trace(connection, "direct")
    trace(connection, "died", status="started", cost=None)
    rows = run(connection, settings)

    reviews = rows["router", "reviews", "model-a"]
    assert (reviews["calls"], reviews["calls_failed"], reviews["calls_unpriced"], reviews["calls_fallback"]) == (2, 0, 1, 1)
    assert (reviews["input_tokens"], reviews["cached_tokens"], reviews["input_tokens_p50"]) == (400, 60, 200)
    assert (reviews["spend_usd"], reviews["latency_ms_p50"], reviews["runs"]) == (0.5, 2000, 1)
    unknown = rows["router", "unattributed", "model-a"]
    assert (unknown["calls"], unknown["calls_failed"], unknown["calls_fallback"], unknown["runs"]) == (2, 1, None, None)
    drafts = rows["trace", "drafts", "model-b"]
    assert (drafts["calls"], drafts["calls_failed"], drafts["spend_usd"]) == (2, 1, 0.25)
    total = rows["ALL", "ALL", "ALL"]
    assert (total["calls"], total["calls_failed"], total["spend_usd"], total["state"]) == (6, 2, 1.25, "complete")


def test_a_day_is_the_configured_local_window_and_is_filled_once(connection, settings):
    start, end = daily.window(DAY, settings.daily)
    assert end - start == timedelta(hours=23)
    for name, at in {"before": start - timedelta(seconds=1), "first": start,
                     "last": end - timedelta(seconds=1), "after": end}.items():
        router(connection, name, at=at)
        trace(connection, name, at=at)
    assert run(connection, settings)["router", "unattributed", "model-a"]["calls"] == 2
    router(connection, "late", at=start)
    assert run(connection, settings)["router", "unattributed", "model-a"]["calls"] == 2
    assert run(connection, settings, day=DAY)["router", "unattributed", "model-a"]["calls"] == 3
    # A call still running when the day ends must not be recorded as failed.
    assert daily.closed_days(end + timedelta(minutes=30), settings.daily) == [DAY - timedelta(days=1)]


def test_an_empty_source_is_reported_and_retried_not_stored_as_zero(connection, settings):
    with pytest.raises(daily.Unmeasured, match="2030-03-09 router, 2030-03-09 trace"):
        run(connection, settings)
    trace(connection, "only")
    with pytest.raises(daily.Unmeasured, match="2030-03-09 router$"):
        run(connection, settings)
    router(connection, "restored")
    assert {row["state"] for row in run(connection, settings).values()} == {"complete"}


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
    ("daily", CONFIG.replace("New_York", "Nowhere"), None),
    ("daily", CONFIG.replace("usage.traces", "usage.traces; DROP TABLE x"), None),
    ("check-config", "other: {}", None),
])
def test_input_that_was_not_examined_never_exits_zero(monkeypatch, tmp_path, command, config, reply):
    def unreachable(*_args, **_kwargs):
        raise RuntimeError("could not connect")
    monkeypatch.setattr(cli, "connect_store", unreachable)
    code, published, checks = cli_run(monkeypatch, tmp_path, command, config, reply=reply)
    assert (code, published) == (2, [])
    assert all(checks)


def test_a_lost_check_record_fails_the_run(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "datetime", type("Clock", (), {"now": staticmethod(lambda _zone: NOW)}))
    assert cli_run(monkeypatch, tmp_path, "provider-spend", reply=Reply(BILLED), stored=False)[0] == 2
    assert cli_run(monkeypatch, tmp_path, "check-config")[0] == 0


def test_an_error_that_quotes_the_key_is_reported_without_it(monkeypatch, tmp_path, capsys, caplog):
    monkeypatch.setattr(provider_spend.run, "__kwdefaults__", {"get": provider_spend.http_get})
    checks: list[str] = []
    path = tmp_path / "config.yaml"
    path.write_text(CONFIG)
    monkeypatch.setattr(cli, "ssm_secret", lambda *_, **__: "hidden-value\n")  # The HTTP stack quotes this header in its error.
    monkeypatch.setattr(cli, "publisher", lambda *_: None)
    monkeypatch.setattr(cli, "report", lambda _id, _label, error, *_: checks.append(error) or True)
    with pytest.raises(Exception, match="hidden-value"):
        provider_spend.http_get("2030.03", "hidden-value\n")
    assert cli.main(["provider-spend", "--config", str(path)]) == 2
    assert len(checks) == 1 and checks[0].startswith("failed: ")
    assert "hidden-value" not in "".join([*checks, *capsys.readouterr(), caplog.text])
