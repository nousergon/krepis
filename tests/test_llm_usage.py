"""Usage totals are computed by the packaged SQL on a real PostgreSQL server."""
from __future__ import annotations

import json
import os
import sys
import types
from contextlib import closing
from datetime import date, datetime, timedelta, timezone

import pytest

from krepis.agent_slot import metrics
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
OLD, LATER = START - timedelta(days=30), START + timedelta(days=30)


def router(conn, request_id, *, at=MIDDAY, status="success", tokens=100, out=10, spend=0.5, caller=None, tags=(),
           cache_hit="", model="model-a", **metadata):
    at = at.replace(tzinfo=None)
    conn.cursor().execute('INSERT INTO "LiteLLM_SpendLogs" VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)', (
        request_id, model, at, at + timedelta(seconds=2), status, tokens, out, spend,
        json.dumps({"spend_logs_metadata": caller, **metadata}), json.dumps(list(tags)), cache_hit))


def trace(conn, span, *, status="success", cost=0.25, edge=None, at=MIDDAY, usage=None):
    conn.cursor().execute("INSERT INTO usage.traces VALUES (%s,'t',%s,%s,1000,'draft.write','model-b',%s,%s,40,4,10,%s,"
                          "'run-1',%s)", (span, span, at, "model-b" if status == "success" else None, status, cost,
                                          json.dumps({"krepis": {"route": {"edge_request_id": edge}, "usage": usage}})))


def history(conn, *, until=LATER):
    """Both sources reach past every day under test, on both sides."""
    for name, at in {"old": OLD, "new": until}.items():
        router(conn, name, at=at)
        trace(conn, name, at=at)


def run(conn, settings, *, now=NOW, **kwargs):
    """The exported rows by day, source, category and model, and the error."""
    published, error = [], None
    try:
        daily.run(conn, settings.daily, published.append, now=now, **kwargs)
    except daily.Unmeasured as exc:
        error = str(exc)
    rows = json.loads(published[-1])["rows"] if published else []
    return {(row["day"], row["source"], row["category"], row["model"]): row for row in rows}, error


def total(rows, day=DAY):
    return rows[str(day), "ALL", "ALL", "ALL"]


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
        assert everything[column] == sum(row[column] for row in details), column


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
    assert {date.fromisoformat(day): row["calls"] for (day, source, *_), row in rows.items()
            if source == "ALL" and row["calls"]} == expected
    assert not [row for (_, source, category, _), row in rows.items() if source == "trace" and category != "ALL"]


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
    assert total(run(connection, settings)[0])["calls"] == 2
    router(connection, "late")
    assert total(run(connection, settings)[0])["calls"] == 3
    for offset in range(1, 11):
        router(connection, f"day-{offset}", at=MIDDAY + timedelta(days=offset))
    rows, _ = run(connection, settings, now=NOW + timedelta(days=10))
    assert [total(rows, DAY + timedelta(days=offset))["calls"] for offset in range(1, 11)] == [1] * 10


def test_a_quiet_source_is_unknown_in_the_table_and_fails_only_the_newest_day(connection, settings):
    history(connection)
    router(connection, "a")
    rows, error = run(connection, settings)
    assert error == "usage unknown for 2030-03-09: no complete record from trace"
    quiet = rows[str(DAY), "trace", "ALL", "ALL"]
    assert (quiet["state"], quiet["calls"], quiet["spend_usd"]) == ("partial", None, None)
    assert total(rows)["state"] == "partial"
    router(connection, "next", at=MIDDAY + timedelta(days=1))
    trace(connection, "next", at=MIDDAY + timedelta(days=1))
    rows, error = run(connection, settings, now=NOW + timedelta(days=1))
    assert error is None
    assert rows[str(DAY), "trace", "ALL", "ALL"]["state"] == "partial"


def test_a_stored_day_survives_a_source_that_no_longer_retains_it(connection, settings):
    history(connection)
    router(connection, "a")
    router(connection, "b", at=MIDDAY + timedelta(hours=1))
    trace(connection, "a")
    assert total(run(connection, settings)[0])["calls"] == 3
    connection.cursor().execute('DELETE FROM "LiteLLM_SpendLogs" WHERE request_id <> %s', ("b",))
    connection.commit()
    assert total(run(connection, settings)[0])["calls"] == 3


def verdict(connection, settings, **kwargs):
    rows, error = run(connection, settings, **kwargs)
    return total(rows)["state"], error is None


def test_a_rerun_cannot_turn_a_partial_day_healthy(connection, settings):
    trace(connection, "old", at=OLD)
    trace(connection, "new", at=LATER)
    trace(connection, "a")
    router(connection, "back", at=MIDDAY)  # The spend log came back at midday, after the day began.
    router(connection, "new", at=LATER)
    assert verdict(connection, settings) == ("partial", False)
    router(connection, "late", at=MIDDAY + timedelta(hours=1))
    rows, error = run(connection, settings)
    assert (total(rows)["calls"], total(rows)["state"]) == (3, "partial")
    assert error == "usage unknown for 2030-03-09: no complete record from router"


def test_a_source_that_stopped_during_the_day_is_not_complete(connection, settings):
    history(connection, until=END - timedelta(hours=1))
    connection.cursor().execute("DELETE FROM usage.traces WHERE call_id = 'new'")
    trace(connection, "first", at=START)
    rows, error = run(connection, settings)
    assert error == "usage unknown for 2030-03-09: no complete record from trace"
    assert rows[str(DAY), "router", "ALL", "ALL"]["state"] == "complete"
    trace(connection, "resumed", at=END - timedelta(hours=11))
    assert verdict(connection, settings) == ("complete", True)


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
    assert cli.failure(caught.value) == "failed: InvalidRegularExpression, SQLSTATE 2201B"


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
    ("daily", CONFIG.replace("New_York", "Nowhere"), None),
    ("daily", CONFIG.replace("usage.traces", "usage.traces; DROP TABLE x"), None),
    ("daily", CONFIG.replace("region-1", "[hidden-value"), None),
    ("check-config", "other: {}", None),
])
def test_input_that_was_not_examined_never_exits_zero(monkeypatch, tmp_path, capsys, command, config, reply):
    def unreachable(*_args, **_kwargs):
        raise RuntimeError("could not connect")
    monkeypatch.setattr(cli, "connect_store", unreachable)
    code, published, checks = cli_run(monkeypatch, tmp_path, command, config, reply=reply)
    assert (code, published) == (2, [])
    assert all(checks)
    assert "hidden-value" not in "".join(capsys.readouterr())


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
    assert checks[0]["summary"].startswith("failed: ")
    assert ("check record not published" in captured.err) == (emitter == "broken")
    assert "hidden" not in "".join([*map(str, checks), *captured, caplog.text])
