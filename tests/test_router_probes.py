"""krepis.router_probes: the three host CLIs, offline.

Every external system is a fake injected through ``HostIO``/``RouterIO``; no
test reaches a network, a database or a bucket.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
import yaml

from krepis import model_probe as mp
from krepis.router_probes import funded_depth as fd
from krepis.router_probes import model_probe_host as host
from krepis.router_probes import spend_export as se
from krepis.router_probes._common import EXIT_FINDING, HostIO
from krepis.router_probes.settings import RouterProbeSettings

NOW = datetime(2026, 12, 21, 11, 30, tzinfo=timezone.utc)

REGISTRY = {
    "schema_version": 1,
    "models": [
        {"id": "alpha", "provider": "p1", "model": "m-alpha", "route": "direct", "status": "active",
         "reachable_from": ["ec2"], "cost_per_1m_input": 1.0, "cost_per_1m_output": 2.0},
        {"id": "beta", "provider": "p2", "model": "m-beta", "route": "direct", "status": "active",
         "reachable_from": ["ec2"]},
        {"id": "credit", "provider": "p3", "model": "m-credit", "route": "direct", "status": "active",
         "reachable_from": ["ec2"], "native_egress": True},
        {"id": "chaos", "provider": "p1", "model": "m-chaos", "route": "direct", "status": "active",
         "reachable_from": ["ec2"], "chaos_probe": True},
        {"id": "laptop-only", "provider": "p1", "model": "m-l", "route": "direct", "status": "active",
         "reachable_from": ["laptop"]},
    ],
    "model_groups": {"low": ["alpha", "beta"], "chaos_probe": ["chaos"]},
}


@pytest.fixture(autouse=True)
def _isolated_environ(monkeypatch):
    """``export_router_env`` writes the process environment; keep it per test."""
    monkeypatch.setattr(os, "environ", os.environ.copy())


class Recorder:
    """A HostIO whose every call is kept for assertions."""

    def __init__(self, connect=None):
        self.objects, self.checks, self.alerts, self.sql = {}, [], [], []
        self._connect = connect

    def io(self) -> HostIO:
        return HostIO(connect=self._connect or self._db, put_object=self._put, publish_check=self._check,
                      alert=self._alert, get_secret=lambda name: "k")

    def _db(self):
        sql = self.sql

        class Conn:
            def cursor(self):
                return SimpleNamespace(execute=lambda q, p=None: sql.append((q, p)))

            def commit(self):
                pass

            def rollback(self):
                pass

            def close(self):
                pass

        return Conn()

    def _put(self, bucket, key, body, encoding):
        self.objects[key] = body

    def _check(self, **kw):
        self.checks.append(kw)

    def _alert(self, message, **kw):
        self.alerts.append((message, kw))


def _settings(tmp_path, registry=REGISTRY, **over):
    reg = tmp_path / "registry.yaml"
    reg.write_text(registry if isinstance(registry, str) else yaml.safe_dump(registry))
    doc = {"region": "us-east-1", "exec_context": "ec2", "registry_path": str(reg),
           "router_url": "https://example.net:8443", "router_credential_secret": "ROUTER_PROBE",
           "metrics_dsn_parameter": "/x/DSN", "results_bucket": "bucket-x", "funded_depth_prefix": "fd",
           "spend_export_prefix": "spend", "state_dir": str(tmp_path / "state"), "request_timeout_s": 5,
           **over}
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


def _router(offered, verdicts):
    def serve(model):
        v = verdicts.get(model, "servable")
        if isinstance(v, BaseException):
            raise v
        return v, 200 if v == "servable" else 402, "body"
    return fd.RouterIO(list_models=lambda: list(offered), serve=serve)


# --- exit 2: empty, malformed and partly unexaminable input, every CLI --------------------------

def _fd_case(registry, offered, verdicts=None):
    def run(tmp_path):
        return fd.main(["--config", str(_settings(tmp_path, registry))], io=Recorder().io(),
                       router=_router(offered, verdicts or {}))
    return run


def _publish_case(registry, **over):
    def run(tmp_path):
        ok = lambda mid, entry, exec_context: mp.ProbeResult(mid, "api", "api", "ok", calls=[{"status": "ok"}])
        return host.main(["--config", str(_settings(tmp_path, registry, **over)), "publish"],
                         io=Recorder().io(), api=ok)
    return run


def _agent_case(request):
    def run(tmp_path):
        cfg = _settings(tmp_path, cli_lanes={"codex-sub": ["--json"]})
        if request is not None:
            (tmp_path / "state" / "requests").mkdir(parents=True)
            (tmp_path / "state" / "requests" / "codex-sub.json").write_text(request)
        return host.main(["--config", str(cfg), "agent", "codex-sub"], run_cli=lambda a, s: b"")
    return run


def _prepare_partial(tmp_path):
    def resolve(agent_id):
        if agent_id == "broken":
            raise LookupError("not active")
        return {"argv": ["codex", "exec"], "prompt": "stdin"}
    cfg = _settings(tmp_path, cli_lanes={"good": ["--json"], "broken": ["--json"]})
    return host.main(["--config", str(cfg), "prepare"], resolve=resolve)


class Cur:
    """information_schema answers from *tables* ({name: {column: value}}), one row per table."""

    def __init__(self, tables):
        self.tables, self.result = tables, []

    def execute(self, sql, params=None):
        if "information_schema" in sql:
            self.result = [(c,) for c in self.tables.get(params[0], {})]
        else:
            table = sql.rsplit('"', 2)[-2]
            cols = [c.strip('"') for c in sql[len("select "):sql.index(" from ")].split(", ")]
            self.result = [tuple(self.tables[table][c] for c in cols)] if self.tables[table] else []

    def fetchall(self):
        return self.result


SPEND_ROW = {**{c: None for c in se.SPEND_FIELDS}, "metadata": None, "request_tags": None}
TOKEN_ROW = {c: None for c in se.TOKEN_FIELDS}


def _export_case(tables, registry=REGISTRY):
    def run(tmp_path):
        rec = Recorder(connect=lambda: SimpleNamespace(cursor=lambda: Cur(tables), close=lambda: None))
        return se.main(["--config", str(_settings(tmp_path, registry))], io=rec.io())
    return run


def _bad_config(module):
    def run(tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text(yaml.safe_dump({"region": "us-east-1"}))
        argv = ["--config", str(bad)] + (["publish"] if module is host else [])
        return module.main(argv, io=Recorder().io())
    return run


CASES_NOT_MEASURED = {
    "funded_depth/empty": _fd_case({"models": [], "model_groups": {}}, []),
    "funded_depth/malformed": _fd_case("- not a mapping\n", ["alpha"]),
    "funded_depth/partial": _fd_case(REGISTRY, ["alpha", "beta"], {"beta": TimeoutError("hung")}),
    "funded_depth/config": _bad_config(fd),
    "model_probe_publish/empty": _publish_case({"models": []}),
    "model_probe_publish/malformed": _publish_case("models: 3\n"),
    "model_probe_publish/partial": _publish_case(REGISTRY, cli_lanes={"codex-sub": ["--json"]}),
    "model_probe_publish/config": _bad_config(host),
    "model_probe_agent/empty": _agent_case(None),
    "model_probe_agent/malformed": _agent_case("[1, 2]"),
    "model_probe_prepare/partial": _prepare_partial,
    "spend_export/empty": _export_case({}),
    "spend_export/malformed": _export_case({se.SPEND_TABLE: SPEND_ROW, se.TOKEN_TABLE: TOKEN_ROW}, "models: 3\n"),
    "spend_export/partial": _export_case({se.SPEND_TABLE: SPEND_ROW,
                                          se.TOKEN_TABLE: {k: v for k, v in TOKEN_ROW.items() if k != "expires"}}),
    "spend_export/config": _bad_config(se),
}


@pytest.mark.parametrize("case", sorted(CASES_NOT_MEASURED))
def test_a_run_that_did_not_examine_all_its_input_never_exits_ok(case, tmp_path):
    assert CASES_NOT_MEASURED[case](tmp_path) == 2


# --- funded depth ------------------------------------------------------------------------------

def test_unfunded_entry_is_a_finding_alerts_and_lands_as_rows(tmp_path):
    rec = Recorder()
    settings = RouterProbeSettings.load(_settings(tmp_path))
    record, code = fd.run(settings, rec.io(), _router(["alpha", "beta", "low", "low-alpha", "chaos"],
                                                      {"beta": "unfunded", "chaos": "not_served"}),
                          dry_run=False, now=NOW)
    assert code == EXIT_FINDING and record["status"] == "attention"
    probed = sorted(e["model"] for e in record["entries"])
    assert probed == ["alpha", "beta"]  # aliases, deployment names, native_egress and other contexts are not owed
    assert {s["model"] for s in record["skipped"]} == {"low", "low-alpha", "credit"}
    assert [g["group"] for g in record["groups"]] == ["low"]  # the chaos group never reads as an empty group
    assert rec.alerts and rec.alerts[0][1]["severity"] == "WARNING"
    insert = rec.sql[-1]
    assert "INSERT INTO praxis.router_funded_depth" in insert[0] and "chaos_probe" in insert[1]
    assert f"fd/hosts/ec2/runs/{NOW:%Y%m%dT%H%M%SZ}.json" in rec.objects


def test_group_with_no_servable_member_is_critical(tmp_path):
    rec = Recorder()
    settings = RouterProbeSettings.load(_settings(tmp_path))
    record, code = fd.run(settings, rec.io(), _router(["alpha", "beta"], {"alpha": "unauthorized", "beta": "unfunded"}),
                          dry_run=False, now=NOW)
    assert (record["status"], code) == ("error", EXIT_FINDING)
    assert rec.alerts[0][1]["severity"] == "CRITICAL" and "funding fixes only" in rec.alerts[0][0]


def test_store_failure_is_surfaced_not_swallowed(tmp_path):
    def down():
        raise ConnectionError("db down")
    rec = Recorder(connect=down)
    settings = RouterProbeSettings.load(_settings(tmp_path, {**REGISTRY, "model_groups": {"g": ["alpha", "beta"]}}))
    record, code = fd.run(settings, rec.io(), _router(["alpha", "beta"], {}), dry_run=False, now=NOW)
    assert record["status"] == "attention" and code == EXIT_FINDING
    assert any(f["key"] == "postgres:ec2" for f in rec.checks[0]["findings"])


# --- model probe host --------------------------------------------------------------------------

def _events(*events):
    return "\n".join(json.dumps(e) for e in events).encode()


@pytest.mark.parametrize(("stdout", "expected"), [
    (_events({"type": "item.completed", "item": {"type": "agent_message", "text": "391"}}), ("fail", "stream_broken")),
    (b"not json\n", ("fail", "stream_broken")),
    (_events({"type": "item.completed", "item": {"type": "agent_message", "text": "392"}},
             {"type": "turn.completed", "usage": {}}), ("fail", "wrong_answer")),
    (_events({"type": "item.completed", "item": {"type": "reasoning"}},
             {"type": "item.completed", "item": {"type": "agent_message", "text": "391"}},
             {"type": "turn.completed", "usage": {"output_tokens": 3}}), ("ok", None)),
])
def test_codex_stream_is_ok_only_when_complete_and_right(stdout, expected):
    graded = host.grade_codex_events(stdout)
    assert (graded["status"], graded["reason"]) == expected


def test_lanes_run_under_their_own_step_and_fold_into_this_cycle_only(tmp_path):
    lane = {"agent_id": "claude-sub", "client_root": str(tmp_path), "client": "pkg.mod:Client", "socket": "/x"}
    cfg = _settings(tmp_path, cli_lanes={"codex-sub": ["--json", "--sandbox", "read-only"]}, native_lane=lane,
                    skipped_lanes={"cursor-sub": "runs through its own SDK"})
    assert host.main(["--config", str(cfg), "prepare"],
                     resolve=lambda a: {"argv": ["codex", "exec", "-m", "x"], "prompt": "arg"}) == 0
    seen = []
    ok = _events({"type": "item.completed", "item": {"type": "agent_message", "text": "391"}},
                 {"type": "turn.completed", "usage": {"reasoning_output_tokens": 9}})
    assert host.main(["--config", str(cfg), "agent", "codex-sub"], run_cli=lambda a, s: seen.append((a, s)) or ok) == 0
    assert seen[0][0][:5] == ["codex", "exec", "--json", "--sandbox", "read-only"] and seen[0][1] == b""
    client = SimpleNamespace(readiness=lambda: SimpleNamespace(ready=False, reason="made_up_reason"))
    assert host.main(["--config", str(cfg), "native"], native=client) == 2
    settings = RouterProbeSettings.load(cfg)
    by_id = {r["id"]: r for r in host.lane_results(settings, "older-cycle")}
    assert by_id["codex-sub"]["reason"] == "lane_not_run_this_cycle"
    cycle = (tmp_path / "state" / "requests" / "cycle").read_text()
    by_id = {r["id"]: r for r in host.lane_results(settings, cycle)}
    assert by_id["codex-sub"]["status"] == "ok" and by_id["codex-sub"]["thinking"] == "observed"
    assert by_id["claude-sub"]["reason"] == "readiness_reason_unavailable"
    assert by_id["cursor-sub"]["status"] == "skipped"


def test_registry_target_with_no_lane_here_is_reported_not_hidden(tmp_path):
    registry = {**REGISTRY, "agent_registry": {"agents": [{"id": "other-sub", "status": "active"}]}}
    rec = Recorder()
    settings = RouterProbeSettings.load(_settings(tmp_path, registry))
    from krepis import model_registry
    ok = lambda mid, entry, exec_context: mp.ProbeResult(mid, "api", "api", "ok", calls=[{"status": "ok"}])
    record, code = host.publish(settings, rec.io(), registry=model_registry.load_registry(settings.registry_path),
                                api=ok, now=NOW)
    assert code == EXIT_FINDING
    other = next(r for r in record["results"] if r["id"] == "other-sub")
    assert other["reason"] == "agent_lane_unavailable"
    assert "INSERT INTO praxis.router_model_probe" in rec.sql[-1][0]
    assert rec.checks[0]["check_id"] == mp.CHECK_ID and rec.checks[0]["extra"]["run_id"].startswith("ec2/")


# --- spend export ------------------------------------------------------------------------------

def test_export_never_carries_a_credential_and_flags_invisible_spend(tmp_path):
    spend = {**SPEND_ROW, "api_key": "a" * 64, "model": "openai/m-alpha", "total_tokens": 1000, "spend": 0,
             "metadata": json.dumps({"spend_logs_metadata": {"trace_id": "t1"}}), "request_tags": ["callsite:cs-1"],
             "startTime": NOW, "status": "success", "model_group": "low"}
    tables = {se.SPEND_TABLE: spend, se.TOKEN_TABLE: {**TOKEN_ROW, "key_alias": "probe"}}
    rec = Recorder(connect=lambda: SimpleNamespace(cursor=lambda: Cur(tables), close=lambda: None))
    record, code = se.run(RouterProbeSettings.load(_settings(tmp_path)), rec.io(), dry_run=False, now=NOW)
    assert code == EXIT_FINDING and [f["key"] for f in record["findings"]] == ["zero_priced:openai/m-alpha"]
    import gzip
    payload = json.loads(gzip.decompress(next(iter(rec.objects.values()))))
    row = payload["spend_records"][0]
    assert row["consumer_key_hash_prefix"] == "a" * 12 and "metadata" not in row
    assert (row["callsite_id"], row["trace_id"]) == ("cs-1", "t1")


def test_group_served_by_its_fallback_is_a_traffic_finding():
    groups = {"low": ["openai/m-alpha", "openai/m-beta"]}
    rows = [{"model_group_requested": "low", "model_served": "openai/m-beta", "status": "success",
             "started_at": NOW.isoformat()}] * se.TRAFFIC_MIN_CALLS
    health = se.traffic_health(rows, groups, {}, NOW)
    assert health["groups"][0]["problems"] == ["fallback"]
    few = se.traffic_health(rows[:1], groups, {}, NOW)
    assert few["groups"][0]["verdict"] == "not_graded"


def test_settings_are_the_one_home_of_router_env(tmp_path):
    settings = RouterProbeSettings.load(_settings(tmp_path))
    settings.export_router_env()
    assert os.environ["KREPIS_LITELLM_PROXY_URL"] == "https://example.net:8443"
    with pytest.raises(ValueError):
        RouterProbeSettings.model_validate({**settings.model_dump(), "exec_context": "mars"})


def test_a_crash_never_exits_with_the_finding_code(tmp_path):
    """Units accept the finding code, so an uncaught error must not produce it."""
    script = tmp_path / "crash.py"
    script.write_text("raise RuntimeError('record not written')")
    assert subprocess.run([sys.executable, str(script)], capture_output=True, check=False).returncode != EXIT_FINDING
