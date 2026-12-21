"""krepis.router_probes: the three host CLIs, offline.

Every external system is a fake injected through ``HostIO``/``RouterIO``; no
test reaches a network, a database or a bucket.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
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
        return v, 200 if v == "servable" else 402
    return fd.RouterIO(list_models=lambda: offered if isinstance(offered, dict) else _offer(*offered), serve=serve)


def _offer(*ids):
    return {"object": "list", "data": [{"id": i} for i in ids]}


def _answers(status="ok", **call):
    """An API probe whose one call was answered."""
    return lambda mid, entry, exec_context: mp.ProbeResult(
        mid, "api", "api", status, calls=[{"measured": True, "status": status, **call}])


# --- exit 2: empty, malformed and partly unexaminable input, every CLI --------------------------

def _fd_case(registry, offered, verdicts=None):
    def run(tmp_path):
        rec = Recorder()
        code = fd.main(["--config", str(_settings(tmp_path, registry))], io=rec.io(),
                       router=_router(offered, verdicts or {}))
        assert [c["status"] for c in rec.checks] == ["error"]
        return code
    return run


def _publish_case(registry, **over):
    def run(tmp_path):
        rec = Recorder()
        code = host.main(["--config", str(_settings(tmp_path, registry, **over)), "publish"], io=rec.io(),
                         api=_answers())
        assert [c["status"] for c in rec.checks] == ["error"]
        return code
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
    """information_schema and table answers from *tables*: ``{name: [{column: value}, ...]}``."""

    def __init__(self, tables, columns=None):
        self.tables, self.columns, self.result = tables, columns or {}, []

    def execute(self, sql, params=None):
        if "information_schema" in sql:
            name = params[0]
            self.result = [(c,) for c in (self.columns.get(name, COLUMNS[name]) if name in self.tables else [])]
        else:
            cols = [c.strip('"') for c in sql[len("select "):sql.index(" from ")].split(", ")]
            self.result = [tuple(row[c] for c in cols) for row in self.tables[sql.rsplit('"', 2)[-2]]]

    def fetchall(self):
        return self.result


COLUMNS = {se.SPEND_TABLE: {*se.SPEND_FIELDS, *se.ATTRIBUTION_COLUMNS, "api_key"},
           se.TOKEN_TABLE: {*se.TOKEN_FIELDS, "token", "key_name"}}


def _utcnow():
    """LiteLLM stores its times without a zone."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _spend(**over):
    """One priced call an hour ago."""
    return {**{c: None for c in COLUMNS[se.SPEND_TABLE]}, "startTime": _utcnow() - timedelta(hours=1),
            "status": "success", "model_group": "low", "model": "openai/m-alpha", "spend": 0.5,
            "prompt_tokens": 600, "completion_tokens": 400, "total_tokens": 1000, **over}


KEYS = [{c: None for c in COLUMNS[se.TOKEN_TABLE]}]


def _export(tmp_path, spend, keys=KEYS, registry=REGISTRY, columns=None, now=None):
    """``(record, exit code, exported payload or None, recorder)``."""
    cur = Cur({k: v for k, v in ((se.SPEND_TABLE, spend), (se.TOKEN_TABLE, keys)) if v is not None}, columns)
    rec = Recorder(connect=lambda: SimpleNamespace(cursor=lambda: cur, close=lambda: None))
    record, code = se.run(RouterProbeSettings.load(_settings(tmp_path, registry)), rec.io(), dry_run=False, now=now)
    body = next(iter(rec.objects.values()), None)
    return record, code, json.loads(gzip.decompress(body)) if body else None, rec


def _export_case(spend, **kw):
    def run(tmp_path):
        record, code, payload, rec = _export(tmp_path, spend, **kw)
        assert (record["status"], [c["status"] for c in rec.checks], payload) == ("error", ["error"], None)
        return code
    return run


def _bad_config(module):
    def run(tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text(yaml.safe_dump({"region": "us-east-1"}))
        argv = ["--config", str(bad)] + (["publish"] if module is host else [])
        return module.main(argv, io=Recorder().io())
    return run


def _native_registry(*ids):
    return {**REGISTRY, "native_registry": {"models": [
        {"id": i, "status": "active", "execution_transport": "native"} for i in ids]}}


CASES_NOT_MEASURED = {
    "funded_depth/empty": _fd_case({"models": [], "model_groups": {}}, ["alpha"]),
    "funded_depth/malformed": _fd_case("- not a mapping\n", ["alpha"]),
    "funded_depth/row without id": _fd_case({**REGISTRY, "models": [*REGISTRY["models"], {"provider": "p"}]}, ["alpha"]),
    "funded_depth/group not a list": _fd_case({**REGISTRY, "model_groups": {"low": "alpha"}}, ["alpha"]),
    "funded_depth/offer empty": _fd_case(REGISTRY, []),
    "funded_depth/offer entry without id": _fd_case(REGISTRY, {"data": [{"id": "alpha"}, {"object": "model"}]}),
    "funded_depth/offer id not text": _fd_case(REGISTRY, {"data": [{"id": "alpha"}, {"id": 7}]}),
    "funded_depth/offer not a list": _fd_case(REGISTRY, {"error": "x"}),
    "funded_depth/partial": _fd_case(REGISTRY, ["alpha", "beta"], {"beta": TimeoutError("hung")}),
    "funded_depth/partial beside a finding": _fd_case(REGISTRY, ["alpha", "beta"],
                                                      {"alpha": "unfunded", "beta": TimeoutError("hung")}),
    "funded_depth/config": _bad_config(fd),
    "model_probe_publish/empty": _publish_case({"models": []}),
    "model_probe_publish/malformed": _publish_case("models: 3\n"),
    "model_probe_publish/malformed agents": _publish_case({**REGISTRY, "agent_registry": {"agents": []}}),
    "model_probe_publish/lane not run": _publish_case(REGISTRY, cli_lanes={"codex-sub": ["--json"]}),
    "model_probe_publish/target with no lane": _publish_case(_native_registry("native-a")),
    "model_probe_publish/lane named like a model": _publish_case(REGISTRY, skipped_lanes={"beta": "hidden"}),
    "model_probe_publish/config": _bad_config(host),
    "model_probe_agent/empty": _agent_case(None),
    "model_probe_agent/malformed": _agent_case("[1, 2]"),
    "model_probe_prepare/partial": _prepare_partial,
    "spend_export/table absent": _export_case(None),
    "spend_export/spend empty": _export_case([]),
    "spend_export/keys empty": _export_case([_spend()], keys=[]),
    "spend_export/registry malformed": _export_case([_spend()], registry="models: 3\n"),
    "spend_export/column gone": _export_case([_spend()], columns={se.TOKEN_TABLE: set(se.TOKEN_FIELDS) - {"expires"}}),
    "spend_export/bad timestamp": _export_case([_spend(), _spend(startTime="not a time")]),
    "spend_export/no call in window": _export_case([_spend(startTime=_utcnow() - timedelta(days=2))]),
    **{f"spend_export/no {column}": _export_case([_spend(), _spend(**{column: None})])
       for column in ("status", "model", "model_group", "spend", "prompt_tokens", "completion_tokens")},
    "spend_export/config": _bad_config(se),
}


@pytest.mark.parametrize("case", sorted(CASES_NOT_MEASURED))
def test_a_run_that_did_not_examine_all_its_input_never_exits_ok(case, tmp_path):
    assert CASES_NOT_MEASURED[case](tmp_path) == 2


# --- funded depth ------------------------------------------------------------------------------

def test_unfunded_entry_is_a_finding_alerts_and_lands_as_rows(tmp_path):
    rec = Recorder()
    settings = RouterProbeSettings.load(_settings(tmp_path))
    record, code = fd.run(settings, rec.io(), _router(["alpha", "beta", "low", "low-alpha", "chaos", "chaos_probe"],
                                                      {"beta": "unfunded", "chaos": "not_served"}),
                          dry_run=False, now=NOW)
    assert code == EXIT_FINDING and record["status"] == "attention"
    probed = sorted(e["model"] for e in record["entries"])
    assert probed == ["alpha", "beta"]  # aliases, deployment names, native_egress and other contexts are not owed
    assert {s["model"] for s in record["skipped"]} == {"low", "low-alpha", "chaos_probe", "credit"}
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


def test_a_model_named_like_a_group_member_is_probed_not_taken_for_an_alias(tmp_path):
    settings = RouterProbeSettings.load(_settings(tmp_path))
    record, code = fd.run(settings, Recorder().io(), _router(["alpha", "beta", "low-rogue"], {}), dry_run=False, now=NOW)
    assert "low-rogue" in [e["model"] for e in record["entries"]]
    assert record["coverage"]["offered_but_undeclared"] == ["low-rogue"] and code == EXIT_FINDING


def test_an_unmeasured_group_is_not_alerted_as_unable_to_serve(tmp_path):
    rec = Recorder()
    record, code = fd.run(RouterProbeSettings.load(_settings(tmp_path)), rec.io(),
                          _router(["alpha", "beta"], {"alpha": TimeoutError(), "beta": "unauthorized"}),
                          dry_run=False, now=NOW)
    assert (record["status"], code, rec.alerts) == ("error", 2, [])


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


def _message(text):
    return {"type": "item.completed", "item": {"type": "agent_message", "text": text}}


RIGHT = _events(_message("391"), {"type": "turn.completed", "usage": {"reasoning_output_tokens": 9}})


@pytest.mark.parametrize(("stdout", "measured", "reason"), [
    (b"", False, "stream_broken"),
    (_events(_message("391")), False, "stream_broken"),
    (b"not json\n", False, "stream_broken"),
    (_events(_message("392"), {"type": "turn.completed", "usage": {}}), True, "wrong_answer"),
    (_events({"type": "turn.failed"}), True, "agent_failed"),
    (RIGHT, True, None),
])
def test_codex_stream_is_graded_only_when_complete(stdout, measured, reason):
    graded = host.grade_codex_events(stdout)
    assert (graded["measured"], graded["reason"]) == (measured, reason)


class Native:
    """A native router client that counts what it was sent."""

    def __init__(self, text="391", error=None, refusal=None):
        self.text, self.error, self.refusal, self.sent = text, error, refusal, []

    def readiness(self):
        return SimpleNamespace(ready=self.refusal is None, reason=self.refusal)

    def submit(self, request_id, content):
        self.sent.append(request_id)
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.text)


class Lanes:
    """One host with a CLI lane, a native lane and a skipped one, driven through the CLI."""

    def __init__(self, tmp_path, registry=REGISTRY):
        lane = {"agent_id": "claude-sub", "client_root": str(tmp_path), "client": "pkg.mod:Client", "socket": "/x"}
        self.state = tmp_path / "state"
        self.cfg = _settings(tmp_path, registry, cli_lanes={"codex-sub": ["--json", "--sandbox", "read-only"]},
                             native_lane=lane, skipped_lanes={"cursor-sub": "runs through its own SDK"})

    def step(self, *argv, **kw):
        return host.main(["--config", str(self.cfg), *argv], **kw)

    def prepare(self):
        return self.step("prepare", resolve=lambda a: {"argv": ["codex", "exec", "-m", "x"], "prompt": "arg"})

    def agent(self, stdout=RIGHT):
        return self.step("agent", "codex-sub", run_cli=lambda argv, stdin: stdout)

    def native(self, client=None):
        return self.step("native", native=client or Native())

    def publish(self, api=_answers()):
        """``(exit code, check status, {id: result})``."""
        rec = Recorder()
        code = self.step("publish", io=rec.io(), api=api)
        check = rec.checks[0]
        return code, check["status"], {r["id"]: r for r in check["extra"].get("results", [])}


def test_a_cycle_runs_each_lane_once_and_publishes_it(tmp_path):
    lanes, seen = Lanes(tmp_path), []
    assert lanes.prepare() == 0
    assert lanes.step("agent", "codex-sub", run_cli=lambda a, s: seen.append((a, s)) or RIGHT) == 0
    assert seen[0][0][:5] == ["codex", "exec", "--json", "--sandbox", "read-only"] and seen[0][1] == b""
    assert lanes.native() == 0
    code, status, rows = lanes.publish()
    assert (code, status) == (EXIT_FINDING, "attention")  # the skipped target is reported, not owed
    assert {i: r["status"] for i, r in rows.items() if "sub" in i} == {
        "codex-sub": "ok", "claude-sub": "ok", "cursor-sub": "skipped"}
    assert rows["codex-sub"]["thinking"] == "observed"


def test_a_cycle_publishes_once(tmp_path):
    lanes = Lanes(tmp_path)
    assert (lanes.prepare(), lanes.agent(), lanes.native()) == (0, 0, 0)
    assert lanes.publish()[0] == EXIT_FINDING
    code, status, rows = lanes.publish()
    assert (code, status, rows["codex-sub"]["reason"]) == (2, "error", "cycle_missing")


def test_an_old_cycle_is_neither_sent_nor_published(tmp_path):
    lanes, client = Lanes(tmp_path), Native()
    settings = RouterProbeSettings.load(lanes.cfg)
    old = datetime.now(timezone.utc) - host.CYCLE_MAX_AGE - timedelta(minutes=1)
    host.prepare(settings, resolve=lambda a: {"argv": ["codex", "exec"], "prompt": "arg"}, now=old)
    host.run_lane(settings, "codex-sub", lambda q: host.grade_codex_events(RIGHT), now=old)
    assert lanes.native(client) == 2 and client.sent == []
    code, status, rows = lanes.publish()
    assert (code, status, rows["codex-sub"]["reason"]) == (2, "error", "cycle_missing")


@pytest.mark.parametrize("damage", [
    {"lane": "claude-sub"},
    {"cycle": "20261221T000000Z-" + "0" * 32},
    {"reason": "made up"},
    {"measured": False},
    {"elapsed_ms": None},
    {"result": {"id": "codex-sub", "calls": [{"status": "ok"}]}},
])
def test_a_result_not_bound_to_this_lane_and_cycle_is_unmeasured(tmp_path, damage):
    lanes = Lanes(tmp_path)
    assert (lanes.prepare(), lanes.agent(), lanes.native()) == (0, 0, 0)
    path = lanes.state / "results" / "codex-sub.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **damage}))
    code, status, rows = lanes.publish()
    assert (code, status, rows["codex-sub"]["status"]) == (2, "error", "unavailable")


@pytest.mark.parametrize(("client", "first"), [
    (Native(), 0), (Native(text="392"), EXIT_FINDING), (Native(error=TimeoutError("sent, no answer")), 2)])
def test_a_native_cycle_is_submitted_once_whatever_the_first_run_did(tmp_path, client, first):
    lanes = Lanes(tmp_path)
    assert lanes.prepare() == 0
    assert lanes.native(client) == first
    assert lanes.native(client) == 2 and len(client.sent) == 1
    lanes.agent()
    assert lanes.publish()[0] == (2 if first == 2 else EXIT_FINDING)  # the first run's result stands
    assert lanes.prepare() == 0 and lanes.native(client) == first and len(client.sent) == 2
    assert len(list((lanes.state / "results").glob("*.claude-sub.claim"))) == 1


def test_a_submit_killed_before_it_wrote_a_result_is_not_repeated(tmp_path):
    lanes, client = Lanes(tmp_path), Native(error=KeyboardInterrupt())
    assert lanes.prepare() == 0
    with pytest.raises(KeyboardInterrupt):
        lanes.native(client)
    assert lanes.native(client) == 2 and len(client.sent) == 1


@pytest.mark.parametrize("lane", ["no lane", "empty stream", "native refusal", "client preflight"])
def test_an_unmeasured_target_is_exit_2_beside_a_measured_finding(tmp_path, lane):
    lanes = Lanes(tmp_path, _native_registry("other-sub") if lane == "no lane" else REGISTRY)
    preflight = mp.ProbeResult("beta", "api", "api", "fail", reason="probe_configuration_invalid")
    wrong = _answers("fail", reason="wrong_answer")
    lanes.prepare()
    lanes.agent(b"" if lane == "empty stream" else RIGHT)
    lanes.native(Native(refusal="made_up_reason" if lane == "native refusal" else None))
    code, status, rows = lanes.publish(lambda mid, entry, exec_context: preflight
                                       if (mid, lane) == ("beta", "client preflight")
                                       else wrong(mid, entry, exec_context=exec_context))
    assert (code, status) == (2, "error") and rows["alpha"]["reason"] == "call_failed"


# --- no secret, body or exception text leaves the process --------------------------------------

SENTINEL = "sk-SENTINELSENTINELSENTINEL"
SENTINEL_TEXTS = (SENTINEL, SENTINEL[:8], SENTINEL[-4:], hashlib.sha256(SENTINEL.encode()).hexdigest()[:12])


class Leaky(Exception):
    """A driver or HTTP error that quotes a secret, as real ones do."""

    pgcode = "08006"

    def __init__(self):
        super().__init__(f"dsn=postgres://u:{SENTINEL}@h body={SENTINEL}")


def _raise(*_, **__):
    raise Leaky


def _leak_funded(tmp_path, rec):
    router = fd.RouterIO(list_models=lambda: _offer("alpha", "beta"), serve=_raise)
    fd.main(["--config", str(_settings(tmp_path))], io=rec.io(), router=router)
    fd.main(["--config", str(_settings(tmp_path))], io=rec.io(), router=fd.RouterIO(list_models=_raise, serve=_raise))


def _leak_model_probe(tmp_path, rec):
    lanes = Lanes(tmp_path)
    lanes.step("prepare", resolve=_raise)
    lanes.prepare()
    lanes.step("agent", "codex-sub", run_cli=_raise)
    lanes.native(Native(refusal=SENTINEL))
    lanes.step("publish", io=rec.io(), api=lambda mid, entry, exec_context: mp.ProbeResult(
        mid, "api", "api", "fail", calls=[mp._one_call(SimpleNamespace(complete=_raise), stream=False, max_tokens=9)]))


def _leak_export(tmp_path, rec):
    se.main(["--config", str(_settings(tmp_path))], io=rec.io())
    key = hashlib.sha256(SENTINEL.encode()).hexdigest()
    meta = json.dumps({"user_api_key_alias": "probe", "user_api_key": key})
    rows = [_spend(api_key=key, metadata=meta)]
    keys = [{**KEYS[0], "token": key, "key_name": f"sk-...{SENTINEL[-4:]}", "key_alias": "probe"}]
    _, code, payload, ok = _export(tmp_path, rows, keys)
    assert code == 0 and payload["spend_records"][0]["consumer"] == payload["consumer_records"][0]["consumer"] == "probe"
    rec.objects["export"] = json.dumps(payload).encode()
    rec.checks += ok.checks


def _leak_settings(tmp_path, rec):
    for module, argv in ((fd, []), (se, []), (host, ["publish"])):
        cfg = _settings(tmp_path, router_url=SENTINEL, **{SENTINEL: 1})
        assert module.main(["--config", str(cfg), *argv], io=rec.io()) == 2


@pytest.mark.parametrize("leak", [_leak_funded, _leak_model_probe, _leak_export, _leak_settings])
def test_no_secret_reaches_a_log_row_artifact_check_or_state_file(tmp_path, leak, caplog, capsys):
    caplog.set_level("INFO")
    rec = Recorder(connect=_raise)
    leak(tmp_path, rec)
    state = "".join(p.read_text() for p in (tmp_path / "state").rglob("*") if p.is_file())
    out = "".join([caplog.text, *capsys.readouterr(), repr((rec.objects, rec.checks, rec.alerts, rec.sql)), state])
    assert ("router_url" if leak is _leak_settings else "Leaky") in out  # the cause is still named
    assert [t for t in SENTINEL_TEXTS if t in out] == []


# --- spend export ------------------------------------------------------------------------------

def test_a_zero_priced_call_is_found_beside_paid_ones_and_attributed(tmp_path):
    zero = _spend(spend=0, metadata=json.dumps({"spend_logs_metadata": {"trace_id": "t1"}}),
                  request_tags=["callsite:cs-1"])
    cached = _spend(spend=0, cache_hit="True", model="openai/m-alpha")
    record, code, payload, _ = _export(tmp_path, [zero, _spend(), cached])
    assert code == EXIT_FINDING and [f["key"] for f in record["findings"]] == ["zero_priced:openai/m-alpha"]
    assert payload["pricing_findings"][0]["calls"] == 1
    row = payload["spend_records"][0]
    assert "metadata" not in row and (row["callsite_id"], row["trace_id"]) == ("cs-1", "t1")


def test_both_grades_use_only_the_last_24_hours(tmp_path):
    old = [_spend(startTime=_utcnow() - timedelta(hours=30), spend=0, model="openai/m-beta")] * 20
    record, code, payload, _ = _export(tmp_path, [*old, _spend()])
    assert (code, record["findings"], payload["traffic_health"]["calls"]) == (0, [], 1)
    assert len(payload["spend_records"]) == 21  # the export itself is the whole table


def test_group_served_by_its_fallback_is_a_traffic_finding(tmp_path):
    _, code, payload, _ = _export(tmp_path, [_spend(model="openai/m-beta")] * se.TRAFFIC_MIN_CALLS)
    assert code == EXIT_FINDING and payload["traffic_health"]["groups"][0]["problems"] == ["fallback"]
    _, code, payload, _ = _export(tmp_path, [_spend(model="openai/m-beta")])
    assert code == 0 and payload["traffic_health"]["groups"][0]["verdict"] == "not_graded"


def test_an_excluded_first_member_is_not_the_primary(tmp_path):
    models = [{**REGISTRY["models"][0], "status": "deprecated"}, *REGISTRY["models"][1:]]
    _, code, payload, _ = _export(tmp_path, [_spend(model="openai/m-beta")] * se.TRAFFIC_MIN_CALLS,
                                  registry={**REGISTRY, "models": models})
    group = payload["traffic_health"]["groups"][0]
    assert (code, group["primary"], group["verdict"]) == (0, "openai/m-beta", "ok")


def test_settings_are_the_one_home_of_router_env(tmp_path):
    settings = RouterProbeSettings.load(_settings(tmp_path))
    settings.export_router_env()
    assert os.environ["KREPIS_LITELLM_PROXY_URL"] == "https://example.net:8443"
    for bad in ({"exec_context": "mars"}, {"cli_lanes": {"a": ()}, "skipped_lanes": {"a": "why"}}):
        with pytest.raises(ValueError):
            RouterProbeSettings.model_validate({**settings.model_dump(), **bad})


def test_a_crash_never_exits_with_the_finding_code(tmp_path):
    """Units accept the finding code, so an uncaught error must not produce it."""
    script = tmp_path / "crash.py"
    script.write_text("raise RuntimeError('record not written')")
    assert subprocess.run([sys.executable, str(script)], capture_output=True, check=False).returncode != EXIT_FINDING
