"""krepis.router_probes: the host CLIs, offline.

Every external system is a fake injected through ``HostIO``/``RouterIO``; no
test reaches a network, a database or a bucket. ``declared_routes`` runs the real
router client and SDK against servers on this host.
"""
from __future__ import annotations

import dataclasses
import gzip
import hashlib
import itertools
import json
import logging
import os
import sys
import threading
import tracemalloc
import urllib.request
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from krepis import alerts
from krepis import model_probe as mp
from krepis.llm_config import PROVIDER_REGISTRY
from krepis.router_probes import _common
from krepis.router_probes import declared_routes as dr
from krepis.router_probes import funded_depth as fd
from krepis.router_probes import model_probe_host as host
from krepis.router_probes import spend_export as se
from krepis.router_probes._common import Account, HostIO, live_io
from krepis.router_probes.settings import RouterProbeSettings
from tests.test_alerts import fake_boto3_with_s3  # noqa: F401 - the alert library's own fake of its stores

EXIT_FINDING = 3

NOW = datetime(2026, 12, 21, 11, 30, tzinfo=timezone.utc)

REGISTRY = {
    "schema_version": 1,
    "models": [
        {"id": "alpha", "provider": "p1", "model": "m-alpha", "route": "direct", "status": "active",
         "reachable_from": ["ec2"], "cost_per_1m_input": 1.0, "cost_per_1m_output": 2.0},
        {"id": "beta", "provider": "p2", "model": "m-beta", "route": "direct", "status": "active",
         "reachable_from": ["ec2"], "cost_per_1m_input": 1.0, "cost_per_1m_output": 2.0},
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
    for module in (dr, fd, host, se):  # it replaces every handler, pytest's included
        monkeypatch.setattr(module, "start_logging", lambda own: None)
    monkeypatch.setattr(fd, "CONFIRM_AFTER_S", 0)


class Recorder:
    """A HostIO whose every call is kept for assertions."""

    def __init__(self, connect=None):
        self.objects, self.checks, self.alerts, self.sql, self.rows = {}, [], [], [], {}
        self._connect = connect

    def io(self) -> HostIO:
        return HostIO(connect=self._connect or self._db, put_object=self._put, publish_check=self._check,
                      alert=self._alert, get_secret=lambda name: "k")

    def _db(self):
        sql, table, pending = self.sql, self.rows, {}

        class Cursor:
            rowcount = 0

            def execute(self, q, p=None):
                sql.append((q, p))
                self.rowcount = q.count("(%s")
                if self.rowcount:  # the store's upsert: one row per (run_id, model)
                    assert "ON CONFLICT (run_id, model) DO UPDATE SET" in q
                    width = len(p) // self.rowcount
                    pending.update({tuple(p[i:i + 2]): p[i + 2:i + width] for i in range(0, len(p), width)})

        class Conn:
            def cursor(self):
                return Cursor()

            def commit(self):
                table.update(pending)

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
           "spend_export_prefix": "spend", "router_calls_table": "x.call", "state_dir": str(tmp_path / "state"), "request_timeout_s": 5,
           **over}
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump({"router_probes": doc}))
    lanes = [*over.get("cli_lanes", {}), *([over["native_lane"]["agent_id"]] if "native_lane" in over else [])]
    for name in ("requests", "results", "spend", *(f"results/{lane}" for lane in lanes)):
        (tmp_path / "state" / name).mkdir(parents=True, exist_ok=True, mode=0o755)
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
    return lambda mid, exec_context: mp.ProbeResult(
        mid, "api", "api", status, calls=[{"measured": True, "status": status, **call}])


ALL_OK = _answers()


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
        rec, cfg = Recorder(), str(_settings(tmp_path, registry, **over))
        host.main(["--config", cfg, "prepare"], resolve=lambda a: {"argv": ["codex", "exec"], "prompt": "arg"})
        code = host.main(["--config", cfg, "publish"], io=rec.io(), api=_answers())
        assert [c["status"] for c in rec.checks] == ["error"]
        return code
    return run


def _agent_case(request):
    def run(tmp_path):
        cfg = _settings(tmp_path, cli_lanes={"codex-sub": ["--json"]})
        if request is not None:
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


LATEST = datetime.max.replace(tzinfo=timezone.utc)


class Cur:
    """A connection to the table of the router's calls: *rows*, or None when it is absent. *newest* starts the newest call."""

    def __init__(self, rows, newest=LATEST):
        self.rows, self.newest, self.result = rows, newest, None

    def connection(self):
        return SimpleNamespace(cursor=lambda name: self, close=lambda: None)

    def close(self):
        pass

    def execute(self, sql):
        assert sql.endswith(" from x.call")
        if self.rows is None:
            raise Leaky
        cols = sql[len("select "):-len(" from x.call")].split(", ")
        self.result = iter([(self.newest,)]) if cols == ["max(started_at)"] else (tuple(row[c] for c in cols) for row in self.rows)

    def __iter__(self):
        return self.result


#: What ``krepis.router_calls`` makes of rows that the deployed LiteLLM built for real requests.
#: ``tests/test_router_calls.py`` keeps the file equal to that; litellm_spend_rows.json says how those were captured.
FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "router_call_rows.json").read_text())
CAPTURED, CALLER_TEXT = FIXTURE["rows"], FIXTURE["caller_text"]


YESTERDAY = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)


def _spend(kind="served", asked=None, **over):
    """A captured call, moved to the last closed day; *asked* for that name."""
    return {**CAPTURED[kind], "started_at": YESTERDAY, **({"group_asked": asked} if asked else {}), **over}


def _export(tmp_path, spend, registry=REGISTRY, now=NOW, rec=None, probe_consumer=None, **table):
    """``(payload, exit code, {finding key: detail}, recorder)``."""
    cur = Cur(spend, **table)
    rec = rec or Recorder()
    io = dataclasses.replace(rec.io(), connect=cur.connection)
    settings = _settings(tmp_path, registry, probe_consumer=probe_consumer)
    code = se.run(RouterProbeSettings.load(settings), io, dry_run=False, now=now)
    payload = json.loads(gzip.decompress([*rec.objects.values()][-1])) if rec.objects else {}
    return payload, code, {f["key"]: f["detail"] for c in rec.checks[-1:] for f in c["findings"]}, rec


def _export_case(spend, **kw):
    def run(tmp_path):
        _, code, _, rec = _export(tmp_path, spend, **kw)
        assert [c["status"] for c in rec.checks] == ["error"]
        return code
    return run


def _bad_config(module):
    def run(tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text(yaml.safe_dump({"router_probes": {"region": "us-east-1"}}))
        argv = ["--config", str(bad)] + (["publish"] if module is host else [])
        return module.main(argv, io=Recorder().io())
    return run


def _native_registry(*rows):
    rows = [r if isinstance(r, dict) else {"id": r, "status": "active", "execution_transport": "native"} for r in rows]
    return {**REGISTRY, "native_registry": {"models": rows, "model_groups": {"n": [r.get("id") for r in rows]}}}


#: Nothing here can be measured: every row is reachable from somewhere else, and the only group fails by design.
NOTHING_HERE = {"schema_version": 1, "models": [{**REGISTRY["models"][3], "reachable_from": ["laptop"]}],
                "model_groups": {"chaos_probe": ["chaos"]}}


def _without_groups():
    return {k: v for k, v in REGISTRY.items() if k != "model_groups"}


#: One defect each, that every CLI must refuse to grade around.
BAD_REGISTRIES = {
    "no models": {"models": [], "model_groups": {}},
    "models not a list": "models: 3\n",
    "not a mapping": "- x\n",
    "row without id": {**REGISTRY, "models": [*REGISTRY["models"], {"provider": "p"}]},
    "duplicate id": {**REGISTRY, "models": [*REGISTRY["models"], {**REGISTRY["models"][0], "status": "deprecated"}]},
    "no groups": _without_groups(),
    "empty groups": {**REGISTRY, "model_groups": {}},
    "empty group": {**REGISTRY, "model_groups": {"low": []}},
    "group not a list": {**REGISTRY, "model_groups": {"low": "alpha"}},
    "group of unknown model": {**REGISTRY, "model_groups": {"low": ["alpha", "nobody"]}},
}
NATIVE = {"id": "nat", "status": "active", "execution_transport": "native"}

CASES_NOT_MEASURED = {
    **{f"{cli}/registry: {defect}": case(registry) for defect, registry in BAD_REGISTRIES.items() for cli, case in {
        "funded_depth": lambda reg: _fd_case(reg, ["alpha", "beta"]),
        "model_probe_publish": _publish_case,
        "spend_export": lambda reg: _export_case([_spend()], registry=reg)}.items()},
    "funded_depth/nothing to measure": _fd_case(NOTHING_HERE, ["chaos_probe"]),
    "model_probe_publish/nothing to measure": _publish_case(NOTHING_HERE),
    "funded_depth/offer id that names a group's item": _fd_case(REGISTRY, ["alpha", "group:low"]),
    "funded_depth/offer empty": _fd_case(REGISTRY, []),
    "funded_depth/offer entry without id": _fd_case(REGISTRY, {"data": [{"id": "alpha"}, {"object": "model"}]}),
    "funded_depth/offer id not text": _fd_case(REGISTRY, {"data": [{"id": "alpha"}, {"id": 7}]}),
    "funded_depth/offer not a list": _fd_case(REGISTRY, {"error": "x"}),
    "funded_depth/partial": _fd_case(REGISTRY, ["alpha", "beta"], {"beta": TimeoutError("hung")}),
    "funded_depth/partial beside a finding": _fd_case(REGISTRY, ["alpha", "beta"],
                                                      {"alpha": "unfunded", "beta": TimeoutError("hung")}),
    "funded_depth/config": _bad_config(fd),
    "model_probe_publish/agents malformed": _publish_case({**REGISTRY, "agent_registry": {"agents": []}}),
    "model_probe_publish/native empty": _publish_case(_native_registry()),
    "model_probe_publish/native row without id": _publish_case(_native_registry({**NATIVE, "id": None})),
    "model_probe_publish/native row not native": _publish_case(_native_registry({"id": "nat", "status": "active"})),
    "model_probe_publish/native row hidden by a duplicate": _publish_case(
        _native_registry(NATIVE, {**NATIVE, "status": "deprecated"})),
    "model_probe_publish/native target with no lane": _publish_case(_native_registry(NATIVE)),
    "model_probe_publish/lane not run": _publish_case(REGISTRY, cli_lanes={"codex-sub": ["--json"]}),
    "model_probe_publish/lane named like a model": _publish_case(REGISTRY, skipped_lanes={"beta": "hidden"}),
    "model_probe_publish/config": _bad_config(host),
    "model_probe_agent/empty": _agent_case(None),
    "model_probe_agent/malformed": _agent_case("[1, 2]"),
    "model_probe_prepare/partial": _prepare_partial,
    "spend_export/table absent": _export_case(None),
    "spend_export/spend empty": _export_case([], newest=None),
    "spend_export/copy stopped within the day": _export_case([_spend()], newest=YESTERDAY),
    "spend_export/no call that day": _export_case([_spend(started_at=YESTERDAY - timedelta(days=1))]),
    "spend_export/served under an unrouted name": _export_case([_spend(), _spend(asked="nobody")]),
    "spend_export/unknown served model": _export_case([_spend(), _spend(model="openai/unknown-x")]),
    "spend_export/no price card": _export_case([_spend(), _spend(model="openai/m-chaos")]),
    **{f"spend_export/no {column}": _export_case([_spend(), _spend(**{column: None})])
       for column in ("status", "model", "spend_usd", "input_tokens", "output_tokens")},
    **{f"spend_export/no word on {what}": _export_case([_spend(), _spend("fallback_served", **{column: None})]) for what, column in {
        "a fallback": "fallbacks", "which group a fallback answered for": "group_asked"}.items()},
    "spend_export/spend not finite": _export_case([_spend(), _spend(spend_usd=float("inf"))]),
    "spend_export/a zoned time of the next UTC day": _export_case(
        [_spend(started_at=YESTERDAY.replace(hour=23, tzinfo=timezone(timedelta(hours=-5))))]),
    "spend_export/config": _bad_config(se),
}


#: Something else was measured in these: the check is red, and the job did its work.
PARTLY = {"funded_depth/partial", "funded_depth/partial beside a finding", "model_probe_prepare/partial",
          "model_probe_publish/native target with no lane", "model_probe_publish/lane not run"}


@pytest.mark.parametrize("case", sorted(CASES_NOT_MEASURED))
def test_a_run_that_did_not_examine_all_its_input_never_exits_ok(case, tmp_path):
    assert CASES_NOT_MEASURED[case](tmp_path) == (EXIT_FINDING if case in PARTLY else 2)


def _run_cli(cli, tmp_path, rec):
    """One healthy run of *cli* against *rec*."""
    if cli == "funded_depth":
        return fd.main(["--config", str(_settings(tmp_path))], io=rec.io(), router=_router(["alpha", "beta"], {}))
    if cli == "model_probe":
        assert host.main(["--config", str(_settings(tmp_path)), "prepare"]) == 0
        return host.main(["--config", str(_settings(tmp_path)), "publish"], io=rec.io(), api=_answers())
    return _export(tmp_path, [_spend()], rec=rec)[1]


CLIS = ("funded_depth", "model_probe", "spend_export")


@pytest.mark.parametrize("cli", CLIS)
def test_a_healthy_run_is_ok_and_says_what_it_covered(cli, tmp_path):
    rec = Recorder()
    assert _run_cli(cli, tmp_path, rec) == 0
    coverage = rec.checks[0]["extra"]["coverage"]
    assert rec.checks[0]["status"] == "ok" and coverage["owed"] == coverage["ok"] > 0 and rec.alerts == []


@pytest.mark.parametrize(("cli", "broken"), [
    *((cli, "publish_check") for cli in CLIS), ("funded_depth", "put_object"), ("spend_export", "put_object"),
    *((cli, broken) for cli in ("funded_depth", "model_probe") for broken in ("connect", "insert"))])
def test_a_result_that_did_not_reach_a_store_is_not_ok(cli, broken, tmp_path, caplog):
    caplog.set_level("INFO")
    rec = Recorder()
    if broken == "insert":  # the store took none of the rows
        rec._connect = lambda: SimpleNamespace(cursor=lambda: SimpleNamespace(execute=lambda *a: None, rowcount=0),
                                               commit=lambda: None, rollback=lambda: None, close=lambda: None)
    good = rec.io()
    rec.io = lambda: good if broken == "insert" else dataclasses.replace(good, **{broken: _raise})
    assert _run_cli(cli, tmp_path, rec) == 2
    end = json.loads(caplog.messages[-1])
    assert (end["outcome"], end["check_published"]) == ("error", broken != "publish_check")


@pytest.mark.parametrize(("confirmed", "code"), [("a-uri", 0), (None, 2)])
def test_a_check_the_store_did_not_confirm_is_not_published(tmp_path, monkeypatch, confirmed, code):
    """The fleet check library never raises: it returns None when nothing was written."""
    monkeypatch.setitem(sys.modules, "nousergon_lib.fleet_check_result",
                        SimpleNamespace(build=lambda **kw: kw, emit=lambda envelope: confirmed))
    rec, live = Recorder(), live_io(RouterProbeSettings.load(_settings(tmp_path)), "x")
    io = dataclasses.replace(rec.io(), publish_check=live.publish_check)
    assert fd.main(["--config", str(_settings(tmp_path))], io=io, router=_router(["alpha", "beta"], {})) == code


@pytest.mark.parametrize(("sent", "delivered"), [
    ({"sns": True, "tier": "page"}, True),
    ({"sns": True, "tier": "notify-silent"}, False),  # that topic has no reader
    ({"telegram": True}, True),
    ({"digest": True}, True),
    ({"digest": False}, False),
    ({"telegram": True, "tier": "tracked-only"}, False),  # the library's ok for a message it did not send
    ({"telegram": True, "tier": "tracked-only", "taken_down": True}, True),  # a person closed this kind
    ({"dedup_skipped": True, "tier": "page"}, True),
    ({"dedup_skipped": True, "tier": "tracked-only"}, False),
    ({"sns": True, "chat_cooldown_held": True}, False),  # a claim, maybe of a run that died sending
    ({"event_emitted": True}, False),
    ({"event_emitted": True, "tier": "tracked-only", "no_action_held": True}, False),  # held back at run time
])
def test_an_alert_no_person_can_read_is_not_delivered(tmp_path, monkeypatch, sent, delivered):
    result = alerts.PublishResult(**{k: alerts.ChannelResult(ok=v) if k in ("sns", "telegram", "digest") else v
                                     for k, v in sent.items()})
    monkeypatch.setattr(alerts, "publish", lambda *a, **k: result)
    monkeypatch.setattr(alerts.alert_tiers, "resolve_tier", lambda *a: alerts.alert_tiers.TierDecision(tier="page", reason="r"))
    account = Account(logging.getLogger("t"), "r")
    live = live_io(RouterProbeSettings.load(_settings(tmp_path)), "x")
    account.deliver("alert", lambda: live.alert("m", impact="i", auto_fix="f", action="a", severity="warning",
                                                source="s", condition="k", details_url=None))
    assert account.coverage["unmeasured"].get("delivery of alert") == (
        None if delivered else "no channel a person reads accepted the alert")


class _Tomorrow(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime.now(tz) + timedelta(days=1)


def _real_publisher(monkeypatch, boto3, chat, tier):
    monkeypatch.setenv("ALPHA_ENGINE_ALLOW_TEST_ALERTS", "1")
    monkeypatch.setitem(sys.modules, "boto3", boto3)
    monkeypatch.setattr(alerts, "_publish_telegram", chat)
    monkeypatch.setattr(alerts, "_resolve_log_chat", lambda: (None, None))
    monkeypatch.setattr(alerts, "_muted_topic_arn", lambda arn: "muted")
    monkeypatch.setattr(alerts.fleet_events, "emit_alert_event", lambda **_: True)
    monkeypatch.setattr(alerts.alert_tiers, "resolve_tier",
                        lambda *a, **k: alerts.alert_tiers.TierDecision(tier=tier(), reason="r"))


@pytest.mark.send_gate
@pytest.mark.parametrize(("send", "event_up", "code"), [
    ("stored", True, EXIT_FINDING),
    ("stored", False, 2),
    ("page", True, EXIT_FINDING),
])
def test_a_stored_alert_fails_the_job_even_when_recorded(
        tmp_path, monkeypatch, fake_boto3_with_s3, send, event_up, code):  # noqa: F811
    source = "probe"
    index = tmp_path / "alert_send.json"
    index.write_text(json.dumps({"schema_version": 1, "kinds": {source: {"send": send}}}), encoding="utf-8")
    monkeypatch.setenv(alerts.alert_send.INDEX_ENV, str(index))
    fake, _, sns, _, _ = fake_boto3_with_s3
    sent, events = [], []
    _real_publisher(monkeypatch, fake,
                    lambda text, **_: sent.append(text) or alerts.ChannelResult(ok=True),
                    lambda: "page" if send == "stored" else "tracked-only")

    def emit(**event):
        if event_up:
            events.append(event)
        return event_up

    monkeypatch.setattr(alerts.fleet_events, "emit_alert_event", emit)
    account = Account(logging.getLogger("t"), "r", ["x"])
    account.find("x", "bad", failing=True)
    settings = RouterProbeSettings.load(_settings(tmp_path))
    rec = Recorder()
    io = dataclasses.replace(rec.io(), alert=live_io(settings, "x").alert)
    assert account.finish(io, check_id=source, label="Probe", notice=_common.Notice("i", "a", "f")) == code
    assert len(sent) == (send == "page")
    assert [c.kwargs["TopicArn"] == "muted" for c in sns.publish.call_args_list] == [send == "stored"]
    if event_up:
        assert len(events) == 1 and events[0]["source"] == source and events[0]["send"] == send
        assert (events[0]["dedup_key"] is None) == (send == "stored")
    else:
        assert not events and "the alert log did not take the alert" in rec.checks[0]["summary"]


@pytest.mark.no_action_gate
def test_a_long_alert_still_tells_its_reader_what_to_do(tmp_path, monkeypatch, fake_boto3_with_s3):  # noqa: F811
    """Through the real publisher, which cuts a chat message that links to a page."""
    sent = []
    _real_publisher(monkeypatch, fake_boto3_with_s3[0],
                    lambda text, **_: sent.append(text) or alerts.ChannelResult(ok=True, detail="x"), lambda: "page")
    settings = RouterProbeSettings.load(_settings(tmp_path, details_url="https://example.net/router"))
    account = Account(logging.getLogger("t"), "r", ["x", "y"])
    for item in ("x", "y"):
        account.find(item, "d" * 200, failing=True)
    io = dataclasses.replace(Recorder().io(), alert=live_io(settings, "x").alert)
    assert account.finish(io, check_id="p", label="Probe", notice=_common.Notice("i", "a", "f")) == EXIT_FINDING
    headline, *lines = sent[0].splitlines()
    assert headline.startswith("[WARNING] p: Probe: x (ddd") and headline.endswith("\u2026")
    assert lines == ["*Impact:* i", "*Auto-fix:* f", "*You:* a", "Details on console: https://example.net/router"]


@pytest.mark.chat_cooldown
@pytest.mark.no_action_gate
@pytest.mark.parametrize(("tier", "topic_up", "codes", "chats", "pages"), [
    ("page", True, [3, 3, 3, 3], [0, 0, 1, 1], 1),  # the page topic has a reader, so the first run did tell someone
    ("page", False, [2, 2, 3, 3], [0, 0, 1, 1], 0),
    ("notify-silent", True, [2, 2, 3, 3], [0, 0, 1, 1], 0),
    ("tracked-only", True, [2, 2, 3, 3], [0, 0, 0, 0], 0),  # declared so: the alert log is all it asked for
])
def test_an_alert_the_chat_missed_is_sent_by_the_next_run_once_and_again_the_next_day(
        tmp_path, monkeypatch, fake_boto3_with_s3, tier, topic_up, codes, chats, pages):  # noqa: F811
    """Through the real publisher: the chat and the alert log are down for the first two runs."""
    fake, _, sns, _, _ = fake_boto3_with_s3
    chat_up, sent, seen = [False], [], []

    def chat(text, **_):
        sent.extend([text] * chat_up[0])
        return alerts.ChannelResult(ok=chat_up[0], detail="x")
    declared = [tier]
    _real_publisher(monkeypatch, fake, chat, lambda: declared[0])
    monkeypatch.setattr(alerts.fleet_events, "emit_alert_event", lambda **_: chat_up[0])
    if not topic_up:
        sns.publish.side_effect = RuntimeError("down")
    settings = RouterProbeSettings.load(_settings(tmp_path))
    live = live_io(settings, "x")

    def run():
        io = dataclasses.replace(Recorder().io(), alert=live.alert)
        code = fd.run(settings, io, _router(["alpha", "beta"], {"beta": "unfunded"}), dry_run=False)[1]
        seen.append(len(sent))
        chat_up[0] = len(seen) > 1
        return code
    paged = lambda: sum(c.kwargs["TopicArn"] != "muted" for c in sns.publish.call_args_list) if topic_up else 0
    assert ([run() for _ in range(4)], seen, paged()) == (codes, chats, pages)
    if tier == "tracked-only":  # told once the tier says so, the same day
        declared[0] = "page"
        assert (run(), seen[-1], paged()) == (EXIT_FINDING, 1, 1)
        return
    monkeypatch.setattr(_common, "datetime", _Tomorrow)
    assert (run(), seen[-1], paged()) == (codes[-1], 2 * chats[-1], 2 * pages)


@pytest.mark.chat_cooldown
@pytest.mark.no_action_gate
def test_an_alert_whose_run_was_killed_while_sending_is_not_delivered_until_a_later_run_sends_it(
        tmp_path, monkeypatch, fake_boto3_with_s3):  # noqa: F811
    """Through the real publisher. A kill runs no cleanup, so the dead run's claim on the chat stays."""
    now, dead, sent = [datetime(2026, 12, 21, 20, tzinfo=timezone.utc)], [True], []

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now[0].astimezone(tz) if tz else now[0].replace(tzinfo=None)

    def chat(text, **_):
        if dead[0]:
            raise KeyboardInterrupt
        sent.append(text)
        return alerts.ChannelResult(ok=True, detail="x")

    def claim(*a, **k):
        *lease, release = real_claim(*a, **k)
        return (*lease, (lambda ok: None) if dead[0] else release)
    real_claim = alerts._dedup.claim_chat_marker
    _real_publisher(monkeypatch, fake_boto3_with_s3[0], chat, lambda: "notify-silent")
    monkeypatch.setattr(alerts._dedup, "claim_chat_marker", claim)
    monkeypatch.setattr(alerts._dedup, "datetime", Clock)
    monkeypatch.setattr(_common, "datetime", Clock)
    settings = RouterProbeSettings.load(_settings(tmp_path))
    io = dataclasses.replace(Recorder().io(), alert=live_io(settings, "x").alert)

    def run():
        return fd.run(settings, io, _router(["alpha", "beta"], {"beta": "unfunded"}), dry_run=False)[1]
    with pytest.raises(KeyboardInterrupt):
        run()
    dead[0] = False
    now[0] += timedelta(minutes=1)
    assert (run(), sent) == (2, [])
    now[0] += timedelta(minutes=6)
    assert (run(), len(sent)) == (EXIT_FINDING, 1)


@pytest.mark.parametrize("cli", ["funded_depth", "spend_export"])
def test_a_dry_run_writes_nothing_and_logs_no_error(cli, tmp_path, caplog):
    caplog.set_level("INFO")
    cfg, rec = str(_settings(tmp_path)), Recorder()
    if cli == "funded_depth":
        code = fd.main(["--config", cfg, "--dry-run"], io=rec.io(), router=_router(["alpha", "beta"], {"beta": "unfunded"}))
    else:
        cur = Cur([_spend()])
        io = dataclasses.replace(rec.io(), connect=cur.connection)
        code = se.run(RouterProbeSettings.load(Path(cfg)), io, dry_run=True, now=NOW)
    found = EXIT_FINDING if cli == "funded_depth" else 0  # a finding that a real run would alert
    assert (code, rec.objects, rec.checks, rec.alerts, rec.sql) == (found, {}, [], [], [])
    assert "error" not in caplog.text and list((tmp_path / "state" / "spend").iterdir()) == []


# --- the account -------------------------------------------------------------------------------

def _account(owed, act):
    account = Account(logging.getLogger("t"), "r", owed)
    act(account)
    return account.status, account.finish()


@pytest.mark.parametrize(("owed", "act", "expected"), [
    ([], lambda a: None, ("error", 2)),
    (["x"], lambda a: None, ("error", 2)),
    (["x"], lambda a: a.ok("x"), ("ok", 0)),
    (["x"], lambda a: a.find("x", "d"), ("attention", 3)),
    (["x"], lambda a: a.find("x", "d", failing=True), ("error", 3)),
    (["x", "y"], lambda a: a.find("x", "d"), ("error", 3)),
    (["x", "y"], lambda a: (a.ok("x"), a.unmeasured("y", "why")), ("error", 3)),
    (["x", "y"], lambda a: (a.unmeasured("x", "why"), a.unmeasured("y", "why")), ("error", 2)),
    ([], lambda a: a.deliver("rows", lambda: None), ("error", 2)),
    (["x"], lambda a: (a.ok("x"), a.deliver("rows", lambda: None)), ("ok", 0)),
    (["x"], lambda a: (a.find("x", "d"), a.deliver("rows", _raise)), ("error", 2)),
    ([], lambda a: a.tally("n", read=3, graded=3, ungraded={}), ("ok", 0)),
    ([], lambda a: a.tally("n", read=0, graded=0, ungraded={}), ("error", 2)),
    ([], lambda a: a.tally("n", read=3, graded=2, ungraded={"why": 1}), ("error", 2)),
    ([], lambda a: a.tally("n", read=3, graded=2, ungraded={}), ("error", 2)),
])
def test_only_what_every_owed_item_came_to_decides_status_and_exit(owed, act, expected):
    assert _account(owed, act) == expected


@pytest.mark.parametrize(("act", "code", "alerted"), [
    (lambda a: (a.find("x", "d", failing=True), a.ok("y")), 3, "p:WARNING:x"),
    (lambda a: (a.find("x", "d", condition="lasting"), a.find("y", "d")), 3, "p:WARNING:lasting"),
    (lambda a: (a.find("x", "d"), a.ok("y")), 3, None),
    (lambda a: a.find("x", "d", failing=True), 3, "p:WARNING:x"),  # and y was not measured
    (lambda a: a.find("x", "d"), 3, None),
    (lambda a: (a.unmeasured("x", "d", condition="lasting"), a.ok("y")), 3, "p:WARNING:lasting"),
    (lambda a: (a.unmeasured("x", "d", condition="lasting"), a.unmeasured("y", "d")), 2, None),  # the failed job tells it
])
def test_a_failure_is_told_to_a_person_whatever_its_unit_makes_of_the_exit_code(act, code, alerted):
    rec, account = Recorder(), Account(logging.getLogger("t"), "r", ["x", "y"])
    act(account)
    assert account.finish(rec.io(), check_id="p", label="Probe") == code
    assert [kw["condition"] for _, kw in rec.alerts] == ([alerted] if alerted else [])
    for text, kw in rec.alerts:
        assert text == "Probe: x (d)." and kw["impact"]
        assert alerts.declares_operator_action(text, kw["action"])  # the library keeps an alert without one off the chat


def test_an_alert_that_was_not_delivered_fails_the_run_and_shows_on_its_check():
    rec, account = Recorder(), Account(logging.getLogger("t"), "r", ["x"])
    account.find("x", "d", failing=True)
    assert account.finish(dataclasses.replace(rec.io(), alert=_raise), check_id="p") == 2
    assert "delivery of alert" in rec.checks[0]["extra"]["coverage"]["unmeasured"]


@pytest.mark.parametrize("act", [lambda a: (a.ok("x"), a.find("x", "d")), lambda a: a.ok("not owed"), lambda a: a.owe("x")])
def test_an_item_is_owed_once_and_ends_once(act):
    with pytest.raises((KeyError, ValueError)):
        _account(["x"], act)


# --- funded depth ------------------------------------------------------------------------------

def _funded(tmp_path, offered, verdicts, **over):
    rec = Recorder()
    record, code = fd.run(RouterProbeSettings.load(_settings(tmp_path, **over)), rec.io(), _router(offered, verdicts),
                          dry_run=False, now=NOW)
    return record, code, rec


@pytest.mark.parametrize(("needed", "found"), [(1, {"beta"}), (2, {"beta", "group:low"})])
def test_a_group_with_fewer_providers_than_the_operator_asked_for_goes_unseen(tmp_path, needed, found):
    _, _, rec = _funded(tmp_path, ["alpha", "beta", "chaos"], {"beta": "not_served"}, group_providers=needed)
    assert {f["key"] for f in rec.checks[0]["findings"]} == found


@pytest.mark.parametrize("group", ["low", "alpha"])  # a group may have the name of a model that is in none
@pytest.mark.parametrize("name", ["alpha", "laptop-only", "in-no-registry"])
@pytest.mark.parametrize(("verdict", "severity", "says"), [
    ("servable", None, ""), ("unauthorized", "CRITICAL", "can serve NOTHING"), ("no answer", "WARNING", "could not be measured")])
def test_a_model_in_no_group_stops_answering_and_nobody_is_told(tmp_path, monkeypatch, group, name, verdict, severity, says):
    waited = []
    monkeypatch.setattr(fd, "time", SimpleNamespace(sleep=waited.append, monotonic=fd.time.monotonic))
    registry = {**REGISTRY, "model_groups": {group: ["beta"], "chaos_probe": ["chaos"]}}
    rec = Recorder()
    router = fd.RouterIO(list_models=lambda: _offer(*{"alpha", "beta", "chaos", name}),
                         serve=lambda m: ("servable", 200) if m != name or verdict == "servable" else (verdict, 0 if severity == "WARNING" else 401))
    fd.run(RouterProbeSettings.load(_settings(tmp_path, registry=registry, group_providers=1)), rec.io(), router, dry_run=False, now=NOW)
    assert [(kw["severity"], kw["condition"]) for _, kw in rec.alerts] == ([(severity, f"router-funded-depth:{severity}:{name}")] if severity else [])
    assert all(f"model(s) {name} {says}" in text for text, _ in rec.alerts)
    assert len(waited) == bool(severity)  # it is asked again before a person is told


def _with_beta_off():
    models = [{**row, "status": "unavailable"} if row["id"] == "beta" else row for row in REGISTRY["models"]]
    return {**REGISTRY, "models": models, "model_groups": {"low": ["alpha"], "chaos_probe": ["chaos"]},
            "keywords": {"beta": {**KEYWORD, "versions": [{**KEYWORD["versions"][0], "model": "m-beta"}]}}}


@pytest.mark.parametrize("probe", ["depth", "daily"])
def test_a_model_that_is_off_on_purpose_reads_as_a_fault(tmp_path, probe):
    if probe == "depth":
        _, code, rec = _funded(tmp_path, ["alpha", "chaos"], {}, registry=_with_beta_off(), group_providers=1)
    else:
        lanes = Lanes(tmp_path, _with_beta_off())
        assert (lanes.prepare(), lanes.agent(), lanes.native()) == (0, 0, 0)
        code, rec = lanes.publish()[0], lanes.rec
    assert (code, rec.checks[0]["findings"]) == (0, []) and not rec.alerts
    assert rec.checks[0]["summary"].endswith("ok; off on purpose: beta")


def test_unfunded_entry_is_a_finding_alerts_and_lands_as_rows(tmp_path):
    record, code, rec = _funded(tmp_path, ["alpha", "beta", "low", "low-alpha", "chaos", "chaos_probe"],
                                {"beta": "unfunded", "chaos": "not_served"})
    assert code == EXIT_FINDING and record["status"] == "attention"
    # aliases, deployment names and other contexts are not owed
    assert sorted(e["model"] for e in record["entries"]) == ["alpha", "beta"]
    assert {s["model"] for s in record["skipped"]} == {"low", "low-alpha", "chaos_probe"}
    assert [g["group"] for g in record["groups"]] == ["low"]  # the chaos group never reads as an empty group
    assert {f["key"] for f in rec.checks[0]["findings"]} == {"beta", "group:low"}
    assert rec.checks[0]["cadence_minutes"] == 60  # it runs hourly: a missed run turns stale within hours, not days
    assert [(kw["severity"], kw["condition"]) for _, kw in rec.alerts] == [("WARNING", "router-funded-depth:WARNING:beta")]
    insert = rec.sql[-1]
    assert "INSERT INTO praxis.router_funded_depth" in insert[0] and "chaos_probe" in insert[1]
    assert f"fd/hosts/ec2/runs/{NOW:%Y%m%dT%H%M%SZ}.json" in rec.objects


def test_group_with_no_servable_member_is_critical(tmp_path):
    record, code, rec = _funded(tmp_path, ["alpha", "beta"], {"alpha": "unauthorized", "beta": "unfunded"})
    assert (record["status"], code) == ("error", EXIT_FINDING)
    [(text, sent)] = rec.alerts
    assert sent["condition"] == "router-funded-depth:CRITICAL:beta,low" and "can serve NOTHING" in text and "funding fixes only" in sent["action"]


def test_one_refused_call_is_not_reported_as_a_group_that_can_serve_nothing(tmp_path, monkeypatch):
    asked, waited = [], []
    # Only this module's clock: a thread left by another test sleeps on the global one.
    monkeypatch.setattr(fd, "time", SimpleNamespace(sleep=waited.append, monotonic=fd.time.monotonic))

    def serve(model):
        asked.append(model)
        if model == "beta":
            return "unfunded", 402
        return ("servable", 200) if asked.count(model) > 1 else ("cooled_down", 429)

    rec = Recorder()
    router = fd.RouterIO(list_models=lambda: _offer("alpha", "beta"), serve=serve)
    record, _ = fd.run(RouterProbeSettings.load(_settings(tmp_path)), rec.io(), router, dry_run=False)
    assert len(waited) == 1 and (asked.count("alpha"), asked.count("beta")) == (2, 1)
    assert [g["servable_members"] for g in record["groups"] if g["group"] == "low"] == [["alpha"]]
    assert [kw["severity"] for _, kw in rec.alerts] == ["WARNING"]  # beta's empty account, not the group


def test_an_alert_from_another_host_keeps_the_components_name_which_its_tier_is_declared_for(tmp_path):
    _, _, rec = _funded(tmp_path, ["laptop-only"], {"laptop-only": "unfunded"}, exec_context="laptop")
    assert rec.checks[0]["check_id"] == "router-funded-depth-laptop"
    assert [(kw["source"], kw["condition"].partition(":")[0]) for _, kw in rec.alerts] == [("router-funded-depth",) * 2]


def test_a_failed_alert_is_on_the_record_as_well_as_the_check(tmp_path):
    rec = Recorder()
    io = dataclasses.replace(rec.io(), alert=_raise)
    _, code = fd.run(RouterProbeSettings.load(_settings(tmp_path)), io, _router(["alpha", "beta"], {"beta": "unfunded"}),
                     dry_run=False, now=NOW)
    record = json.loads(rec.objects["fd/hosts/ec2/latest.json"])
    assert (code, record["status"], record["summary"]) == (2, rec.checks[0]["status"], rec.checks[0]["summary"])


def test_a_model_named_like_a_group_member_is_probed_not_taken_for_an_alias(tmp_path):
    record, code, rec = _funded(tmp_path, ["alpha", "beta", "low-rogue"], {})
    assert "low-rogue" in [e["model"] for e in record["entries"]]
    assert [f["key"] for f in rec.checks[0]["findings"]] == ["low-rogue"] and code == EXIT_FINDING


def _request(base_url, *, model, key, timeout):
    """The provider answer's contract: a transport failure is status 0, never an exception."""
    try:
        with urllib.request.urlopen(base_url + "/chat/completions", timeout=timeout,
                                    data=b'{"model": "m", "messages": []}') as resp:
            return resp.status, ""
    except OSError as exc:
        return 0, type(exc).__name__


def test_a_router_that_gives_no_answer_is_unmeasured_not_unable_to_serve(tmp_path, monkeypatch):
    """Through the live adapter, against a closed port."""
    keys = set()

    def ask(url, *, model, key, timeout):
        keys.add(key)
        return _request(url, model=model, key=key, timeout=timeout)
    monkeypatch.setattr(fd, "ask", ask)
    rec, cfg = Recorder(), _settings(tmp_path, router_url="https://localhost:1")
    settings = RouterProbeSettings.load(cfg)
    router = dataclasses.replace(fd.live_router(settings, "k"), list_models=lambda: _offer("alpha", "beta"))
    record, code = fd.run(settings, rec.io(), router, dry_run=False, now=NOW)
    assert (record["status"], code, rec.alerts) == ("error", 2, [])
    assert set(record["coverage"]["unmeasured"]) == {"alpha", "beta", "chaos", "group:low"}
    assert keys == {"k"}
    assert fd.main(["--config", str(cfg)], io=rec.io()) == 2  # nor is an offer that never came


def test_a_group_nobody_could_measure_is_told_beside_measured_ones(tmp_path):
    """The job succeeds, so its own alert is the only one that pages."""
    registry = {**REGISTRY, "model_groups": {**REGISTRY["model_groups"], "low": ["alpha"], "med": ["beta"]}}
    rec = Recorder()
    settings = RouterProbeSettings.load(_settings(tmp_path, registry))
    record, code = fd.run(settings, rec.io(), _router(["alpha", "beta"], {"beta": TimeoutError("hung")}), dry_run=False, now=NOW)
    (text, kw), = rec.alerts
    assert (code, record["status"], kw["condition"]) == (EXIT_FINDING, "error", "router-funded-depth:WARNING:med")
    assert text == "router: group(s) med could not be measured." and alerts.declares_operator_action(text, kw["action"])


# --- model probe host --------------------------------------------------------------------------

def _events(*events):
    return "\n".join(json.dumps(e) for e in events).encode()


def _message(text):
    return {"type": "item.completed", "item": {"type": "agent_message", "text": text}}


RIGHT = _events(_message("391"), {"type": "turn.completed", "usage": {"reasoning_output_tokens": 9}})
NO_THINKING = _events(_message("391"), {"type": "turn.completed", "usage": {}})


@pytest.mark.parametrize(("stdout", "measured", "reason"), [
    (b"", False, "stream_broken"),
    (_events(_message("391")), False, "stream_broken"),
    (b"not json\n", False, "stream_broken"),
    (_events(_message("392"), {"type": "turn.completed", "usage": {}}), True, "wrong_answer"),
    (_events({"type": "turn.failed"}), True, "agent_failed"),
    (_events({"type": "error", "message": "Reconnecting... 1/5"}, _message("391"), {"type": "turn.completed"}), True, None),
    (_events({"type": "error", "message": "gave up"}), False, "stream_broken"),
    # json keeps the last of two equal keys, which would read a failed turn as a completed one
    (_events(_message("391")) + b'\n{"type": "turn.failed", "type": "turn.completed", "usage": {}}', False, "stream_broken"),
    (RIGHT, True, None),
    (RIGHT.replace(b"391", "391\u2028".encode()), True, None),  # JSON may hold it unescaped; it ends no line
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

    def publish(self, api=ALL_OK):
        """``(exit code, check status, {id: result})``."""
        rec = self.rec = Recorder()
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
    assert (code, status) == (0, "ok")  # the skipped target is reported, not owed
    assert {i: r["status"] for i, r in rows.items() if "sub" in i} == {
        "codex-sub": "ok", "claude-sub": "ok", "cursor-sub": "skipped"}
    assert rows["codex-sub"]["thinking"] == "observed"


KEYWORD = {"offers": r"p1/alpha-[\d.]+", "versions": [
    {"model": "m-alpha", "offered_as": "p1/alpha-5", "since": NOW.date()}]}


def test_the_daily_probe_leaves_the_versions_to_the_gateway_job(tmp_path):
    lanes = Lanes(tmp_path, {**REGISTRY, "keywords": {"alpha": KEYWORD}})
    assert (lanes.prepare(), lanes.agent(), lanes.native()) == (0, 0, 0)
    assert lanes.publish()[:2] == (0, "ok")
    assert not lanes.rec.checks[0]["findings"]


REPORTED = {"output_tokens": 0, "usage_unknown": False}


@pytest.mark.parametrize(("calls", "unknown"), [
    ([REPORTED], False), ([REPORTED, {"output_tokens": 0, "usage_unknown": True}], True),
    ([REPORTED, {"reason": "stream_broken"}], True), ([], None)])
def test_a_stored_row_says_whether_its_token_sums_are_complete(calls, unknown):
    row = host.store_rows([{"id": "m", "status": "fail", "detail": "stream: stream_broken", "calls": calls}],
                          run_id="r", ran_at="t", context="ec2")[0]
    assert dict(zip(host.COLUMNS, row, strict=True))["usage_unknown"] is unknown
    assert dict(zip(host.COLUMNS, row, strict=True))["detail"] == "stream: stream_broken"


def _stored(lane_result):
    published = mp.build_record([host.LaneResult.parse(lane_result).probe_result()])["results"]
    return dict(zip(host.COLUMNS, host.store_rows(published, run_id="r", ran_at="t", context="ec2")[0], strict=True))


def _turn(**usage):
    return host.grade_codex_events(_events(_message("391"), {"type": "turn.completed", "usage": usage}))


@pytest.mark.parametrize(("given", "unknown"), [
    ({"measured": True, "reason": None, "thinking": "cli_internal"}, True), (_turn(), True),
    # what the CLI prints when its provider reports nothing
    (_turn(input_tokens=0, output_tokens=0, reasoning_output_tokens=0), True), (_turn(input_tokens=7, output_tokens=0), False)])
def test_a_lane_that_reports_no_tokens_is_stored_as_unknown_usage(given, unknown):
    lane = host.LaneResult(cycle="c", lane="a", elapsed_ms=1, **given)
    assert _stored(lane.model_dump_json())["usage_unknown"] is unknown


@pytest.mark.parametrize("thinking", ["cli_internal", "observed"])
def test_a_lane_result_that_does_not_say_whether_usage_is_known_is_stored_as_unknown(thinking):
    """A lane can end before an upgrade and be published after it."""
    before = {"cycle": "c", "lane": "a", "measured": True, "reason": None, "thinking": thinking, "error": None,
              "reasoning_tokens": 0, "output_tokens": 0, "elapsed_ms": 1}
    row = _stored(json.dumps(before))
    assert (row["status"], row["usage_unknown"]) == ("ok", True)


@pytest.mark.parametrize(("stdout", "code"), [(RIGHT, 0), (NO_THINKING, EXIT_FINDING)])
def test_a_repeated_publish_keeps_the_first_result_and_exit_code(tmp_path, stdout, code):
    lanes, probed, rec = Lanes(tmp_path), [], Recorder()
    assert (lanes.prepare(), lanes.agent(stdout), lanes.native()) == (0, code, 0)
    assert lanes.publish()[0] == code
    api = lambda mid, exec_context: probed.append(mid)
    assert lanes.step("publish", io=rec.io(), api=api) == code
    assert (rec.checks, rec.sql, probed) == ([], [], [])


PUBLISH_STEPS = ("load_registry", "probe", "connect", "check", "published")


def _break_at(monkeypatch, step, error):
    """Makes the next publish die or fail at *step*; returns its ``(io changes, api)``."""
    def fail(*_, **__):
        raise error
    real = host.atomic_text
    if step == "load_registry":
        monkeypatch.setattr(host, "load_registry", fail)
    if step == "published":
        monkeypatch.setattr(host, "atomic_text", lambda path, text: fail() if path.name == step else real(path, text))
    return {"connect": {"connect": fail}, "check": {"publish_check": fail}}.get(step, {}), fail if step == "probe" else _answers()


@pytest.mark.parametrize("killed", [True, False])
@pytest.mark.parametrize("step", PUBLISH_STEPS)
def test_a_publish_that_died_or_failed_at_any_step_is_done_again_under_the_same_cycle(tmp_path, monkeypatch, step, killed):
    lanes, rec, client = Lanes(tmp_path), Recorder(), Native()
    assert (lanes.prepare(), lanes.agent(), lanes.native(client)) == (0, 0, 0)
    with monkeypatch.context() as broken:
        changes, api = _break_at(broken, step, KeyboardInterrupt() if killed else Leaky())
        first = lambda: lanes.step("publish", io=dataclasses.replace(rec.io(), **changes), api=api)
        if killed:
            with pytest.raises(KeyboardInterrupt):
                first()
        else:
            assert first() == (EXIT_FINDING if step == "probe" else 2) and all(c["status"] == "error" for c in rec.checks[-1:])
    assert not (lanes.state / "requests" / "published").exists()
    later = datetime.now(timezone.utc) + timedelta(seconds=5)
    assert host.publish(RouterProbeSettings.load(lanes.cfg), rec.io(), api=_answers(), now=later) == 0
    assert rec.checks[-1]["status"] == "ok" and len(client.sent) == 1
    # One set of rows under the cycle's id, whichever attempts wrote them.
    run_id = "ec2/" + json.loads((lanes.state / "requests" / "cycle").read_text())["id"]
    assert set(rec.rows) == {(run_id, r["id"]) for r in rec.checks[-1]["extra"]["results"]}


@pytest.mark.parametrize("cli", ["model_probe", "spend_export"])
def test_of_two_overlapping_runs_the_second_waits_and_agrees(tmp_path, cli):
    entered, go, rec, codes, working = threading.Event(), threading.Event(), Recorder(), [], []

    def slow():
        working.append(1)
        entered.set()
        assert go.wait(20) and len(working) == 1  # nobody else is inside

    def api(mid, exec_context):
        slow() if mid == "alpha" else None
        try:
            return _answers()(mid, exec_context)
        finally:
            working.clear() if mid == "alpha" else None

    def connect():
        slow()
        working.clear()
        cur = Cur([_spend(started_at=datetime.now(timezone.utc) - timedelta(days=1, hours=1))])
        return cur.connection()

    if cli == "model_probe":
        cfg = str(_settings(tmp_path))
        assert host.main(["--config", cfg, "prepare"]) == 0
        run = lambda: codes.append(host.main(["--config", cfg, "publish"], io=rec.io(), api=api))
    else:
        cfg = str(_settings(tmp_path))
        run = lambda: codes.append(se.main(["--config", cfg], io=dataclasses.replace(rec.io(), connect=connect)))
    threads = [threading.Thread(target=run) for _ in range(2)]
    threads[0].start()
    assert entered.wait(20)
    threads[1].start()
    threads[1].join(0.3)
    assert threads[1].is_alive() and rec.checks == []
    go.set()
    for t in threads:
        t.join(20)
    assert codes == [0, 0]
    # A probe cycle has one check; the export publishes the same one again.
    assert len(rec.checks) == (1 if cli == "model_probe" else 2)
    assert len({(c["status"], c["summary"]) for c in rec.checks}) == 1


def test_a_publish_refused_after_a_success_is_followed_by_one_that_measures(tmp_path, monkeypatch):
    lanes, client = Lanes(tmp_path), Native()
    assert (lanes.prepare(), lanes.agent(), lanes.native(client), lanes.publish()[0]) == (0, 0, 0, 0)
    with monkeypatch.context() as broken:
        broken.setattr(host, "read_state", _raise)
        _input_error(lanes)
    assert lanes.publish()[:2] == (0, "ok") and len(client.sent) == 1


@pytest.mark.parametrize("lane", ["published", "cycle", "lock"])
def test_a_lane_may_be_named_like_a_state_file(tmp_path, lane):
    cfg, io = str(_settings(tmp_path, cli_lanes={lane: ["--json"]})), Recorder().io()
    for _ in range(2):  # each cycle: every step, and publish again
        assert host.main(["--config", cfg, "prepare"], resolve=lambda a: {"argv": ["codex", "exec"], "prompt": "arg"}) == 0
        assert host.main(["--config", cfg, "agent", lane], run_cli=lambda a, s: RIGHT) == 0
        assert [host.main(["--config", cfg, "publish"], io=io, api=_answers()) for _ in range(2)] == [0, 0]


def test_a_second_cycle_within_hours_never_gets_the_first_ones_result(tmp_path):
    lanes = Lanes(tmp_path)
    assert (lanes.prepare(), lanes.agent(), lanes.native(), lanes.publish()[0]) == (0, 0, 0, 0)
    assert (lanes.prepare(), lanes.agent(), lanes.native(Native(text="392"))) == (0, 0, EXIT_FINDING)
    assert lanes.publish()[0] == EXIT_FINDING
    assert [kw["source"] for _, kw in lanes.rec.alerts] == [mp.CHECK_ID]  # the wrong answer, once


def test_a_prepare_killed_before_its_end_leaves_no_cycle_to_publish(tmp_path):
    lanes = Lanes(tmp_path)
    assert (lanes.prepare(), lanes.agent(), lanes.native(), lanes.publish()[0]) == (0, 0, 0, 0)

    def die(agent_id):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        lanes.step("prepare", resolve=die)
    assert _input_error(lanes) == "state file cycle is missing"


def _input_error(lanes, now=None):
    """Publishes, expecting a refusal; returns why the check says nothing was measured."""
    rec, probed = Recorder(), []
    code = host.publish(RouterProbeSettings.load(lanes.cfg), rec.io(), api=lambda *a, **k: probed.append(a), now=now)
    assert (code, probed, rec.sql, [c["status"] for c in rec.checks]) == (2, [], [], ["error"])
    return rec.checks[0]["findings"][0]["detail"]


@pytest.mark.parametrize(("argv", "flags"), [
    (["codex", "exec", "--sandbox", "danger-full-access", "-"], ["--json", "--sandbox", "read-only"]),
    (["codex", "exec", "--sandbox=danger-full-access"], ["--sandbox", "read-only"]),
    (["codex", "-c", "model=x", "exec"], ["-c", "approval_policy=never"]),
    (["codex", "-"], ["--json"]),
])
def test_a_lane_whose_argv_sets_one_of_its_flags_is_refused_not_merged(argv, flags):
    with pytest.raises(host.Unmeasured):
        host.lane_command(argv, flags)
    assert host.lane_command(["codex", "exec", "-"], flags) == ["codex", "exec", *flags, "-"]


@pytest.mark.parametrize(("step", "damage"), [("agent", "another owner"), ("spend", "another owner"), *(
    (step, damage) for step in ("prepare", "agent", "publish", "spend")
    for damage in ("writable by others", "a link", "missing"))])
def test_a_state_directory_another_lane_could_write_is_not_used(tmp_path, step, damage, monkeypatch):
    lanes = Lanes(tmp_path)
    if step in ("agent", "publish"):
        assert lanes.prepare() == 0
    if step == "publish":
        assert (lanes.agent(), lanes.native()) == (0, 0)
    path = lanes.state / {"prepare": "requests", "agent": "results/codex-sub", "publish": "results",
                          "spend": "spend"}[step]
    if damage == "writable by others":
        path.chmod(0o777)
    elif damage == "another owner":
        monkeypatch.setattr(os, "geteuid", lambda: path.stat().st_uid + 1)
    else:
        path.rename(path.with_name("moved"))
        if damage == "a link":
            path.symlink_to("moved")
    ran = {"prepare": lanes.prepare, "agent": lanes.agent, "publish": lambda: lanes.publish()[0],
           "spend": lambda: se.main(["--config", str(lanes.cfg)], io=Recorder().io())}[step]
    assert ran() == (EXIT_FINDING if step == "publish" else 2)  # publish still measured the API models


def test_a_result_planted_by_another_user_is_not_the_lanes(tmp_path, monkeypatch):
    lanes = Lanes(tmp_path)
    assert (lanes.prepare(), lanes.agent(), lanes.native()) == (0, 0, 0)
    real = Path.lstat
    monkeypatch.setattr(Path, "lstat", lambda self: SimpleNamespace(st_uid=4001) if self.name == "result.json" else real(self))
    code, status, rows = lanes.publish()
    assert (code, status, rows["codex-sub"]["reason"]) == (EXIT_FINDING, "error", "lane_result_invalid")


@pytest.mark.parametrize("published_before", [True, False])
def test_an_old_cycle_is_neither_sent_nor_published(tmp_path, published_before):
    lanes, client = Lanes(tmp_path), Native()
    settings = RouterProbeSettings.load(lanes.cfg)
    old = datetime.now(timezone.utc) - host.CYCLE_MAX_AGE - timedelta(minutes=1)
    host.prepare(settings, resolve=lambda a: {"argv": ["codex", "exec"], "prompt": "arg"}, now=old)
    host.run_lane(settings, "codex-sub", lambda q: host.grade_codex_events(RIGHT), now=old)
    if published_before:
        host.run_lane(settings, "claude-sub", lambda q: host.ask_native(q, Native()), now=old)
        host.publish(settings, Recorder().io(), api=_answers(), now=old)
        assert (lanes.state / "requests" / "published").exists()
    assert lanes.native(client) == 2 and client.sent == []
    assert _input_error(lanes) == "the cycle is too old: prepare did not run"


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
    path = lanes.state / "results" / "codex-sub" / "result.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **damage}))
    _codex_unmeasured(lanes)


def _codex_unmeasured(lanes):
    code, status, rows = lanes.publish()
    assert (code, status, rows["codex-sub"]["status"]) == (EXIT_FINDING, "error", "unavailable")


def test_a_result_that_says_two_things_is_unmeasured(tmp_path):
    lanes = Lanes(tmp_path)
    assert (lanes.prepare(), lanes.agent(_events(_message("392"), {"type": "turn.completed"})), lanes.native()) == (0, EXIT_FINDING, 0)
    path = lanes.state / "results" / "codex-sub" / "result.json"
    path.write_text(path.read_text().replace("{", '{"reason":"wrong_answer",', 1).replace('"reason":"wrong_answer","thinking"', '"reason":null,"thinking"'))
    assert json.loads(path.read_text())["reason"] is None
    _codex_unmeasured(lanes)


@pytest.mark.parametrize(("client", "first"), [
    (Native(), 0), (Native(text="392"), EXIT_FINDING), (Native(error=TimeoutError("sent, no answer")), 2)])
def test_a_native_cycle_is_submitted_once_whatever_the_first_run_did(tmp_path, client, first):
    lanes = Lanes(tmp_path)
    assert lanes.prepare() == 0
    assert lanes.native(client) == first
    assert lanes.native(client) == 2 and len(client.sent) == 1
    lanes.agent()
    assert lanes.publish()[:2] == {0: (0, "ok"), EXIT_FINDING: (EXIT_FINDING, "error"), 2: (EXIT_FINDING, "error")}[first]  # the first run's result stands
    assert lanes.prepare() == 0 and lanes.native(client) == first and len(client.sent) == 2


def test_a_submit_killed_before_it_wrote_a_result_is_not_repeated(tmp_path):
    lanes, client = Lanes(tmp_path), Native(error=KeyboardInterrupt())
    assert lanes.prepare() == 0
    with pytest.raises(KeyboardInterrupt):
        lanes.native(client)
    assert lanes.native(client) == 2 and len(client.sent) == 1


@pytest.mark.parametrize("paused_at", ["request read", "asked", "sent"])
def test_a_run_paused_across_a_cycle_change_never_sends_twice_or_replaces_a_newer_result(tmp_path, monkeypatch, paused_at):
    """One run of cycle A stops at that point; another run of A, then cycle B's prepare and run, start meanwhile."""
    lanes, sent, codes, results = Lanes(tmp_path), [], {}, []
    result_file = lanes.state / "results" / "claude-sub" / "result.json"
    paused, go, first = threading.Event(), threading.Event(), threading.get_ident()

    def pause(where):
        if where == paused_at and threading.get_ident() == first:
            paused.set()
            assert go.wait(20)

    class Client(Native):
        def submit(self, request_id, content):
            sent.append(request_id)
            pause("sent")
            return super().submit(request_id, content)

    def after(real, where, name):
        def call(path, arg):
            out = real(path, arg)
            pause(where) if path.name == name else None
            results.append(json.loads(arg)["cycle"]) if path == result_file else None
            return out
        return call
    monkeypatch.setattr(host, "read_state", after(host.read_state, "request read", "claude-sub.json"))
    monkeypatch.setattr(host, "atomic_text", after(host.atomic_text, "asked", "asked"))

    def start(name):
        def run():
            nonlocal first
            first = threading.get_ident() if name == "A" else first
            codes[name] = lanes.native(Client())
        thread = threading.Thread(target=run)
        thread.start()
        return thread
    cycle = lambda: json.loads((lanes.state / "requests" / "cycle").read_text())["id"]
    assert lanes.prepare() == 0
    a = cycle()
    threads = [start("A")]
    assert paused.wait(20)
    threads.append(start("A again"))
    threads[1].join(0.2)
    assert lanes.prepare() == 0
    b = cycle()
    threads.append(start("B"))
    threads[2].join(0.2)
    assert codes == {}  # both wait for the lane
    go.set()
    for thread in threads:
        thread.join(20)
    # Whichever of the two waiting runs is first asks B; the other finds it asked.
    assert sorted([codes["A again"], codes["B"]]) == [0, 2]
    done = [b] if paused_at == "request read" else [a, b]  # A's cycle was replaced before it asked: it does not
    assert (codes["A"], sent, results) == (2 if done == [b] else 0, [f"model-probe-{c}" for c in done], done)
    assert (lanes.agent(), lanes.publish()[0]) == (0, 0)


@pytest.mark.parametrize("text", ["", "{}", "[]", '{"cycle": "x", "cycle": "y"}'])
def test_a_lane_that_cannot_tell_what_it_was_asked_sends_nothing(tmp_path, text):
    lanes, client = Lanes(tmp_path), Native()
    assert lanes.prepare() == 0
    (lanes.state / "results" / "claude-sub" / "asked").write_text(text)
    assert lanes.native(client) == 2 and client.sent == []


@pytest.mark.parametrize("killed_at", ["claude-sub", "codex-sub", "cycle"])
def test_a_lane_is_not_asked_for_a_cycle_that_prepare_did_not_finish(tmp_path, monkeypatch, killed_at):
    """Such a cycle is never published, and a request the kill left behind may be an older cycle's."""
    lanes, client, real = Lanes(tmp_path), Native(), host.atomic_text
    assert lanes.prepare() == 0  # an earlier cycle, whose lane never ran

    def write(path, text):
        if path.stem == killed_at:
            raise KeyboardInterrupt
        real(path, text)
    with monkeypatch.context() as broken, pytest.raises(KeyboardInterrupt):
        broken.setattr(host, "atomic_text", write)
        lanes.prepare()
    assert lanes.native(client) == 2 and client.sent == []
    assert (lanes.prepare(), lanes.native(client), len(client.sent)) == (0, 0, 1)


def test_a_lane_whose_request_failed_is_not_asked_an_older_one(tmp_path):
    lanes, ran = Lanes(tmp_path), []
    assert lanes.prepare() == 0
    assert lanes.step("prepare", resolve=_raise) == EXIT_FINDING  # publish reports the lane
    assert lanes.step("agent", "codex-sub", run_cli=lambda a, s: ran.append(a) or RIGHT) == 2 and ran == []


@pytest.mark.parametrize("lane", ["no lane", "empty stream", "native refusal", "client preflight"])
def test_an_unmeasured_target_beside_a_measured_finding_goes_unreported(tmp_path, lane):
    lanes = Lanes(tmp_path, _native_registry("other-sub") if lane == "no lane" else REGISTRY)
    preflight = mp.ProbeResult("beta", "api", "api", "fail", reason="probe_configuration_invalid")
    wrong = _answers("fail", reason="wrong_answer")
    lanes.prepare()
    lanes.agent(b"" if lane == "empty stream" else RIGHT)
    lanes.native(Native(refusal="made_up_reason" if lane == "native refusal" else None))
    code, status, rows = lanes.publish(lambda mid, exec_context: preflight
                                       if (mid, lane) == ("beta", "client preflight")
                                       else wrong(mid, exec_context=exec_context))
    assert (code, status) == (EXIT_FINDING, "error") and rows["alpha"]["reason"] == "call_failed"
    assert [i for i, row in rows.items() if row["status"] == "fail" and not row["calls"]] == []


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
    answer = SimpleNamespace(text="391", model=SENTINEL, thinking_level=None,
                             usage=SimpleNamespace(output_tokens=1, reasoning_tokens=0))
    clients = {"alpha": _raise, "beta": lambda **_: answer}
    lanes.step("publish", io=rec.io(), api=lambda mid, exec_context: mp.ProbeResult(
        mid, "api", "api", "fail", calls=[mp._one_call(SimpleNamespace(complete=clients[mid]), stream=False, max_tokens=9)]))


def _leak_export(tmp_path, rec):
    rows = [_spend(), *({**row, "started_at": YESTERDAY} for row in CALLER_TEXT.values())]
    # LiteLLM keeps the caller's text in all of these, so none of them may pass unchecked.
    assert {c for row in CALLER_TEXT.values() for c, v in row.items() if SENTINEL in str(v)} == {
        "request_id", "call_type", "model", "group_asked", "provider", "cache_hit", "callsite", "trace_id", "span_id", "run_id"}
    payload, code, _, ok = _export(tmp_path, rows)
    assert code == 0 and payload["spend_records"][0]["consumer"] == "probe"
    rec.objects = {k: gzip.decompress(v) for k, v in ok.objects.items()}
    rec.checks += ok.checks
    # Last: it runs on the real clock, and a state file never goes back a day.
    se.main(["--config", str(_settings(tmp_path))], io=rec.io())


def _leak_settings(tmp_path, rec):
    for module, argv in ((dr, []), (fd, []), (se, []), (host, ["publish"])):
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

@pytest.mark.parametrize("name", ["low", "low-alpha", "low-cap-streaming", "low-cap-streaming-tool_choice", "alpha"])
@pytest.mark.parametrize("kind", ["upstream_failed", "budget_refused"])
def test_failed_calls_are_found_whatever_wire_name_they_asked_for(tmp_path, name, kind):
    capable = {"capabilities": {"streaming": True, "tool_choice": True}}
    registry = {**REGISTRY, "models": [{**m, **capable} for m in REGISTRY["models"]]}
    group = "alpha" if name == "alpha" else "low"
    payload, code, found, rec = _export(tmp_path, [_spend(kind, asked=name)] * 10, registry=registry)
    assert (code, list(found)) == (EXIT_FINDING, [f"traffic:{group}:2026-12-20"])
    assert payload["spend_records"][0]["model_group_requested"] == name
    assert rec.checks[0]["status"] == "attention"
    # the day is not part of the key, or a lasting fault would open a new incident each day
    assert [kw["condition"] for _, kw in rec.alerts] == [f"router-spend-export:WARNING:traffic:{group}"]


@pytest.mark.parametrize("kind", ["name_not_offered", "name_not_offered_prose", "no_name", "budget_refused_name_not_offered"])
@pytest.mark.parametrize(("calls", "code"), [(9, 0), (10, EXIT_FINDING)])
def test_calls_for_a_name_the_router_lacks_are_counted_and_the_callers_text_is_not_kept(tmp_path, kind, calls, code):
    payload, got, found, rec = _export(tmp_path, [_spend(), *[_spend(kind)] * calls])
    detail = "10 calls refused: no model name, or one the router does not offer"
    assert (got, found) == (code, {"not_offered:2026-12-20": detail} if code else {})
    day = payload["days"][0]
    assert (day["rejected_requests"], day["calls_read"], day["calls_graded"]) == (calls, calls + 1, 1)
    assert payload["spend_records"][-1]["model_served"] == CAPTURED["name_not_offered"]["model"] == se.NOT_OFFERED
    out = gzip.decompress(*rec.objects.values()).decode() + repr(rec.checks)
    assert "gone-group" not in out and "please answer" not in out


@pytest.mark.parametrize("group", ["low", "alpha"])
def test_probe_calls_alone_are_not_callers_calls(tmp_path, group):
    calls = [_spend("upstream_failed", asked=group, app="probe")] * 17
    payload, code, found, _ = _export(tmp_path, calls, probe_consumer="probe")
    day = payload["days"][0]
    assert (code, found, day["probe_calls"]) == (0, {}, 17)
    assert group in day["groups_without_calls"] and group not in day["groups"] and group not in day["low_traffic"]
    assert (day["calls_read"], day["calls_graded"]) == (17, 17)


def test_probe_failures_do_not_inflate_a_callers_failures(tmp_path):
    calls = [_spend("upstream_failed", app="probe")] * 17 + [_spend("upstream_failed", app="caller")] * 10
    payload, code, found, _ = _export(tmp_path, calls, probe_consumer="probe")
    assert (code, found) == (EXIT_FINDING, {"traffic:low:2026-12-20": "10 of 10 calls failed; a fallback answered 0 of 0"})
    assert payload["days"][0]["probe_calls"] == 17


def test_probe_good_calls_do_not_thin_out_a_callers_failures(tmp_path):
    calls = [_spend("served", app="probe")] * 20 + [_spend("upstream_failed", app="caller")] * 10
    payload, code, found, _ = _export(tmp_path, calls, probe_consumer="probe")
    assert (code, found) == (EXIT_FINDING, {"traffic:low:2026-12-20": "10 of 10 calls failed; a fallback answered 0 of 0"})
    assert payload["days"][0]["probe_calls"] == 20


def test_codex_calls_with_a_chatgpt_sign_in_do_not_make_the_day_unmeasured(tmp_path):
    codex = [_spend("chatgpt_served"), _spend("chatgpt_models"), *[_spend("chatgpt_refused")] * 10]
    payload, code, found, _ = _export(tmp_path, [_spend(), *codex])
    day = payload["days"][0]
    assert (code, found, day["chatgpt_calls"], day["calls_read"], day["rejected_requests"]) == (0, {}, 12, 1, 0)


def test_a_claude_plan_that_is_used_up_does_not_read_as_refused_or_unpriced_calls(tmp_path):
    plan = [*[_spend("claude_plan_served")] * 10, *[_spend("claude_plan_refused")] * 10]
    payload, code, found, _ = _export(tmp_path, [_spend(), *plan])
    day = payload["days"][0]
    assert (code, found, day["claude_plan_calls"], day["calls_read"], day["rejected_requests"]) == (0, {}, 20, 1, 0)


def test_extra_usage_billed_past_a_plan_goes_unseen_or_leaves_the_day_unmeasured(tmp_path):
    billed = _spend("claude_plan_served", spend_usd=0.25)
    payload, code, found, _ = _export(tmp_path, [_spend(), billed, billed, _spend("claude_plan_served")])
    day = payload["days"][0]
    assert (code, found) == (EXIT_FINDING, {"extra_usage:2026-12-20": "2 calls of a plan were billed as extra usage: $0.50"})
    assert (day["claude_plan_calls"], day["plan_calls_billed"], day["calls_read"], day["calls_graded"]) == (3, 2, 1, 1)


def test_a_chatgpt_call_that_used_tokens_and_has_no_model_is_a_finding(tmp_path):
    lost = {**_spend("chatgpt_served"), "model": se.NO_MODEL, "total_tokens": 9}
    _, code, found, _ = _export(tmp_path, [_spend(), lost, _spend("chatgpt_models")])
    [(item, detail)] = found.items()
    assert code == EXIT_FINDING and item.startswith("no_model:") and "1 calls" in str(detail)


@pytest.mark.parametrize(("field", "kept", "refused"), [
    ("callsite_id", ["krepis.model_probe", "research.rank.v1", "a-b/c:d_e"],
     ["jane.doe@example.net", "Prose with spaces", "sk-a1b2c3d4e5f6a7b8", "0af76519-16cd-43dd-8448-eb211c80319c",
      "averyveryverylongword", "a.b\n", "a..b", "-".join(["word"] * 14), "", None]),
    ("trace_id", ["0af7651916cd43dd8448eb211c80319c"], ["0AF7651916CD43DD8448EB211C80319C", "0af7651916cd43dd8448eb211c80319c\n", "t1"]),
    ("span_id", ["00f067aa0ba902b7"], ["00f067aa0ba902b", "a span"]),
    ("run_id", [], ["run-1"]),
])
def test_what_a_request_declares_is_kept_only_in_its_shape(tmp_path, field, kept, refused):
    rows = [_spend(**{"callsite" if field == "callsite_id" else field: value}) for value in [*kept, *refused]]
    payload, _, _, _ = _export(tmp_path, rows)
    got = [r.get(field) for r in payload["spend_records"] if r.get(field) is not None]
    assert (got, len(payload["spend_records"])) == (kept, len(kept) + len(refused))


def test_a_failed_call_whose_caller_named_its_own_group_counts_for_the_name_it_asked_for(tmp_path):
    """LiteLLM lets a refused request's own metadata replace the group; the name it asked for still counts."""
    refused = {**CALLER_TEXT["budget_refused_name_not_offered"], "model": "low", "started_at": YESTERDAY}
    payload, code, found, _ = _export(tmp_path, [refused] * 10)
    assert (code, list(found)) == (EXIT_FINDING, ["traffic:low:2026-12-20"])
    assert len({r["request_id_sha256"] for r in payload["spend_records"]}) == 1


@pytest.mark.parametrize("calls", [1, 10])
def test_a_day_whose_calls_were_all_refused_is_unmeasured(tmp_path, calls):
    _, code, found, rec = _export(tmp_path, [_spend("name_not_offered")] * calls)
    assert (code, rec.checks[0]["status"]) == (2 if calls == 1 else EXIT_FINDING, "error")  # ten are a finding of their own
    assert found["calls:2026-12-20"] == f"{calls} read, all refused, none graded"


@pytest.mark.parametrize(("calls", "code"), [(9, 0), (10, EXIT_FINDING)])
def test_a_group_with_too_few_calls_is_listed_not_graded(tmp_path, calls, code):
    payload, got, found, rec = _export(tmp_path, [_spend("upstream_failed")] * calls)
    day, owed = payload["days"][0], rec.checks[0]["extra"]["coverage"]["owed"]
    low = {} if code else {"low": {"calls": 9, "failed": 9}}
    assert (got, day["low_traffic"], "low" in day["groups"], owed) == (code, low, bool(code), 2 if code else 1)
    assert "low" not in day["groups_without_calls"] and bool(found) == bool(code)


@pytest.mark.parametrize("name", ["low", "low-alpha", "low-cap-streaming"])
@pytest.mark.parametrize(("fallback", "code"), [(5, 0), (6, EXIT_FINDING), (10, EXIT_FINDING)])
def test_a_group_mostly_answered_by_a_fallback_is_found_under_the_name_asked_for(tmp_path, name, fallback, code):
    """LiteLLM files the answer under the fallback's own group, where it looks like a call for that one."""
    models = [{**m, "capabilities": {"streaming": True}} for m in REGISTRY["models"]]
    calls = [_spend("fallback_served", asked=name)] * fallback + [_spend(asked=name)] * (10 - fallback)
    payload, got, found, _ = _export(tmp_path, calls, registry={**REGISTRY, "models": models})
    detail = f"0 of 10 calls failed; a fallback answered {fallback} of 10"
    assert (got, found) == (code, {"traffic:low:2026-12-20": detail} if code else {})
    day, first = payload["days"][0], payload["spend_records"][0]
    assert list(day["groups"]) == ["low"] and day["groups_without_calls"] == ["chaos_probe"]
    assert (first["model_group_requested"], first["attempted_fallbacks"], first["model_served"]) == (name, 1, "openai/m-beta")


def test_calls_that_have_no_price_still_count_in_their_groups_share(tmp_path):
    """Else a few fallback answers beside many good calls read as a group that only its fallback serves."""
    fallback = [_spend("fallback_served", asked="low")] * 12
    unpriced = [_spend(asked="low", model="openai/unknown-x"), _spend(asked="low", spend_usd=float("nan"))] * 10
    payload, code, found, rec = _export(tmp_path, fallback + unpriced)
    assert (code, list(found), rec.alerts) == (EXIT_FINDING, ["calls:2026-12-20"], [])
    assert payload["days"][0]["groups"] == {"low": {"calls": 32, "by_fallback": 12}}
    # calls that do not say whether a fallback answered: the group is not graded only where they could change the answer
    silent = _spend(asked="low", fallbacks=None)
    for unknown, expected, alerted in ((12, 2, 0), (1, EXIT_FINDING, 1)):
        (at := tmp_path / str(unknown)).mkdir()
        _, code, found, rec = _export(at, fallback + [silent] * unknown)
        assert (code, sorted(found), len(rec.alerts)) == (expected, ["calls:2026-12-20", "traffic:low:2026-12-20"], alerted)


def test_a_spend_that_is_not_a_number_leaves_the_export_valid_json(tmp_path):
    _, code, _, rec = _export(tmp_path, [_spend(), _spend(spend_usd=float("nan")), _spend(spend_usd=float("inf"))])
    doc = json.loads(gzip.decompress(*rec.objects.values()), parse_constant=pytest.fail)
    assert (code, [r["spend_usd"] for r in doc["spend_records"][1:]]) == (2, [None, None])


def test_a_chaos_target_fails_by_design(tmp_path):
    calls = [_spend("upstream_failed", asked=name) for name in ("chaos", "chaos_probe")] * 10
    assert _export(tmp_path, calls)[1] == 0


@pytest.mark.parametrize("served", ["openai/m-alpha", "m-alpha", "openai/M-Alpha"])
def test_a_zero_priced_call_is_found_beside_paid_ones_however_the_model_is_spelled(tmp_path, served):
    zero = _spend(spend_usd=0, model=served, callsite="research.rank-v1", trace_id="0af7651916cd43dd8448eb211c80319c")
    payload, code, found, rec = _export(tmp_path, [zero, _spend(), _spend(spend_usd=0, cache_hit="True")])
    assert (code, list(found)) == (EXIT_FINDING, ["zero_priced:openai/m-alpha:2026-12-20"])
    assert [kw["condition"] for _, kw in rec.alerts] == ["router-spend-export:WARNING:zero_priced:openai/m-alpha"]
    assert payload["days"][0]["zero_priced"]["openai/m-alpha"]["calls"] == 1
    row = payload["spend_records"][0]
    assert (row["callsite_id"], row["trace_id"]) == ("research.rank-v1", "0af7651916cd43dd8448eb211c80319c")


def _alpha(**over):
    return {**REGISTRY["models"][0], **over}


def _cache_registry(prompt_caching=True, cache_min_tokens=1000):
    capabilities = {"prompt_caching": prompt_caching, "cache_min_tokens": cache_min_tokens}
    models = [{**m, "capabilities": capabilities} if m["id"] == "alpha" else m for m in REGISTRY["models"]]
    return {**REGISTRY, "models": models}


def _cached_call(**over):
    return _spend(**{"app": "caller", "input_tokens": 4000, "cached_tokens": 0, **over})


def test_answered_calls_that_never_hit_the_prompt_cache_are_found(tmp_path):
    calls = [_cached_call()] * 31
    payload, code, found, rec = _export(tmp_path, calls, registry=_cache_registry())
    detail = "31 calls, 124,000 input tokens, none from the cache"
    assert (code, found) == (EXIT_FINDING, {"uncached:caller:openai/m-alpha:2026-12-20": detail})
    assert payload["days"][0]["cached_share"] == {"caller": {"openai/m-alpha": 0.0}}
    assert [kw["condition"] for _, kw in rec.alerts] == ["router-spend-export:WARNING:uncached:caller:openai/m-alpha"]


@pytest.mark.parametrize(("calls", "cached", "minimum", "prompt_caching", "expected"), [
    (31, 1000, 1000, True, {}),
    (19, 0, 1000, True, {}),
    (31, 0, 5000, True, {}),
    (31, 0, 1000, False, {}),
])
def test_cached_calls_too_few_or_below_the_minimum_are_not_found(
        tmp_path, calls, cached, minimum, prompt_caching, expected):
    registry = _cache_registry(prompt_caching=prompt_caching, cache_min_tokens=minimum)
    rows = [_cached_call(cached_tokens=cached)] * calls
    payload, code, found, _ = _export(tmp_path, rows, registry=registry)
    assert (code, found) == (0, expected)
    shares = payload["days"][0]["cached_share"]
    if prompt_caching and cached and minimum <= 4000:
        assert shares == {"caller": {"openai/m-alpha": cached / 4000}}
    elif prompt_caching and minimum <= 4000:
        assert shares == {"caller": {"openai/m-alpha": 0.0}}
    else:
        assert shares == {}


@pytest.mark.parametrize("capabilities", [
    {"prompt_caching": True},
    {"prompt_caching": True, "cache_min_tokens": None},
])
def test_a_prompt_caching_model_with_no_known_cache_minimum_is_not_found_uncached(tmp_path, capabilities):
    registry = _cache_registry()
    registry["models"] = [
        {**m, "capabilities": capabilities} if m["id"] == "alpha" else m
        for m in REGISTRY["models"]
    ]
    rows = [_cached_call(input_tokens=100, cached_tokens=0)] * 20
    payload, code, found, _ = _export(tmp_path, rows, registry=registry)
    assert (code, found) == (0, {})
    assert payload["days"][0]["cached_share"] == {}


def test_a_cache_share_the_provider_did_not_report_is_null_and_no_finding(tmp_path):
    rows = [_cached_call(cached_tokens=None)] * 31
    payload, code, found, _ = _export(tmp_path, rows, registry=_cache_registry())
    assert (code, found) == (0, {})
    assert payload["days"][0]["cached_share"] == {"caller": {"openai/m-alpha": None}}


def test_probe_calls_are_left_out_of_the_cache_share_and_finding(tmp_path):
    rows = [_cached_call(app="probe")] * 31
    payload, code, found, _ = _export(tmp_path, rows, registry=_cache_registry(), probe_consumer="probe")
    assert (code, found) == (0, {})
    assert payload["days"][0]["cached_share"] == {}


@pytest.mark.parametrize(("models", "code"), [
    ([_alpha(status="deprecated")], EXIT_FINDING),  # it served yesterday, so its price still counts
    ([_alpha(), _alpha(id="alpha2")], EXIT_FINDING),
    ([_alpha(), _alpha(id="alpha2", cost_per_1m_input=0, cost_per_1m_output=0)], 2),
    ([_alpha(), _alpha(id="alpha2", cost_per_1m_input=None)], 2),
    ([_alpha(cost_per_1m_input=0, cost_per_1m_output=0)], 0),  # declared free
])
def test_a_price_is_every_rows_price_or_the_call_is_ungraded(tmp_path, models, code):
    registry = {**REGISTRY, "models": [*models, *REGISTRY["models"][1:]]}
    assert _export(tmp_path, [_spend(spend_usd=0, asked="alpha")], registry=registry)[1] == code


DAY = timedelta(days=1)


def _days(payload):
    return {d["day"]: d["calls_read"] for d in payload["days"]}


def test_every_closed_day_is_graded_after_missed_runs_and_a_second_run_says_the_same(tmp_path):
    late = _spend("upstream_failed", started_at=datetime(2026, 12, 20, 23, 59, 59))
    rows = [_spend(started_at=YESTERDAY + n * DAY) for n in range(-1, 4)] + [late] * 9
    # Before the settle delay the day that just closed is not graded yet.
    payload, code, _, _ = _export(tmp_path, rows, now=datetime(2026, 12, 21, 0, 30, tzinfo=timezone.utc))
    assert payload["days"][0]["groups_without_calls"] == ["chaos_probe"]
    assert (_days(payload), code) == ({"2026-12-19": 1}, 0)
    for _ in range(2):  # two runs were missed; the finding of an earlier day is on both checks
        payload, code, found, _ = _export(tmp_path, rows, now=NOW + 2 * DAY)
        assert _days(payload) == {"2026-12-20": 10, "2026-12-21": 1, "2026-12-22": 1}
        assert (code, list(found)) == (EXIT_FINDING, ["traffic:low:2026-12-20"])
    payload, code, _, _ = _export(tmp_path, rows, now=NOW + 3 * DAY)
    assert (_days(payload), code) == ({"2026-12-23": 1}, 0)


@pytest.mark.parametrize("error", [KeyboardInterrupt, Leaky])
@pytest.mark.parametrize("step", ["connect", "put_object", "publish_check", "covered_through"])
@pytest.mark.parametrize("first_run", [True, False])
def test_a_day_whose_run_died_or_failed_is_graded_by_the_next_one(tmp_path, monkeypatch, first_run, step, error):
    rows = [_spend(started_at=YESTERDAY + n * DAY) for n in range(-1, 2)]
    if not first_run:
        assert _export(tmp_path, rows, now=NOW - DAY)[1] == 0

    def fail(*_, **__):
        raise error
    with monkeypatch.context() as broken:
        rec, real = Recorder(), se.atomic_text
        if step == "covered_through":  # the write after the check, not the one that opens a first run
            broken.setattr(se, "atomic_text", lambda path, text: fail() if rec.checks else real(path, text))
            changes = {}
        else:
            changes = {step: fail}
        good = dataclasses.replace(_store(rows, rec), **changes)
        broken.setattr(se, "datetime", _Clock)
        run = lambda: se.main(["--config", str(_settings(tmp_path))], io=good)
        if error is KeyboardInterrupt:
            with pytest.raises(KeyboardInterrupt):
                run()
        else:
            assert run() == 2 and all(c["status"] == "error" for c in rec.checks[-1:])
    payload, code, _, _ = _export(tmp_path, rows, now=NOW + DAY)
    assert (_days(payload), code) == ({"2026-12-20": 1, "2026-12-21": 1}, 0)


class _Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW


def _store(rows, rec):
    cur = Cur(rows)
    return dataclasses.replace(rec.io(), connect=cur.connection)


def test_a_day_is_graded_before_its_last_calls_were_copied_or_holds_up_an_older_one(tmp_path):
    spend, midnight = [_spend(), _spend(started_at=YESTERDAY + timedelta(days=1))], YESTERDAY.replace(hour=0) + timedelta(days=2)
    _export(tmp_path, spend[1:])  # owes 12-20 from here on
    late = midnight + se.SETTLE - timedelta(seconds=1)  # a pass until then can lack a call that was still running
    payload, code, found, _ = _export(tmp_path, spend, now=NOW + timedelta(days=1), newest=late)
    assert (code, list(found), [day["day"] for day in payload["days"]]) == (EXIT_FINDING, ["calls:2026-12-21"], ["2026-12-20"])
    payload, code, *_ = _export(tmp_path, spend, now=NOW + timedelta(days=2), newest=midnight + timedelta(days=1) + se.SETTLE)
    assert [day["day"] for day in payload["days"]] == ["2026-12-21", "2026-12-22"]


def test_an_unmeasured_day_is_retried_for_a_week_then_reported_once_as_given_up(tmp_path):
    rows = [_spend(started_at=YESTERDAY + n * DAY) for n in range(-1, 12)] + [_spend(model="openai/unknown-x")]
    assert _export(tmp_path, rows, now=NOW - DAY)[1] == 0
    seen = []
    for n in range(se.MAX_DAYS + 2):
        _, code, found, _ = _export(tmp_path, rows, now=NOW + n * DAY)
        seen.append((code, *found))
    given_up = "days given up"
    assert seen == [(2, "calls:2026-12-20"), *[(EXIT_FINDING, "calls:2026-12-20")] * (se.MAX_DAYS - 1), (EXIT_FINDING, given_up), (0,)]
    # A day that can be measured after all is settled like any other.
    (tmp_path / "again").mkdir()
    assert _export(tmp_path / "again", rows)[1] == 2
    payload, code, _, _ = _export(tmp_path / "again", rows[:-1], now=NOW + DAY)
    assert (_days(payload), code) == ({"2026-12-20": 1, "2026-12-21": 1}, 0)


def test_the_memory_of_a_run_does_not_grow_with_the_table(tmp_path):
    """Neither the rows nor the records made of them: 2,000 rows of 20 kB, all of the day that is graded."""
    class Table:
        def __iter__(self):
            return (_spend(callsite=f"{n:020000}") for n in range(2000))
    assert _export(tmp_path, [_spend()])[1] == 0  # what the first run alone loads
    (tmp_path / "state" / "spend" / "covered_through").unlink()
    cur, rec = Cur(Table()), Recorder()
    settings = RouterProbeSettings.load(_settings(tmp_path))
    tracemalloc.start()
    try:
        assert se.run(settings, dataclasses.replace(rec.io(), connect=cur.connection), dry_run=False, now=NOW) == 0
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert rec.checks[0]["extra"]["days"][0]["calls_graded"] == 2000 and peak < 1_000_000


def test_a_finding_whose_alert_was_lost_is_alerted_though_the_next_day_is_unmeasured(tmp_path):
    rows = [_spend(spend_usd=0), _spend(model="openai/unknown-x", started_at=YESTERDAY + DAY)]
    lost = dataclasses.replace(_store(rows, Recorder()), alert=_raise)
    settings = RouterProbeSettings.load(_settings(tmp_path))
    assert se.run(settings, lost, dry_run=False, now=NOW) == 2
    for n, expected, alerted in ((1, EXIT_FINDING, ["router-spend-export:WARNING:zero_priced:openai/m-alpha"]), (2, 2, [])):
        _, code, _, rec = _export(tmp_path, rows, now=NOW + n * DAY)
        assert (code, [kw["condition"] for _, kw in rec.alerts]) == (expected, alerted)  # then the settled day is not read again


@pytest.mark.parametrize("text", ["", "2026-12-19", "{}", '{"since": "2026-12-19", "through": "2026-12-18", "closed": "2026-12-19"}',
                                  '{"since": "2027-01-01", "through": "2027-01-01", "closed": "2027-01-01"}'])
def test_an_unusable_covered_through_is_named_and_kept(tmp_path, text):
    _settings(tmp_path)
    path = tmp_path / "state" / "spend" / "covered_through"
    path.write_text(text)
    _, code, found, rec = _export(tmp_path, [_spend()])
    assert (code, rec.checks[0]["status"], path.read_text()) == (2, "error", text)
    assert "state file covered_through" in found["input"]


@pytest.mark.parametrize("cli", CLIS)
@pytest.mark.parametrize("file", ["settings", "registry"])
def test_a_config_that_repeats_a_key_is_refused(tmp_path, monkeypatch, cli, file):
    """PyYAML keeps the last one, so a second ``models`` or ``skipped_lanes`` would quietly shrink what is owed."""
    real = _settings

    def doubled(*args, **kw):
        path = real(*args, **kw)
        target = path if file == "settings" else tmp_path / "registry.yaml"
        key, _, value = target.read_text().partition(":")
        target.write_text(f"{key}: {SENTINEL}\n{key}:{value}")
        return path
    if cli == "model_probe":
        assert host.main(["--config", str(real(tmp_path)), "prepare"]) == 0
    monkeypatch.setattr(sys.modules[__name__], "_settings", doubled)
    rec, cfg = Recorder(), str(doubled(tmp_path))
    argv = ["--config", cfg] + (["publish"] if cli == "model_probe" else [])
    module = {"funded_depth": fd, "model_probe": host, "spend_export": se}[cli]
    more = {"funded_depth": {"router": _router(["alpha", "beta"], {})}, "model_probe": {"api": _answers()}}.get(cli, {})
    assert module.main(argv, io=rec.io(), **more) == 2
    assert SENTINEL not in repr(rec.checks) and [c["status"] for c in rec.checks] == ["error"] * (file == "registry")
    assert rec.sql == []  # refused before anything was read or written


@pytest.mark.parametrize("argv", [["--SENT"], ["--config"], ["--config", "x", "SENT"], ["--config", "x", "agent", "a", "SENT"]])
@pytest.mark.parametrize("module", [dr, fd, host, se])
def test_a_refused_command_line_is_not_repeated(module, argv, capsys):
    with pytest.raises(SystemExit) as refused:
        module.main([a.replace("SENT", SENTINEL) for a in argv])
    assert refused.value.code == 2 and SENTINEL not in "".join(capsys.readouterr())


def test_an_offer_that_repeats_its_list_is_refused(tmp_path, monkeypatch):
    """The second list would hide a model that the router offers and nobody declared."""
    import krepis.http_retry
    body = b'{"data": [{"id": "alpha"}, {"id": "rogue"}], "data": [{"id": "alpha"}]}'
    monkeypatch.setattr(krepis.http_retry, "request_with_retry",
                        lambda *a, **k: SimpleNamespace(content=body, raise_for_status=lambda: None))
    settings = RouterProbeSettings.load(_settings(tmp_path))
    with pytest.raises(ValueError):
        fd.live_router(settings, "k").list_models()


def test_settings_are_the_one_home_of_router_env(tmp_path):
    settings = RouterProbeSettings.load(_settings(tmp_path))
    settings.export_router_env()
    assert os.environ["KREPIS_LITELLM_PROXY_URL"] == "https://example.net:8443"
    for bad in ({"exec_context": "mars"}, {"cli_lanes": {"a": ()}, "skipped_lanes": {"a": "why"}}):
        with pytest.raises(ValueError):
            RouterProbeSettings.model_validate({**settings.model_dump(), **bad})


# --- declared routes: the real client and SDK, against servers on this host -----------------------

ASKED_FOR = {"tool_choice": {"tool_calls": [{"id": "1", "type": "function", "function": {"name": dr.TOOL, "arguments": '{"value": "Paris"}'}}]},
             "response_format": {"content": '{"answer": "Paris"}'}}


def _message_of(body):
    """What a model that honours every request answers."""
    return next((shape for key, shape in ASKED_FOR.items() if key in body), {"content": "Paris"})


def _tool(name, arguments, **more):
    return {"tool_calls": [{"id": "1", "type": "function", "function": {"name": name, "arguments": arguments}}], **more}


def _obeys_the_text_only(body):
    """A model that ignores both flags but does whatever the prompt names."""
    prompt = body["messages"][-1]["content"]
    if dr.TOOL in prompt:
        return _tool(dr.TOOL, '{"value": "ok"}')
    return {"content": '{"answer": "ok"}' if "json" in prompt.lower() else "Paris"}


class Server:
    """A router edge, an egress proxy or an endpoint that always fails.

    *answer* takes a request body to ``(status, message)``; ``None`` for it drops the connection."""

    def __init__(self, health=200, answer=lambda body: (200, _message_of(body)), upstream=None):
        self.health, self.answer, self.upstream, self.asked = health, answer, upstream, []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.reply(outer.health, {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                outer.asked.append(body)
                if outer.upstream and self.headers.get("X-Upstream-Host") != outer.upstream:
                    return self.reply(400, {"error": {"message": f"missing-host-header {SENTINEL}"}})
                answer = outer.answer(body)
                if answer is None:
                    return self.connection.close()
                status, message = answer
                if self.path == "/v1/messages" and status == 200:
                    return self.reply(200, {
                        "id": "x", "type": "message", "role": "assistant", "model": body["model"], "stop_sequence": None,
                        "stop_reason": message.get("finish", "end_turn"), "usage": {"input_tokens": 1, "output_tokens": 0},
                        "content": [{"type": "text", "text": message["content"]}] if message["content"] else []})
                self.reply(status, {"error": {"message": message.get("error_message", SENTINEL)}} if status != 200 else {
                    "id": "x", "object": "chat.completion", "created": 1, "model": body["model"],
                    "usage": {"prompt_tokens": 1, "completion_tokens": message.get("tokens", 1), "total_tokens": 2},
                    "choices": [{"index": 0, "finish_reason": message.get("finish", "stop"), "message": {
                        "role": "assistant", "content": None, **{k: v for k, v in message.items() if k not in ("finish", "tokens")}}}]})

            def reply(self, status, document):
                text = json.dumps(document).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(text)))
                self.end_headers()
                self.wfile.write(text)

            def log_message(self, *_):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def stop(self):
        self.http.shutdown()
        self.http.server_close()


class Declared:
    """One host: its edge, its egress proxy, the endpoint that always fails, and the registry."""

    def __init__(self, tmp_path, monkeypatch):
        for name, value in {"KREPIS_DLP_DISABLED": "1", "LITELLM_MASTER_KEY": SENTINEL, "ALPHA_ENGINE_SECRETS_SOURCE": "env"}.items():
            monkeypatch.setenv(name, value)
        self.tmp_path, self.settings = tmp_path, {}
        self.edge, self.proxy, self.failing = Server(), Server(upstream="up.example.com"), Server(health=503)
        row = {"status": "active", "route": "egress_proxy", "reachable_from": ["ec2"], "api_base": self.proxy.url,
               "upstream_host": "up.example.com", "cost_per_1m_input": 1.0, "cost_per_1m_output": 2.0}
        self.tool = {**row, "id": "tool-row", "provider": "p1", "model": "m-tool", "capabilities": {"tool_choice": True},
                     "reachable_from": ["ec2", "laptop"]}
        self.json = {**row, "id": "json-row", "provider": "p2", "model": "m-json", "params": {"structured_outputs": True, "max_tokens": 1024}}
        self.chaos = {**row, "id": "chaos", "provider": "p1", "model": "m-chaos", "route": "direct",
                      "api_base": self.failing.url, "chaos_probe": True}
        self.groups = {"low": ["tool-row", "json-row"], "med": ["tool-row"], "high": ["json-row"], "chaos_probe": ["chaos"]}

    def run(self, rec=None, **kw):
        """``(exit code, {finding key: detail}, recorder)``."""
        registry = {"schema_version": 1, "models": [self.tool, self.json, self.chaos], "model_groups": self.groups}
        settings = RouterProbeSettings.load(_settings(self.tmp_path, registry, router_credential_secret="LITELLM_MASTER_KEY", **self.settings))
        rec = rec or Recorder()
        code = dr.run(settings.model_copy(update={"router_url": self.edge.url}), rec.io(), now=NOW, **kw)
        return code, {f["key"]: f["detail"] for f in rec.checks[-1]["findings"]} if rec.checks else {}, rec


@pytest.fixture
def declared(tmp_path, monkeypatch):
    made = Declared(tmp_path, monkeypatch)
    yield made
    for server in (made.edge, made.proxy, made.failing):
        server.stop()


def test_each_declared_flag_and_each_direct_route_is_asked_once(declared):
    """Also the undamaged run that every case below damages."""
    code, found, rec = declared.run()
    assert (code, found, rec.checks[0]["status"]) == (0, {}, "ok")
    assert [body["model"] for body in declared.edge.asked] == ["tool-row", "json-row"]
    # one call for each group, though low and med share a model; the endpoint that fails is only asked for its health
    assert sorted((b["model"], b["max_tokens"]) for b in declared.proxy.asked) == [("m-json", 1024), ("m-tool", 4096), ("m-tool", 4096)]
    assert declared.failing.asked == [] and rec.alerts == rec.sql == [] and rec.checks[0]["cadence_minutes"] == 10080
    # tool_choice, structured_outputs; 3 fallbacks; low, med, high refused in lambda and ci, and high on the laptop
    assert rec.checks[0]["extra"]["coverage"]["owed"] == 12
    assert rec.checks[0]["extra"]["direct_routes_not_reachable_from_here"] == ["low:laptop", "med:laptop"]


def _on(server, answer):
    return lambda d: setattr(getattr(d, server), "answer", answer)


TOOL_ITEM, JSON_ITEM = "tool_choice:tool-row", "structured_outputs:json-row"
TOOL_ROUTES = ["fallback:low:ec2", "fallback:med:ec2"]


#: One damage each: what is done to the host, the exit code, and the items it touches.
DAMAGED = {
    "a flag the model ignores": (_on("edge", lambda body: (200, {"content": "ok"})), 3, [TOOL_ITEM, JSON_ITEM]),
    "a model that follows the prompt and ignores the flags": (_on("edge", lambda body: (200, _obeys_the_text_only(body))),
                                                              3, [TOOL_ITEM, JSON_ITEM]),
    **{f"a tool call with {what}": (_on("edge", lambda body, call=call: (200, call if "tools" in body else _message_of(body))), code, [TOOL_ITEM])
       for what, call, code in (("another name", _tool("other", '{"value": "Paris"}'), 3), ("arguments not json", _tool(dr.TOOL, "not json"), 3),
                                ("no declared field", _tool(dr.TOOL, "{}"), 3), ("a field of another type", _tool(dr.TOOL, '{"value": 1}'), 3),
                                ("arguments cut off", _tool(dr.TOOL, '{"val', finish="length"), 3))},
    "json of another shape": (_on("edge", lambda body: (200, {"content": '{"answer": 1}'} if "response_format" in body
                                                       else _message_of(body))), 3, [JSON_ITEM]),
    "a flag the provider refuses": (_on("edge", lambda body: (400, {})), 3, [TOOL_ITEM, JSON_ITEM]),
    "an answer cut off": (_on("edge", lambda body: (200, {"content": '{"ans', "finish": "length"})), 3, [TOOL_ITEM, JSON_ITEM]),
    "thinking that used up the limit": (_on("edge", lambda body: (200, {"content": "", "tokens": dr.MAX_TOKENS})), 3, [TOOL_ITEM, JSON_ITEM]),
    "a busy provider": (_on("edge", lambda body: (429, {})), 3, [TOOL_ITEM, JSON_ITEM]),
    "a provider down": (_on("edge", lambda body: (503, {})), 3, [TOOL_ITEM, JSON_ITEM]),
    "a lost connection": (_on("edge", lambda body: None), 3, [TOOL_ITEM, JSON_ITEM]),
    "the router down": (lambda d: d.edge.stop(), 3, [TOOL_ITEM, JSON_ITEM]),
    "a direct route that refuses": (lambda d: setattr(d.proxy, "upstream", "another.example.com"), 3, [*TOOL_ROUTES, "fallback:high:ec2"]),
    "a direct route whose provider fails": (_on("proxy", lambda body: (500, {}) if body["model"] == "m-tool" else (200, {"content": "Paris"})),
                                            3, TOOL_ROUTES),
    "a direct route that drops the call": (_on("proxy", lambda body: None if body["model"] == "m-tool" else (200, {"content": "Paris"})),
                                           3, TOOL_ROUTES),
    "a direct route whose answer is empty": (_on("proxy", lambda body: (200, {"content": "" if body["model"] == "m-tool" else "Paris"})),
                                             3, TOOL_ROUTES),
    "the egress proxy down": (lambda d: d.proxy.stop(), 3, [*TOOL_ROUTES, "fallback:high:ec2"]),
    "the failing endpoint healthy": (lambda d: setattr(d.failing, "health", 200), 3, None),
    "no failing endpoint declared": (lambda d: d.chaos.pop("chaos_probe") and d.groups.pop("chaos_probe"), 2, ["input"]),
    "nothing asked": (lambda d: d.groups.update(low=["chaos"], med=["chaos"], high=["chaos"]) or d.tool.pop("capabilities")
                      and d.json.pop("params"), 2, ["measurements"]),
}


@pytest.mark.parametrize("case", sorted(DAMAGED))
def test_what_the_deployment_does_not_do_is_found_and_what_could_not_be_asked_is_unmeasured(declared, caplog, capsys, case):
    damage, code, items = DAMAGED[case]
    caplog.set_level("INFO", "krepis.router_probes")
    damage(declared)
    got, found, rec = declared.run()
    assert (got, rec.checks[0]["status"]) == (code, "error")
    if items is None:  # every group item, and none of the capabilities
        assert len(found) == 10 and {TOOL_ITEM, JSON_ITEM}.isdisjoint(found)
    else:
        assert sorted(found) == sorted(items)
    if not case.startswith("the router down"):
        assert len(declared.edge.asked) == (0 if items in (["input"], ["measurements"]) else 2)  # a refused or lost call is paid for once
    own = "".join(r.getMessage() for r in caplog.records if r.name.startswith("krepis.router_probes"))
    assert SENTINEL not in repr(rec.checks) + own + "".join(capsys.readouterr())


@pytest.mark.parametrize("status, message", [(402, {}), (429, {"error_message": "insufficient balance or no resource package"})])
@pytest.mark.parametrize("server, items", [("edge", [TOOL_ITEM, JSON_ITEM]), ("proxy", [*TOOL_ROUTES, "fallback:high:ec2"])])
def test_an_account_without_credit_is_named_and_does_not_make_the_check_red(declared, status, message, server, items):
    _on(server, lambda body: (status, message))(declared)
    code, found, rec = declared.run()
    assert (code, rec.checks[0]["status"], rec.alerts) == (3, "attention", [])
    assert set(found) == set(items)
    assert all("has no credit" in detail for detail in found.values())


def test_a_fallback_that_is_refused_for_another_reason_still_fails(declared):
    declared.proxy.answer = lambda body: (429, {}) if body["model"] == "m-json" else (200, _message_of(body))
    code, found, rec = declared.run()
    assert (code, rec.checks[0]["status"], list(found)) == (3, "error", ["fallback:high:ec2"])
    assert len(rec.alerts) == 1


def test_a_setting_only_one_group_sends_is_asked_though_another_group_shares_its_model(declared):
    """The provider refuses the thinking level of one of two rows for the same model."""
    declared.tool["params"] = {"reasoning": {"effort": "low"}}
    declared.json.update({k: declared.tool[k] for k in ("provider", "model")}, params={"reasoning": {"effort": "max"}})
    declared.proxy.answer = lambda body: (400, {}) if '"max"' in json.dumps(body) else (200, _message_of(body))
    code, found, rec = declared.run()
    assert (code, list(found)) == (EXIT_FINDING, ["fallback:high:ec2"])
    assert [kw["condition"] for _, kw in rec.alerts] == ["router-declared-routes:WARNING:fallback:high:ec2"]


def test_a_run_that_is_out_of_time_says_so_before_systemd_ends_it(declared, monkeypatch):
    clock, longest = [0.0], next(m.le for m in RouterProbeSettings.model_fields["request_timeout_s"].metadata if hasattr(m, "le"))
    monkeypatch.setattr(dr, "monotonic", lambda: clock[0])

    def slow(body):
        clock[0] += longest
        return 200, _message_of(body)
    declared.edge.answer = slow
    _deploys(declared, _with_a_new_row(declared))
    code, found, rec = declared.run()
    assert (code, rec.checks[0]["status"]) == (EXIT_FINDING, "error")
    assert len(declared.edge.asked) == 3 and declared.proxy.asked and "out of time" in found["tool_choice:new-row"]
    unit = Path(__file__).parent / "fixtures/host_jobs_units/krepis-declared-routes.service"
    limit = int(unit.read_text().split("TimeoutStartSec=")[1].split()[0])
    assert dr.BUDGET_S + 3 * longest + 60 <= limit  # connect, send and read each wait that long


def test_a_route_given_where_the_registry_declares_none_is_found(declared, monkeypatch):
    real = dr.router.resolve_group_spec
    monkeypatch.setattr(dr.router, "resolve_group_spec", lambda group, *, exec_context, **kw: real(group, exec_context="ec2", **kw))
    code, found, _ = declared.run()
    assert code == EXIT_FINDING and sorted(found) == sorted(
        [f"refusal:{group}:{context}" for group in ("low", "med", "high") for context in ("lambda", "ci")] + ["refusal:high:laptop"])
    assert len(declared.proxy.asked) == 3  # and nothing was sent there


def test_a_host_without_direct_routes_is_healthy_when_every_group_refuses_and_only_then(declared):
    declared.settings["direct_routes"] = False
    code, found, _ = declared.run()
    assert code == EXIT_FINDING and set(found) == {f"refusal:{group}:ec2" for group in declared.groups if group != "chaos_probe"}
    assert not declared.proxy.asked  # a route that must not exist gets no prompt
    declared.proxy.stop()
    assert declared.run()[:2] == (0, {})


def test_a_weekly_check_that_was_not_stored_is_not_ok(declared):
    rec = Recorder()
    good = rec.io()
    rec.io = lambda: dataclasses.replace(good, publish_check=_raise)
    assert declared.run(rec)[0] == 2


@pytest.mark.parametrize("defect", sorted(BAD_REGISTRIES))
def test_declared_routes_refuses_a_registry_it_cannot_examine(tmp_path, defect):
    rec = Recorder()
    assert dr.main(["--config", str(_settings(tmp_path, BAD_REGISTRIES[defect]))], io=rec.io()) == 2
    assert [c["status"] for c in rec.checks] == ["error"]


def _deploys(declared, *steps):
    """The settings file's registry goes through *steps* (text, or None to remove it), one per question asked of the edge."""
    path, left, answer = declared.tmp_path / "registry.yaml", list(steps), declared.edge.answer

    def deploy(body):
        if left:
            text = left.pop(0)
            path.unlink() if text is None else path.write_text(text)
        return answer(body)
    declared.edge.answer = deploy


def _with_a_new_row(declared, name="new-row"):
    new = {**declared.tool, "id": name, "model": f"m-{name}"}
    return yaml.safe_dump({"schema_version": 1, "models": [declared.tool, declared.json, declared.chaos, new],
                           "model_groups": {**declared.groups, "low": [*declared.groups["low"], name]}})


def test_a_registry_deployed_during_the_run_is_the_one_that_is_asked(declared):
    _deploys(declared, _with_a_new_row(declared))
    code, found, rec = declared.run()
    assert (code, found, len(rec.checks), rec.checks[0]["extra"]["coverage"]["owed"]) == (0, {}, 1, 13)
    assert rec.checks[0]["extra"]["registry_sha256"] == hashlib.sha256((declared.tmp_path / "registry.yaml").read_bytes()).hexdigest()
    # the first attempt keeps to its own registry; the second asks everything, the new row too
    assert [b["model"] for b in declared.edge.asked] == ["tool-row", "json-row", "tool-row", "json-row", "new-row"]


@pytest.mark.parametrize("last, item", [("another deploy", "registry"), (None, "input"), ("models: [", "input")])
def test_a_run_whose_registry_is_not_the_deployed_one_is_not_ok(declared, last, item):
    again = _with_a_new_row(declared)
    # the first attempt asks the edge twice, so the third step lands in the second attempt
    _deploys(declared, *([again, again, _with_a_new_row(declared, "newer-row")] if item == "registry" else [last]))
    code, found, rec = declared.run()
    assert (code, list(found), rec.checks[0]["status"]) == (2, [item], "error")


def test_what_a_registry_that_is_gone_answered_is_not_alerted(declared):
    again = _with_a_new_row(declared)
    declared.edge.answer = lambda body: (400, {})  # every flag is refused: findings, in both attempts
    _deploys(declared, again, again, _with_a_new_row(declared, "newer-row"))
    code, found, rec = declared.run()
    assert (code, list(found), rec.alerts, rec.checks[0]["extra"]["coverage"]["owed"]) == (2, ["registry"], [], 1)
    assert rec.checks[0]["extra"]["registry_sha256"] is None


#: What a row can say about each thing that a direct route depends on; ``DROP`` leaves the key out.
DROP = object()
ROW_SAYS = {
    "provider": ["openai", "anthropic", DROP], "status": ["active", DROP, None, "deprecated"], "execution_transport": [DROP, "native"],
    "reachable_from": [["ec2"], [], ["laptop"], DROP],
    "endpoints": [DROP, None, {}, {"openai": ""}, {"openai": None}, {"openai": "http://127.0.0.1:1/"}, {"anthropic": "http://127.0.0.1:1"}],
    "api_base": [DROP, "", "http://127.0.0.1:1/v1/"], "route": ["direct", "openrouter"],
}


def test_the_registry_declares_a_direct_route_exactly_where_the_real_resolver_gives_one(declared, monkeypatch):
    """Every kind of row, alone in a group and behind a live row that is not reachable from here."""
    rows = [{"id": f"row-{n}", "model": f"m-{n}", **{k: v for k, v in zip(ROW_SAYS, said, strict=True) if v is not DROP}}
            for n, said in enumerate(itertools.product(*ROW_SAYS.values()))]
    away = {"id": "away", "provider": "p1", "model": "m", "status": "active", "route": "direct", "reachable_from": [], "api_base": "http://x"}
    groups = {**{f"alone-{r['id']}": [r["id"]] for r in rows}, **{f"behind-{r['id']}": ["away", r["id"]] for r in rows}}
    registry = dr.Registry(declared.tmp_path, {"models": [away, *rows], "model_groups": groups})
    monkeypatch.setattr("krepis.model_registry.load_registry", lambda path: registry)
    monkeypatch.setattr(dr.router, "_litellm_edge_admission", lambda: (False, "", []))
    monkeypatch.setenv("LLM_MODEL_REGISTRY_PATH", str(declared.tmp_path))
    given = {}
    for group in groups:
        try:
            given[group] = bool(dr.router.resolve_group_spec(group, exec_context="ec2", max_tokens=1))
        except ValueError:
            given[group] = False
    assert given == {group: dr.has_direct_route(registry, group, "ec2") for group in groups}
    assert 0 < sum(given.values()) < len(given)


@pytest.mark.parametrize(("message", "code", "found"), [
    ({"content": "Paris"}, 0, []), ({"content": " "}, 3, ["fallback:high:ec2"]), ({"content": ""}, 3, ["fallback:high:ec2"]),
    ({"content": "", "finish": "max_tokens"}, 3, ["fallback:high:ec2"])])
def test_an_anthropic_members_direct_route_is_asked_on_its_own_wire(declared, message, code, found):
    """Asked on the OpenAI wire it has no route, and a refusal was recorded as what the registry declares.
    An answer without text was recorded as an answer."""
    del declared.json["api_base"]
    declared.json.update(provider="anthropic", endpoints={"anthropic": declared.proxy.url})
    declared.groups["low"] = ["tool-row"]
    declared.proxy.answer = lambda body: (200, message if body["model"] == "m-json" else {"content": "Paris"})
    got = declared.run()
    assert (got[0], sorted(got[1])) == (code, found)
    assert [b["model"] for b in declared.proxy.asked].count("m-json") == 1


def test_a_direct_route_at_the_providers_default_endpoint_is_asked(declared, monkeypatch):
    monkeypatch.setitem(PROVIDER_REGISTRY, "openai", dataclasses.replace(PROVIDER_REGISTRY["openai"], base_url=declared.proxy.url))
    declared.proxy.upstream = None
    declared.json.update(provider="openai", route="direct", endpoints={"openai": ""})
    assert declared.run()[:2] == (0, {})
    assert sorted(b["model"] for b in declared.proxy.asked) == ["m-json", "m-tool", "m-tool"]


def test_findings_with_different_causes_are_not_one_alert() -> None:
    account = _common.Account(logging.getLogger("test"), "run-1")
    host.account_result(
        account,
        mp.ProbeResult("lane-a", "agent", "subscription", "unavailable", reason="agent_failed", detail="exit 1", thinking="not_observed", calls=[]),
    )
    host.account_result(
        account,
        mp.ProbeResult("model-b", "api", "p1", "fail", reason="payment_required", detail="402", thinking="not_observed", calls=[{"measured": True}]),
    )
    host.account_result(
        account,
        mp.ProbeResult("model-c", "api", "p1", "ok", reason=None, detail="", thinking="not_observed", calls=[{"measured": True}]),
    )
    account.owe("plain")
    account.find("plain", "no cause attached")
    by_key = {f["key"]: f for f in account.findings()}
    assert by_key["lane-a"]["condition"] == "agent_failed"
    assert by_key["model-b"]["condition"] == "payment_required"
    assert by_key["model-c"]["condition"] == "thinking_not_observed"
    assert "condition" not in by_key["plain"]


def test_an_account_out_of_credit_is_told_from_a_broken_route() -> None:
    models = ["m-ok", "m-unfunded", "m-broken"]
    pop = fd.Population(
        probe=models,
        owed=models,
        offered=frozenset(models),
        skipped=[],
        chaos=frozenset(),
        groups={"short-unfunded": ["m-ok", "m-unfunded"], "short-broken": ["m-ok", "m-broken"]},
        providers={"m-ok": "p1", "m-unfunded": "p2", "m-broken": "p3"},
    )
    results: list[fd.Entry] = [
        {"model": "m-ok", "verdict": "servable", "http_status": 200, "detail": "", "duration_s": 0.1},
        {"model": "m-unfunded", "verdict": "unfunded", "http_status": 402, "detail": "", "duration_s": 0.1},
        {"model": "m-broken", "verdict": "upstream_error", "http_status": 500, "detail": "", "duration_s": 0.1},
    ]
    account = _common.Account(logging.getLogger("test"), "run-2", owed=["m-ok", "m-unfunded", "m-broken", "group:short-unfunded", "group:short-broken"])
    fd.account_entries(account, results, pop)
    fd.account_groups(account, results, pop, 2)
    by_key = {f["key"]: f for f in account.findings()}
    assert by_key["m-unfunded"]["condition"] == "unfunded"
    assert by_key["m-broken"]["condition"] == "upstream_error"
    assert by_key["group:short-unfunded"]["condition"] == "unfunded"
    assert by_key["group:short-broken"]["condition"] == "group_depth"
