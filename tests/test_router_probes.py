"""krepis.router_probes: the spend export and the account it finishes through, offline.

Every external system is a fake injected through ``HostIO``; no test reaches a
network, a database or a bucket.
"""
from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
import logging
import os
import sys
import threading
import tracemalloc
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from krepis import alerts
from krepis.router_probes import _common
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
def _own_log_handlers(monkeypatch):
    """It replaces every handler, pytest's included."""
    monkeypatch.setattr(se, "start_logging", lambda own: None)


class Recorder:
    """A HostIO whose every call is kept for assertions."""

    def __init__(self, connect=None):
        self.objects, self.checks, self.alerts = {}, [], []
        self._connect = connect

    def io(self) -> HostIO:
        return HostIO(connect=self._connect or _raise, put_object=self._put, publish_check=self._check,
                      alert=self._alert)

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
           "metrics_dsn_parameter": "/x/DSN", "results_bucket": "bucket-x",
           "spend_export_prefix": "spend", "router_calls_table": "x.call", "state_dir": str(tmp_path / "state"),
           **over}
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump({"router_probes": doc}))
    (tmp_path / "state" / "spend").mkdir(parents=True, exist_ok=True, mode=0o755)
    return path


# --- exit 2: empty, malformed and partly unexaminable input -------------------------------------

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


def _bad_config(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"router_probes": {"region": "us-east-1"}}))
    return se.main(["--config", str(bad)], io=Recorder().io())


def _without_groups():
    return {k: v for k, v in REGISTRY.items() if k != "model_groups"}


#: One defect each, that the export must refuse to grade around.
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

CASES_NOT_MEASURED = {
    **{f"registry: {defect}": _export_case([_spend()], registry=registry) for defect, registry in BAD_REGISTRIES.items()},
    "table absent": _export_case(None),
    "spend empty": _export_case([], newest=None),
    "copy stopped within the day": _export_case([_spend()], newest=YESTERDAY),
    "no call that day": _export_case([_spend(started_at=YESTERDAY - timedelta(days=1))]),
    "served under an unrouted name": _export_case([_spend(), _spend(asked="nobody")]),
    "unknown served model": _export_case([_spend(), _spend(model="openai/unknown-x")]),
    "no price card": _export_case([_spend(), _spend(model="openai/m-chaos")]),
    **{f"no {column}": _export_case([_spend(), _spend(**{column: None})])
       for column in ("status", "model", "spend_usd", "input_tokens", "output_tokens")},
    **{f"no word on {what}": _export_case([_spend(), _spend("fallback_served", **{column: None})]) for what, column in {
        "a fallback": "fallbacks", "which group a fallback answered for": "group_asked"}.items()},
    "spend not finite": _export_case([_spend(), _spend(spend_usd=float("inf"))]),
    "a zoned time of the next UTC day": _export_case(
        [_spend(started_at=YESTERDAY.replace(hour=23, tzinfo=timezone(timedelta(hours=-5))))]),
    "config": _bad_config,
}


@pytest.mark.parametrize("case", sorted(CASES_NOT_MEASURED))
def test_a_run_that_did_not_examine_all_its_input_never_exits_ok(case, tmp_path):
    assert CASES_NOT_MEASURED[case](tmp_path) == 2


def test_a_healthy_run_is_ok_and_says_what_it_covered(tmp_path):
    _, code, _, rec = _export(tmp_path, [_spend()])
    coverage = rec.checks[0]["extra"]["coverage"]
    assert code == 0 and rec.checks[0]["status"] == "ok" and coverage["owed"] == coverage["ok"] > 0 and rec.alerts == []


@pytest.mark.parametrize("broken", ["publish_check", "put_object"])
def test_a_result_that_did_not_reach_a_store_is_not_ok(broken, tmp_path, caplog):
    caplog.set_level("INFO")
    rec = Recorder()
    good = rec.io()
    rec.io = lambda: dataclasses.replace(good, **{broken: _raise})
    assert _export(tmp_path, [_spend()], rec=rec)[1] == 2
    end = json.loads(caplog.messages[-1])
    assert (end["outcome"], end["check_published"]) == ("error", broken != "publish_check")


@pytest.mark.parametrize(("confirmed", "code"), [("a-uri", 0), (None, 2)])
def test_a_check_the_store_did_not_confirm_is_not_published(tmp_path, monkeypatch, confirmed, code):
    """The fleet check library never raises: it returns None when nothing was written."""
    monkeypatch.setitem(sys.modules, "nousergon_lib.fleet_check_result",
                        SimpleNamespace(build=lambda **kw: kw, emit=lambda envelope: confirmed))
    settings = RouterProbeSettings.load(_settings(tmp_path))
    io = dataclasses.replace(_store([_spend()], Recorder()), publish_check=live_io(settings, "x").publish_check)
    assert se.run(settings, io, dry_run=False, now=NOW) == code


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


def _run_with_a_finding(io):
    account = Account(logging.getLogger("t"), "r", ["x", "y"])
    account.ok("y")
    account.find("x", "bad", failing=True)
    return account.finish(io, check_id="probe", label="Probe")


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
        code = _run_with_a_finding(io)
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
    with pytest.raises(KeyboardInterrupt):
        _run_with_a_finding(io)
    dead[0] = False
    now[0] += timedelta(minutes=1)
    assert (_run_with_a_finding(io), sent) == (2, [])
    now[0] += timedelta(minutes=6)
    assert (_run_with_a_finding(io), len(sent)) == (EXIT_FINDING, 1)


def test_a_dry_run_writes_nothing_and_logs_no_error(tmp_path, caplog):
    caplog.set_level("INFO")
    rec = Recorder()
    settings = RouterProbeSettings.load(_settings(tmp_path))
    assert se.run(settings, _store([_spend(spend_usd=0)], rec), dry_run=True, now=NOW) == EXIT_FINDING  # a real run would alert it
    assert (rec.objects, rec.checks, rec.alerts) == ({}, [], [])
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


def test_of_two_overlapping_runs_the_second_waits_and_agrees(tmp_path):
    entered, go, rec, codes, working = threading.Event(), threading.Event(), Recorder(), [], []

    def connect():
        working.append(1)
        entered.set()
        assert go.wait(20) and len(working) == 1  # nobody else is inside
        working.clear()
        cur = Cur([_spend(started_at=datetime.now(timezone.utc) - timedelta(days=1, hours=1))])
        return cur.connection()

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
    assert len(rec.checks) == 2 and len({(c["status"], c["summary"]) for c in rec.checks}) == 1  # the same check again


@pytest.mark.parametrize("damage", ["another owner", "writable by others", "a link", "missing"])
def test_a_state_directory_another_user_could_write_is_not_used(tmp_path, damage, monkeypatch):
    cfg, path = _settings(tmp_path), tmp_path / "state" / "spend"
    if damage == "writable by others":
        path.chmod(0o777)
    elif damage == "another owner":
        monkeypatch.setattr(os, "geteuid", lambda: path.stat().st_uid + 1)
    else:
        path.rename(path.with_name("moved"))
        if damage == "a link":
            path.symlink_to("moved")
    assert se.main(["--config", str(cfg)], io=Recorder().io()) == 2


# --- no secret, body or exception text leaves the process --------------------------------------

SENTINEL = "sk-SENTINELSENTINELSENTINEL"
SENTINEL_TEXTS = (SENTINEL, SENTINEL[:8], SENTINEL[-4:], hashlib.sha256(SENTINEL.encode()).hexdigest()[:12])


class Leaky(Exception):
    """A driver or HTTP error that quotes a secret, as real ones do."""

    sqlstate = "08006"

    def __init__(self):
        super().__init__(f"dsn=postgres://u:{SENTINEL}@h body={SENTINEL}")


def _raise(*_, **__):
    raise Leaky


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
    cfg = _settings(tmp_path, results_bucket=SENTINEL, **{SENTINEL: 1})
    assert se.main(["--config", str(cfg)], io=rec.io()) == 2


@pytest.mark.parametrize("leak", [_leak_export, _leak_settings])
def test_no_secret_reaches_a_log_row_artifact_check_or_state_file(tmp_path, leak, caplog, capsys):
    caplog.set_level("INFO")
    rec = Recorder(connect=_raise)
    leak(tmp_path, rec)
    state = "".join(p.read_text() for p in (tmp_path / "state").rglob("*") if p.is_file())
    out = "".join([caplog.text, *capsys.readouterr(), repr((rec.objects, rec.checks, rec.alerts)), state])
    assert ("results_bucket" if leak is _leak_settings else "Leaky") in out  # the cause is still named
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
    ("callsite_id", ["krepis.model_check", "research.rank.v1", "a-b/c:d_e"],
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


@pytest.mark.parametrize("file", ["settings", "registry"])
def test_a_config_that_repeats_a_key_is_refused(tmp_path, file):
    """PyYAML keeps the last one, so a second ``models`` would quietly shrink what is owed."""
    path = _settings(tmp_path)
    target = path if file == "settings" else tmp_path / "registry.yaml"
    key, _, value = target.read_text().partition(":")
    target.write_text(f"{key}: {SENTINEL}\n{key}:{value}")
    rec = Recorder()
    assert se.main(["--config", str(path)], io=_store([_spend()], rec)) == 2
    assert SENTINEL not in repr(rec.checks) and [c["status"] for c in rec.checks] == ["error"] * (file == "registry")
    assert rec.objects == {}


@pytest.mark.parametrize("argv", [["--SENT"], ["--config"], ["--config", "x", "SENT"]])
def test_a_refused_command_line_is_not_repeated(argv, capsys):
    with pytest.raises(SystemExit) as refused:
        se.main([a.replace("SENT", SENTINEL) for a in argv])
    assert refused.value.code == 2 and SENTINEL not in "".join(capsys.readouterr())


def test_settings_refuse_a_context_nobody_knows(tmp_path):
    settings = RouterProbeSettings.load(_settings(tmp_path))
    with pytest.raises(ValueError):
        RouterProbeSettings.model_validate({**settings.model_dump(), "exec_context": "mars"})
