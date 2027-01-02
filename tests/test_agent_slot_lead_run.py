"""The host half of an API lead run: claim each start once, prove isolation before the run, and record or apply
only a plan for the listed track's repositories through the bot."""
from __future__ import annotations

import gzip
import io
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest
from botocore.exceptions import ClientError
from nousergon_lib.agent_pr import GITHUB

from krepis.agent_slot import agent_folder, failure_page, lead, lead_run, network, swap, traces
from krepis.agent_slot.settings import LeadBot, LeadSettings, S3Prefix

AGENT = "gen"
FIRE = "0123456789abcdef"
PROPOSAL = FIRE * 2
BOT = LeadBot(function="example-bot:leads", role="example-invoke", owner="example")
RUNS_TARGET = f"/var/lib/agent/{lead_run.RUNS}"
TRACKS = [{"runner": "api", "repo": "example/tools", "number": 7},
          {"runner": "api", "repo": "example/library", "number": 9},
          {"runner": "routine", "repo": "example/tools", "number": 8}]


def done(argv, stdout="", code=0):
    return subprocess.CompletedProcess(argv, code, stdout, "")


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    runs = tmp_path / "state" / lead_run.RUNS
    runs.mkdir(parents=True)
    return runs


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "agens.json"
    path.write_text(json.dumps({"leads": {"tracks": TRACKS, "run": {"out_path": f"/var/lib/agent/{lead_run.RUNS}"}}}))
    return path


@pytest.fixture(autouse=True)
def isolated_probe(monkeypatch):
    monkeypatch.setattr(network, "probe", lambda *a, **k: network.Isolation((), (), {"probed": 5}))


def plan(*actions):
    """A plan as Agens writes it: each action named by `kind` or `action`, its repository optional."""
    return list(actions) or [
        {"kind": "comment", "number": 12, "body": "Done."},
        {"kind": "edit_issue", "number": 12, "labels_add": ["done"]},
        {"action": "blocked_by", "repo": "example/tools", "number": 12, "by": 3},
    ]


def sent():
    """The bot requests the default plan becomes."""
    return [
        {"action": "issue-comment", "repo": "tools", "number": 12, "body": "Done."},
        {"action": "issue-edit", "repo": "tools", "number": 12, "labels_add": ["done"]},
        {"action": "issue-blocked-by", "repo": "tools", "number": 12, "by": 3},
    ]


def result(**fields):
    return {"fire": FIRE, "track": "example/tools#7", "actions": plan(), "stopped": "Planned #12.", **fields}


def setup_run(folder, written=None, aws=None):
    """A claimed start, and a command that answers the AWS probe and writes the run's result."""
    (folder / f"claimed-{FIRE}.json").write_text(json.dumps({"fire": FIRE, "track": "example/tools#7"}))
    calls = []

    def command(argv, *, timeout):
        calls.append(argv)
        if argv[-2:] == ["-e", lead_run.AWS_PROBE]:
            return done(argv, json.dumps(aws or {"env": [], "files": []}))
        if "lead" in argv and "run" in argv:
            (folder / f"{FIRE}.json").write_text(written if isinstance(written, str) else json.dumps(
                written if written is not None else result()))
            return done(argv)
        raise AssertionError(argv)
    return calls, command


def without_result(folder, stdout="", code=0):
    """A claimed start and a command that ends the run without writing its result file."""
    (folder / f"claimed-{FIRE}.json").write_text(json.dumps({"fire": FIRE, "track": "example/tools#7"}))

    def command(argv, *, timeout):
        if argv[-2:] == ["-e", lead_run.AWS_PROBE]:
            return done(argv, json.dumps({"env": [], "files": []}))
        if "lead" in argv and "run" in argv:
            return done(argv, stdout, code)
        raise AssertionError(argv)
    return command


def finish(folder, config, command, asked, ask=None, apply="record"):
    def answer(request):
        asked.append(request)
        return {"outcome": "ok", "run_id": f"run-{len(asked)}"}
    return lead_run.finish(agent=AGENT, fire=FIRE, command=command, podman="podman", container="agent-gen",
                           entrypoint=["node", "cli.js"], config_target="/etc/agens.json", config_source=config,
                           folder=folder, runs_target=RUNS_TARGET, bot=BOT, ask=ask or answer, apply=apply)


def test_each_start_is_claimed_once_and_starts_its_own_run_unit(folder: Path) -> None:
    (folder / f"start-{FIRE}.json").write_text("{}")
    (folder / "start-..%2f.json").write_text("{}")
    calls = []
    started, failed = lead_run.dispatch(folder, AGENT, lambda argv, *, timeout: calls.append(argv) or done(argv),
                                      swap_root=folder.parent / "swap")
    assert (started, failed) == ([FIRE], ["start_name_refused"])
    assert calls == [["systemctl", "start", "--no-block", f"agent-lead-{AGENT}@run-{FIRE}.service"]]
    assert (folder / f"claimed-{FIRE}.json").exists()
    assert lead_run.dispatch(folder, AGENT, lambda argv, *, timeout: done(argv), swap_root=folder.parent / "swap") == ([], ["start_name_refused"])


def test_leads_apply_defaults_to_record_and_accepts_only_record_or_apply():
    assert LeadSettings().apply == "record"
    assert LeadSettings(apply="apply").apply == "apply"
    with pytest.raises(ValueError, match="apply"):
        LeadSettings(apply="send")


def test_a_run_records_its_plan_as_planned_and_sends_nothing_under_record(folder, config):
    calls, command = setup_run(folder)
    asked = []
    outcome = finish(folder, config, command, asked)
    assert asked == [] and outcome["aws_visible"] == 0
    assert (outcome["planned"], outcome["applied"], outcome["refused"]) == (3, 0, 0)
    assert outcome["run_id"] == FIRE
    assert calls[1][:4] == ["podman", "exec", "agent-gen", "node"] and calls[1][-5:-2] == ["run", "--fire", FIRE]
    assert sorted(path.name for path in folder.iterdir()) == [f"done-{FIRE}.json", f"outcome-{FIRE}.json"]
    assert json.loads((folder / f"outcome-{FIRE}.json").read_text()) == {
        "fire": FIRE, "outcome": "planned", "repo": "tools", "item": 12, "track": "example/tools#7",
        "actions": [{**action, "outcome": "planned"} for action in sent()],
        "said": "Planned #12."}


def test_a_long_comment_is_kept_in_the_run_s_file_and_never_splits_its_journal_line(folder, config):
    comment = {**plan()[0], "body": "é" * 60000}
    written = json.dumps(result(actions=[comment]), ensure_ascii=False)
    assert len(json.dumps(finish(folder, config, setup_run(folder, written)[1], []))) < 1000
    path = folder / f"outcome-{FIRE}.json"
    assert json.loads(path.read_text())["actions"] == [{**sent()[0], "body": "é" * 60000, "outcome": "planned"}]
    ended = path.stat().st_mtime
    [row] = lead_run.ledger(folder, AGENT, ended)
    assert (row["step"], row["item"]) == ("review", "example/tools#12")
    assert lead_run.ledger(folder, AGENT, ended + lead_run.LEDGER_KEEP_S + 1) == []


@pytest.mark.parametrize("repo_field", [
    pytest.param({}, id="omitted-action-repo"),
    pytest.param({"repo": None}, id="null-action-repo"),
])
def test_a_run_applies_its_plan_as_ordered_bot_requests_under_apply(folder, config, repo_field):
    actions = plan()
    actions[0].update(repo_field)
    _, command = setup_run(folder, result(actions=actions))
    asked = []
    outcome = finish(folder, config, command, asked, apply="apply")
    assert asked == sent()
    assert (outcome["planned"], outcome["applied"], outcome["refused"]) == (3, 3, 0)
    assert outcome["run_id"] == FIRE
    assert json.loads((folder / f"outcome-{FIRE}.json").read_text()) == {
        "fire": FIRE, "outcome": "applied", "repo": "tools", "item": 12, "track": "example/tools#7",
        "actions": [{**action, "outcome": "applied"} for action in sent()],
        "said": "Planned #12."}


def _track_repos(config, repos):
    settings = json.loads(config.read_text())
    settings["leads"]["tracks"][0]["repos"] = repos
    config.write_text(json.dumps(settings))


def test_lead_page_shows_no_work(folder, config):
    _track_repos(config, ["example/app"])
    create = {"kind": "create_issue", "repo": "example/app", "title": "Ship", "body": "Ready"}
    actions = [create, *plan(), {**create, "title": "Follow up"}]
    _, command = setup_run(folder, result(actions=actions))
    replies = iter([{"outcome": "ok", "number": 25}, *[{"outcome": "ok"} for _ in actions[1:]]])
    finish(folder, config, command, [], ask=lambda request: next(replies), apply="apply")
    outcome = json.loads((folder / f"outcome-{FIRE}.json").read_text())
    assert outcome["actions"][0]["number"] == 25
    [row] = lead_run.ledger(folder, AGENT, time.time())
    assert row["planned"] == ["example/app#25", "example/tools#12"]
    assert row["refused"] == []
    assert row["needs_person"] == []


@pytest.mark.parametrize("question", ["which of the two?", "x" * 301])
def test_question_lost_between_run_and_page(folder, config, question):
    written = result(stopped=f"needs_decision #12: {question}", served="provider/model")
    _, command = setup_run(folder, written)
    _file(folder, f"claimed-{FIRE}.json", {"fire": FIRE, "track": written["track"], "run": 2, "runs": 4})
    [working] = lead_run.ledger(folder, AGENT, time.time())
    assert working["refused"] == []
    assert working["planned"] == [] and working["needs_person"] == [] and working["model"] is None
    line = finish(folder, config, command, [])
    assert "needs_person" not in line and "model" not in line
    outcome = json.loads((folder / f"outcome-{FIRE}.json").read_text())
    [row] = lead_run.ledger(folder, AGENT, time.time())
    assert (row["run"], row["runs"]) == (2, 4)
    assert row["model"] == outcome["model"] == written["served"]
    assert row["said"] == written["stopped"][:lead_run.MAX_SAID]  # the agent tells how a track is from the lead's words
    assert row["needs_person"] == outcome["needs_person"] == [
        {"item": "example/tools#12", "question": question[:lead_run.MAX_QUESTION]}]


def test_unplanned_issue_keeps_its_listed_repository_through_the_run(folder, config):
    _track_repos(config, ["example/app"])
    _, command = setup_run(folder, result(repo="app", actions=[]))
    finish(folder, config, command, [])
    outcome = json.loads((folder / f"outcome-{FIRE}.json").read_text())
    assert outcome["repo"] == "app"
    [row] = lead_run.ledger(folder, AGENT, time.time())
    assert row["item"] == "example/app#12"


@pytest.mark.parametrize(("fields", "expected"), [
    ({"repo": "ops"}, "org/ops#1754"),
    ({"repo": "ops", "actions": [{"repo": "tracker", "number": 1754}]}, "org/ops#1754"),
    ({}, None),
    ({"repo": "org/ops"}, None),
    ({"repo": ".."}, None),
    ({"actions": [{"repo": "ops", "number": 12}]}, None),
    ({"actions": [{"repo": "ops", "number": 1754}]}, "org/ops#1754"),
    ({"repo": "bad/name", "actions": [{"repo": "ops", "number": 1754}]}, "org/ops#1754"),
])
def test_ledger_never_guesses_the_track_repository_for_an_issue(folder, fields, expected):
    _file(folder, f"outcome-{FIRE}.json", {"fire": FIRE, "track": "org/tracker#9", "outcome": "opened",
                                         "item": 1754, **fields})
    [row] = lead_run.ledger(folder, AGENT, time.time())
    assert (row["item"], row["run"], row["runs"]) == (expected, None, None)
    assert (row["said"], row["needs_person"], row["model"]) == (None, [], None)


@pytest.mark.parametrize(("actions", "expected"), [([], None), ([{"repo": "app", "number": 12}], "example/app#12")])
def test_old_question_survives_without_guessing_the_run_item(folder, actions, expected):
    needs = [{"item": "example/tools#12", "question": "Retry?"}]
    _file(folder, f"outcome-{FIRE}.json", {"fire": FIRE, "track": "example/tools#7", "outcome": "planned",
                                         "item": 12, "needs_person": needs, "actions": actions})
    [row] = lead_run.ledger(folder, AGENT, time.time())
    assert row["item"] == expected and row["needs_person"] == needs


@pytest.mark.parametrize("fields", [
    {"model": {}},
    {"needs_person": [{"question": "Missing item"}]},
    {"actions": {}},
    {"actions": [sent()[0], {"action": "issue-edit", "repo": "tools"}]},
    {"actions": [{"action": "issue-create", "repo": {}, "outcome": "refused"}]},
    {"actions": [{"action": "issue-create", "repo": "tools", "number": 12, "outcome": "refused"}]},
    {"actions": [{**sent()[0], "action": [], "outcome": "refused"}]},
])
def test_malformed_outcome_details_do_not_reach_the_leads_record(folder, fields):
    _file(folder, f"outcome-{FIRE}.json", {"fire": FIRE, "track": "example/tools#7", "outcome": "planned", **fields})
    with pytest.raises(lead_run.Refused, match="lead_ledger_unreadable"):
        lead_run.ledger(folder, AGENT, time.time())


def test_an_action_without_a_positive_issue_number_is_refused_before_any_call(folder, config):
    for action in ({"kind": "edit_issue", "body": "x"}, {"kind": "comment", "number": 0, "body": "x"},
                   {"kind": "blocked_by", "number": "12", "by": 3}, {"kind": "comment", "number": True, "body": "x"}):
        asked = []
        with pytest.raises(lead_run.Refused, match="lead_result_refused"):
            finish(folder, config, setup_run(folder, result(actions=[action]))[1], asked, apply="apply")
        assert asked == []


def test_each_action_and_blocker_reaches_its_listed_repository(folder, config):
    repos = ["example/app"]
    _track_repos(config, repos)
    fields = {"parent": "example/tools#7", "milestone": "First release"}
    edit = {**fields, "state": "closed", "reason": "not_planned"}
    actions = [
        {"kind": "create_issue", "repo": "example/app", "title": "Ship", "body": "Ready", "milestone": "First release"},
        {**plan()[1], **edit},
        {**plan()[2], "by_repo": "example/app"},
        {**plan()[2], "repo": "example/app", "by_repo": "example/app"},
    ]
    asked = []
    finish(folder, config, setup_run(folder, result(actions=actions))[1], asked, apply="apply")
    assert asked == [
        {"action": "issue-create", "repo": "app", "title": "Ship", "body": "Ready", **fields},
        {**sent()[1], **edit},
        {**sent()[2], "by_repo": "app"},
        {**sent()[2], "repo": "app"},
    ]
    outcome = json.loads((folder / f"outcome-{FIRE}.json").read_text())
    assert outcome["repo"] == "app"
    assert outcome["actions"] == [{**action, "outcome": "applied"} for action in asked]
    [row] = lead_run.ledger(folder, AGENT, time.time())
    assert row["item"] == "example/app#12"  # the last planned issue with the number that the lead names


@pytest.mark.parametrize(("repos", "action", "code"), [
    (None, {**plan()[0], "repo": "example/app"}, "lead_repo_refused"),
    (["other/app"], plan()[0], "lead_repo_refused"),
    (["example/app/path"], plan()[0], "lead_repo_refused"),
    ("example/app", plan()[0], "lead_repo_refused"),
    (["example/app"], {**plan()[2], "by_repo": "example/library"}, "lead_repo_refused"),
    (["example/app"], {**plan()[1], "parent": "example/app#7"}, "lead_result_refused"),
    (None, {"kind": "create_issue", "title": "Ship", "parent": "example/tools#8"}, "lead_result_refused"),
    (None, {**plan()[1], "milestone": 5}, "lead_result_refused"),
])
def test_invalid_track_repositories_or_issue_fields_stop_even_earlier_writes(folder, config, repos, action, code):
    if repos is not None:
        _track_repos(config, repos)
    asked = []
    command = setup_run(folder, result(actions=[plan()[0], action]))[1]
    with pytest.raises(lead_run.Refused, match=code):
        finish(folder, config, command, asked, apply="apply")
    assert asked == []
    assert json.loads((folder / f"outcome-{FIRE}.json").read_text()) == {
        "fire": FIRE, "outcome": "failed", "reason": code}


@pytest.mark.parametrize(("written", "code"), [
    (result(actions=plan({"kind": "comment", "repo": "other/tools", "number": 12, "body": "No."})),
     "lead_repo_refused"),
    (result(repo="other/tools"), "lead_repo_refused"),
    (result(actions=plan({"kind": "merge", "number": 12})), "lead_result_refused"),
    (result(actions=plan({"action": "comment", "repo": "tools", "issue": 12, "body": "an old name"},
                         {"kind": "close", "number": 12})), "lead_result_refused"),
    (result(actions=[{"kind": "comment", "number": i, "body": "x"} for i in range(1, lead_run.MAX_ACTIONS + 2)]),
     "lead_result_refused"),
    (result(actions={"kind": "comment", "number": 12, "body": "x"}), "lead_result_refused"),
    (result(track="example/library#9"), "lead_result_refused"),
    (result(fire="fedcba9876543210"), "lead_result_refused"),
    (result(stopped=None), "lead_result_refused"),
    ("[1, 2]", "lead_result_refused"),
    ("not json", "lead_result_refused"),
])
def test_a_run_naming_another_repository_or_an_unknown_action_sends_nothing(folder, config, written, code):
    asked = []
    with pytest.raises(lead_run.Refused) as refused:
        finish(folder, config, setup_run(folder, written=written)[1], asked, apply="apply")
    assert refused.value.code == code and asked == []
    detail = refused.value.detail
    assert (detail["fire"], detail["run_id"], detail["planned"], detail["applied"], detail["refused"]) == (
        FIRE, FIRE, 0, 0, 0)


def test_a_track_owned_elsewhere_or_unlisted_sends_nothing(folder, config):
    asked = []
    with pytest.raises(lead_run.Refused, match="lead_repo_refused"):
        lead_run.finish(agent=AGENT, fire=FIRE, command=setup_run(folder)[1], podman="podman", container="c",
                        entrypoint=["node"], config_target="/c", config_source=config, folder=folder,
                        runs_target=RUNS_TARGET, bot=BOT.model_copy(update={"owner": "other"}), ask=lambda r: asked.append(r) or {})
    config.write_text(json.dumps({"leads": {"tracks": TRACKS[2:], "run": {"out_path": RUNS_TARGET}}}))
    with pytest.raises(lead_run.Refused, match="track_not_listed"):
        finish(folder, config, setup_run(folder)[1], asked)
    assert asked == []


@pytest.mark.parametrize("kind", ["folder", "pipe"])
def test_a_result_that_is_not_a_file_is_refused_and_leaves_nothing_open(tmp_path, kind):
    (os.mkdir if kind == "folder" else os.mkfifo)(tmp_path / "x.json")
    folder = agent_folder.open_folder(tmp_path)
    before = os.listdir("/proc/self/fd")
    with pytest.raises(ValueError, match="regular"):
        agent_folder.read(folder, "x.json", 10)
    assert len(os.listdir("/proc/self/fd")) == len(before)
    os.close(folder)


def test_a_link_left_in_place_of_the_result_is_never_followed(folder, config, tmp_path):
    secret = tmp_path / "elsewhere"
    secret.write_text(json.dumps(result()))
    calls, command = setup_run(folder)

    def linked(argv, *, timeout):
        answer = command(argv, timeout=timeout)
        if "lead" in argv and "run" in argv:
            (folder / f"{FIRE}.json").unlink()
            (folder / f"{FIRE}.json").symlink_to(secret)
        return answer
    with pytest.raises(lead_run.Refused, match="lead_result_missing"):
        finish(folder, config, linked, [])


def test_no_run_starts_while_the_container_can_see_aws_credentials_or_reach_the_metadata_service(folder, config,
                                                                                                 monkeypatch):
    calls, command = setup_run(folder, aws={"env": ["AWS_ACCESS_KEY_ID"], "files": []})
    with pytest.raises(lead_run.Refused, match="aws_credentials_visible"):
        finish(folder, config, command, [])
    assert not any("run" in argv for argv in calls)
    monkeypatch.setattr(network, "probe", lambda *a, **k: network.Isolation(
        (f"{network.ISOLATION_BREACHED}: 169.254.169.254",), (), {}))
    calls, command = setup_run(folder)
    with pytest.raises(lead_run.Refused, match="isolation_unproven"):
        finish(folder, config, command, [])
    assert calls == []


def test_a_run_refuses_without_the_bot_or_an_out_path_the_host_reads(folder, config):
    with pytest.raises(lead_run.Refused, match="lead_bot_not_configured"):
        lead_run.finish(agent=AGENT, fire=FIRE, command=setup_run(folder)[1], podman="podman", container="c",
                        entrypoint=["node"], config_target="/c", config_source=config, folder=folder,
                        runs_target=RUNS_TARGET, bot=None,
                        ask=lambda r: {})
    for elsewhere in ("/var/lib/agent/elsewhere", f"/var/lib/other/{lead_run.RUNS}"):
        config.write_text(json.dumps({"leads": {"tracks": TRACKS, "run": {"out_path": elsewhere}}}))
        with pytest.raises(lead_run.Refused, match="lead_out_path_refused"):
            finish(folder, config, setup_run(folder)[1], [])


def test_the_lead_brief_and_run_folder_are_pinned_by_the_host_never_named_in_the_committed_config(tmp_path):
    from krepis.agent_slot import slot

    role = tmp_path / "role"
    (role / "jobs").mkdir(parents=True)
    (role / "CONTEXT.md").write_text("brief")
    committed = {"state_path": "/var/lib/agent/state.db", "leads": {"tracks": TRACKS[:1], "run": {"model": "m"}}}
    with pytest.raises(ValueError, match="live.lead_brief"):
        slot.pin_role(committed, role)
    (role / "lead-brief.md").write_text("work one item")
    run = slot.pin_role(committed, role)["leads"]["run"]
    assert run["brief_path"] == f"{slot.ROLE_DIR}/lead-brief.md" and len(run["brief_sha256"]) == 64
    assert run["out_path"] == f"/var/lib/agent/{lead_run.RUNS}" and run["workdir"] == f"/var/lib/agent/{lead_run.WORK}"
    assert slot.slot_config(committed, role)["leads"]["run"]["out_path"] == f"{slot.SLOT_MOUNT}/state/{lead_run.RUNS}"
    for named in ({"out_path": "/elsewhere"}, {"brief_path": "/x"}, {"workdir": "/w"}):
        with pytest.raises(ValueError, match="takes its brief"):
            slot.pin_role({**committed, "leads": {"run": {"model": "m", **named}}}, role)
    with pytest.raises(ValueError, match="needs config leads.run"):
        slot.pin_role({"state_path": "/s/state.db"}, role)


def test_the_run_folder_replaced_by_a_link_is_never_followed(folder: Path, config: Path, tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / f"start-{FIRE}.json").write_text("{}")
    folder.rmdir()
    folder.symlink_to(elsewhere)
    assert lead_run.dispatch(folder, AGENT, lambda argv, *, timeout: done(argv), swap_root=folder.parent / "swap") == ([], ["runs_folder_refused"])
    assert (elsewhere / f"start-{FIRE}.json").exists()
    with pytest.raises(lead_run.Refused, match="runs_folder_refused"):
        finish(folder, config, lambda argv, *, timeout: done(argv), [])


def test_a_bot_call_that_raises_is_a_fixed_reason_and_applies_nothing(folder, config):
    asked = []

    def broken(request):
        asked.append(request)
        raise TimeoutError("read timed out")
    with pytest.raises(lead_run.Refused, match="bot_issue_comment_unanswered"):
        finish(folder, config, setup_run(folder)[1], [], ask=broken, apply="apply")
    assert [request["action"] for request in asked] == ["issue-comment"]


@pytest.mark.parametrize("reply", [
    pytest.param(None, id="timeout"),
    pytest.param({}, id="empty"),
    pytest.param({"outcome": "failed"}, id="failed"),
    pytest.param({"outcome": "failed", "reason": "github_http_500"}, id="server-error"),
    pytest.param({"outcome": "failed", "reason": "github_http_403_extra"}, id="bad-reason"),
    pytest.param({"outcome": "failed", "reason": "github_http_403", "failed_step": "parent"}, id="half-written-issue"),
])
def test_an_unanswered_call_preserves_earlier_changes_and_stops_the_plan(folder, config, reply, monkeypatch):
    monkeypatch.setattr(lead_run.time, "sleep", lambda delay: pytest.fail("retried an uncertain write"))
    asked = []

    def broken(request):
        asked.append(request)
        if len(asked) == 2:
            if reply is not None:
                return reply
            raise TimeoutError("read timed out")
        return {"outcome": "ok"}

    command = setup_run(folder)[1]
    with pytest.raises(lead_run.Refused, match="bot_issue_edit_unanswered") as failed:
        finish(folder, config, command, asked, ask=broken, apply="apply")
    assert asked == sent()[:2]
    detail = failed.value.detail
    assert (detail["fire"], detail["run_id"], detail["planned"], detail["applied"], detail["refused"]) == (
        FIRE, FIRE, 3, 1, 0)
    outcome = json.loads((folder / f"outcome-{FIRE}.json").read_text())
    assert (outcome["outcome"], outcome["reason"]) == ("failed", "bot_issue_edit_unanswered")
    assert outcome["actions"] == [{**sent()[0], "outcome": "applied"},
                                  {**sent()[1], "outcome": "unanswered"},
                                  {**sent()[2], "outcome": "planned"}]


@pytest.mark.parametrize(("reply", "reason"), [
    ("refused", "denied"),
    ("failed", "github_http_400"),
    ("failed", "github_http_404"),
    ("failed", "github_http_410"),
    ("failed", "github_http_422"),
])
def test_one_refused_wait_keeps_the_run_applied_and_check_ok(folder, config, monkeypatch, reply, reason):
    state = str(Path(RUNS_TARGET).parent)
    mounts = {state: (folder.parent, []), "/etc/agens.json": (config, [])}
    monkeypatch.setattr(lead, "live_container", lambda *args: ("image", ["node", "cli.js"], mounts))
    comment, edit, wait = plan()
    _, command = setup_run(folder, result(actions=[comment, wait, edit]))
    comment_request, edit_request, wait_request = sent()
    asked = []

    def answer(request):
        asked.append(request)
        if request == wait_request:
            return {"outcome": reply, "reason": reason}
        return {"outcome": "ok"}

    status, line = _run_unit(folder, answer, command=command)
    assert status == 0
    assert asked == [comment_request, wait_request, edit_request]
    assert (line["planned"], line["applied"], line["refused"], line["bot_reason"]) == (3, 2, 1, reason)
    outcome = json.loads((folder / f"outcome-{FIRE}.json").read_text())
    assert outcome["outcome"] == "applied"
    assert outcome["actions"] == [{**comment_request, "outcome": "applied"},
                                  {**wait_request, "outcome": "refused", "bot_reason": reason},
                                  {**edit_request, "outcome": "applied"}]


@pytest.mark.parametrize("failures", [1, 3])
def test_a_busy_github_does_not_stop_the_plan(folder, config, monkeypatch, failures):
    asked, waits = [], []
    monkeypatch.setattr(lead_run.time, "sleep", waits.append)

    def answer(request):
        asked.append(request)
        if len(asked) <= failures:
            return {"outcome": "failed", "reason": "github_http_403"}
        return {"outcome": "ok"}

    finish(folder, config, setup_run(folder)[1], asked, ask=answer, apply="apply")
    outcome = json.loads((folder / f"outcome-{FIRE}.json").read_text())
    assert outcome["outcome"] == "applied"
    first, *rest = outcome["actions"]
    if failures == 1:
        assert waits == [60]
        assert first == {**sent()[0], "outcome": "applied", "tries": 2}
    else:
        assert waits == [60, 120]
        assert first == {**sent()[0], "outcome": "refused", "bot_reason": "github_http_403", "tries": 3}
    assert asked == [sent()[0]] * len(waits) + sent()
    assert rest == [{**action, "outcome": "applied"} for action in sent()[1:]]


def test_a_timeout_on_retry_does_not_reuse_the_first_refusal():
    asked, waits = [], []

    def answer(request):
        asked.append(request)
        if len(asked) == 1:
            return {"outcome": "failed", "reason": "github_http_403"}
        raise TimeoutError("read timed out")

    records, failure, reply = lead_run._apply(sent(), answer, "apply", sleep=waits.append)
    assert waits == [60] and asked == [sent()[0]] * 2
    assert records[0] == {**sent()[0], "outcome": "unanswered", "tries": 2}
    assert failure.code == "bot_issue_comment_unanswered" and failure.detail == {"error": "TimeoutError"}
    assert reply == {}


def test_a_refused_issue_stays_visible_when_the_next_write_applies(folder, config):
    create = {"kind": "create_issue", "title": "Ship" * 65, "body": "Ready"}
    _, command = setup_run(folder, result(actions=[create, plan()[0]]))
    found = ["private text on line 2", "x" * 101, *["rule"] * 9]
    replies = iter([{"outcome": "refused", "reason": "denied", "found": found}, {"outcome": "ok"}])
    line = finish(folder, config, command, [], ask=lambda request: next(replies), apply="apply")
    assert (line["refused"], line["applied"]) == (1, 1)
    outcome = json.loads((folder / f"outcome-{FIRE}.json").read_text())
    expected = [found[0], "x" * 100, *["rule"] * 8]
    assert outcome["actions"][0]["bot_found"] == expected
    [row] = lead_run.ledger(folder, AGENT, time.time())
    assert row["refused"] == [{"action": "issue-create", "repo": "tools", "number": None,
                               "title": create["title"][:256], "reason": "denied", "found": expected}]


def test_old_refusals_without_findings_still_reach_the_lead(folder):
    action = {**sent()[0], "outcome": "refused", "bot_reason": "denied"}
    _file(folder, f"outcome-{FIRE}.json", {"fire": FIRE, "track": "example/tools#7", "outcome": "failed",
                                           "actions": [action]})
    [row] = lead_run.ledger(folder, AGENT, time.time())
    assert row["refused"] == [{"action": "issue-comment", "repo": "tools", "number": 12,
                               "title": None, "reason": "denied", "found": []}]


def test_ledger_limits_refusals_after_skipping_applied_writes(folder):
    actions = [{**sent()[0], "outcome": "applied"}]
    actions.extend({**sent()[0], "number": n, "outcome": "refused"} for n in range(1, 22))
    _file(folder, f"outcome-{FIRE}.json", {"fire": FIRE, "track": "example/tools#7", "outcome": "applied",
                                           "actions": actions})
    [row] = lead_run.ledger(folder, AGENT, time.time())
    assert [entry["number"] for entry in row["refused"]] == list(range(1, 21))


@pytest.mark.parametrize("found", ["rule", ["rule", 2]])
def test_bad_findings_do_not_stop_the_rest_of_the_plan(found):
    replies = iter([{"outcome": "refused", "reason": "denied", "found": found}, {"outcome": "ok"}])
    records, _, _ = lead_run._apply(sent()[:2], lambda request: next(replies), "apply")
    assert records == [{**sent()[0], "outcome": "refused", "bot_reason": "denied"},
                       {**sent()[1], "outcome": "applied"}]


def test_a_refusal_keeps_the_requested_reason_and_reports_only_the_bot_s_reason(folder, config):
    edit = {**plan()[1], "state": "closed", "reason": "not_planned"}
    _, command = setup_run(folder, result(actions=[edit]))

    def refused(request):
        return {"outcome": "refused", "reason": "denied"}

    with pytest.raises(lead_run.Refused, match="bot_issue_edit_refused") as failed:
        finish(folder, config, command, [], ask=refused, apply="apply")
    assert failed.value.detail["bot_reason"] == "denied"
    outcome = json.loads((folder / f"outcome-{FIRE}.json").read_text())
    assert outcome["actions"] == [{**sent()[1], "state": "closed", "reason": "not_planned",
                                   "outcome": "refused", "bot_reason": "denied"}]

    _, command = setup_run(folder, result(actions=[edit]))

    def refused_without_reason(request):
        return {"outcome": "refused"}

    with pytest.raises(lead_run.Refused, match="bot_issue_edit_refused") as failed:
        finish(folder, config, command, [], ask=refused_without_reason, apply="apply")
    assert failed.value.detail["bot_reason"] is None
    outcome = json.loads((folder / f"outcome-{FIRE}.json").read_text())
    assert outcome["actions"] == [{**sent()[1], "state": "closed", "reason": "not_planned",
                                   "outcome": "refused"}]


def test_all_bot_refusals_fail_the_run_and_stop_its_ledger_row(folder, config):
    asked = []

    def answer(request):
        asked.append(request)
        return {"outcome": "refused", "reason": "denied"}

    written = result(stopped="needs_decision #12: Retry?", served="provider/model")
    with pytest.raises(lead_run.Refused, match="bot_issue_comment_refused") as failed:
        finish(folder, config, setup_run(folder, written)[1], asked, ask=answer, apply="apply")
    assert asked == sent()
    detail = failed.value.detail
    assert (detail["planned"], detail["applied"], detail["refused"]) == (3, 0, 3)
    outcome = json.loads((folder / f"outcome-{FIRE}.json").read_text())
    assert outcome["outcome"] == "failed"
    assert outcome["actions"] == [
        {**action, "outcome": "refused", "bot_reason": "denied"} for action in sent()]
    [row] = lead_run.ledger(folder, AGENT, time.time())
    assert "needs_person" not in detail and "model" not in detail
    assert row["planned"] == ["example/tools#12"] and row["model"] == written["served"]
    assert row["needs_person"] == [{"item": "example/tools#12", "question": "Retry?"}]
    assert (row["step"], row["reason"], row["item"]) == ("stopped", "bot_issue_comment_refused", "example/tools#12")


def test_a_run_unit_outlasts_its_setup_run_and_every_bot_call():
    per_action = lead_run.BOT_CALL_S + 180
    assert lead_run.UNIT_LIMIT_S >= lead_run.SETUP_S + lead_run.RUN_LIMIT_S + lead_run.MAX_ACTIONS * per_action


def test_a_start_whose_claim_cannot_be_taken_fails_the_check(folder: Path) -> None:
    (folder / f"start-{FIRE}.json").write_text("{}")
    (folder / f"claimed-{FIRE}.json").mkdir()
    (folder / f"claimed-{FIRE}.json" / "x").write_text("")
    assert lead_run.dispatch(folder, AGENT, lambda argv, *, timeout: done(argv), swap_root=folder.parent / "swap") == (
        [], [f"start_claim_failed: {FIRE}"])


def test_a_run_that_stops_without_a_change_keeps_agens_s_code_in_the_failure(folder, config):
    """The run's own code reaches the journal, so the failure page's reason is there, not only an exit status."""
    calls, command = setup_run(folder)
    settled = {"event": "lead_run_settled", "fire": FIRE, "outcome": "failed", "error": "lead_no_change"}

    def stopped(argv, *, timeout):
        if "lead" in argv and "run" in argv:
            return done(argv, "noise\n" + json.dumps(settled) + "\n", 1)
        return command(argv, timeout=timeout)
    with pytest.raises(lead_run.Refused) as refused:
        finish(folder, config, stopped, [])
    assert (refused.value.code, refused.value.detail["agens"]) == ("lead_failed", settled)
    # The host's refusal reaches Agens, so its lead check never counts a run that opened nothing as done.
    assert json.loads((folder / f"outcome-{FIRE}.json").read_text()) == {
        "fire": FIRE, "outcome": "failed", "reason": "lead_failed"}


@pytest.mark.parametrize("reason", ["model_limit", "model_credit", "model_down"])
def test_a_run_waiting_for_its_model_is_recorded_as_waiting_and_applies_nothing(folder, config, reason):
    settled = {"event": "lead_run_settled", "fire": FIRE, "outcome": "waiting", "error": reason}
    asked = []
    outcome = finish(folder, config, without_result(folder, "noise\n" + json.dumps(settled) + "\n"), asked,
                     apply="apply")
    assert asked == [] and not (folder / f"{FIRE}.json").exists()
    assert (outcome["run_id"], outcome["planned"], outcome["applied"], outcome["refused"]) == (FIRE, 0, 0, 0)
    assert json.loads((folder / f"outcome-{FIRE}.json").read_text()) == {
        "fire": FIRE, "outcome": "waiting", "reason": reason}
    [row] = lead_run.ledger(folder, AGENT, time.time())
    assert (row["step"], row["reason"]) == ("waiting", reason)


def test_a_waiting_run_publishes_an_ok_check(folder, config, monkeypatch):
    state = str(Path(RUNS_TARGET).parent)
    mounts = {state: (folder.parent, []), "/etc/agens.json": (config, [])}
    monkeypatch.setattr(lead, "live_container", lambda *args: ("image", ["node", "cli.js"], mounts))
    settled = {"event": "lead_run_settled", "fire": FIRE, "outcome": "waiting", "error": "model_limit"}
    status, line = _run_unit(folder, lambda request: pytest.fail("waiting run applied an action"),
                             command=without_result(folder, json.dumps(settled) + "\n"))
    assert status == 0 and line["outcome"] == "ok"


@pytest.mark.parametrize("stdout", [
    pytest.param("", id="no-line"),
    pytest.param(json.dumps({"event": "lead_run_settled", "fire": "f" * 16, "outcome": "waiting",
                             "error": "model_limit"}), id="another-run"),
    pytest.param(json.dumps({"event": "lead_run_settled", "fire": FIRE, "outcome": "failed",
                             "error": "lead_no_change"}), id="not-waiting"),
    pytest.param(json.dumps({"event": "lead_run_settled", "fire": FIRE, "outcome": "waiting",
                             "error": "other"}), id="unknown-reason"),
    pytest.param(json.dumps({"event": "lead_run_settled", "fire": FIRE, "outcome": "waiting"}),
                 id="missing-reason"),
])
def test_a_run_without_a_result_and_any_other_last_line_is_lead_result_missing(folder, config, stdout):
    with pytest.raises(lead_run.Refused, match="lead_result_missing"):
        finish(folder, config, without_result(folder, stdout), [])


@pytest.mark.parametrize("reason", [None, "other"])
def test_a_waiting_outcome_without_a_known_reason_is_unreadable(folder, reason):
    body = {"fire": FIRE, "outcome": "waiting", **({"reason": reason} if reason is not None else {})}
    _file(folder, f"outcome-{FIRE}.json", body)
    with pytest.raises(lead_run.Refused, match="lead_ledger_unreadable"):
        lead_run.ledger(folder, AGENT, time.time())


def test_the_wiki_prompt_scan_rules_and_folders_are_pinned_by_the_host_never_named_in_the_committed_config(tmp_path):
    """A committed wiki path could drift from the folders the nightly job mounts, and the bench would read live notes."""
    from krepis.agent_slot import slot

    role = tmp_path / "role"
    (role / "jobs").mkdir(parents=True)
    (role / "CONTEXT.md").write_text("brief")
    committed = {"state_path": "/var/lib/agent/state.db", "wiki": {"author": "gen", "notes_bytes": 4096}}
    with pytest.raises(ValueError, match="live.wiki"):
        slot.pin_role(committed, role)
    (role / "wiki-prompt.md").write_text("merge the notes")
    (role / "wiki-scan-rules.toml").write_text("[extend]\nuseDefault = true\n")
    wiki = slot.pin_role(committed, role)["wiki"]
    assert wiki == {"author": "gen", "notes_bytes": 4096, "repo_path": "/var/lib/agent/wiki",
                    "inbox_path": "/var/lib/agent/wiki-inbox", "prompt_path": f"{slot.ROLE_DIR}/wiki-prompt.md",
                    "prompt_sha256": wiki["prompt_sha256"], "secret_scan_config": f"{slot.ROLE_DIR}/wiki-scan-rules.toml"}
    assert len(wiki["prompt_sha256"]) == 64
    assert slot.slot_config(committed, role)["wiki"]["inbox_path"] == f"{slot.SLOT_MOUNT}/state/wiki-inbox"
    for named in ({"repo_path": "/x"}, {"inbox_path": "/x"}, {"prompt_path": "/x"}, {"secret_scan_config": "/x"}):
        with pytest.raises(ValueError, match="takes its prompt"):
            slot.pin_role({**committed, "wiki": {"author": "gen", **named}}, role)
    with pytest.raises(ValueError, match="needs config wiki"):
        slot.pin_role({"state_path": "/s/state.db"}, role)


def test_report_rules_and_outbox_are_pinned_by_the_host_never_named_in_the_committed_config(tmp_path):
    """A committed outbox could drift from the state folder the wiki job mounts, and reports would never publish."""
    from krepis.agent_slot import slot

    role = tmp_path / "role"
    (role / "jobs").mkdir(parents=True)
    (role / "CONTEXT.md").write_text("brief")
    committed = {"state_path": "/var/lib/agent/state.db", "reports": {"link_base": "https://example.com/reports"}}
    with pytest.raises(ValueError, match="live.reports"):
        slot.pin_role(committed, role)
    (role / "report-rules.md").write_text("one or two pages")
    reports = slot.pin_role(committed, role)["reports"]
    assert reports == {"link_base": "https://example.com/reports", "rules_path": f"{slot.ROLE_DIR}/report-rules.md",
                       "rules_sha256": reports["rules_sha256"], "outbox_path": "/var/lib/agent/reports-outbox"}
    assert slot.slot_config(committed, role)["reports"]["outbox_path"] == f"{slot.SLOT_MOUNT}/state/reports-outbox"
    for named in ({"rules_path": "/x"}, {"outbox_path": "/x"}):
        with pytest.raises(ValueError, match="takes its rules"):
            slot.pin_role({**committed, "reports": named}, role)
    with pytest.raises(ValueError, match="needs config reports"):
        slot.pin_role({"state_path": "/s/state.db"}, role)


def _file(folder: Path, name: str, body: dict[str, object], *, mtime: float | None = None) -> None:
    path = folder / name
    path.write_text(json.dumps(body))
    if mtime is not None:
        os.utime(path, (mtime, mtime))


def _write_plan(**fields):
    return {"proposal": PROPOSAL, "repo": f"{BOT.owner}/unlisted", "target": "not checked",
            "action": plan()[0], **fields}


TRACES = S3Prefix(bucket="example-traces", key_prefix="api/runs")
TRACE_ID = "ab" * 16
ROOT = {"traceId": TRACE_ID, "spanId": "01" * 8, "name": "invoke_agent", "kind": 1,
        "startTimeUnixNano": "1767052800000000000", "endTimeUnixNano": "1767052802000000000"}
CHAT = {**ROOT, "spanId": "02" * 8, "parentSpanId": ROOT["spanId"], "name": "chat", "kind": 3}


def trace_line(*spans):
    """A line of OpenTelemetry's JSON, as Agens writes it."""
    return json.dumps({"resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "agens"}}]},
                       "scopeSpans": [{"scope": {"name": "agens"}, "spans": list(spans)}]}).encode() + b"\n"


TRACE = gzip.compress(trace_line(ROOT) + trace_line(CHAT))


@pytest.fixture
def traced_run(folder, config, monkeypatch):
    mounts = {str(Path(RUNS_TARGET).parent): (folder.parent, []), "/etc/agens.json": (config, [])}
    monkeypatch.setattr(lead, "live_container", lambda *args: ("image", ["node"], mounts))
    _, run = setup_run(folder)
    path = folder / f"trace-{FIRE}.jsonl.gz"

    def execute(put, end="done"):
        def command(argv, *, timeout):
            if "run" in argv:
                if end == "timeout":
                    raise subprocess.TimeoutExpired(argv, timeout)
                if end == "failed":
                    return done(argv, code=1)
            return run(argv, timeout=timeout)

        return _run_unit(folder, lambda request: pytest.fail("unexpected bot call"), apply="record",
                         command=command, put_trace=put)
    return path, execute


@pytest.mark.parametrize("end, reason", [("done", None), ("failed", "lead_failed"), ("timeout", "lead_timeout")])
def test_a_lead_run_uploads_its_trace_under_the_dated_key_even_when_stopped(traced_run, end, reason):
    path, execute = traced_run
    path.write_bytes(TRACE)
    uploads = []
    status, line = execute(lambda **fields: uploads.append(fields), end)
    assert status == int(reason is not None) and line.get("reason") == reason
    assert "trace_upload_error" not in line
    assert uploads == [{"Bucket": "example-traces", "Key": f"api/runs/date=2026-12-30/{TRACE_ID}.jsonl.gz",
                        "Body": TRACE, "ContentType": "application/gzip", "IfNoneMatch": "*"}]


@pytest.mark.parametrize("trace, found", [(TRACE, TRACE_ID), (b"no gzip", None), (None, None)])
def test_a_run_without_a_trace_store_loses_its_trace_s_id_or_reports_an_upload(traced_run, trace, found):
    path, execute = traced_run
    if trace is not None:
        path.write_bytes(trace)
    status, line = execute(None)
    assert status == 0 and "trace_upload_error" not in line
    assert json.loads((path.parent / f"outcome-{FIRE}.json").read_text())["trace_id"] == found


@pytest.mark.parametrize("kind", ["symlink", "fifo", "oversize", "missing", "truncated", "partial_span"])
def test_an_unsafe_or_missing_trace_is_a_finding_and_never_uploaded(traced_run, kind):
    path, execute = traced_run
    if kind == "symlink":
        target = path.parent / "other"
        target.write_bytes(TRACE)
        path.symlink_to(target)
    elif kind == "fifo":
        os.mkfifo(path)
    elif kind == "oversize":
        with path.open("wb") as handle:
            handle.write(TRACE)
            handle.truncate(traces.MAX_TRACE + 1)
    elif kind == "truncated":
        path.write_bytes(TRACE[:-1])
    elif kind == "partial_span":
        path.write_bytes(gzip.compress(gzip.decompress(TRACE) + b'{"partial":'))
    status, line = execute(lambda **fields: pytest.fail("unsafe upload"))
    assert status == 0 and line["trace_upload_error"] and "private" not in json.dumps(line)


OTHER = {**CHAT, "traceId": FIRE * 2}


@pytest.mark.parametrize("data, error", [
    (b"", "empty_trace"),
    (json.dumps({"trace_id": TRACE_ID}).encode(), "invalid_span"),
    (b"[]", "invalid_span"),
    (b'{"scopeSpans":{}}', "invalid_span"),
    (b'{"scopeSpans":["private"]}', "invalid_span"),
    (b'{"scopeSpans":[{"spans":"private"}]}', "invalid_span"),
    (trace_line(), "invalid_span"),
    (trace_line(ROOT, "private"), "invalid_span"),
    (trace_line(ROOT) + trace_line({"name": "chat"}), "invalid_trace_id"),
    (trace_line({**ROOT, "traceId": "../private"}), "invalid_trace_id"),
    (trace_line({**ROOT, "traceId": "0" * 32}), "invalid_trace_id"),
    (trace_line(ROOT) + trace_line(OTHER), "mixed_trace_ids"),
    (trace_line(ROOT, OTHER), "mixed_trace_ids"),
])
def test_a_trace_without_one_valid_id_in_every_span_is_never_uploaded(traced_run, data, error):
    path, execute = traced_run
    path.write_bytes(gzip.compress(data))
    status, line = execute(lambda **fields: pytest.fail("unsafe upload"))
    assert status == 0 and line["trace_upload_error"] == error


@pytest.mark.parametrize("same", [True, False])
def test_a_retry_only_accepts_an_existing_trace_if_the_bytes_match(folder, same):
    (folder / f"trace-{FIRE}.jsonl.gz").write_bytes(TRACE)
    existing = io.BytesIO(TRACE if same else TRACE + b"other")

    def put_object(**fields):
        assert fields["IfNoneMatch"] == "*"
        raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "PutObject")

    store = SimpleNamespace(put_object=put_object, get_object=lambda **fields: {"Body": existing})
    fd = agent_folder.open_folder(folder)
    try:
        error = traces.upload(fd, f"trace-{FIRE}.jsonl.gz", store, TRACES, "2026-12-30")
    finally:
        os.close(fd)
    assert existing.closed and error == (TRACE_ID, None if same else "trace_conflict")


@pytest.mark.parametrize("end", ["done", "failed"])
def test_a_failed_trace_upload_is_a_finding_without_changing_the_run(traced_run, end):
    path, execute = traced_run
    path.write_bytes(TRACE)

    def denied(**fields):
        raise ClientError({"Error": {"Code": "AccessDenied", "Message": "private"}}, "PutObject")

    status, line = execute(denied, end)
    assert status == int(end == "failed")
    assert line["trace_upload_error"] == "ClientError" and "private" not in json.dumps(line)
    outcome = json.loads((path.parent / f"outcome-{FIRE}.json").read_text())
    assert outcome["outcome"] == ("failed" if status else "planned")
    assert "trace_upload_error" not in outcome
    # The run keeps its trace's id: the model calls it made can still be found.
    assert outcome["trace_id"] == TRACE_ID and lead_run.ledger(path.parent, AGENT, time.time())[0]["trace_id"] == TRACE_ID


def _run_unit(folder, ask, *, apply="apply", command=None, put_trace=None):
    def unexpected(*args, **kwargs):
        pytest.fail("an approved write does not use a container or its credentials")

    def build(**fields):
        return {**fields, "now": fields["now"].isoformat()}

    published = []

    def put_object(**fields):
        if fields["Bucket"] == TRACES.bucket:
            return put_trace(**fields)
        published.append(json.loads(fields["Body"]))

    store = SimpleNamespace(put_object=put_object)
    traces = TRACES if put_trace else None
    settings = SimpleNamespace(podman="podman", bucket="test", check_path=lambda path: path)
    deployment = SimpleNamespace(state=str(folder.parent / "state.db"), config_target="/etc/agens.json",
                                 container_name="agent-gen", leads=LeadSettings(bot=BOT, apply=apply, traces=traces))
    op = f"run-{PROPOSAL if command is None else FIRE}"
    if command is not None:
        deployment.state = str(Path(RUNS_TARGET).parent / "state.db")
    status, line = lead.run(settings=settings, agent=AGENT, op=op, deployment=deployment,
                            command=command or unexpected, resolve=unexpected, mount=unexpected, release=unexpected,
                            s3=store, build=build, connect=unexpected, now=datetime(2026, 12, 30, tzinfo=timezone.utc),
                            ask=ask)
    failure_page.publish_run_failure(status, line, settings=settings, agents={AGENT: deployment}, agent=AGENT,
                                     unit="lead", op=op, s3=store, build=build)
    assert [record["status"] for record in published] == ["error" if status else "ok"]
    assert published[0]["check_id"] == lead.check_id(AGENT, f"run-{FIRE}")
    errors = [f["detail"] for f in published[0]["findings"] if f["key"] == "trace_upload_error"]
    assert errors == ([line["trace_upload_error"]] if "trace_upload_error" in line else [])
    return status, line


SERVICE = "job@daily.service"


@pytest.mark.parametrize("kind", ["write", "unit"])
def test_one_approval_is_dispatched_once(folder, monkeypatch, kind):
    name = f"{kind}-{PROPOSAL}.json"
    _file(folder, name, _write_plan() if kind == "write" else {"proposal": PROPOSAL, "unit": SERVICE})
    calls = []
    ready = Barrier(2)
    listdir = os.listdir

    def same_snapshot(fd):
        names = listdir(fd)
        if name in names:
            ready.wait(timeout=5)
        return names

    def command(argv, *, timeout):
        calls.append(argv)
        return done(argv, "ActiveState=inactive\nResult=success\n" if argv[1] == "show" else "")

    monkeypatch.setattr(lead_run.os, "listdir", same_snapshot)
    with ThreadPoolExecutor(max_workers=2) as pool:
        dispatches = [pool.submit(lead_run.dispatch, folder, AGENT, command, swap_root=folder.parent / "swap",
                                  units=[SERVICE]) for _ in range(2)]
        assert sorted(run.result() for run in dispatches) == [([], []), ([PROPOSAL], [])]
    assert (folder / f"claimed-{PROPOSAL}.json").exists()
    assert lead_run._dispatch(folder, AGENT, command, [SERVICE]) == ([], [])
    outcome = folder / f"outcome-{PROPOSAL}.json"
    if kind == "write":
        assert not outcome.exists()  # the unit died before settling it
        assert calls == [["systemctl", "start", "--no-block", f"agent-lead-{AGENT}@run-{PROPOSAL}.service"]]
    else:
        assert json.loads(outcome.read_text()) == {"proposal": PROPOSAL, "outcome": "done", "state": "finished"}
        assert calls == [["systemctl", "start", "--no-block", "--", SERVICE],
                         ["systemctl", "show", "--property=ActiveState,Result,Job", "--", SERVICE]]


@pytest.mark.parametrize("target", ["other.service", "--force", "a.service b.service"])
def test_an_unlisted_unit_never_reaches_systemctl(folder, target, capsys):
    _file(folder, f"unit-{PROPOSAL}.json", {"proposal": PROPOSAL, "unit": target})
    started, failed = lead_run._dispatch(folder, AGENT, lambda *a, **kw: pytest.fail("started"), [SERVICE])
    assert not started and failed == [f"unit_not_allowed: {PROPOSAL}"]
    assert json.loads((folder / f"outcome-{PROPOSAL}.json").read_text()) == {
        "proposal": PROPOSAL, "outcome": "failed", "reason": "unit_not_allowed"}
    assert target not in capsys.readouterr().out


def test_a_mismatched_unit_approval_starts_nothing(folder):
    _file(folder, f"unit-{PROPOSAL}.json", {"proposal": FIRE, "unit": SERVICE})
    assert lead_run._dispatch(folder, AGENT, lambda *a, **kw: pytest.fail("started"), [SERVICE]) == (
        [], [f"unit_unread: {PROPOSAL}"])


def test_a_lost_unit_outcome_fails_the_check_without_restarting_the_job(folder, monkeypatch):
    _file(folder, f"unit-{PROPOSAL}.json", {"proposal": PROPOSAL, "unit": SERVICE})

    def out_of_space(*args):
        raise OSError("disk full")

    monkeypatch.setattr(agent_folder, "write", out_of_space)
    started, failed = lead_run._dispatch(folder, AGENT, lambda argv, **kw: done(
        argv, "ActiveState=active\nResult=success"), [SERVICE])
    assert started == [PROPOSAL] and failed == [f"lead_outcome_write_failed: {PROPOSAL}"]
    assert lead_run._dispatch(folder, AGENT, lambda *a, **kw: pytest.fail("started again"), [SERVICE]) == ([], [])


@pytest.mark.parametrize("shown, reason", [
    ("ActiveState=inactive\nResult=exit-code", "unit_failed"),
    ("ActiveState=failed\nResult=signal", "unit_failed"),
    ("ActiveState=inactive", "unit_unread"),
    ("ActiveState=inactive\nResult=success\nJob=invalid", "unit_unread"),
    ("ActiveState=inactive\nResult=exit-code\nResult=success", "unit_unread"),
    (None, "unit_unread"),
])
def test_a_failed_or_unreadable_job_is_never_reported_started(folder, shown, reason, capsys):
    _file(folder, f"unit-{PROPOSAL}.json", {"proposal": PROPOSAL, "unit": SERVICE})

    def command(argv, *, timeout):
        if argv[1] == "start":
            return done(argv)
        if shown is None:
            raise subprocess.TimeoutExpired(argv, timeout)
        return done(argv, shown)

    assert lead_run._dispatch(folder, AGENT, command, [SERVICE]) == ([], [f"{reason}: {PROPOSAL}"])
    outcome = json.loads((folder / f"outcome-{PROPOSAL}.json").read_text())
    assert outcome == {"proposal": PROPOSAL, "outcome": "failed", "reason": reason}
    assert json.loads(capsys.readouterr().out) == {
        "event": "agent_unit_start", "agent": AGENT, "unit": SERVICE, **outcome}


@pytest.mark.parametrize("step, reason", [("start", "unit_failed"), ("show", "unit_unread")])
def test_a_failed_systemctl_command_never_reports_success(folder, step, reason, capsys):
    _file(folder, f"unit-{PROPOSAL}.json", {"proposal": PROPOSAL, "unit": SERVICE})

    def command(argv, *, timeout):
        if argv[1] == step:
            return subprocess.CompletedProcess(argv, 1, "", "private")
        assert argv[1] == "start"
        return done(argv)

    assert lead_run._dispatch(folder, AGENT, command, [SERVICE]) == ([], [f"{reason}: {PROPOSAL}"])
    assert json.loads((folder / f"outcome-{PROPOSAL}.json").read_text()) == {
        "proposal": PROPOSAL, "outcome": "failed", "reason": reason}
    assert "private" not in capsys.readouterr().out


@pytest.mark.parametrize("previous, old_result, state, result", [
    ("inactive", "success", "activating", "success"),
    ("failed", "exit-code", "active", "success"),
    ("deactivating", "success", "reloading", "success"),
    ("inactive", "exit-code", "active", "exit-code"),
])
def test_a_queued_start_does_not_report_the_previous_result(folder, monkeypatch, previous, old_result, state, result):
    _file(folder, f"unit-{PROPOSAL}.json", {"proposal": PROPOSAL, "unit": SERVICE})
    sleeps = []
    monkeypatch.setattr(lead_run, "time", SimpleNamespace(monotonic=lambda: sum(sleeps), sleep=sleeps.append))

    def command(argv, *, timeout):
        if argv[1] == "start":
            return done(argv)
        if not sleeps:
            return done(argv, f"ActiveState={previous}\nResult={old_result}\nJob=123")
        return done(argv, f"ActiveState={state}\nResult={result}")

    assert lead_run._dispatch(folder, AGENT, command, [SERVICE]) == ([PROPOSAL], [])
    assert sum(sleeps) == (20 if state == "activating" else 1)
    assert json.loads((folder / f"outcome-{PROPOSAL}.json").read_text()) == {
        "proposal": PROPOSAL, "outcome": "done", "state": "running"}


@pytest.mark.parametrize("action", [
    pytest.param(plan()[0], id="comment-with-attribution"),
    pytest.param({**plan()[0], "repo": None}, id="approved-repository-with-null-action-repo"),
    pytest.param({**plan()[1], "body": None}, id="label-only-edit-with-null-body"),
])
def test_write_applied(folder, action):
    repo = f"{BOT.owner}/unlisted"
    attribution = "Approved by the operator."
    _file(folder, f"claimed-{PROPOSAL}.json", _write_plan(action=action, attribution=attribution))
    asked = []

    def answer(request):
        asked.append(request)
        return {"outcome": "ok", "number": 32, "run_id": "bot-run-1"}

    status, line = _run_unit(folder, answer)
    assert status == 0, line
    assert {key: line[key] for key in ("agent", "proposal", "repo", "write_outcome", "bot_reason", "run_id")} == {
        "agent": AGENT, "proposal": PROPOSAL, "repo": repo, "write_outcome": "done",
        "bot_reason": None, "run_id": "bot-run-1"}
    expected = ({**sent()[0], "body": f"{attribution}\n\nDone."} if action["kind"] == "comment"
                else {**sent()[1], "body": None})
    assert asked == [{**expected, "repo": "unlisted"}]
    assert json.loads((folder / f"outcome-{PROPOSAL}.json").read_text()) == {
        "proposal": PROPOSAL, "outcome": "done", "url": f"{GITHUB}/{repo}/issues/32"}
    assert lead_run.ledger(folder, AGENT, time.time()) == []


def test_an_approved_write_retries_a_rate_limit(folder, monkeypatch):
    _file(folder, f"claimed-{PROPOSAL}.json", _write_plan())
    waits = []
    monkeypatch.setattr(lead_run.time, "sleep", waits.append)
    replies = iter([{"outcome": "failed", "reason": "github_http_429"}, {"outcome": "ok", "number": 32}])
    status, line = _run_unit(folder, lambda request: next(replies))
    assert waits == [60]
    assert status == 0 and line["write_outcome"] == "done"


def test_write_loses_its_milestone(folder):
    action = {**plan()[1], "milestone": "Next week", "state": "closed", "reason": "not_planned"}
    _file(folder, f"claimed-{PROPOSAL}.json", _write_plan(action=action))
    asked = []

    def answer(request):
        asked.append(request)
        return {"outcome": "ok", "number": 32}

    status, line = _run_unit(folder, answer)
    assert status == 0, line
    assert asked == [{**sent()[1], "repo": "unlisted", "milestone": "Next week", "state": "closed",
                      "reason": "not_planned"}]
    assert line["fields"] == ["labels_add", "milestone", "number", "reason", "state"]


def test_write_under_a_foreign_owner(folder):
    _file(folder, f"claimed-{PROPOSAL}.json",
          _write_plan(action={**plan()[1], "parent": "other/tools#7"}))
    asked = []
    status, line = _run_unit(folder, lambda request: asked.append(request) or {"outcome": "ok", "number": 32})
    assert status == 1 and line["reason"] == "write_refused"
    assert asked == []


def test_write_keeps_an_empty_milestone_and_a_parent_under_the_bot_s_owner(folder):
    action = {**plan()[1], "parent": "example/library#9", "milestone": ""}
    _file(folder, f"claimed-{PROPOSAL}.json", _write_plan(action=action))
    asked = []

    def answer(request):
        asked.append(request)
        return {"outcome": "ok", "number": 32}

    status, line = _run_unit(folder, answer)
    assert status == 0, line
    assert asked == [{**sent()[1], "repo": "unlisted", "parent": "example/library#9", "milestone": ""}]


def test_lead_moves_an_issue_to_another_track(folder, config):
    asked = []
    command = setup_run(folder, result(actions=[{**plan()[1], "parent": "example/library#9"}]))[1]
    with pytest.raises(lead_run.Refused, match="lead_result_refused"):
        finish(folder, config, command, asked, apply="apply")
    assert asked == []


@pytest.mark.parametrize(("fields", "apply", "requests"), [
    pytest.param({}, "apply", 1, id="bot-refuses-repo"),
    pytest.param({"repo": "other/tools"}, "apply", 0, id="another-owner"),
    pytest.param({"action": {"kind": "merge"}}, "apply", 0, id="unknown-action"),
    pytest.param({}, "record", 0, id="record-only"),
    pytest.param({"proposal": FIRE}, "apply", 0, id="mismatched-proposal"),
    pytest.param("not json", "apply", 0, id="malformed-json"),
    pytest.param('{"repo":"other/tools",' + json.dumps(_write_plan())[1:], "apply", 0, id="duplicate-repo"),
])
def test_write_refused(folder, fields, apply, requests):
    claimed = folder / f"claimed-{PROPOSAL}.json"
    claimed.write_text(fields if isinstance(fields, str) else json.dumps(_write_plan(**fields)))
    asked = []

    def answer(request):
        asked.append(request)
        return {"outcome": "refused", "reason": "repo_refused", "run_id": "bot-run-2"}

    status, line = _run_unit(folder, answer, apply=apply)
    assert status == 1 and line["write_outcome"] == "failed" and line["reason"] == "write_refused"
    assert len(asked) == requests
    assert line["bot_reason"] == ("repo_refused" if requests else None)
    assert line["run_id"] == ("bot-run-2" if requests else None)
    assert json.loads((folder / f"outcome-{PROPOSAL}.json").read_text()) == {
        "proposal": PROPOSAL, "outcome": "failed", "reason": "write_refused"}


@pytest.mark.parametrize("reply", [None, {"outcome": "failed", "reason": "raw_exception_text"}, {"outcome": "ok"}],
                         ids=["lost-reply", "failed-reply", "no-issue-number"])
def test_write_unanswered_leaves_no_outcome(folder, reply):
    _file(folder, f"claimed-{PROPOSAL}.json", _write_plan())
    asked = []

    def answer(request):
        asked.append(request)
        if reply is None:
            raise TimeoutError("raw_exception_text")
        return reply

    status, line = _run_unit(folder, answer)
    assert status == 1 and line["reason"] == "write_unconfirmed"
    assert "raw_exception_text" not in json.dumps(line)
    assert len(asked) == 1 and not (folder / f"outcome-{PROPOSAL}.json").exists()


def test_write_outcome_publish_failure_does_not_redispatch(folder, monkeypatch):
    _file(folder, f"claimed-{PROPOSAL}.json", _write_plan())
    asked = []

    def out_of_space(*args):
        raise OSError("disk full")

    monkeypatch.setattr(agent_folder, "write", out_of_space)
    status, line = _run_unit(folder, lambda request: asked.append(request) or {"outcome": "ok", "number": 12})
    assert status == 1 and line["reason"] == "lead_outcome_write_failed" and line["error_type"] == "OSError"
    assert len(asked) == 1 and not (folder / f"outcome-{PROPOSAL}.json").exists()
    assert lead_run._dispatch(folder, AGENT, lambda *a, **kw: pytest.fail("write started again")) == ([], [])


def test_the_leads_record_shows_each_run_s_step_from_the_host_s_own_files(tmp_path: Path) -> None:
    """Brian could not see where Gen's lead runs stood (2026-12-26): each run is one row, written without a model."""
    runs = tmp_path / "lead-runs"
    runs.mkdir()
    now = time.time()
    track = "acme/widgets#7"
    _file(runs, "start-" + "a" * 16 + ".json", {"fire": "a" * 16, "track": track, "run": 2, "runs": 3})
    _file(runs, "claimed-" + "b" * 16 + ".json", {"fire": "b" * 16, "track": track})
    _file(runs, "done-" + "c" * 16 + ".json", {"fire": "c" * 16, "track": track})
    _file(runs, "outcome-" + "c" * 16 + ".json", {"fire": "c" * 16, "outcome": "opened", "repo": "widgets", "item": 12,
                                                    "url": "https://example.com/pull/5", "track": track})
    _file(runs, "claimed-" + "d" * 16 + ".json", {"fire": "d" * 16, "track": track})
    _file(runs, "outcome-" + "d" * 16 + ".json", {"fire": "d" * 16, "outcome": "failed", "reason": "lead_result_refused"})
    _file(runs, "claimed-" + "e" * 16 + ".json", {"fire": "e" * 16, "track": track})
    _file(runs, "outcome-" + "e" * 16 + ".json", {"fire": "e" * 16, "outcome": "failed", "reason": "x"},
          mtime=now - lead_run.LEDGER_KEEP_S - 60)
    (runs / "notes.txt").write_text("ignored")
    rows = {row["fire"]: row for row in lead_run.ledger(runs, "gen", now)}
    assert {fire: row["step"] for fire, row in rows.items()} == {
        "a" * 16: "waiting", "b" * 16: "working", "c" * 16: "review", "d" * 16: "stopped"}
    assert (rows["a" * 16]["run"], rows["a" * 16]["runs"], rows["a" * 16]["item"]) == (2, 3, None)
    assert (rows["c" * 16]["item"], rows["c" * 16]["pull"]) == ("acme/widgets#12", "https://example.com/pull/5")
    assert rows["d" * 16]["reason"] == "lead_result_refused" and rows["d" * 16]["ended"] is not None
    assert all(row["who"] == "gen" and row["track"] == track for row in rows.values())


def test_a_run_whose_unit_died_without_an_outcome_reads_as_stopped_not_working_forever(tmp_path: Path) -> None:
    runs = tmp_path / "lead-runs"
    runs.mkdir()
    _file(runs, "claimed-" + "b" * 16 + ".json", {"fire": "b" * 16, "track": "acme/widgets#7"})
    [row] = lead_run.ledger(runs, "gen", time.time() + lead_run.UNIT_LIMIT_S + 1)
    assert (row["step"], row["reason"]) == ("stopped", "run_unit_lost")


def test_an_unreadable_run_file_fails_the_record_instead_of_dropping_the_run(tmp_path: Path) -> None:
    runs = tmp_path / "lead-runs"
    runs.mkdir()
    (runs / ("claimed-" + "b" * 16 + ".json")).write_text("not json")
    with pytest.raises(lead_run.Refused, match="lead_ledger_unreadable"):
        lead_run.ledger(runs, "gen", time.time())


def test_a_start_waits_while_a_swap_holds_the_leads_lock_or_its_transaction_is_pending(folder: Path) -> None:
    (folder / ("start-" + "a" * 16 + ".json")).write_text("{}")
    root = folder.parent / "swap"
    calls: list[list[str]] = []

    def command(argv: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    with swap.leads_lock(root, shared=False):
        assert lead_run.dispatch(folder, AGENT, command, swap_root=root) == ([], [])
    assert (folder / ("start-" + "a" * 16 + ".json")).exists() and not calls
    # A swap killed mid-watch leaves its transaction pending until recover restarts the container: no run starts.
    swap.atomic_json(root / "pointer.json", {"current": None, "previous": None, "pending": True})
    assert lead_run.dispatch(folder, AGENT, command, swap_root=root) == ([], []) and not calls
    (root / "pointer.json").write_text("not json")
    assert lead_run.dispatch(folder, AGENT, command, swap_root=root) == ([], []) and not calls
    swap.atomic_json(root / "pointer.json", {"current": None, "previous": None, "pending": False})
    assert lead_run.dispatch(folder, AGENT, command, swap_root=root) == (["a" * 16], [])


def test_a_busy_server_does_not_refuse_a_run_whose_isolation_probes_take_longer_than_the_health_units_bound(
        folder, config, monkeypatch):
    # 12-27: two runs started with a heavy job on two cores; their probe exec passed 30 s and both were refused.
    bounds: list[float] = []
    monkeypatch.setattr(network, "probe", lambda *a, **k: bounds.append(k["exec_timeout"]) or network.Isolation(
        (), (), {"probed": 5}))
    calls, command = setup_run(folder)

    def timed(argv, *, timeout):
        if argv[-2:] == ["-e", lead_run.AWS_PROBE]:
            bounds.append(timeout)
        return command(argv, timeout=timeout)
    finish(folder, config, timed, [])
    assert bounds == [lead_run.EXEC_TIMEOUT_S] * 2 and lead_run.EXEC_TIMEOUT_S > network.EXEC_TIMEOUT_S
    assert lead_run.SETUP_S >= 60 + network.NFT_TIMEOUT_S + network.IP_TIMEOUT_S + network.INSPECT_TIMEOUT_S \
        + 2 * lead_run.EXEC_TIMEOUT_S
