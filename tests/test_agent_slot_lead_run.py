"""The host half of an API lead run: claim each start once, prove isolation before the run, and push only the
run's own branch of its own listed track through the bot."""
from __future__ import annotations

import base64
import json
import subprocess

import pytest

from krepis.agent_slot import lead_run, network
from krepis.agent_slot.settings import LeadBot

AGENT = "gen"
FIRE = "0123456789abcdef"
BOT = LeadBot(function="example-bot:leads", role="example-invoke", owner="example")
TRACKS = [{"runner": "api", "repo": "example/tools", "number": 7},
          {"runner": "api", "repo": "example/library", "number": 9},
          {"runner": "routine", "repo": "example/tools", "number": 8}]


def done(argv, stdout="", code=0):
    return subprocess.CompletedProcess(argv, code, stdout, "")


@pytest.fixture
def folder(tmp_path):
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


def result(**fields):
    return {"fire": FIRE, "track": "example/tools#7", "item": 12, "branch": "deepseek/lead-7/12",
            "title": "Fix the example", "body": "What changed.", "stopped": "One item done.", **fields}


def setup_run(folder, written=None, heads=None, aws=None):
    """A claimed start, and a command that answers the AWS probe, writes the run's files and lists bundle heads."""
    (folder / f"claimed-{FIRE}.json").write_text(json.dumps({"fire": FIRE, "track": "example/tools#7"}))
    calls = []

    def command(argv, *, timeout):
        calls.append(argv)
        if argv[-2:] == ["-e", lead_run.AWS_PROBE]:
            return done(argv, json.dumps(aws or {"env": [], "files": []}))
        if "lead" in argv and "run" in argv:
            (folder / f"{FIRE}.json").write_text(json.dumps(written if written is not None else result()))
            (folder / f"{FIRE}.bundle").write_bytes(b"bundle")
            return done(argv)
        if argv[1:3] == ["bundle", "list-heads"]:
            return done(argv, "".join(f"{'a' * 40} {ref}\n" for ref in heads or ["refs/heads/deepseek/lead-7/12"]))
        raise AssertionError(argv)
    return calls, command


def finish(folder, config, command, asked):
    def ask(request):
        asked.append(request)
        return {"outcome": "ok", "pull": 41, "url": "https://example.com/pull/41"}
    return lead_run.finish(agent=AGENT, fire=FIRE, command=command, podman="podman", container="agent-gen",
                           entrypoint=["node", "cli.js"], config_target="/etc/agens.json", config_source=config,
                           folder=folder, bot=BOT, ask=ask)


def test_each_start_is_claimed_once_and_starts_its_own_run_unit(folder):
    (folder / f"start-{FIRE}.json").write_text("{}")
    (folder / "start-..%2f.json").write_text("{}")
    calls = []
    started, failed = lead_run.dispatch(folder, AGENT, lambda argv, *, timeout: calls.append(argv) or done(argv))
    assert (started, failed) == ([FIRE], ["start_name_refused"])
    assert calls == [["systemctl", "start", "--no-block", f"agent-lead-{AGENT}@run-{FIRE}.service"]]
    assert (folder / f"claimed-{FIRE}.json").exists()
    assert lead_run.dispatch(folder, AGENT, lambda argv, *, timeout: done(argv)) == ([], ["start_name_refused"])


def test_a_run_pushes_its_own_branch_and_opens_its_pull_request_through_the_bot(folder, config):
    calls, command = setup_run(folder)
    asked = []
    outcome = finish(folder, config, command, asked)
    assert [request["action"] for request in asked] == ["push", "open"]
    assert asked[0] == {"action": "push", "repo": "tools", "head": "deepseek/lead-7/12",
                        "bundle": base64.b64encode(b"bundle").decode()}
    assert "Closes #12" in str(asked[1]["body"])
    assert outcome["url"] == "https://example.com/pull/41" and outcome["aws_visible"] == 0
    assert calls[1][:4] == ["podman", "exec", "agent-gen", "node"] and calls[1][-5:-2] == ["run", "--fire", FIRE]
    assert sorted(path.name for path in folder.iterdir()) == [f"done-{FIRE}.json"]


@pytest.mark.parametrize(("written", "code"), [
    (result(branch="deepseek/lead-9/12"), "lead_branch_refused"),
    (result(branch="main"), "lead_branch_refused"),
    (result(track="example/library#9"), "lead_result_refused"),
    (result(fire="fedcba9876543210"), "lead_result_refused"),
    (result(item="12"), "lead_result_refused"),
])
def test_a_run_naming_another_lead_s_branch_or_repository_pushes_nothing(folder, config, written, code):
    asked = []
    with pytest.raises(lead_run.Refused) as refused:
        finish(folder, config, setup_run(folder, written=written)[1], asked)
    assert refused.value.code == code and asked == []


def test_a_track_owned_elsewhere_or_unlisted_pushes_nothing(folder, config):
    asked = []
    with pytest.raises(lead_run.Refused, match="lead_repo_refused"):
        lead_run.finish(agent=AGENT, fire=FIRE, command=setup_run(folder)[1], podman="podman", container="c",
                        entrypoint=["node"], config_target="/c", config_source=config, folder=folder,
                        bot=BOT.model_copy(update={"owner": "other"}), ask=lambda r: asked.append(r) or {})
    config.write_text(json.dumps({"leads": {"tracks": TRACKS[2:], "run": {"out_path": f"/x/{lead_run.RUNS}"}}}))
    with pytest.raises(lead_run.Refused, match="track_not_listed"):
        finish(folder, config, setup_run(folder)[1], asked)
    assert asked == []


def test_a_bundle_carrying_any_other_ref_pushes_nothing(folder, config):
    asked = []
    heads = ["refs/heads/deepseek/lead-7/12", "refs/heads/main"]
    with pytest.raises(lead_run.Refused, match="lead_bundle_refused"):
        finish(folder, config, setup_run(folder, heads=heads)[1], asked)
    assert asked == []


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
                        entrypoint=["node"], config_target="/c", config_source=config, folder=folder, bot=None,
                        ask=lambda r: {})
    config.write_text(json.dumps({"leads": {"tracks": TRACKS, "run": {"out_path": "/var/lib/agent/elsewhere"}}}))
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
