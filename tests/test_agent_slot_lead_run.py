"""The host half of an API lead run: claim each start once, prove isolation before the run, and push only the
run's own branch of its own listed track through the bot."""
from __future__ import annotations

import base64
import json
import os
import subprocess
import time
from pathlib import Path

import pytest

from krepis.agent_slot import lead_run, network, swap
from krepis.agent_slot.settings import LeadBot

AGENT = "gen"
FIRE = "0123456789abcdef"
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


def result(**fields):
    return {"fire": FIRE, "track": "example/tools#7", "item": 12, "branch": "deepseek/lead-7/12",
            "title": "Fix the example", "body": "What changed.", "stopped": "One item done.", **fields}


def bundle(*refs):
    """A v3 bundle header with a capability, a prerequisite and these refs, then a stand-in pack."""
    lines = [b"# v3 git bundle", b"@object-format=sha1", b"-" + b"b" * 40 + b" base"]
    lines += [b"a" * 40 + b" " + ref.encode() for ref in refs or ["refs/heads/deepseek/lead-7/12"]]
    return b"\n".join(lines) + b"\n\nPACK"


def setup_run(folder, written=None, heads=None, aws=None):
    """A claimed start, and a command that answers the AWS probe and writes the run's files."""
    (folder / f"claimed-{FIRE}.json").write_text(json.dumps({"fire": FIRE, "track": "example/tools#7"}))
    calls = []

    def command(argv, *, timeout):
        calls.append(argv)
        if argv[-2:] == ["-e", lead_run.AWS_PROBE]:
            return done(argv, json.dumps(aws or {"env": [], "files": []}))
        if "lead" in argv and "run" in argv:
            (folder / f"{FIRE}.json").write_text(written if isinstance(written, str) else json.dumps(
                written if written is not None else result()))
            (folder / f"{FIRE}.bundle").write_bytes(bundle(*(heads or [])))
            return done(argv)
        raise AssertionError(argv)
    return calls, command


def finish(folder, config, command, asked, ask=None):
    def answer(request):
        asked.append(request)
        return {"outcome": "ok", "pull": 41, "url": "https://example.com/pull/41"}
    return lead_run.finish(agent=AGENT, fire=FIRE, command=command, podman="podman", container="agent-gen",
                           entrypoint=["node", "cli.js"], config_target="/etc/agens.json", config_source=config,
                           folder=folder, runs_target=RUNS_TARGET, bot=BOT, ask=ask or answer)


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


def test_a_run_pushes_its_own_branch_and_opens_its_pull_request_through_the_bot(folder, config):
    calls, command = setup_run(folder)
    asked = []
    outcome = finish(folder, config, command, asked)
    assert [request["action"] for request in asked] == ["push", "open"]
    assert asked[0] == {"action": "push", "repo": "tools", "head": "deepseek/lead-7/12",
                        "bundle": base64.b64encode(bundle()).decode()}
    assert "Closes #12" in str(asked[1]["body"])
    assert outcome["url"] == "https://example.com/pull/41" and outcome["aws_visible"] == 0
    assert calls[1][:4] == ["podman", "exec", "agent-gen", "node"] and calls[1][-5:-2] == ["run", "--fire", FIRE]
    assert sorted(path.name for path in folder.iterdir()) == [f"done-{FIRE}.json", f"outcome-{FIRE}.json"]
    # Agens settles the fire and posts its pull request from this file.
    assert json.loads((folder / f"outcome-{FIRE}.json").read_text()) == {
        "fire": FIRE, "outcome": "opened", "pull": outcome["pull"], "url": "https://example.com/pull/41",
        "item": 12, "track": "example/tools#7"}


@pytest.mark.parametrize(("written", "code"), [
    (result(branch="deepseek/lead-9/12"), "lead_branch_refused"),
    (result(branch="main"), "lead_branch_refused"),
    (result(track="example/library#9"), "lead_result_refused"),
    (result(fire="fedcba9876543210"), "lead_result_refused"),
    (result(item="12"), "lead_result_refused"),
    ("[1, 2]", "lead_result_refused"),
    ("not json", "lead_result_refused"),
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
                        runs_target=RUNS_TARGET, bot=BOT.model_copy(update={"owner": "other"}), ask=lambda r: asked.append(r) or {})
    config.write_text(json.dumps({"leads": {"tracks": TRACKS[2:], "run": {"out_path": RUNS_TARGET}}}))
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


@pytest.mark.parametrize("data", [b"# v2 git bundle\n" + b"a" * 40 + b" refs/heads/main\nno blank line",
                                  b"not a bundle\n\n", b"# v2 git bundle\nnot-an-oid refs/heads/x\n\n"])
def test_a_bundle_header_git_would_not_read_pushes_nothing(data):
    with pytest.raises(lead_run.Refused, match="lead_bundle_refused"):
        lead_run.bundle_refs(data)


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


def test_a_bot_call_that_raises_is_a_fixed_reason_and_opens_nothing(folder, config):
    asked = []

    def broken(request):
        asked.append(request)
        raise TimeoutError("read timed out")
    with pytest.raises(lead_run.Refused, match="bot_push_unanswered"):
        finish(folder, config, setup_run(folder)[1], [], ask=broken)
    assert [request["action"] for request in asked] == ["push"]


def test_a_run_unit_outlasts_its_setup_run_and_both_bot_calls():
    assert lead_run.UNIT_LIMIT_S >= lead_run.SETUP_S + lead_run.RUN_LIMIT_S + 2 * lead_run.BOT_CALL_S


def test_a_start_whose_claim_cannot_be_taken_fails_the_check(folder: Path) -> None:
    (folder / f"start-{FIRE}.json").write_text("{}")
    (folder / f"claimed-{FIRE}.json").mkdir()
    (folder / f"claimed-{FIRE}.json" / "x").write_text("")
    assert lead_run.dispatch(folder, AGENT, lambda argv, *, timeout: done(argv), swap_root=folder.parent / "swap") == (
        [], [f"start_claim_failed: {FIRE}"])


def test_a_run_that_stops_without_a_change_keeps_agens_s_code_in_the_failure(folder, config):
    """The run's own code reaches the journal, so the failure page's reason is there, not only an exit status."""
    calls, command = setup_run(folder)
    settled = {"event": "lead_run_settled", "fire": FIRE, "outcome": "failed", "error": "lead_bundle_failed"}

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


def test_the_leads_record_shows_each_run_s_step_from_the_host_s_own_files(tmp_path: Path) -> None:
    """Brian could not see where Gen's lead runs stood (2026-12-26): each run is one row, written without a model."""
    runs = tmp_path / "lead-runs"
    runs.mkdir()
    now = time.time()
    track = "acme/widgets#7"
    _file(runs, "start-" + "a" * 16 + ".json", {"fire": "a" * 16, "track": track, "run": 2, "runs": 3})
    _file(runs, "claimed-" + "b" * 16 + ".json", {"fire": "b" * 16, "track": track})
    _file(runs, "done-" + "c" * 16 + ".json", {"fire": "c" * 16, "track": track})
    _file(runs, "outcome-" + "c" * 16 + ".json", {"fire": "c" * 16, "outcome": "opened", "item": 12,
                                                    "url": "https://example.com/pull/5", "track": track})
    _file(runs, "claimed-" + "d" * 16 + ".json", {"fire": "d" * 16, "track": track})
    _file(runs, "outcome-" + "d" * 16 + ".json", {"fire": "d" * 16, "outcome": "failed", "reason": "lead_bundle_refused"})
    _file(runs, "claimed-" + "e" * 16 + ".json", {"fire": "e" * 16, "track": track})
    _file(runs, "outcome-" + "e" * 16 + ".json", {"fire": "e" * 16, "outcome": "failed", "reason": "x"},
          mtime=now - lead_run.LEDGER_KEEP_S - 60)
    (runs / "notes.txt").write_text("ignored")
    rows = {row["fire"]: row for row in lead_run.ledger(runs, "gen", now)}
    assert {fire: row["step"] for fire, row in rows.items()} == {
        "a" * 16: "waiting", "b" * 16: "working", "c" * 16: "review", "d" * 16: "stopped"}
    assert (rows["a" * 16]["run"], rows["a" * 16]["runs"], rows["a" * 16]["item"]) == (2, 3, None)
    assert (rows["c" * 16]["item"], rows["c" * 16]["pull"]) == ("acme/widgets#12", "https://example.com/pull/5")
    assert rows["d" * 16]["reason"] == "lead_bundle_refused" and rows["d" * 16]["ended"] is not None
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
