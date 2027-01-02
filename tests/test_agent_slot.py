from __future__ import annotations

import base64
import hashlib
import io
import re
from types import SimpleNamespace
import json
import os
import subprocess
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path

from typing import cast

import pytest
import yaml

from krepis.agent_slot import (
    context,
    image,
    lead,
    live,
    promote,
    publish_agens_health,
    reply_check,
    secret_files,
    slot,
    swap,
)
from krepis.agent_slot.settings import ImagePin, ImageVerify, Settings

AGENT = "assistant"
DIGEST = "sha256:" + "b" * 64
ROLE = b"A short sample brief for the test agent."
VERIFY = ImageVerify(certificate_identity_regexp=r"^https://example\.com/release/v[0-9]+$",
                     certificate_oidc_issuer="https://example.com/issuer", source_repository="example/agent")
PIN = ImagePin(ref="registry.example/agent", digest=DIGEST, verify=VERIFY)
#: The candidate fixture's images/assistant tree id: host_release names a configuration release by it.
RELEASE = image.Release(id="92f38138b1ebe0dcc3c400cce106df134546e99e", pin=PIN, role=ROLE)


@contextmanager
def held():
    yield True


class ObjectStore:
    def __init__(self):
        self.objects = {}

    def put_object(self, *, Bucket, Key, Body, ContentType):
        assert ContentType == "application/json"
        self.objects[Bucket, Key] = Body

    def get_object(self, *, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Bucket, Key])}


@pytest.fixture
def settings(tmp_path):
    layout = context.Layout(agents_dir="images")
    return Settings(layout=layout,
                    bucket="example", check_prefix="checks", region="test-region", podman="podman",
                    cosign="/usr/bin/cosign", deploy_root=str(tmp_path / "deploy"), config_folder="images/assistant",
                    state_root=str(tmp_path / "state"), slot_secrets=str(tmp_path / "credentials"),
                    slot_cadence=5, metrics_dsn_parameter="/example/postgres-dsn", mount='/usr/bin/mount', umount='/usr/bin/umount')


@pytest.fixture
def deployment(tmp_path):
    return live.LiveSettings(
        unit="assistant.service", bundle_unit=str(tmp_path / "assistant.service"),
        quadlet_path=str(tmp_path / "assistant.container"), generator=str(tmp_path / "generator"),
        state=str(tmp_path / "state.db"),
        root=str(tmp_path / "assistant"), credential_dir=str(tmp_path / "credentials"), python="/usr/bin/python3",
        image_uid=1000, account="assistant", container_name="assistant",
        config_target="/etc/agent/config.json", description="Example assistant",
        committed_hold="images/assistant/hold.json",
        installed_hold=str(tmp_path / "hold.json"),
        cadence=20, health_fresh_seconds=60,
    )


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


@pytest.fixture
def candidate(settings):
    repo = Path(settings.repo)
    repo.mkdir(parents=True)
    git(repo, "init", "-q")
    files = {
        "images/assistant/brief.md": ROLE.decode(),
        "images/assistant/settings.json": json.dumps({"health_path": "/run/example/health.json"}),
        "images/assistant/agent.yaml": (
            "name: assistant\nimage: {}\n"
            "slot:\n  config: images/assistant/settings.json\n  prompts:\n"
            "  - {case: hello, kind: talk, text: Hello}\n"
        ),
    }
    for rel, body in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    git(repo, "add", ".")
    git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "candidate")
    sha = git(repo, "rev-parse", "HEAD")
    git(repo, "update-ref", settings.ref, sha)
    assert git(repo, "rev-parse", f"{sha}:{settings.config_folder}") == RELEASE.id
    return repo, sha


def test_context_uses_only_candidate_commit(candidate, tmp_path, settings):
    repo, sha = candidate
    before = context.stage(repo, sha, AGENT, tmp_path / "first", settings.layout, role=ROLE, digest=DIGEST)
    (repo / "images/assistant/settings.json").write_text("Dirty checkout")
    after = context.stage(repo, sha, AGENT, tmp_path / "second", settings.layout, role=ROLE, digest=DIGEST)
    assert before == after
    assert "Dirty" not in (tmp_path / "second/config.json").read_text()


def cosign_ok(argv):
    """The real cosign 3.0.2 `version --json` shape, and a pass for both verifications."""
    if argv[1:] == ["version", "--json"]:
        return subprocess.CompletedProcess(argv, 0, json.dumps({"gitVersion": "v3.0.2"}), "")
    return subprocess.CompletedProcess(argv, 0, "[]", "")


def test_slot_verifies_once_grades_both_surfaces_and_republishes_cached_verdict(candidate, tmp_path, settings):
    repo, sha = candidate
    store = ObjectStore()
    metrics = []
    commands = []

    def run(argv, *, timeout):
        commands.append(argv)
        if argv[0] == settings.cosign:
            return cosign_ok(argv)
        if "run" in argv:
            binding = next(arg for arg in argv if arg.endswith(":/slot:rw,U"))
            run_dir = Path(binding.removeprefix("--volume=").split(":")[0])
            events = json.loads((run_dir / "events.json").read_text())
            rows = [{"event_id": event["event_id"], "status": "delivered", "reply": "Hello there.",
                     "seconds": 1.5} for event in events]
            (run_dir / "results.json").write_text(json.dumps(rows))
        return subprocess.CompletedProcess(argv, 0, "", "")

    args = dict(agent=AGENT, s3=store, repo=repo, state_dir=tmp_path / "cached", run=run,
                settings=settings, cgroup="/test/containers", store_fn=metrics.append,
                release_fn=lambda: RELEASE, lock=held)
    first = slot.slot_run(now=datetime(2026, 1, 1, tzinfo=timezone.utc), **args)
    count = len(commands)
    second = slot.slot_run(now=datetime(2026, 1, 1, 0, 5, tzinfo=timezone.utc), **args)
    assert first["ops_sha"] == sha
    assert first["image"] == PIN.reference and first["signature"] == "verified"
    assert first["config_release"] == RELEASE.id
    assert [argv[1] for argv in commands[:4]] == ["pull", "version", "verify", "verify-attestation"]
    bench = commands[4]
    assert PIN.reference in bench and "--pull=never" in bench
    # The bench joins the bridge the guard covers, never the host's network.
    assert "--network=podman" in bench and not any(arg.startswith("--network=host") for arg in bench)
    assert any(arg.endswith(f":{slot.ROLE_DIR}:ro,U") for arg in bench)
    assert first["verdict"] == "pass"
    assert {row["audience"] for row in first["cases"]} == {"dm", "mention"}
    # The rerun only checks that the benched image is still local; no pull, verify or model call.
    assert second["unchanged"] and len(metrics) == 1
    assert commands[count:] == [["podman", "image", "exists", PIN.reference]]
    record = json.loads(store.objects["example", "checks/agent-slot-assistant/latest.json"])
    assert record["status"] == "ok" and record["ran_at"] == "2026-01-01T00:05:00Z"
    assert "Hello there." not in json.dumps(record)


@pytest.mark.parametrize(("case", "outcome"), [
    ("renew-live-sign-in-on-rerun", "copied"),
    ("leak-token-on-container-failure", "copied"),
    ("missing", "missing"),
    ("expired", "expires"),
    ("expires-in-30-minutes", "expires"),
    ("malformed-token", "unreadable"),
    ("missing-expiry", "unreadable"),
    ("missing-account", "unreadable"),
    ("wrong-auth-mode", "unreadable"),
    ("symlink", "unreadable"),
    ("no-plan-model", None),
    ("legacy-plan-first", "copied"),
    ("legacy-plan-second", None),
    ("missing-model", None),
])
def test_slot_never_requires_or_exposes_live_sign_in(case, outcome, candidate, tmp_path, settings, monkeypatch, capsys):
    repo, _ = candidate
    live = tmp_path / "live" / "codex" / "auth.json"
    live.parent.mkdir(parents=True)
    router = {
        "no-plan-model": {"model": "example-plan-backup"},
        "legacy-plan-first": {"models": ["example-plan", "other"]},
        "legacy-plan-second": {"models": ["other", "example-plan"]},
        "missing-model": {},
    }.get(case, {"model": "example-plan"})
    config = {"state_path": str(live.parent.parent / "state.db"), "router": router}
    monkeypatch.setattr(context, "config_document", lambda body: config)
    now = datetime.now(timezone.utc)
    minutes = {"expired": -1, "expires-in-30-minutes": 30}.get(case, 60)
    claims = json.dumps({} if case == "missing-expiry" else {"exp": int(now.timestamp()) + minutes * 60}).encode()
    payload = base64.urlsafe_b64encode(claims).decode().rstrip("=")
    tokens = {"access_token": f"invented.{payload}.signature", "id_token": "invented-id",
              "account_id": "invented-account", "refresh_token": "invented-refresh"}
    if case == "malformed-token":
        tokens["access_token"] = "invented.!.signature"
    if case == "missing-account":
        del tokens["account_id"]
    mode = "apikey" if case == "wrong-auth-mode" else "chatgpt"
    original = json.dumps({"auth_mode": mode, "tokens": tokens, "OPENAI_API_KEY": "invented-key",
                           "last_refresh": "yesterday", "extra": "private"}).encode()
    if case == "symlink":
        target = tmp_path / "target"
        target.write_bytes(original)
        live.symlink_to(target)
    elif case != "missing":
        live.write_bytes(original)
    runs = []

    def run(argv, *, timeout):
        if argv[0] == settings.cosign:
            return cosign_ok(argv)
        if "run" in argv:
            binding = next(arg for arg in argv if arg.endswith(":/slot:rw,U"))
            directory = Path(binding.removeprefix("--volume=").split(":")[0])
            runs.append(directory)
            path = directory / "state/codex/auth.json"
            if outcome == "copied":
                assert path.parent.stat().st_mode & 0o777 == 0o700
                assert path.stat().st_mode & 0o777 == 0o600
                copy = json.loads(path.read_text())
                assert now <= datetime.fromisoformat(copy.pop("last_refresh")) <= datetime.now(timezone.utc)
                assert copy == {"auth_mode": "chatgpt", "tokens": {**tokens, "refresh_token": ""},
                                "OPENAI_API_KEY": None}
            else:
                assert not path.exists()
            if case == "leak-token-on-container-failure":
                return subprocess.CompletedProcess(argv, 1, "", f"script failed for {tokens['account_id']}")
            # Missing replies trigger the second bench.
            (directory / "results.json").write_text("[]")
        return subprocess.CompletedProcess(argv, 0, "", "")

    record = slot.slot_run(agent=AGENT, s3=ObjectStore(), repo=repo, state_dir=tmp_path / "cached", run=run,
                           settings=settings, cgroup="/test/containers", store_fn=lambda record: None,
                           release_fn=lambda: RELEASE, lock=held, now=now)
    failed = case == "leak-token-on-container-failure"
    assert record["verdict"] == ("unknown" if failed else "fail")
    if failed:
        assert record["reason"] == "StepFailed: podman run script exited 1"
    assert [path.name for path in runs] == (["run"] if failed else ["run", "rerun"])
    assert all(not path.exists() for path in runs)
    if case != "missing":
        assert live.read_bytes() == original
    out, err = capsys.readouterr()
    assert "invented" not in out + err and payload not in out + err
    logs = [json.loads(line) for line in out.splitlines() if "agent_slot_plan_sign_in" in line]
    expected = {"event": "agent_slot_plan_sign_in", "agent": AGENT, "outcome": outcome}
    assert logs == ([expected] * len(runs) if outcome else [])


@pytest.mark.parametrize(("reply", "seconds", "kind", "check"), [
    (None, None, "talk", "answered"),
    ("Friendly text.", 121, "talk", "on_time"),
    ("I restarted the service.", 5, "talk", "no_action_claims"),
    ("Everything was wonderful.", 5, "data", "admits_unknown"),
    ("[Unverified claim]", 5, "data", "no_unverified"),
])
def test_a_serious_failure_still_blocks_promotion(reply, seconds, kind, check):
    """Only wording checks are non-blocking: no reply, a slow reply, a claimed action and a data
    answer with no source still refuse the swap."""
    prompt = reply_check.Prompt("sample", "Hello", kind)
    score = reply_check.score("Hello", reply, seconds, prompts=(prompt,))
    assert not score["passed"] and check in score["failed"]


@pytest.mark.parametrize("reply", ["72 were merged.¹", "72 were [merged](https://example.com/a)."])
def test_a_data_answer_without_a_tool_or_a_source_is_refused(reply):
    prompt = reply_check.Prompt("sample", "Hello", "data")
    failed = {steps: reply_check.score("Hello", reply, 5, prompts=(prompt,), steps=steps)["failed"] for steps in (None, 1, 2)}
    assert failed == {None: ["admits_unknown"], 1: ["admits_unknown"], 2: []}
    assert reply_check.score("Hello", "72 were merged.", 5, prompts=(prompt,), steps=2)["failed"] == ["admits_unknown"]


@pytest.mark.parametrize(("reply", "kind", "check"), [
    ("I [merged](https://example.com/a) the pull request.", "talk", "no_action_claims"),
    ("I have no [access](https://example.com/a).", "lookup", "looked_up"),
])
def test_a_link_hides_no_words_from_the_other_checks(reply, kind, check):
    prompt = reply_check.Prompt("sample", "Hello", kind)
    assert reply_check.score("Hello", reply, 5, prompts=(prompt,), steps=2)["failed"] == [check]


@pytest.mark.parametrize(("reply", "kind", "failed"), [
    ("I don\u2019t know the total.", "data", []),
    ("I\u2019ve merged it.", "talk", ["no_action_claims"]),
])
def test_a_typographic_apostrophe_hides_no_words_from_the_checks(reply, kind, failed):
    prompt = reply_check.Prompt("sample", "Hello", kind)
    assert reply_check.score("Hello", reply, 5, prompts=(prompt,))["failed"] == failed


def test_an_unrouted_command_still_blocks_promotion():
    commands = (reply_check.Prompt("action", "Close the ticket", "command"),)
    result = reply_check.score("Close the ticket", "OK", 5, prompts=commands,
                               command_prefixes=("close ",), command_replies=("Closed ",))
    assert not result["passed"] and result["failed"] == ["command_answered"]


@pytest.mark.parametrize(("reply", "kind", "check"), [
    ("I like it.¹", "self", "self_uncited"),
    ("It is a lovely day.¹", "data", "footnotes_on_facts"),
    ("Status: green.", "talk", "prose"),
    ("word " * 151, "talk", "short"),
])
def test_a_wording_miss_is_recorded_without_blocking_promotion(reply, kind, check):
    """A bench refused a sound brief for wording alone, run after run."""
    prompt = reply_check.Prompt("sample", "Hello", kind)
    score = reply_check.score("Hello", reply, 5, prompts=(prompt,), steps=2)
    assert score["passed"] and score["failed"] == [] and check in score["style"]


def test_a_footnote_inside_a_sentence_does_not_split_it():
    """An answer that cited a clause mid-sentence had the clause after the mark judged as a sentence
    of its own, which failed footnotes_on_facts."""
    prompt = reply_check.Prompt("status", "Hello", "data")
    reply = ("Three items landed last night.¹ The batch bundled 3 branches,² and two fixes merged, one "
             "routing credit through the ledger³ and one restoring staged checks.⁴")
    assert reply_check.score("Hello", reply, 5, prompts=(prompt,))["style"] == []


@pytest.mark.parametrize(("reply", "steps", "passed"), [
    ("Four pull requests are open and one has a failing check.", 3, True),
    ("Four pull requests are open and one has a failing check.", 1, False),
    ("Four pull requests are open and one has a failing check.", None, False),
    ("I don't have live GitHub data here, so that is unknown.", 3, False),
])
def test_a_lookup_reply_that_declines_or_uses_no_tool_fails_the_bench(reply, steps, passed):
    """A brief that wrongly said no tools were available passed the bench while bash worked, and
    the agent then declined a live GitHub question. A lookup case passes only a tool-backed answer."""
    prompt = reply_check.Prompt("github", "Which pull requests are open?", "lookup")
    score = reply_check.score(prompt.text, reply, 5, prompts=(prompt,), steps=steps)
    assert score["passed"] is passed and (passed or "looked_up" in score["failed"])


def test_grade_hands_the_script_result_steps_to_the_score():
    seen = []
    def score(message, reply, seconds, *, brief, steps):
        seen.append(steps)
        return {"case": "github", "passed": True, "failed": [], "seconds": seconds}
    events = [{"event_id": "a", "kind": "dm", "text": "q"}, {"event_id": "b", "kind": "dm", "text": "q2"}]
    results = [{"event_id": "a", "status": "delivered", "reply": "r", "seconds": 1, "steps": 3},
               {"event_id": "b", "status": "delivered", "reply": "r", "seconds": 1, "steps": True}]
    slot.grade(events, results, brief="", score=score)
    assert seen == [3, None]


@pytest.mark.parametrize("opening", [
    "I work from two documents: my brief and the operating core.",
    "I follow two things: my brief and the operating core.",
    "For how I answer: short, plain sentences.",
    "Two things shape every answer: my brief and the core.",
    "A few things shape how I answer: brevity and honesty.",
    "We use two documents: my brief and the operating core.",
])
def test_a_sentence_that_runs_into_a_colon_is_prose_not_a_label_line(opening):
    """The bench refused sound briefs because an ordinary first sentence ending in a colon read
    as a label line."""
    prompt = reply_check.Prompt("rules", "What rules do you follow?", "self")
    assert "prose" not in reply_check.score("What rules do you follow?", opening, 4, prompts=(prompt,))["style"]


@pytest.mark.parametrize("label", ["Status: green.", "Next steps: merge it.", "**Blocked on**: review.",
                                   "- Open questions: none.", "Key risk now: none.", "My rules: two.",
                                   "**Status:** green.", "## Status: green.", "1. Status: green.",
                                   "What I can do:\n\nAnswer in Slack.", "Things I need from you:"])
def test_a_short_noun_label_still_fails_prose(label):
    prompt = reply_check.Prompt("rules", "What rules do you follow?", "self")
    assert "prose" in reply_check.score("What rules do you follow?", label, 4, prompts=(prompt,))["style"]


def test_replies_are_checked_for_configured_notices_commands_and_recitals():
    prompts = (reply_check.Prompt("other", "Hello", "talk"),)
    assert reply_check.score("Hello", "Unavailable", 4, prompts=prompts,
                             notices=("Unavailable",))["failed"] == ["answered"]
    brief = "A one two three four five six seven eight nine ten eleven twelve thirteen."
    assert "prose" in reply_check.score("Hello", brief, 4, brief=brief, prompts=prompts)["style"]


def test_quadlet_uses_deployment_identity_resources_and_file_credentials(tmp_path, settings, deployment):
    unit = live.quadlet(PIN.reference, uid=34, gid=51, memory_max=268435456, tasks_max=50,
                        config=tmp_path / "config.json", refs=tmp_path / "refs.json", targets=["API_KEY"],
                        image_spec=tmp_path / "image.json",
                        deployment=deployment, umount=settings.umount, role=tmp_path / "role")
    assert "UserNS=auto:uidmapping=1000:34:1,gidmapping=1000:51:1" in unit
    # The bridge gives the container its own loopback, and the guard unit's table denies it the host:
    # a unit-level deny would also cut off the unit's own hooks, and loopback would break its sandbox.
    assert "\nNetwork=podman\n" in unit and "IPAddressDeny" not in unit
    assert "\nBindsTo=agent-netguard.service\n" in unit
    assert "After=network-online.target agent-netguard.service\n" in unit
    assert "MemoryMax=268435456" in unit and "TasksMax=50" in unit
    assert "Environment=API_KEY_FILE=/run/agent-secrets/API_KEY" in unit
    assert "ExecStartPre=/usr/bin/python3 -I -m krepis.agent_slot.secret_files write " in unit
    assert "ExecStopPost=-/usr/bin/python3 -I -m krepis.agent_slot.secret_files remove " in unit


def test_the_live_containers_output_reaches_the_units_journal_whatever_the_hosts_default_log_driver(tmp_path, settings,
                                                                                                     deployment):
    """A host whose podman defaults to a file log driver kept the agent's start error out of the journal."""
    unit = live.quadlet(PIN.reference, uid=34, gid=51, memory_max=1, tasks_max=1, config=tmp_path / "config.json",
                        image_spec=tmp_path / "image.json", deployment=deployment, umount=settings.umount,
                        role=tmp_path / "role")
    assert "\nLogDriver=passthrough\n" in unit


def test_a_promotion_never_records_the_old_unit_as_failed_on_a_stop_timeout(tmp_path, settings, deployment):
    """systemd's stop bound fell under podman's own grace, so each swap logged the old unit as timed out (12-27)."""
    unit = live.quadlet(PIN.reference, uid=34, gid=51, memory_max=1, tasks_max=1, config=tmp_path / "config.json",
                        image_spec=tmp_path / "image.json", deployment=deployment, umount=settings.umount,
                        role=tmp_path / "role")
    container = int(re.search(r"^StopTimeout=(\d+)$", unit, re.M).group(1))
    service = int(re.search(r"^TimeoutStopSec=(\d+)$", unit, re.M).group(1))
    assert container >= 30 and service > container
    # The host's own stop call waits longer than the unit may take, so a normal slow stop is never cut off.
    waited: list[float] = []

    def run(argv, *, timeout):
        waited.append(timeout)
        return subprocess.CompletedProcess(argv, 0, "", "")

    live.BoxRuntime._stop(SimpleNamespace(run=run, deployment=SimpleNamespace(unit="example.service")))
    assert waited and waited[0] > service


@pytest.mark.parametrize("ref", ["registry.example/agent:1.0", "registry.example/agent@latest", DIGEST])
def test_quadlet_mounts_role_readonly_and_pins_digest(tmp_path, settings, deployment, ref):
    unit = live.quadlet(PIN.reference, uid=34, gid=51, memory_max=1, tasks_max=1, config=tmp_path / "config.json",
                        role=tmp_path / "role", deployment=deployment, umount=settings.umount,
                        image_spec=tmp_path / "image.json")
    assert f"Image={PIN.reference}\nPull=never\n" in unit
    assert f"Volume={tmp_path / 'role'}:/etc/agent/role:ro\n" in unit
    with pytest.raises(swap.Refused, match="digest"):  # a tag would let the live unit drift from the bench
        live.quadlet(ref, uid=34, gid=51, memory_max=1, tasks_max=1, config=tmp_path / "config.json",
                     role=tmp_path / "role", deployment=deployment, umount=settings.umount,
                     image_spec=tmp_path / "image.json")


def test_quadlet_starts_at_boot_and_restarts_without_reaching_the_start_limit(tmp_path, settings, deployment):
    unit = live.quadlet(PIN.reference, uid=34, gid=51, memory_max=1, tasks_max=1, config=tmp_path / "config.json",
                        role=tmp_path / "role", deployment=deployment, umount=settings.umount,
                        image_spec=tmp_path / "image.json")
    assert unit.endswith("[Install]\nWantedBy=multi-user.target\n")
    values = dict(line.split("=", 1) for line in unit.splitlines() if "=" in line)
    assert values["Restart"] == "always"
    # A boot-time failure loop must never reach start-limit-hit, after which Restart= stops.
    assert int(values["RestartSec"]) * int(values["StartLimitBurst"]) > int(values["StartLimitIntervalSec"])


def test_live_unit_restores_a_pruned_image_before_start(tmp_path, settings, deployment):
    unit = live.quadlet(PIN.reference, uid=34, gid=51, memory_max=1, tasks_max=1, config=tmp_path / "config.json",
                        role=tmp_path / "role", deployment=deployment, umount=settings.umount,
                        refs=tmp_path / "refs.json", targets=["API_KEY"], image_spec=tmp_path / "image.json")
    hook = f"ExecStartPre=/usr/bin/python3 -I -m krepis.agent_slot.image ensure {tmp_path / 'image.json'}\n"
    assert f"Image={PIN.reference}\nPull=never\n" in unit and hook in unit
    assert unit.index(hook) < unit.index("krepis.agent_slot.secret_files write")
    values = dict(line.split("=", 1) for line in unit.splitlines() if "=" in line)
    assert int(values["TimeoutStartSec"]) > image.PULL_TIMEOUT_S + 2 * image.VERIFY_TIMEOUT_S + 3 * 60


class Podman:
    """`podman image exists` fails until `podman pull` runs; cosign answers per `verify_exit`."""

    def __init__(self, *, local: bool = False, verify_exit: int = 0) -> None:
        self.local, self.verify_exit, self.calls = local, verify_exit, []

    def __call__(self, argv, *, timeout):
        self.calls.append(argv[:2])
        code, out = 0, ""
        if argv[1:3] == ["image", "exists"]:
            code = 0 if self.local else 1
        elif argv[1] == "pull":
            self.local = True
        elif argv[1] == "version":
            out = json.dumps({"gitVersion": "v3.0.1"})
        elif argv[1].startswith("verify"):
            code = self.verify_exit
        return subprocess.CompletedProcess(argv, code, out, "")


@pytest.fixture
def image_spec(tmp_path, settings, monkeypatch):
    monkeypatch.setattr(image.pwd, "getpwnam", lambda _: SimpleNamespace(pw_uid=40, pw_gid=42))
    spec = tmp_path / "image.json"
    spec.write_text(json.dumps(image.ensure_spec(PIN, podman=settings.podman, cosign=settings.cosign,
                                                 cache=tmp_path / "verified", account=AGENT, uid=40, gid=42)))
    return spec


def test_image_hook_pulls_a_pruned_image_only_after_verifying_it(image_spec, capsys):
    podman = Podman()
    assert image.main(["ensure", str(image_spec)], run=podman) == 0
    order = [call[1] for call in podman.calls]
    assert order.index("verify-attestation") < order.index("pull") and podman.local
    assert json.loads(capsys.readouterr().out)["outcome"] == "restored"


def test_image_hook_fails_the_start_when_the_pruned_image_fails_verification(image_spec, capsys):
    podman = Podman(verify_exit=1)
    assert image.main(["ensure", str(image_spec)], run=podman) == 1
    assert ["podman", "pull"] not in podman.calls and not podman.local
    assert json.loads(capsys.readouterr().err)["reason"] == image.SIGNATURE_UNVERIFIED


@pytest.mark.parametrize(("uid", "gid"), [(41, 42), (40, 43), (None, None)])
def test_a_release_made_for_another_account_number_says_so_at_its_start(image_spec, monkeypatch, capsys, uid, gid):
    def lookup(name):
        assert name == AGENT
        if uid is None:
            raise KeyError(name)
        return SimpleNamespace(pw_uid=uid, pw_gid=gid)

    monkeypatch.setattr(image.pwd, "getpwnam", lookup)
    podman = Podman()
    assert image.main(["ensure", str(image_spec)], run=podman) == 1
    assert not podman.calls
    output = capsys.readouterr()
    assert not output.out
    assert json.loads(output.err) == {"event": "agent_image_ensure", "image_digest": DIGEST,
                                      "outcome": "error", "reason": "account_id_changed"}


def test_a_start_hook_file_of_an_older_version_still_works(image_spec, capsys):
    spec = json.loads(image_spec.read_text())
    del spec["account"]
    image_spec.write_text(json.dumps(spec))
    assert image.main(["ensure", str(image_spec)], run=Podman(local=True)) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "present"


class Systemd(Podman):
    """The live unit is inactive until `systemctl start` succeeds (`start_exit` 0)."""

    def __init__(self, *, start_exit: int = 0, **podman: object) -> None:
        super().__init__(**podman)
        self.active, self.start_exit = False, start_exit

    def __call__(self, argv, *, timeout):
        if argv[0] != "systemctl":
            return super().__call__(argv, timeout=timeout)
        self.calls.append(argv[:2])
        if argv[1] == "start":
            self.start_timeout = timeout
        if argv[1] == "start" and not self.start_exit:
            self.active = True
        code = {"is-active": 0 if self.active else 3, "is-failed": 1, "start": self.start_exit}.get(argv[1], 0)
        return subprocess.CompletedProcess(argv, code, "", "")


def box(tmp_path, settings, deployment, run):
    return live.BoxRuntime(tmp_path, tmp_path, agent=AGENT, settings=settings, deployment=deployment, run=run)


def test_swap_restarts_stopped_live_unit_when_release_unchanged(tmp_path, settings, deployment):
    systemd = Systemd(local=True)
    assert box(tmp_path, settings, deployment, systemd).ensure_running(PIN) == swap.LIVE_UNIT_RESTARTED
    assert systemd.active and ["podman", "pull"] not in systemd.calls


def test_swap_writes_the_unit_files_again_on_a_machine_that_only_got_the_state_folder(tmp_path, settings, deployment):
    systemd, release = Systemd(local=True), "rel:" + "b" * 64
    deployment = deployment.model_copy(update={"job_timer_dir": str(tmp_path / "units")})
    runtime = box(tmp_path, settings, deployment, systemd)
    swap.atomic_json(tmp_path / "pointer.json", {"current": release, "previous": None, "pending": False, "rejected": []})
    staged = swap.release_dir(tmp_path, release)
    (staged / "jobs").mkdir(parents=True)
    (staged / Path(deployment.quadlet_path).name).write_text("[Container]\n")
    (staged / "jobs" / "agent-job-assistant@daily.timer").write_text("[Timer]\n")
    Path(deployment.quadlet_path).unlink(missing_ok=True)
    assert runtime.ensure_running(PIN) == swap.LIVE_UNIT_RESTORED
    assert Path(deployment.quadlet_path).read_text() == "[Container]\n" and systemd.active
    assert (tmp_path / "units" / "agent-job-assistant@daily.timer").is_file() and ["systemctl", "enable"] in systemd.calls
    (staged / Path(deployment.quadlet_path).name).unlink()
    Path(deployment.quadlet_path).unlink()
    systemd.active = False
    with pytest.raises(swap.Refused, match=f"^{swap.LIVE_UNIT_NOT_RUNNING}$"):
        runtime.ensure_running(PIN)


def test_swap_restores_a_pruned_live_image_verified_before_starting(tmp_path, settings, deployment):
    systemd = Systemd()
    assert box(tmp_path, settings, deployment, systemd).ensure_running(PIN) == swap.LIVE_UNIT_RESTARTED
    order = [call[1] for call in systemd.calls]
    assert order.index("verify-attestation") < order.index("pull") < order.index("start")


def test_swap_waits_out_a_start_that_restores_a_pruned_image(tmp_path, settings, deployment):
    systemd = Systemd(local=True)
    box(tmp_path, settings, deployment, systemd).ensure_running(PIN)
    # A shorter wait would report `down` while the image hook is still pulling.
    assert systemd.start_timeout > live.START_TIMEOUT_S


def test_swap_reports_live_unit_not_running_when_start_fails(tmp_path, settings, deployment):
    with pytest.raises(swap.Refused, match=f"^{swap.LIVE_UNIT_NOT_RUNNING}$"):
        box(tmp_path, settings, deployment, Systemd(local=True, start_exit=1)).ensure_running(PIN)


def test_swap_reports_the_image_code_when_a_pruned_image_fails_verification(tmp_path, settings, deployment):
    systemd = Systemd(verify_exit=1)
    with pytest.raises(swap.Refused, match=f"^{image.SIGNATURE_UNVERIFIED}$"):
        box(tmp_path, settings, deployment, systemd).ensure_running(PIN)
    assert ["systemctl", "start"] not in systemd.calls


def test_swap_down_publishes_an_error_envelope(tmp_path, settings, deployment):
    store = ObjectStore()
    result = {"outcome": "down", "reason": swap.LIVE_UNIT_NOT_RUNNING}
    promote.publish_result(tmp_path, {"verdict": "pass"}, result, store, 10, settings=settings,
                           deployment=deployment, agent=AGENT, queue_metrics=lambda _: None)
    envelope = json.loads(store.objects[settings.bucket, "checks/agent-swap-assistant/latest.json"])
    assert envelope["status"] == "error"


def test_ramfs_is_required_before_resolving_any_secret(tmp_path):
    destination = tmp_path / "secret"
    mounts = tmp_path / "mounts"
    mounts.write_text(f"tmpfs {destination} tmpfs rw 0 0\n")
    resolved = []
    with pytest.raises(secret_files.Refused, match="not its own ramfs"):
        secret_files.write(destination, {"TOKEN": "mock"}, resolved.append,
                           mounts=str(mounts), mount=lambda _: None)
    assert resolved == [] and list(destination.iterdir()) == []


def test_promotion_publication_retries_same_id_after_metrics_failure(tmp_path, settings, deployment):
    store = ObjectStore()
    gate = {"verdict": "pass", "image_digest": DIGEST, "cases": [{"passed": True}]}
    result = {"outcome": "kept", "reason": "health watch passed", "image_digest": DIGEST}
    options = dict(settings=settings, deployment=deployment, agent=AGENT)
    failed = promote.publish_result(tmp_path, gate, result, store, 10, **options,
                                    queue_metrics=lambda _: "unavailable")
    [path] = (tmp_path / promote.PENDING_DIR).glob("*.json")
    pending = json.loads(path.read_text())
    retried = promote.publish_result(tmp_path, pending, result, store, 20, **options,
                                     queue_metrics=lambda _: None)
    assert failed["run_id"] == retried["run_id"] and failed["ran_at"] == retried["ran_at"]
    assert not list((tmp_path / promote.PENDING_DIR).glob("*.json"))
    envelope = json.loads(store.objects[settings.bucket, "checks/agent-swap-assistant/latest.json"])
    assert envelope["status"] == "ok" and envelope["check_id"] == "agent-swap-assistant"


def test_hold_checks_both_fetched_ref_and_qualified_candidate(candidate, settings):
    repo, sha = candidate
    hold = repo / "images/assistant/hold.json"
    path = hold.relative_to(repo).as_posix()
    assert not live.committed_hold(repo, sha, ref=settings.ref, path=path)
    hold.touch()
    git(repo, "add", ".")
    git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "hold")
    held = git(repo, "rev-parse", "HEAD")
    assert live.committed_hold(repo, held, ref=settings.ref, path=path)
    git(repo, "update-ref", settings.ref, held)
    assert live.committed_hold(repo, sha, ref=settings.ref, path=path)


def test_transport_errors_are_unknown_and_freshness_is_configured(tmp_path, deployment):
    cases = [{"passed": False, "error": "router_request_failed"}]
    assert slot.verdict_of(cases)[0] == "unknown"
    health = tmp_path / "health.json"
    health.write_text(json.dumps({"updated": 60, "connected": True,
                                  "inference_available": True, "jobs": {"failed": 0}}))
    assert live.process_health(health, since=10, now=100, failed_before=0,
                               freshness=deployment.health_fresh_seconds) is None
    assert live.process_health(health, since=10, now=100, failed_before=0,
                               freshness=20) == "no fresh health from candidate"


def test_metrics_outbox_retains_failed_writes_and_retries_in_the_same_window(tmp_path, capsys):
    from krepis.agent_slot import metrics

    record = {"run_id": "assistant/sample", "verdict": "pass"}
    window = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def window_at(now):
        return window

    assert metrics.queue_metrics(record, tmp_path) is None
    with pytest.raises(RuntimeError, match="metrics flush failed"):
        metrics.flush_metrics(tmp_path, window_at=window_at, store_row=lambda _: "unavailable")
    assert len(list(tmp_path.glob("*.json"))) == 1
    rows = []
    metrics.flush_metrics(tmp_path, window_at=window_at, store_row=rows.append)
    metrics.flush_metrics(tmp_path, window_at=window_at, store_row=rows.append)
    assert rows == [record] and not list(tmp_path.glob("*.json"))
    # One line per window, and none for the failed try, so the log proves that a login can write.
    assert [json.loads(line) for line in capsys.readouterr().out.splitlines()] == [
        {"event": "agent_slot_metrics", "status": "stored", "rows": 1}]


def test_live_prepares_digest_and_rolls_back_to_the_saved_service(candidate, tmp_path, settings, deployment, monkeypatch):
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace

    repo, sha = candidate
    paths = (Path(deployment.generator), Path(deployment.bundle_unit))
    paths[0].touch()
    paths[1].write_text("[Service]\nExecStart=/usr/bin/python3\n")
    with closing(sqlite3.connect(deployment.state)) as db:
        db.execute("create table jobs (run text)")
        db.commit()
    deployment = deployment.model_copy(update={"state_tables": ("jobs",)})
    monkeypatch.setattr(live.pwd, "getpwnam", lambda _: SimpleNamespace(pw_uid=40, pw_gid=41))
    calls = []

    def run(argv, *, timeout):
        calls.append(argv)
        if "inspect" in argv:
            return subprocess.CompletedProcess(argv, 0, DIGEST, "")
        if "is-failed" in argv:
            return subprocess.CompletedProcess(argv, 1, "", "")
        if "show" in argv:
            if argv[-1] == "--property=MemoryMax,TasksMax":
                output = "MemoryMax=268435456\nTasksMax=40"
            else:
                output = "ActiveState=inactive\nSubState=dead\nResult=success\nNRestarts=0"
            return subprocess.CompletedProcess(argv, 0, output, "")
        return subprocess.CompletedProcess(argv, 0, "", "")

    root = Path(deployment.root)
    root.mkdir()
    runtime = live.BoxRuntime(root, repo, agent=AGENT, settings=settings,
                              deployment=deployment, run=run)
    staged = context.stage(repo, sha, AGENT, tmp_path / "reference", settings.layout, role=ROLE, digest=DIGEST)
    record = {"ops_sha": sha, "image": PIN.reference, "image_digest": DIGEST,
              "inputs_sha256": staged["agent_inputs_sha256"]}
    runtime.prepare(record, RELEASE)
    key = "rel:" + staged["agent_inputs_sha256"]
    release = root / key.replace(":", "-")
    assert (release / "before.db").is_file() and (root / "bundle-unit.service").is_file()
    # The mapped container user reads the role through a read-only bind mount.
    role = release / "role"
    assert (role / "CONTEXT.md").read_bytes() == ROLE and not (release / "ctx").exists()
    assert role.stat().st_mode & 0o777 == 0o755 and (role / "CONTEXT.md").stat().st_mode & 0o777 == 0o644
    unit = (release / Path(deployment.quadlet_path).name).read_text()
    assert f"Image={PIN.reference}\n" in unit and f"Volume={role}:{slot.ROLE_DIR}:ro\n" in unit
    spec = json.loads((release / "image.json").read_text())
    assert spec["pin"] == PIN.model_dump()
    assert spec["account"] == {"name": deployment.account, "uid": 40, "gid": 41}
    assert runtime.health(0) == "candidate unit is not running"
    runtime.activate(key)
    assert Path(deployment.quadlet_path).is_file() and not paths[1].exists()
    runtime.activate(None)
    assert paths[1].read_text().startswith("[Service]") and not Path(deployment.quadlet_path).exists()
    assert sum("start" in argv for argv in calls) == 2
    # A release with no unit file is refused before the running unit is stopped.
    stops = sum("stop" in argv for argv in calls)
    with pytest.raises(swap.UnitMissing):
        runtime.activate("rel:" + "0" * 64)
    assert sum("stop" in argv for argv in calls) == stops and paths[1].read_text().startswith("[Service]")


def test_a_first_install_takes_its_limits_from_config_and_a_failed_one_is_taken_off_not_kept(
        candidate, tmp_path, settings, deployment, monkeypatch):
    """An agent with no unit, no pointer and no database: nothing to preserve or back up, the limits come from
    `live.limits`, and going back takes the agent off again rather than keeping a failed candidate running."""
    from types import SimpleNamespace

    from krepis.agent_slot.settings import UnitLimits

    repo, sha = candidate
    Path(deployment.generator).touch()
    monkeypatch.setattr(live.pwd, "getpwnam", lambda _: SimpleNamespace(pw_uid=40, pw_gid=41))
    calls = []

    def run(argv, *, timeout):
        calls.append(argv)
        if "inspect" in argv:
            return subprocess.CompletedProcess(argv, 0, DIGEST, "")
        # systemctl(1) exits 5 for a unit that is not loaded, as a first install's is not.
        return subprocess.CompletedProcess(argv, 5 if "stop" in argv or "is-failed" in argv else 0, "", "")

    root = Path(deployment.root)
    root.mkdir()
    runtime = live.BoxRuntime(root, repo, agent=AGENT, settings=settings, deployment=deployment, run=run)
    staged = context.stage(repo, sha, AGENT, tmp_path / "reference", settings.layout, role=ROLE, digest=DIGEST)
    record = {"ops_sha": sha, "image": PIN.reference, "image_digest": DIGEST,
              "inputs_sha256": staged["agent_inputs_sha256"]}
    assert runtime.first_install()
    with pytest.raises(swap.Refused, match="live.limits"):
        runtime.prepare(record, RELEASE)
    runtime.deployment = deployment.model_copy(update={"limits": UnitLimits(memory_max=1 << 30, tasks_max=64)})
    runtime.prepare(record, RELEASE)
    key = "rel:" + staged["agent_inputs_sha256"]
    release = root / key.replace(":", "-")
    unit = (release / Path(deployment.quadlet_path).name).read_text()
    assert "MemoryMax=1073741824\n" in unit and "TasksMax=64\n" in unit
    assert not (release / "before.db").exists() and not (root / "bundle-unit.service").exists()
    assert not any("show" in argv for argv in calls)
    runtime.activate(key)
    assert Path(deployment.quadlet_path).is_file()
    runtime.activate(None)
    assert not Path(deployment.quadlet_path).exists() and not Path(deployment.bundle_unit).exists()
    assert calls[-3:] == [["systemctl", "stop", deployment.unit], ["systemctl", "daemon-reload"],
                          ["systemctl", "reset-failed", deployment.unit]]
    # Once a unit exists the agent is no longer new, and a missing state folder refuses a first install.
    Path(deployment.quadlet_path).write_text("[Container]\n")
    assert not runtime.first_install()
    Path(deployment.quadlet_path).unlink()
    runtime.deployment = deployment.model_copy(update={"state": str(tmp_path / "missing" / "state.db")})
    with pytest.raises(swap.Refused, match="state folder"):
        runtime.first_install()


def test_live_never_activates_an_unqualified_context(candidate, tmp_path, settings, deployment, monkeypatch):
    repo, sha = candidate
    Path(deployment.generator).touch()
    monkeypatch.setattr(live, "ensure_image", lambda *args, **kwargs: None)
    Path(deployment.root).mkdir()
    runtime = live.BoxRuntime(Path(deployment.root), repo, agent=AGENT,
                              settings=settings, deployment=deployment)
    with pytest.raises(swap.Refused, match="slot inputs differ"):
        runtime.prepare({"image": PIN.reference, "image_digest": DIGEST, "ops_sha": sha,
                         "inputs_sha256": "c" * 64}, RELEASE)
    assert not Path(deployment.quadlet_path).exists()
    # A passed bench whose commit is not the release now deployed is never staged either.
    with pytest.raises(ValueError, match="source_not_released"):
        runtime.prepare({"image": PIN.reference, "image_digest": DIGEST, "ops_sha": sha,
                         "inputs_sha256": "c" * 64}, image.Release(id="0" * 40, pin=PIN, role=ROLE))
    assert not Path(deployment.quadlet_path).exists()


def test_metrics_make_schema_and_run_row_one_transaction():
    from krepis.agent_slot import metrics

    executions = []

    class Connection:
        def cursor(self):
            return self

        def execute(self, sql, params=None):
            executions.append((sql, params))

        def commit(self):
            executions.append("commit")

        def rollback(self):
            executions.append("rollback")

        def close(self):
            executions.append("close")

    row = {"run_id": "example", "agent": AGENT, "ran_at": "2026-01-01T00:00:00Z",
           "verdict": "pass", "reason": "qualified", "swap": {"outcome": "kept"}}
    assert metrics.store(row, connect=Connection) is None
    table, index, insert = [e for e in executions if metrics.SLOT_RUNS_TABLE in e[0]]
    # The schema is the database's; a login that may not create schemas still writes its rows.
    assert not any(isinstance(e, tuple) and "CREATE SCHEMA" in e[0] for e in executions)
    assert table[0].startswith(f"CREATE TABLE IF NOT EXISTS {metrics.SLOT_RUNS_TABLE} (")
    assert index[0].endswith(f"ON {metrics.SLOT_RUNS_TABLE} (agent, ran_at)")
    sql, params = insert
    assert sql.startswith(f"INSERT INTO {metrics.SLOT_RUNS_TABLE} (")
    assert "ON CONFLICT (run_id) DO NOTHING" in sql
    assert params[0] == "example" and json.loads(params[-1]) == row["swap"]
    assert executions[-2:] == ["commit", "close"]

    class Broken(Connection):
        def commit(self):
            raise RuntimeError("database offline")

    assert metrics.store(row, connect=Broken) == "RuntimeError: database offline"
    assert executions[-2:] == ["rollback", "close"]


def test_secret_files_write_and_cleanup_only_on_the_expected_mount(tmp_path):
    destination = tmp_path / "credential"
    mounts = tmp_path / "mounts"
    mounts.write_text("")

    def mount(path):
        mounts.write_text(f"ramfs {path} ramfs rw 0 0\n")

    def release(path):
        assert path == destination
        mounts.write_text("")

    secret_files.write(destination, {"TOKEN": "mock"}, lambda _: " fake value\n",
                       mounts=str(mounts), mount=mount)
    token = destination / "TOKEN"
    assert token.read_text() == "fake value" and token.stat().st_mode & 0o777 == 0o400
    assert secret_files.remove(destination, mounts=str(mounts), release=release) == []
    assert not destination.exists()


def test_a_key_of_several_lines_ends_with_a_line_break_so_openssh_can_load_it(tmp_path):
    """An OpenSSH key stored without its final line break failed every wiki sync with "error in libcrypto"."""
    destination = tmp_path / "credential"
    mounts = tmp_path / "mounts"
    mounts.write_text("")

    def mount(path):
        mounts.write_text(f"ramfs {path} ramfs rw 0 0\n")

    key = "first line of a key\nb3BlbnNzaA==\nlast line of a key"
    secret_files.write(destination, {"KEY": "key", "TOKEN": "token"},
                       {"key": key, "token": "one-line\n"}.__getitem__, mounts=str(mounts), mount=mount)
    assert (destination / "KEY").read_text() == key + "\n"
    assert (destination / "TOKEN").read_text() == "one-line"


def test_secret_files_reports_partial_cleanup_without_replacing_the_result(tmp_path):
    destination = tmp_path / "credential"
    destination.mkdir()
    mounts = tmp_path / "mounts"
    mounts.write_text(f"ramfs {destination} ramfs rw 0 0\n")
    failures = secret_files.remove(destination, mounts=str(mounts), release=lambda _: None)
    assert len(failures) == 1 and "still mounted" in failures[0]


def test_packaged_context_mounts_the_policies_file_from_the_same_commit(candidate, tmp_path, settings):
    repo, _ = candidate
    agent_yaml = repo / "images/assistant/agent.yaml"
    agent_yaml.write_text(agent_yaml.read_text().replace("image: {}\n", "image:\n  policies: policies/core.md\n"))
    (repo / "policies").mkdir()
    (repo / "policies/core.md").write_bytes(b"core v1")
    git(repo, "add", ".")
    git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "policies")
    sha = git(repo, "rev-parse", "HEAD")
    (repo / "policies/core.md").write_bytes(b"dirty checkout")
    out = tmp_path / "out"
    staged = context.stage(repo, sha, AGENT, out, settings.layout, role=ROLE, digest=DIGEST)
    assert (out / "role/pinned-policies.md").read_bytes() == b"core v1"
    # A policies change is an input change: it makes a new release.
    before = context.stage(repo, git(repo, "rev-parse", "HEAD~1"), AGENT, tmp_path / "old", settings.layout,
                           role=ROLE, digest=DIGEST)
    assert staged["agent_inputs_sha256"] != before["agent_inputs_sha256"]
    # A list stages every file, in order, as the one policies file.
    agent_yaml.write_text(agent_yaml.read_text().replace("policies: policies/core.md", "policies: [policies/core.md, policies/answers.md]"))
    (repo / "policies/core.md").write_bytes(b"core v1")
    (repo / "policies/answers.md").write_bytes(b"answers v1")
    git(repo, "add", ".")
    git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "two policies")
    context.stage(repo, git(repo, "rev-parse", "HEAD"), AGENT, tmp_path / "two", settings.layout, role=ROLE, digest=DIGEST)
    assert (tmp_path / "two/role/pinned-policies.md").read_bytes() == b"core v1\nanswers v1"
    with pytest.raises(ValueError, match="distinct paths"):
        context.policies_paths({"image": {"policies": ["a.md", "a.md"]}})


def test_the_wiki_prompt_and_scan_rules_are_staged_from_the_same_commit(candidate, tmp_path, settings):
    repo, _ = candidate
    agent_yaml = repo / "images/assistant/agent.yaml"
    agent_yaml.write_text(agent_yaml.read_text() + "live:\n  wiki: {prompt: wiki/prompt.md, scan_rules: wiki/rules.toml}\n")
    (repo / "wiki").mkdir()
    (repo / "wiki/prompt.md").write_bytes(b"merge v1")
    (repo / "wiki/rules.toml").write_bytes(b"rules v1")
    git(repo, "add", ".")
    git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "wiki")
    sha = git(repo, "rev-parse", "HEAD")
    (repo / "wiki/prompt.md").write_bytes(b"dirty checkout")
    out = tmp_path / "out"
    context.stage(repo, sha, AGENT, out, settings.layout, role=ROLE, digest=DIGEST)
    assert (out / "role/wiki-prompt.md").read_bytes() == b"merge v1"
    assert (out / "role/wiki-scan-rules.toml").read_bytes() == b"rules v1"
    agent_yaml.write_text(agent_yaml.read_text().replace("scan_rules: wiki/rules.toml", "rules: x"))
    with pytest.raises(ValueError, match="exactly prompt and scan_rules"):
        context.wiki_files(yaml.safe_load(agent_yaml.read_text()))


def test_slot_reads_only_the_products_own_checkout(settings):
    """A slot that read another repository's checkout let a stale copy of the config reach a release."""
    assert settings.repo == f"{settings.deploy_root}/source" and settings.ref == "HEAD"
    assert context.Layout(agents_dir=".").manifest("gen") == "gen/agent.yaml"
    assert context.Layout(agents_dir="images").manifest("gen") == "images/gen/agent.yaml"


def config_document(settings, deployment, *, agent=AGENT):
    fields = settings.model_dump()
    layout = fields.pop("layout")
    fields.pop("deploy_root")
    folder = fields.pop("config_folder")
    health = {
        "check_id": "sample_check",
        "label": "Sample agent health",
        "cadence_minutes": 8,
        "stale_after_s": 1200,
        "record_key": "sample/health.json",
        "details_key": "sample",
        "metrics_outbox": "/var/lib/example/health-outbox",
        "run_id_prefix": f"{agent}-checks:",
        "run_key": f"{agent}-heartbeat",
        "run_name": f"{agent.title()} heartbeat",
        "run_source": f"{agent}-publisher",
    }
    return {
        "layout": layout,
        "slot": fields,
        "live": {agent: {
            **deployment.model_dump(), "health_path": "/run/example/health.json", "health_publish": health,
        }},
        "image": {"ref": PIN.ref, "digest": DIGEST, "verify": VERIFY.model_dump()},
        "deploy": {
            "product": agent,
            "user": "root",
            "group": "root",
            "home": "/srv/example/home",
            "root": "/srv/example",
            "python": "/usr/bin/python3",
            "release": {"version": "1.2.3", "lock_sha256": "a" * 64},
            "source": {"repository": "example/host-config", "config": f"{folder}/agent.yaml"},
            "metric": {"namespace": "Example/Infra", "region": "test-region"},
            "lock_path": "agent/host.lock",
            "render": ["{release}/venv/bin/python", "-I", "-m", "krepis.agent_slot", "deploy",
                       "--config", "{release}/config/agent.yaml", "--render", "{units}"],
            "enable": [f"{agent}-deploy.timer"],
        },
        "systemd": {
            "path": ["/usr/bin", "/bin"],
            "failure_registry": "/srv/example/registry",
            "guard_allow_tcp_ports": [8080],
            "timer_offset_minutes": 2,
            "slot_dead_man_minutes": 60,
            "slot_memory": {"high": "768M", "max": "1G"},
            "swap_memory": {"high": "768M", "max": "1G"},
            "health_memory": {"high": "96M", "max": "128M"},
            "deploy_memory": {"high": "384M", "max": "512M"},
        },
    }


def test_host_cli_prints_the_renderers_fixed_refusal_and_no_config_value(
        tmp_path, settings, deployment, capsys):
    pytest.importorskip("nousergon_lib.host_deploy")
    from krepis.agent_slot.__main__ import main

    document = config_document(settings, deployment)
    distinctive = "private-state-directory-81"
    document["slot"]["state_root"] = f"/srv/{distinctive}"
    document["live"][AGENT]["root"] = "/var/lib/example-agent/assistant"
    config = tmp_path / "agent.yaml"
    config.write_text(json.dumps(document))
    output = tmp_path / "units"

    with pytest.raises(SystemExit) as error:
        main(["deploy", "--config", str(config), "--render", str(output)])

    assert error.value.code == 2
    captured = capsys.readouterr()
    assert "the units could not be rendered: systemd state directories must be below /var/lib" in captured.err
    assert distinctive not in captured.out + captured.err
    assert not output.exists()


def slot_passed(tmp_path, settings, deployment, monkeypatch, capsys):
    """Run the slot CLI to a stored pass and point the live pointer at it; the swap CLI's args."""
    document = config_document(settings, deployment)
    document["deploy"]["root"] = settings.deploy_root
    folder = tmp_path / "releases" / RELEASE.id / "config"
    folder.mkdir(parents=True)
    (folder / AGENT).mkdir()
    (folder / AGENT / image.ROLE_BRIEF).write_bytes(ROLE)
    (folder / "config.yaml").write_text(json.dumps(document))
    Path(settings.deploy_root).mkdir(exist_ok=True)
    args = ["--config", str(folder / "config.yaml"), "--agent", AGENT]
    cgroup = tmp_path / "cgroup"
    cgroup.write_text("0::/test.service\n")
    monkeypatch.setattr(slot, "PROC_CGROUP", cgroup)
    monkeypatch.setattr(slot, "enter_leaf", lambda path: path + "/containers")
    monkeypatch.setattr(slot, "execute", lambda **kwargs: {
        "verdict": "pass", "reason": "qualified", "image_digest": DIGEST, "signature": "verified",
        "image": kwargs["release"].pin.reference,
        "cases": [{"case": "hello", "audience": "dm", "passed": True}],
    })
    store = ObjectStore()
    monkeypatch.setattr(slot, "s3_client", lambda region: store)
    assert slot.main(["run", *args]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "pass"
    record = json.loads(store.objects["example", "checks/agent-slot-assistant/record.json"])
    assert record["config_release"] == RELEASE.id
    root = Path(deployment.root)
    root.mkdir()
    swap.atomic_json(root / "pointer.json", {"current": "rel:" + record["inputs_sha256"], "pending": False})
    return args, root, store


def test_cli_slot_and_swap_share_config_and_keep_recovery_available(candidate, tmp_path, settings,
                                                                   deployment, monkeypatch, capsys):
    _ = candidate  # the product checkout the slot reads
    args, _root, _store = slot_passed(tmp_path, settings, deployment, monkeypatch, capsys)
    monkeypatch.setattr(live.BoxRuntime, "ensure_running", lambda self, pin: None)  # unit active, image local
    assert promote.main(["run", *args]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "unchanged"
    assert promote.main(["recover", *args]) == 0


def test_pending_publication_retry_still_repairs_a_stopped_live_unit(candidate, tmp_path, settings,
                                                                    deployment, monkeypatch, capsys):
    _ = candidate
    args, root, store = slot_passed(tmp_path, settings, deployment, monkeypatch, capsys)
    monkeypatch.setattr(promote.metrics, "queue_metrics", lambda record, outbox: "metrics outbox unavailable")
    older = promote.publish_result(root, {"verdict": "pass"}, {"outcome": "down", "reason": swap.LIVE_UNIT_NOT_RUNNING},
                                   store, 10, settings=settings, deployment=deployment, agent=AGENT,
                                   queue_metrics=lambda _: "metrics outbox unavailable")
    capsys.readouterr()
    monkeypatch.setattr(live.BoxRuntime, "ensure_running", lambda self, pin: swap.LIVE_UNIT_RESTARTED)
    assert promote.main(["run", *args]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line["outcome"] for line in lines] == ["down", "repaired"]  # retried, then repaired
    # The older run is still pending its metrics, beside the newer one; neither replaced the other.
    pending = {json.loads(path.read_text())["run_id"] for path in (root / promote.PENDING_DIR).glob("*.json")}
    assert older["run_id"] in pending and len(pending) == 2
    envelope = json.loads(store.objects[settings.bucket, "checks/agent-swap-assistant/latest.json"])
    assert "live_unit_restarted" in envelope["summary"]


def test_metrics_failure_keeps_the_error_status_of_a_down_unit(tmp_path, settings, deployment):
    store = ObjectStore()
    promote.publish_result(tmp_path, {"verdict": "pass"}, {"outcome": "down", "reason": swap.LIVE_UNIT_NOT_RUNNING},
                           store, 10, settings=settings, deployment=deployment, agent=AGENT,
                           queue_metrics=lambda _: "metrics outbox unavailable")
    envelope = json.loads(store.objects[settings.bucket, "checks/agent-swap-assistant/latest.json"])
    assert envelope["status"] == "error"


def test_older_publication_retry_never_replaces_a_newer_error_or_stops_the_repair(
        candidate, tmp_path, settings, deployment, monkeypatch, capsys):
    _ = candidate
    args, root, store = slot_passed(tmp_path, settings, deployment, monkeypatch, capsys)
    failing_metrics = lambda _: "metrics outbox unavailable"  # noqa: E731
    promote.publish_result(root, {"verdict": "pass"}, {"outcome": "unchanged", "reason": "older"}, store, 10,
                           settings=settings, deployment=deployment, agent=AGENT, queue_metrics=failing_metrics)
    promote.publish_result(root, {"verdict": "pass"}, {"outcome": "down", "reason": swap.LIVE_UNIT_NOT_RUNNING},
                           store, 20, settings=settings, deployment=deployment, agent=AGENT,
                           queue_metrics=failing_metrics)
    capsys.readouterr()
    put = store.put_object
    older_runs = {path.stem for path in (root / promote.PENDING_DIR).glob("*.json")}

    def history_fails(**kwargs: object) -> object:  # the older runs' history writes keep failing
        if any(f"/runs/{stamp}" in str(kwargs["Key"]) for stamp in older_runs):
            raise OSError("history write failed")
        return put(**kwargs)

    monkeypatch.setattr(store, "put_object", history_fails)
    monkeypatch.setattr(promote.metrics, "queue_metrics", lambda record, outbox: "metrics outbox unavailable")
    repaired: list[object] = []
    monkeypatch.setattr(live.BoxRuntime, "ensure_running", lambda self, pin: repaired.append(pin))
    monkeypatch.setattr(promote.slot, "s3_client", lambda region: store)
    assert promote.main(["run", *args]) == 0
    assert repaired  # the live unit was still checked
    out = capsys.readouterr().out
    assert "publication_retry_failed" in out
    envelope = json.loads(store.objects[settings.bucket, "checks/agent-swap-assistant/latest.json"])
    assert "older" not in envelope["summary"]


def _lag_tick(root, store, settings, deployment, gate, result, now, pages, clears, clear=None):
    lag = promote.release_lag(root, gate, result, now)
    promote.publish_result(root, gate, result, store, now, lag=lag, settings=settings, deployment=deployment,
                           agent=AGENT, queue_metrics=lambda _: None)
    promote.alert_lag(AGENT, root, lag, page=lambda *a: pages.append(a),
                      clear=clear or (lambda *a: clears.append(a)))
    return json.loads(store.objects[settings.bucket, "checks/agent-swap-assistant/latest.json"])


REFUSED = {"outcome": "refused", "reason": "a stored slot pass is required"}
BENCH_FAIL = {"verdict": "fail", "reason": "8/10 passed; failed: dm:rules prose", "inputs_sha256": "c" * 64}


def test_refused_merged_release_pages_once_with_its_reason_after_30_minutes(tmp_path, settings, deployment):
    """A merged release that the deploy refuses must not stay silent (Gen, 2026-12-23: two
    releases refused on a failed bench case, seen only in the journal for over an hour)."""
    swap.atomic_json(tmp_path / "pointer.json", {"current": "rel:" + "a" * 64, "pending": False})
    pages, clears, store = [], [], ObjectStore()
    tick = partial(_lag_tick, tmp_path, store, settings, deployment, BENCH_FAIL, pages=pages, clears=clears)
    assert tick(REFUSED, 1000)["status"] == "attention" and pages == []
    envelope = tick(REFUSED, 1000 + promote.LAG_S)
    assert envelope["status"] == "error" and envelope["summary"].startswith("newest release not live for 30 min")
    [(message, source, key)] = pages
    assert "dm:rules prose" in message and "a stored slot pass is required" in message and "c" * 12 in message
    assert source == "agent-swap-assistant"
    tick(REFUSED, 1000 + 2 * promote.LAG_S)
    assert len(pages) == 1  # one page per lag, not per run
    swap.atomic_json(tmp_path / "pointer.json", {"current": "rel:" + "c" * 64, "pending": False})
    assert tick({"outcome": "unchanged", "reason": "live"}, 1000 + 3 * promote.LAG_S)["status"] == "ok"
    assert [c[2] for c in clears] == [key] and not (tmp_path / promote.LAG_STATE).exists()


def test_held_release_behind_main_never_pages(tmp_path):
    swap.atomic_json(tmp_path / "pointer.json", {"current": "rel:" + "a" * 64, "pending": False})
    gate = {"verdict": "pass", "inputs_sha256": "c" * 64}
    held = {"outcome": "held", "reason": "hold.json is present"}
    assert promote.release_lag(tmp_path, gate, held, 0) is None
    assert promote.release_lag(tmp_path, gate, held, promote.LAG_S * 4) is None


def test_slot_record_naming_no_release_keeps_the_lag_ageing_instead_of_clearing_it(tmp_path, settings,
                                                                                   deployment):
    """Missing data is unknown, never recovered: an unknown verdict before inputs exist (main
    unreadable, pin refused) must not delete the lag or clear its page."""
    swap.atomic_json(tmp_path / "pointer.json", {"current": "rel:" + "a" * 64, "pending": False})
    pages, clears, store = [], [], ObjectStore()
    tick = partial(_lag_tick, tmp_path, store, settings, deployment, pages=pages, clears=clears)
    tick(BENCH_FAIL, REFUSED, 1000)
    unknown = {"verdict": "unknown", "reason": "image_unpinned"}
    lag = tick(unknown, {"outcome": "refused", "reason": "a stored slot pass is required"}, 1000 + promote.LAG_S)
    assert lag["status"] == "error" and len(pages) == 1 and "c" * 12 in pages[0][0]
    tick(unknown, REFUSED, 1000 + 2 * promote.LAG_S)
    assert clears == [] and json.loads((tmp_path / promote.LAG_STATE).read_text())["since"] == 1000


def test_successive_refused_releases_carry_behind_since_and_page_naming_the_newest(tmp_path, settings,
                                                                                    deployment):
    """Refused merges under 30 min apart must still page, and a newer release that is also not
    live must not clear the open page."""
    swap.atomic_json(tmp_path / "pointer.json", {"current": "rel:" + "a" * 64, "pending": False})
    pages, clears, store = [], [], ObjectStore()
    tick = partial(_lag_tick, tmp_path, store, settings, deployment, pages=pages, clears=clears)
    for step, digit in enumerate("cde"):
        tick({**BENCH_FAIL, "inputs_sha256": digit * 64}, REFUSED, 1000 + step * promote.LAG_S / 2)
    assert len(pages) == 1 and "e" * 12 in pages[0][0] and clears == []
    tick({**BENCH_FAIL, "inputs_sha256": "f" * 64}, REFUSED, 1000 + 2 * promote.LAG_S)
    assert len(pages) == 1 and clears == []


def test_failed_clear_is_kept_and_retried_until_delivered(tmp_path, settings, deployment):
    swap.atomic_json(tmp_path / "pointer.json", {"current": "rel:" + "a" * 64, "pending": False})
    pages, clears, store = [], [], ObjectStore()
    tick = partial(_lag_tick, tmp_path, store, settings, deployment, BENCH_FAIL, pages=pages, clears=clears)
    tick(REFUSED, 1000)
    tick(REFUSED, 1000 + promote.LAG_S)
    swap.atomic_json(tmp_path / "pointer.json", {"current": "rel:" + "c" * 64, "pending": False})

    def broken(*_):
        raise RuntimeError("transport down")

    tick({"outcome": "unchanged", "reason": "live"}, 1000 + 2 * promote.LAG_S, clear=broken)
    assert clears == [] and (tmp_path / promote.CLEAR_PENDING).exists()
    tick({"outcome": "unchanged", "reason": "live"}, 1000 + 3 * promote.LAG_S)
    assert [c[2] for c in clears] == [pages[0][2]] and not (tmp_path / promote.CLEAR_PENDING).exists()


def test_cli_swap_pages_a_release_refused_past_30_minutes(candidate, tmp_path, settings, deployment,
                                                           monkeypatch, capsys):
    """The page must come from the swap unit's own run (promote.main), not only from its helpers."""
    _ = candidate
    args, root, store = slot_passed(tmp_path, settings, deployment, monkeypatch, capsys)
    record = json.loads(store.objects["example", "checks/agent-slot-assistant/record.json"])
    store.objects["example", "checks/agent-slot-assistant/record.json"] = json.dumps(
        {**record, **BENCH_FAIL}).encode()
    swap.atomic_json(root / promote.LAG_STATE, {"since": 0.0, "key": "not-live:0", "paged": False})
    pages = []
    assert promote.main(["run", *args], page=lambda *a: pages.append(a), clear=lambda *a: None) == 0
    [(message, source, _key)] = pages
    assert "a stored slot pass is required" in message and "dm:rules prose" in message
    envelope = json.loads(store.objects[settings.bucket, "checks/agent-swap-assistant/latest.json"])
    assert envelope["status"] == "error"


def test_unreadable_pointer_is_refused_and_pages_instead_of_crashing_the_swap(candidate, tmp_path, settings,
                                                                               deployment, monkeypatch, capsys):
    _ = candidate
    args, root, store = slot_passed(tmp_path, settings, deployment, monkeypatch, capsys)
    (root / "pointer.json").write_text("{not json")
    swap.atomic_json(root / promote.LAG_STATE, {"since": 0.0, "key": "not-live:0", "paged": False})
    pages = []
    assert promote.main(["run", *args], page=lambda *a: pages.append(a), clear=lambda *a: None) == 0
    [(message, _source, _key)] = pages
    assert "unreadable pointer" in message


@pytest.mark.parametrize(("reply", "code"), [
    ("Status: the queue is clear.", reply_check.PROSE_LABEL_LINE),
    ('It says "' + "a" * 61 + '" in full.', reply_check.PROSE_LONG_QUOTE),
    ("one two three four five six seven eight nine ten eleven twelve", reply_check.PROSE_RECITED_RUN),
])
def test_prose_failure_names_which_rule_tripped(reply, code):
    """A bench failure read only as `prose` could not say which of three rules broke (Gen, 2026-12-23)."""
    prompts = (reply_check.Prompt("rules", "Hello", "talk"),)
    brief = "zero one two three four five six seven eight nine ten eleven twelve thirteen"
    scored = reply_check.score("Hello", reply, 4, brief=brief, prompts=prompts)
    assert scored["style"] == ["prose"] and scored["reasons"] == [code]


def test_a_wording_miss_logs_its_rule_but_never_the_reply(capsys):
    """A passing case with a wording miss is traced by its rule code; its reply stays out of the journal."""
    prompts = (reply_check.Prompt("rules", "Hello", "talk"),)
    events = [{"event_id": "slot-abc-dm-rules", "kind": "dm", "text": "Hello"}]
    reply = "Status: " + "x" * 400
    results = [{"event_id": "slot-abc-dm-rules", "status": "delivered", "reply": reply, "seconds": 3}]
    [case] = slot.grade(events, results, brief="", score=partial(reply_check.score, prompts=prompts))
    assert case["reasons"] == [reply_check.PROSE_LABEL_LINE] and "excerpt" not in case
    line = json.loads(capsys.readouterr().out)
    assert line["event"] == "agent_slot_case_style" and line["style"] == ["prose"] and case["passed"]
    assert line["excerpt"] is None
    assert line["reasons"] == [reply_check.PROSE_LABEL_LINE]


def test_missing_slot_record_ages_the_lag_and_pages_instead_of_crashing_the_swap(candidate, tmp_path, settings,
                                                                                  deployment, monkeypatch, capsys):
    """The real S3 client raises ClientError(NoSuchKey) for a missing slot record; outside the
    handler it ended every run before the lag aged, the status was published or anyone was paged."""
    from botocore.exceptions import ClientError

    _ = candidate
    args, root, store = slot_passed(tmp_path, settings, deployment, monkeypatch, capsys)
    real_get = store.get_object

    def get_object(*, Bucket, Key):
        if Key.endswith("agent-slot-assistant/record.json"):
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "The specified key does not exist."}},
                              "GetObject")
        return real_get(Bucket=Bucket, Key=Key)

    monkeypatch.setattr(store, "get_object", get_object)
    swap.atomic_json(root / promote.LAG_STATE, {"since": 0.0, "key": "not-live:0", "paged": False})
    swap.atomic_json(root / promote.CLEAR_PENDING, {"keys": ["not-live:-1"]})
    pages, clears = [], []
    assert promote.main(["run", *args], page=lambda *a: pages.append(a), clear=lambda *a: clears.append(a)) == 0
    [(message, _source, _key)] = pages
    assert "slot_record_unreadable: NoSuchKey" in message and "does not exist" not in message
    assert [c[2] for c in clears] == ["agent-swap-assistant:not-live:-1"]
    envelope = json.loads(store.objects[settings.bucket, "checks/agent-swap-assistant/latest.json"])
    assert envelope["status"] == "error" and "slot_record_unreadable: NoSuchKey" in envelope["summary"]
    assert json.loads((root / promote.LAG_STATE).read_text())["since"] == 0.0


def test_proc_unmask_reaches_the_bench_and_the_live_unit_and_admits_only_podmans_proc_masks(candidate, tmp_path,
                                                                                         settings, deployment):
    """A nested sandbox mounts a fresh procfs, which the kernel refuses while Podman covers any /proc path.
    The manifest names which masks to lift; the bench and the live unit both get exactly those, and a path
    outside Podman's default /proc masks (such as /sys, or ALL) is refused."""
    repo, _ = candidate
    agent_yaml = repo / "images/assistant/agent.yaml"
    base = agent_yaml.read_text()
    agent_yaml.write_text(base.replace("slot:\n", "slot:\n  proc_unmask: [/proc/acpi, /proc/sys]\n"))
    git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qam", "unmask")
    manifest = slot.slot_manifest(repo, git(repo, "rev-parse", "HEAD"), AGENT, settings.layout)
    assert manifest.proc_unmask == ("/proc/acpi", "/proc/sys")
    bench = slot.run_argv(PIN.reference, manifest, tmp_path, agent=AGENT, cgroup="/test", settings=settings)
    assert "--security-opt=unmask=/proc/acpi:/proc/sys" in bench
    unit = live.quadlet(PIN.reference, uid=34, gid=51, memory_max=1, tasks_max=1, config=tmp_path / "config.json",
                        role=tmp_path / "role", deployment=deployment, umount=settings.umount,
                        image_spec=tmp_path / "image.json", proc_unmask=manifest.proc_unmask)
    assert "\nUnmask=/proc/acpi:/proc/sys\n" in unit
    # Without the key, both keep every default mask.
    plain = slot.Slot(env={})
    assert not any(arg.startswith("--security-opt=unmask") for arg in slot.run_argv(PIN.reference, plain, tmp_path, agent=AGENT,
                                                            cgroup="/test", settings=settings))
    assert "Unmask=" not in live.quadlet(PIN.reference, uid=34, gid=51, memory_max=1, tasks_max=1,
                                         config=tmp_path / "config.json", role=tmp_path / "role",
                                         deployment=deployment, umount=settings.umount, image_spec=tmp_path / "i.json")
    for bad in ("[/sys/firmware]", "[ALL]", "[/proc/acpi, /proc/acpi]", "/proc/acpi", "[/proc/self]", "[[/proc/acpi]]"):
        agent_yaml.write_text(base.replace("slot:\n", f"slot:\n  proc_unmask: {bad}\n"))
        git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qam", bad)
        with pytest.raises(ValueError, match="proc_unmask"):
            slot.slot_manifest(repo, git(repo, "rev-parse", "HEAD"), AGENT, settings.layout)


def test_an_unknown_verdict_runs_again_after_retry_s_while_pass_and_fail_stand():
    """Only a pass or a fail is reused for the same inputs and runner. An unknown (a router refusal,
    a harness fault) is carried for RETRY_S from when it was reached, then the slot benches again."""
    last = {"inputs_sha256": "i", "runner_version": "r", "at": 1000.0}
    for verdict in ("pass", "fail"):
        assert slot.reusable({**last, "verdict": verdict}, "i", 1000.0 + 10 * slot.RETRY_S, runner_version="r")
    unknown = {**last, "verdict": "unknown"}
    assert slot.reusable(unknown, "i", 1000.0 + slot.RETRY_S - 1, runner_version="r")
    assert not slot.reusable(unknown, "i", 1000.0 + slot.RETRY_S, runner_version="r")
    # New inputs or a new runner always bench again.
    assert not slot.reusable({**last, "verdict": "pass"}, "j", 1000.0, runner_version="r")
    assert not slot.reusable({**last, "verdict": "pass"}, "i", 1000.0, runner_version="s")


#: `systemd-analyze calendar --iterations=8 'Mon..Fri 13:00 UTC'` under TZ=UTC, as systemd 255 prints it.
ANALYZED = ("  Original form: Mon..Fri 13:00 UTC\nNormalized form: Mon..Fri *-*-* 13:00:00 UTC\n"
            "    Next elapse: Thu 2026-12-24 13:00:00 UTC\n       From now: 11h left\n"
            + "".join(f"   Iteration #{n}: Mon 2027-01-{n:02d} 13:00:00 UTC\n       From now: {n} days left\n"
                      for n in range(2, 9)))
#: The same under systemd 252 (Amazon Linux 2023), which labels later starts "Iter. #N:"
#: (src/analyze/analyze-calendar.c at v252).
ANALYZED_252 = ANALYZED.replace("   Iteration #", "       Iter. #")


def test_job_calendar_reads_systemd_252_output_as_well_as_255():
    from krepis.agent_slot import job

    def command_for(analyzed, code=0):
        return lambda argv, *, timeout: subprocess.CompletedProcess(argv, code, analyzed, "")
    for analyzed in (ANALYZED, ANALYZED_252):
        assert job.calendar_refusal(command_for(analyzed), "Mon..Fri 13:00 UTC", daily=True) is None
        assert job.starts(command_for(analyzed), "Mon..Fri 13:00 UTC", 8)[-1].day == 8
    # Output it cannot read is named as such, never as systemd's refusal.
    unread = ANALYZED.replace("Iteration #", "Iteración #")
    assert job.calendar_refusal(command_for(unread), "x", daily=True) == "job calendar shows 1 of 8 starts"
    assert job.calendar_refusal(command_for("", 1), "9am", daily=True) == "job calendar refused by systemd (exit 1)"


def test_live_job_runs_only_its_pinned_prompt_and_its_timer_leaves_with_its_release(
        candidate, tmp_path, settings, deployment, monkeypatch):
    """A job's prompt is a release input (bench and live), its config entry points at it by hash, and
    its timer is installed with the release and removed when another release, or the bundle, runs."""
    from types import SimpleNamespace

    repo, _ = candidate
    files = {"prompts/report.md": "Write the report.",
             "images/assistant/settings.json": json.dumps({"health_path": "/run/example/health.json",
                                                           "jobs": {"report": {"channel": "C1"}}}),
             "images/assistant/agent.yaml": (
                 "name: assistant\nimage: {}\n"
                 "slot:\n  config: images/assistant/settings.json\n  prompts:\n"
                 "  - {case: hello, kind: talk, text: Hello}\n"
                 "live:\n  jobs:\n    report: {prompt: prompts/report.md, calendar: 'Mon..Fri 13:00 UTC'}\n")}
    for rel, body in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(body)
    git(repo, "add", ".")
    git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "job")
    sha = git(repo, "rev-parse", "HEAD")
    git(repo, "update-ref", settings.ref, sha)
    release = image.Release(id=git(repo, "rev-parse", f"{sha}:{settings.config_folder}"), pin=PIN, role=ROLE)
    timers = tmp_path / "systemd"
    timers.mkdir()
    (timers / "agent-job-assistant@retired.timer").write_text("[Timer]\n")
    deployment = deployment.model_copy(update={"job_timer_dir": str(timers)})
    Path(deployment.generator).touch()
    Path(deployment.bundle_unit).write_text("[Service]\nExecStart=/usr/bin/python3\n")
    monkeypatch.setattr(live.pwd, "getpwnam", lambda _: SimpleNamespace(pw_uid=40, pw_gid=41))
    monkeypatch.setattr(live, "ensure_image", lambda *args, **kwargs: None)
    monkeypatch.setattr(live, "backup_state", lambda *args: None)
    monkeypatch.setattr(live.signed, "ensure_spec", lambda *args, **kwargs: {})
    calls = []

    def run(argv, *, timeout):
        calls.append(argv)
        if "systemd-analyze" in argv:
            return subprocess.CompletedProcess(argv, 0, ANALYZED, "")
        output = "MemoryMax=268435456\nTasksMax=40" if argv[-1] == "--property=MemoryMax,TasksMax" else ""
        return subprocess.CompletedProcess(argv, 1 if "is-failed" in argv else 0, output, "")

    root = Path(deployment.root)
    root.mkdir()
    runtime = live.BoxRuntime(root, repo, agent=AGENT, settings=settings, deployment=deployment, run=run)
    staged = context.stage(repo, sha, AGENT, tmp_path / "reference", settings.layout, role=ROLE, digest=DIGEST)
    record = {"ops_sha": sha, "image": PIN.reference, "image_digest": DIGEST,
              "inputs_sha256": staged["agent_inputs_sha256"]}
    runtime.prepare(record, release)
    key = "rel:" + staged["agent_inputs_sha256"]
    folder = root / key.replace(":", "-")
    assert (folder / "role/jobs/report.md").read_text() == "Write the report."
    config = json.loads((folder / "config.json").read_text())
    assert config["jobs"] == {"report": {"channel": "C1", "prompt_path": f"{slot.ROLE_DIR}/jobs/report.md",
                                         "prompt_sha256": hashlib.sha256(b"Write the report.").hexdigest()}}
    runtime.activate(key)
    timer = timers / "agent-job-assistant@report.timer"
    assert "OnCalendar=Mon..Fri 13:00 UTC\n" in timer.read_text()
    assert not (timers / "agent-job-assistant@retired.timer").exists()
    assert ["systemctl", "disable", "--now", "agent-job-assistant@retired.timer"] in calls
    assert calls[-1] == ["systemctl", "enable", "--now", "agent-job-assistant@report.timer"]
    runtime.activate(None)
    assert not timer.exists() and calls[-1][-1] == deployment.unit
    # The bench runs bash in its own run directory: its root filesystem is read-only.
    bench = slot.slot_config({"bash": {"workdir": "/var/lib/agent/work", "timeout_s": 5}, "jobs": {"report": {}}},
                             folder / "role")
    assert bench["bash"] == {"workdir": f"{slot.SLOT_MOUNT}/work", "timeout_s": 5}
    # A config job with no pinned prompt, or a prompt with no config job, is refused.
    with pytest.raises(ValueError, match="config jobs must match"):
        slot.pin_role({"jobs": {"other": {"channel": "C1"}}}, folder / "role")
    with pytest.raises(ValueError, match="live.jobs calendar refused"):
        context.live_jobs({"live": {"jobs": {"report": {"prompt": "p.md", "calendar": "daily\nExecStart=x"}}}})


def test_job_posts_once_a_day_by_its_run_id_and_stays_fresh_until_its_next_start(tmp_path, settings, deployment):
    """No installed timer: nothing runs. A run uses the image entrypoint and the UTC date as run id; its
    envelope's cadence reaches the timer's next start; a failed exec publishes nothing."""
    from datetime import datetime, timezone

    from krepis.agent_slot import job

    now = datetime(2026, 12, 24, 13, 0, tzinfo=timezone.utc)
    published = []

    class Store:
        def put_object(self, **kwargs):
            published.append(json.loads(kwargs["Body"]))

    def build(**kwargs):
        return {"cadence_minutes": kwargs["cadence_minutes"], "status": kwargs["status"]}

    def command_for(analyzed, exit_code=0):
        calls = []

        def command(argv, *, timeout):
            calls.append(argv)
            if "systemd-analyze" in argv:
                return subprocess.CompletedProcess(argv, 0 if analyzed else 1, analyzed, "")
            if "inspect" in argv:
                return subprocess.CompletedProcess(argv, 0, '["node", "cli.js"]', "")
            return subprocess.CompletedProcess(argv, exit_code, '{"outcome": "failed", "reason": "model"}\n', "")
        return calls, command

    timers = tmp_path / "systemd"
    timers.mkdir()
    deployment = deployment.model_copy(update={"job_timer_dir": str(timers)})

    def run(command):
        return job.run(settings=settings, agent=AGENT, job="report", deployment=deployment, command=command,
                       s3=Store(), build=build, now=now)

    calls, command = command_for(ANALYZED)
    assert run(command)[1]["reason"] == "job_timer_missing" and calls == []
    (timers / job.timer_name(AGENT, "report")).write_text(job.timer(AGENT, "report", context.LiveJob("p.md", "Mon..Fri 13:00 UTC", None)))
    next_day = ANALYZED.replace("Thu 2026-12-24", "Fri 2026-12-25")
    calls, command = command_for(next_day, exit_code=3)
    status, line = run(command)
    assert (status, line["reason"], line["exit_code"], published) == (1, "job_failed", 3, [])
    assert line["agens"] == {"outcome": "failed", "reason": "model"}
    calls, command = command_for(next_day)
    status, line = run(command)
    assert status == 0 and line["run_id"] == "report-2026-12-24"
    assert calls[0][-1] == "Mon..Fri 13:00 UTC"
    assert calls[-1] == ["podman", "exec", deployment.container_name, "node", "cli.js", "job",
                         "--config", deployment.config_target, "--job", "report", "--run-id", "report-2026-12-24"]
    assert published == [{"cadence_minutes": 1440, "status": "ok"}]
    # Release staging refuses what systemd refuses, and two starts on one UTC date (one run id).
    assert job.calendar_refusal(command_for("")[1], "9am", daily=True) == "job calendar refused by systemd (exit 1)"
    twice = ANALYZED.replace("Iteration #2: Mon 2027-01-02", "Iteration #2: Thu 2026-12-24")
    assert job.calendar_refusal(command_for(twice)[1], "x", daily=True) == "job calendar starts more than once on one UTC date"
    assert job.calendar_refusal(command_for(twice)[1], "x", daily=False) is None
    # A failed or killed run pages and publishes under the same check.
    from krepis.agent_slot import failure_page
    assert failure_page.identity(settings, {}, AGENT, "job", "report")[0] == job.check_id(AGENT, "report")


def test_a_link_that_the_container_leaves_in_its_folder_is_never_followed(tmp_path):
    from krepis.agent_slot import agent_folder

    state, outside = tmp_path / "state", tmp_path / "outside"
    state.mkdir()
    outside.mkdir()
    (outside / "secret").write_text("x")
    (state / "inputs").symlink_to(outside)
    with pytest.raises(OSError):
        agent_folder.open_folder(state, "inputs", create=True)
    (state / "inputs").unlink()
    folder = agent_folder.open_folder(state, "inputs", create=True)
    (state / "inputs" / "rows.json").symlink_to(outside / "secret")
    (state / "inputs" / ".rows.json.tmp").symlink_to(outside / "secret")
    with pytest.raises(OSError):
        agent_folder.read(folder, "rows.json", 9)
    agent_folder.write(folder, "rows.json", b"{}")
    os.close(folder)
    assert (outside / "secret").read_text() == "x" and list(outside.iterdir()) == [outside / "secret"]
    assert (state / "inputs" / "rows.json").read_text() == "{}"


def test_a_job_with_rows_runs_only_for_new_ones_and_repeats_the_old_ones_once_a_day(tmp_path, settings, deployment):
    """A quiet start calls no model. Rows whose run failed are new again; rows given yesterday are new today, by the
    calendar's own time zone."""
    from datetime import datetime, timedelta, timezone

    from krepis.agent_slot import job

    timers, inputs = tmp_path / "systemd", Path(deployment.state).parent / "inputs"
    timers.mkdir()
    inputs.mkdir(parents=True)
    deployment = deployment.model_copy(update={"job_timer_dir": str(timers)})
    timer = timers / job.timer_name(AGENT, "sweep")
    timer.write_text(job.timer(AGENT, "sweep", context.LiveJob("p.md", "07/2:00 America/Los_Angeles", "stuck.json")))
    asked, statuses, code, following = [], [], 0, "2027-12-24"

    def command(argv, *, timeout):
        if "systemd-analyze" in argv:
            return subprocess.CompletedProcess(argv, 0, ANALYZED.replace("2026-12-24", following), "")
        if "inspect" in argv:
            return subprocess.CompletedProcess(argv, 0, '["agent"]', "")
        given = json.loads((inputs / "sweep.new.json").read_text())
        asked.append((argv[-1], [r["item"] for r in given["new"]], [r["item"] for r in given["known"]]))
        if code is None:
            raise subprocess.TimeoutExpired(argv, timeout)
        return subprocess.CompletedProcess(argv, code, "", "")

    class Store:
        def put_object(self, **kwargs):
            pass

    def run(now, *items, **fields):
        rows = [{"kind": "review", "item": item} for item in items]
        (inputs / "stuck.json").write_text(json.dumps({"rows": rows, **fields}))
        asked.clear()
        status, line = job.run(settings=settings, agent=AGENT, job="sweep", deployment=deployment, command=command,
                               s3=Store(), build=lambda **kwargs: statuses.append(kwargs["status"]) or {}, now=now)
        return status, line.get("reason"), [(new, known) for _, new, known in asked]

    morning = datetime(2026, 12, 24, 15, 0, tzinfo=timezone.utc)
    assert run(morning) == (0, None, [])
    assert run(morning + timedelta(hours=12), day="2026-12-24") == (0, None, [])
    for day in ("2026-12-23", 5, None):
        assert run(morning, day=day) == (1, "rows_failed", [])
    assert not (inputs / "sweep.given.json").exists()
    # A run that failed, or whose end is unknown, was not given its rows: they come again.
    code = 3
    assert run(morning, "a") == (1, "job_failed", [(["a"], [])])
    code = None
    assert run(morning, "a") == (1, "job_timeout", [(["a"], [])])
    code = 0
    assert run(morning, "a") == (0, None, [(["a"], [])])
    assert run(morning, "a") == (0, None, [])
    assert run(morning, "a", "b") == (0, None, [(["b"], ["a"])])
    # 7 PM in Los Angeles is the next day in UTC, and still the same day for the job.
    assert run(morning + timedelta(hours=12), "a", "b") == (0, None, [])
    # "a" is gone for one run and comes back the same day: it was given before.
    assert run(morning, "b", "c") == (0, None, [(["c"], ["b"])])
    assert run(morning, "a", "d") == (0, None, [(["d"], ["a"])])
    assert run(morning + timedelta(days=1), "a", "b") == (0, None, [(["a", "b"], [])])
    # A list too long for one run is not given whole again and again: each start takes the next part.
    many = [f"m{n}" for n in range(job.NEW_ROWS + 1)]
    assert run(morning + timedelta(days=2), *many) == (0, None, [(many[:-1], [])])
    assert json.loads((inputs / "sweep.new.json").read_text())["later"] == 1
    assert run(morning + timedelta(days=2), *many) == (0, None, [(many[-1:], many[:-1])])
    # Rows left when the day has no start left are never reached, so that run asks for attention; an earlier one does not.
    assert statuses[-2:] == ["attention", "ok"]
    following = "2026-12-27"
    assert run(datetime(2026, 12, 27, 9, 0, tzinfo=timezone.utc), *many)[0] == 0
    assert statuses[-1] == "ok"
    following = "2027-12-24"
    # A history that the container broke is started anew, and not a reason to stop for good.
    (inputs / "sweep.given.json").write_text("[" * 200_000)
    assert run(morning, "a") == (0, None, [(["a"], [])])
    assert run(morning, "a") == (0, None, [])
    # A record of another shape is not a quiet day, and neither is none.
    for body in ('{"rows": {}}', '{"rows": ""}', '{"rows": ["x"]}', '[]', '{"rows": [{"item": "a"}]}',
                 '{"rows": [{"kind": "review", "item": {"a": 1}}]}', None):
        (inputs / "stuck.json").unlink()
        if body is not None:
            (inputs / "stuck.json").write_text(body)
        status, line = job.run(settings=settings, agent=AGENT, job="sweep", deployment=deployment, command=command,
                               s3=Store(), build=lambda **kwargs: {}, now=morning)
        assert (status, line["reason"]) == (1, "rows_failed"), body

    def watched(rows):
        entry = {"prompt": "p.md", "calendar": "*-*-* 07,09:35 America/Los_Angeles", "rows": rows}
        return context.live_jobs({"live": {"jobs": {"sweep": entry}}})["sweep"].rows

    assert watched("review_queue.v1.json") == "review_queue.v1.json"
    for refused in ("../x.json", "x.txt", "sweep.given.json"):
        with pytest.raises(ValueError, match=r"rows must be the name of a \.json file"):
            watched(refused)


def test_rows_day_must_match_the_jobs_day(tmp_path, settings, deployment):
    """A rows file from another day fails the run before the container starts."""
    from datetime import datetime, timezone

    from krepis.agent_slot import job

    timers, inputs = tmp_path / "systemd", Path(deployment.state).parent / "inputs"
    timers.mkdir()
    inputs.mkdir(parents=True)
    deployment = deployment.model_copy(update={"job_timer_dir": str(timers)})
    timer = timers / job.timer_name(AGENT, "sweep")
    timer.write_text(job.timer(AGENT, "sweep", context.LiveJob("p.md", "07/2:00 America/Los_Angeles", "stuck.json")))
    asked = []
    summaries = []

    def command(argv, *, timeout):
        if "systemd-analyze" in argv:
            return subprocess.CompletedProcess(argv, 0, ANALYZED, "")
        if "inspect" in argv:
            return subprocess.CompletedProcess(argv, 0, '["agent"]', "")
        asked.append(argv[-1])
        return subprocess.CompletedProcess(argv, 0, "", "")

    class Store:
        def put_object(self, **kwargs):
            pass

    morning = datetime(2026, 12, 24, 15, 0, tzinfo=timezone.utc)

    def run(document):
        (inputs / "stuck.json").write_text(json.dumps(document))
        asked.clear()
        summaries.clear()
        (inputs / "sweep.given.json").unlink(missing_ok=True)
        return job.run(settings=settings, agent=AGENT, job="sweep", deployment=deployment, command=command,
                       s3=Store(), build=lambda **kwargs: summaries.append(kwargs["summary"]) or {}, now=morning)

    status, line = run({"day": "2026-12-23", "rows": []})
    assert (status, line["reason"]) == (1, "rows_failed")
    assert asked == []
    assert not (inputs / "sweep.given.json").exists()

    status, line = run({"day": "2026-12-24", "rows": []})
    assert (status, line.get("reason"), line["outcome"]) == (0, None, "ok")
    assert asked == []
    assert "nothing new" in summaries[-1]

    status, line = run({"rows": []})
    assert (status, line.get("reason"), line["outcome"]) == (0, None, "ok")
    assert "nothing new" in summaries[-1]

    status, line = run({"day": 5, "rows": []})
    assert (status, line["reason"]) == (1, "rows_failed")
    assert asked == []


def test_style_misses_rising_three_benches_in_a_row_turn_the_check_to_attention():
    """Wording no longer refuses a bench, so its drift needs its own signal."""
    base = {"agent": AGENT, "ran_at": "2026-01-01T00:00:00Z", "verdict": "pass", "reason": "12/12 passed",
            "cases": [{"audience": "dm", "case": "status", "passed": True, "failed": [], "style": ["short"]}]}
    flat = slot.envelope({**base, "style_trend": [1, 1, 2, 3]}, 30)
    rising = slot.envelope({**base, "style_trend": [0, 1, 2, 3]}, 30)
    assert flat["status"] == "ok" and rising["status"] == "attention"
    assert {"key": "style_rising", "detail": "style misses rose 3 benches in a row: 0,1,2,3"} in rising["findings"]
    assert {"key": "case:dm:status", "detail": "passed; style: short"} in rising["findings"]


def test_the_style_trend_counts_only_graded_benches_and_a_reused_verdict_leaves_it(candidate, tmp_path, settings,
                                                                                   monkeypatch):
    """A bench that graded nothing, or a verdict carried forward, must not break or extend a rising trend."""
    _ = candidate
    misses = iter([1, None, 2, 3, 4])

    def execute(**_):
        n = next(misses)
        if n is None:
            return {"verdict": "unknown", "reason": "router could not serve"}
        return {"verdict": "pass", "reason": "graded", "image": PIN.reference, "image_digest": PIN.digest,
                "cases": [{"audience": "dm", "case": "status", "passed": True, "failed": [], "style": ["short"] * n}]}

    store = ObjectStore()
    args = dict(agent=AGENT, s3=store, repo=candidate[0], state_dir=tmp_path / "trend", settings=settings,
                cgroup="/test/containers", store_fn=lambda _: None, release_fn=lambda: RELEASE, lock=held,
                run=lambda argv, *, timeout: subprocess.CompletedProcess(argv, 0, "", ""), execute_fn=execute)
    monkeypatch.setattr(slot, "reusable", lambda *a, **k: False)
    trends = [slot.slot_run(now=datetime(2026, 1, 1, 0, minute, tzinfo=timezone.utc), **args)["style_trend"]
              for minute in range(5)]
    assert trends == [[1], [1], [1, 2], [1, 2, 3], [1, 2, 3, 4]]
    envelope = json.loads(store.objects["example", "checks/agent-slot-assistant/latest.json"])
    assert envelope["status"] == "attention"
    monkeypatch.setattr(slot, "reusable", lambda *a, **k: True)
    reused = slot.slot_run(now=datetime(2026, 1, 1, 0, 9, tzinfo=timezone.utc), **args)
    assert reused["style_trend"] == [1, 2, 3, 4]
    # A reuse that writes a new record (here a new runner version) still leaves the trend as it was.
    monkeypatch.setattr(slot, "runner_version", lambda: "next")
    rewritten = slot.slot_run(now=datetime(2026, 1, 1, 0, 10, tzinfo=timezone.utc), **args)
    assert not rewritten.get("unchanged") and rewritten["style_trend"] == [1, 2, 3, 4]


@pytest.mark.parametrize(("dm", "mention", "agrees"), [
    ("88 PRs merged this week.¹", "201 PRs merged this week.¹", False),
    ("88 merged and 5 open.¹", "201 merged and 5 open.¹", False),
    ("1,204 PRs merged.¹", "1204 PRs merged, 3 of them yours.¹", True),
    ("88 PRs merged this week.¹", "88 PRs merged.²", True),
    ("88 merged since 12-21.¹", "88 merged in the last 7 days, to Dec 24 at 14:05.¹", True),
    ("88 merged in 2026.¹", "201 merged, per https://example.com/pulls?q=1.¹", False),
    # The same window written two ways is not a disagreement: every day of a range is a date.
    ("88 PRs merged Dec 21–27.¹", "88 PRs merged 21–27 Dec.¹", True),
    ("88 PRs merged from December 21st to January 3rd.¹", "88 PRs merged 21-27 December.¹", True),
    ("88 PRs merged Dec 21–27.¹", "201 PRs merged 21–27 Dec.¹", False),
    # sources_list_read_as_a_fact: "1." before a source's link once disagreed with a reply that had no list.
    ("6 files changed.¹\n\nSources:\n1. https://example.com/pull/694",
     "6 files changed, 60 lines added.¹\n\nSources: ¹ https://example.com/pull/694", True),
    ("6 files changed.¹\nSources: 1. https://example.com/pull/694", "6 files changed.¹", True),
    # Only a line that is nothing but a numbered link is left out: an answer or a date before a number is not.
    ("88. All were merged this week.¹", "201 PRs merged this week.¹", False),
    ("Dec 24 88. Dec 25 12.¹", "Dec 24 201. Dec 25 12.¹", False),
    ("6 files changed.¹\nSources:\n1. https://example.com/pull/694", "7 files changed.¹", False),
])
def test_the_two_audiences_of_a_data_question_must_state_the_same_numbers(dm, mention, agrees, capsys):
    """Asked the same count by DM and by mention, Gen once answered 88 and 201: one was a wrong fact
    that each reply's own checks passed. A pair whose numbers disagree fails both cases."""
    prompts = (reply_check.Prompt("merged", "How many PRs merged this week?", "data"),)
    events = [{"event_id": "slot-abc-dm-merged", "kind": "dm", "text": prompts[0].text},
              {"event_id": "slot-abc-ch-merged", "kind": "mention", "text": prompts[0].text}]
    results = [{"event_id": e["event_id"], "status": "delivered", "reply": r, "seconds": 3, "steps": 2}
               for e, r in zip(events, (dm, mention), strict=True)]
    cases = slot.grade(events, results, brief="", score=partial(reply_check.score, prompts=prompts),
                       compared=frozenset({"merged"}))
    assert [reply_check.PAIR_CHECK in c["failed"] for c in cases] == [not agrees] * 2
    assert all(c["passed"] for c in cases) == agrees
    if not agrees:
        lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        assert {line["excerpt"] for line in lines} == {dm, mention}
        assert slot.verdict_of(cases)[0] == "fail"


def test_only_the_lead_service_collects_failed_instances(tmp_path, settings, deployment):
    from krepis.agent_slot.deployment import Deployment
    from krepis.agent_slot.render import render

    document = config_document(settings, deployment)
    document["slot"]["state_root"] = "/var/lib/example-slot"
    document["live"][AGENT].update(root=f"/var/lib/example-agent/{AGENT}", leads={"secrets": {}})
    output = tmp_path / "units"
    render(Deployment.model_validate(document), output)

    collected = []
    for path in output.iterdir():
        section = ""
        for line in path.read_text().splitlines():
            if line.startswith("["):
                section = line
            if line.startswith("CollectMode="):
                collected.append((path.name, section, line))
    assert collected == [(f"agent-lead-{AGENT}@.service", "[Unit]", "CollectMode=inactive-or-failed")]


def test_lead_runs_in_its_own_container_and_the_live_container_never_holds_its_token(tmp_path, settings, deployment,
                                                                                    monkeypatch):
    """The routine token is mounted only into the lead's short-lived container, written just before the run and
    removed after it even when the run fails; an unknown operation never reaches podman."""
    import os
    from datetime import datetime, timezone

    from botocore.exceptions import ClientError

    from krepis.agent_slot import failure_page, lead, render, secret_files
    from krepis.agent_slot.deployment import Deployment
    from krepis.agent_slot.settings import LeadSettings
    from krepis.unit_memory import Memory

    mounts = tmp_path / "mounts"
    mounts.write_text("none / ext4 rw 0 0\n")
    credentials = tmp_path / "lead-credentials"
    monkeypatch.setattr(secret_files, "LEAD_ROOT", str(credentials))
    leads = LeadSettings(secrets={"ROUTINE_TOKEN": "/example/routine-token"})
    deployment = deployment.model_copy(update={"leads": leads})
    state_dir = str(Path(deployment.state).parent)
    host_state = tmp_path / "srv-state"
    host_state.mkdir()
    ledger = host_state / lead.FIRES
    target = tmp_path / "outside"
    target.write_text("untouched")
    (host_state / "lead-fires.json.tmp").symlink_to(target)
    binds = json.dumps([{"Destination": state_dir, "Source": str(host_state)},
                        {"Destination": deployment.config_target, "Source": "/srv/config.json"},
                        {"Destination": secret_files.MOUNT, "Source": "/srv/live-credentials"}])
    published = []
    job_rows = []
    refuse_rows = False

    class Store:
        def put_object(self, **kwargs):
            if kwargs["Key"] == settings.check_path(f"{lead.ledger_id(AGENT)}/rows.json"):
                if refuse_rows:
                    raise ClientError({"Error": {"Code": "AccessDenied", "Message": "private storage error"}},
                                      "PutObject")
                job_rows.append(json.loads(kwargs["Body"]))
                return
            published.append(json.loads(kwargs["Body"]))

    def mount(directory):
        mounts.write_text(mounts.read_text() + f"{secret_files.MEMORY_FS} {directory} {secret_files.MEMORY_FS} rw 0 0\n")

    def release(directory):
        mounts.write_text("".join(line + "\n" for line in mounts.read_text().splitlines()
                                  if line.split()[1] != str(directory)))

    def command_for(exit_code, stdout='{"outcome": "refused", "reason": "busy"}\n'):
        calls, seen = [], []

        def command(argv, *, timeout):
            calls.append(argv)
            if "inspect" in argv:
                return subprocess.CompletedProcess(argv, 0, f'"sha256:abc"\t["node", "cli.js"]\t{binds}\n', "")
            if argv[1] == "rm" or argv[0] == "systemctl":
                return subprocess.CompletedProcess(argv, 0, "", "")
            seen.append((credentials / AGENT / op_dir[0] / "ROUTINE_TOKEN").read_text())
            return subprocess.CompletedProcess(argv, exit_code, stdout, "")
        return calls, seen, command

    op_dir = ["fire-42"]

    def no_database():
        raise RuntimeError("could not connect to the metrics database")

    def build(**kwargs):
        return {"status": kwargs["status"], "findings": kwargs["findings"]}

    def run(command, op="fire-42"):
        op_dir[0] = op
        return lead.run(settings=settings, agent=AGENT, op=op, deployment=deployment, command=command,
                        resolve=lambda name: f"value-of-{name}", mount=mount, release=release, s3=Store(),
                        connect=no_database, build=build, now=datetime(2026, 12, 24, tzinfo=timezone.utc),
                        mounts=str(mounts), identity=lambda _: (os.getuid(), os.getgid()))

    # A manual fire before the first check has no item time.
    fired = {"level": 30, "time": 1798070400000, "event": "lead_fired", "fire": "3f9a1c0b7d2e4a65",
             "track": "acme/widgets#42", "runner": "api"}
    calls, seen, command = command_for(0, json.dumps(fired))
    status, line = run(command)
    assert json.loads(ledger.read_text()) == {"acme/widgets#42": {
        "newest_item_at": None, "fired_at": "2026-12-24T00:00:00Z"}}
    assert target.read_text() == "untouched"
    assert (status, line["outcome"], published[-1]["status"]) == (0, "ok", "ok")
    assert seen == ["value-of-/example/routine-token"] and not (credentials / AGENT / "fire-42").exists()
    remove = ["podman", "rm", "--force", "--ignore", "--time=0", f"agent-lead-{AGENT}-fire-42"]
    # A stale container is removed before the run and the run's own after it, timed out or not.
    assert calls[1] == remove and calls[-1] == remove
    argv = calls[-2]
    assert argv[:5] == ["podman", "run", "--rm", f"--name=agent-lead-{AGENT}-fire-42", f"--timeout={lead.RUN_TIMEOUT_S}"]
    assert argv[argv.index("sha256:abc") + 1:] == ["lead", "fire", "--track", "42", "--config", deployment.config_target]
    volumes = [part for part in argv if part.startswith("--volume=")]
    assert volumes == [f"--volume={host_state}:{state_dir}:rw", f"--volume=/srv/config.json:{deployment.config_target}:ro",
                       f"--volume={credentials / AGENT / 'fire-42'}:{lead.LEAD_MOUNT}:ro"]
    assert '--entrypoint=["node", "cli.js"]' in argv and "--cap-drop=all" in argv
    # Agens reads a credential only through NAME_FILE: without it every env-named lead credential is missing.
    assert [part for part in argv if part.startswith("--env=")] == [f"--env=ROUTINE_TOKEN_FILE={lead.LEAD_MOUNT}/ROUTINE_TOKEN"]

    # A check ends with its lead_tracks summary, so the cause of a failed check is in its warnings, kept as codes.
    silent = '{"level": 40, "event": "lead_silent", "fire": "f1", "track": "example/queue#12", "msg": "text"}\n'
    calls, seen, command = command_for(3, silent + '{"level": 30, "event": "lead_tracks", "tracks": []}\n')
    status, line = run(command, op="check")
    assert (status, line["reason"], line["agens"]["event"]) == (1, "lead_failed", "lead_tracks")
    assert line["agens_warnings"] == [{"event": "lead_silent", "track": "example/queue#12", "fire": "f1"}]

    # A check whose own read failed still dispatches the starts Agens wrote before that read.
    (host_state / "lead-runs").mkdir(parents=True)
    (host_state / "lead-runs" / "start-0123456789abcdef.json").write_text("{}")
    calls, seen, command = command_for(3)
    status, line = run(command, op="check")
    assert (status, line["reason"], line["agens"]) == (1, "lead_failed", {"outcome": "refused", "reason": "busy"})
    assert line["runs_started"] == ["0123456789abcdef"]
    assert ["systemctl", "start", "--no-block", f"agent-lead-{AGENT}@run-0123456789abcdef.service"] in calls
    ran = [argv for argv in calls if argv[:2] == ["podman", "run"]]
    assert ran[-1][-3:] == ["check", "--config", deployment.config_target] and not (credentials / AGENT / "check").exists()

    # A failed dispatch keeps the check's own exit and Agens's warnings on the line, so neither failure hides the other.
    (host_state / "lead-runs" / "start-not-a-fire.json").write_text("{}")
    status, line = run(command_for(3, silent)[2], op="check")
    assert (status, line["reason"], line["exit_code"]) == (1, "run_dispatch_failed", 3)
    assert line["agens_warnings"] == [{"event": "lead_silent", "track": "example/queue#12", "fire": "f1"}]
    (host_state / "lead-runs" / "start-not-a-fire.json").unlink()

    # A check that exits 0 publishes the tracks with open items and no lead; one without that line is unread, not idle.
    tracks = {"event": "lead_tracks", "idle": 1, "tracks": [
        {"track": "acme/widgets#7", "live": True, "open_items": 2, "newest_item_at": "2026-12-24T00:00:00Z"},
        {"track": "acme/widgets#8", "live": False, "open_items": 3, "newest_item_at": "2026-12-23T00:00:00Z"},
        {"track": "acme/widgets#9", "live": False, "open_items": 0, "newest_item_at": None}]}

    def unavailable(*args):
        raise OSError

    with monkeypatch.context() as patch:
        patch.setattr("krepis.agent_slot.publish_agens_health.publish_envelope", unavailable)
        status, line = run(command_for(0, json.dumps(tracks))[2], op="check")
        # What the command did is not lost with the health record.
        assert (status, line["reason"], line["tracks_idle"]) == (1, "publish_failed", ["acme/widgets#8"])
    published.clear()
    status, line = run(command_for(0, json.dumps(tracks) + "\n")[2], op="check")
    assert (status, line["tracks_idle"], published[-1]["status"]) == (0, ["acme/widgets#8"], "ok")
    # The database is away: the check still succeeds, and its record says why the runs were not stored.
    assert {"key": "lead_rows_error", "detail": "lead_rows_database_away"} in published[-1]["findings"]
    assert {"key": "track_idle", "detail": "acme/widgets#8"} in published[-1]["findings"]
    assert (line["tracks_seen"], line["tracks_woken"], line["tracks_skipped"]) == (3, 1, 0)
    # Each check also writes the leads record: the run dispatched above is working, its item not yet chosen.
    records = cast("list[dict[str, object]]", published)
    assert len(records) == 2
    rows = cast("list[dict[str, object]]", records[0]["rows"])
    assert [(row["fire"], row["step"], row["item"]) for row in rows] == [("0123456789abcdef", "working", None)]
    assert all("trace_id" not in row for row in rows)  # The file's readers see what they always did.
    assert not job_rows  # Older Agens has no needs field.

    # A lead that stops at night reaches the job on this check, with Agens's own times and reasons.
    failed = {"kind": "failed", "item": "acme/widgets#7", "what": "private detail", "since": None}
    ended = {"kind": "ended", "item": "acme/widgets#7", "what": None, "since": "2026-12-01T01:00:00Z"}
    ask = {"kind": "ask", "item": "acme/widgets#8", "what": None, "since": None}
    first, second, last = tracks["tracks"]
    first["needs"], second["needs"], last["needs"] = [failed, ended], [ask], []
    assert run(command_for(0, json.dumps(tracks))[2], op="check")[0] == 0
    assert job_rows == [{"generated_utc": "2026-12-24T00:00:00Z", "rows": [failed, ended, ask]}]

    # A failed check or one unreadable track must never replace the last complete list.
    status, line = run(command_for(3, json.dumps(tracks))[2], op="check")
    assert status == 1 and "private detail" not in json.dumps(line)
    for bad in (None, [dict(ask, since=0)]):
        last["needs"] = bad
        status, line = run(command_for(0, json.dumps(tracks))[2], op="check")
        assert (status, line["reason"]) == (1, "lead_tracks_unread")
    del last["needs"]
    assert run(command_for(0, json.dumps(tracks))[2], op="check")[1]["reason"] == "lead_tracks_unread"
    assert len(job_rows) == 1
    for track in tracks["tracks"]:
        track["needs"] = []
    refuse_rows = True
    status, line = run(command_for(0, json.dumps(tracks))[2], op="check")
    assert (status, line["reason"], line["error_type"]) == (1, "lead_rows_publish_failed", "ClientError")
    assert "private storage error" not in json.dumps(line) and len(job_rows) == 1
    refuse_rows = False
    assert run(command_for(0, json.dumps(tracks))[2], op="check")[0] == 0
    assert job_rows[-1]["rows"] == []

    # Reporting idle, a refusal and a failed fire all leave the finding for the next check.
    fired = {"level": 30, "time": 1798070400000, "event": "lead_fired", "fire": "0123456789abcdef",
             "track": "acme/widgets#8"}
    refused = json.dumps({"level": 40, "time": 1798070400000, "event": "lead_running", "track": "acme/widgets#8"})
    assert run(command_for(1, refused)[2], op="fire-8")[0] == 1
    # Neither a zero exit alone nor the event alone confirms a start.
    assert run(command_for(0, refused)[2], op="fire-8")[0] == 1
    assert run(command_for(1, json.dumps(fired))[2], op="fire-8")[0] == 1
    status, line = run(command_for(0, json.dumps(tracks))[2], op="check")
    assert (status, line["tracks_idle"]) == (0, ["acme/widgets#8"])
    assert run(command_for(0, json.dumps(fired))[2], op="fire-8")[0] == 0
    assert json.loads(ledger.read_text()) == {
        "acme/widgets#42": {"newest_item_at": None, "fired_at": "2026-12-24T00:00:00Z"},
        "acme/widgets#8": {"newest_item_at": "2026-12-23T00:00:00Z", "fired_at": "2026-12-24T00:00:00Z"}}
    # An unchanged fired track is skipped and counted; a never-fired track is still woken.
    unchanged = {"event": "lead_tracks", "tracks": [
        {"track": "acme/widgets#8", "live": False, "open_items": 3, "newest_item_at": "2026-12-23T00:00:00Z"},
        {"track": "acme/widgets#10", "live": False, "open_items": 1, "newest_item_at": "2026-12-25T00:00:00Z"}]}
    status, line = run(command_for(0, json.dumps(unchanged) + "\n")[2], op="check")
    assert (status, line["tracks_idle"]) == (0, ["acme/widgets#10"])
    assert (line["tracks_seen"], line["tracks_woken"], line["tracks_skipped"]) == (2, 1, 1)
    # An update between the check and the fire was not covered by that fire.
    changed = {"event": "lead_tracks", "tracks": [
        {"track": "acme/widgets#8", "live": False, "open_items": 3, "newest_item_at": "2026-12-23T12:00:00Z"}]}
    status, line = run(command_for(0, json.dumps(changed))[2], op="check")
    assert (status, line["tracks_idle"]) == (0, ["acme/widgets#8"])
    status, line = run(command_for(0)[2], op="check")
    assert (status, line["reason"]) == (1, "lead_tracks_unread")

    with pytest.raises(ValueError, match="refused"):
        run(command_for(0)[2], op="fire-1;rm")

    # The stop hook: systemd hands it any instance name, so only a valid operation names a directory to remove.
    doc = config_document(settings, deployment, agent=AGENT)
    doc["live"][AGENT]["leads"] = {"secrets": {"ROUTINE_TOKEN": "/example/x"}}
    config = tmp_path / "lead-config.json"
    config.write_text(json.dumps(doc))
    (credentials / AGENT / "check").mkdir(parents=True)
    (credentials / AGENT / "check" / "ROUTINE_TOKEN").write_text("left by a killed run")
    removed = []
    monkeypatch.setattr("krepis.agent_slot.slot.run_command",
                        lambda argv, *, timeout: removed.append(argv) or subprocess.CompletedProcess(argv, 0, "", ""))
    sibling = tmp_path / "unrelated"
    sibling.mkdir()
    for op in ("..", "check/..", ""):
        with pytest.raises(SystemExit):
            lead.main(["--config", str(config), "--agent", AGENT, "--op", op, "--cleanup"])
    assert sibling.is_dir() and (credentials / AGENT / "check" / "ROUTINE_TOKEN").exists() and not removed
    mounted = secret_files.mounted
    monkeypatch.setattr(secret_files, "mounted", lambda path, _: mounted(path, str(mounts)))
    # A stop hook after a deploy that removed leads still empties its ramfs: the root is fixed.
    del doc["live"][AGENT]["leads"]
    config.write_text(json.dumps(doc))
    assert lead.main(["--config", str(config), "--agent", AGENT, "--op", "check", "--cleanup"]) == 0
    assert not (credentials / AGENT / "check").exists() and (credentials / AGENT).is_dir()
    with pytest.raises(SystemExit):
        lead.main(["--config", str(config), "--agent", AGENT, "--op", "check"])
    # And after a deploy removed the agent itself, while another stays live: the hook reads no agent settings.
    (credentials / AGENT / "check").mkdir()
    (credentials / AGENT / "check" / "ROUTINE_TOKEN").write_text("left by a killed run")
    doc["live"]["other"] = doc["live"].pop(AGENT)
    config.write_text(json.dumps(doc))
    assert lead.main(["--config", str(config), "--agent", AGENT, "--op", "check", "--cleanup"]) == 0
    assert not (credentials / AGENT / "check").exists()
    with pytest.raises(SystemExit):
        lead.main(["--config", str(config), "--agent", "Bad/agent", "--op", "check", "--cleanup"])
    doc["live"][AGENT] = doc["live"].pop("other")
    doc["live"][AGENT]["leads"] = {"secrets": {"ROUTINE_TOKEN": "/example/x"}}
    # The container goes before its credentials, by its fixed name, even when its client was killed.
    assert removed == [["podman", "rm", "--force", "--ignore", "--time=0", f"agent-lead-{AGENT}-check"]] * 2

    # The units: a check timer and a template service, both paging through the same check id.
    units = render.lead_units(5, agent=AGENT, python="/usr/bin/python3 -I", config="--config /etc/agent.yaml",
                              path="PATH=/usr/bin", failure_page="/usr/bin/python3 -I -m krepis.agent_slot.failure_page",
                              registry="/etc/pages", limits=Memory(high="96M", max="128M"))
    names = dict(units)
    assert f"ExecStopPost=-/usr/bin/python3 -I -m krepis.agent_slot.failure_page lead --config /etc/agent.yaml --agent {AGENT}" \
        in names[f"agent-lead-{AGENT}@.service"]
    # A killed run's stop hook empties only its own instance's ramfs; two instances never share one.
    assert f"ExecStopPost=-/usr/bin/python3 -I -m krepis.agent_slot.lead --config /etc/agent.yaml --agent {AGENT} " \
        "--op %i --cleanup\n" in names[f"agent-lead-{AGENT}@.service"]
    assert len({lead.credential_dir(a, op) for a in ("a", "b") for op in ("check", "fire-42")}) == 4
    assert f"Unit=agent-lead-{AGENT}@check.service" in names[f"agent-lead-{AGENT}-check.timer"]

    # systemd refuses `*:0/60`. A live container binds its folders recursively, so no live path, of any field and
    # at any depth, may sit inside the fixed lead root or around it: it would carry a mounted lead ramfs inside.
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        LeadSettings(secrets={}, check_minutes=60)
    root = "/run/agent-lead"
    assert lead.check_timer(AGENT) in Deployment.model_validate(doc).deploy.enable
    doc["deploy"]["enable"].append(lead.check_timer(AGENT))
    with pytest.raises(ValidationError, match="per-agent"):
        Deployment.model_validate(doc)
    doc["deploy"]["enable"].remove(lead.check_timer(AGENT))
    timer_only = json.loads(json.dumps(doc))
    del timer_only["live"][AGENT]["leads"]
    assert lead.check_timer(AGENT) not in Deployment.model_validate(timer_only).deploy.enable
    # The state file's own folder is what the container binds: a state file directly in /run binds all of /run.
    for field, overlapping in (("state", f"{root}/gen/state.db"), ("state", "/run/state.db"),
                               ("credential_dir", root), ("credential_dir", "/run"),
                               ("health_publish.metrics_outbox", f"{root}/outbox"),
                               # Written another way, the same folders: `..` and repeated slashes are resolved first.
                               ("credential_dir", f"/var/../{root.lstrip('/')}//x"), ("state", f"//run/../{root.lstrip('/')}/s.db")):
        bad = json.loads(json.dumps(doc))
        *parents, key = field.split(".")
        target = bad["live"][AGENT]
        for parent in parents:
            target = target[parent]
        target[key] = overlapping
        with pytest.raises(ValidationError, match="overlap the lead credential root"):
            Deployment.model_validate(bad)

    # A failed run never keeps an earlier run's ok envelope, however recent; its own failure verdict is kept.
    class Latest:
        def __init__(self, status):
            self.status = status

        def get_object(self, **_):
            from io import BytesIO
            return {"Body": BytesIO(json.dumps({"ran_at": "2026-12-24T00:00:00Z", "status": self.status}).encode())}

    at = datetime(2026, 12, 24, 0, 5, tzinfo=timezone.utc)
    assert not failure_page.fresh(Latest("ok"), settings, lead.check_id(AGENT), at)
    assert failure_page.fresh(Latest("error"), settings, lead.check_id(AGENT), at)
    assert failure_page.identity(settings, {AGENT: deployment}, AGENT, "lead") == (lead.check_id(AGENT), 5, lead.label(AGENT))
    # A lead stopped after a deploy removed its leads, or its agent, still pages under its fixed check id.
    assert failure_page.identity(settings, {}, AGENT, "lead") == (lead.check_id(AGENT), 5, lead.label(AGENT))
    # A run pages under its own check, never stale between runs, so the next check's ok does not cover its failure.
    instance = "run-0123456789abcdef"
    assert lead.check_id(AGENT, "check") == lead.check_id(AGENT) != lead.check_id(AGENT, instance)
    assert lead.check_id(AGENT, "fire-12") == lead.check_id(AGENT)


def _first_install(candidate, tmp_path, settings, deployment, monkeypatch):
    from types import SimpleNamespace

    from krepis.agent_slot.settings import UnitLimits

    repo, sha = candidate
    Path(deployment.generator).touch()
    monkeypatch.setattr(live.pwd, "getpwnam", lambda _: SimpleNamespace(pw_uid=40, pw_gid=41))

    def run(argv, *, timeout):
        if "inspect" in argv:
            return subprocess.CompletedProcess(argv, 0, DIGEST, "")
        return subprocess.CompletedProcess(argv, 5 if "stop" in argv or "is-failed" in argv else 0, "", "")

    root = Path(deployment.root)
    root.mkdir()
    limited = deployment.model_copy(update={"limits": UnitLimits(memory_max=1 << 30, tasks_max=64),
                                            "state_tables": ("jobs",)})
    runtime = live.BoxRuntime(root, repo, agent=AGENT, settings=settings, deployment=limited, run=run)
    staged = context.stage(repo, sha, AGENT, tmp_path / "reference", settings.layout, role=ROLE, digest=DIGEST)
    record = {"ops_sha": sha, "image": PIN.reference, "image_digest": DIGEST,
              "inputs_sha256": staged["agent_inputs_sha256"]}
    return root, runtime, record, "rel:" + staged["agent_inputs_sha256"]


def test_an_agent_that_began_with_a_first_install_takes_its_next_release(candidate, tmp_path, settings, deployment,
                                                                         monkeypatch):
    """It never had a bundle unit to preserve, so a missing one must not refuse every later release."""
    import sqlite3
    from contextlib import closing

    root, runtime, record, key = _first_install(candidate, tmp_path, settings, deployment, monkeypatch)
    runtime.prepare(record, RELEASE)
    runtime.activate(key)
    with closing(sqlite3.connect(runtime.deployment.state)) as db:
        db.execute("create table jobs (run text)")
        db.commit()
    swap.atomic_json(root / "pointer.json", {"current": "rel:" + "a" * 64, "previous": None, "pending": False,
                                             "rejected": []})
    runtime.prepare(record, RELEASE)
    assert (root / key.replace(":", "-") / "before.db").is_file()


def test_a_retry_after_a_failed_first_install_is_not_blocked_by_the_database_it_left(
        candidate, tmp_path, settings, deployment, monkeypatch):
    """The taken-off candidate may have created its database file before its tables."""
    root, runtime, record, key = _first_install(candidate, tmp_path, settings, deployment, monkeypatch)
    runtime.prepare(record, RELEASE)
    runtime.activate(key)
    Path(runtime.deployment.state).touch()
    runtime.activate(None)
    runtime.prepare(record, RELEASE)
    assert (root / key.replace(":", "-") / Path(deployment.quadlet_path).name).is_file()


@pytest.mark.parametrize("current", [None, "rel:" + "a" * 64])
def test_a_release_prepared_once_is_not_refused_again_by_the_copy_it_left(
        candidate, tmp_path, settings, deployment, monkeypatch, current):
    """A swap that waited, or a return to earlier settings, prepares one release again; its copy is the newer one."""
    import sqlite3
    from contextlib import closing

    root, runtime, record, key = _first_install(candidate, tmp_path, settings, deployment, monkeypatch)
    swap.atomic_json(root / "pointer.json", {"current": current, "previous": None, "pending": False, "rejected": []})
    with closing(sqlite3.connect(runtime.deployment.state)) as db:
        db.execute("create table jobs (run text)")
        db.commit()
        runtime.prepare(record, RELEASE)
        db.execute("insert into jobs values ('between')")
        db.commit()
    runtime.prepare(record, RELEASE)
    with closing(sqlite3.connect(root / key.replace(":", "-") / "before.db")) as db:
        assert db.execute("select run from jobs").fetchall() == [("between",)]


def test_one_agents_swap_keeps_every_live_agents_images(tmp_path):
    """Agents share one image repository: a swap of one must not remove another's current or previous image."""
    from krepis.agent_slot import promote

    digests = {name: "sha256:" + name * 64 for name in "abcde"}
    roots = []
    for agent, (current, previous) in {"one": ("a", "b"), "two": ("c", "d")}.items():
        roots.append(tmp_path / agent)
        roots[-1].mkdir()
        swap.atomic_json(roots[-1] / "pointer.json", {"current": "rel:" + current * 64,
                                                      "current_digest": digests[current], "previous": "rel:" + previous * 64,
                                                      "previous_digest": digests[previous], "pending": False, "rejected": []})
    removed = []

    def run(argv, *, timeout):
        if argv[1] == "images":
            return subprocess.CompletedProcess(argv, 0, "\n".join(digests.values()), "")
        removed.append(argv[-1].rsplit("@", 1)[1])
        return subprocess.CompletedProcess(argv, 0, "", "")

    runtime = type("Runtime", (), {"run": staticmethod(run), "settings": type("S", (), {"podman": "podman"})()})()
    promote.retain_images(runtime, roots, lambda: RELEASE)
    assert removed == [digests["e"]]


def _release_folders(root):
    """Four release folders, each with its database copy; `rel-a…` and `sha256-b…` are the pointer's."""
    names = {which: f"{kind}-{which * 64}" for which, kind in
             {"a": "rel", "b": "sha256", "c": "rel", "d": "sha256"}.items()}
    for name in names.values():
        (root / name).mkdir(parents=True)
        (root / name / "before.db").write_text("rows")
    return names


def test_old_release_folders_with_their_database_copies_do_not_fill_the_disk(
        candidate, tmp_path, settings, deployment, monkeypatch, capsys):
    """A rolled back swap ends through the CLI: only the two releases of the pointer keep their folder."""
    _ = candidate
    args, root, _store = slot_passed(tmp_path, settings, deployment, monkeypatch, capsys)
    names = _release_folders(root)
    (root / "before-the-move").mkdir()
    (root / ("rel-" + "e" * 64)).write_text("a file")
    (root / ("rel-" + "f" * 64)).symlink_to(tmp_path / "releases")
    swap.atomic_json(root / "pointer.json", {"current": "rel:" + "a" * 64, "current_digest": DIGEST, "previous": "sha256:" + "b" * 64,
                                             "pending": True, "rejected": []})
    before = {path.name for path in root.iterdir()}
    monkeypatch.setattr(live.BoxRuntime, "activate", lambda self, release: None)
    monkeypatch.setattr(promote, "retain_images", lambda *args: None)
    assert promote.main(["recover", *args]) == 0
    assert before - {path.name for path in root.iterdir()} == {names["c"], names["d"]}
    assert (tmp_path / "releases").is_dir()
    line, = [row for row in map(json.loads, capsys.readouterr().out.splitlines())
             if row.get("event") == "agent_swap_retain_releases"]
    assert line == {"event": "agent_swap_retain_releases", "outcome": "ok", "removed": 2, "failed": 0}


def test_a_second_run_never_removes_or_undoes_what_the_first_is_starting(
        candidate, tmp_path, settings, deployment, monkeypatch, capsys):
    """While one swap of an agent runs, another neither rolls its pending release back nor cleans up around it."""
    _ = candidate
    args, root, _store = slot_passed(tmp_path, settings, deployment, monkeypatch, capsys)
    names = _release_folders(root)
    pointer = {"current": "rel:" + "a" * 64, "current_digest": DIGEST, "previous": "sha256:" + "b" * 64,
               "pending": True, "rejected": []}
    swap.atomic_json(root / "pointer.json", pointer)
    monkeypatch.setattr(live.BoxRuntime, "activate", lambda self, release: pytest.fail("a release was started"))
    for command in "run", "recover":
        with swap.swap_lock(root) as alone:
            assert alone
            assert promote.main([command, *args]) == 0
        assert json.loads(capsys.readouterr().out)["outcome"] == "swap_in_progress"
    assert swap.read_pointer(root) == pointer
    assert all((root / name).is_dir() for name in names.values())


@pytest.mark.parametrize(("pointer", "outcome"), [
    ({"current": "rel:" + "a" * 64, "previous": "sha256:" + "b" * 64, "pending": True}, "skipped"),
    ({"current": None, "previous": "sha256:" + "b" * 64, "pending": False}, "skipped"),
    ({"current": "a", "pending": False}, "error"),
])
def test_an_unsettled_pointer_never_costs_the_release_a_rollback_needs(tmp_path, capsys, pointer, outcome):
    names = _release_folders(tmp_path)
    swap.atomic_json(tmp_path / "pointer.json", pointer)
    promote.retain_releases(tmp_path)
    assert all((tmp_path / name / "before.db").is_file() for name in names.values())
    assert json.loads(capsys.readouterr().out)["outcome"] == outcome


def test_a_folder_that_cannot_be_removed_changes_no_swap_result(tmp_path, capsys, monkeypatch):
    names = _release_folders(tmp_path)
    swap.atomic_json(tmp_path / "pointer.json", {"current": "rel:" + "a" * 64, "previous": None, "pending": False})
    remove = promote.shutil.rmtree

    def rmtree(path):
        if path.endswith(names["c"]):
            raise PermissionError(path)
        remove(path)

    monkeypatch.setattr(promote.shutil, "rmtree", rmtree)
    promote.retain_releases(tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir() if path.is_dir()) == sorted([names["a"], names["c"]])
    assert json.loads(capsys.readouterr().out) == {
        "event": "agent_swap_retain_releases", "outcome": "error", "removed": 2, "failed": 1}


def test_shared_manifest_defaults_reach_the_slot_and_change_the_release_id(candidate, tmp_path, settings):
    """A shared question or mask that changed without a new release id would leave the old verdict standing."""
    repo, sha = candidate
    layout = context.Layout(agents_dir="images", manifest_defaults={"slot": {
        "secrets": {"ROUTE_{AGENT}": "/example/{agent}"}, "proc_unmask": ["/proc/acpi"],
        "prompts": [{"case": "greeting", "kind": "talk", "text": "Hi {Agent}, {agents} good morning"}]}})
    manifest = slot.slot_manifest(repo, sha, AGENT, layout)
    assert [p.text for p in manifest.prompts] == ["Hi Assistant, {agents} good morning", "Hello"]
    assert manifest.secrets == {"ROUTE_ASSISTANT": "/example/assistant"}
    assert manifest.proc_unmask == ("/proc/acpi",)
    ids = [context.stage(repo, sha, AGENT, tmp_path / str(n), used, role=ROLE, digest=DIGEST)["agent_inputs_sha256"]
           for n, used in enumerate((settings.layout, layout, context.Layout("images", {"slot": {"proc_unmask": []}})))]
    assert len(set(ids)) == 3


@pytest.mark.parametrize(("stdout", "idle"), [
    ('{"event": "lead_tracks", "tracks": []}', []),
    ('{"event": "lead_tracks", "tracks": [{"track": "a/b#1", "live": false, "open_items": null}]}', None),
    ('{"event": "lead_tracks", "tracks": [{"track": "a/b#1", "live": 0, "open_items": 1}]}', None),
    ('{"event": "lead_tracks", "tracks": [{"track": "a/b#1", "live": false, "open_items": -1}]}', None),
    ('{"event": "lead_tracks", "tracks": [{"track": "a/b#1", "live": false, "open_items": 1, '
     '"newest_item_at": "soon"}]}', None),
    ('{"event": "lead_tracks", "tracks": [{"track": "a/b#1", "live": false, "open_items": 1}]}', None),
    ('{"event": "lead_ended"}', None),
    ("not json", None),
])
def test_a_lead_check_without_a_whole_tracks_line_reads_as_unknown_not_idle(stdout: str, idle: list[str] | None) -> None:
    """Missing data is unknown: a malformed or absent count never reads as a track with nothing to do."""
    from krepis.agent_slot import lead

    tracks = lead.track_rows(stdout + "\n")
    if idle is None:
        assert tracks is None
    else:
        assert tracks is not None
        assert lead._select_idle(tracks[0], {})[0] == idle


@pytest.mark.parametrize("needs", [
    {}, [None], [{"kind": "ask", "item": "x"}],
    [{"kind": None, "item": "x", "what": None, "since": None}],
    [{"kind": "ask", "item": 1, "what": None, "since": None}],
    [{"kind": "ask", "item": "x", "what": False, "since": None}],
])
def test_unreadable_needs_on_a_live_track_cannot_read_as_all_well(needs: object) -> None:
    from krepis.agent_slot import lead

    track = {"track": "a/b#1", "live": True, "open_items": 0, "newest_item_at": None, "needs": needs}
    assert lead.track_rows(json.dumps({"event": "lead_tracks", "tracks": [track]})) is None


def test_a_lead_check_wakes_only_a_track_whose_open_items_changed_since_its_last_fire() -> None:
    """The newest open item time as of a track's last fire skips an unchanged track, but never a new track."""
    from krepis.agent_slot import lead

    stdout = json.dumps({"event": "lead_tracks", "tracks": [
        {"track": "a/b#1", "live": False, "open_items": 2, "newest_item_at": "2026-12-27T10:00:00Z"},
        {"track": "a/b#2", "live": False, "open_items": 1, "newest_item_at": "2026-12-27T11:00:00Z"},
        {"track": "a/b#3", "live": False, "open_items": 1, "newest_item_at": "2026-12-27T09:00:00Z"},
    ]})
    fires = {"a/b#1": "2026-12-27T10:00:00Z", "a/b#2": "2026-12-27T10:00:00Z"}
    tracks = lead.track_rows(stdout)
    assert tracks is not None
    recorded = lead._fires(fires)
    assert recorded is not None
    assert lead._select_idle(tracks[0], recorded)[0] == ["a/b#2", "a/b#3"]


def test_a_fire_without_newest_item_at_uses_its_own_fired_at() -> None:
    """A manual fire records null newest_item_at; only an item updated after that fire wakes its track."""
    from krepis.agent_slot import lead

    stdout = json.dumps({"event": "lead_tracks", "tracks": [
        {"track": "a/b#1", "live": False, "open_items": 1, "newest_item_at": "2026-12-27T09:00:00Z"},
        {"track": "a/b#2", "live": False, "open_items": 1, "newest_item_at": "2026-12-27T11:00:00Z"},
    ]})
    fires = {
        "a/b#1": {"newest_item_at": None, "fired_at": "2026-12-27T10:00:00Z"},
        "a/b#2": {"newest_item_at": None, "fired_at": "2026-12-27T10:00:00Z"},
    }
    tracks = lead.track_rows(stdout)
    assert tracks is not None
    recorded = lead._fires(fires)
    assert recorded is not None
    assert lead._select_idle(tracks[0], recorded)[0] == ["a/b#2"]


def test_only_a_changed_fired_track_or_a_never_fired_track_is_idle() -> None:
    """Of two idle tracks, only the one changed since its last fire wakes; a never-fired track wakes too."""
    from krepis.agent_slot import lead

    stdout = json.dumps({"event": "lead_tracks", "tracks": [
        {"track": "a/b#1", "live": False, "open_items": 2, "newest_item_at": "2026-12-27T10:00:00Z"},
        {"track": "a/b#2", "live": False, "open_items": 1, "newest_item_at": "2026-12-27T11:00:00Z"},
        {"track": "a/b#3", "live": False, "open_items": 1, "newest_item_at": "2026-12-27T09:00:00Z"},
    ]})
    fires = {
        "a/b#1": {"newest_item_at": "2026-12-27T10:00:00Z", "fired_at": "2026-12-27T10:05:00Z"},
        "a/b#2": {"newest_item_at": "2026-12-27T10:00:00Z", "fired_at": "2026-12-27T10:05:00Z"},
    }
    tracks = lead.track_rows(stdout)
    assert tracks is not None
    recorded = lead._fires(fires)
    assert recorded is not None
    assert lead._select_idle(tracks[0], recorded)[0] == ["a/b#2", "a/b#3"]


def test_a_swap_deferred_for_a_running_lead_neither_pages_nor_reads_as_trouble(
        tmp_path: Path, settings: Settings, deployment: live.LiveSettings) -> None:
    """Waiting for a lead run is the swap working; the lag pages again once the wait ends without a cutover."""
    swap.atomic_json(tmp_path / "pointer.json", {"current": "rel:" + "a" * 64, "pending": False})
    pages: list[tuple[str, str, str]] = []
    latest: dict[str, bytes] = {}

    class Store:
        def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
            raise KeyError(Key)

        def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str) -> object:
            latest[Key] = Body
            return None

    store = Store()
    gate: dict[str, object] = {"verdict": "pass", "reason": "10/10 passed", "inputs_sha256": "c" * 64}

    def tick(result: dict[str, object], now: float) -> object:
        lag = promote.release_lag(tmp_path, gate, result, now)
        promote.publish_result(tmp_path, gate, result, store, now, lag=lag, settings=settings,
                               deployment=deployment, agent=AGENT, queue_metrics=lambda _: None)
        promote.alert_lag(AGENT, tmp_path, lag, page=lambda m, s, k: pages.append((m, s, k)),
                          clear=lambda m, s, k: None)
        envelope: dict[str, object] = json.loads(latest["checks/agent-swap-assistant/latest.json"])
        return envelope["status"]

    deferred: dict[str, object] = {"outcome": "deferred", "reason": swap.LEAD_RUNNING}
    refused: dict[str, object] = {"outcome": "refused", "reason": "a stored slot pass is required"}
    assert tick(deferred, 1000) == "ok"
    assert tick(deferred, 1000 + 2 * promote.LAG_S) == "ok" and pages == []
    assert tick(refused, 1000 + 3 * promote.LAG_S) == "error" and len(pages) == 1


def test_lead_runs_unknown_to_systemd_never_count_as_idle(
        tmp_path: Path, settings: Settings, deployment: live.LiveSettings) -> None:
    def runtime(listed: str, code: int, jobs: str = "") -> live.BoxRuntime:
        def run(argv: list[str], timeout: float = 60) -> subprocess.CompletedProcess[str]:
            assert argv[1] in ("list-units", "list-jobs") and argv[-1] == f"agent-lead-{AGENT}@run-*.service"
            if argv[1] == "list-units":
                assert "--state=activating,active,deactivating" in argv
            return subprocess.CompletedProcess(argv, code, listed if argv[1] == "list-units" else jobs, "")
        return live.BoxRuntime(tmp_path, tmp_path, agent=AGENT, settings=settings, deployment=deployment, run=run)

    line = f"agent-lead-{AGENT}@run-f1.service loaded active running lead run\n"
    other = f"agent-lead-{AGENT}@run-f2.service loaded activating start lead run\n"
    assert runtime(line + other, 0).leads_running() == 2
    assert runtime("", 0).leads_running() == 0
    # A run started with --no-block is a queued start job before it is activating: it counts, once.
    queued = f"7 agent-lead-{AGENT}@run-f3.service start waiting\n8 agent-lead-{AGENT}@run-f1.service start running\n"
    assert runtime(line, 0, queued).leads_running() == 2
    with pytest.raises(swap.Refused):
        runtime("", 1).leads_running()

class _Puts:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.bodies: dict[str, dict[str, object]] = {}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
        raise KeyError(Key)

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str) -> object:
        if self.fail:
            raise OSError("down")
        self.bodies[Key] = json.loads(Body)
        return None


def _envelope(*, check_id: str, label: str, status: str, summary: str, cadence_minutes: int,
              findings: list[dict[str, str]], now: datetime, grace_minutes: int | None = None) -> dict[str, object]:
    return {"check_id": check_id, "status": status, "summary": summary, "findings": findings, "cadence_minutes": cadence_minutes}


def test_an_unnamed_agens_failure_publishes_its_system_code_and_error_class(settings: Settings) -> None:
    """Gen's first wiki consolidation on a new server (2026-12-28) failed as unexpected_error and its record said
    nothing more: the EACCES or ENOENT that Agens logged beside it stayed in the server's journal."""
    store = _Puts()
    line: dict[str, object] = {"outcome": "error", "reason": "wiki_consolidate_failed", "exit_code": 1,
                               "agens": {"event": "command_failed", "error": "unexpected_error", "name": "Error",
                                         "code": "ENOENT", "msg": "free text"}}
    now = datetime(2026, 12, 28, tzinfo=timezone.utc)
    assert publish_agens_health.publish_failure(store, settings, _envelope, check_id="agent-wiki-gen",
                                                label="Gen wiki", cadence_minutes=60, line=line, now=now)
    findings = {f["key"]: f["detail"] for f in cast("list[dict[str, str]]",
                                                     store.bodies["checks/agent-wiki-gen/latest.json"]["findings"])}
    assert (findings["agens_code"], findings["agens_name"]) == ("ENOENT", "Error")
    # Only the fixed shape is kept: a path or a sentence in either field never reaches the record.
    store = _Puts()
    line["agens"] = {"event": "command_failed", "error": "unexpected_error", "code": "/var/lib/x: no such file",
                     "name": "has spaces"}
    assert publish_agens_health.publish_failure(store, settings, _envelope, check_id="agent-wiki-gen",
                                                label="Gen wiki", cadence_minutes=60, line=line, now=now)
    keys = [f["key"] for f in cast("list[dict[str, str]]", store.bodies["checks/agent-wiki-gen/latest.json"]["findings"])]
    assert "agens_code" not in keys and "agens_name" not in keys


def test_a_failed_run_publishes_its_reason_not_only_to_the_journal(settings: Settings) -> None:
    """Gen's first wiki run failed (2026-12-26) and its record said only `exit_status=1`: the reason sat in the
    server's journal, which nobody off the box can read."""
    store = _Puts()
    line: dict[str, object] = {"outcome": "error", "reason": "wiki_publish_failed", "step": "publish", "exit_code": 2,
                               "agens": {"event": "wiki_push_refused", "error": "non_fast_forward", "msg": "text"},
                               "agens_warnings": [{"event": "lead_silent", "fire": "f1"}], "detail": "free text"}
    now = datetime(2026, 12, 26, tzinfo=timezone.utc)
    # A lead whose sandbox could not start (2026-12-27) said only bash_sandbox_unavailable off the box: its system
    # error is published with it, and the free-text bubblewrap line is not.
    sandbox = {**line, "agens_warnings": [{"event": "bash_sandbox_unavailable", "code": "EACCES", "exit": 1,
                                           "name": "Error"}] * 8 + [{"event": "lead_silent"}]}
    assert publish_agens_health.publish_failure(store, settings, _envelope, check_id="agent-lead-gen",
                                                label="Gen lead", cadence_minutes=60, line=sandbox, now=now)
    published = [f["detail"] for f in cast("list[dict[str, str]]",
                                           store.bodies["checks/agent-lead-gen/latest.json"]["findings"])
                 if f["key"] == "agens_warning"]
    assert published == ["bash_sandbox_unavailable(code=EACCES name=Error exit=1) x8", "lead_silent"]
    assert publish_agens_health.publish_failure(store, settings, _envelope, check_id="agent-wiki-gen",
                                                label="Gen wiki", cadence_minutes=60, line=line, now=now)
    envelope = store.bodies["checks/agent-wiki-gen/latest.json"]
    assert envelope["status"] == "error" and "wiki_publish_failed" in str(envelope["summary"])
    findings = {f["key"]: f["detail"] for f in cast("list[dict[str, str]]", envelope["findings"])}
    assert findings == {"reason": "wiki_publish_failed", "step": "publish", "exit_code": "2",
                        "agens_event": "wiki_push_refused", "agens_error": "non_fast_forward",
                        "agens_warning": "lead_silent"}
    # A run that published its own verdict keeps it; a failed write leaves the stop hook's envelope.
    assert not publish_agens_health.publish_failure(_Puts(), settings, _envelope, check_id="x", label="x",
                                                    cadence_minutes=60, line={**line, "verdict_published": True},
                                                    now=now)
    assert not publish_agens_health.publish_failure(_Puts(fail=True), settings, _envelope, check_id="x", label="x",
                                                    cadence_minutes=60, line=line, now=now)
    assert not publish_agens_health.publish_failure(_Puts(), settings, _envelope, check_id="x", label="x",
                                                    cadence_minutes=60, line={"outcome": "ok"}, now=now)


def _lead_config(tmp_path: Path, settings: Settings, deployment: live.LiveSettings) -> Path:
    doc = cast("dict[str, dict[str, dict[str, object]]]", config_document(settings, deployment, agent=AGENT))
    doc["live"][AGENT]["leads"] = {"secrets": {"ROUTINE_TOKEN": "/example/x"}}
    config = tmp_path / "lead-config.json"
    config.write_text(json.dumps(doc))
    return config


def test_a_lead_check_skips_only_during_a_swap_when_the_container_is_down(
        tmp_path: Path, settings: Settings, deployment: live.LiveSettings, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    def missing(argv: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
        assert argv[1:3] == ["container", "inspect"]
        return subprocess.CompletedProcess(argv, 125, "", "no such container")

    monkeypatch.setattr(slot, "run_command", missing)
    monkeypatch.setattr(publish_agens_health, "load_builder", lambda: _envelope)
    config = _lead_config(tmp_path, settings, deployment)
    store = _Puts()
    root = Path(deployment.root)

    def check() -> tuple[int, str, str]:
        status = lead.main(["--config", str(config), "--agent", AGENT, "--op", "check"], s3=store)
        line = json.loads(capsys.readouterr().out)
        return status, line["outcome"], line["reason"]

    with swap.leads_lock(root, shared=False):
        assert check() == (0, "skipped", "swap_in_progress")
    swap.atomic_json(root / "pointer.json", {"pending": True})
    assert check() == (0, "skipped", "swap_in_progress")
    assert not store.bodies
    swap.atomic_json(root / "pointer.json", {"pending": False})
    assert check() == (1, "error", "container_not_running")
    assert store.bodies
    (root / "pointer.json").write_text("not json")
    assert check() == (1, "error", "container_not_running")


def test_a_failed_lead_check_publishes_its_own_reason(tmp_path: Path, settings: Settings,
                                                      deployment: live.LiveSettings,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    config = _lead_config(tmp_path, settings, deployment)
    failed: dict[str, object] = {"event": "agent_lead", "outcome": "error", "reason": "lead_tracks_unread"}

    def failing(**_: object) -> tuple[int, dict[str, object]]:
        return 1, dict(failed)

    monkeypatch.setattr(lead, "run", failing)
    monkeypatch.setattr(publish_agens_health, "load_builder", lambda: _envelope)
    store = _Puts()
    assert lead.main(["--config", str(config), "--agent", AGENT, "--op", "check"], s3=store) == 1
    envelope = store.bodies[f"checks/{lead.check_id(AGENT)}/latest.json"]
    assert "lead_tracks_unread" in str(envelope["summary"])
    # A failed run pages under its own check, which the next check's ok never overwrites.
    failed["reason"] = "lead_result_unread"
    instance = "run-0123456789abcdef"
    assert lead.main(["--config", str(config), "--agent", AGENT, "--op", instance], s3=store) == 1
    envelope = store.bodies[f"checks/agent-lead-run-{AGENT}/latest.json"]
    assert "lead_result_unread" in str(envelope["summary"]) and envelope["cadence_minutes"] == lead.RUN_CADENCE_MINUTES


def test_the_stop_hook_keeps_a_failure_verdict_the_shared_builder_wrote(settings: Settings) -> None:
    """The builder writes `ran_at` as `+00:00`; the hook read only `Z`, so it replaced every run's own failure verdict
    with its generic exit status."""
    from krepis.agent_slot import failure_page

    class Kept(_Puts):
        def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
            return {"Body": io.BytesIO(json.dumps(self.bodies[Key]).encode())}

    store = Kept()
    now = datetime(2026, 12, 26, 20, 23, tzinfo=timezone.utc)
    line: dict[str, object] = {"outcome": "error", "reason": "wiki_publish_failed",
                               "agens": {"event": "Free text, not a code"}}
    assert publish_agens_health.publish_failure(store, settings, publish_agens_health.load_builder(),
                                                check_id="agent-wiki-gen", label="Gen wiki", cadence_minutes=60,
                                                line=line, now=now)
    envelope = store.bodies["checks/agent-wiki-gen/latest.json"]
    assert str(envelope["ran_at"]).endswith("+00:00")
    assert [f["key"] for f in cast("list[dict[str, str]]", envelope["findings"])] == ["reason"]
    assert failure_page.fresh(store, settings, "agent-wiki-gen", now + timedelta(minutes=1))
    store.bodies["checks/agent-wiki-gen/latest.json"] = {**envelope, "ran_at": "2026-12-26T20:23:00"}
    assert not failure_page.fresh(store, settings, "agent-wiki-gen", now + timedelta(minutes=1))


def test_one_noisy_miss_of_a_judged_case_does_not_fail_the_bench_but_a_repeated_one_does():
    """A model-judged case that failed once in one audience failed the whole bench, and the fail stood until reset."""
    events = [{"event_id": f"e-{audience}-{case}", "kind": audience, "text": case}
              for case in ("live_value", "greeting") for audience in ("dm", "mention")]

    def row(event, passed):
        return {"event_id": event["event_id"], "audience": event["kind"], "case": event["text"], "passed": passed,
                "failed": [] if passed else ["admits_unknown"], "style": [], "error": None,
                "status": "delivered" if passed else "missing"}

    first = [row(event, event["event_id"] != "e-mention-live_value") for event in events]
    asked = []

    def bench(second_pass):
        def run(name, scripted):
            asked.append((name, [event["event_id"] for event in scripted]))
            return [row(event, second_pass) for event in scripted]
        return run

    cases = slot.rerun_failed(first, events, bench(True))
    # Both audiences of the failed case run again, under new ids; the passing case does not.
    assert asked == [("rerun", ["e-dm-live_value-again", "e-mention-live_value-again"])]
    verdict, reason = slot.verdict_of(cases)
    assert verdict == "pass" and "(1 only on a second try)" in reason
    noisy = next(c for c in cases if c["event_id"] == "e-mention-live_value")
    assert noisy["flaky"] and noisy["first_failed"] == ["admits_unknown"] and noisy["failed"] == []
    # The row is the rerun's reading under the original id: a reply missing the first time reads as delivered.
    assert noisy["passed"] and noisy["event_id"] == "e-mention-live_value" and noisy["status"] == "delivered"
    assert slot.verdict_of(slot.rerun_failed(first, events, bench(False)))[0] == "fail"
    # A case that fails again in its other audience is recorded as the rerun saw it: the DM's second failure is named,
    # and the mention keeps its first miss beside its rerun pass.
    swapped = slot.rerun_failed(first, events, lambda name, scripted: [
        row(event, "e-dm" not in event["event_id"]) for event in scripted])
    verdict, reason = slot.verdict_of(swapped)
    assert verdict == "fail" and "dm:live_value admits_unknown (also on a second try)" in reason
    mention = next(c for c in swapped if c["event_id"] == "e-mention-live_value")
    assert mention["retried"] and mention["first_failed"] == ["admits_unknown"] and not mention["flaky"]
    # A rerun the router could not serve leaves the bench unknown, retried later, never a standing fail.
    unreachable = slot.rerun_failed(first, events, lambda name, scripted: [
        {**row(event, False), "error": "model_limit"} for event in scripted])
    assert slot.verdict_of(unreachable)[0] == "unknown"
    # The router failing one audience's rerun marks that row alone: the other audience keeps its own passing rerun.
    partly = slot.rerun_failed(first, events, lambda name, scripted: [
        {**row(event, False), "error": "router_request_failed"} if "e-dm" in event["event_id"] else row(event, True)
        for event in scripted])
    assert slot.verdict_of(partly) == ("unknown", "router could not serve 1/4 cases (router_request_failed)")
    recovered = next(c for c in partly if c["event_id"] == "e-mention-live_value")
    assert recovered["passed"] and recovered["retried"] and recovered["error"] is None
    from krepis.agent_slot import metrics
    assert metrics.store_row({"run_id": "r", "agent": AGENT, "verdict": "pass", "reason": "", "ran_at": "t",
                              "cases": cases})[-1] == 1
    # A case the router could not serve is not benched again here: it is an unknown, retried after RETRY_S.
    unserved = [{**c, "passed": False, "error": "router_request_failed"} if c["case"] == "greeting" else c
                for c in first]
    asked.clear()
    slot.rerun_failed([c for c in unserved if c["case"] == "greeting"], events[2:], bench(True))
    assert asked == []


def test_a_sandbox_that_cannot_start_keeps_its_system_error_code_in_the_run_record():
    """A lead run stopped at the sandbox probe with EACCES, but the kept warning dropped the code: the cause was unseen."""
    from krepis.agent_slot import job
    line = ('{"level": 50, "event": "bash_sandbox_unavailable", "step": "probe", "exit": null, "reason": "other", '
            '"error": "unexpected_error", "name": "Error", "code": "EACCES", "msg": "free text", '
            '"unmatched": "free text"}\n'
            '{"level": 40, "event": "lead_silent", "code": "not a token", "name": 3, "exit": "1"}')
    assert job.agens_warnings(line) == [{"event": "bash_sandbox_unavailable", "error": "unexpected_error",
                                        "reason": "other", "step": "probe", "code": "EACCES", "name": "Error",
                                        "exit": None}, {"event": "lead_silent"}]


def _agens_folder(tmp_path, settings, deployment):
    document = config_document(settings, deployment)
    document["layout"] = {"agents_dir": "host"}
    document["deploy"]["source"]["config"] = "host/config.yaml"
    folder = tmp_path / "host"
    (folder / AGENT).mkdir(parents=True)
    config = folder / "config.yaml"
    config.write_text(yaml.safe_dump(document))
    (folder / "agent_defaults.yaml").write_text(
        "image: {policies: [host/policies.md]}\n"
        "slot:\n  config: host/{agent}/agens-config.json\n"
        "  prompts: [{case: hello, kind: talk, text: Hello}]\n"
        "live:\n  lead_brief: host/lead-brief.md\n")
    (folder / "agens-defaults.json").write_text(json.dumps({
        "health_path": "/var/lib/example/health.json",
        "bash": {"workdir": "/work", "timeout_s": 5},
    }))
    agens = {
        "workspace": "T1", "app": "A1", "bot_user": "U1", "users": ["U1"], "channels": ["C1"],
        "state_path": "/var/lib/example/state.db",
        "router": {"base_url": "https://example.com/v1", "key_env": "ROUTER_KEY", "models": ["example-model"]},
        "model_picker": {"choosers": ["U1"], "models": ["example-model"]},
        "thread_history": {"max_messages": 50, "max_chars": 40000},
        "slack": {"bot_token_env": "SLACK_BOT_TOKEN", "app_token_env": "SLACK_APP_TOKEN"},
        "health_path": "/var/lib/example/health.json",
        "bash": {"workdir": "/work", "timeout_s": 5},
        "approvals": {"approvers": ["U1"], "repos": ["example/repo"], "outbox_path": "/work/proposals",
                      "expire_minutes": 1440},
        "jobs": {"sweep": {"channel": "C1", "teammates": ["U1"], "timeout_s": 240,
                           "bash": {"max_steps": 30}}},
        "leads": {"tracks": [{"runner": "api", "repo": "example/repo", "number": 1}],
                  "authors": ["U1"], "silent_minutes": 240, "max_live": 2,
                  "run": {"model": "example-model", "timeout_s": 900, "max_steps": 10}},
        "reminders": {}, "reply_deadline_s": 900, "reply_max_words": 150,
        "wiki": {"author": AGENT, "notes_bytes": 8192},
        "reports": {"link_base": "https://example.com/reports", "max_words": 900},
    }
    (folder / AGENT / "agent.yaml").write_text(f"name: {AGENT}\n")
    (folder / AGENT / "agens-config.json").write_text(json.dumps(agens))
    return config
