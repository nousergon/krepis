"""Hourly live evaluations, independent of the swap verdict."""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from krepis.agent_slot import context, failure_page, questions, slot, swap
from krepis.agent_slot.publish_agens_health import load_builder
from tests import test_agent_slot as sample
from tests.test_agent_slot_maintenance import stop_post

settings = sample.settings
deployment = sample.deployment
candidate = sample.candidate
AGENT = sample.AGENT
BASE = f"agent-questions-{AGENT}"
CONTAINER_ID = "a" * 64
PROMPT = {"id": "today", "question": "What changed?"}
ANSWER = {**PROMPT, "reply": "Private reply", "seconds": 1.5, "steps": 2, "error": None}
START = '{"level":30,"event":"eval_start","msg":"PRIVATE"}'
END = '{"level":30,"event":"eval_done"}'


class Store(sample.ObjectStore):
    def get_object(self, *, Bucket, Key):
        from botocore.exceptions import ClientError

        if (Bucket, Key) not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        return super().get_object(Bucket=Bucket, Key=Key)


@pytest.fixture
def host(settings, deployment):
    root = Path(deployment.root)
    store = Store()

    class Host:
        objects = store.objects
        calls = []
        output = json.dumps([ANSWER])
        code = 0

        def install(self, digit="b", model="first", role="brief", policy=None, prompts=(PROMPT,)):
            self.digest = "sha256:" + digit * 64
            inputs = {"@image": self.digest, "model": model, "role": role, "policy": policy or ""}
            release = "rel:" + context.inputs_sha256({context.QUESTIONS: json.dumps(prompts).encode()}, inputs)
            folder = swap.release_dir(root, release)
            files = folder / "role"
            files.mkdir(parents=True, exist_ok=True)
            (files / "CONTEXT.md").write_text(role)
            if policy:
                (files / "pinned-policies.md").write_text(policy)
            (files / context.QUESTIONS).write_text(json.dumps(prompts))
            config = slot.pin_role({"router": {"model": model}}, files)
            swap.atomic_json(folder / "config.json", config)
            swap.atomic_json(root / "pointer.json", {"current": release, "current_digest": self.digest, "pending": False})

        def command(self, argv, *, timeout):
            self.calls.append(argv)
            if argv[1] == "container":
                return subprocess.CompletedProcess(argv, 0, f'{CONTAINER_ID}\t{self.digest}\t["agens"]')
            if self.code == -1:
                raise subprocess.TimeoutExpired(argv, timeout, output="PRIVATE")
            return subprocess.CompletedProcess(argv, self.code, self.output)

        def run(self):
            return questions.run(settings=settings, deployment=deployment, command=self.command, agent=AGENT,
                                 s3=store, build=load_builder(), now=datetime.now(timezone.utc))

        def read(self, name):
            return json.loads(store.objects[settings.bucket, settings.check_path(f"{BASE}/{name}.json")])

    host = Host()
    host.install()
    return host


def test_questions_wait_for_the_first_live_release_with_staged_questions(host, deployment):
    root = Path(deployment.root)

    def assert_deferred():
        status, event = host.run()
        assert status == 0 and event["outcome"] == "busy"
        assert not host.calls and not host.objects
        assert not (root / "questions-attempts.json").exists()

    root.rename(root.with_suffix(".saved"))
    assert_deferred()
    root.mkdir()
    assert_deferred()
    host.install()
    pointer = swap.read_pointer(root)
    (swap.release_dir(root, pointer["current"]) / "role" / context.QUESTIONS).unlink()
    assert_deferred()
    host.install("c")
    assert host.run()[1]["outcome"] == "evaluated"


def test_staged_questions_with_missing_config_fail_instead_of_deferring(host, deployment):
    root = Path(deployment.root)
    (swap.release_dir(root, swap.read_pointer(root)["current"]) / "config.json").unlink()
    status, event = host.run()
    assert (status, event["failure_stage"]) == (1, "release")
    assert not host.calls


def test_rolled_back_release_records_only_the_first_router_model(host, deployment):
    root = Path(deployment.root)
    folder = swap.release_dir(root, swap.read_pointer(root)["current"])
    config = slot.pin_role({"router": {"models": ["old", "second"]}}, folder / "role")
    swap.atomic_json(folder / "config.json", config)
    assert host.run()[0] == 0
    assert host.read("rows")["rows"][0]["version"]["model"] == "old"


@pytest.mark.parametrize("router", [{}, {"model": ""}, {"models": []}, {"models": [None, "second"]}])
def test_questions_refuse_a_missing_router_model(host, deployment, router):
    root = Path(deployment.root)
    pointer = swap.read_pointer(root)
    folder = swap.release_dir(root, pointer["current"])
    swap.atomic_json(folder / "config.json", {"router": router})
    with pytest.raises(ValueError, match="^missing router model$"):
        questions.version(root, pointer)


def test_unchanged_agent_refreshes_the_check_without_a_second_model_call(host, deployment):
    assert host.run()[0] == 0
    assert host.calls[-1] == ["podman", "exec", CONTAINER_ID, "agens", "eval", "--config", deployment.config_target,
                              "--questions", f"{slot.ROLE_DIR}/{context.QUESTIONS}", "--results", "/dev/stdout",
                              "--replies", "--models", "first"]
    host.calls.clear()
    assert host.run()[1]["outcome"] == "unchanged"
    assert not host.calls
    assert host.read("latest")["status"] == "ok"
    assert host.read("rows")["rows"][0]["questions"] == [ANSWER]


@pytest.mark.parametrize("format_name", ["array", "document", "jsonl"])
def test_agens_logs_on_stdout_do_not_discard_eval_replies(host, format_name):
    other = {"id": "other", "question": "More?"}
    host.install(prompts=[PROMPT, other])
    answers = [ANSWER, {**ANSWER, **other}]
    if format_name == "jsonl":
        output = '\n{"level":40,"event":"eval_retry"}\n'.join(map(json.dumps, answers))
    else:
        output = json.dumps(answers if format_name == "array" else {"results": answers}, indent=2)
    host.output = f"{START}\n{output}\n{END}\n"
    assert host.run()[1]["outcome"] == "evaluated"
    assert host.read("rows")["rows"][0]["questions"] == answers


def test_swap_keeps_old_answers_but_judges_the_new_digest_separately(host):
    assert host.run()[0] == 0
    old = host.read("rows")["rows"][0]
    host.install("c")
    assert host.run()[0] == 0
    latest, previous = host.read("rows")["rows"]
    assert previous == old and latest["version"]["image_digest"] == host.digest


def test_model_brief_policies_and_questions_invalidate_answers_and_only_ten_runs_stay(host):
    for changes in [{}, {"role": "new"}, {"policy": "rules", "role": "new"},
                    {"prompts": [{**PROMPT, "extra": True}], "role": "new", "policy": "rules"}]:
        host.install(**changes)
        assert host.run()[1]["outcome"] == "evaluated"
    for n in range(11):
        host.install(model=str(n))
        assert host.run()[0] == 0
    assert [r["version"]["model"] for r in host.read("rows")["rows"]] == list(map(str, range(10, 0, -1)))


def test_missing_reply_is_attention_without_changing_the_swap_or_retrying(host, deployment):
    pointer = Path(deployment.root) / "pointer.json"
    before = pointer.read_bytes()
    host.output = json.dumps({**ANSWER, "reply": None, "error": "timeout"})
    assert host.run()[0] == 0
    assert host.run()[1]["outcome"] == "unchanged"
    assert host.read("latest")["status"] == "attention"
    assert host.read("rows")["rows"][0]["questions"][0]["error"] == "timeout"
    assert host.read("latest")["findings"] == [{"key": "unanswered", "detail": PROMPT["id"]}]
    assert pointer.read_bytes() == before


@pytest.mark.parametrize("code", [-1, 1])
def test_timed_out_or_failed_eval_preserves_answers_and_stops_after_three_tries(host, code):
    assert host.run()[0] == 0
    before = host.read("rows")
    host.install("c")
    host.code = code
    host.calls.clear()
    for stage in ["container"] * 3 + ["attempts_exhausted"]:
        status, event = host.run()
        assert status and "PRIVATE" not in str(event)
        assert event["failure_stage"] == stage
        assert host.read("rows") == before
    assert sum(call[1] == "exec" for call in host.calls) == 3
    host.code = 0
    host.install("d")
    assert host.run()[0] == 0


@pytest.mark.parametrize(("prompts", "output"), [
    ([PROMPT], "[]"), ([PROMPT], "PRIVATE"), ([PROMPT], json.dumps([ANSWER, ANSWER])),
    ([PROMPT], json.dumps({k: v for k, v in ANSWER.items() if k != "reply"})),
    ([PROMPT, {"id": "other", "question": "More?"}], json.dumps([ANSWER])),
    ([PROMPT], f"{START}\n{END}"),
    ([PROMPT], f"{START}\n{json.dumps(ANSWER)}\n{json.dumps(ANSWER)}\n{END}"),
    ([PROMPT, {"id": "other", "question": "More?"}], f"{START}\n{json.dumps(ANSWER)}\n{END}"),
    ([PROMPT], f"{START}\n{json.dumps(ANSWER)}\nPRIVATE\n{END}"),
])
def test_broken_partial_or_replyless_output_cannot_replace_the_last_record(host, prompts, output):
    assert host.run()[0] == 0
    before = host.read("rows")
    host.install("d", prompts=prompts)
    host.output = output
    status, event = host.run()
    assert status and "PRIVATE" not in str(event)
    assert event["failure_stage"] == "answers"
    assert host.read("rows") == before


@pytest.mark.parametrize("shared", [True, False])
def test_dispatch_or_swap_defers_questions_without_spending_an_attempt(host, deployment, shared):
    with swap.leads_lock(Path(deployment.root), shared=shared):
        assert host.run()[1]["outcome"] == "busy"
    assert not host.calls
    assert host.run()[0] == 0


@pytest.mark.parametrize("step", ["container", "exec"])
@pytest.mark.parametrize("code", [-1, 0, 137])
def test_a_swap_during_the_eval_looks_like_a_failed_agent(host, deployment, step, code):
    """On 2027-01-01 a swap stopped the container two minutes into the questions, and that fired the alert."""
    root = Path(deployment.root)
    command = host.command
    steps = []

    def swapped(argv, *, timeout):
        steps.append(argv[1])
        if argv[1] == step:
            swap.atomic_json(root / "pointer.json", {**swap.read_pointer(root), "pending": True})
            if code == -1:
                raise subprocess.TimeoutExpired(argv, timeout)
            command(argv, timeout=timeout)
            return subprocess.CompletedProcess(argv, code, host.output if step == "exec" else "")
        return command(argv, timeout=timeout)

    host.command = swapped
    status, event = host.run()
    assert (status, event["outcome"]) == (0, "busy")
    assert ("exec" in steps) == (step == "exec"), "a swap before the questions must cost no model call"
    assert not host.objects
    assert json.loads((root / "questions-attempts.json").read_text()) == {}


@pytest.mark.parametrize("enabled", [True, False], ids=["committed-questions", "null-live"])
def test_release_stages_and_enables_questions_only_when_configured(candidate, settings, deployment, tmp_path, enabled):
    from krepis.agent_slot.__main__ import main
    from krepis.agent_slot.deployment import Deployment

    repo, _ = candidate
    folder = repo / "images" / AGENT
    manifest = folder / "agent.yaml"
    live = "{questions: images/assistant/questions.json}" if enabled else "null"
    manifest.write_text(manifest.read_text() + f"live: {live}\n")
    source = folder / "questions.json"
    source.write_text(json.dumps([PROMPT]))
    sample.git(repo, "add", ".")
    sample.git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "questions")
    source.write_text("changed")
    context.stage(repo, sample.git(repo, "rev-parse", "HEAD"), AGENT, tmp_path / "stage", settings.layout,
                  role=sample.ROLE, digest=sample.DIGEST)
    staged = tmp_path / "stage/role" / context.QUESTIONS
    if enabled:
        assert json.loads(staged.read_text()) == [PROMPT]
    else:
        assert not staged.exists()

    release = tmp_path / "release.new"
    config = release / "config/config.yaml"
    (config.parent / AGENT).mkdir(parents=True)
    (config.parent / AGENT / "agent.yaml").write_bytes(manifest.read_bytes())
    document = sample.config_document(settings, deployment)
    document["deploy"]["source"]["config"] = "images/config.yaml"
    document["slot"]["state_root"] = "/var/lib/example-slot"
    document["live"][AGENT]["root"] = f"/var/lib/example-agent/{AGENT}"
    config.write_text(yaml.safe_dump(document))
    units = release / "systemd"
    assert main(["deploy", "--config", str(config), "--render", str(units)]) == 0
    assert (f"{BASE}.timer" in Deployment.load(config).deploy.enable) is enabled
    if not enabled:
        assert not list(units.glob(f"{BASE}.*"))
        return
    assert "OnCalendar=*:0/15" in (units / f"{BASE}.timer").read_text()
    service = (units / f"{BASE}.service").read_text()
    assert "-m krepis.agent_slot.questions" in service and "failure_page questions" in service
    assert failure_page.identity(settings, {}, AGENT, "questions")[:2] == (BASE, 60)


def test_an_unreadable_history_is_never_treated_as_a_first_run(host, monkeypatch):
    monkeypatch.setattr(Store, "get_object", Mock(side_effect=PermissionError("PRIVATE")))
    status, line = host.run()
    assert status and "PRIVATE" not in str(line) and not host.calls
    assert line["failure_stage"] == "history"


@pytest.mark.parametrize("stage", ["prompts", "history", "attempts_invalid", "attempts", "unknown"])
def test_the_log_blames_the_wrong_step_or_shows_what_it_read(host, settings, deployment, monkeypatch, stage):
    root, ledger = Path(deployment.root), Path(deployment.root) / "questions-attempts.json"
    if stage == "prompts":
        host.install(prompts="PRIVATE")
    elif stage == "history":
        host.objects[settings.bucket, settings.check_path(f"{BASE}/rows.json")] = b'{"rows":["PRIVATE"]}'
    elif stage == "attempts_invalid":
        ledger.write_text("PRIVATE")
    elif stage == "attempts":
        ledger.mkdir()
    else:
        (root / swap.LEADS_LOCK).mkdir()
    status, event = host.run()
    assert (status, event["failure_stage"]) == (1, stage)
    assert "PRIVATE" not in str(event) and not host.calls


@pytest.mark.parametrize("step", ["container", "exec"])
@pytest.mark.parametrize("code", [0, 1])
def test_a_pointer_damaged_during_the_eval_is_blamed_on_the_container(host, deployment, step, code):
    command = host.command

    def damaged(argv, *, timeout):
        result = command(argv, timeout=timeout)
        if argv[1] == step:
            (Path(deployment.root) / "pointer.json").write_text("PRIVATE")
            result.returncode = code
        return result

    host.command = damaged
    status, event = host.run()
    assert (status, event["failure_stage"]) == (1, "release") and "PRIVATE" not in str(event)


def test_a_count_that_is_no_number_reads_as_used_up(host, deployment):
    host.code = 1
    assert host.run()[0] == 1
    ledger = Path(deployment.root) / "questions-attempts.json"
    for count, stage in ("3", "attempts_invalid"), (-1, "attempts_invalid"), (True, "attempts_invalid"), (4, "attempts_exhausted"):
        ledger.write_text(json.dumps(dict.fromkeys(json.loads(ledger.read_text()), count)))
        assert host.run()[1]["failure_stage"] == stage


def test_a_failed_envelope_is_repaired_without_repeating_the_eval(host, monkeypatch):
    put = Store.put_object

    def fail_latest(self, **kwargs):
        if kwargs["Key"].endswith("/latest.json"):
            raise OSError("PRIVATE")
        put(self, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Store, "put_object", fail_latest)
        status, event = host.run()
        assert (status, event["failure_stage"]) == (1, "publish")
    host.calls.clear()
    assert host.run()[0] == 0
    assert not host.calls and host.read("latest")["status"] == "ok"


def test_a_killed_eval_replaces_the_old_ok_without_paging(tmp_path, settings, deployment, monkeypatch):
    store = Store()
    check = questions.check_id("worker")
    key = settings.bucket, settings.check_path(f"{check}/latest.json")
    store.objects[key] = b'{"status":"ok"}'
    assert stop_post(tmp_path, settings, deployment, monkeypatch, "questions", store, check) == []
    assert json.loads(store.objects[key])["status"] == "error"
    assert list(store.objects) == [key]


def test_a_kill_during_inspect_counts_and_a_second_start_cannot_overlap(host, monkeypatch):
    def interrupted(argv, *, timeout):
        assert argv[1] == "container"
        assert host.run()[1]["outcome"] == "busy"
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(host, "command", interrupted)
        for _ in range(3):
            with pytest.raises(KeyboardInterrupt):
                host.run()
    assert host.run()[0] == 1
    assert not host.calls


def test_error_text_is_never_saved_or_counted_as_a_successful_answer(host):
    host.output = json.dumps({**ANSWER, "error": "PRIVATE"})
    assert host.run()[0] == 0
    assert host.read("latest")["status"] == "attention"
    assert "PRIVATE" not in str(host.read("rows"))
