"""krepis.model_probe: grading, per-kind probing and the record, all offline."""
from types import SimpleNamespace

import pytest

from krepis import model_probe as mp
from krepis import router
from krepis.llm import BudgetExhaustedError
from krepis.llm_config import ModelSpec

THINKING = {"wire": "openai", "default": "high", "levels": ["low", "medium", "high"],
            "params": {"low": {"reasoning_effort": "low"}, "medium": {"reasoning_effort": "medium"},
                       "high": {"reasoning_effort": "high"}},
            "source": "https://example.invalid/thinking"}


def _result(text, output_tokens=3, reasoning=0, level="medium"):
    # A short reply with no reasoning must not satisfy the hidden-thinking heuristic.
    usage = SimpleNamespace(output_tokens=output_tokens, reasoning_tokens=reasoning)
    return SimpleNamespace(text=text, model="served", usage=usage, thinking_level=level)


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


@pytest.mark.parametrize("text,finish,want", [
    ("391", None, ("ok", None)),
    ("The answer is 391.", None, ("ok", None)),
    ("", "length", ("fail", "thinking_ate_output")),
    ("  ", "stop", ("fail", "empty_answer")),
    ("390", None, ("fail", "wrong_answer")),
])
def test_grade_text(text, finish, want):
    assert mp.grade_text(text, finish_reason=finish) == want


def test_every_fail_reason_is_declared():
    assert {"thinking_ate_output", "empty_answer", "wrong_answer", "stream_broken"} <= set(mp.REASONS)


def _spec(thinking_levels=None, streaming=True):
    return ModelSpec(provider="deepseek", model="m", base_url="http://127.0.0.1:8990", api_key_env="X",
                     max_tokens=8192, thinking_levels=thinking_levels, supports_streaming=streaming,
                     registry_id="m1")


def test_thinking_model_is_called_buffered_and_streamed_on_its_own_budget(monkeypatch):
    monkeypatch.setattr(router, "resolve_model_spec", lambda mid, exec_context: (_spec(THINKING), {}))
    client = FakeClient([_result("391", reasoning=120), _result("391", reasoning=90)])
    got = mp.probe_api_model("m1", {}, exec_context="ec2", client_factory=lambda s: client)
    assert got.status == "ok" and got.thinking == "observed" and got.thinking_level == "medium"
    assert [c["stream"] for c in client.calls] == [False, True]
    assert all(c["max_tokens"] == 8192 for c in client.calls)


def test_thinking_that_ate_the_answer_fails_with_its_reason(monkeypatch):
    monkeypatch.setattr(router, "resolve_model_spec", lambda mid, exec_context: (_spec(THINKING), {}))
    client = FakeClient([BudgetExhaustedError("spent on reasoning"), _result("391", reasoning=5)])
    got = mp.probe_api_model("m1", {}, exec_context="ec2", client_factory=lambda s: client)
    assert (got.status, got.reason) == ("fail", "thinking_ate_output")


def test_a_stream_that_raises_is_a_broken_stream(monkeypatch):
    monkeypatch.setattr(router, "resolve_model_spec", lambda mid, exec_context: (_spec(THINKING), {}))
    client = FakeClient([_result("391", reasoning=5), ValueError("bad frame")])
    got = mp.probe_api_model("m1", {}, exec_context="ec2", client_factory=lambda s: client)
    assert (got.status, got.reason) == ("fail", "stream_broken")


def test_a_call_that_raises_names_its_exception_class_not_its_message(monkeypatch):
    # The first box run read "call_failed" on all 22 models: the box venv held
    # no `openai` SDK, so every OpenAI-wire call raised ModuleNotFoundError and
    # the record could not tell that from 22 provider outages.
    monkeypatch.setattr(router, "resolve_model_spec", lambda mid, exec_context: (_spec(THINKING), {}))
    client = FakeClient([ModuleNotFoundError("No module named 'openai'"),
                         ModuleNotFoundError("No module named 'openai'")])
    got = mp.probe_api_model("m1", {}, exec_context="ec2", client_factory=lambda s: client)
    assert (got.status, got.reason) == ("fail", "dependency_unavailable")
    assert got.detail == ("buffered: dependency_unavailable (ModuleNotFoundError), "
                          "stream: dependency_unavailable (ModuleNotFoundError)")
    assert "openai" not in got.detail
    finding = mp.build_record([got])["findings"][0]["detail"]
    assert finding == f"fail: dependency_unavailable [{got.detail}]"


def test_declared_thinking_never_reported_is_not_observed_not_failed(monkeypatch):
    monkeypatch.setattr(router, "resolve_model_spec", lambda mid, exec_context: (_spec(THINKING), {}))
    client = FakeClient([_result("391"), _result("391"), _result("401")])
    got = mp.probe_api_model("m1", {}, exec_context="ec2", client_factory=lambda s: client)
    assert (got.status, got.thinking) == ("ok", "not_observed")
    assert len(client.calls) == 3


@pytest.mark.parametrize("streaming", [False, True], ids=["buffered-only", "streaming"])
@pytest.mark.parametrize("follow", [
    pytest.param(_result("401", output_tokens=3, reasoning=300), id="reasoning-tokens"),
    pytest.param(_result("401", output_tokens=500), id="long-output"),
    pytest.param(_result("401"), id="short-output"),
    pytest.param(_result("12"), id="wrong-answer"),
    pytest.param(_result(""), id="empty-answer"),
    pytest.param(TimeoutError("private provider text about sk-abcdef"), id="timeout"),
])
def test_a_model_that_answers_an_easy_question_without_thinking_is_reported_every_day(
        monkeypatch, streaming, follow):
    monkeypatch.setattr(router, "resolve_model_spec", lambda mid, exec_context: (_spec(THINKING, streaming), {}))
    graded_calls = 2 if streaming else 1
    # Graded replies with no thinking, then the one follow-up.
    client = FakeClient([_result("391", output_tokens=3)] * graded_calls + [follow])
    got = mp.probe_api_model("m1", {}, exec_context="ec2", client_factory=lambda s: client)

    assert len(client.calls) == graded_calls + 1, "exactly one extra call after the quiet graded ones"
    extra = client.calls[-1]
    assert extra["system"] == mp.STEPS_SYSTEM and extra["user_content"] == mp.STEPS_USER
    assert extra["stream"] is False and extra["max_tokens"] == 8192 and extra["cache_system"] is False
    assert extra is not client.calls[0] and extra["system"] != mp.PROMPT_SYSTEM

    assert (got.status, got.reason) == ("ok", None)
    steps = got.calls[-1]
    assert len(got.calls) == graded_calls + 1
    assert steps["question"] == "steps"
    assert isinstance(steps["elapsed_ms"], int) and steps["elapsed_ms"] >= 0
    if isinstance(follow, TimeoutError):
        assert steps["detail"] == "steps: call_timeout"
        assert "private provider text" not in str(got.calls) and "private provider text" not in got.detail
        assert got.thinking == "not_observed"
    else:
        assert steps["output_tokens"] == follow.usage.output_tokens
        assert steps["reasoning_tokens"] == follow.usage.reasoning_tokens
        want = "observed" if (
            follow.usage.reasoning_tokens > 0
            or follow.usage.output_tokens > len(follow.text.encode("utf-8")) + 16) else "not_observed"
        assert got.thinking == want


def test_the_thinking_threshold_is_strict_utf8_bytes(monkeypatch):
    monkeypatch.setattr(router, "resolve_model_spec", lambda mid, exec_context: (_spec(THINKING, False), {}))

    def probe(follow):
        client = FakeClient([_result("391", output_tokens=3), follow])
        return mp.probe_api_model("m1", {}, exec_context="ec2", client_factory=lambda s: client)

    text = "401"
    budget = len(text.encode("utf-8")) + 16
    assert probe(_result(text, output_tokens=budget)).thinking == "not_observed", "equality is not thinking"
    assert probe(_result(text, output_tokens=budget + 1)).thinking == "observed"
    multibyte = "四零一"  # 9 UTF-8 bytes, 3 characters
    assert probe(_result(multibyte, output_tokens=len(multibyte) + 16)).thinking == "not_observed"
    assert probe(_result(multibyte, output_tokens=len(multibyte.encode("utf-8")) + 17)).thinking == "observed"


def test_no_follow_up_for_undeclared_models_failed_calls_or_thinking_already_seen(monkeypatch):
    # A streaming row is still asked twice (buffered and streamed); neither call is a follow-up.
    monkeypatch.setattr(router, "resolve_model_spec", lambda mid, exec_context: (_spec(), {}))
    client = FakeClient([_result("391", output_tokens=3, level="default")] * 2)
    mp.probe_api_model("m1", {}, exec_context="ec2", client_factory=lambda s: client)
    assert [c["stream"] for c in client.calls] == [False, True]
    assert all(c["user_content"] == mp.PROMPT_USER for c in client.calls)

    monkeypatch.setattr(router, "resolve_model_spec", lambda mid, exec_context: (_spec(THINKING, False), {}))
    client = FakeClient([_result("390", output_tokens=3)])
    got = mp.probe_api_model("m1", {}, exec_context="ec2", client_factory=lambda s: client)
    assert len(client.calls) == 1 and (got.status, got.reason) == ("fail", "wrong_answer")
    assert got.thinking == "not_observed"

    client = FakeClient([_result("391", output_tokens=3, reasoning=20)])
    got = mp.probe_api_model("m1", {}, exec_context="ec2", client_factory=lambda s: client)
    assert len(client.calls) == 1 and got.thinking == "observed"


def test_follow_up_tokens_and_time_enter_the_existing_sums(monkeypatch):
    import krepis.router_probes.model_probe_host as host

    monkeypatch.setattr(router, "resolve_model_spec", lambda mid, exec_context: (_spec(THINKING, False), {}))
    client = FakeClient([_result("391", output_tokens=3), _result("401", output_tokens=500)])
    got = mp.probe_api_model("m1", {}, exec_context="ec2", client_factory=lambda s: client)
    rows = host.store_rows(mp.build_record([got])["results"], run_id="ec2/cycle",
                           ran_at="2026-01-01T00:00:00+00:00", context="ec2")
    assert len(rows) == 1, "one row per model, as before"
    row = rows[0]
    assert len(row) == 14, "the table keeps its shape"
    assert row[8] == 2, "both calls are counted"
    assert row[9] == sum(int(c["reasoning_tokens"]) for c in got.calls) == 0
    assert row[10] == 503
    assert row[11] == sum(int(c["elapsed_ms"]) for c in got.calls)


def test_undeclared_model_is_called_once(monkeypatch):
    # No thinking levels and no streaming: one buffered call and nothing else.
    monkeypatch.setattr(router, "resolve_model_spec", lambda mid, exec_context: (_spec(streaming=False), {}))
    client = FakeClient([_result("391", level="default")])
    got = mp.probe_api_model("m1", {}, exec_context="ec2", client_factory=lambda s: client)
    assert got.status == "ok" and got.thinking == "not_declared" and len(client.calls) == 1
    assert client.calls[0]["stream"] is False


def test_a_streaming_model_without_thinking_levels_is_asked_twice(monkeypatch):
    # The thinking levels no longer decide the modes: the streaming flag does.
    monkeypatch.setattr(router, "resolve_model_spec", lambda mid, exec_context: (_spec(), {}))
    client = FakeClient([_result("391", level="default")] * 2)
    got = mp.probe_api_model("m1", {}, exec_context="ec2", client_factory=lambda s: client)
    assert got.status == "ok" and got.thinking == "not_declared"
    assert [c["stream"] for c in client.calls] == [False, True]
    assert [c["stream"] for c in got.calls] == [False, True], "no follow-up for a row that declares no thinking"


def test_a_wrong_streaming_flag_of_a_model_without_thinking_levels_is_never_seen(monkeypatch):
    # streaming: true, no thinking levels. The buffered call answers and the
    # streamed one raises: with one buffered call only, that broken flag stays
    # hidden until a caller that streams is routed to the row.
    monkeypatch.setattr(router, "resolve_model_spec", lambda mid, exec_context: (_spec(), {}))
    client = FakeClient([_result("391", level="default"), ValueError("bad frame")])
    got = mp.probe_api_model("m1", {}, exec_context="ec2", client_factory=lambda s: client)
    assert (got.status, got.reason) == ("fail", "stream_broken")
    assert got.detail.startswith("stream:")
    assert got.thinking == "not_declared"
    assert [c["stream"] for c in client.calls] == [False, True]


def test_native_egress_row_resolves_through_the_native_spec(monkeypatch):
    seen = []
    monkeypatch.setattr(router, "resolve_native_egress_spec",
                        lambda mid, exec_context: seen.append(mid) or (_spec(), {}))
    client = FakeClient([_result("391")])
    mp.probe_api_model("n1", {"native_egress": True}, exec_context="ec2", client_factory=lambda s: client)
    assert seen == ["n1"]


def test_unreachable_proxy_is_unavailable_not_proven(monkeypatch):
    def down(mid, exec_context):
        raise RuntimeError("native egress proxy unavailable; no fallback")
    monkeypatch.setattr(router, "resolve_native_egress_spec", down)
    got = mp.probe_api_model("n1", {"native_egress": True}, exec_context="ec2", client_factory=None)
    assert got.status == "unavailable"


def test_refused_resolution_is_a_failure(monkeypatch):
    def refuse(mid, exec_context):
        raise ValueError("not admissible")
    monkeypatch.setattr(router, "resolve_model_spec", refuse)
    got = mp.probe_api_model("m1", {}, exec_context="ec2")
    assert (got.status, got.reason) == ("fail", "resolve_failed")


@pytest.mark.parametrize("argv,stdout,want", [
    (["claude", "-p"], b"391\n", "391\n"),
    (["cursor-agent", "-p", "--output-format", "json"], b'{"result": "391"}', "391"),
    (["cursor-agent", "-p", "--output-format", "json"], b"not json", None),
    (["cursor-agent", "-p", "--output-format", "json"], b'{"type": "error"}', None),
])
def test_agent_answer_text(argv, stdout, want):
    assert mp.agent_answer_text(argv, stdout) == want


def test_the_probe_command_reads_its_prompt_and_returns_its_output():
    import sys

    assert mp.run_cli([sys.executable, "-c", "import sys; sys.stdout.write(sys.stdin.read())"],
                      b"hello") == b"hello"


def test_agent_prompt_travels_on_the_declared_channel(monkeypatch):
    answers = {"a-stdin": {"argv": ["cli", "-p"], "prompt": "stdin"},
               "a-arg": {"argv": ["cli", "--output-format", "json"], "prompt": "arg"}}
    monkeypatch.setattr(router, "resolve_agent_structured", lambda name: answers[name])
    runs = []

    def run(argv, stdin, deadline):
        runs.append((argv, stdin))
        return b'{"result": "391"}' if "json" in argv else b"391"

    assert mp.probe_agent("a-stdin", run=run).status == "ok"
    assert mp.probe_agent("a-arg", run=run).status == "ok"
    assert runs[0][0] == ["cli", "-p"] and mp.PROMPT_USER.encode() in runs[0][1]
    assert runs[1][0][-1].endswith(mp.PROMPT_USER) and runs[1][1] == b""


def test_missing_cli_is_unavailable_and_failed_cli_is_a_failure(monkeypatch):
    monkeypatch.setattr(router, "resolve_agent_structured", lambda name: {"argv": ["cli"], "prompt": "stdin"})

    def missing(argv, stdin, deadline):
        raise FileNotFoundError("cli")

    def failing(argv, stdin, deadline):
        raise RuntimeError("native execution failed: exit 1")

    assert mp.probe_agent("a", run=missing).status == "unavailable"
    got = mp.probe_agent("a", run=failing)
    assert (got.status, got.reason) == ("fail", "agent_failed")


def test_probe_all_selects_active_reachable_rows_and_agents(monkeypatch):
    models = {
        "live": {"status": "active", "reachable_from": ["ec2"]},
        "laptop-only": {"status": "active", "reachable_from": ["laptop"]},
        "gone": {"status": "deprecated"},
        "drill": {"status": "active", "chaos_probe": True},
    }
    registry = SimpleNamespace(models=models, doc={"agent_registry": {}})
    agents = SimpleNamespace(agents={"cli-a": {"status": "active"}, "cli-b": {"status": "unavailable"}})
    monkeypatch.setattr("krepis.model_registry.load_agents", lambda reg: agents)
    def api(mid, entry, exec_context):
        return mp.ProbeResult(id=mid, kind="api", billing="api", status="ok")
    def agent(aid):
        return mp.ProbeResult(id=aid, kind="agent", billing="subscription", status="ok")
    got = {r.id: r.status for r in mp.probe_all(registry, exec_context="ec2", api=api, agent=agent)}
    assert got == {"live": "ok", "laptop-only": "skipped", "cli-a": "ok", "drill": "skipped"}
    only_api = mp.probe_all(registry, exec_context="ec2", api=api, agent=agent, kinds=("api",))
    assert {r.id for r in only_api} == {"live", "laptop-only", "drill"}
    only_agents = mp.probe_all(registry, exec_context="ec2", api=api, agent=agent, kinds=("agent",))
    assert {r.id for r in only_agents} == {"cli-a"}


def test_record_status_and_findings():
    ok = mp.ProbeResult(id="a", kind="api", billing="api", status="ok", thinking="observed", calls=[{"status": "ok"}])
    quiet = mp.ProbeResult(id="b", kind="api", billing="api", status="ok", thinking="not_observed", calls=[{"status": "ok"}])
    bad = mp.ProbeResult(id="c", kind="api", billing="api", status="fail", reason="wrong_answer")
    assert mp.build_record([ok])["status"] == "ok"
    assert mp.build_record([ok, quiet])["status"] == "attention"
    record = mp.build_record([ok, quiet, bad], ran_at="2026-12-10T00:00:00+00:00")
    assert record["status"] == "error" and record["check_id"] == mp.CHECK_ID
    assert "c (wrong_answer)" in record["summary"]
    assert {f["key"] for f in record["findings"]} == {"b", "c"}
    assert mp.build_record([])["status"] == "error"


def test_main_refuses_without_live(tmp_path):
    assert mp.main(["--out", str(tmp_path / "r.json")]) == 2
    assert not (tmp_path / "r.json").exists()


def test_a_refused_call_records_its_status_and_no_provider_text(monkeypatch):
    from krepis.llm_errors import PermanentContractError
    monkeypatch.setattr(router, "resolve_model_spec", lambda mid, exec_context: (_spec(), {}))
    secret = "sk-" + "a" * 40
    exc = PermanentContractError("missing upstream header api_key=" + secret + " " + "x" * 250,
                                 status_code=400)
    got = mp.probe_api_model("m1", {}, exec_context="ec2",
                             client_factory=lambda s: FakeClient([exc]))
    call = got.calls[0]
    assert call["http_status"] == 400
    record = str(mp.build_record([got]))
    assert secret not in record and "upstream header" not in record
    assert "HTTP 400" in got.detail


@pytest.mark.parametrize("status,reason", [
    (400, "invalid_request"), (401, "authentication_required"),
    (402, "payment_required"), (403, "permission_denied"),
    (404, "model_not_found"), (408, "call_timeout"),
    (429, "rate_limited"), (500, "upstream_server_error"),
    (502, "upstream_server_error"),
])
def test_http_failure_has_a_fixed_reason_in_both_modes(monkeypatch, status, reason):
    class Failure(Exception):
        status_code = status
    monkeypatch.setattr(router, "resolve_model_spec", lambda mid, exec_context: (_spec(THINKING), {}))
    got = mp.probe_api_model("m1", {}, exec_context="ec2",
                            client_factory=lambda s: FakeClient([Failure("private upstream text")] * 2))
    assert got.reason == reason
    assert got.status == ("unavailable" if reason == "payment_required" else "fail")
    assert all(c["reason"] == reason and c["http_status"] == status for c in got.calls)
    assert reason in mp.REASONS


@pytest.mark.parametrize("message,status,reason", [
    pytest.param(
        "litellm.RateLimitError: OpenAIException - Error code: 402. "
        "Your prepayment credits are depleted.",
        "unavailable", "payment_required", id="wrapped-prepayment",
    ),
    pytest.param(
        "Insufficient balance or no resource package. Please recharge.",
        "unavailable", "payment_required", id="insufficient-balance",
    ),
    pytest.param(
        "The service may be temporarily overloaded, please try again later.",
        "fail", "rate_limited", id="overload",
    ),
    pytest.param(
        "Too many requests for model-402. Error doing the fallback: "
        "Your prepayment credits are depleted.",
        "fail", "rate_limited", id="overload-with-unfunded-fallback",
    ),
])
def test_probe_grades_429_from_the_primary_provider_once(monkeypatch, message, status, reason):
    import httpx
    import openai

    openai_client = openai.OpenAI
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(
            429, headers={"retry-after-ms": "1"},
            json={"error": {"message": message, "type": "throttling_error", "code": "429"}},
        )

    def make_client(**kwargs):
        return openai_client(http_client=httpx.Client(transport=httpx.MockTransport(respond)), **kwargs)

    monkeypatch.setattr(openai, "OpenAI", make_client)
    monkeypatch.setenv("X", "test-key")
    # No streaming declared, so exactly one call: this control counts requests.
    monkeypatch.setattr(router, "resolve_model_spec", lambda mid, exec_context: (_spec(streaming=False), {}))
    got = mp.probe_api_model("m1", {}, exec_context="ec2")

    assert (got.status, got.reason) == (status, reason)
    assert got.calls[0]["http_status"] == 429
    assert mp.build_record([got])["status"] == ("attention" if status == "unavailable" else "error")
    assert len(requests) == 1


def test_payment_required_is_a_known_state_not_a_failure(monkeypatch):
    class OutOfCredit(Exception):
        status_code = 402
    monkeypatch.setattr(router, "resolve_model_spec", lambda mid, exec_context: (_spec(THINKING), {}))
    got = mp.probe_api_model("m1", {}, exec_context="ec2",
                             client_factory=lambda s: FakeClient([OutOfCredit("credits depleted")] * 2))
    record = mp.build_record([got])
    assert (got.status, got.reason) == ("unavailable", "payment_required")
    assert record["status"] == "attention" and record["results"][0]["call_ok"] is False
    assert record["results"][0]["outcome"] == "payment_required"
    mixed = mp.probe_api_model("m2", {}, exec_context="ec2",
                               client_factory=lambda s: FakeClient([OutOfCredit("x"), _result("390")]))
    assert mixed.status == "fail"


def test_client_initialization_failure_does_not_escape_the_model_probe(monkeypatch):
    monkeypatch.setattr(router, "resolve_model_spec", lambda mid, exec_context: (_spec(), {}))
    def missing(spec):
        raise ModuleNotFoundError("private local path")
    got = mp.probe_api_model("m1", {}, exec_context="ec2", client_factory=missing)
    assert (got.status, got.reason) == ("unavailable", "dependency_unavailable")
    assert "private local path" not in got.detail


def test_all_non_success_rows_have_fixed_reasons(monkeypatch):
    def down(mid, exec_context):
        raise ConnectionError("private endpoint")
    monkeypatch.setattr(router, "resolve_model_spec", down)
    got = mp.probe_api_model("m1", {}, exec_context="ec2")
    assert got.reason == "route_unavailable"
    registry = SimpleNamespace(models={
        "remote": {"status": "active", "reachable_from": ["laptop"]},
        "synthetic": {"status": "active", "chaos_probe": True},
    }, doc={})
    results = mp.probe_all(registry, exec_context="ec2")
    assert {r.id: r.reason for r in results} == {
        "remote": "context_unreachable", "synthetic": "synthetic_target"}


def test_one_broken_probe_does_not_erase_the_other_targets():
    registry = SimpleNamespace(models={"bad": {}, "good": {}}, doc={})
    def api(mid, entry, exec_context):
        if mid == "bad":
            raise ValueError("private bad configuration")
        return mp.ProbeResult(id=mid, kind="api", billing="api", status="ok",
                              calls=[{"status": "ok"}])
    results = mp.probe_all(registry, exec_context="ec2", api=api)
    assert {r.id: r.reason for r in results} == {"bad": "probe_error", "good": None}


def test_record_needs_call_evidence_and_emits_an_outcome_for_every_row():
    results = [
        mp.ProbeResult("good", "api", "api", "ok", calls=[{"status": "ok"}]),
        mp.ProbeResult("missing", "api", "api", "ok"),
        mp.ProbeResult("down", "api", "api", "unavailable"),
        mp.ProbeResult("skipped", "agent", "subscription", "skipped"),
    ]
    record = mp.build_record(results)
    rows = {r["id"]: r for r in record["results"]}
    assert rows["good"]["call_ok"] is True and rows["good"]["outcome"] == "call_ok"
    assert rows["missing"]["status"] == "unavailable"
    assert rows["missing"]["reason"] == "probe_not_run"
    for key in ("missing", "down", "skipped"):
        assert rows[key]["call_ok"] is False and rows[key]["outcome"] in mp.REASONS
    assert record["status"] == "attention"
