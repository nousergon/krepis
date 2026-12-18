"""The Claude CLI runner: one tool-free print turn, success only with served-route evidence."""
import json
from dataclasses import replace

import pytest
from krepis import claude_adapter as m
from krepis.codex_adapter import ServedEvidence
from krepis.native_runners import RUNNERS, for_response_path, for_spec, runner
from krepis.workload_admission import ContentCandidate, ContentRequest

SESSION = "11111111-1111-4111-8111-111111111111"


def lines(*events):
    return "#!/bin/sh\ncat >/dev/null\nprintf '%s\\n' " + " ".join("'" + json.dumps(e) + "'" for e in events) + "\n"


def turn(answer="answer", session=SESSION):
    return lines({"type": "system", "subtype": "init", "session_id": session},
                 {"type": "assistant", "session_id": session,
                  "message": {"content": [{"type": "thinking", "thinking": "t"}, {"type": "text", "text": answer}]}},
                 {"type": "result", "subtype": "success", "is_error": False, "result": answer, "session_id": session})


def setup(tmp_path, program=None, evidence=True, cancelled=lambda: False):
    for name in ("home", "credentials", "work"):
        (tmp_path / name).mkdir(mode=0o700)
    binary = tmp_path / "fixture"
    binary.write_text(program or turn())
    binary.chmod(0o700)
    spec = m.ClaudeSpec(binary=binary, home=tmp_path / "home", credential_home=tmp_path / "credentials",
                        workdir=tmp_path / "work", model="requested-model",
                        egress_url="http://127.0.0.1:8990", upstream_host="api.anthropic.com",
                        adapter_id="native", qualification_ref="qualified-1")

    def lookup(execution_id, thread_id, remaining):
        assert (execution_id, thread_id) == ("e" * 32, SESSION)
        assert 0 < remaining <= 2
        return ServedEvidence(execution_id, thread_id, "native", "qualified-1", "observed-model", "receipt-1") if evidence else None

    adapter = m.ClaudeAdapter(spec, served_evidence=lookup, cancelled=cancelled, session_id=lambda: SESSION)
    request = ContentRequest("req-1", "r1", "conversation", "private", "human", 5, 100, 2, execution_id="e" * 32)
    candidate = ContentCandidate("native", frozenset({"processor"}), "conversation", "content", "subscription", "qualified-1")
    return adapter, request, candidate


def test_answer_requires_observed_model_evidence(tmp_path):
    adapter, request, candidate = setup(tmp_path)
    result = adapter(request, candidate, "hello")
    assert (result.text, result.served_model, result.trace_id) == ("answer", "observed-model", "receipt-1")


def test_no_served_identity_is_not_success(tmp_path):
    adapter, request, candidate = setup(tmp_path, evidence=False)
    with pytest.raises(ValueError, match="evidence"):
        adapter(request, candidate, "hello")


def test_command_disables_tools_and_routes_through_qualified_egress(tmp_path):
    adapter, request, _ = setup(tmp_path)
    args = adapter.command(request, SESSION)
    assert args[:2] == [str(adapter.spec.binary), "-p"]
    assert args[args.index("--tools") + 1] == ""
    assert args[args.index("--model") + 1] == "requested-model"
    assert args[args.index("--session-id") + 1] == SESSION
    assert args[args.index("--setting-sources") + 1] == "user"
    for flag in ("--no-session-persistence", "--strict-mcp-config", "--disable-slash-commands"):
        assert flag in args
    env = json.loads(args[args.index("--settings") + 1])["env"]
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8990"
    assert env["CLAUDE_CODE_MAX_RETRIES"] == "0"
    assert env["ANTHROPIC_CUSTOM_HEADERS"].splitlines() == [
        "X-Upstream-Host: api.anthropic.com", "X-Router-Execution-ID: " + "e" * 32, "thread-id: " + SESSION]
    assert not any("hello" in a for a in args)


def test_environment_is_cleared_to_the_credential_home(tmp_path, monkeypatch):
    program = ("#!/bin/sh\n[ -z \"$ANTHROPIC_API_KEY\" ] && [ \"$CLAUDE_CONFIG_DIR\" = \"" + str(tmp_path / "credentials")
               + "\" ] || exit 99\nexit 3\n")
    adapter, request, candidate = setup(tmp_path, program)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sensitive-test-value")
    with pytest.raises(RuntimeError, match=r"exit 3$"):
        adapter(request, candidate, "hello")


def test_usage_limit_is_reported_as_its_marker_only(tmp_path):
    adapter, request, candidate = setup(tmp_path, "#!/bin/sh\necho 'secret context Claude AI usage limit reached|1765000000' >&2\nexit 1\n")
    with pytest.raises(RuntimeError) as error:
        adapter(request, candidate, "hello")
    assert str(error.value) == "native execution failed: exit 1 (Claude AI usage limit reached)"


def test_the_cli_s_informational_events_do_not_refuse_a_clean_turn(tmp_path):
    """The event sequence Claude Code 2.1.337 writes for one tool-free print turn
    (types and order as measured 2026-12-08; payloads trimmed)."""
    program = lines(
        {"type": "active_goal", "session_id": SESSION, "value": None},
        {"type": "autocompact_state", "session_id": SESSION, "value": None},
        {"type": "system", "subtype": "init", "session_id": SESSION},
        {"type": "system", "subtype": "status", "session_id": SESSION, "status": "requesting"},
        {"type": "stream_event", "session_id": SESSION, "event": {"type": "message_start"}},
        {"type": "assistant", "session_id": SESSION, "message": {"content": [{"type": "text", "text": "answer"}]}},
        {"type": "stream_event", "session_id": SESSION, "event": {"type": "message_stop"}},
        {"type": "rate_limit_event", "session_id": SESSION, "rate_limit_info": {"status": "allowed"}},
        {"type": "system", "subtype": "post_turn_summary", "session_id": SESSION},
        {"type": "result", "subtype": "success", "is_error": False, "result": "answer", "session_id": SESSION},
        {"type": "rate_limit_event", "session_id": SESSION, "rate_limit_info": {"status": "allowed"}})
    adapter, request, candidate = setup(tmp_path, program)
    assert adapter(request, candidate, "hello").text == "answer"


def test_a_turn_that_thinks_is_not_refused_for_its_thinking_progress_frames(tmp_path):
    """A turn whose model thinks writes `system/thinking_tokens` frames before the answer;
    refusing them failed Gen's first answer that thought (2026-12-08T22:28Z)."""
    program = lines(
        {"type": "system", "subtype": "init", "session_id": SESSION},
        {"type": "system", "subtype": "thinking_tokens", "session_id": SESSION, "tokens": 120},
        {"type": "system", "subtype": "thinking_tokens", "session_id": SESSION, "tokens": 480},
        {"type": "assistant", "session_id": SESSION,
         "message": {"content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": "answer"}]}},
        {"type": "result", "subtype": "success", "is_error": False, "result": "answer", "session_id": SESSION})
    adapter, request, candidate = setup(tmp_path, program)
    assert adapter(request, candidate, "hello").text == "answer"


def test_a_thinking_progress_frame_from_another_session_is_refused(tmp_path):
    program = lines(
        {"type": "system", "subtype": "init", "session_id": SESSION},
        {"type": "system", "subtype": "thinking_tokens", "session_id": "22222222-2222-4222-8222-222222222222"},
        {"type": "result", "subtype": "success", "is_error": False, "result": "a", "session_id": SESSION})
    adapter, request, candidate = setup(tmp_path, program)
    with pytest.raises(ValueError, match="another session"):
        adapter(request, candidate, "hello")


@pytest.mark.parametrize("program", [
    lines({"type": "rate_limit_event", "session_id": "22222222-2222-4222-8222-222222222222"},
          {"type": "system", "subtype": "init", "session_id": SESSION},
          {"type": "result", "subtype": "success", "is_error": False, "result": "a", "session_id": SESSION}),
    lines({"type": "system", "subtype": "init", "session_id": SESSION},
          {"type": "brand_new_event", "session_id": SESSION},
          {"type": "result", "subtype": "success", "is_error": False, "result": "a", "session_id": SESSION}),
])
def test_informational_events_are_still_session_bound_and_closed_world(tmp_path, program):
    adapter, request, candidate = setup(tmp_path, program)
    with pytest.raises(ValueError):
        adapter(request, candidate, "hello")


@pytest.mark.parametrize("program", [
    "#!/bin/sh\nprintf 'not json\\n'\n",
    lines({"type": "result", "subtype": "success", "is_error": False, "result": "a", "session_id": SESSION}),
    lines({"type": "system", "subtype": "init", "session_id": SESSION},
          {"type": "assistant", "session_id": SESSION, "message": {"content": [{"type": "tool_use", "name": "Bash"}]}},
          {"type": "result", "subtype": "success", "is_error": False, "result": "a", "session_id": SESSION}),
    lines({"type": "system", "subtype": "init", "session_id": SESSION},
          {"type": "result", "subtype": "error_during_execution", "is_error": True, "result": "a", "session_id": SESSION}),
    lines({"type": "system", "subtype": "init", "session_id": SESSION},
          {"type": "result", "subtype": "success", "is_error": False, "result": "a", "session_id": SESSION},
          {"type": "assistant", "session_id": SESSION, "message": {"content": []}}),
    lines({"type": "system", "subtype": "init", "session_id": SESSION},
          {"type": "result", "subtype": "success", "is_error": False, "result": "  ", "session_id": SESSION}),
    lines({"type": "system", "subtype": "init", "session_id": SESSION},
          {"type": "user", "session_id": SESSION, "message": {"content": []}},
          {"type": "result", "subtype": "success", "is_error": False, "result": "a", "session_id": SESSION}),
    turn(session="22222222-2222-4222-8222-222222222222"),
    lines({"type": "system", "subtype": "init", "session_id": SESSION},
          {"type": "system", "subtype": "api_retry", "attempt": 1, "session_id": SESSION},
          {"type": "result", "subtype": "success", "is_error": False, "result": "a", "session_id": SESSION}),
    turn(answer="x" * 101),
])
def test_malformed_effectful_foreign_or_oversized_output_is_refused(tmp_path, program):
    adapter, request, candidate = setup(tmp_path, program)
    with pytest.raises(ValueError):
        adapter(request, candidate, "hello")


@pytest.mark.parametrize("field,value", [("execution_id", "f" * 32), ("thread_id", "other"),
                                         ("qualification_ref", "old"), ("adapter_id", "other")])
def test_cross_attempt_receipt_is_refused(tmp_path, field, value):
    adapter, request, candidate = setup(tmp_path)
    receipt = ServedEvidence(request.execution_id, SESSION, "native", "qualified-1", "observed", "receipt")
    adapter.served_evidence = lambda *args: replace(receipt, **{field: value})
    with pytest.raises(ValueError, match="evidence"):
        adapter(request, candidate, "hello")


def test_cancellation_before_start_creates_no_worker(tmp_path):
    marker = tmp_path / "effect"
    adapter, request, candidate = setup(tmp_path, f"#!/bin/sh\ntouch {marker}\n", cancelled=lambda: True)
    with pytest.raises(InterruptedError):
        adapter(request, candidate, "hello")
    assert not marker.exists()


def test_timeout_terminates_the_worker(tmp_path):
    adapter, request, candidate = setup(tmp_path, "#!/bin/sh\nexec sleep 30\n")
    with pytest.raises(TimeoutError):
        adapter(replace(request, timeout_seconds=1), candidate, "hello")


def test_candidate_must_match_the_qualified_route(tmp_path):
    adapter, request, candidate = setup(tmp_path)
    with pytest.raises(ValueError, match="candidate"):
        adapter(request, replace(candidate, billing="api"), "hello")


def test_runner_table_names_each_family_once(tmp_path):
    assert set(RUNNERS) == {"codex", "claude"}
    assert runner("claude").adapter is m.ClaudeAdapter
    spec = setup(tmp_path)[0].spec
    assert for_spec(spec) is runner("claude")
    assert isinstance(for_spec(spec).build(spec, served_evidence=lambda *_: None, cancelled=lambda: False),
                      m.ClaudeAdapter)
    # A row never constructs another family's adapter from a mismatched spec.
    with pytest.raises(ValueError, match="codex"):
        runner("codex").build(spec, served_evidence=lambda *_: None, cancelled=lambda: False)
    assert runner("claude").response_path == "/v1/messages?beta=true"
    with pytest.raises(ValueError, match="codex"):
        runner("cursor")


def test_egress_selects_the_decoder_by_its_one_response_path():
    assert for_response_path("/backend-api/codex/responses").kind == "codex"
    assert for_response_path("/v1/messages?beta=true").kind == "claude"
    with pytest.raises(ValueError):
        for_response_path("/v1/messages")


@pytest.mark.parametrize("events,named", [
    ([{"type": "system", "subtype": "api_retry", "attempt": 1, "session_id": SESSION}],
     "unexpected or repeated native system event: api_retry"),
    ([{"type": "system", "subtype": "init", "session_id": SESSION}],
     "unexpected or repeated native system event: init"),
    ([{"type": "system", "subtype": "Secret Text 123", "session_id": SESSION}],
     "unexpected or repeated native system event: other"),
    ([{"type": "user", "session_id": SESSION, "message": {"content": []}}],
     "unsupported or failed native event: user"),
])
def test_unexpected_or_repeated_native_system_event_names_its_subtype_and_nothing_else(tmp_path, events, named):
    """A drill refused "ValueError at claude_adapter.py:_parse:172" and nothing said which
    event it was. The refusal now names the event's type or subtype, only when it is a
    short lowercase identifier; any other value is "other", never copied."""
    program = lines({"type": "system", "subtype": "init", "session_id": SESSION}, *events,
                    {"type": "result", "subtype": "success", "is_error": False, "result": "a", "session_id": SESSION})
    adapter, request, candidate = setup(tmp_path, program)
    with pytest.raises(ValueError) as refused:
        adapter(request, candidate, "hello")
    assert str(refused.value) == named
