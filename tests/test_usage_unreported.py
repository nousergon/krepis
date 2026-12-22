"""A count nobody reported must never be recorded as a measured zero."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from krepis import model_probe
from krepis.cost import record_llm_call
from krepis.llm import LLMClient, LLMError, LLMResult, LLMUsage, SearchOptions
from krepis.llm_config import ModelSpec
from krepis.thinking import ThinkingLevelError

OPENAI = ModelSpec("openrouter", "moonshotai/kimi-k2.6", max_tokens=1024)
ANTHROPIC = ModelSpec("anthropic", "claude-haiku-4-5", max_tokens=1024)
ZERO = SimpleNamespace(prompt_tokens=0, completion_tokens=0)
SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}


@pytest.fixture(autouse=True)
def _dlp_off(monkeypatch):
    """These tests are about usage; the scanner has its own suite and needs a binary."""
    monkeypatch.setenv("KREPIS_DLP_DISABLED", "1")


def _completion(content='{"n": 1}', usage=None):
    return SimpleNamespace(
        id="r", model=OPENAI.model, usage=usage,
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")],
    )


def _message(usage=None):
    return SimpleNamespace(
        id="r", model=ANTHROPIC.model, usage=usage, stop_reason="end_turn",
        content=[SimpleNamespace(type="text", text="hi")],
    )


def _call(spec, answers, method="complete", **kwargs):
    """Run the real client; return (cost records, the one trace row)."""
    queue, costs, rows = list(answers), [], []

    def create(**_):
        answer = queue.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    fake = SimpleNamespace(
        messages=SimpleNamespace(create=create),
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
    )
    client = LLMClient(
        spec, callsite_id="t", api_key="test", client_factory=lambda _spec, _key: fake,
        cost_sink=costs.append, trace_sink=lambda row, _blobs: rows.append(row),
    )
    try:
        getattr(client, method)(system="s", user_content="u", **kwargs)
    except (LLMError, TimeoutError, ThinkingLevelError):
        pass
    assert len(rows) == 1
    return costs, rows[0]


def _unknown(row):
    return row["krepis"]["usage"]["usage_unknown"]


def test_a_failed_call_is_not_traced_as_a_measured_zero():
    costs, row = _call(OPENAI, [TimeoutError()])
    assert row["error"]["type"] == "TimeoutError"
    assert _unknown(row) is True
    assert costs == []


@pytest.mark.parametrize(
    ("spec", "answer"),
    [
        (OPENAI, _completion()),
        (OPENAI, _completion(usage=SimpleNamespace())),
        (OPENAI, _completion(usage=SimpleNamespace(prompt_tokens=9, completion_tokens=None))),
        (ANTHROPIC, _message()),
        (ANTHROPIC, _message(usage=SimpleNamespace(input_tokens=9, output_tokens=None))),
    ],
)
def test_a_provider_that_reports_no_complete_usage_is_unknown_and_unpriced(spec, answer, caplog):
    costs, row = _call(spec, [answer])
    assert _unknown(row) is True
    assert [r.levelname for r in caplog.records if "no complete usage arrived" in r.message] == ["ERROR"]
    assert (costs[0]["cost_source"], costs[0]["cost_usd"]) == ("usage_unreported", None)


@pytest.mark.parametrize(
    ("method", "kwargs"),
    [
        ("structured", {"schema": SCHEMA, "schema_name": "S"}),
        ("complete_grounded", {"search": SearchOptions()}),
    ],
)
def test_an_unreadable_answer_is_not_forgotten_when_its_retry_reports(monkeypatch, method, kwargs):
    monkeypatch.setattr("krepis.llm._retry_backoff_sleep", lambda _attempt: None)
    good = _completion(usage=SimpleNamespace(prompt_tokens=9, completion_tokens=3))
    costs, row = _call(OPENAI, [json.JSONDecodeError("bad", "x", 0), good], method, attempts=2, **kwargs)
    assert _unknown(row) is True
    assert row["krepis"]["usage"]["attempts"] == 2
    assert row["gen_ai"]["usage.input_tokens"] == 9
    assert costs[0]["cost_source"] == "usage_unreported"


@pytest.mark.parametrize("fault", ["content is not JSON", "null choices"])
def test_a_replaced_answer_that_reported_its_usage_is_recorded_and_priced(monkeypatch, fault):
    monkeypatch.setattr("krepis.llm._retry_backoff_sleep", lambda _attempt: None)
    bad = _completion("not json", usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2))
    if fault == "null choices":
        bad.choices = None
    good = _completion(usage=SimpleNamespace(prompt_tokens=9, completion_tokens=3))
    costs, row = _call(OPENAI, [bad, good], "structured", schema=SCHEMA, schema_name="S", attempts=2)
    assert _unknown(row) is False
    assert (costs[0]["input_tokens"], costs[0]["output_tokens"], costs[0]["attempts"]) == (14, 5, 2)
    assert costs[0]["cost_source"] == "price_card" and costs[0]["cost_usd"] > 0


@pytest.mark.parametrize(
    ("costs_reported", "source", "total"),
    [((0.25, 0.5), "provider_reported", 0.75), ((0.25, None), "price_card", None), ((None, 0.5), "price_card", None)],
)
@pytest.mark.parametrize("second", ["a retry", "a larger budget"])
def test_a_cost_some_attempts_did_not_report_is_not_the_cost_of_the_call(
    monkeypatch, costs_reported, source, total, second
):
    monkeypatch.setattr("krepis.llm._retry_backoff_sleep", lambda _attempt: None)
    first, last = (
        _completion(usage=SimpleNamespace(prompt_tokens=9, completion_tokens=1024, cost=cost))
        for cost in costs_reported
    )
    if second == "a retry":
        first.choices[0].message.content = "not json"
    else:
        first.choices[0].message.content = ""
        first.choices[0].finish_reason = "length"
    costs, _ = _call(OPENAI, [first, last], "structured", schema=SCHEMA, schema_name="S", attempts=2)
    assert (costs[0]["attempts"], costs[0]["budget_escalations"]) == (2, int(second != "a retry"))
    assert costs[0]["cost_source"] == source
    assert costs[0]["cost_usd"] == pytest.approx(total) if total else 0 < costs[0]["cost_usd"] < 0.25


def test_a_stream_that_ends_before_its_output_count_is_unknown():
    start = SimpleNamespace(
        type="message_start",
        message=SimpleNamespace(
            id="m", model=ANTHROPIC.model, usage=SimpleNamespace(input_tokens=9, output_tokens=1),
        ),
    )
    costs, row = _call(ANTHROPIC, [iter([start, SimpleNamespace(type="message_stop")])], stream=True)
    assert _unknown(row) is True
    assert costs[0]["cost_source"] == "usage_unreported"


def test_a_raw_completion_without_usage_is_not_priced_at_zero():
    record = record_llm_call(_completion(), provider="openrouter")
    assert (record["cost_source"], record["cost_usd"]) == ("usage_unreported", None)
    assert record["usage_unknown"] is True


@pytest.mark.parametrize(
    ("spec", "answer"),
    [
        (OPENAI, _completion(usage=ZERO)),
        (ANTHROPIC, _message(usage=SimpleNamespace(input_tokens=0, output_tokens=0))),
    ],
)
def test_a_zero_the_provider_reported_stays_a_zero(spec, answer):
    costs, row = _call(spec, [answer])
    assert _unknown(row) is False
    assert costs[0]["cost_usd"] == 0


def test_a_failed_call_that_reported_zero_stays_a_zero():
    answer = _completion(usage=ZERO)
    answer.choices = None
    _, row = _call(OPENAI, [answer])
    assert row["error"]["type"] == "LLMError"
    assert _unknown(row) is False


def test_a_call_that_sent_nothing_used_nothing():
    _, row = _call(OPENAI, [], thinking="no-such-level")
    assert row["error"] and row["krepis"]["content"]["input_sha256"] is None
    assert _unknown(row) is False


@pytest.mark.parametrize(("usage", "unknown"), [(LLMUsage(), True), (LLMUsage(attempts=1), False)])
def test_a_probe_does_not_report_unmeasured_tokens_as_zero(usage, unknown):
    answer = LLMResult(text="391", model="m", provider="p", usage=usage, raw_request={})
    client = SimpleNamespace(complete=lambda **_: answer)
    assert model_probe._one_call(client, stream=False, max_tokens=9)["usage_unknown"] is unknown
