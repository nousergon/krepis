"""The cost record's declared column contract, pinned on the producer side.

Readers of the cost records rely on ``schema_version``, ``run_id``,
``agent_id`` and ``model_name``. A missing column doesn't fail them: a report
grouped by it is just empty, and looks like a week with no spend. So the
producer asserts that it emits every column of the contract.

``model`` and ``callsite_id`` carry the same values under their older names and
stay for the readers that use them.
"""

from __future__ import annotations

import json

import pytest

from krepis.cost import COST_RECORD_SCHEMA_VERSION, record_llm_call
from krepis.cost_sink import S3JsonlCostSink

#: The columns that readers assert on. A literal copy on purpose: a contract
#: test that derives the expectation from the code under test asserts nothing.
DECLARED_CONTRACT_COLUMNS = ("schema_version", "run_id", "agent_id", "model_name")

#: Emitted before the contract columns existed. Still emitted, because every
#: row written to date carries them and consumers read history.
LEGACY_COLUMNS_KEPT = ("model", "callsite_id")


class _FakeUsage:
    input_tokens = 10
    output_tokens = 5
    cache_read_input_tokens = 0
    cache_creation_input_tokens = 0


class _FakeMessage:
    """Minimal Anthropic-shaped message `record_llm_call` can price."""

    model = "claude-haiku-4-5"   # priced in the default card; see tests/test_cost_llm.py
    usage = _FakeUsage()


def _record(**extra):
    return record_llm_call(
        _FakeMessage(), extra_fields={"callsite_id": "unit-test-callsite", **extra}
    )


def test_schema_version_is_emitted_and_is_the_declared_constant():
    rec = _record()
    assert rec["schema_version"] == COST_RECORD_SCHEMA_VERSION


def test_model_name_is_emitted_alongside_model():
    """Both names, same value. `model_name` is what the contract and
    cost_report read; `model` is what every historical row carries."""
    rec = _record()
    assert rec["model_name"] == rec["model"]
    assert rec["model_name"]


def test_agent_id_mirrors_callsite_id():
    rec = _record()
    assert rec["agent_id"] == "unit-test-callsite"
    assert rec["callsite_id"] == "unit-test-callsite"


def test_an_explicit_agent_id_is_not_overwritten():
    """The mirror fills a gap; it never overrides a caller that knows better."""
    rec = _record(agent_id="explicitly-set")
    assert rec["agent_id"] == "explicitly-set"
    assert rec["callsite_id"] == "unit-test-callsite"


def test_legacy_columns_are_still_emitted():
    """Additive, not a rename. Dropping these would fix the contract readers
    by breaking every consumer of the existing artifacts."""
    rec = _record()
    for col in LEGACY_COLUMNS_KEPT:
        assert col in rec, f"{col} was dropped — this change must stay additive"


@pytest.mark.parametrize("column", DECLARED_CONTRACT_COLUMNS)
def test_every_declared_contract_column_reaches_the_written_row(column, monkeypatch):
    """The load-bearing test: assert on what the SINK WRITES, not on what the
    builder returns.

    `run_id` is added by the sink, not by `record_llm_call` — it is the only
    layer that knows it, because it partitions by it. A test that checked only
    the builder's dict would pass while `run_id` never reached the parquet,
    which is the precise shape of the original defect: a value present in the
    S3 KEY and absent from the ROW.
    """
    written: list[dict] = []

    class _FakeS3:
        def put_object(self, **kwargs):
            for line in kwargs["Body"].decode().splitlines():
                written.append(json.loads(line))
            return {}

    sink = S3JsonlCostSink(
        bucket="test-bucket",
        prefix="decision_artifacts/_cost_raw",
        run_id="2026-08-15T09:00Z-abc123",
        s3_client=_FakeS3(),
    )
    sink(_record())   # the sink IS the callable — see S3JsonlCostSink.__call__
    sink.flush()

    assert written, "the sink wrote no rows — this test proves nothing as written"
    for row in written:
        assert column in row, (
            f"{column!r} is declared by nousergon-lib's transparency_inventory.yaml "
            "cost_telemetry row but never reaches the written record. The weekly "
            "substrate health check asserts these columns present and will FAIL "
            "(alpha-engine-config-I7393)."
        )
        assert row[column] not in (None, ""), (
            f"{column!r} is present but empty — assert_columns_present would pass "
            "while the column carries nothing a consumer can group by."
        )
