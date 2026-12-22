"""Upstream reconciliation: what settles a value besides an equal one."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from krepis.pricing._reconciler import LITELLM_PREFIXES
from tests.test_registry_checks import CLIS, documents, run

CLI = next(cli for cli in CLIS if cli.module == "reconcile_llm_model_registry")
_FIELDS = ("cost_per_1m_input", "cost_per_1m_output", "max_context_tokens", "max_output_tokens")


@pytest.mark.parametrize(("pinned", "status"), [(_FIELDS, 0), (_FIELDS[:-1], 2)])
def test_a_row_in_no_catalogue_needs_a_reason_for_every_value(
    pinned: tuple[str, ...], status: int, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docs = documents(CLI)
    docs["--registry"]["models"][3].update(
        model="unlisted", pricing_overrides={field: "Contract price." for field in pinned})
    assert run(CLI, docs, tmp_path) == status
    assert ("delta waived" in capsys.readouterr().err) is (status == 0)


@pytest.mark.parametrize(("change", "status"), [
    ({"output_cost_per_token": None}, 2), ({"output_cost_per_token": 9e-6}, 1),
])
def test_one_field_is_never_covered_by_its_neighbours(change: dict[str, Any], status: int, tmp_path: Path) -> None:
    docs = documents(CLI)
    docs["--offline-litellm"]["delta-model"].update(change)
    assert run(CLI, docs, tmp_path) == status


def test_a_deliberate_difference_needs_its_own_reason(tmp_path: Path) -> None:
    docs = documents(CLI)
    docs["--registry"]["models"][0]["pricing_overrides"] = {"max_context_tokens": "Unrelated."}
    assert run(CLI, docs, tmp_path) == 1


def test_a_model_listed_twice_upstream_is_not_compared_with_the_last_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docs = documents(CLI)
    docs["--offline-openrouter"]["data"] *= 2
    assert run(CLI, docs, tmp_path) == 2
    assert "a model id is listed twice" in capsys.readouterr().err


def test_a_malformed_card_does_not_hide_another_rows_drift(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docs = documents(CLI)
    docs["--offline-litellm"]["alpha-model"]["input_cost_per_token"] = "sk-secret"
    docs["--registry"]["models"][3]["max_context_tokens"] = 1
    assert run(CLI, docs, tmp_path) == 2
    captured = capsys.readouterr()
    assert "FINDING: delta max_context_tokens" in captured.out
    assert "sk-secret" not in captured.out + captured.err


def test_a_caching_disagreement_is_advice_not_a_finding(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docs = documents(CLI)
    docs["--offline-litellm"]["delta-model"]["supports_prompt_caching"] = True
    assert run(CLI, docs, tmp_path) == 0
    assert "delta: declares caching=False" in capsys.readouterr().err


def test_the_providers_litellm_lists_under_another_name_are_mapped() -> None:
    """``zhipu/`` matches no LiteLLM card, so every Zhipu row used to compare with nothing."""
    assert LITELLM_PREFIXES["zhipu"][0] == "zai/"
