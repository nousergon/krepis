"""Unit tests for ``krepis.reconcile_llm_model_registry``.

Pins the registry-vs-upstream reconciliation contract. Every test runs
**offline** against inline fixtures — a test suite that reached the network
would fail on upstream price changes, which is exactly the thing the
reconciler is supposed to *report*, not the thing its tests should break on.

Covers: per-route source selection (litellm for direct/egress_proxy,
OpenRouter for openrouter — they carry different numbers for the same
model), per-token → per-1M normalization, justified vs unjustified
overrides, deprecated-entry skipping, unsourced reporting, capability
and capability advisories.
"""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import pytest
import yaml

from krepis import reconcile_llm_model_registry as r


# ── fixtures ─────────────────────────────────────────────────────────────


def _litellm_db() -> dict[str, dict[str, object]]:
    """Minimal litellm price database (per-token, as upstream reports)."""
    return {
        "deepseek/example-chat": {
            "input_cost_per_token": 6e-07,
            "output_cost_per_token": 1.2e-06,
            "cache_read_input_token_cost": 6e-09,
            "max_input_tokens": 1_000_000,
            "max_output_tokens": 9000,
            "supports_prompt_caching": True,
        },
        "xai/example-tools": {
            "input_cost_per_token": 2e-06,
            "output_cost_per_token": 6e-06,
            "cache_read_input_token_cost": 5e-07,
            "max_input_tokens": 500_000,
            "max_output_tokens": 500_000,
            "supports_prompt_caching": True,
        },
    }


def _openrouter_db() -> dict[str, dict[str, object]]:
    """Minimal OpenRouter catalogue, keyed by slug."""
    return {
        "deepseek/example-chat": {
            "id": "deepseek/example-chat",
            "pricing": {
                "prompt": "0.0000006",
                "completion": "0.0000012",
                "input_cache_read": "0.000000006",
            },
            "context_length": 1_200_000,
            "top_provider": {"max_completion_tokens": 380_000},
        },
        # Same model, DIFFERENT cache-read price than direct — the aggregator
        # margin this reconciler exists to keep straight.
        "deepseek/example-chat-lite": {
            "id": "deepseek/example-chat-lite",
            "pricing": {
                "prompt": "0.0000003",
                "completion": "0.0000005",
                "input_cache_read": "0.00000004",
            },
            "context_length": 1_200_000,
            "top_provider": {"max_completion_tokens": 400_000},
        },
    }


def _entry(**over: object) -> dict[str, object]:
    e = {
        "id": "test-model",
        "provider": "deepseek",
        "route": "egress_proxy",
        "model": "example-chat",
        "status": "active",
        "cost_per_1m_input": 0.6,
        "cost_per_1m_output": 1.2,
        "cost_per_1m_cache_read": 0.006,
        "max_context_tokens": 1_000_000,
        "max_output_tokens": 9000,
        "capabilities": {
            "prompt_caching": False, "automatic_prefix_caching": True,
            "cache_min_tokens": 1024, "cache_min_tokens_source": "measured",
        },
    }
    e.update(over)
    return e


def _run(
    entries: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Returns (drifts, unsourced, advisories) — `dead` is asserted empty
    here so a fixture that accidentally introduces a dead OpenRouter slug
    surfaces as a fixture bug rather than a silently-dropped entry."""
    drifts, unsourced, advisories, dead, _ = r.reconcile(
        {"models": entries}, _litellm_db(), _openrouter_db()
    )
    assert dead == [], f"fixture produced dead entries: {dead}"
    return drifts, unsourced, advisories


# ── source selection is route-dependent ──────────────────────────────────


def test_direct_route_resolves_against_litellm() -> None:
    src, key, fields = r.resolve_upstream(_entry(), _litellm_db(), _openrouter_db())
    assert src == "litellm"
    assert key == "deepseek/example-chat"
    assert fields["cost_per_1m_cache_read"] == pytest.approx(0.006)


def test_openrouter_route_resolves_against_openrouter() -> None:
    src, key, fields = r.resolve_upstream(
        _entry(
            route="openrouter",
            provider="openrouter",
            model="deepseek/example-chat-lite",
        ),
        _litellm_db(),
        _openrouter_db(),
    )
    assert src == "openrouter"
    assert key == "deepseek/example-chat-lite"
    assert fields["cost_per_1m_cache_read"] == pytest.approx(0.04)


def test_same_model_prices_differently_by_route() -> None:
    """Regression guard for the defect that motivated per-entry pricing."""
    _, _, direct = r.resolve_upstream(
        _entry(model="example-chat"), _litellm_db(), _openrouter_db()
    )
    _, _, via_or = r.resolve_upstream(
        _entry(
            route="openrouter",
            provider="openrouter",
            model="deepseek/example-chat-lite",
        ),
        _litellm_db(),
        _openrouter_db(),
    )
    assert direct["cost_per_1m_cache_read"] != via_or["cost_per_1m_cache_read"]


# ── normalization ────────────────────────────────────────────────────────


def test_wrong_price_is_drift() -> None:
    drifts, _, _ = _run([_entry(cost_per_1m_input=2.4)])
    assert len(drifts) == 1
    assert drifts[0]["field"] == "cost_per_1m_input"
    assert drifts[0]["ours"] == 2.4
    assert drifts[0]["theirs"] == pytest.approx(0.6)


def test_missing_field_is_drift() -> None:
    e = _entry()
    del e["cost_per_1m_cache_read"]
    drifts, _, _ = _run([e])
    assert [d["field"] for d in drifts] == ["cost_per_1m_cache_read"]


def test_upstream_silence_is_not_drift() -> None:
    """Upstream not publishing a field must not fabricate a disagreement."""
    db = _openrouter_db()
    db["deepseek/example-chat-lite"]["pricing"].pop("input_cache_read")
    entry = _entry(
        route="openrouter",
        provider="openrouter",
        model="deepseek/example-chat-lite",
        cost_per_1m_input=0.3,
        cost_per_1m_output=0.5,
        cost_per_1m_cache_read=0.04,
        max_context_tokens=1_200_000,
        max_output_tokens=400_000,
    )
    drifts, _, _, dead, _ = r.reconcile({"models": [entry]}, _litellm_db(), db)
    assert drifts == [] and dead == []


def test_deprecated_entries_are_skipped() -> None:
    drifts, unsourced, _ = _run([_entry(status="deprecated", cost_per_1m_input=999.0)])
    assert drifts == []
    assert unsourced == []


# ── overrides ────────────────────────────────────────────────────────────


def test_justified_override_suppresses_drift() -> None:
    drifts, _, _ = _run(
        [
            _entry(
                cost_per_1m_input=2.4,
                pricing_overrides={
                    "cost_per_1m_input": "Temporary override for testing"
                },
            )
        ]
    )
    assert drifts == []


def test_unjustified_override_still_drifts_and_is_flagged() -> None:
    """An override key with an empty reason is not an override."""
    drifts, _, _ = _run(
        [_entry(cost_per_1m_input=2.4, pricing_overrides={"cost_per_1m_input": ""})]
    )
    assert len(drifts) == 1
    assert drifts[0]["unjustified_override"] is True


def test_override_on_one_field_does_not_suppress_another() -> None:
    drifts, _, _ = _run(
        [
            _entry(
                cost_per_1m_input=2.4,
                cost_per_1m_output=99.0,
                pricing_overrides={"cost_per_1m_input": "reason"},
            )
        ]
    )
    assert [d["field"] for d in drifts] == ["cost_per_1m_output"]


# ── capability advisories ────────────────────────────────────────────────


def test_capability_disagreement_is_advisory_not_drift() -> None:
    drifts, _, advisories = _run(
        [
            _entry(
                id="grok",
                provider="xai",
                model="example-tools",
                cost_per_1m_input=2.0,
                cost_per_1m_output=6.0,
                cost_per_1m_cache_read=0.5,
                max_context_tokens=500_000,
                max_output_tokens=500_000,
                capabilities={
                    "prompt_caching": False,
                    "automatic_prefix_caching": False,
                },
            )
        ]
    )
    assert drifts == []
    assert len(advisories) == 1
    assert advisories[0]["ours"] is False and advisories[0]["theirs"] is True


# ── dead OpenRouter slugs (catalogue is authoritative, not just a price list) ──


def test_unknown_openrouter_slug_is_dead_not_unsourced() -> None:
    """A slug absent from the provider catalogue is unservable."""
    drifts, unsourced, advisories, dead, _ = r.reconcile(
        {
            "models": [
                _entry(
                    id="ghost",
                    provider="openrouter",
                    route="openrouter",
                    model="nobody/nothing",
                )
            ]
        },
        _litellm_db(),
        _openrouter_db(),
    )
    assert [d["id"] for d in dead] == ["ghost"]
    assert unsourced == []  # NOT reported as merely unpriced
    assert drifts == []  # and not conflated with price drift


def test_unknown_litellm_model_stays_unsourced() -> None:
    """Contrast: litellm is a price DATABASE, not a catalogue of what a
    provider can serve, so absence there really does just mean unpriced."""
    _, unsourced, _, dead, _ = r.reconcile(
        {"models": [_entry(id="mystery", model="nope-9000")]},
        _litellm_db(),
        _openrouter_db(),
    )
    assert [u["id"] for u in unsourced] == ["mystery"]
    assert dead == []


def test_dead_entry_carries_a_diagnostic_detail() -> None:
    _, _, _, dead, _ = r.reconcile(
        {
            "models": [
                _entry(
                    id="ghost",
                    provider="openrouter",
                    route="openrouter",
                    model="nobody/nothing",
                )
            ]
        },
        _litellm_db(),
        _openrouter_db(),
    )
    assert "not in OpenRouter" in dead[0]["detail"]
    assert "nobody/nothing" in dead[0]["detail"]


# ── price tolerance band (FX-denominated upstreams) ──────────────────────


def test_price_within_band_is_not_drift() -> None:
    drifts, _, _ = _run([_entry(cost_per_1m_input=0.6 * 1.025)])
    assert drifts == []


def test_price_outside_band_is_drift() -> None:
    drifts, _, _ = _run([_entry(cost_per_1m_input=0.6 * 1.09)])  # +9%
    assert [d["field"] for d in drifts] == ["cost_per_1m_input"]


def test_subscription_metadata_is_not_reconciled_to_api_prices() -> None:
    row = {
        "id": "native",
        "execution_transport": "native",
        "status": "active",
        "model": "fixture",
    }
    assert r.reconcile({"models": [row]}, {}, {}) == ([], [], [], [], [])


def _offline_cli(tmp_path: Path, *models: dict[str, object]) -> list[str]:
    registry = tmp_path / "registry.yaml"
    registry.write_text(yaml.safe_dump({"schema_version": 1, "models": list(models)}))
    litellm = tmp_path / "litellm.json"
    litellm.write_text(json.dumps(_litellm_db()))
    openrouter = tmp_path / "openrouter.json"
    openrouter.write_text(json.dumps({"data": list(_openrouter_db().values())}))
    return [
        "--registry",
        str(registry),
        "--offline-litellm",
        str(litellm),
        "--offline-openrouter",
        str(openrouter),
    ]


def test_module_reports_dead_unsourced_and_advisory_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    args = _offline_cli(
        tmp_path,
        _entry(id="unservable", route="openrouter", model="fixture/absent"),
        _entry(id="unpriced", model="fixture-unpriced"),
        _entry(id="advisory", capabilities={}),
        _entry(
            id="override",
            pricing_overrides={"cost_per_1m_input": ""},
            cost_per_1m_input=42,
        ),
    )
    name = r.__name__
    monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "argv", [name, *args])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module(name, run_name="__main__")

    assert exc.value.code == 1
    report = capsys.readouterr()
    assert report.err == ""
    assert "unservable" in report.out and "DEAD entr" in report.out
    assert "unpriced" in report.out and "no upstream source" in report.out
    assert "advisory" in report.out and "ours=False upstream=True" in report.out
    assert "override present but unjustified" in report.out


def test_cli_passes_when_every_api_row_matches_upstream(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert r.main(_offline_cli(tmp_path, _entry())) == 0
    assert "No price or context-limit drift" in capsys.readouterr().out
