"""Unit tests for ``krepis.reconcile_llm_model_registry``.

Pins the registry-vs-upstream reconciliation contract. Every test runs
**offline** against inline fixtures — a test suite that reached the network
would fail on upstream price changes, which is exactly the thing the
reconciler is supposed to *report*, not the thing its tests should break on.

Covers: per-route source selection (litellm for direct/egress_proxy,
OpenRouter for openrouter — they carry different numbers for the same
model), per-token → per-1M normalization, justified vs unjustified
overrides, deprecated-entry skipping, unsourced reporting, capability
advisories, and round-trip ``--apply`` edits.
"""

from __future__ import annotations

import builtins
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
    drifts, unsourced, advisories, dead = r.reconcile(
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
    drifts, _, _, dead = r.reconcile({"models": [entry]}, _litellm_db(), db)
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


# ── --apply line editor ──────────────────────────────────────────────────


_YAML_FIXTURE = """\
# header comment that must survive
schema_version: 1
models:
- id: alpha
  provider: deepseek
  route: egress_proxy
  model: example-chat
  cost_per_1m_input: 2.4
  status: active
  notes: keep me
- id: beta
  provider: xai
  route: egress_proxy
  model: example-tools
  status: active
"""


def _write(tmp_path: Path) -> Path:
    p = tmp_path / "reg.yaml"
    p.write_text(_YAML_FIXTURE)
    return p


def test_apply_replaces_existing_value_and_preserves_comments(tmp_path: Path) -> None:
    p = _write(tmp_path)
    r.apply_drifts(p, [{"id": "alpha", "field": "cost_per_1m_input", "theirs": 0.6}])
    text = p.read_text()
    assert "cost_per_1m_input: 0.6" in text
    assert "2.4" not in text
    assert "# header comment that must survive" in text
    assert "notes: keep me" in text


def test_apply_inserts_missing_field_before_status(tmp_path: Path) -> None:
    p = _write(tmp_path)
    r.apply_drifts(p, [{"id": "beta", "field": "cost_per_1m_input", "theirs": 2.0}])
    lines = p.read_text().split("\n")
    i = lines.index("  cost_per_1m_input: 2.0")
    assert lines[i + 1].strip() == "status: active"


def test_apply_multiple_inserts_into_one_entry(tmp_path: Path) -> None:
    """Anchor-drift regression: inserting shifts the block, and a stale end
    index pushed the `status:` anchor out of the search window."""
    p = _write(tmp_path)
    r.apply_drifts(
        p,
        [
            {"id": "beta", "field": "cost_per_1m_input", "theirs": 2.0},
            {"id": "beta", "field": "cost_per_1m_output", "theirs": 6.0},
            {"id": "beta", "field": "max_context_tokens", "theirs": 500_000},
            {"id": "beta", "field": "max_output_tokens", "theirs": 500_000},
        ],
    )
    doc = yaml.safe_load(p.read_text())
    beta = [m for m in doc["models"] if m["id"] == "beta"][0]
    assert beta["cost_per_1m_input"] == 2.0
    assert beta["max_context_tokens"] == 500_000
    assert beta["status"] == "active"


def test_apply_across_multiple_entries_stays_consistent(tmp_path: Path) -> None:
    p = _write(tmp_path)
    r.apply_drifts(
        p,
        [
            {"id": "alpha", "field": "cost_per_1m_input", "theirs": 0.6},
            {"id": "alpha", "field": "max_output_tokens", "theirs": 9000},
            {"id": "beta", "field": "cost_per_1m_input", "theirs": 2.0},
        ],
    )
    doc = yaml.safe_load(p.read_text())
    by_id = {m["id"]: m for m in doc["models"]}
    assert by_id["alpha"]["cost_per_1m_input"] == 0.6
    assert by_id["alpha"]["max_output_tokens"] == 9000
    assert by_id["beta"]["cost_per_1m_input"] == 2.0
    assert by_id["alpha"]["notes"] == "keep me"


def test_apply_refuses_unknown_entry(tmp_path: Path) -> None:
    p = _write(tmp_path)
    with pytest.raises(r.ReconcileError, match="could not locate"):
        r.apply_drifts(
            p, [{"id": "ghost", "field": "cost_per_1m_input", "theirs": 1.0}]
        )
    # The file must be untouched when apply refuses.
    assert p.read_text() == _YAML_FIXTURE


def test_small_prices_do_not_become_scientific_notation(tmp_path: Path) -> None:
    p = _write(tmp_path)
    r.apply_drifts(
        p, [{"id": "beta", "field": "cost_per_1m_cache_read", "theirs": 0.000006}]
    )
    line = next(
        line for line in p.read_text().splitlines() if "cost_per_1m_cache_read:" in line
    )
    assert line.strip() == "cost_per_1m_cache_read: 0.000006"


# ── dead OpenRouter slugs (catalogue is authoritative, not just a price list) ──


def test_unknown_openrouter_slug_is_dead_not_unsourced() -> None:
    """A slug absent from the provider catalogue is unservable."""
    drifts, unsourced, advisories, dead = r.reconcile(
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
    _, unsourced, _, dead = r.reconcile(
        {"models": [_entry(id="mystery", model="nope-9000")]},
        _litellm_db(),
        _openrouter_db(),
    )
    assert [u["id"] for u in unsourced] == ["mystery"]
    assert dead == []


def test_dead_entry_carries_a_diagnostic_detail() -> None:
    _, _, _, dead = r.reconcile(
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


def test_subscription_metadata_is_not_reconciled_to_api_prices(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    row = {
        "id": "native",
        "execution_transport": "native",
        "status": "active",
        "model": "fixture",
    }
    r.main([*_offline_cli(tmp_path, row), "--check"])
    stdout = capsys.readouterr().out
    assert "No price or context-limit drift" in stdout
    assert "stay hand-maintained" not in stdout


@pytest.mark.parametrize("drift, mode", [(False, ["--check"]), (True, ["--check"]), (True, [])])
def test_check_cli_fails_only_when_catalogue_prices_drift(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], drift: bool, mode: list[str]
) -> None:
    model = _entry(cost_per_1m_input=2.4) if drift else _entry()
    args = [*_offline_cli(tmp_path, model), *mode]
    if drift:
        with pytest.raises(SystemExit) as exc:
            r.main(args)
        assert exc.value.code == 1
        assert "price/limit drift(s)" in capsys.readouterr().out
    else:
        r.main(args)
        assert "No price or context-limit drift" in capsys.readouterr().out


def test_apply_preserves_indented_registry_layout(tmp_path: Path) -> None:
    path = tmp_path / "registry.yaml"
    original = (
        "# Synthetic registry\n"
        "models:\n"
        "  - id: example\n"
        "    cost_per_1m_input: 2.0 # Preserve this note\n"
        "    status: active\n"
        "    tags:\n"
        "      - sample\n"
    ).encode()
    path.write_bytes(original)

    r.apply_drifts(path, [])
    assert path.read_bytes() == original
    r.apply_drifts(
        path, [{"id": "example", "field": "cost_per_1m_input", "theirs": 3.0}]
    )
    assert path.read_bytes() == original.replace(b"input: 2.0", b"input: 3.0")


def test_apply_keeps_inline_comments_on_updated_values(tmp_path: Path) -> None:
    path = tmp_path / "registry.yaml"
    path.write_text(
        "# Registry notes\n"
        "models:\n"
        "- id: example\n"
        "  cost_per_1m_input: 2.0 # Keep this inline note\n"
        "  status: active\n"
    )

    r.apply_drifts(
        path, [{"id": "example", "field": "cost_per_1m_input", "theirs": 1.0}]
    )

    text = path.read_text()
    assert text.startswith("# Registry notes\n")
    assert "cost_per_1m_input: 1.0 # Keep this inline note" in text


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


def test_apply_explains_missing_round_trip_dependency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import_module = builtins.__import__

    def without_ruamel(name: str, *args: object, **kwargs: object) -> object:
        if name == "ruamel.yaml":
            raise ImportError(name)
        return import_module(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_ruamel)
    with pytest.raises(r.ReconcileError, match=r"requires krepis\[registry\]"):
        r.apply_drifts(tmp_path / "registry.yaml", [])


def test_apply_refuses_ambiguous_entry(tmp_path: Path) -> None:
    path = _write(tmp_path)
    original = _YAML_FIXTURE.replace("id: beta", "id: alpha")
    path.write_text(original)
    with pytest.raises(r.ReconcileError, match="unique entry for 'alpha'"):
        r.apply_drifts(
            path, [{"id": "alpha", "field": "max_output_tokens", "theirs": 1}]
        )
    assert path.read_text() == original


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
    monkeypatch.setattr(sys, "argv", [name, *args, "--check"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module(name, run_name="__main__")

    assert exc.value.code == 1
    report = capsys.readouterr()
    assert report.err == ""
    assert "unservable" in report.out and "DEAD entr" in report.out
    assert "unpriced" in report.out and "no upstream source" in report.out
    assert "advisory" in report.out and "ours=False upstream=True" in report.out
    assert "override present but unjustified" in report.out


@pytest.mark.parametrize(
    ("failure", "message", "code"),
    [
        ("both-modes", "mutually exclusive", 2),
        ("dead-route", "refusing to --apply", 1),
        ("missing-anchor", "has no 'status:' anchor", 2),
    ],
)
def test_cli_refuses_unsafe_reconciliation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    failure: str,
    message: str,
    code: int,
) -> None:
    model = _entry(cost_per_1m_input=42)
    if failure == "dead-route":
        model.update(route="openrouter", model="fixture/absent")
    if failure == "missing-anchor":
        del model["status"]
        del model["cost_per_1m_input"]
    args = _offline_cli(tmp_path, model)
    args.append("--apply")
    if failure == "both-modes":
        args.append("--check")
    path = tmp_path / "registry.yaml"
    original = path.read_bytes()

    with pytest.raises(SystemExit) as exc:
        r.main(args)

    assert exc.value.code == code
    assert message in capsys.readouterr().err
    assert path.read_bytes() == original


def test_cli_apply_reports_updates_and_leaves_the_corrected_registry_untouched(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [*_offline_cli(tmp_path, _entry(cost_per_1m_input=42)), "--apply"]
    r.main(args)
    assert "Applied 1 corrected value(s)" in capsys.readouterr().out
    path = tmp_path / "registry.yaml"
    assert yaml.safe_load(path.read_text())["models"][0]["cost_per_1m_input"] == 0.6
    saved = path.stat()

    r.main(args)

    assert "Nothing to apply" in capsys.readouterr().out
    assert path.stat().st_mtime_ns == saved.st_mtime_ns
