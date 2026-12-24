"""Tests for ``python -m krepis.pricing.check``.

Each test is named for the failure it prevents. The catalogue is replaced
rather than fetched: these tests check the comparison, not the network.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from krepis.pricing import check


def _catalogue(input_per_m: float, output_per_m: float) -> dict[str, dict[str, object]]:
    """A one-model LiteLLM price map, in per-token units like the real one."""
    return {
        "deepseek/deepseek-chat": {
            "input_cost_per_token": input_per_m / 1_000_000,
            "output_cost_per_token": output_per_m / 1_000_000,
        },
    }


def _write_registry(tmp_path: Path, *, input_per_m: float, output_per_m: float,
                    overrides: dict[str, str] | None = None) -> Path:
    lines = [
        "models:",
        "  - id: deepseek-chat",
        "    model: deepseek-chat",
        "    provider: deepseek",
        "    route: direct",
        "    status: active",
        f"    cost_per_1m_input: {input_per_m}",
        f"    cost_per_1m_output: {output_per_m}",
    ]
    if overrides:
        lines.append("    pricing_overrides:")
        lines += [f"      {k}: {v!r}" for k, v in overrides.items()]
    path = tmp_path / "registry.yaml"
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """The command must never reach for a price; a real fetch fails loudly."""
    def _boom(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("check must not fetch prices")

    monkeypatch.setattr(check._reconciler, "load_litellm_prices", _boom)
    monkeypatch.setattr(check._reconciler, "_fetch_json", _boom)


def test_a_changed_provider_price_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """A 1% drift in one field exits 1 and names that model and field."""
    monkeypatch.setattr(
        check, "load_catalogue",
        lambda: (_catalogue(1.00, 2.00), "9.9.9"),
    )
    registry = _write_registry(tmp_path, input_per_m=1.01, output_per_m=2.00)

    assert check.run(registry) == 1

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    findings = [line for line in lines if line.get("model") is not None]
    assert len(findings) == 1
    assert findings[0]["model"] == "deepseek-chat"
    assert findings[0]["field"] == "cost_per_1m_input"
    assert lines[-1]["findings"] == 1
    assert lines[-1]["litellm"] == "9.9.9"

    # Equal prices are a pass.
    registry = _write_registry(tmp_path, input_per_m=1.00, output_per_m=2.00)
    assert check.run(registry) == 0

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    findings = [line for line in lines if "model" in line]
    assert findings == []
    assert lines[-1]["findings"] == 0


def test_a_stated_reason_covers_only_its_own_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """An override on input does not excuse a difference in output."""
    monkeypatch.setattr(
        check, "load_catalogue",
        lambda: (_catalogue(1.00, 2.00), "9.9.9"),
    )
    registry = _write_registry(
        tmp_path, input_per_m=1.50, output_per_m=2.50,
        overrides={"cost_per_1m_input": "special rate"},
    )

    assert check.run(registry) == 1

    findings = [
        json.loads(line) for line in capsys.readouterr().out.splitlines()
    ]
    fields = [f["field"] for f in findings if f.get("field") is not None]
    assert fields == ["cost_per_1m_output"]


def test_a_reason_that_is_no_longer_needed_is_a_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """An override whose field now matches the catalogue is itself a finding."""
    monkeypatch.setattr(
        check, "load_catalogue",
        lambda: (_catalogue(1.00, 2.00), "9.9.9"),
    )
    registry = _write_registry(
        tmp_path, input_per_m=1.00, output_per_m=2.00,
        overrides={"cost_per_1m_input": "special rate that no longer applies"},
    )

    assert check.run(registry) == 1

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    findings = [line for line in lines if "model" in line]
    assert [f["field"] for f in findings] == ["cost_per_1m_input"]


def test_an_empty_catalogue_is_never_a_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty catalogue is exit 2, never 0."""
    monkeypatch.setattr(check, "load_catalogue", lambda: ({}, "9.9.9"))
    registry = _write_registry(tmp_path, input_per_m=1.00, output_per_m=2.00)

    assert check.run(registry) == 2


def test_an_unreadable_registry_is_never_a_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A registry that cannot be read is exit 2, never 0."""
    monkeypatch.setattr(
        check, "load_catalogue", lambda: (_catalogue(1.00, 2.00), "9.9.9"),
    )

    assert check.run(tmp_path / "absent.yaml") == 2


def test_an_unlisted_model_is_reported_but_is_no_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """A model the catalogue does not name prints ``not listed`` and exits 0."""
    monkeypatch.setattr(
        check, "load_catalogue", lambda: (_catalogue(1.00, 2.00), "9.9.9"),
    )
    registry = _write_registry(tmp_path, input_per_m=1.00, output_per_m=2.00)
    registry.write_text(registry.read_text().replace(
        "    model: deepseek-chat", "    model: a-model-nobody-lists",
    ))

    assert check.run(registry) == 0

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines[0]["catalogue"] == "not listed"
    assert lines[-1]["not_listed"] == 1
    assert lines[-1]["findings"] == 0


def test_a_responses_prefix_is_stripped_before_the_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``responses/`` is a route marker, not part of the catalogue key."""
    monkeypatch.setattr(
        check, "load_catalogue", lambda: (_catalogue(1.00, 2.00), "9.9.9"),
    )
    registry = _write_registry(tmp_path, input_per_m=1.00, output_per_m=2.00)
    registry.write_text(registry.read_text().replace(
        "    model: deepseek-chat", "    model: responses/deepseek-chat",
    ))

    assert check.run(registry) == 0


def test_openrouter_and_chaos_probe_rows_are_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """OpenRouter rows and chaos-only rows are not compared with the catalogue."""
    monkeypatch.setattr(
        check, "load_catalogue", lambda: (_catalogue(1.00, 2.00), "9.9.9"),
    )
    path = tmp_path / "registry.yaml"
    path.write_text(
        "models:\n"
        "  - id: or-row\n"
        "    model: deepseek-chat\n"
        "    provider: deepseek\n"
        "    route: openrouter\n"
        "    status: active\n"
        "    cost_per_1m_input: 99.0\n"
        "  - id: chaos-row\n"
        "    model: deepseek-chat\n"
        "    provider: deepseek\n"
        "    route: direct\n"
        "    status: active\n"
        "    model_groups: [chaos_probe]\n"
        "    cost_per_1m_input: 99.0\n"
    )

    assert check.run(path) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["findings"] == 0
