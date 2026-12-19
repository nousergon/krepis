"""Exercise the packaged router tooling."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import yaml
from krepis.model_registry import entry_transport

from krepis import generate_litellm_proxy_config as g


def _registry(tmp_path: Path) -> Path:
    p = tmp_path / "reg.yaml"
    p.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "model_groups": {"low": ["alpha"], "high": ["beta"]},
                "models": [
                    {
                        "id": "alpha",
                        "name": "Alpha",
                        "provider": "deepseek",
                        "route": "direct",
                        "model": "alpha-1",
                        "status": "active",
                        "params": {"max_tokens": 100},
                    },
                    {
                        "id": "beta",
                        "name": "Beta",
                        "provider": "deepseek",
                        "route": "direct",
                        "model": "beta-1",
                        "status": "active",
                        "params": {"max_tokens": 100, "reasoning": {"effort": "max"}},
                    },
                    {
                        "id": "gone",
                        "name": "Gone",
                        "provider": "anthropic",
                        "route": "direct",
                        "model": "gone-1",
                        "status": "deprecated",
                        "params": {"max_tokens": 100},
                    },
                ],
            },
            sort_keys=False,
        )
    )
    return p


SECRET = "sk-do-not-touch-this-master-key"


def _config(tmp_path: Path, models: dict | None = None) -> Path:
    p = tmp_path / "opencode.jsonc"
    p.write_text(
        json.dumps(
            {
                "$schema": "https://opencode.ai/config.json",
                "provider": {
                    "deepseek": {
                        "npm": "@ai-sdk/openai-compatible",
                        "name": "DeepSeek",
                        "options": {
                            "baseURL": "http://router.example.invalid",
                            "apiKey": "unused",
                        },
                        "models": {
                            "deepseek-chat": {
                                "name": "DeepSeek Chat",
                                "tool_call": True,
                            }
                        },
                    },
                    "litellm": {
                        "npm": "@ai-sdk/openai-compatible",
                        "name": "LiteLLM Router",
                        "options": {
                            "baseURL": "http://relay.example.invalid/v1",
                            "apiKey": SECRET,
                        },
                        "models": models
                        if models is not None
                        else {"low": {"name": "low", "tool_call": True}},
                    },
                },
            },
            indent=2,
        )
    )
    return p


def _run(cfg: Path, reg: Path, *flags: str) -> subprocess.CompletedProcess:
    if "--working-tree" not in flags:
        flags = (*flags, "--working-tree")
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "krepis.sync_opencode_provider",
            *flags,
            "--path",
            str(cfg),
        ],
        capture_output=True,
        text=True,
        env={
            "LLM_MODEL_REGISTRY_PATH": str(reg),
            "PATH": "/usr/bin:/bin",
            "HOME": str(cfg.parent),
            "PYTHONPATH": os.pathsep.join(p for p in sys.path if p),
        },
    )


def _case_emits_groups_and_active_models(tmp_path):
    m = g.generate_opencode_models(_registry(tmp_path))
    assert set(m) == {"low", "high", "alpha", "beta"}


def _case_deprecated_model_is_not_offered(tmp_path):
    assert "gone" not in g.generate_opencode_models(_registry(tmp_path))


def _case_reasoning_flag_is_registry_derived(tmp_path):
    m = g.generate_opencode_models(_registry(tmp_path))
    assert m["beta"].get("reasoning") is True  # has params.reasoning
    assert "reasoning" not in m["alpha"]  # does not


def test_tool_call_asserted_for_every_entry(tmp_path):
    assert all(
        e["tool_call"] is True
        for e in g.generate_opencode_models(_registry(tmp_path)).values()
    )


def test_apply_preserves_the_master_key(tmp_path):
    cfg = _config(tmp_path)
    _run(cfg, _registry(tmp_path), "--apply")
    assert (
        json.loads(cfg.read_text())["provider"]["litellm"]["options"]["apiKey"]
        == SECRET
    )


def test_apply_touches_nothing_but_the_models_map(tmp_path):
    cfg = _config(tmp_path)
    before = json.loads(cfg.read_text())
    _run(cfg, _registry(tmp_path), "--apply")
    after = json.loads(cfg.read_text())

    del before["provider"]["litellm"]["models"]
    del after["provider"]["litellm"]["models"]
    assert before == after


def test_apply_leaves_sibling_providers_alone(tmp_path):
    cfg = _config(tmp_path)
    before = json.loads(cfg.read_text())["provider"]["deepseek"]
    _run(cfg, _registry(tmp_path), "--apply")
    assert json.loads(cfg.read_text())["provider"]["deepseek"] == before


def test_apply_is_idempotent(tmp_path):
    cfg, reg = _config(tmp_path), _registry(tmp_path)
    _run(cfg, reg, "--apply")
    first = cfg.read_text()
    assert _run(cfg, reg, "--check").returncode == 0
    _run(cfg, reg, "--apply")
    assert cfg.read_text() == first


def test_check_exits_nonzero_on_drift(tmp_path):
    assert _run(_config(tmp_path), _registry(tmp_path), "--check").returncode == 1


def test_check_does_not_write(tmp_path):
    cfg = _config(tmp_path)
    before = cfg.read_text()
    _run(cfg, _registry(tmp_path), "--check")
    assert cfg.read_text() == before


def test_stale_entry_is_removed_not_merged(tmp_path):
    cfg = _config(
        tmp_path, models={"retired-model": {"name": "Retired", "tool_call": True}}
    )
    _run(cfg, _registry(tmp_path), "--apply")
    assert (
        "retired-model"
        not in json.loads(cfg.read_text())["provider"]["litellm"]["models"]
    )


def test_missing_file_is_an_error_not_a_skip(tmp_path):
    r = _run(tmp_path / "nope.jsonc", _registry(tmp_path), "--check")
    assert r.returncode == 1 and "not found" in r.stderr


def test_jsonc_comment_fails_loud_and_names_the_line(tmp_path):
    cfg = tmp_path / "opencode.jsonc"
    cfg.write_text('{\n  // comment\n  "provider": {}\n}\n')
    r = _run(cfg, _registry(tmp_path), "--check")
    assert r.returncode == 1
    assert "plain JSON" in r.stderr and "Line 2" in r.stderr


def test_missing_litellm_block_is_an_error(tmp_path):
    cfg = tmp_path / "opencode.jsonc"
    cfg.write_text(json.dumps({"provider": {"deepseek": {}}}))
    r = _run(cfg, _registry(tmp_path), "--check")
    assert r.returncode == 1 and "provider.litellm" in r.stderr


def test_requires_exactly_one_mode(tmp_path):
    cfg, reg = _config(tmp_path), _registry(tmp_path)
    assert _run(cfg, reg).returncode == 1
    assert _run(cfg, reg, "--check", "--apply").returncode == 1


def test_live_registry_offers_every_group_and_no_deprecated_model(
    transport_contract_registry,
):
    m = g.generate_opencode_models(transport_contract_registry)
    reg = yaml.safe_load(transport_contract_registry.read_text())
    by_id = {entry["id"]: entry for entry in reg["models"]}
    for group, ids in reg["model_groups"].items():
        if all(entry_transport(by_id[mid]) == "native" for mid in ids):
            assert group not in m
        else:
            assert group in m
    for entry in reg["models"]:
        if entry.get("status") == "deprecated" or entry_transport(entry) == "native":
            assert entry["id"] not in m


_CASES_LIVE_REGISTRY_DOES_NOT_OFFER_THE_RETIRED_OPENROUTER_CLAUDE_MODELS = [
    "retired-one",
    "retired-two",
    "retired-three",
]


def test_live_registry_does_not_offer_the_retired_openrouter_claude_models(folded_case):
    for case_index, mid in enumerate(
        _CASES_LIVE_REGISTRY_DOES_NOT_OFFER_THE_RETIRED_OPENROUTER_CLAUDE_MODELS,
        start=1,
    ):
        with folded_case(row=case_index):
            assert mid not in g.generate_opencode_models(
                Path(__file__).parent / "fixtures" / "registry.yaml"
            )


def test_default_mode_consumes_the_committed_registry(tmp_path):
    """Without --working-tree the sync must NOT read the mutable bytes."""
    cfg = _config(tmp_path)

    bare = subprocess.run(
        [
            sys.executable,
            "-m",
            "krepis.sync_opencode_provider",
            "--check",
            "--path",
            str(cfg),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "LLM_MODEL_REGISTRY_PATH": str(_registry(tmp_path))},
    )
    assert bare.returncode != 0
    assert "--working-tree" in (bare.stderr + bare.stdout), (
        "the failure must name the opt-in flag, or an operator cannot act on it"
    )


def test_emits_groups_and_active_models(folded_case, tmp_path_factory) -> None:
    cases = (
        _case_emits_groups_and_active_models,
        _case_deprecated_model_is_not_offered,
        _case_reasoning_flag_is_registry_derived,
    )
    for run_case in cases:
        label = "test_" + run_case.__name__.removeprefix("_case_")
        with folded_case(case=label):
            tmp_path = tmp_path_factory.mktemp("scenario")
            run_case(tmp_path)
