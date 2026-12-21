"""Exercise the packaged router tooling."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

from krepis import reconcile_litellm_config as r


def test_gen_python_defaults_to_the_declared_krepis_venv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEN_PYTHON", raising=False)
    import importlib

    importlib.reload(r)
    assert r.GEN_PYTHON == sys.executable


def test_gen_python_respects_an_operator_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEN_PYTHON", "/custom/python")
    import importlib

    importlib.reload(r)
    try:
        assert r.GEN_PYTHON == "/custom/python"
    finally:
        monkeypatch.delenv("GEN_PYTHON", raising=False)
        importlib.reload(r)


def test_regenerate_config_invokes_gen_python_not_sys_executable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CONFIG_DIR", str(tmp_path))
    registry = Path(__file__).with_name("fixtures") / "LLM_MODEL_REGISTRY.yaml"
    monkeypatch.setenv("LLM_MODEL_REGISTRY_PATH", str(registry))
    monkeypatch.setattr(r, "GEN_PYTHON", "/fixture/venv/bin/python")

    captured_cmd: list[str] = []

    def _fake_run(cmd, **kwargs):  # noqa: ANN001
        captured_cmd.extend(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="model_list: []\n", stderr="")

    monkeypatch.setattr(r.subprocess, "run", _fake_run)

    assert r.regenerate_config() is True
    assert captured_cmd[0] == "/fixture/venv/bin/python"
    assert captured_cmd[0] != sys.executable
    assert captured_cmd[1:] == ["-m", "krepis.generate_litellm_proxy_config"]


def test_regenerate_config_names_a_missing_interpreter_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing declared interpreter is a DIFFERENT, louder failure than a"""
    monkeypatch.setenv("CONFIG_DIR", str(tmp_path))
    registry = Path(__file__).with_name("fixtures") / "LLM_MODEL_REGISTRY.yaml"
    monkeypatch.setenv("LLM_MODEL_REGISTRY_PATH", str(registry))
    monkeypatch.setattr(r, "GEN_PYTHON", "/nonexistent/python")

    def _raise_not_found(cmd, **kwargs):  # noqa: ANN001
        raise FileNotFoundError(2, "No such file or directory", cmd[0])

    monkeypatch.setattr(r.subprocess, "run", _raise_not_found)

    with mock.patch.object(r.log, "error") as mock_error:
        assert r.regenerate_config() is False
        assert mock_error.called
        message = mock_error.call_args[0][0] % mock_error.call_args[0][1:]
        assert "not found" in message
        assert "/nonexistent/python" in message
