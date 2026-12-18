"""Cursor subscription execution, using a real offline binary and supervisor."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Protocol

import pytest

from krepis import model_probe, router

PROMPT = "A prompt with spaces and $literal"
OPTIONS = ["--output-format", "json", "--force", "--model", "fixture-grok"]


class Install(Protocol):
    def __call__(self, output: str, code: int = 0, *, hang: bool = False,
                 expected_argv: list[str] | None = None) -> None: ...


Lane = tuple[Install, Path]


@pytest.fixture
def lane(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Lane:
    binary = tmp_path / "cursor-agent"

    def install(output: str, code: int = 0, *, hang: bool = False,
                expected_argv: list[str] | None = None) -> None:
        if expected_argv is None:
            expected_argv = ["-p", PROMPT, *OPTIONS]
        script = "signal.pause()\n" if hang else (
            f"assert sys.argv[1:] == {expected_argv!r}\n"
            "assert os.geteuid() == os.stat(__file__).st_uid\n"
            f"print({output!r})\nsys.exit({code})\n"
        )
        binary.write_text(f"#!{sys.executable}\nimport os, signal, sys\n{script}")
        binary.chmod(0o700)

    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps({"agent_registry": {
        "schema_version": 1,
        "agents": [{
            "id": "cursor-subscription", "name": "Cursor", "kind": "agent",
            "family": "cursor", "provider": "cursor", "status": "active",
            "billing": "subscription", "credential_type": "device_auth",
            "runs_via": {"argv": [str(binary), "-p", *OPTIONS], "prompt": "arg"},
        }],
        "agent_groups": {"cursor": ["cursor-subscription"]},
    }}))
    monkeypatch.setattr(router, "_find_registry", lambda: registry)
    return install, tmp_path


def test_cursor_subscription_runs_resolved_model_and_records_usage(lane: Lane) -> None:
    install, cwd = lane
    install(json.dumps({"type": "result", "subtype": "success", "result": "391",
                        "usage": {"input_tokens": 13, "output_tokens": 2}}))
    got = router.run_agent("cursor", PROMPT, cwd=cwd)
    assert (got.status, got.text, got.reason) == ("ok", "391", None)
    assert got.usage == {"input_tokens": 13, "output_tokens": 2}
    assert got.usage_unknown is False


def test_cursor_option_like_prompt_is_positional(lane: Lane) -> None:
    install, cwd = lane
    install('{"type":"result","result":"391"}', expected_argv=["-p", *OPTIONS, "--", "--version"])
    assert router.run_agent("cursor", "--version", cwd=cwd).status == "ok"


@pytest.mark.parametrize("output,code,reason", [
    ("Please sign in to Cursor", 1, "authentication_required"),
    ("Rate limit exceeded", 1, "rate_limited"),
    ('{"type":"result","is_error":true,"result":"Please sign in"}', 0, "authentication_required"),
    ("not json", 0, "agent_output_unreadable"),
    ('{"type":"result","result":42}', 0, "agent_output_unreadable"),
    ('{"type":"result","result":"391","usage":{"output_tokens":-1}}', 0, "agent_output_unreadable"),
])
def test_cursor_subscription_failures_are_named_without_output(
    lane: Lane, output: str, code: int, reason: str,
) -> None:
    install, cwd = lane
    install(output, code)
    got = router.run_agent("cursor", PROMPT, cwd=cwd)
    assert (got.status, got.reason, got.text) == ("fail", reason, "")
    assert output not in str(got)


@pytest.mark.parametrize("text,status,reason", [
    ("391", "ok", None),
    ("390", "fail", "wrong_answer"),
])
def test_cursor_probe_grades_runner_and_keeps_usage(
    lane: Lane, monkeypatch: pytest.MonkeyPatch, text: str, status: str, reason: str | None,
) -> None:
    install, _cwd = lane
    # The probe owns its arithmetic prompt; this test's binary checks the argv
    # contract above using a smaller fixed prompt instead.
    monkeypatch.setattr(model_probe, "PROMPT_SYSTEM", "")
    monkeypatch.setattr(model_probe, "PROMPT_USER", PROMPT)
    install(json.dumps({"type": "result", "result": text, "usage": {"output_tokens": 2}}))
    got = model_probe.probe_agent("cursor-subscription")
    assert (got.status, got.reason) == (status, reason)
    assert got.calls[0]["output_tokens"] == 2
    assert got.calls[0]["usage_unknown"] is False


def test_cursor_probe_records_timeout(lane: Lane, monkeypatch: pytest.MonkeyPatch) -> None:
    install, _cwd = lane
    monkeypatch.setattr(model_probe, "PROMPT_SYSTEM", "")
    monkeypatch.setattr(model_probe, "PROMPT_USER", PROMPT)
    install("", hang=True)
    got = model_probe.probe_agent("cursor-subscription", deadline_s=0.2)
    assert (got.status, got.reason) == ("fail", "call_timeout")
    assert got.calls[0]["reason"] == "call_timeout"
    assert got.calls[0]["usage_unknown"] is True


def test_cursor_missing_usage_is_unknown(lane: Lane) -> None:
    install, cwd = lane
    install('{"type":"result","result":"391"}')
    assert router.run_agent("cursor", PROMPT, cwd=cwd).usage_unknown is True


@pytest.mark.parametrize("key", ["CURSOR_API_KEY", "GROK_BUILD_API_KEY", "CURSOR_AUTH_TOKEN",
                                  "CURSOR_TOKEN_COMMAND", "CURSOR_API_ENDPOINT", "CURSOR_WEBSITE_URL"])
def test_cursor_subscription_excludes_inherited_credential_override(
    lane: Lane, monkeypatch: pytest.MonkeyPatch, key: str,
) -> None:
    install, cwd = lane
    install('{"type":"result","result":"391"}')
    binary = cwd / "cursor-agent"
    binary.write_text(binary.read_text().replace("import os, signal, sys",
                                                "import os, signal, sys\nassert " + repr(key) + " not in os.environ"))
    monkeypatch.setenv(key, "fixture-override")
    got = router.run_agent("cursor", PROMPT, cwd=cwd)
    assert (got.status, got.reason, got.text) == ("ok", None, "391")
    assert "fixture-override" not in str(got)


def test_cursor_nonexecutable_cli_is_a_probe_failure(lane: Lane) -> None:
    install, cwd = lane
    install('{"type":"result","result":"391"}')
    (cwd / "cursor-agent").chmod(0o600)
    got = model_probe.probe_agent("cursor-subscription")
    assert got.status == "fail"
