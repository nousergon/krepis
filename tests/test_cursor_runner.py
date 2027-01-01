"""Cursor subscription execution, using a real offline binary and supervisor."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Protocol

import pytest

from krepis import cursor_runner, model_probe, router


class Install(Protocol):
    def __call__(self, output: str, code: int = 0) -> None: ...


Lane = tuple[Install, Path]


@pytest.fixture
def lane(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Lane:
    binary = tmp_path / "cursor-agent"
    def install(output: str, code: int = 0) -> None:
        binary.write_text("#!" + sys.executable + "\nimport json,sys\n"
                          + "assert sys.argv[1:] == ['-p','--output-format','json','--force','--model','fixture-grok','prompt']\n"
                          + "print(" + repr(output) + ")\nsys.exit(" + str(code) + ")\n")
        binary.chmod(0o700)
    answer = {"kind": "agent", "registry_id": "cursor-subscription", "provider": "cursor",
              "argv": [str(binary), "-p", "--output-format", "json", "--force", "--model", "fixture-grok"],
              "prompt": "arg"}
    def resolve(name: str) -> dict[str, object]:
        return dict(answer)
    monkeypatch.setattr(router, "resolve_agent_structured", resolve)
    return install, tmp_path


def test_cursor_subscription_runs_resolved_model_and_records_usage(lane: Lane) -> None:
    install, cwd = lane
    install(json.dumps({"type": "result", "subtype": "success", "result": "391",
                        "usage": {"input_tokens": 13, "output_tokens": 2}}))
    got = cursor_runner.run_resolved(router.resolve_agent_structured("cursor"), "prompt", cwd=cwd)
    assert (got.status, got.text, got.reason) == ("ok", "391", None)
    assert got.usage == {"input_tokens": 13, "output_tokens": 2}
    assert got.usage_unknown is False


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
    got = cursor_runner.run_resolved(router.resolve_agent_structured("cursor"), "prompt", cwd=cwd)
    assert (got.status, got.reason, got.text) == ("fail", reason, "")
    assert output not in str(got)


def test_cursor_probe_grades_runner_and_keeps_usage(lane: Lane, monkeypatch: pytest.MonkeyPatch) -> None:
    install, _cwd = lane
    # The probe owns its arithmetic prompt; this test's binary checks the argv
    # contract above using a smaller fixed prompt instead.
    monkeypatch.setattr(model_probe, "PROMPT_SYSTEM", "")
    monkeypatch.setattr(model_probe, "PROMPT_USER", "prompt")
    install('{"type":"result","result":"391","usage":{"output_tokens":2}}')
    got = model_probe.probe_agent("cursor-subscription")
    assert got.status == "ok"
    assert got.calls[0]["output_tokens"] == 2
    assert got.calls[0]["usage_unknown"] is False


def test_cursor_missing_usage_is_unknown(lane: Lane) -> None:
    install, cwd = lane
    install('{"type":"result","result":"391"}')
    assert cursor_runner.run_resolved(router.resolve_agent_structured("cursor"), "prompt", cwd=cwd).usage_unknown is True


@pytest.mark.parametrize("key", ["CURSOR_API_KEY", "GROK_BUILD_API_KEY", "CURSOR_AUTH_TOKEN",
                                  "CURSOR_TOKEN_COMMAND", "CURSOR_API_ENDPOINT", "CURSOR_WEBSITE_URL"])
def test_cursor_subscription_excludes_inherited_credential_override(
    lane: Lane, monkeypatch: pytest.MonkeyPatch, key: str,
) -> None:
    install, cwd = lane
    install('{"type":"result","result":"391"}')
    binary = cwd / "cursor-agent"
    binary.write_text(binary.read_text().replace("import json,sys", "import json,sys,os\nassert " + repr(key) + " not in os.environ"))
    monkeypatch.setenv(key, "fixture-override")
    got = cursor_runner.run_resolved(router.resolve_agent_structured("cursor"), "prompt", cwd=cwd)
    assert (got.status, got.reason, got.text) == ("ok", None, "391")
    assert "fixture-override" not in str(got)


def test_cursor_nonexecutable_cli_is_a_probe_failure(lane: Lane) -> None:
    install, cwd = lane
    install('{"type":"result","result":"391"}')
    (cwd / "cursor-agent").chmod(0o600)
    got = model_probe.probe_agent("cursor-subscription")
    assert got.status == "fail"
