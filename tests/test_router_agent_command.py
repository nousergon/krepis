"""Callers and probes share the router's agent command construction."""

import json
import sys

import pytest

from krepis import router


def test_agent_command_puts_the_flags_right_after_exec():
    argv = ["agent", "--model", "example", "exec", "-"]
    flags = ["--sandbox", "read-only", "--json"]
    assert router.agent_command(argv, flags) == [
        "agent", "--model", "example", "exec", "--sandbox", "read-only", "--json", "-",
    ]
    assert argv == ["agent", "--model", "example", "exec", "-"]
    assert flags == ["--sandbox", "read-only", "--json"]
    assert router.agent_command(tuple(argv), ()) == argv


def test_agent_command_refuses_an_argv_without_exec():
    with pytest.raises(ValueError, match="no exec"):
        router.agent_command(["agent", "-p"], ["--json"])


@pytest.mark.parametrize("existing", [["--sandbox", "write"], ["--sandbox=write"]])
@pytest.mark.parametrize("flags", [["--sandbox", "read-only"], ["--sandbox=read-only"]])
def test_agent_command_refuses_a_flag_the_registry_argv_already_sets(existing, flags):
    with pytest.raises(ValueError, match="already sets"):
        router.agent_command(["agent", "exec", *existing, "-"], flags)


@pytest.fixture
def registry(tmp_path, monkeypatch):
    def write(prompt="stdin", argv=None):
        path = tmp_path / "registry.json"
        path.write_text(json.dumps({
            "models": [{"id": "api-one", "model": "example", "route": "direct",
                        "provider": "fixture", "status": "active", "reachable_from": ["laptop"]}],
            "model_groups": {"low": ["api-one"]},
            "agent_registry": {
                "schema_version": 1,
                "agent_groups": {"agents": ["agent-one"]},
                "plans": {"plan-agent": "agent-one"},
                "agents": [{
                    "id": "agent-one", "name": "Example agent", "kind": "agent",
                    "family": "example", "provider": "example", "status": "active",
                    "billing": "subscription", "credential_type": "subscription_login",
                    "runs_via": {"argv": argv or ["agent", "exec", "-"], "prompt": prompt},
                }],
            },
        }))
        monkeypatch.setenv("LLM_MODEL_REGISTRY_PATH", str(path))
    return write


@pytest.mark.parametrize("prompt", ["stdin", "arg"])
@pytest.mark.parametrize("name", ["agent-one", "agents", "plan-agent"])
@pytest.mark.parametrize("flags", [[], ["--sandbox", "read-only", "--json"]])
def test_agent_command_cli_prints_the_final_argv_and_prompt_channel(registry, monkeypatch, capsys, prompt, name, flags):
    registry(prompt)
    monkeypatch.setattr(sys, "argv", ["krepis.router", "agent-command", name,
                                    *[f"--flag={flag}" for flag in flags]])
    with pytest.raises(SystemExit) as exc:
        router._cli()
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert json.loads(captured.out) == {
        "registry_id": "agent-one", "argv": ["agent", "exec", *flags, "-"], "prompt": prompt,
    }


def test_agent_command_cli_refuses_an_api_target(registry, monkeypatch, capsys):
    registry()
    monkeypatch.setattr(router, "resolve_model_structured", lambda name, **kwargs: {"registry_id": name})
    monkeypatch.setattr(sys, "argv", ["krepis.router", "agent-command", "api-one"])
    with pytest.raises(SystemExit) as exc:
        router._cli()
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines() == ["krepis.router agent-command: target is not an agent"]


@pytest.mark.parametrize("argv", [["agent", "-p"], ["agent", "exec", "--json", "-"]])
def test_agent_command_cli_reports_invalid_commands_without_a_traceback(registry, monkeypatch, capsys, argv):
    registry(argv=argv)
    monkeypatch.setattr(sys, "argv", ["krepis.router", "agent-command", "agent-one", "--flag=--json"])
    with pytest.raises(SystemExit) as exc:
        router._cli()
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert len(captured.err.splitlines()) == 1
    assert "lane argv has no exec subcommand or already sets" in captured.err
