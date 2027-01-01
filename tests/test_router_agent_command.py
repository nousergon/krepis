"""Callers and probes share the router's agent command construction."""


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
