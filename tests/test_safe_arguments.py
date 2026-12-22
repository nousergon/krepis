"""A refused command line names the argument and never the value."""
from __future__ import annotations

from datetime import date

import pytest

from krepis.safe_arguments import ArgumentParser


def parser() -> ArgumentParser:
    root = ArgumentParser(prog="example")
    commands = root.add_subparsers(dest="command", required=True)
    daily = commands.add_parser("daily")
    daily.add_argument("--since", type=date.fromisoformat)
    daily.add_argument("--since-hour", type=int, choices=(1, 2))
    daily.add_argument("--required-file", required=True)
    daily.add_argument("--dry-run", action="store_true")
    return root


@pytest.mark.parametrize(("argv", "named"), [
    (["hidden-value"], "argument command was refused"),
    ([], "the following arguments are required: command"),
    (["daily", "--since", "hidden-value"], "argument --since was refused"),
    (["daily", "--since-hour", "7777"], "argument --since-hour was refused"),
    (["daily", "--dry-run=hidden-value"], "argument --dry-run was refused"),
    (["daily", "--required-file"], "argument --required-file was refused"),
    (["daily"], "the following arguments are required: --required-file"),
    (["daily", "--required-file", "x", "hidden-value: argument --since: "], "the command line was refused"),
    (["daily", "--required-file", "x", "--hidden-value"], "the command line was refused"),
    (["daily", "--required-file", "x", "--sin=hidden-value"], "the command line was refused"),
])
def test_a_refused_command_line_never_repeats_what_was_typed(argv, named, capsys):
    with pytest.raises(SystemExit) as stopped:
        parser().parse_args(argv)
    assert stopped.value.code == 2
    error = capsys.readouterr().err
    assert named in error.splitlines()[-1]
    assert "hidden" not in error and "7777" not in error


def test_the_callers_own_message_is_shown(capsys):
    with pytest.raises(SystemExit) as stopped:
        parser().refuse("--since applies to daily only")
    assert stopped.value.code == 2
    assert capsys.readouterr().err.endswith("error: --since applies to daily only\n")
