"""Tests for ``krepis.secret_exec``.

Each test is named for the production failure it prevents.
"""

from __future__ import annotations

import os
from typing import NoReturn

import pytest
from botocore.exceptions import ClientError  # pyright: ignore[reportMissingTypeStubs]

from krepis import secret_exec

# An invented AWS error message: it names an account, a role and the parameter,
# none of which the exit text may show.
LEAKY_MESSAGE = (
    "User assumed-role/ExampleRole/session is not authorized to perform "
    "ssm:GetParameter on parameter /example/api_key in the example account"
)


@pytest.fixture
def execve_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list[str], dict[str, str]]]:
    """Record ``os.execve`` calls instead of replacing the process."""
    calls: list[tuple[str, list[str], dict[str, str]]] = []

    def fake_execve(path: str, argv: list[str], env: dict[str, str]) -> NoReturn:
        calls.append((path, argv, env))
        raise AssertionError("execve returned to the caller")

    monkeypatch.setattr(os, "execve", fake_execve)
    monkeypatch.setenv("AWS_REGION", "eu-example-1")
    return calls


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Patch the SSM read; ``main`` must ask this, never AWS."""
    values: dict[str, str] = {}

    def fake_ssm_secret(parameter: str, *, region: str) -> str:
        assert region == "eu-example-1"
        return values[parameter]

    monkeypatch.setattr(secret_exec, "ssm_secret", fake_ssm_secret)
    return values


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch, store: dict[str, str]) -> list[str]:
    """Record every parameter ``main`` asked for, in order."""
    seen: list[str] = []
    original = secret_exec.ssm_secret

    def recording(parameter: str, *, region: str) -> str:
        seen.append(parameter)
        return original(parameter, region=region)

    monkeypatch.setattr(secret_exec, "ssm_secret", recording)
    return seen


def test_the_program_gets_its_secrets_and_its_arguments_unchanged(
    execve_calls: list[tuple[str, list[str], dict[str, str]]],
    store: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store["/example/api_key"] = "key-value\n"
    store["/example/db_password"] = "db-value"

    # An inherited variable shares a NAME with a secret: the stored value wins.
    monkeypatch.setenv("API_KEY", "inherited-value")
    monkeypatch.setenv("UNRELATED", "kept")
    before = dict(os.environ)

    with pytest.raises(AssertionError):
        secret_exec.main(
            [
                "API_KEY=/example/api_key",
                "DB_PASSWORD=/example/db_password",
                "--",
                "/opt/example/bin/server",
                "--port",
                "8000",
                "--",
                "A=/b",
            ]
        )

    ((path, argv, env),) = execve_calls
    assert path == "/opt/example/bin/server"
    assert argv == [
        "/opt/example/bin/server",
        "--port",
        "8000",
        "--",
        "A=/b",
    ]
    # The trailing newline is stripped from the stored value.
    assert env["API_KEY"] == "key-value"
    assert env["DB_PASSWORD"] == "db-value"
    assert env["UNRELATED"] == "kept"
    # ``os.environ`` itself is never modified.
    assert dict(os.environ) == before


def test_an_empty_secret_stops_the_start(
    execve_calls: list[tuple[str, list[str], dict[str, str]]],
    store: dict[str, str],
) -> None:
    store["/example/api_key"] = "   \n"

    with pytest.raises(SystemExit) as excinfo:
        secret_exec.main(["API_KEY=/example/api_key", "--", "/opt/example/bin/server"])

    assert str(excinfo.value) == "API_KEY is empty in Parameter Store"
    assert execve_calls == []


def test_a_lost_list_of_secrets_stops_the_start(
    execve_calls: list[tuple[str, list[str], dict[str, str]]],
    reads: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A settings file that lost its list of secrets must not start the program.
    with pytest.raises(SystemExit) as excinfo:
        secret_exec.main(["--", "/opt/example/bin/server"])

    assert excinfo.value.code == 2
    assert reads == []
    assert execve_calls == []
    assert "/opt/example/bin/server" not in capsys.readouterr().err


def test_a_refused_read_shows_the_error_code_but_no_account_or_role(
    execve_calls: list[tuple[str, list[str], dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def denied(parameter: str, *, region: str) -> str:
        raise ClientError(
            {"Error": {"Code": "AccessDeniedException", "Message": LEAKY_MESSAGE}},
            "GetParameter",
        )

    monkeypatch.setattr(secret_exec, "ssm_secret", denied)

    with pytest.raises(SystemExit) as excinfo:
        secret_exec.main(["API_KEY=/example/api_key", "--", "/opt/example/bin/server"])
    text = str(excinfo.value)
    assert text == "cannot read API_KEY (AccessDeniedException)"
    assert "assumed-role" not in text
    assert "ExampleRole" not in text
    assert "/example/api_key" not in text
    assert execve_calls == []

    def broken(parameter: str, *, region: str) -> str:
        raise ConnectionError(LEAKY_MESSAGE)

    monkeypatch.setattr(secret_exec, "ssm_secret", broken)

    with pytest.raises(SystemExit) as excinfo:
        secret_exec.main(["API_KEY=/example/api_key", "--", "/opt/example/bin/server"])
    text = str(excinfo.value)
    assert text == "cannot read API_KEY (ConnectionError)"
    assert "assumed-role" not in text
    assert "ExampleRole" not in text
    assert execve_calls == []


@pytest.mark.parametrize(
    ("argv", "bad_input"),
    [
        # No ``--`` at all.
        (["API_KEY=/example/api_key", "/opt/example/bin/server"], "API_KEY=/example/api_key"),
        # A ``--`` with no PROGRAM after it.
        (["API_KEY=/example/api_key", "--"], "API_KEY"),
        # A pair whose parameter has no leading slash.
        (["API_KEY=example/api_key", "--", "/opt/example/bin/server"], "example/api_key"),
        # A NAME given twice.
        (
            ["API_KEY=/example/api_key", "API_KEY=/example/other", "--", "/opt/example/bin/server"],
            "API_KEY=/example/other",
        ),
        # A relative PROGRAM: os.execve does not search PATH.
        (["API_KEY=/example/api_key", "--", "server"], "server"),
    ],
)
def test_a_bad_command_line_is_refused_without_repeating_it(
    argv: list[str],
    bad_input: str,
    execve_calls: list[tuple[str, list[str], dict[str, str]]],
    reads: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        secret_exec.main(argv)

    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    # A refusal never repeats what was typed.
    assert bad_input not in err
    # Nothing was read and nothing was started.
    assert reads == []
    assert execve_calls == []
