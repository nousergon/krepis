"""Required secrets must reach the child, and failures must not disclose inputs."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import NoReturn

import pytest
from botocore.exceptions import ClientError

from krepis import secret_exec

PROGRAM = "/opt/example/bin/server"
PARAMETER = "/example/api_key"
PAIR = f"API_KEY={PARAMETER}"
# Use explicit ARN placeholders, never a concrete account or cloud resource.
# The message is opaque to the launcher; only the SDK error code is exposed.
LEAKY_MESSAGE = (
    f"arn:<partition>:iam::<account>:role/<role> cannot read {PARAMETER}"
)


class ReplacedProcess(BaseException):
    """Successful exec never returns to the caller."""


@dataclass
class Boundary:
    values: dict[str, str] = field(default_factory=dict)
    reads: list[tuple[str, str]] = field(default_factory=list)
    starts: list[tuple[str, list[str], dict[str, str]]] = field(default_factory=list)
    regions: int = 0


@pytest.fixture
def boundary(monkeypatch: pytest.MonkeyPatch) -> Boundary:
    state = Boundary()
    monkeypatch.setenv("AWS_REGION", "eu-example-1")
    original_region = secret_exec.resolve_region

    def region() -> str:
        state.regions += 1
        return original_region()

    def read(parameter: str, *, region: str) -> str:
        state.reads.append((parameter, region))
        if parameter not in state.values:
            raise ClientError(
                {"Error": {"Code": "ParameterNotFound", "Message": LEAKY_MESSAGE}},
                "GetParameter",
            )
        return state.values[parameter]

    def start(path: str, argv: list[str], env: dict[str, str]) -> NoReturn:
        state.starts.append((path, argv, env))
        raise ReplacedProcess

    monkeypatch.setattr(secret_exec, "resolve_region", region)
    monkeypatch.setattr(secret_exec, "ssm_secret", read)
    monkeypatch.setattr(os, "execve", start)
    return state


def test_the_program_gets_its_secrets_and_its_arguments_unchanged(
    boundary: Boundary, monkeypatch: pytest.MonkeyPatch,
) -> None:
    boundary.values.update({PARAMETER: "key-value\n", "/example/db_password": "db-value"})
    monkeypatch.setenv("API_KEY", "inherited-value")
    monkeypatch.setenv("UNRELATED", "kept")
    before = dict(os.environ)
    arguments = ["--port", "8000", "--", "A=/b"]
    # Exercise the module's normal sys.argv entry, including its first separator.
    monkeypatch.setattr(
        "sys.argv",
        ["krepis.secret_exec", PAIR, "DB_PASSWORD=/example/db_password", "--", PROGRAM, *arguments],
    )
    with pytest.raises(ReplacedProcess):
        secret_exec.main()

    assert boundary.starts == [
        (PROGRAM, [PROGRAM, *arguments], {**before, "API_KEY": "key-value", "DB_PASSWORD": "db-value"})
    ]
    assert boundary.reads == [
        (PARAMETER, "eu-example-1"), ("/example/db_password", "eu-example-1")
    ]
    assert boundary.regions == 1
    assert dict(os.environ) == before


def test_an_empty_secret_stops_the_start(boundary: Boundary) -> None:
    boundary.values[PARAMETER] = " \n\t"
    with pytest.raises(SystemExit) as stopped:
        secret_exec.main([PAIR, "--", PROGRAM])
    assert str(stopped.value) == "API_KEY is empty in Parameter Store"
    assert boundary.starts == []


def test_a_lost_list_of_secrets_stops_the_start(
    boundary: Boundary, capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as stopped:
        secret_exec.main(["--", PROGRAM])
    assert stopped.value.code == 2
    assert PROGRAM not in capsys.readouterr().err
    assert boundary.reads == []
    assert boundary.regions == 0
    assert boundary.starts == []


@pytest.mark.parametrize("aws_error", [True, False], ids=["access-denied", "connection-lost"])
def test_a_refused_read_shows_the_error_code_but_no_account_or_role(
    aws_error: bool, boundary: Boundary, monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = (
        ClientError(
            {"Error": {"Code": "AccessDeniedException", "Message": LEAKY_MESSAGE}}, "GetParameter"
        )
        if aws_error else ConnectionError(LEAKY_MESSAGE)
    )

    def denied(parameter: str, *, region: str) -> str:
        raise error

    monkeypatch.setattr(secret_exec, "ssm_secret", denied)
    with pytest.raises(SystemExit) as stopped:
        secret_exec.main([PAIR, "--", PROGRAM])
    reason = "AccessDeniedException" if aws_error else "ConnectionError"
    assert str(stopped.value) == f"cannot read API_KEY ({reason})"
    assert LEAKY_MESSAGE not in str(stopped.value)
    assert stopped.value.__suppress_context__
    assert boundary.starts == []


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param([PAIR, PROGRAM], id="missing-separator"),
        pytest.param([PAIR, "--"], id="missing-program"),
        pytest.param(["API_KEY=example/api_key", "--", PROGRAM], id="relative-parameter"),
        pytest.param([PAIR, "API_KEY=/example/other", "--", PROGRAM], id="duplicate-name"),
        pytest.param([PAIR, "--", "server"], id="relative-program"),
        pytest.param([PAIR, "--help", "--", PROGRAM], id="option-in-pairs"),
        pytest.param(["api_key=/example/key", "--", PROGRAM], id="lowercase-name"),
        pytest.param(["API_KEY=/", "--", PROGRAM], id="empty-parameter"),
        pytest.param(["API_KEY=/example/key\n", "--", PROGRAM], id="partial-match"),
    ],
)
def test_a_bad_command_line_is_refused_without_repeating_it(
    argv: list[str], boundary: Boundary, capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as stopped:
        secret_exec.main(argv)
    assert stopped.value.code == 2
    error = capsys.readouterr().err
    for word in argv:
        if word != "--":
            assert word not in error
    if "--help" in argv:
        assert "argument 2 is not NAME=/parameter" in error
    assert boundary.reads == []
    assert boundary.regions == 0
    assert boundary.starts == []


@pytest.mark.parametrize("error_type", [OSError, ValueError], ids=["os-error", "invalid-value"])
def test_a_failed_exec_does_not_disclose_a_secret(
    error_type: type[Exception], boundary: Boundary, monkeypatch: pytest.MonkeyPatch,
) -> None:
    boundary.values[PARAMETER] = "stored-secret"

    def failed(path: str, argv: list[str], env: dict[str, str]) -> NoReturn:
        raise error_type(env["API_KEY"])

    monkeypatch.setattr(os, "execve", failed)
    with pytest.raises(SystemExit) as stopped:
        secret_exec.main([PAIR, "--", PROGRAM])
    assert str(stopped.value) == f"cannot start the program ({error_type.__name__})"
    assert stopped.value.__suppress_context__
