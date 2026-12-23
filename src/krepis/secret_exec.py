"""Start a program with its SSM secrets in its environment.

``krepis.secret_exec`` reads each named parameter from SSM Parameter Store into
one environment variable, then becomes the named program in the same process:
nothing is written to disk and no secret value is ever placed on a command
line.

Command form::

    python -I -m krepis.secret_exec NAME=/parameter [NAME=/parameter ...] -- PROGRAM [ARGUMENT ...]

Every named secret is required: a parameter that cannot be read, or that is
empty in Parameter Store, stops the start rather than starting the program
with a missing or blank variable. Reading happens once, at start, so a secret
rotated in Parameter Store needs a restart of this process to take effect.

Example systemd unit (names invented)::

    [Service]
    ExecStart=/opt/example/venv/bin/python -I -m krepis.secret_exec API_KEY=/example/api_key -- /opt/example/bin/server --port 8000
"""

from __future__ import annotations

import os
import re
import sys
from typing import TYPE_CHECKING, cast

from botocore.exceptions import ClientError  # pyright: ignore[reportMissingTypeStubs]

from krepis.agent_slot.secret_files import ssm_secret
from krepis.aws_region import resolve_region
from krepis.safe_arguments import ArgumentParser

if TYPE_CHECKING:
    from typing import NoReturn

__all__ = ["main"]

# NAME=/parameter; no whitespace, no partial match, at least one character
# after the leading slash.
_PAIR_PATTERN = r"[A-Z_][A-Z0-9_]*=/.+"


def _reason(error: BaseException) -> str:
    """AWS's error code, or the exception type name — never the message."""
    if isinstance(error, ClientError):
        response: object = getattr(error, "response", None)
        if isinstance(response, dict):
            outer = cast("dict[object, object]", response)
            inner: object = outer.get("Error")
            if isinstance(inner, dict):
                nested = cast("dict[object, object]", inner)
                code: object = nested.get("Code")
                if isinstance(code, str) and code:
                    return code
    return type(error).__name__


def main(argv: list[str] | None = None) -> NoReturn:
    """Run the program named on the command line, then become it."""
    args = list(sys.argv[1:] if argv is None else argv)

    parser = ArgumentParser(prog="krepis.secret_exec")

    # Split at the first ``--`` before anything else is parsed, so an argument
    # of PROGRAM is never read as ours even when PROGRAM itself takes a ``--``.
    if "--" in args:
        index = args.index("--")
        left, right = args[:index], args[index + 1 :]
    else:
        left, right = args, []

    if not right:
        parser.refuse("no program to start: expected '-- PROGRAM'")

    program, arguments = right[0], right[1:]

    if not left:
        parser.refuse("no secrets to read: expected 'NAME=/parameter' before '--'")

    names: list[str] = []
    parameters: list[str] = []
    for position, text in enumerate(left, start=1):
        match = re.fullmatch(_PAIR_PATTERN, text)
        if match is None:
            # Never repeat the text: a secret can be typed in the wrong place.
            parser.refuse(f"argument {position} is not NAME=/parameter")
        name, parameter = text.split("=", 1)
        if name in names:
            parser.refuse(f"argument {position} repeats a NAME")
        names.append(name)
        parameters.append(parameter)

    if not os.path.isabs(program):
        parser.refuse("the program is not an absolute path")

    region = resolve_region()

    secrets: dict[str, str] = {}
    for name, parameter in zip(names, parameters):
        try:
            value = ssm_secret(parameter, region=region)
        except Exception as error:
            raise SystemExit(f"cannot read {name} ({_reason(error)})") from None
        value = value.strip()
        if not value:
            raise SystemExit(f"{name} is empty in Parameter Store")
        secrets[name] = value

    # A stored value wins over an inherited variable of the same name.
    # ``os.environ`` itself is left untouched.
    environment = {**os.environ, **secrets}

    try:
        os.execve(program, [program, *arguments], environment)
    except (OSError, ValueError) as error:
        # A ValueError here may quote a secret's value: name only the type.
        raise SystemExit(f"cannot start the program ({type(error).__name__})") from None

    raise AssertionError("os.execve returned without replacing the process")


if __name__ == "__main__":  # pragma: no cover
    main()
