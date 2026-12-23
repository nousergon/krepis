"""Start a program with SSM secrets in its environment, without writing them to disk.

Command form::

    python -I -m krepis.secret_exec NAME=/parameter [NAME=/parameter ...] -- PROGRAM [ARGUMENT ...]

Every secret is required: an unreadable or empty parameter prevents startup.
Secrets are read once; a rotated secret needs a restart to take effect. The
program replaces this process, and secret values never go on its command line.

Example systemd unit (invented names)::

    [Service]
    ExecStart=/opt/example/venv/bin/python -I -m krepis.secret_exec API_KEY=/example/api_key -- /opt/example/bin/server --port 8000
"""

from __future__ import annotations

import os
import re
import sys
from typing import NoReturn, cast

from botocore.exceptions import ClientError  # pyright: ignore[reportMissingTypeStubs]

from krepis.agent_slot.secret_files import ssm_secret
from krepis.aws_region import resolve_region
from krepis.safe_arguments import ArgumentParser


def main(argv: list[str] | None = None) -> NoReturn:
    """Read required secrets, then replace this process with the requested program."""
    args = list(sys.argv[1:] if argv is None else argv)
    parser = ArgumentParser(prog="krepis.secret_exec", add_help=False)
    _ = parser.add_argument("pairs", nargs="+", metavar="NAME=/parameter")

    if "--" not in args:
        parser.refuse("no program to start: expected '-- PROGRAM'")
    separator = args.index("--")
    left, right = args[:separator], args[separator + 1 :]
    if not right:
        parser.refuse("no program to start: expected '-- PROGRAM'")
    if not left:
        parser.refuse("no secrets to read: expected 'NAME=/parameter' before '--'")

    # Validate before argparse can treat a misplaced value as an option. Only
    # positions, never user input, belong in command-line refusal messages.
    for position, text in enumerate(left, start=1):
        if re.fullmatch(r"([A-Z_][A-Z0-9_]*)=(/.+)", text) is None:
            parser.refuse(f"argument {position} is not NAME=/parameter")
    parsed = parser.parse_args(left)
    parameters: dict[str, str] = {}
    for position, text in enumerate(cast("list[str]", parsed.pairs), start=1):
        name, parameter = text.split("=", 1)
        if name in parameters:
            parser.refuse(f"argument {position} repeats a NAME")
        parameters[name] = parameter

    program, arguments = right[0], right[1:]
    if not os.path.isabs(program):
        parser.refuse("the program is not an absolute path")

    region = resolve_region()
    secrets: dict[str, str] = {}
    for name, parameter in parameters.items():
        try:
            value = ssm_secret(parameter, region=region).strip()
        except Exception as error:  # noqa: BLE001 - SDK messages can contain private data.
            reason = type(error).__name__
            if isinstance(error, ClientError):
                response = cast("dict[str, dict[str, str]]", error.response)
                reason = response["Error"]["Code"]
            raise SystemExit(f"cannot read {name} ({reason})") from None
        if not value:
            raise SystemExit(f"{name} is empty in Parameter Store")
        secrets[name] = value

    environment = {**os.environ, **secrets}
    try:
        os.execve(program, [program, *arguments], environment)
    except (OSError, ValueError) as error:
        raise SystemExit(f"cannot start the program ({type(error).__name__})") from None


if __name__ == "__main__":  # pragma: no cover
    main()
