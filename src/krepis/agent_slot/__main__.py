"""Validate an agent-slot deployment or render its systemd units."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from krepis.safe_arguments import ArgumentParser

from .deployment import Deployment
from .render import render


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    config = commands.add_parser("config")
    config_commands = config.add_subparsers(dest="config_command", required=True)
    check = config_commands.add_parser("check")
    check.add_argument("--config", type=Path, required=True)
    _ = config_commands.add_parser("schema")

    deploy = commands.add_parser("deploy")
    deploy.add_argument("--config", type=Path, required=True)
    deploy.add_argument("--render", type=Path, required=True, metavar="DIR")

    args = parser.parse_args(argv)
    if args.command == "config" and args.config_command == "schema":
        print(json.dumps(Deployment.model_json_schema(), indent=2))
        return 0

    try:
        deployment = Deployment.load(args.config)
        if args.command == "deploy":
            render(deployment, args.render)
    except yaml.MarkedYAMLError as error:
        # PyYAML's messages quote the document (a token, a tag); say only where and which error.
        line = error.problem_mark.line + 1 if error.problem_mark else "?"
        parser.refuse(f"{args.config} line {line}: {type(error).__name__}")
    except (ValueError, OSError, yaml.YAMLError) as error:
        parser.refuse(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
