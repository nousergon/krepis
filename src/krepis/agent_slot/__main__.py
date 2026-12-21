"""Validate an agent-slot deployment, render its systemd units, or reconcile the host with it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from .render import render
from .settings import Deployment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    config = commands.add_parser("config")
    config_commands = config.add_subparsers(dest="config_command", required=True)
    check = config_commands.add_parser("check")
    check.add_argument("--config", type=Path, required=True)
    _ = config_commands.add_parser("schema")

    deploy = commands.add_parser("deploy")
    deploy.add_argument("--config", type=Path, required=True)
    mode = deploy.add_mutually_exclusive_group()
    mode.add_argument("--render", type=Path, metavar="DIR", help="write the systemd units and exit")
    mode.add_argument("--contract", action="store_true", help="print the signals each reconciliation publishes")
    deploy.add_argument("--alarm", type=Path, help="with --contract: check this CloudWatch alarm definition")

    args = parser.parse_args(argv)
    if args.command == "config" and args.config_command == "schema":
        print(json.dumps(Deployment.model_json_schema(), indent=2))
        return 0

    if args.command == "deploy" and args.alarm is not None and not args.contract:
        parser.error("--alarm requires --contract")
    try:
        deployment = Deployment.load(args.config)
        if args.command == "deploy" and args.render is not None:
            render(deployment, args.render)
    except (ValueError, OSError, yaml.YAMLError) as error:
        parser.error(str(error))
    if args.command == "deploy" and args.render is None:
        from . import deploy as reconcile  # needs the agent-slot-host extra

        return reconcile.contract(deployment, args.alarm) if args.contract else reconcile.main(deployment)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
