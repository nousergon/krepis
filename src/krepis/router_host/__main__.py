"""Validate the router host config, render its systemd units, serve or reconcile."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from .render import render
from .serve import Refused, log, reconcile, serve
from .settings import Deployment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m krepis.router_host", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    config = commands.add_parser("config")
    config_commands = config.add_subparsers(dest="config_command", required=True)
    check = config_commands.add_parser("check")
    check.add_argument("--config", type=Path, required=True)
    _ = config_commands.add_parser("schema")

    deploy = commands.add_parser("deploy")
    deploy.add_argument("--config", type=Path, required=True)
    deploy.add_argument("--render", type=Path, required=True, metavar="DIR")

    for name in ("serve", "reconcile"):
        commands.add_parser(name).add_argument("--config", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "config" and args.config_command == "schema":
        print(json.dumps(Deployment.model_json_schema(), indent=2))
        return 0

    try:
        deployment = Deployment.load(args.config)
        if args.command == "deploy":
            render(deployment, args.render)
    except (ValueError, OSError, yaml.YAMLError) as error:
        parser.error(str(error))
    if args.command == "reconcile":
        return reconcile(deployment.router)
    if args.command == "serve":
        try:
            serve(deployment.router)
        except Refused as error:
            log("serve", deployment.router.litellm_bin, "refused", reason=str(error))
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
