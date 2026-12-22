"""Validate the router host config, render its systemd units, and run their commands."""

from __future__ import annotations

import logging

from krepis import host_cli, reconcile_litellm_config

from .render import render
from .serve import Refused, log, ready, reconcile, serve
from .settings import Deployment


def main(argv: list[str] | None = None) -> int:
    parser = host_cli.arguments("krepis.router_host", __doc__, commands=("serve", "ready", "reconcile", "confirm"))
    args = parser.parse_args(argv)
    deployment = host_cli.deployment(parser, args, Deployment, render)
    if deployment is None:
        return 0
    if args.command in ("reconcile", "confirm"):
        return reconcile(deployment.router, confirm=args.command == "confirm")
    if args.command in ("serve", "ready"):
        try:
            (serve if args.command == "serve" else ready)(deployment.router)
        except Refused as error:
            log(args.command, deployment.router.venv, "refused", reason=str(error))
            return 1
    return 0


if __name__ == "__main__":
    # Its messages quote the generator's own output, which can hold an input value. This package logs the
    # outcome; `python -m krepis.generate_litellm_proxy_config --working-tree` run by hand shows the reason.
    logging.getLogger(reconcile_litellm_config.__name__).disabled = True
    raise SystemExit(main())
