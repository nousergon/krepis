"""Validate the router host config, render its systemd units, and run their commands."""

from __future__ import annotations

from krepis import host_cli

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
    raise SystemExit(main())
