"""Validate the router host config, render its systemd units, serve or reconcile."""

from __future__ import annotations

from krepis import host_cli

from .render import render
from .serve import Refused, log, reconcile, serve
from .settings import Deployment


def main(argv: list[str] | None = None) -> int:
    parser, _ = host_cli.arguments("krepis.router_host", __doc__, commands=("serve", "reconcile"))
    args = parser.parse_args(argv)
    deployment = host_cli.deployment(parser, args, Deployment, render)
    if deployment is not None and args.command == "reconcile":
        return reconcile(deployment.router)
    if deployment is not None and args.command == "serve":
        try:
            serve(deployment.router)
        except Refused as error:
            log("serve", deployment.router.litellm_bin, "refused", reason=str(error))
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
