"""Validate the router host config and the proxy config it makes, render the systemd unit, and run the steps of a release and of the unit."""
from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from krepis import host_cli
from krepis.safe_errors import failure, start_logging

from .render import render
from .serve import VENV, Refused, log, migrate, prepare, proxy_config, qualify, ready, report, serve
from .settings import Deployment


def main(argv: list[str] | None = None) -> int:
    parser = host_cli.arguments("krepis.router_host", __doc__, commands=("qualify", "migrate", "serve", "ready", "report"),
                                bare=("prepare",))
    args = parser.parse_args(argv)
    step = cast(str, args.command)
    try:
        if step == "prepare":
            prepare()
            return 0
        deployment = host_cli.deployment(parser, args, Deployment, render)
        if deployment is None or step == "deploy":
            return 0
        router, folder = deployment.router, cast(Path, args.config).resolve().parent
        if step == "config":
            _ = proxy_config(router, folder)  # what serve would run; needs no network and no secret
        elif step == "qualify":
            qualify(router, folder)
        elif step == "migrate":
            migrate(router)
        elif step == "serve":
            serve(router, folder)
        elif step == "ready":
            ready(router)
        else:
            print(json.dumps(report(router, cast(Path, args.config).name)))
    except Refused as error:
        log(step, str(VENV), "refused", reason=str(error))
        return 1
    except Exception as error:  # noqa: BLE001 - a traceback would put the exception's own text in the journal
        log(step, str(VENV), "failed", reason=failure(error))
        return 1
    return 0


if __name__ == "__main__":
    start_logging("krepis.router_host")
    raise SystemExit(main())
