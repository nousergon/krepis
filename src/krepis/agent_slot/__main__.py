"""Validate an agent-slot deployment or render its systemd units."""

from __future__ import annotations

from krepis import host_cli

from .deployment import Deployment, agent_config_refusals
from .render import render


def main(argv: list[str] | None = None) -> int:
    parser = host_cli.arguments("krepis.agent_slot", __doc__)
    args = parser.parse_args(argv)
    deployment = host_cli.deployment(parser, args, Deployment, render)
    if deployment is not None and args.command == "config" and (refusals := agent_config_refusals(args.config,
                                                                                                    deployment)):
        parser.refuse("; ".join(refusals))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
