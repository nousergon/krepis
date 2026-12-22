"""Validate an agent-slot deployment or render its systemd units."""

from __future__ import annotations

from krepis import host_cli

from .deployment import Deployment
from .render import render


def main(argv: list[str] | None = None) -> int:
    parser = host_cli.arguments("krepis.agent_slot", __doc__)
    _ = host_cli.deployment(parser, parser.parse_args(argv), Deployment, render)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
