"""Reconcile an agent-slot host through `krepis.host_deploy`.

The live agent is promoted separately by `agent-swap@`, so the deploy restarts nothing; it
reconciles the slot, swap, health and deploy units and the release that runs them.
"""

from __future__ import annotations

from pathlib import Path

from krepis import host_deploy

from .settings import Deployment


def spec(deployment: Deployment, lib: host_deploy.HostRelease) -> object:
    return host_deploy.spec("krepis.agent_slot", deployment.systemd.agent, Path(deployment.systemd.home),
                            deployment.slot.region, deployment.deploy, lib)


def main(deployment: Deployment) -> int:
    lib = host_deploy.host_release()
    return lib.main(spec(deployment, lib))


def contract(deployment: Deployment, alarm: Path | None) -> int:
    return host_deploy.contract(deployment.systemd.agent, deployment.deploy, alarm)
