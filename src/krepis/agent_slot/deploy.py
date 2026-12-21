"""Reconcile an agent-slot host with its configuration repository through `nousergon_lib.host_release`.

The deployment has no long-running worker: its units are timers and oneshot services, and the live
agent is promoted separately by `agent-swap@`. host_release therefore enables what each release's
units install (`[Install]`), restarts nothing, and proves a release live by this module's probe:
the active release's own interpreter validates the active release's configuration, and every
installed timer is active. A release whose `deploy.release.staged` is set is rendered and
qualified only; its units stay owned by another deployer until the commit that clears it.
"""

from __future__ import annotations

import shlex
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import yaml
from nousergon_lib import host_release
from nousergon_lib.host_release import HealthObservation, ReleasePin, ReleaseSpec, Run

from .settings import Deployment, Release

#: The rendered units set no User=, so qualification runs as the identity that runs them.
UNIT_USER = "root"
#: The one credential mode the deploy mints: read access to its source repository.
CREDENTIAL_MODE = "deploy"


def load_pin(config: Path) -> ReleasePin:
    """The release pin alone, so a running deployer can read a newer release's configuration;
    that release's own interpreter validates the whole file when it is qualified."""
    document = cast(dict[str, dict[str, object]], yaml.safe_load(config.read_text(encoding="utf-8")))
    release = Release.model_validate(document["deploy"]["release"])
    return ReleasePin(release.version, release.lock_sha256, release.staged)


def agent_slot(release: Path, config_name: str, *argv: str) -> list[str]:
    """A command of the release's own krepis against the release's own configuration copy."""
    config = release / "config" / config_name
    return [str(release / "venv/bin/python"), "-I", "-m", "krepis.agent_slot", *argv, "--config", str(config)]


def spec(deployment: Deployment) -> ReleaseSpec:
    deploy = deployment.deploy
    source = deploy.source
    name = deploy.config_name
    root = Path(deploy.root)
    owner, repository = source.repository.split("/")

    def credential_helper(bin_dir: Path) -> str:
        root.mkdir(parents=True, exist_ok=True)
        grants = root / "github-app.yaml"
        app = {
            "owner": owner,
            "ssm_prefix": deploy.credentials_ssm_prefix,
            "region": deployment.slot.region,
            "modes": {CREDENTIAL_MODE: {"permissions": {"contents": "read"}, "repositories": [repository]}},
        }
        _ = grants.write_text(yaml.safe_dump({"github_app": app}), encoding="utf-8")
        helper = [str(bin_dir / "git-credential-github-app"), "--config", str(grants), "--mode", CREDENTIAL_MODE]
        return "!" + shlex.join(helper)

    def render_units(release: Path, directory: Path, run: Run) -> None:
        _ = run([*agent_slot(release, name, "deploy"), "--render", str(directory)])

    def qualify_argv(release: Path) -> Sequence[Sequence[str]]:
        return [agent_slot(release, name, "config", "check")]

    def health_probe(current: Path, run: Run) -> HealthObservation:
        release = current.resolve()
        _ = run(agent_slot(release, name, "config", "check"))
        if not load_pin(release / "config" / name).staged:
            timers = [unit for unit in host_release.installable(release / "systemd") if unit.endswith(".timer")]
            if timers:
                _ = run(["systemctl", "is-active", "--quiet", *timers])
        return HealthObservation(pid=None, config=str(release / "config" / name))

    return ReleaseSpec(
        product=deployment.systemd.agent,
        lock_path=Path(source.lock),
        user=UNIT_USER,
        group=UNIT_USER,
        home=Path(deployment.systemd.home),
        root=root,
        python=deploy.python,
        source_repo=f"https://github.com/{source.repository}.git",
        source_branch=source.branch,
        checkout=Path(source.checkout),
        config_path=Path(source.config),
        load_pin=load_pin,
        render_units=render_units,
        qualify_argv=qualify_argv,
        health_probe=health_probe,
        metric_namespace=deploy.metric_namespace,
        metric_region=deployment.slot.region,
        health_seconds=deploy.health_seconds,
        credential_helper=credential_helper,
    )


def main(deployment: Deployment) -> int:
    """One reconciliation under the host deploy lock; its result is published as host_release's
    `<agent>_deploy` envelope and `<agent>_deploy_ok` metric."""
    return host_release.main(spec(deployment))


def contract(deployment: Deployment, alarm: Path | None) -> int:
    """Print the deploy contract, or check an alarm definition against it."""
    return host_release.describe(deployment.systemd.agent, deployment.deploy.metric_namespace, alarm)
