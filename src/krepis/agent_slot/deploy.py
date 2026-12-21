"""Reconcile an agent-slot host with its configuration repository through `nousergon_lib.host_release`.

The deployment has no long-running worker: its units are timers and oneshot services, and the live
agent is promoted separately by `agent-swap@`. host_release therefore enables what each release's
units install (`[Install]`), restarts nothing, and proves a release live by this module's probe:
the active release's own interpreter validates the active release's configuration, and every
installed timer is active. A release whose `deploy.release.staged` is set is rendered and
qualified only; its units stay owned by another deployer until the commit that clears it.

host_release comes from the agent-slot-host extra, so it is loaded only when a deploy runs.
"""

from __future__ import annotations

import shlex
from collections.abc import Callable, Sequence
from importlib import import_module
from pathlib import Path
from typing import Protocol, cast

import yaml

from .settings import Deployment, Release

#: The rendered units set no User=, so qualification runs as the identity that runs them.
UNIT_USER = "root"
#: The one credential mode the deploy mints: read access to its source repository.
CREDENTIAL_MODE = "deploy"
Run = Callable[[Sequence[str]], str]


class HostRelease(Protocol):
    """The parts of `nousergon_lib.host_release` this module calls."""

    def ReleasePin(self, version: str, lock_sha256: str, staged: bool) -> object: ...

    def HealthObservation(self, pid: str | None, config: str | None) -> object: ...

    def ReleaseSpec(self, **facts: object) -> object: ...

    def installable(self, directory: Path) -> tuple[str, ...]: ...

    def main(self, spec: object) -> int: ...

    def describe(self, product: str, namespace: str, alarm: Path | None) -> int: ...


def host_release() -> HostRelease:
    """The shared deployer, from the agent-slot-host extra."""
    return cast(HostRelease, import_module("nousergon_lib.host_release"))


def release_pin(config: Path) -> Release:
    """The release pin alone, so a running deployer can read a newer release's configuration;
    that release's own interpreter validates the whole file when it is qualified."""
    document = cast(dict[str, dict[str, object]], yaml.safe_load(config.read_text(encoding="utf-8")))
    return Release.model_validate(document["deploy"]["release"])


def agent_slot(release: Path, config_name: str, *argv: str) -> list[str]:
    """A command of the release's own krepis against the release's own configuration copy."""
    config = release / "config" / config_name
    return [str(release / "venv/bin/python"), "-I", "-m", "krepis.agent_slot", *argv, "--config", str(config)]


def spec(deployment: Deployment, lib: HostRelease) -> object:
    deploy = deployment.deploy
    source = deploy.source
    name = deploy.config_name
    root = Path(deploy.root)
    owner, repository = deploy.owner_and_name

    def load_pin(config: Path) -> object:
        pin = release_pin(config)
        return lib.ReleasePin(pin.version, pin.lock_sha256, pin.staged)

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

    def health_probe(current: Path, run: Run) -> object:
        release = current.resolve()
        _ = run(agent_slot(release, name, "config", "check"))
        if not release_pin(release / "config" / name).staged:
            # One unit per call: `systemctl is-active a b` exits 0 when any one of them is active.
            for timer in (unit for unit in lib.installable(release / "systemd") if unit.endswith(".timer")):
                _ = run(["systemctl", "is-active", "--quiet", timer])
        return lib.HealthObservation(None, str(release / "config" / name))

    return lib.ReleaseSpec(
        product=deployment.systemd.agent,
        lock_path=Path(source.lock),
        user=UNIT_USER,
        group=UNIT_USER,
        home=Path(deployment.systemd.home),
        root=root,
        python=deploy.python,
        source_repo=source.url,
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
    lib = host_release()
    return lib.main(spec(deployment, lib))


def contract(deployment: Deployment, alarm: Path | None) -> int:
    """Print the deploy contract, or check an alarm definition against it."""
    return host_release().describe(deployment.systemd.agent, deployment.deploy.metric_namespace, alarm)
