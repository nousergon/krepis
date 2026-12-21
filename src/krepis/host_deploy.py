"""Reconcile a krepis host package with its configuration repository through `nousergon_lib.host_release`.

A host package (for example `krepis.agent_slot`) is a typed deployment config whose `deploy`
section is `DeploySettings`, plus a CLI with `config check` and `deploy --render`. Its units are
timers and oneshot services with no long-running worker, so host_release enables what each
release's units install (`[Install]`), restarts nothing, and proves a release live by `spec`'s
probe: the active release's own interpreter validates the active release's configuration, and
every installed timer is active. A product adds its own readiness check through `extra_probe`.
A release whose `deploy.release.staged` is set is rendered and qualified only; its units stay
owned by another deployer until the commit that clears it.

host_release comes from the package's host extra, so it is loaded only when a deploy runs.
"""

from __future__ import annotations

import shlex
from collections.abc import Callable, Sequence
from importlib import import_module
from pathlib import Path
from typing import Annotated, Protocol, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, StringConstraints

UnitPath = Annotated[str, StringConstraints(pattern=r"^/[a-zA-Z0-9_./-]+$")]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
# Relative, and no segment starts with a dot, so it cannot leave the checkout.
RelativePath = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-][A-Za-z0-9_.-]*(/[A-Za-z0-9_-][A-Za-z0-9_.-]*)*$")]

#: The rendered units set no User=, so qualification runs as the identity that runs them.
UNIT_USER = "root"
#: The one credential mode the deploy mints: read access to its source repository.
CREDENTIAL_MODE = "deploy"
Run = Callable[[Sequence[str]], str]
#: A product's own readiness check of an installed release: (release directory, run).
ExtraProbe = Callable[[Path, Run], None]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Release(StrictModel):
    version: Annotated[str, StringConstraints(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+(\.post[0-9]+)?$")]
    lock_sha256: Sha256
    staged: bool = Field(
        default=False,
        description="Render and qualify the release without linking its units: another deployer still owns them.",
    )


class Source(StrictModel):
    url: Annotated[str, StringConstraints(pattern=r"^https://[a-z0-9.-]+/[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*\.git$")] = Field(
        description="The configuration repository's HTTPS clone URL: https://<host>/<owner>/<name>.git.",
    )
    checkout: UnitPath
    config: RelativePath = Field(description="This file, relative to the checkout.")
    lock: RelativePath = Field(description="The hash lock deploy.release.lock_sha256 pins, relative to the checkout.")
    branch: str = "main"


class DeploySettings(StrictModel):
    release: Release
    root: UnitPath = Field(description="Releases, virtualenvs and the current/previous links live here.")
    python: UnitPath = Field(description="The interpreter that creates each release's virtualenv.")
    source: Source
    credentials_ssm_prefix: Annotated[str, StringConstraints(pattern=r"^/[A-Za-z0-9_./-]*/$")] = Field(
        description="SSM parameter-name prefix of the GitHub App that fetches the source repository.",
    )
    metric_namespace: str
    health_seconds: PositiveInt

    def current(self, *parts: str) -> str:
        """A path inside the active release, as the rendered units name it."""
        return "/".join((self.root.rstrip("/"), "current", *parts))

    @property
    def owner_and_name(self) -> tuple[str, str]:
        owner, name = self.source.url.removesuffix(".git").split("/")[-2:]
        return owner, name

    @property
    def config_name(self) -> str:
        return self.source.config.rsplit("/", 1)[-1]


class HostRelease(Protocol):
    """The parts of `nousergon_lib.host_release` this module calls."""

    def ReleasePin(self, version: str, lock_sha256: str, staged: bool) -> object: ...

    def HealthObservation(self, pid: str | None, config: str | None) -> object: ...

    def ReleaseSpec(self, **facts: object) -> object: ...

    def installable(self, directory: Path) -> tuple[str, ...]: ...

    def main(self, spec: object) -> int: ...

    def describe(self, product: str, namespace: str, alarm: Path | None) -> int: ...


def host_release() -> HostRelease:
    """The shared deployer, from the host extra."""
    return cast(HostRelease, import_module("nousergon_lib.host_release"))


def release_pin(config: Path) -> Release:
    """The release pin alone, so a running deployer can read a newer release's configuration;
    that release's own interpreter validates the whole file when it is qualified."""
    document = cast(dict[str, dict[str, object]], yaml.safe_load(config.read_text(encoding="utf-8")))
    return Release.model_validate(document["deploy"]["release"])


def spec(module: str, product: str, home: Path, region: str, deploy: DeploySettings, lib: HostRelease,
         *, extra_probe: ExtraProbe | None = None) -> object:
    """host_release's facts for one product: `module` is its CLI (`python -m <module>`), `product`
    names its units and signals, `home` is HOME for qualification, `region` the AWS region."""
    source = deploy.source
    name = deploy.config_name
    root = Path(deploy.root)
    owner, repository = deploy.owner_and_name

    def command(release: Path, *argv: str) -> list[str]:
        """A command of the release's own package against the release's own configuration copy."""
        config = release / "config" / name
        return [str(release / "venv/bin/python"), "-I", "-m", module, *argv, "--config", str(config)]

    def load_pin(config: Path) -> object:
        pin = release_pin(config)
        return lib.ReleasePin(pin.version, pin.lock_sha256, pin.staged)

    def credential_helper(bin_dir: Path) -> str:
        root.mkdir(parents=True, exist_ok=True)
        grants = root / "github-app.yaml"
        app = {
            "owner": owner,
            "ssm_prefix": deploy.credentials_ssm_prefix,
            "region": region,
            "modes": {CREDENTIAL_MODE: {"permissions": {"contents": "read"}, "repositories": [repository]}},
        }
        _ = grants.write_text(yaml.safe_dump({"github_app": app}), encoding="utf-8")
        helper = [str(bin_dir / "git-credential-github-app"), "--config", str(grants), "--mode", CREDENTIAL_MODE]
        return "!" + shlex.join(helper)

    def render_units(release: Path, directory: Path, run: Run) -> None:
        _ = run([*command(release, "deploy"), "--render", str(directory)])

    def qualify_argv(release: Path) -> Sequence[Sequence[str]]:
        return [command(release, "config", "check")]

    def health_probe(current: Path, run: Run) -> object:
        release = current.resolve()
        _ = run(command(release, "config", "check"))
        if not release_pin(release / "config" / name).staged:
            # One unit per call: `systemctl is-active a b` exits 0 when any one of them is active.
            for timer in (unit for unit in lib.installable(release / "systemd") if unit.endswith(".timer")):
                _ = run(["systemctl", "is-active", "--quiet", timer])
            if extra_probe is not None:
                extra_probe(release, run)
        return lib.HealthObservation(None, str(release / "config" / name))

    return lib.ReleaseSpec(
        product=product,
        lock_path=Path(source.lock),
        user=UNIT_USER,
        group=UNIT_USER,
        home=home,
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
        metric_region=region,
        health_seconds=deploy.health_seconds,
        credential_helper=credential_helper,
    )


def main(module: str, product: str, home: Path, region: str, deploy: DeploySettings,
         *, extra_probe: ExtraProbe | None = None) -> int:
    """One reconciliation under the host deploy lock; its result is published as host_release's
    `<product>_deploy` envelope and `<product>_deploy_ok` metric."""
    lib = host_release()
    return lib.main(spec(module, product, home, region, deploy, lib, extra_probe=extra_probe))


def contract(product: str, deploy: DeploySettings, alarm: Path | None) -> int:
    """Print the deploy contract, or check an alarm definition against it."""
    return host_release().describe(product, deploy.metric_namespace, alarm)
