"""The whole agent-slot deployment file: the runtime sections, the units to render, and the
`deploy` section that `nousergon_lib.host_deploy` reads (from the agent-slot-host extra)."""
from __future__ import annotations

import posixpath
import re
from pathlib import Path, PurePosixPath
from typing import Annotated, cast

from nousergon_lib.host_deploy import Deploy
import yaml
from pydantic import (
    Field,
    PositiveInt,
    ValidationInfo,
    model_validator,
)

from krepis.strict_config import yaml_document
from krepis.unit_memory import Memory

from .context import (COMMIT, Defaults, Layout, config_document, live_questions, mapping, pin_units, read_manifest, relative,
                      shared_defaults, text, with_defaults)
from .lead import check_timer as lead_timer
from .questions import timer as questions_timer
from .slot import report_settings
from .traces import destination as traces_destination
from .traces import timer as traces_timer
from .wiki import unit as wiki_unit
from .secret_files import LEAD_ROOT
from .settings import (ImagePin, LiveSettings, SlotSettings, StrictModel, UnitPath, check_backup_buckets,
                       deployment_document)

UNIT_NAME = re.compile(r"[a-z][a-z0-9-]{0,30}")
#: A unit the render derives for one live agent: `enable` names only host-wide units.
PER_AGENT_UNIT = re.compile(
    r"^(?:agent-(?:slot|swap)@[^@.]+|agent-job-.+@[^@.]+|agent-(?:wiki|questions|traces)-.+|agent-lead-.+-check|"
    r".+-(?:health|state-backup|inputs))\.(?:timer|service|path|socket)$")


class SystemdSettings(StrictModel):
    path: tuple[UnitPath, ...] = Field(min_length=1)
    failure_registry: UnitPath
    guard_allow_tcp_ports: tuple[Annotated[int, Field(strict=True, ge=1, le=65535)], ...] = Field(
        default=(), description="TCP ports of the host's own services that containers on the bridge may reach "
        "(network.ruleset), such as a model router reached by a name that resolves to a host address.")
    timer_offset_minutes: Annotated[int, Field(strict=True, ge=0, le=4)]
    slot_dead_man_minutes: PositiveInt
    slot_memory: Memory = Field(description="The slot service, its benched container included (Delegate=yes).")
    swap_memory: Memory
    health_memory: Memory
    deploy_memory: Memory


class Deployment(StrictModel):
    layout: Layout
    slot: SlotSettings
    live: dict[str, LiveSettings]
    deploy: Deploy
    image: ImagePin = Field(description="The signed image the slot benches and the swap promotes.")
    systemd: SystemdSettings

    @model_validator(mode="after")
    def _backups_have_their_own_bucket(self) -> Deployment:
        check_backup_buckets(self.slot, self.live)
        return self

    @model_validator(mode="after")
    def check_systemd_inputs(self) -> Deployment:
        """Every live agent gets its own health units, and all share one swap template whose state folder is
        `<one folder>/<agent>`, so each needs its heartbeat and publication settings and a root named for it."""
        if not self.live:
            raise ValueError("live must name at least one agent")
        if not all(UNIT_NAME.fullmatch(name) for name in self.live):
            raise ValueError("live agent names must be systemd unit names")
        if any(agent.health_publish is None or not agent.health_path for agent in self.live.values()):
            raise ValueError("every live agent requires heartbeat and publication settings")
        roots = {name: PurePosixPath(agent.root) for name, agent in self.live.items()}
        if any(root.name != name for name, root in roots.items()) or len({root.parent for root in roots.values()}) != 1:
            raise ValueError("every live agent's root must be <one folder>/<its name>")
        # Lead credentials live on ramfs folders under one fixed root. A live container binds its folders
        # recursively, so a live path inside that root, or around it, would carry a mounted lead ramfs into the
        # live container. Every absolute path any live agent's settings name is checked, not a chosen few.
        # The state file's folder is what the container binds, so it is checked too.
        # Compared after normalising `..` and repeated slashes, which a path setting may hold.
        if any(_normal(path).is_relative_to(LEAD_ROOT) or PurePosixPath(LEAD_ROOT).is_relative_to(_normal(path))
               for agent in self.live.values()
               for path in [*_absolute_paths(agent.model_dump()), str(_normal(agent.state).parent)]):
            raise ValueError(f"no live agent path may overlap the lead credential root {LEAD_ROOT}")
        return self

    @model_validator(mode="after")
    def enable_agent_timers(self, info: ValidationInfo) -> Deployment:
        """`enable` as written names only host-wide units, and each live agent's triggers are derived. The
        release's own copy (`write_staged_enable`) names exactly that full list, so it loads again unchanged."""
        derived: list[str] = []
        deploy = self.deploy
        config = info.context if isinstance(info.context, Path) else None
        defaults = release_defaults(config, self) if config else None
        for name, agent in sorted(self.live.items()):
            derived += [f"agent-slot@{name}.timer", f"agent-swap@{name}.timer", f"{name}-health.timer"]
            derived += [timer for settings, timer in ((agent.wiki, f"{wiki_unit(name)}.timer"),
                                                      (agent.state_backup, f"{name}-state-backup.timer"),
                                                      (agent.inputs, f"{name}-inputs.timer"),
                                                      (agent.leads, lead_timer(name))) if settings is not None]
            # Older layouts keep the agents outside the host product, without release manifests.
            if config and defaults is not None:
                path = agent_path(config, self, self.layout.manifest(name))
                manifest = read_manifest(path.read_bytes(), name, self.layout, defaults)
                if agent.wiki is not None:
                    own = agent_config(config, self, name, manifest, defaults)
                    if report_settings(own) is not None:
                        derived.append(f"{wiki_unit(name)}.path")
                if live_questions(manifest):
                    derived.append(questions_timer(name))
                if traces_destination(manifest) is not None:
                    derived.append(traces_timer(name))
        named = [unit for unit in deploy.enable if PER_AGENT_UNIT.fullmatch(unit)]
        if named and sorted(named) != sorted(derived):
            raise ValueError(f"{', '.join(named)} in deploy.enable is refused: per-agent timers are derived from live; "
                             "enable names only host-wide units")
        host_wide = [unit for unit in deploy.enable if unit not in derived]
        return self.model_copy(update={"deploy": deploy.model_copy(update={"enable": (*host_wide, *derived)})})

    def write_staged_enable(self, path: Path) -> None:
        document = mapping(yaml_document(path.read_text(encoding="utf-8")), "the deployment file")
        deploy = mapping(document["deploy"], "deploy")
        if deploy.get("enable") == list(self.deploy.enable):
            return
        deploy["enable"] = list(self.deploy.enable)
        _ = path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Deployment:
        return cls.model_validate(deployment_document(path), context=path.resolve())


def _normal(path: str) -> PurePosixPath:
    """The path with `.`, `..` and repeated slashes resolved lexically, as the kernel would walk it without symlinks."""
    return PurePosixPath("/" + posixpath.normpath(path).lstrip("/"))


def _absolute_paths(value: object) -> list[str]:
    """Every string in a settings dump that names an absolute host path, at any depth."""
    if isinstance(value, str):
        return [value] if value.startswith("/") else []
    if isinstance(value, dict):
        return [path for item in cast(dict[object, object], value).values() for path in _absolute_paths(item)]
    if isinstance(value, (list, tuple)):
        return [path for item in cast(list[object], value) for path in _absolute_paths(item)]
    return []


def release_defaults(config: Path, deployment: Deployment) -> Defaults | None:
    """Read the product copies, verifying a host_release build against its named Git tree."""
    config = config.resolve()
    directory = config.parent
    release = directory.parent
    tree = release.name.removesuffix(".new")
    source = None
    if directory.name == "config" and release.parent.name == "releases" and COMMIT.fullmatch(tree):
        source = (release.parent.parent / "source", tree)
    return shared_defaults(deployment.layout, deployment.deploy.source.config.parent.as_posix(),
                           directory=directory, source=source)


def agent_path(config: Path, deployment: Deployment, path: str) -> Path:
    """A product-relative path, beside the deployment file that names it."""
    folder = deployment.deploy.source.config.parent
    return config.parent / PurePosixPath(relative(path)).relative_to(folder)


def agent_config(config: Path, deployment: Deployment, name: str, manifest: dict[str, object],
                 defaults: Defaults | None) -> dict[str, object]:
    path = text(mapping(manifest.get("slot"), "slot"), "config", "slot")
    own = config_document(agent_path(config, deployment, path).read_bytes())
    return with_defaults(defaults.config, own, name) if defaults is not None else own


def agent_config_refusals(config: Path, deployment: Deployment) -> list[str]:
    """Where an agent's own config, beside `config` in the same release, names a state or heartbeat file other than
    the one its `live` block backs up and watches. Two homes for one path drift apart silently: a backup or a
    health check then reads a file nobody writes, and still reports a sound result."""
    try:
        config = config.resolve()
        defaults = release_defaults(config, deployment)
    except ValueError as error:
        return [str(error)]  # shared_defaults reports fixed text and exception types only.
    except (OSError, RuntimeError) as error:
        return [f"could not resolve release config ({type(error).__name__})"]
    refusals: list[str] = []
    for name, agent in sorted(deployment.live.items()):
        try:
            manifest = read_manifest(agent_path(config, deployment, deployment.layout.manifest(name)).read_bytes(), name,
                                     deployment.layout, defaults)
            own = agent_config(config, deployment, name, manifest, defaults)
        except (OSError, ValueError, yaml.YAMLError) as error:
            refusals.append(f"{name}: its agent config could not be read ({type(error).__name__})")
            continue
        try:
            _ = pin_units(own, agent.approved_units)
        except ValueError as error:
            refusals.append(f"{name}: {error}")
        for key, expected in (("state_path", agent.state), ("health_path", agent.health_path)):
            if own.get(key) != expected:
                refusals.append(f"{name}: {key} in its agent config differs from live.{name}")
        # A routine lead's check reads track comments with the agent's GitHub App: its container holds only
        # `leads.secrets`, so the App's credentials must be among them, or every check fails and a fire's lease is
        # never settled. An API lead settles its own fire and reads no comments, so API-only leads need none.
        tracks = cast(dict[str, object], own.get("leads") or {}).get("tracks") if isinstance(own.get("leads"), dict) \
            else None
        routine = any(not isinstance(track, dict) or cast(dict[str, object], track).get("runner") != "api"
                      for track in cast(list[object], tracks if isinstance(tracks, list) else [None]))
        if agent.leads is not None and routine:
            bash = own.get("bash")
            app = cast(dict[str, object], bash).get("github_app") if isinstance(bash, dict) else None
            names = [cast(dict[str, object], app).get(key) for key in ("app_id_env", "private_key_env")] \
                if isinstance(app, dict) else []
            if not names or any(not isinstance(env, str) or env not in agent.leads.secrets for env in names):
                refusals.append(f"{name}: live.{name}.leads.secrets lacks its agent config's GitHub App credentials")
    return refusals
