"""Prepare, qualify and start the LiteLLM proxy from the router host config.

Nothing here keeps state. ``nousergon_lib.host_release`` installs a release when its
inputs change, restarts the proxy, proves it and rolls back. systemd starts, stops and
retries the process. A release calls these in order:

- ``prepare`` (root, while its environment is built) generates litellm's Prisma client.
- ``qualify`` (the router's user, before activation) proves what the start will need.
- ``serve`` (the unit's process) resolves the secrets by SSM name, generates the proxy
  config into the unit's runtime directory and execs litellm with a clean environment.
- ``ready`` (the unit's start) returns once litellm itself listens on its port.

Each key step writes one JSON line to stderr: ``step``, ``target``, ``outcome`` and
``run_id`` (systemd's ``INVOCATION_ID``). Values are never logged.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import NoReturn

import yaml

from krepis import generate_litellm_proxy_config
from krepis.agent_slot.secret_files import ssm_secret
from krepis.model_registry import EGRESS_PLACEHOLDER_DEFAULT, EGRESS_PLACEHOLDER_ENV

from .render import PROXY_UNIT
from .settings import Router

RUN_ID = os.environ.get("INVOCATION_ID") or uuid.uuid4().hex
#: The environment this process runs from. It holds litellm too. Resolved once: a deploy can move
#: the link in the path while this process runs.
VENV = Path(sys.prefix).resolve()
READY_POLL_S = 1.0
#: Fails unless the generated client loads and its engine runs. An import alone passes with no engine.
PRISMA_ENGINE = ("from prisma.client import BINARY_PATHS; from prisma.engine.utils import ensure;"
                 " ensure(BINARY_PATHS.query_engine)")


class Refused(Exception):
    """The step cannot be done safely; the message never carries a value."""


def log(step: str, target: str, outcome: str, **detail: object) -> None:
    record = {"step": step, "target": target, "outcome": outcome, "run_id": RUN_ID, **detail}
    print(json.dumps(record, sort_keys=True), file=sys.stderr, flush=True)


def prisma_environment() -> dict[str, str]:
    """Prisma downloads its engines and CLI into the caller's home by default, which the router's
    user could not read. The generated client records the engine's path, so all steps share this."""
    return {"PRISMA_BINARY_CACHE_DIR": str(VENV / "prisma" / "binaries"),
            "PRISMA_NODEENV_CACHE_DIR": str(VENV / "prisma" / "nodeenv")}


def base_environment(path: tuple[str, ...]) -> dict[str, str]:
    """litellm and Prisma run the release's own programs by name, so its bin comes first."""
    return {"HOME": os.path.expanduser("~"), "PATH": ":".join((str(VENV / "bin"), *path)), **prisma_environment()}


def _run(step: str, argv: list[str], env: Mapping[str, str]) -> None:
    """Its output is not kept from the log: neither step that runs a program has resolved a secret."""
    code = subprocess.run(argv, check=False, stdout=sys.stderr, env=env).returncode
    log(step, Path(argv[0]).name, "ok" if code == 0 else "failed", exit=code)
    if code != 0:
        raise Refused(f"{step} failed")


def prepare() -> None:
    """Generate litellm's Prisma client if this environment holds Prisma, whatever the config says:
    a key store can be configured later without a new environment. Safe to repeat."""
    if importlib.util.find_spec("prisma") is None:
        log("generate_prisma_client", str(VENV), "not_installed")
        return
    litellm = importlib.util.find_spec("litellm")
    if litellm is None or not litellm.submodule_search_locations:
        raise Refused("the environment holds Prisma but not litellm")
    schema = Path(litellm.submodule_search_locations[0]) / "proxy" / "schema.prisma"
    _ = os.umask(0o022)  # the router's user reads what root writes here
    _run("generate_prisma_client", [str(VENV / "bin" / "prisma"), "generate", "--schema", str(schema)],
         {**os.environ, **base_environment(tuple(os.environ.get("PATH", os.defpath).split(":")))})


def proxy_config(router: Router, folder: Path) -> str:
    """The proxy config that the files in *folder* generate."""
    inputs = router.inputs
    os.environ.update({"LITELLM_PROVIDER_RPM_PATH": str(folder / inputs.provider_rpm),
                       "LITELLM_PROXY_SETTINGS_PATH": str(folder / inputs.proxy_settings)})
    config = generate_litellm_proxy_config.generate(folder / inputs.registry)
    if not config["model_list"]:
        raise Refused("the registry yields no model for the router")
    return yaml.safe_dump(config, sort_keys=False, allow_unicode=True)


def qualify(router: Router, folder: Path) -> None:
    _ = proxy_config(router, folder)
    log("generate_config", router.inputs.registry, "ok")
    if router.secrets.database_url is not None:
        env = base_environment(router.path)
        _run("check_prisma_engine", [str(VENV / "bin" / "python"), "-c", PRISMA_ENGINE], env)
        _run("check_prisma_cli", [str(VENV / "bin" / "prisma"), "--version"], env)


def resolve_secrets(router: Router, fetch: Callable[[str], str]) -> dict[str, str]:
    names = {"LITELLM_MASTER_KEY": router.secrets.master_key, "DATABASE_URL": router.secrets.database_url}
    resolved: dict[str, str] = {}
    for env, parameter in names.items():
        if parameter is None:
            continue
        value = fetch(parameter).strip()
        if not value:
            raise Refused(f"{env} resolved to an empty value")
        log("resolve_secret", env, "ok")
        resolved[env] = value
    return resolved


def serve(router: Router, folder: Path, *, fetch: Callable[[str], str] | None = None,
          execve: Callable[[str, list[str], dict[str, str]], NoReturn] = os.execve) -> NoReturn:
    secrets = resolve_secrets(router, fetch or partial(ssm_secret, region=router.region))
    runtime = Path(os.environ["RUNTIME_DIRECTORY"])
    config = runtime / "litellm_config.yaml"
    _ = config.write_text(proxy_config(router, folder), encoding="utf-8")
    log("generate_config", str(config), "ok")
    env = {
        EGRESS_PLACEHOLDER_ENV: EGRESS_PLACEHOLDER_DEFAULT,
        **router.environment,
        **base_environment(router.path),
        "AWS_DEFAULT_REGION": router.region,
        # litellm copies its migrations here: it may have to add one, and its own package is read-only.
        "LITELLM_MIGRATION_DIR": str(runtime / "migrations"),
        **secrets,
    }
    litellm = str(VENV / "bin" / "litellm")
    log("exec_litellm", litellm, "starting", config=str(config))
    execve(litellm, [litellm, "--config", str(config), "--port", str(router.listen.port),
                     "--host", str(router.listen.host)], env)


def _listens(pid: int, port: int) -> bool:
    """Whether *pid* itself listens on *port*; another process holding the port does not count."""
    import psutil  # the router-tools extra, which only a host installs

    return any(c.status == psutil.CONN_LISTEN and c.laddr.port == port
               for c in psutil.Process(pid).net_connections(kind="tcp"))


def ready(router: Router, *, sleep: Callable[[float], None] = time.sleep) -> None:
    """Return once litellm listens; fail once it exits. systemd's TimeoutStartSec is the only time limit."""
    pid = int(os.environ["MAINPID"])
    while not _listens(pid, router.listen.port):
        sleep(READY_POLL_S)
    log("ready", PROXY_UNIT, "ok", pid=pid)
