"""Start the LiteLLM proxy, and reconcile it, from the router host config.

The registry and settings are files of the installed release; whatever deploys
the release updates them. ``serve`` resolves the master key and key-store DSN by
SSM name, regenerates the proxy config with the existing generator, ensures the
Prisma client exists when a key store is configured, then execs litellm with a
clean environment, leaving a record of what litellm was started with.
systemd owns the process. ``ready`` runs after the start, which counts only once
litellm itself listens on its port. ``reconcile`` regenerates the config when
those files would generate a different one, or when the last start could not
generate one, and requests a restart when the proxy was started with something
other than what is installed; its unit then restarts the proxy. ``confirm`` fails
when that restart did not apply, and ``reconcile`` never repeats such a restart.

Each key step writes one JSON line to stderr: ``step``, ``target``,
``outcome`` and ``run_id`` (systemd's ``INVOCATION_ID``). Values are never logged.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import sys
import time
import uuid
from functools import partial
from pathlib import Path
from typing import Callable, NoReturn, cast

import yaml

from krepis import reconcile_litellm_config
from krepis.agent_slot.secret_files import ssm_secret
from krepis.check_router_config_provenance import ProvenanceError, read_stamp
from krepis.model_registry import EGRESS_PLACEHOLDER_DEFAULT, EGRESS_PLACEHOLDER_ENV

from .render import PROXY_UNIT, RESTART_REQUEST
from .settings import Router

RUN_ID = os.environ.get("INVOCATION_ID") or uuid.uuid4().hex
NOT_GENERATED = "hasn't been generated"
#: What the running litellm was started with, beside the generated config.
STARTED_WITH = "litellm_started_with.json"
#: The start that a restart already failed to bring to what is installed.
NOT_APPLIED = "litellm_restart_not_applied.json"
READY_POLL_S = 1.0
#: Each Prisma step: an import probe or the client generation, which downloads its engine.
PRISMA_TIMEOUT_S = 120


class Refused(Exception):
    """serve cannot start litellm safely; the message never carries a value."""


def log(step: str, target: str, outcome: str, **detail: object) -> None:
    record = {"step": step, "target": target, "outcome": outcome, "run_id": RUN_ID, **detail}
    print(json.dumps(record, sort_keys=True), file=sys.stderr, flush=True)


def resolve_secrets(router: Router, fetch: Callable[[str], str]) -> dict[str, str]:
    names = {"LITELLM_MASTER_KEY": router.secrets.master_key, "DATABASE_URL": router.secrets.database_url}
    resolved: dict[str, str] = {}
    for env, parameter in names.items():
        if parameter is None:
            continue
        value, failure = "", None
        try:
            value = fetch(parameter).strip()
        except Exception as exc:  # noqa: BLE001 - reported below by class, so no SDK error stays attached
            failure = type(exc).__name__
        if failure is not None:
            log("resolve_secret", env, "failed", reason=failure)
            raise Refused(f"{env} could not be resolved")
        if not value:
            log("resolve_secret", env, "empty")
            raise Refused(f"{env} resolved to an empty value")
        log("resolve_secret", env, "ok")
        resolved[env] = value
    return resolved


def _reusable(config: Path) -> bool:
    """Whether *config* is a generated file: a model list plus the stamp that says what it came from."""
    try:
        source = read_stamp(config).get("registry_sha256")
        models = cast("dict[str, object]", yaml.safe_load(config.read_bytes())).get("model_list")
    except (OSError, ProvenanceError, yaml.YAMLError):
        return False
    return isinstance(source, str) and bool(source) and isinstance(models, list) and models != []


def generate_config(router: Router) -> tuple[Path, bool]:
    """Regenerate the config; when that fails, reuse the last generated one. Returns it and whether it is reused."""
    os.environ.update(router.input_environment())
    target = Path(router.config_dir) / reconcile_litellm_config.CONFIG_FILENAME
    if reconcile_litellm_config.regenerate_config(installed=True):
        log("generate_config", str(target), "ok")
        return target, False
    reusable = _reusable(target)
    log("generate_config", str(target), "degraded_to_last_generated" if reusable else "failed")
    if not reusable:
        raise Refused("config generation failed and no generated config can be reused")
    return target, True


def release() -> Path:
    """The environment this process runs from. It holds litellm too, is built once per
    release and is never upgraded in place, so its path identifies everything in it."""
    return Path(sys.prefix).resolve()


def base_environment(router: Router) -> dict[str, str]:
    """litellm and Prisma run the release's own programs by name, so its bin comes first."""
    return {"HOME": os.path.expanduser("~"), "PATH": ":".join((str(release() / "bin"), *router.path))}


def ensure_prisma_client(router: Router, run: Callable[..., subprocess.CompletedProcess[str]]) -> None:
    """Generate litellm's Prisma client if it is ungenerated; refuse if it can't be used."""
    try:
        _ensure_prisma_client(router, run)
        return
    except (OSError, subprocess.SubprocessError) as exc:
        failure = type(exc).__name__
    log("prisma_client", str(release()), "failed", reason=failure)
    raise Refused("the Prisma client could not be examined")


def _ensure_prisma_client(router: Router, run: Callable[..., subprocess.CompletedProcess[str]]) -> None:
    python = str(release() / "bin" / "python")
    probe = partial(run, check=False, capture_output=True, text=True, env=base_environment(router),
                    timeout=PRISMA_TIMEOUT_S)
    first = probe([python, "-c", "from prisma import Prisma"])
    if first.returncode == 0:
        log("prisma_client", python, "ok")
        return
    if NOT_GENERATED not in first.stderr:
        log("prisma_client", python, "failed", reason="import")
        raise Refused("the release cannot import prisma, which the key store needs")
    schema = probe([python, "-c", ("import importlib.util, os; s = importlib.util.find_spec('litellm');"
                    " print(os.path.join(list(s.submodule_search_locations)[0], 'proxy', 'schema.prisma'))")])
    schema_path = schema.stdout.strip()
    if schema.returncode != 0 or not Path(schema_path).is_file():
        log("prisma_client", python, "failed", reason="schema.prisma not found")
        raise Refused("Prisma client ungenerated and litellm's schema.prisma not found")
    generated = probe([python, "-m", "prisma", "generate", "--schema", schema_path])
    if generated.returncode != 0 or probe([python, "-c", "from prisma import Prisma"]).returncode != 0:
        log("prisma_client", python, "failed", reason="prisma generate")
        raise Refused("prisma generate did not produce an importable client")
    log("prisma_client", python, "generated")


def installed(router: Router) -> dict[str, object]:
    """What a start would use now: the generated config, the settings and this release."""
    config = Path(router.config_dir) / reconcile_litellm_config.CONFIG_FILENAME
    return {"config": hashlib.sha256(config.read_bytes()).hexdigest(),
            "settings": hashlib.sha256(router.model_dump_json().encode()).hexdigest(),
            "release": str(release())}


def _write(path: Path, record: dict[str, object]) -> None:
    staged = path.with_suffix(".new")
    _ = staged.write_text(json.dumps(record), encoding="utf-8")
    _ = staged.replace(path)


def _read(path: Path) -> dict[str, object]:
    """A missing or damaged record says nothing, so whatever is compared with it differs."""
    try:
        record = cast(object, json.loads(path.read_bytes()))
    except (FileNotFoundError, ValueError):
        return {}
    return cast("dict[str, object]", record) if isinstance(record, dict) else {}


def serve(router: Router, *, fetch: Callable[[str], str] | None = None,
          run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
          execve: Callable[[str, list[str], dict[str, str]], NoReturn] = os.execve) -> NoReturn:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s [%(name)s] %(message)s")
    secrets = resolve_secrets(router, fetch or partial(ssm_secret, region=router.region))
    config, degraded = generate_config(router)
    if "DATABASE_URL" in secrets:
        ensure_prisma_client(router, run)
    env = {
        EGRESS_PLACEHOLDER_ENV: EGRESS_PLACEHOLDER_DEFAULT,
        **router.environment,
        **base_environment(router),
        "AWS_DEFAULT_REGION": router.region,
        **secrets,
    }
    litellm = str(release() / "bin" / "litellm")
    argv = [litellm, "--config", str(config), "--port", str(router.listen.port),
            "--host", str(router.listen.host)]
    _write(Path(router.config_dir) / STARTED_WITH,
           {**installed(router), "invocation": RUN_ID, "degraded": degraded})
    log("exec_litellm", litellm, "starting", config=str(config))
    try:
        execve(litellm, argv, env)
    except (OSError, ValueError) as exc:  # ValueError: a value execve can't pass
        failure = type(exc).__name__
    raise Refused(f"the release's litellm could not be started ({failure})")


def _listens(pid: int, port: int) -> bool:
    """Whether *pid* itself listens on *port*; another process holding the port does not count."""
    import psutil  # the router-tools extra, which only a host installs

    try:
        return any(c.status == psutil.CONN_LISTEN and c.laddr.port == port
                   for c in psutil.Process(pid).net_connections(kind="tcp"))
    except psutil.NoSuchProcess:
        failure = "it exited"
    except psutil.Error as exc:
        failure = type(exc).__name__
    raise Refused(f"litellm could not be examined ({failure})")


def ready(router: Router, *, sleep: Callable[[float], None] = time.sleep) -> None:
    """Return once litellm listens. systemd's TimeoutStartSec is the only limit on how long that takes."""
    pid = int(os.environ["MAINPID"])
    while not _listens(pid, router.listen.port):
        sleep(READY_POLL_S)
    log("ready", PROXY_UNIT, "ok", pid=pid)


def _reconcile(router: Router, *, confirm: bool) -> str:
    for name in (router.inputs.registry, router.inputs.provider_rpm, router.inputs.proxy_settings):
        _ = Path(name).read_bytes()  # an unreadable input is unknown, whatever else is there
    os.environ.update(router.input_environment())
    directory, request = Path(router.config_dir), Path(os.environ["RUNTIME_DIRECTORY"]) / RESTART_REQUEST
    config = directory / reconcile_litellm_config.CONFIG_FILENAME
    started = _read(directory / STARTED_WITH)
    freshness = reconcile_litellm_config.run_provenance_check(config) if config.is_file() else 1
    if freshness not in (0, 1):
        return "could_not_run"
    # A start that could not generate stays a failure until generation works again, however fresh its file looks.
    if (freshness == 1 or started.get("degraded")) and not reconcile_litellm_config.regenerate_config(installed=True):
        return "generation_failed"
    now = installed(router)
    if all(started.get(name) == value for name, value in now.items()):
        return "current"
    attempt = {"invocation": started.get("invocation"), "installed": now}
    if confirm:
        if request.exists():
            _write(directory / NOT_APPLIED, attempt)
        return "restart_not_applied"
    if _read(directory / NOT_APPLIED) == attempt:
        return "restart_not_applied"
    request.touch()
    return "restart_requested"


def reconcile(router: Router, *, confirm: bool = False) -> int:
    """0 when the proxy was started with what is installed, or a restart is requested; 1 if not; 2 when unknown."""
    reason = None
    try:
        outcome = _reconcile(router, confirm=confirm)
    except (OSError, KeyError, ValueError) as exc:
        outcome, reason = "could_not_run", type(exc).__name__
    code = {"current": 0, "restart_requested": 0, "could_not_run": 2}.get(outcome, 1)
    log("confirm" if confirm else "reconcile", PROXY_UNIT, outcome, exit=code, reason=reason)
    return code
