"""Start the LiteLLM proxy, and reconcile it, from the router host config.

The registry and settings are files of the installed release; whatever deploys
the release updates them. ``serve`` resolves the master key and key-store DSN by
SSM name, regenerates the proxy config with the existing generator, ensures the
Prisma client exists when a key store is configured, then execs litellm with a
clean environment, leaving a record of what litellm was started with.
``reconcile`` regenerates the config when those files would generate a different
one, and succeeds only once the process systemd supervises is the one started
with the installed config, settings, release and litellm, and owns the port. It
stops an older one once; the unit's ``Restart=always`` starts the installed one.

Each key step writes one JSON line to stderr: ``step``, ``target``,
``outcome`` and ``run_id`` (systemd's ``INVOCATION_ID``). Values are never logged.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import signal
import subprocess
import sys
import time
import uuid
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import Callable, NoReturn

from krepis import reconcile_litellm_config
from krepis.agent_slot.secret_files import ssm_secret
from krepis.check_router_config_provenance import ProvenanceError, read_stamp
from krepis.model_registry import EGRESS_PLACEHOLDER_DEFAULT, EGRESS_PLACEHOLDER_ENV

from .render import PROXY_UNIT
from .settings import Deployment, Router

RUN_ID = os.environ.get("INVOCATION_ID") or uuid.uuid4().hex
NOT_GENERATED = "hasn't been generated"
#: What the running litellm was started with, beside the generated config.
STARTED_WITH = "litellm_started_with.json"
POLL_S = 5
COMMAND_TIMEOUT_S = 15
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


def generate_config(router: Router) -> Path:
    """Regenerate the stamped config; degrade only to the last stamped one."""
    os.environ.update(router.input_environment())
    target = Path(router.config_dir) / reconcile_litellm_config.CONFIG_FILENAME
    if reconcile_litellm_config.regenerate_config():
        log("generate_config", str(target), "ok")
        return target
    try:
        _ = read_stamp(target)  # so the provenance check reports it as stale rather than unknown
    except ProvenanceError:
        usable = False
    else:
        usable = True
    log("generate_config", str(target), "degraded_to_last_generated" if usable else "failed")
    if not usable:
        raise Refused("config generation failed and no stamped config exists")
    return target


def litellm_python(litellm_bin: str) -> str | None:
    """litellm's own interpreter, from its console script's shebang."""
    try:
        first = Path(litellm_bin).read_text(encoding="utf-8").splitlines()[0]
    except (OSError, IndexError, UnicodeDecodeError):
        return None
    parts = first[2:].split() if first.startswith("#!") else []
    return parts[0] if parts and Path(parts[0]).name.startswith("python") else None


def ensure_prisma_client(router: Router, run: Callable[..., subprocess.CompletedProcess[str]]) -> None:
    """Generate litellm's Prisma client if it is ungenerated; refuse if it can't be used."""
    try:
        _ensure_prisma_client(router, run)
        return
    except (OSError, subprocess.SubprocessError) as exc:
        failure = type(exc).__name__
    log("prisma_client", router.litellm_bin, "failed", reason=failure)
    raise Refused("the Prisma client could not be examined")


def _ensure_prisma_client(router: Router, run: Callable[..., subprocess.CompletedProcess[str]]) -> None:
    python = litellm_python(router.litellm_bin)
    env = {"HOME": os.path.expanduser("~"), "PATH": ":".join(router.path)}
    probe = partial(run, check=False, capture_output=True, text=True, env=env, timeout=PRISMA_TIMEOUT_S)
    if python is None or not os.access(python, os.X_OK):
        log("prisma_client", router.litellm_bin, "failed", reason="interpreter unresolved")
        raise Refused("litellm's interpreter could not be read from its launcher")
    first = probe([python, "-c", "from prisma import Prisma"])
    if first.returncode == 0:
        log("prisma_client", python, "ok")
        return
    if NOT_GENERATED not in first.stderr:
        log("prisma_client", python, "failed", reason="import")
        raise Refused("litellm's environment cannot import prisma, which the key store needs")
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


def installed(router: Router) -> dict[str, str]:
    """The generated config, settings, release environment and litellm a start would use now.

    A release's environment is built once and never upgraded in place, so its path identifies it."""
    config = Path(router.config_dir) / reconcile_litellm_config.CONFIG_FILENAME
    return {"config": hashlib.sha256(config.read_bytes()).hexdigest(),
            "settings": hashlib.sha256(router.model_dump_json().encode()).hexdigest(),
            "environment": str(Path(sys.prefix).resolve()),
            "litellm": str(Path(router.litellm_bin).resolve())}


def serve(router: Router, *, fetch: Callable[[str], str] | None = None,
          run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
          execve: Callable[[str, list[str], dict[str, str]], NoReturn] = os.execve) -> NoReturn:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s [%(name)s] %(message)s")
    secrets = resolve_secrets(router, fetch or partial(ssm_secret, region=router.region))
    config = generate_config(router)
    if "DATABASE_URL" in secrets:
        ensure_prisma_client(router, run)
    env = {
        EGRESS_PLACEHOLDER_ENV: EGRESS_PLACEHOLDER_DEFAULT,
        **router.environment,
        "HOME": os.path.expanduser("~"),
        "PATH": ":".join(router.path),
        "AWS_DEFAULT_REGION": router.region,
        **secrets,
    }
    argv = [router.litellm_bin, "--config", str(config), "--port", str(router.listen.port),
            "--host", str(router.listen.host)]
    _ = (Path(router.config_dir) / STARTED_WITH).write_text(
        json.dumps({**installed(router), "pid": os.getpid()}), encoding="utf-8")  # exec keeps the pid
    log("exec_litellm", router.litellm_bin, "starting", config=str(config))
    execve(router.litellm_bin, argv, env)


def main_pid() -> int:
    """The process systemd supervises as the proxy; 0 when the unit is not running."""
    shown = subprocess.run(["systemctl", "show", PROXY_UNIT, "-p", "MainPID", "--value"],
                           check=True, capture_output=True, text=True, timeout=COMMAND_TIMEOUT_S)
    return int(shown.stdout)


def owns_port(pid: int, port: int) -> bool:
    """Whether *pid* itself listens on *port*; another process holding the port does not count."""
    import psutil  # the router-tools extra, which only a host installs

    try:
        return any(c.status == psutil.CONN_LISTEN and c.laddr.port == port
                   for c in psutil.Process(pid).net_connections(kind="tcp"))
    except psutil.NoSuchProcess:
        return False
    except psutil.Error as exc:
        raise ProvenanceError("the proxy process could not be examined") from exc


def _serving(router: Router, pid: int) -> str:
    """What the supervised process is: ``current``, ``older``, ``not_listening`` or ``not_running``."""
    if pid == 0:
        return "not_running"
    try:
        started: object = json.loads((Path(router.config_dir) / STARTED_WITH).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return "older"  # started by something that leaves no record
    if started != {**installed(router), "pid": pid}:
        return "older"
    return "current" if owns_port(pid, router.listen.port) else "not_listening"


def _reconcile(deployment: Deployment, sleep: Callable[[float], None]) -> str:
    router = deployment.router
    os.environ.update(router.input_environment())
    config = Path(router.config_dir) / reconcile_litellm_config.CONFIG_FILENAME
    freshness = reconcile_litellm_config.run_provenance_check(config) if config.is_file() else 1
    if freshness not in (0, 1):
        return "could_not_run"
    if freshness == 1 and not reconcile_litellm_config.regenerate_config():
        return "generation_failed"
    pid = main_pid()
    serving = _serving(router, pid)
    if serving == "older":
        log("restart", PROXY_UNIT, "requested", pid=pid)
        with suppress(ProcessLookupError):
            os.kill(pid, signal.SIGTERM)  # the unit's own user; Restart=always starts what is installed
    for _ in range(deployment.systemd.restart_window_s // POLL_S):
        if serving == "current":
            break
        sleep(POLL_S)
        serving = _serving(router, main_pid())
    return serving


def reconcile(deployment: Deployment, *, sleep: Callable[[float], None] = time.sleep) -> int:
    """0 only when the supervised litellm runs what is installed and owns its port; 1 if not; 2 when unknown."""
    reason = None
    try:
        outcome = _reconcile(deployment, sleep)
    except (ImportError, OSError, ProvenanceError, ValueError, subprocess.SubprocessError) as exc:
        outcome, reason = "could_not_run", type(exc).__name__
    code = {"current": 0, "could_not_run": 2}.get(outcome, 1)
    log("reconcile", PROXY_UNIT, outcome, exit=code, reason=reason)
    return code
