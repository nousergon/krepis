"""Start the LiteLLM proxy, and reconcile it, from the router host config.

The registry and settings are files of the installed release; whatever deploys
the release updates them. ``serve`` resolves the master key and key-store DSN by
SSM name, regenerates the proxy config with the existing generator, ensures the
Prisma client exists when a key store is configured, then execs litellm with a
clean environment, leaving a record of what litellm was started with.
``reconcile`` runs the existing :mod:`krepis.reconcile_litellm_config`, which
restarts litellm when those files would generate a different config, and then
restarts it if it still serves an older config or release than the installed one.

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
import uuid
from functools import partial
from pathlib import Path
from typing import Callable, NoReturn

from krepis import reconcile_litellm_config
from krepis.agent_slot.secret_files import ssm_secret

from .settings import Router

RUN_ID = os.environ.get("INVOCATION_ID") or uuid.uuid4().hex
NOT_GENERATED = "hasn't been generated"
#: What the running litellm was started with, beside the generated config.
STARTED_WITH = "litellm_started_with.json"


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
        try:
            value = fetch(parameter)
        except Exception as exc:
            log("resolve_secret", env, "failed", reason=type(exc).__name__)
            raise Refused(f"{env} could not be resolved") from exc
        if not value.strip():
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
    if target.is_file() and target.stat().st_size > 0:
        # Stamped, so the provenance check reports it as stale rather than unknown.
        log("generate_config", str(target), "degraded_to_last_generated")
        return target
    log("generate_config", str(target), "failed")
    raise Refused("config generation failed and no generated config exists")


def litellm_python(litellm_bin: str) -> str | None:
    """litellm's own interpreter, from its console script's shebang."""
    try:
        first = Path(litellm_bin).read_text(encoding="utf-8").splitlines()[0]
    except (OSError, IndexError, UnicodeDecodeError):
        return None
    parts = first[2:].split() if first.startswith("#!") else []
    return parts[0] if parts and Path(parts[0]).name.startswith("python") else None


def ensure_prisma_client(router: Router, run: Callable[..., subprocess.CompletedProcess[str]]) -> None:
    """Generate litellm's Prisma client if, and only if, it is ungenerated."""
    python = litellm_python(router.litellm_bin)
    env = {"HOME": os.path.expanduser("~"), "PATH": ":".join(router.path)}
    probe = partial(run, check=False, capture_output=True, text=True, env=env)
    if python is None or not os.access(python, os.X_OK):
        log("prisma_client", router.litellm_bin, "skipped", reason="interpreter unresolved")
        return
    first = probe([python, "-c", "from prisma import Prisma"])
    if first.returncode == 0:
        log("prisma_client", python, "ok")
        return
    if NOT_GENERATED not in first.stderr:
        # litellm reports this itself at start; the precondition must not add a failure.
        log("prisma_client", python, "skipped", reason=first.stderr.strip()[-200:])
        return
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
    """The generated config and the release environment a start would use now."""
    config = Path(router.config_dir) / reconcile_litellm_config.CONFIG_FILENAME
    return {"config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
            "environment": str(Path(sys.prefix).resolve())}


def serve(router: Router, *, fetch: Callable[[str], str] | None = None,
          run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
          execve: Callable[[str, list[str], dict[str, str]], NoReturn] = os.execve) -> NoReturn:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s [%(name)s] %(message)s")
    secrets = resolve_secrets(router, fetch or partial(ssm_secret, region=router.region))
    config = generate_config(router)
    if "DATABASE_URL" in secrets:
        ensure_prisma_client(router, run)
    env = {
        **router.environment,
        "HOME": os.path.expanduser("~"),
        "PATH": ":".join(router.path),
        "AWS_DEFAULT_REGION": router.region,
        **secrets,
    }
    argv = [router.litellm_bin, "--config", str(config), "--port", str(router.listen.port),
            "--host", str(router.listen.host)]
    _ = (Path(router.config_dir) / STARTED_WITH).write_text(json.dumps(installed(router)), encoding="utf-8")
    log("exec_litellm", router.litellm_bin, "starting", config=str(config))
    execve(router.litellm_bin, argv, env)


def _serves_installed(router: Router) -> bool:
    try:
        started: object = json.loads((Path(router.config_dir) / STARTED_WITH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False  # started by something that leaves no record
    return started == installed(router)


def reconcile(router: Router) -> int:
    """Restart litellm unless it serves the installed release and inputs (exit 2: unknown)."""
    os.environ.update(router.input_environment())
    config = Path(router.config_dir) / reconcile_litellm_config.CONFIG_FILENAME
    before = config.read_bytes() if config.is_file() else None
    code = reconcile_litellm_config.main([])
    # A config this run just rewrote was followed by its own restart; the next run confirms that one.
    if code == 0 and before == config.read_bytes() and not _serves_installed(router):
        log("restart", router.litellm_bin, "started_with_older_release_or_config")
        code = 0 if reconcile_litellm_config.restart_litellm(config) else 1
    log("reconcile", router.inputs.registry, {0: "fresh_or_fixed", 1: "failed"}.get(code, "could_not_run"),
        exit=code)
    return code
