"""Prepare, qualify and start the LiteLLM proxy from the router host config.

Nothing here keeps state. ``nousergon_lib.host_release`` installs a release when its
inputs change, restarts the proxy, proves it and rolls back. systemd starts, stops and
retries the process. A release calls these in order:

- ``prepare`` (root, while its environment is built) generates and compiles litellm's Prisma client.
- ``qualify`` (the router's user, before activation) proves what the start will need.
- ``migrate`` (the router's user, before activation) brings the key store to this release's schema.
- ``serve`` (the unit's process) resolves the secrets by SSM name, generates the proxy
  config into the unit's runtime directory and execs litellm with a clean environment. It leaves out
  the models of a provider whose key it can't get; ``qualify`` refuses a release for that.
- ``ready`` (the unit's start) returns once litellm itself listens on its port.
- ``report`` (the deployer, after activation and on every later run) asks the running router for its
  models and prints its process id and release. It fails while the router runs without a provider, which
  the deployer publishes as an error; it does not restart a proven router for that.

Migrating apart from serving is what litellm's own deployment does in production. No
start of the router migrates, so no stop, crash or rollback of it can interrupt a migration. If
``migrate`` is killed, or a migration fails in its SQL, litellm refuses to migrate again until a
person has checked the database and run ``prisma migrate resolve``. Until then no new release
goes live, and the running one keeps serving, on a key store that may be partly newer.

Each key step writes one JSON line to stderr: ``step``, ``target``, ``outcome`` and
``run_id`` (systemd's ``INVOCATION_ID``). No secret or refused input is logged, nor the output of
a program run here, which can quote its input. Failed subprocesses report a fixed reason category
selected from the exit code and a bounded tail of their output.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Collection, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from functools import partial
from ipaddress import ip_address
from pathlib import Path
from typing import IO, NoReturn, cast

import yaml

from krepis import generate_litellm_proxy_config, model_registry
from krepis.alert_send import INDEX_ENV
from krepis.agent_slot.secret_files import ssm_secret
from krepis.plan_meter import PLAN_MODEL, PLANS
from krepis.safe_errors import failure
from krepis.strict_config import json_document, yaml_document

from .render import PROXY_UNIT
from .settings import PLAN_CALLERS, PLAN_USAGE, UPSTREAM_KEY, Router

RUN_ID = os.environ.get("INVOCATION_ID") or uuid.uuid4().hex
#: The environment this process runs from. It holds litellm too. Resolved once: a deploy can move
#: the link in the path while this process runs.
VENV = Path(sys.prefix).resolve()
READY_POLL_S = 1.0
#: In litellm's environment: the release folder it was started from, which `report` reads back from the
#: process. The environment does not say: releases with one lock share it.
FOLDER = "KREPIS_ROUTER_FOLDER"
#: litellm imports it by name; it can't be imported here, because only litellm's environment has litellm.
SCAN = "krepis.router_host.request_scan"
REPORT_TIMEOUT_S = 30
#: Fails unless the generated client loads and its engine runs. An import alone passes with no engine.
PRISMA_ENGINE = ("from prisma.client import BINARY_PATHS; from prisma.engine.utils import ensure;"
                 " ensure(BINARY_PATHS.query_engine)")
#: Fails on a deployment litellm refuses. The proxy itself drops such a deployment, and every alias
#: that points at it, and starts without them.
#: In an event loop, as the proxy does it: litellm needs one for a budget.
LITELLM_LOADS = """import asyncio, sys, yaml; from litellm import Router; config = yaml.safe_load(sys.stdin)
async def load(): Router(model_list=config['model_list'], ignore_invalid_deployments=False, **config['router_settings'])
asyncio.run(load())"""
#: Fails on what the proxy itself refuses when it starts, such as a callback that it can't call. The Router never sees that.
PROXY_LOADS = """import asyncio, sys, tempfile; from litellm.proxy.proxy_server import ProxyConfig
with tempfile.NamedTemporaryFile('w', suffix='.yaml') as file:
    file.write(sys.stdin.read()); file.flush()
    asyncio.run(ProxyConfig().load_config(router=None, config_file_path=file.name))"""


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


_OUTPUT_LIMIT = 64 * 1024
_FAILURE_REASONS = {
    b"permission denied": "permission_denied",
    b"p1001": "cannot_reach_database",
    b"could not translate host name": "cannot_reach_database",
    b"connection refused": "cannot_reach_database",
    b"password authentication failed": "database_login_refused",
    b"timed out waiting for": "lock_timeout",
    b"lock timeout": "lock_timeout",
    b"p3009": "failed_migration",
    b"p3018": "failed_migration",
}


def _output_tail(output: IO[bytes]) -> bytearray:
    tail = bytearray()
    while chunk := output.read(8192):
        del tail[:max(0, len(tail) + len(chunk) - _OUTPUT_LIMIT)]
        tail.extend(chunk)
    return tail


def _run(step: str, argv: list[str], env: Mapping[str, str], *, given: str = "") -> None:
    with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, env=env) as child, ThreadPoolExecutor(max_workers=1) as pool:
        assert child.stdin is not None and child.stdout is not None
        # Drain output while sending stdin: a command can fill either pipe first.
        captured = pool.submit(_output_tail, child.stdout)
        with suppress(BrokenPipeError), child.stdin:
            _ = child.stdin.write(given.encode())
        tail = captured.result()
        code = child.wait()
    target = Path(argv[0]).name
    if code:
        folded = tail.lower()
        reason = next((reason for phrase, reason in _FAILURE_REASONS.items() if phrase in folded),
                      "out_of_memory" if code == -9 else "unknown")
        log(step, target, "failed", exit=code, command=shlex.join(argv), reason=reason)
        raise Refused(f"{step} failed")
    log(step, target, "ok", exit=code)


def prepare() -> None:
    """Generate litellm's Prisma client if this environment holds Prisma, whatever the config says:
    a key store can be configured later without a new environment. Safe to repeat."""
    prisma = importlib.util.find_spec("prisma")
    if prisma is None or not prisma.submodule_search_locations:
        log("generate_prisma_client", str(VENV), "not_installed")
        return
    litellm = importlib.util.find_spec("litellm")
    if litellm is None or not litellm.submodule_search_locations:
        raise Refused("the environment holds Prisma but not litellm")
    schema = Path(litellm.submodule_search_locations[0]) / "proxy" / "schema.prisma"
    _ = os.umask(0o022)  # the router's user reads what root writes here
    _run("generate_prisma_client", [str(VENV / "bin" / "prisma"), "generate", "--schema", str(schema)],
         {**os.environ, **base_environment(tuple(os.environ.get("PATH", os.defpath).split(":")))})
    # pip can't compile what did not exist yet, and the router's user can't store the result here: without this,
    # every start compiles the client again and needs far more memory.
    _run("compile_prisma_client", [sys.executable, "-I", "-m", "compileall", "-q", prisma.submodule_search_locations[0]],
         os.environ)


def _check_groups(path: Path, upstreams: Collection[str]) -> None:
    """Refuse a registry that the generator would turn into a config with models or groups missing, or
    with an upstream that no row uses: its models would go on through the egress proxy."""
    document = yaml_document(path.read_text(encoding="utf-8"))
    registry = model_registry.Registry(path, cast("dict[str, object]", document))
    if len(registry.models) != len(registry.doc.get("models") or []) or not all(registry.models):
        raise Refused("a registry row has no id, or shares it with another row")
    if not set(upstreams) <= {row.get("upstream_host") for row in registry.models.values() if row.get("route") == "egress_proxy"}:
        raise Refused("an upstream is for a host that no egress_proxy row names")
    if not registry.groups:
        raise Refused("the registry has no model group")
    live = registry.live_models_for("api")
    for number, members in enumerate(registry.groups.values(), 1):
        if not all(member in registry.models for member in members):
            raise Refused(f"model group {number} names a model that the registry does not have")
        if not any(member in live for member in members):
            raise Refused(f"model group {number} has no model that is in service")


def upstream_key_name(host: str) -> str:
    """The variable in litellm's environment that holds *host*'s key."""
    return UPSTREAM_KEY + host.upper().replace("-", "__").replace(".", "_")


def _limit_spend(router: Router, config: dict[str, object]) -> None:
    """Give litellm the budgets of the upstreams that have one. It adds up cost by provider name, which is
    the wire a row speaks and not its host, and its limit for a deployment would count each model alone.
    So a host can have a budget only if no other host speaks its wire."""
    rows = cast("list[dict[str, dict[str, object]]]", config["model_list"])
    wires = [str(row["litellm_params"]["model"]).split("/")[0] for row in rows]
    budgets: dict[str, dict[str, object]] = {}
    for host, upstream in router.upstreams.items():
        if upstream.budget is None:
            continue
        key = f"os.environ/{upstream_key_name(host)}"
        spoken = {wire for wire, row in zip(wires, rows, strict=True) if row["litellm_params"]["api_key"] == key}
        for wire, row in zip(wires, rows, strict=True):
            if wire not in spoken:
                continue
            params = row["litellm_params"]
            if params["api_key"] != key or len(spoken) > 1:
                raise Refused(f"{host} can't have a budget: it speaks two wires, or another host speaks the same one")
            if not (params.get("input_cost_per_token") and params.get("output_cost_per_token")):
                raise Refused(f"{host} can't have a budget: a model of it has no input or output price")
            # litellm also takes a deployment's id as a model, and no budget holds for that. A model's name wins.
            row["model_info"] = {"id": row["model_name"]}
            budgets[wire] = {"budget_limit": upstream.budget.usd, "time_period": upstream.budget.per}
    if budgets:
        cast("dict[str, object]", config["router_settings"])["provider_budget_config"] = budgets
        # A request with `no-log` skips every callback of litellm, and its budget counts in one.
        cast("dict[str, object]", config["litellm_settings"])["global_disable_no_log_param"] = True


def _name_models(registry: Path, served: list[dict[str, object]], plans: Collection[str]) -> list[dict[str, object]]:
    """Name each keyword's entry for a person who chooses a model, and return each model that one of *plans* has
    again, for the plan's own program. litellm shows `display_name` and `description` in the model list that it gives a
    caller with an `anthropic-version` header. Only a keyword has a description, which is the version it runs, so a list
    for a person leaves out what has none: groups, and names with a version in them.

    `mode` tells the caller to start krepis-agent for a plan's model, and the entry names the version that the program then
    asks for. Its address leads nowhere, so neither a call that gets past the scan's refusal, as a fallback does, nor
    litellm's own health check reaches a provider."""
    document = model_registry.load_registry(registry)
    live, offered = document.live_models, list[dict[str, object]]()
    entries = {row["model_name"]: row for row in served}
    for name, entry in cast("Mapping[str, object]", document.doc.get("keywords") or {}).items():
        if not (model := live.get(name)):
            continue
        version, title = model_registry.Keyword.model_validate(entry).versions[0], str(model["name"])
        info: dict[str, object] = {"display_name": title, "description": version.offered_as.rpartition("/")[2]}
        if row := entries.get(name):  # none while its provider has no key, which a plan does not need
            row["model_info"] = {**cast("dict[str, object]", row.get("model_info") or {}), **info}
        # litellm's word for the API that OpenAI's newer models speak, and no part of their name.
        asked = version.model.removeprefix("responses/")
        plan = next((plan for plan in plans if PLANS[plan] == model.get("provider")), None)
        # A model that a reseller serves has the reseller's name for it, which a plan's program can't ask for.
        if plan and "/" not in asked:
            offered.append({"model_name": name + PLAN_MODEL,
                            "model_info": {**info, "display_name": title.partition(" (")[0] + " (subscription)", "mode": plan},
                            # Under a name of its own: litellm keeps one `mode` for all entries of the same model.
                            "litellm_params": {"model": f"{PLANS[plan]}/{plan}/{asked}",
                                               "api_base": "http://127.0.0.1:1",  # where nothing listens
                                               "api_key": f"os.environ/{model_registry.EGRESS_PLACEHOLDER_ENV}"}})
    return offered


def proxy_config(router: Router, folder: Path, *, without: Collection[str] = ()) -> str:
    """The proxy config that the files in *folder* generate, *without* the models of these upstreams."""
    inputs = router.inputs
    os.environ.update({"LITELLM_PROVIDER_RPM_PATH": str(folder / inputs.provider_rpm),
                       "LITELLM_PROXY_SETTINGS_PATH": str(folder / inputs.proxy_settings)})
    _check_groups(folder / inputs.registry, router.upstreams)
    for name in (inputs.provider_rpm, inputs.proxy_settings):
        _ = json_document((folder / name).read_text(encoding="utf-8"))  # The generator would take a repeated key.
    # A release is not a Git checkout: an empty commit id stops the generator from asking git for one.
    config = generate_litellm_proxy_config.generate(
        folder / inputs.registry, git_sha="", registry_source="release",
        upstreams={host: (upstream.address, None if host in without else upstream_key_name(host))
                   for host, upstream in router.upstreams.items()})
    keys = {f"os.environ/{name}" for name in (*_litellm_environment(router), *map(upstream_key_name, router.upstreams))}
    deployments = cast("list[dict[str, dict[str, object]]]", config["model_list"])
    if not all(deployment["litellm_params"]["api_key"] in keys for deployment in deployments):
        raise Refused("a model takes its key from a variable that the router does not set")
    _limit_spend(router, config)
    federated = {f"os.environ/{upstream_key_name(host)}": upstream.federation.litellm_params(upstream.address)
                 for host, upstream in router.upstreams.items() if upstream.federation}
    for deployment in deployments:
        params = deployment["litellm_params"]
        if sign_in := federated.get(str(params["api_key"])):
            if not str(params["model"]).startswith("anthropic/"):
                raise Refused("a model of an upstream with a federation does not speak Anthropic's API, so it can't use that")
            del params["api_key"]  # litellm would take it first
            params.update(sign_in)
    served = cast("list[dict[str, object]]", config["model_list"])
    offered = _name_models(folder / inputs.registry, served, router.plan_callers)
    aliases = cast("dict[str, dict[str, str]]", config["router_settings"])["model_group_alias"]
    if {row["model_name"] for row in offered} & ({row["model_name"] for row in served} | aliases.keys()):
        raise Refused("a model of a plan has the name of another model or group")
    served.extend(offered)
    if router.scan_requests:
        cast("dict[str, object]", config["litellm_settings"])["callbacks"] = [f"{SCAN}.scan"]
    return yaml.safe_dump(config, sort_keys=False, allow_unicode=True)


def _litellm_environment(router: Router) -> dict[str, str]:
    """litellm's environment, apart from its secrets."""
    return {
        model_registry.EGRESS_PLACEHOLDER_ENV: model_registry.EGRESS_PLACEHOLDER_DEFAULT,
        **router.environment,
        **base_environment(router.path),
        "AWS_DEFAULT_REGION": router.region,
        **({PLAN_CALLERS: json.dumps(router.plan_callers)} if router.plan_callers else {}),
        **({PLAN_USAGE: router.plan_usage.model_dump_json()} if router.plan_usage else {}),
    }


def qualify(router: Router, folder: Path, *, fetch: Callable[[str], str] | None = None) -> None:
    config = proxy_config(router, folder)
    log("generate_config", router.inputs.registry, "ok")
    keys, missing = resolve_upstream_keys(router, fetch or partial(ssm_secret, region=router.region))
    if missing:
        raise Refused(f"no key for {', '.join(missing)}: this release would not serve its models")
    env, python = _litellm_environment(router), str(VENV / "bin" / "python")
    _run("check_litellm", [str(VENV / "bin" / "litellm"), "--version"], env)
    _run("check_litellm_config", [python, "-I", "-c", LITELLM_LOADS], {**env, **keys}, given=config)
    _run("check_proxy_config", [python, "-I", "-c", PROXY_LOADS], {**env, **keys}, given=config)
    if router.scan_requests:
        _run("check_request_scan", [python, "-I", "-m", SCAN], env)
    if router.has_key_store:
        _run("check_prisma_engine", [python, "-I", "-c", PRISMA_ENGINE], env)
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
    if router.local_database:
        resolved["DATABASE_URL"] = router.local_database.dsn
    return resolved


def resolve_upstream_keys(router: Router, fetch: Callable[[str], str]) -> tuple[dict[str, str], list[str]]:
    """The providers' keys by variable, and the hosts that have none. One provider's key must not decide
    whether the others are served, so nothing is raised here."""
    resolved: dict[str, str] = {}
    missing: list[str] = []
    for host, upstream in router.upstreams.items():
        if upstream.key is None:
            continue
        try:
            value, reason = fetch(upstream.key).strip(), "empty"
        except Exception as error:  # noqa: BLE001 - whatever failed, the other providers are still served
            value, reason = "", failure(error)
        if value:
            resolved[upstream_key_name(host)] = value
            log("resolve_upstream_key", host, "ok")
        else:
            missing.append(host)
            log("resolve_upstream_key", host, "not_served", reason=reason)
    return resolved, missing


def migrate(router: Router, *, fetch: Callable[[str], str] | None = None) -> None:
    """litellm takes its own lock and applies only what the key store lacks. Its older resolver also
    drops every table of the schema that litellm doesn't know, so a shared key store needs the newer one."""
    if not router.has_key_store:
        log("migrate_key_store", PROXY_UNIT, "no_key_store")
        return
    secrets = resolve_secrets(router, fetch or partial(ssm_secret, region=router.region))
    # litellm copies its migrations here: it may have to add one, and its own package is read-only.
    with tempfile.TemporaryDirectory() as folder:
        _run("migrate_key_store", [str(VENV / "bin" / "litellm"), "--skip_server_startup"],
             {**_litellm_environment(router), "LITELLM_MIGRATION_DIR": folder,
              "USE_V2_MIGRATION_RESOLVER": "true", **secrets})


def serve(router: Router, folder: Path, *, fetch: Callable[[str], str] | None = None,
          execve: Callable[[str, list[str], dict[str, str]], NoReturn] = os.execve) -> NoReturn:
    fetch = fetch or partial(ssm_secret, region=router.region)
    secrets = resolve_secrets(router, fetch)
    keys, missing = resolve_upstream_keys(router, fetch)
    runtime = Path(os.environ["RUNTIME_DIRECTORY"])
    config = runtime / "litellm_config.yaml"
    _ = config.write_text(proxy_config(router, folder, without=missing), encoding="utf-8")
    log("generate_config", str(config), "ok")
    env = {
        **_litellm_environment(router),
        "DISABLE_SCHEMA_UPDATE": "true",  # migrate has done it
        FOLDER: str(folder),
        "INVOCATION_ID": RUN_ID,  # request_scan logs from inside litellm
        # request_scan alerts from inside litellm too: without the host's send index they bypass the send gate.
        **({INDEX_ENV: os.environ[INDEX_ENV]} if INDEX_ENV in os.environ else {}),
        **keys,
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


def report(router: Router, name: str, *, fetch: Callable[[str], str] | None = None) -> dict[str, object]:
    """What ``nousergon_lib.host_deploy`` asks of ``health.report``: the process that serves the port and
    the config file *name* in the release folder that process was started from. The deployer compares the
    process with systemd's. Refused unless it lists its models for the stored master key. litellm answers
    this from its key store, if it has one, so a store that was never migrated, or cannot be reached,
    fails too. So does a router that started without the key of an upstream."""
    import psutil
    import requests

    port, address = router.listen.port, router.listen.host
    pids = {c.pid for c in psutil.net_connections(kind="tcp")
            if c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == port}
    if len(pids) != 1 or None in pids:  # None: another user's process, seen without root
        raise Refused(f"{len(pids)} known processes listen on the router's port")
    [pid] = pids
    environment = psutil.Process(pid).environ()
    folder = environment.get(FOLDER)
    if not folder:
        raise Refused("the process on the router's port was not started by serve")
    key = (fetch or partial(ssm_secret, region=router.region))(router.secrets.master_key).strip()
    if address.is_unspecified:
        address = ip_address("::1" if address.version == 6 else "127.0.0.1")
    host = f"[{address}]" if address.version == 6 else str(address)
    with requests.Session() as session:
        session.trust_env = False  # no proxy for a local address, and no netrc in place of the key
        answer = session.get(f"http://{host}:{port}/v1/models", allow_redirects=False,
                             headers={"Authorization": f"Bearer {key}"}, timeout=REPORT_TIMEOUT_S)
    if answer.status_code != requests.codes.ok:
        raise Refused(f"the router refused the master key's request: HTTP {answer.status_code}")
    if not answer.json()["data"]:
        raise Refused("the router offers no model")
    if missing := [host for host, upstream in router.upstreams.items() if upstream.key and upstream_key_name(host) not in environment]:
        raise Refused(f"the router runs without the models of {', '.join(missing)}")
    log("report", PROXY_UNIT, "ok", pid=pid)
    return {"pid": pid, "release": str(Path(folder) / name)}
