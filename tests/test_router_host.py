"""Router host config, unit rendering, serve and reconcile."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
from pathlib import Path
from typing import Callable, NoReturn, cast

import pytest
import yaml

from krepis import reconcile_litellm_config
from krepis.check_router_config_provenance import ProvenanceError
from krepis.router_host import serve as host
from krepis.router_host.__main__ import main
from krepis.router_host.settings import Deployment

UNITS = Path(__file__).with_name("fixtures") / "router_host_units"
MASTER_KEY = "sk-test-master-value"


@pytest.fixture(autouse=True)
def restore_input_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """serve and reconcile export their inputs; keep them out of other tests."""
    for name in ("LLM_MODEL_REGISTRY_PATH", "LITELLM_PROVIDER_RPM_PATH", "LITELLM_PROXY_SETTINGS_PATH", "CONFIG_DIR"):
        monkeypatch.setenv(name, "")  # recorded, so teardown removes what the test exports
        monkeypatch.delenv(name)


def document(root: Path = Path("/srv/example")) -> dict[str, object]:
    release = root / "release"
    return {
        "deploy": {"release": {"version": "1.2.3", "lock_sha256": "0" * 64}},
        "router": {
            "user": "router",
            "path": ["/usr/local/bin", "/usr/bin", "/bin"],
            "venv": "/srv/example/venv",
            "config_dir": str(root / "litellm"),
            "region": "example-region-1",
            "listen": {"host": "127.0.0.1", "port": 4000},
            "secrets": {"master_key": "/example/router/master-key"},
            "inputs": {
                "registry": str(release / "models.yaml"),
                "provider_rpm": str(release / "provider-rpm.json"),
                "proxy_settings": str(release / "proxy-settings.json"),
            },
            "environment": {"PRISMA_HEALTH_WATCHDOG_INTERVAL_SECONDS": "3600"},
        },
        "systemd": {
            "config_path": "/etc/example/router.yaml",
            "restart_metric": {
                "aws": "/usr/bin/aws",
                "namespace": "Example/Router",
                "name": "RouterRestart",
                "dimensions": {"Host": "example"},
            },
        },
    }


def router(root: Path, **secrets: str) -> Deployment:
    doc = document(root)
    router_doc = doc["router"]
    assert isinstance(router_doc, dict)
    router_doc["secrets"] = {"master_key": "/example/router/master-key", **secrets}
    return Deployment.model_validate(doc)


def test_render_keeps_the_committed_systemd_directives(tmp_path: Path) -> None:
    config = tmp_path / "router.yaml"
    config.write_text(yaml.safe_dump(document()))
    assert main(["deploy", "--config", str(config), "--render", str(tmp_path / "units")]) == 0
    assert {p.name: p.read_text() for p in (tmp_path / "units").iterdir()} == {
        p.name: p.read_text() for p in UNITS.iterdir()
    }


def _set(section: str, **values: object) -> dict[str, object]:
    doc = document()
    target = doc
    for part in section.split("."):
        target = cast("dict[str, object]", target[part])
    target.update(values)
    return doc


@pytest.mark.parametrize("text", [
    yaml.safe_dump(_set("router", environment={"LITELLM_MASTER_KEY": "LEAKED"})),
    yaml.safe_dump(_set("router.secrets", database_url="postgresql://u:LEAKED@host/db")),
    "router: {secrets: {master_key: LEAKED: x",
    "router: !!int LEAKED",
    "router: !!timestamp LEAKED",
    yaml.safe_dump(_set("systemd", reconcile_dead_man_minutes=10)),
    yaml.safe_dump(_set("router", user="router\nExecStartPre=+/bin/true")),
    yaml.safe_dump(_set("router", user="")),
    yaml.safe_dump(_set("router", region="r\nUser=root")),
    yaml.safe_dump(_set("systemd.restart_metric", name="A B %n")),
    yaml.safe_dump(_set("systemd.restart_metric", namespace="X\nUser=root")),
    yaml.safe_dump(_set("systemd.restart_metric", dimensions={"Host": "a b"})),
    yaml.safe_dump(_set("systemd.restart_metric", dimensions={"Result": "ok"})),
], ids=["shadowed-secret", "literal-dsn", "broken-yaml", "wrong-int-tag", "wrong-timestamp-tag", "dead-man-too-short", "user-directive", "empty-user", "region-directive",
        "metric-specifier", "namespace-directive", "dimension-space", "dimension-collision"])
def test_config_check_refuses_a_bad_value_and_never_prints_a_value(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], text: str,
) -> None:
    config = tmp_path / "router.yaml"
    config.write_text(text)
    with pytest.raises(SystemExit) as error:
        main(["config", "check", "--config", str(config)])
    assert error.value.code == 2
    assert "LEAKED" not in capsys.readouterr().err


class Exec(Exception):
    pass


def capture_exec(calls: list[tuple[str, list[str], dict[str, str]]]) -> Callable[[str, list[str], dict[str, str]], NoReturn]:
    def execve(path: str, argv: list[str], env: dict[str, str]) -> NoReturn:
        calls.append((path, argv, env))
        raise Exec

    return execve


def stub_generation(monkeypatch: pytest.MonkeyPatch, root: Path, *, ok: bool) -> None:
    def regenerate() -> bool:
        if ok:
            target = root / "litellm"
            target.mkdir(parents=True, exist_ok=True)
            (target / reconcile_litellm_config.CONFIG_FILENAME).write_text("model_list: []\n")
        return ok

    monkeypatch.setattr(reconcile_litellm_config, "regenerate_config", regenerate)


def test_serve_passes_secrets_only_to_litellm_never_to_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    stub_generation(monkeypatch, tmp_path, ok=True)
    deployment = router(tmp_path)
    calls: list[tuple[str, list[str], dict[str, str]]] = []
    with pytest.raises(Exec):
        host.serve(deployment.router, fetch=lambda _name: f"{MASTER_KEY}\n", execve=capture_exec(calls))
    [(path, argv, env)] = calls
    config = str(tmp_path / "litellm" / reconcile_litellm_config.CONFIG_FILENAME)
    assert argv == [path, "--config", config, "--port", "4000", "--host", "127.0.0.1"]
    assert env["LITELLM_MASTER_KEY"] == MASTER_KEY
    assert "DATABASE_URL" not in env  # an empty DSN crashes Prisma; unset runs keyless
    assert env["EGRESS_PROXY_PLACEHOLDER"]  # generated egress rows name it as their key
    assert set(env) == {"EGRESS_PROXY_PLACEHOLDER", "LITELLM_MASTER_KEY", "HOME", "PATH", "AWS_DEFAULT_REGION",
                        "PRISMA_HEALTH_WATCHDOG_INTERVAL_SECONDS"}
    err = capsys.readouterr().err
    assert MASTER_KEY not in err
    steps = [json.loads(line)["step"] for line in err.splitlines() if line.startswith("{")]
    assert steps == ["resolve_secret", "generate_config", "exec_litellm"]


def test_serve_refuses_when_a_configured_secret_does_not_resolve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_generation(monkeypatch, tmp_path, ok=True)

    def fetch(name: str) -> str:
        if name.endswith("dsn"):
            raise LookupError(name)
        return MASTER_KEY

    deployment = router(tmp_path, database_url="/example/router/dsn")
    with pytest.raises(host.Refused, match="DATABASE_URL") as refused:
        host.serve(deployment.router, fetch=fetch, execve=capture_exec([]))
    assert refused.value.__cause__ is None and refused.value.__context__ is None


def test_serve_degrades_only_to_the_last_stamped_config_when_generation_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_generation(monkeypatch, tmp_path, ok=False)
    deployment = router(tmp_path)
    with pytest.raises(host.Refused, match="no stamped config"):
        host.serve(deployment.router, fetch=lambda _name: MASTER_KEY, execve=capture_exec([]))
    last = tmp_path / "litellm" / reconcile_litellm_config.CONFIG_FILENAME
    last.parent.mkdir(parents=True)
    last.write_text("general_settings: {}\n")
    with pytest.raises(host.Refused, match="no stamped config"):  # its age could not be told
        host.serve(deployment.router, fetch=lambda _name: MASTER_KEY, execve=capture_exec([]))
    last.write_text("general_settings: {x_registry_provenance: {registry_sha256: abc}}\n")
    calls: list[tuple[str, list[str], dict[str, str]]] = []
    with pytest.raises(Exec):
        host.serve(deployment.router, fetch=lambda _name: MASTER_KEY, execve=capture_exec(calls))
    assert calls[0][1][2] == str(last)


def test_serve_refuses_when_the_release_has_no_litellm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stub_generation(monkeypatch, tmp_path, ok=True)
    monkeypatch.setattr(host.sys, "prefix", str(tmp_path))
    with pytest.raises(host.Refused, match="could not be started") as refused:
        host.serve(router(tmp_path).router, fetch=lambda _name: MASTER_KEY)
    assert refused.value.__context__ is None


def test_prisma_generate_runs_only_for_an_ungenerated_client(tmp_path: Path) -> None:
    schema = tmp_path / "schema.prisma"
    schema.write_text("")
    deployment = router(tmp_path)
    ran: list[list[str]] = []
    generated = [False]

    def run(cmd: list[str], *, env: dict[str, str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        # `prisma generate` starts the release's own `prisma-client-py` by name.
        assert env["PATH"].split(":")[0] == str(Path(sys.prefix).resolve() / "bin")
        if cmd[1:3] == ["-m", "prisma"]:
            generated[0] = True
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if "find_spec" in cmd[-1]:
            return subprocess.CompletedProcess(cmd, 0, f"{schema}\n", "")
        if generated[0]:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 1, "", "RuntimeError: The Client hasn't been generated yet")

    host.ensure_prisma_client(deployment.router, run)
    assert ["-m", "prisma", "generate", "--schema", str(schema)] in [cmd[1:] for cmd in ran]
    ran.clear()
    host.ensure_prisma_client(deployment.router, run)
    assert len(ran) == 1  # a generated client costs one import probe


def _cannot_import(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(cmd, 1, "", "ModuleNotFoundError: prisma")


def _hangs(cmd: list[str], *, timeout: float, **_kwargs: object) -> subprocess.CompletedProcess[str]:
    raise subprocess.TimeoutExpired(cmd, timeout)  # Type=simple counts serve as started; only serve can end this


@pytest.mark.parametrize("run", [_cannot_import, _hangs])
def test_serve_refuses_a_key_store_that_litellm_could_not_open(
    tmp_path: Path, run: Callable[..., subprocess.CompletedProcess[str]],
) -> None:
    with pytest.raises(host.Refused) as refused:
        host.ensure_prisma_client(router(tmp_path).router, run)
    assert refused.value.__context__ is None


class Host:
    """A host whose systemd, provenance check and generator are scripted."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
        self.deployment = router(root)
        self.pid = os.getpid()
        self.listens = True
        self.freshness = 0
        self.stopped: list[int] = []
        self.killed: list[int] = []
        self.on_stop: Callable[[], None] = lambda: None
        stub_generation(monkeypatch, root, ok=True)
        for name in ("models.yaml", "provider-rpm.json", "proxy-settings.json"):
            source = root / "release" / name
            source.parent.mkdir(exist_ok=True)
            source.write_text("{}")

        def freshness(_path: Path) -> int:
            return self.freshness

        def owns_port(pid: int, port: int) -> bool:
            return self.listens and (pid, port) == (self.pid, self.deployment.router.listen.port)

        def kill(pid: int, number: int) -> None:
            (self.killed if number == signal.SIGKILL else self.stopped).append(pid)
            self.on_stop()

        monkeypatch.setattr(host, "main_pid", lambda: self.pid)
        monkeypatch.setattr(host, "owns_port", owns_port)
        monkeypatch.setattr(host.os, "kill", kill)
        monkeypatch.setattr(reconcile_litellm_config, "run_provenance_check", freshness)

    def start(self) -> None:
        with pytest.raises(Exec):
            host.serve(self.deployment.router, fetch=lambda _name: MASTER_KEY, execve=capture_exec([]))
        self.pid = os.getpid()

    def reconcile(self) -> int:
        return host.reconcile(self.deployment, sleep=lambda _s: None)


def _new_release(monkeypatch: pytest.MonkeyPatch, box: Host) -> None:
    monkeypatch.setattr(host.sys, "prefix", "/srv/example/next")


def _new_config(monkeypatch: pytest.MonkeyPatch, box: Host) -> None:
    config = Path(box.deployment.router.config_dir) / reconcile_litellm_config.CONFIG_FILENAME
    config.write_text("model_list: [changed]\n")


def _new_port(monkeypatch: pytest.MonkeyPatch, box: Host) -> None:
    listen = box.deployment.router.listen.model_copy(update={"port": 4001})
    moved = box.deployment.router.model_copy(update={"listen": listen})
    box.deployment = box.deployment.model_copy(update={"router": moved})


@pytest.mark.parametrize("drift", [_new_release, _new_config, _new_port])
def test_reconcile_stops_an_older_process_and_succeeds_only_on_the_installed_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drift: Callable[[pytest.MonkeyPatch, Host], None],
) -> None:
    box = Host(monkeypatch, tmp_path)
    box.start()
    assert (box.reconcile(), box.stopped) == (0, [])
    drift(monkeypatch, box)
    assert (box.reconcile(), box.stopped) == (1, [box.pid])  # it never ends, not even when killed
    assert set(box.killed) == {box.pid}
    box.on_stop = box.start
    box.killed.clear()
    assert (box.reconcile(), box.stopped, box.killed) == (0, [box.pid, box.pid], [])


@pytest.mark.parametrize("recorded", [True, False])
def test_reconcile_waits_for_a_starting_process_and_never_stops_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: bool,
) -> None:
    """The timer starts a stopped proxy and reconciles at once, before serve has written its record."""
    box = Host(monkeypatch, tmp_path)
    if recorded:
        box.start()
        box.pid += 1  # the record is the previous process's
    assert (box.reconcile(), box.stopped) == (1, [])
    waits: list[float] = []

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        box.start()

    assert (host.reconcile(box.deployment, sleep=sleep), box.stopped, len(waits)) == (0, [], 1)


def test_reconcile_restores_a_deleted_config_without_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    box = Host(monkeypatch, tmp_path)
    box.start()
    (Path(box.deployment.router.config_dir) / reconcile_litellm_config.CONFIG_FILENAME).unlink()
    assert (box.reconcile(), box.stopped) == (0, [])


def test_reconcile_keeps_the_running_process_when_a_stale_config_cannot_be_regenerated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    box = Host(monkeypatch, tmp_path)
    box.start()
    box.freshness = 1
    stub_generation(monkeypatch, tmp_path, ok=False)
    assert (box.reconcile(), box.stopped) == (1, [])


def test_the_supervised_process_is_the_one_systemd_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    systemctl = tmp_path / "systemctl"
    systemctl.write_text('#!/bin/sh\n[ "$*" = "show litellm-proxy.service -p MainPID --value" ] && echo 4242\n')
    systemctl.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    assert host.main_pid() == 4242


@pytest.mark.parametrize("fault, code", [
    ({"listens": False}, 1),  # another process holds the port, or litellm is still starting or failing to
    ({"pid": 0}, 1),
    ({"freshness": 2}, 2),
])
def test_reconcile_never_reports_success_or_restarts_when_litellm_does_not_serve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: dict[str, object], code: int,
) -> None:
    box = Host(monkeypatch, tmp_path)
    box.start()
    for name, value in fault.items():
        setattr(box, name, value)
    assert (box.reconcile(), box.stopped) == (code, [])


@pytest.mark.parametrize("error", [
    FileNotFoundError("systemctl"), subprocess.TimeoutExpired("systemctl", 15), ProvenanceError("denied")])
def test_reconcile_reports_unknown_when_the_process_cannot_be_examined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], error: Exception,
) -> None:
    box = Host(monkeypatch, tmp_path)
    box.start()

    def main_pid() -> int:
        raise error

    monkeypatch.setattr(host, "main_pid", main_pid)
    assert (box.reconcile(), box.stopped) == (2, [])
    assert json.loads(capsys.readouterr().err.splitlines()[-1])["outcome"] == "could_not_run"


def test_a_port_counts_only_for_the_process_that_listens_on_it() -> None:
    with socket.create_server(("127.0.0.1", 0)) as server:
        port = cast(int, server.getsockname()[1])
        assert host.owns_port(os.getpid(), port)
        with subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE) as other:
            assert not host.owns_port(other.pid, port)
            _ = other.communicate(b"\n")
        assert not host.owns_port(other.pid, port)  # it exited
    assert not host.owns_port(os.getpid(), port)


def test_reconcile_applies_a_new_release_without_a_git_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A release directory has no Git repository; generation must not need one to pick up new inputs."""
    regenerate = reconcile_litellm_config.regenerate_config
    box = Host(monkeypatch, tmp_path)
    box.start()
    monkeypatch.setattr(reconcile_litellm_config, "regenerate_config", regenerate)
    registry = Path(box.deployment.router.inputs.registry)
    registry.write_text("models: []\n")
    box.freshness = 1
    generated: list[list[str]] = []

    def generate(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        generated.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "model_list: [new]\n", "")

    monkeypatch.setattr(reconcile_litellm_config.subprocess, "run", generate)
    box.on_stop = box.start
    assert (box.reconcile(), box.stopped) == (0, [os.getpid()])
    assert generated[0][-1] == "--working-tree"  # the installed file; there is no commit to read


@pytest.mark.parametrize("config_exists", [True, False])
def test_reconcile_reports_unknown_when_an_input_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], config_exists: bool,
) -> None:
    box = Host(monkeypatch, tmp_path)
    if config_exists:
        box.start()
    Path(box.deployment.router.inputs.registry).unlink()
    assert (box.reconcile(), box.stopped) == (2, [])
    assert json.loads(capsys.readouterr().err.splitlines()[-1])["outcome"] == "could_not_run"
