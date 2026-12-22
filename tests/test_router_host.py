"""Router host config, unit rendering, serve and reconcile."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Callable, NoReturn, cast

import pytest
import yaml

from krepis import reconcile_litellm_config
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
    def regenerate(*, installed: bool) -> bool:
        assert installed  # a release has no Git repository to read a committed registry from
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


@pytest.mark.parametrize("empty", [True, False])
def test_serve_refuses_when_a_configured_secret_does_not_resolve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty: bool,
) -> None:
    stub_generation(monkeypatch, tmp_path, ok=True)

    def fetch(name: str) -> str:
        if name.endswith("dsn"):
            if empty:
                return "\n"
            raise LookupError(name)
        return MASTER_KEY

    deployment = router(tmp_path, database_url="/example/router/dsn")
    with pytest.raises(host.Refused, match="DATABASE_URL") as refused:
        host.serve(deployment.router, fetch=fetch, execve=capture_exec([]))
    assert refused.value.__cause__ is None and refused.value.__context__ is None


def test_serve_degrades_only_to_a_complete_generated_config_when_generation_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_generation(monkeypatch, tmp_path, ok=False)
    deployment = router(tmp_path)
    with pytest.raises(host.Refused, match="can be reused"):
        host.serve(deployment.router, fetch=lambda _name: MASTER_KEY, execve=capture_exec([]))
    last = tmp_path / "litellm" / reconcile_litellm_config.CONFIG_FILENAME
    last.parent.mkdir(parents=True)
    for unusable in ("", "model_list: [{}]\ngeneral_settings: {}", "model_list: [{}]\ngeneral_settings: {x_registry_provenance: true}",
                     "model_list: [{}]\ngeneral_settings: {x_registry_provenance: {git_sha: abc}}",
                     "general_settings: {x_registry_provenance: {registry_sha256: abc}}", "[broken"):
        last.write_text(unusable)
        with pytest.raises(host.Refused, match="can be reused"):
            host.serve(deployment.router, fetch=lambda _name: MASTER_KEY, execve=capture_exec([]))
    last.write_text("model_list: [{}]\ngeneral_settings: {x_registry_provenance: {registry_sha256: abc}}\n")
    calls: list[tuple[str, list[str], dict[str, str]]] = []
    with pytest.raises(Exec):
        host.serve(deployment.router, fetch=lambda _name: MASTER_KEY, execve=capture_exec(calls))
    assert calls[0][1][2] == str(last)


def test_serve_refuses_when_the_release_has_no_litellm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stub_generation(monkeypatch, tmp_path, ok=True)
    monkeypatch.setattr(host, "RELEASE", tmp_path)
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
    """A host with the reconcile unit's three commands; systemd and the generator are scripted."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
        self.deployment = router(root)
        self.freshness = 0
        self.restarts = self.starts = 0
        self.on_restart: Callable[[], None] = self.start
        self.directory = root / "litellm"
        self.runtime = root / "runtime"
        self.runtime.mkdir()
        monkeypatch.setenv("RUNTIME_DIRECTORY", str(self.runtime))
        stub_generation(monkeypatch, root, ok=True)
        for name in ("models.yaml", "provider-rpm.json", "proxy-settings.json"):
            source = root / "release" / name
            source.parent.mkdir(exist_ok=True)
            source.write_text("{}")

        def freshness(_path: Path) -> int:
            return self.freshness

        def new_invocation() -> None:
            self.starts += 1
            monkeypatch.setattr(host, "RUN_ID", f"start-{self.starts}")

        self.new_invocation = new_invocation
        monkeypatch.setattr(reconcile_litellm_config, "run_provenance_check", freshness)

    def start(self) -> None:
        self.new_invocation()
        with pytest.raises(Exec):
            host.serve(self.deployment.router, fetch=lambda _name: MASTER_KEY, execve=capture_exec([]))

    def tick(self) -> int:
        """One run of the unit: a failed line ends it, and systemd empties the RuntimeDirectory."""
        request = self.runtime / "restart"
        try:
            code = host.reconcile(self.deployment.router)
            if code == 0 and request.exists():
                self.restarts += 1
                self.on_restart()
            return code or host.reconcile(self.deployment.router, confirm=True)
        finally:
            request.unlink(missing_ok=True)


def _new_release(monkeypatch: pytest.MonkeyPatch, box: Host) -> None:
    monkeypatch.setattr(host, "RELEASE", Path("/srv/example/next"))


def _new_config(monkeypatch: pytest.MonkeyPatch, box: Host) -> None:
    (box.directory / reconcile_litellm_config.CONFIG_FILENAME).write_text("model_list: [changed]\n")


def _new_port(monkeypatch: pytest.MonkeyPatch, box: Host) -> None:
    listen = box.deployment.router.listen.model_copy(update={"port": 4001})
    moved = box.deployment.router.model_copy(update={"listen": listen})
    box.deployment = box.deployment.model_copy(update={"router": moved})


def _damaged_record(monkeypatch: pytest.MonkeyPatch, box: Host) -> None:
    (box.directory / host.STARTED_WITH).write_text("")


@pytest.mark.parametrize("drift", [_new_release, _new_config, _new_port, _damaged_record])
def test_reconcile_restarts_once_for_what_is_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drift: Callable[[pytest.MonkeyPatch, Host], None],
) -> None:
    box = Host(monkeypatch, tmp_path)
    box.start()
    assert (box.tick(), box.restarts) == (0, 0)
    drift(monkeypatch, box)
    assert (box.tick(), box.restarts) == (0, 1)
    assert (box.tick(), box.restarts) == (0, 1)


def test_a_restart_that_did_not_apply_is_reported_and_never_repeated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The restarted proxy is healthy but still differs; cycling it every tick would be the outage."""
    box = Host(monkeypatch, tmp_path)
    box.start()
    old = box.deployment
    _new_port(monkeypatch, box)
    new = box.deployment

    def starts_the_old_settings() -> None:
        box.deployment = old
        box.start()
        box.deployment = new

    box.on_restart = starts_the_old_settings
    assert [box.tick() for _ in range(3)] == [1, 1, 1]
    assert box.restarts == 1
    starts_the_old_settings()  # it crashed and systemd started it: a new start is worth one more try
    assert [box.tick() for _ in range(2)] == [1, 1]
    assert box.restarts == 2
    box.on_restart = box.start
    _new_config(monkeypatch, box)  # what is installed changed, so it is worth another try
    assert (box.tick(), box.restarts) == (0, 3)


def test_a_release_installed_during_a_restart_is_applied_by_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    box = Host(monkeypatch, tmp_path)
    box.start()
    _new_port(monkeypatch, box)

    def starts_then_a_release_arrives() -> None:
        box.start()
        _new_release(monkeypatch, box)

    box.on_restart = starts_then_a_release_arrives
    assert (box.tick(), box.restarts) == (1, 1)
    box.on_restart = box.start
    assert (box.tick(), box.restarts) == (0, 2)


def test_a_restart_that_was_interrupted_is_requested_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    box = Host(monkeypatch, tmp_path)
    box.start()
    _new_port(monkeypatch, box)
    assert host.reconcile(box.deployment.router) == 0
    (box.runtime / "restart").unlink()  # the unit was stopped before it restarted the proxy
    assert (box.tick(), box.restarts) == (0, 1)


def test_a_release_installed_during_a_run_is_not_reported_as_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    box = Host(monkeypatch, tmp_path)
    box.start()
    assert host.reconcile(box.deployment.router) == 0
    _new_release(monkeypatch, box)  # confirm starts from the new one
    assert host.reconcile(box.deployment.router, confirm=True) == 1
    assert (box.tick(), box.restarts) == (0, 1)


def test_reconcile_restores_a_deleted_config_without_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    box = Host(monkeypatch, tmp_path)
    box.start()
    (box.directory / reconcile_litellm_config.CONFIG_FILENAME).unlink()
    assert (box.tick(), box.restarts) == (0, 0)


def test_reconcile_keeps_the_running_proxy_when_a_stale_config_cannot_be_regenerated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    box = Host(monkeypatch, tmp_path)
    box.start()
    box.freshness = 1
    stub_generation(monkeypatch, tmp_path, ok=False)
    assert (box.tick(), box.restarts) == (1, 0)


def test_a_degraded_start_fails_every_run_until_generation_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reused config can match its inputs exactly, so its freshness never shows the failure."""
    box = Host(monkeypatch, tmp_path)
    (box.directory).mkdir()
    (box.directory / reconcile_litellm_config.CONFIG_FILENAME).write_text(
        "model_list: [{}]\ngeneral_settings: {x_registry_provenance: {registry_sha256: abc}}\n")
    stub_generation(monkeypatch, tmp_path, ok=False)
    box.start()
    assert [box.tick(), box.tick()] == [1, 1]
    assert box.restarts == 0
    stub_generation(monkeypatch, tmp_path, ok=True)
    assert (box.tick(), box.restarts) == (0, 1)  # generation now gives another config


def test_reconcile_reads_the_installed_registry_without_a_git_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    regenerate = reconcile_litellm_config.regenerate_config
    box = Host(monkeypatch, tmp_path)
    box.start()
    monkeypatch.setattr(reconcile_litellm_config, "regenerate_config", regenerate)
    fixture = Path(__file__).with_name("router_tools") / "fixtures" / "registry.yaml"
    Path(box.deployment.router.inputs.registry).write_bytes(fixture.read_bytes())
    box.freshness = 1
    assert (box.tick(), box.restarts) == (0, 1)
    config = cast("dict[str, object]", yaml.safe_load(
        (box.directory / reconcile_litellm_config.CONFIG_FILENAME).read_text()))
    assert config["model_list"]


def test_a_failed_generation_never_logs_what_the_generator_printed(tmp_path: Path) -> None:
    box_config = tmp_path / "router.yaml"
    doc = document(tmp_path)
    box_config.write_text(yaml.safe_dump(doc))
    release, runtime = tmp_path / "release", tmp_path / "runtime"
    release.mkdir()
    runtime.mkdir()
    (release / "models.yaml").write_bytes(
        (Path(__file__).with_name("router_tools") / "fixtures" / "registry.yaml").read_bytes())
    (release / "provider-rpm.json").write_text("{}")
    (release / "proxy-settings.json").write_text('{"LEAKED": 1}')
    ran = subprocess.run([sys.executable, "-m", "krepis.router_host", "reconcile", "--config", str(box_config)],
                         capture_output=True, text=True, check=False, env={**os.environ, "RUNTIME_DIRECTORY": str(runtime)})
    assert ran.returncode == 1
    assert [json.loads(line)["outcome"] for line in ran.stderr.splitlines()] == ["generation_failed"]
    assert "LEAKED" not in ran.stdout + ran.stderr


@pytest.mark.parametrize("config_exists, fault", [(True, "registry"), (False, "registry"), (True, "provenance")])
def test_reconcile_reports_unknown_when_it_cannot_examine_its_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], config_exists: bool, fault: str,
) -> None:
    box = Host(monkeypatch, tmp_path)
    box.start()
    if fault == "registry":
        Path(box.deployment.router.inputs.registry).unlink()
        if not config_exists:
            (box.directory / reconcile_litellm_config.CONFIG_FILENAME).unlink()
    else:
        box.freshness = 2
    assert (box.tick(), box.restarts) == (2, 0)
    assert json.loads(capsys.readouterr().err.splitlines()[-1])["outcome"] == "could_not_run"


def _settings(port: int) -> host.Router:
    doc = document()
    cast("dict[str, object]", doc["router"])["listen"] = {"host": "127.0.0.1", "port": port}
    return Deployment.model_validate(doc).router


def test_the_proxy_is_ready_only_once_it_listens_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    class Waits(Exception):
        pass

    def waits(_seconds: float) -> None:
        raise Waits

    with socket.create_server(("127.0.0.1", 0)) as server, socket.create_connection(server.getsockname()) as client:
        port, client_port = (cast(int, end.getsockname()[1]) for end in (server, client))
        monkeypatch.setenv("MAINPID", str(os.getpid()))
        host.ready(_settings(port), sleep=waits)
        with pytest.raises(Waits):
            host.ready(_settings(client_port), sleep=waits)  # it uses the port but does not listen on it
        with subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE) as other:
            monkeypatch.setenv("MAINPID", str(other.pid))
            polls: list[float] = []

            def exits(seconds: float) -> None:
                polls.append(seconds)
                _ = other.communicate(b"\n")

            with pytest.raises(host.Refused, match="exited"):  # so systemd fails the start at once
                host.ready(_settings(port), sleep=exits)  # this process holds the port, not that one
            assert len(polls) == 1


COMMANDS = [("serve", "serve"), ("ready", "ready"), ("reconcile", "reconcile"), ("confirm", "reconcile")]


@pytest.mark.parametrize("command, module", COMMANDS)
def test_a_unit_command_that_crashes_fails_and_logs_no_exception_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], command: str, module: str,
) -> None:
    config = tmp_path / "router.yaml"
    config.write_text(yaml.safe_dump(document()))

    def step(_router: object, *, confirm: bool = False) -> int:
        raise OSError(28, "LEAKED")  # such as a full disk when the start record is written

    monkeypatch.setattr(f"krepis.router_host.__main__.{module}", step)
    assert main([command, "--config", str(config)]) == 1
    [line] = capsys.readouterr().err.splitlines()
    assert "LEAKED" not in line
    assert (json.loads(line)["outcome"], json.loads(line)["reason"]) == ("crashed", "OSError")


@pytest.mark.parametrize("command, module", COMMANDS)
def test_each_unit_command_runs_its_step_and_returns_its_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, module: str,
) -> None:
    config = tmp_path / "router.yaml"
    config.write_text(yaml.safe_dump(document()))
    ran: list[bool] = []

    def step(_router: object, *, confirm: bool = False) -> int:
        ran.append(confirm)
        if module != "reconcile":
            raise host.Refused("no")
        return 1

    monkeypatch.setattr(f"krepis.router_host.__main__.{module}", step)
    assert main([command, "--config", str(config)]) == 1
    assert ran == [command == "confirm"]
