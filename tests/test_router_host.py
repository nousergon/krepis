"""Router host config, unit, and the steps that a release and the unit run."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, NoReturn, cast

import pytest
import yaml

from krepis.router_host import serve as host
from krepis.router_host.__main__ import main
from krepis.router_host.settings import Deployment, Router


@pytest.mark.parametrize("program, reason", [
    ("import sys; sys.exit('Permission Denied')", "permission_denied"),
    ("import sys; sys.exit('P1001')", "cannot_reach_database"),
    ("import sys; sys.exit('password authentication failed')", "database_login_refused"),
    ("import sys; sys.exit('lock timeout')", "lock_timeout"),
    ("import sys; sys.exit('P3018')", "failed_migration"),
    ("import os, signal; os.kill(os.getpid(), signal.SIGKILL)", "out_of_memory"),
    ("import sys; print('permission denied' + '.' * 65536); sys.exit(1)", "unknown"),
])
def test_a_failed_step_names_its_cause(program, reason, capsys):
    with pytest.raises(host.Refused):
        host._run("step", [sys.executable, "-c", program], {})
    assert json.loads(capsys.readouterr().err)["reason"] == reason


def test_the_output_of_a_failed_step_never_reaches_the_log(tmp_path, capsys):
    script = tmp_path / "step.py"
    fragment = "invented-connection-fragment"
    script.write_text("import sys\nprint(sys.stdin.read())\nsys.exit('permission denied')\n")
    with pytest.raises(host.Refused) as error:
        host._run("step", [sys.executable, str(script)], {}, given=f"scheme://{fragment}/database")
    captured = capsys.readouterr()
    assert fragment not in captured.out + captured.err + str(error.value)
    assert json.loads(captured.err)["reason"] == "permission_denied"

UNITS = Path(__file__).with_name("fixtures") / "router_host_units"
REGISTRY = Path(__file__).with_name("router_tools") / "fixtures" / "registry.yaml"
MASTER_KEY = "sk-test-master-value"


@pytest.fixture(autouse=True)
def restore_input_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """The steps export their inputs; keep them out of other tests."""
    for name in ("LITELLM_PROVIDER_RPM_PATH", "LITELLM_PROXY_SETTINGS_PATH"):
        monkeypatch.setenv(name, "")  # recorded, so teardown removes what the test exports
        monkeypatch.delenv(name)


def document() -> dict[str, object]:
    return {
        "deploy": {"product": "example-router", "root": "/srv/example", "source": {"config": "router/config.yaml"},
                   "release": {"version": "1.2.3", "lock_sha256": "0" * 64}},
        "router": {
            "user": "router",
            "path": ["/usr/local/bin", "/usr/bin", "/bin"],
            "venv": "/srv/example/current/venv",
            "region": "example-region-1",
            "listen": {"host": "127.0.0.1", "port": 4000},
            "secrets": {"master_key": "/example/router/master-key"},
            "inputs": {"registry": "models.yaml", "provider_rpm": "provider-rpm.json",
                       "proxy_settings": "proxy-settings.json"},
            "environment": {"PRISMA_HEALTH_WATCHDOG_INTERVAL_SECONDS": "3600"},
        },
        "systemd": {
            "config_path": "/srv/example/current/config/config.yaml",
            "deploy_memory": {"high": "90M", "max": "95M"},
            "restart_metric": {
                "aws": "/usr/bin/aws",
                "namespace": "Example/Router",
                "name": "RouterRestart",
                "dimensions": {"Host": "example"},
            },
        },
    }


def _set(section: str, **values: object) -> dict[str, object]:
    doc = document()
    target = doc
    for part in section.split("."):
        target = cast("dict[str, object]", target[part])
    target.update(values)
    return doc


KEY_STORE = _set("router.secrets", database_url="/example/router/dsn")


def release(root: Path, doc: dict[str, object] | None = None) -> Path:
    """A release's folder: the config file and its inputs. Returns the config file."""
    folder = root / "config"
    folder.mkdir(parents=True)
    (folder / "models.yaml").write_bytes(REGISTRY.read_bytes())
    (folder / "provider-rpm.json").write_text("{}")
    (folder / "proxy-settings.json").write_text('{"request_timeout": 77}')
    config = folder / "config.yaml"
    config.write_text(yaml.safe_dump(doc or document()))
    return config


def test_render_writes_exactly_the_reviewed_units(tmp_path: Path) -> None:
    config = release(tmp_path)
    assert main(["deploy", "--config", str(config), "--render", str(tmp_path / "units")]) == 0
    assert {p.name: p.read_text() for p in (tmp_path / "units").iterdir()} == {
        p.name: p.read_text() for p in UNITS.iterdir()
    }


def test_a_restart_metric_without_dimensions_is_a_command_that_aws_takes(tmp_path: Path) -> None:
    """An empty --dimensions: refused at each restart, and nobody sees it, because a failed emit fails nothing."""
    config = release(tmp_path, _set("systemd.restart_metric", dimensions={}))
    assert main(["deploy", "--config", str(config), "--render", str(tmp_path / "units")]) == 0
    assert "--unit Count --region" in (tmp_path / "units" / "litellm-proxy.service").read_text()


@pytest.mark.parametrize("text", [
    yaml.safe_dump(_set("router", environment={"LITELLM_MASTER_KEY": "LEAKED"})),
    yaml.safe_dump(_set("router", environment={"leaked key LEAKED": "x"})),
    yaml.safe_dump(_set("router", LEAKED="x")),
    yaml.safe_dump(_set("router.secrets", database_url="postgresql://u:LEAKED@host/db")),
    "router: {secrets: {master_key: LEAKED: x",
    "router: !!int LEAKED",
    "router: !!timestamp LEAKED",
    yaml.safe_dump(_set("router", user="router\nExecStartPre=+/bin/true")),
    yaml.safe_dump(_set("router", user="")),
    yaml.safe_dump(_set("router", region="r\nUser=root")),
    yaml.safe_dump(_set("router.inputs", registry="/srv/example/current/config/models.yaml")),
    yaml.safe_dump(_set("router.inputs", registry="../other/models.yaml")),
    yaml.safe_dump(_set("systemd.restart_metric", name="A B %n")),
    yaml.safe_dump(_set("systemd.restart_metric", namespace="X\nUser=root")),
    yaml.safe_dump(_set("systemd.restart_metric", dimensions={"Host": "a b"})),
    yaml.safe_dump(_set("router", environment={"DISABLE_SCHEMA_UPDATE": "false"})),
    yaml.safe_dump(_set("router", environment={"USE_V2_MIGRATION_RESOLVER": "false"})),
    yaml.safe_dump(_set("router.secrets", database_url=None)),
    yaml.safe_dump(_set("systemd", restart_metric=None)),
    yaml.safe_dump(_set("router.listen", host=0)),
    yaml.safe_dump(_set("systemd", timeout_start_s=True)),
], ids=["shadowed-secret", "bad-key", "unknown-field", "literal-dsn", "broken-yaml", "wrong-int-tag",
        "wrong-timestamp-tag", "user-directive", "empty-user", "region-directive", "input-of-another-release",
        "input-outside-the-release", "metric-specifier", "namespace-directive", "dimension-space",
        "migrations-back-on-at-start", "migration-that-drops-tables", "blank-key-store", "blank-metric",
        "address-that-is-a-number", "time-that-is-not-a-number"])
def test_config_check_refuses_a_bad_value_and_never_prints_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], text: str,
) -> None:
    config = tmp_path / "router.yaml"
    config.write_text(text)
    with pytest.raises(SystemExit) as error:
        main(["config", "check", "--config", str(config)])
    assert error.value.code == 2
    assert "LEAKED" not in capsys.readouterr().err


@pytest.mark.parametrize("command", ["check", "deploy"])
def test_a_config_that_gives_a_setting_twice_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str,
) -> None:
    """The last one would win: here, a router without the key store it was given."""
    config = tmp_path / "config.yaml"
    text = yaml.safe_dump(document())
    at = "    master_key: "
    assert at in text
    config.write_text(text.replace(at, "    database_url: /LEAKED\n    database_url: null\n" + at))
    argv = ["config", "check"] if command == "check" else ["deploy", "--render", str(tmp_path / "units")]
    with pytest.raises(SystemExit) as stopped:
        main([*argv, "--config", str(config)])
    error = capsys.readouterr().err
    assert (stopped.value.code, "a repeated key" in error, "LEAKED" in error) == (2, True, False)


def test_a_refused_argument_is_not_repeated(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["LEAKED", "--config", "x"])
    assert "LEAKED" not in capsys.readouterr().err


@pytest.mark.parametrize("section, field", [("router", "user"), ("systemd", "deploy_memory")])
def test_a_missing_field_is_refused_by_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], section: str, field: str,
) -> None:
    doc = document()
    del cast("dict[str, object]", doc[section])[field]
    config = release(tmp_path, doc)
    with pytest.raises(SystemExit):
        main(["config", "check", "--config", str(config)])
    assert f"{section}.{field}: missing" in capsys.readouterr().err


class Exec(Exception):
    pass


Calls = list[tuple[str, list[str], dict[str, str]]]


def capture_exec(calls: Calls) -> Callable[[str, list[str], dict[str, str]], NoReturn]:
    def execve(path: str, argv: list[str], env: dict[str, str]) -> NoReturn:
        calls.append((path, argv, env))
        raise Exec

    return execve


def loaded(config: Path) -> tuple[Router, Path]:
    return Deployment.load(config).router, config.parent


def test_serve_starts_litellm_on_its_own_inputs_and_logs_no_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("RUNTIME_DIRECTORY", str(tmp_path))
    monkeypatch.setenv("OTHER", "x")
    calls: Calls = []
    with pytest.raises(Exec):
        host.serve(*loaded(release(tmp_path)), fetch=lambda _name: f"{MASTER_KEY}\n", execve=capture_exec(calls))
    [(path, argv, env)] = calls
    config = tmp_path / "litellm_config.yaml"
    assert argv == [path, "--config", str(config), "--port", "4000", "--host", "127.0.0.1"]
    generated = yaml.safe_load(config.read_text())
    assert generated["model_list"] and generated["litellm_settings"]["request_timeout"] == 77
    assert env["LITELLM_MASTER_KEY"] == MASTER_KEY
    assert env["EGRESS_PROXY_PLACEHOLDER"]  # generated egress rows name it as their key
    # No DATABASE_URL: an empty DSN crashes Prisma; unset runs keyless. Nothing of the caller's environment.
    assert set(env) == {"EGRESS_PROXY_PLACEHOLDER", "LITELLM_MASTER_KEY", "HOME", "PATH", "AWS_DEFAULT_REGION",
                        "PRISMA_HEALTH_WATCHDOG_INTERVAL_SECONDS", "DISABLE_SCHEMA_UPDATE",
                        "PRISMA_BINARY_CACHE_DIR", "PRISMA_NODEENV_CACHE_DIR", host.FOLDER}
    assert env[host.FOLDER] == str(config.parent / "config")
    err = capsys.readouterr().err
    assert MASTER_KEY not in err
    assert [json.loads(line)["step"] for line in err.splitlines()] == [
        "resolve_secret", "generate_config", "exec_litellm"]


def test_serve_refuses_an_empty_secret(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUNTIME_DIRECTORY", str(tmp_path))
    with pytest.raises(host.Refused, match="DATABASE_URL"):
        host.serve(*loaded(release(tmp_path, KEY_STORE)), execve=capture_exec([]),
                   fetch=lambda name: "\n" if name.endswith("dsn") else MASTER_KEY)


def _missing(folder: Path) -> None:
    (folder / "provider-rpm.json").unlink()


def _malformed(folder: Path) -> None:
    (folder / "proxy-settings.json").write_text('{"LEAKED": 1}')


def _repeated_groups(folder: Path) -> None:
    with (folder / "models.yaml").open("a") as registry:
        registry.write("model_groups: {low: [alpha]}\n")


def _repeated(name: str) -> Callable[[Path], None]:
    """The later value is good, so only the repetition is refused."""
    def damage(folder: Path) -> None:
        settings = json.loads((folder / name).read_text()) or {"openai": 1}
        key, value = next(iter(settings.items()))
        (folder / name).write_text(f"{{{json.dumps(key)}: 0, {json.dumps(settings)[1:]}")
        assert json.loads((folder / name).read_text())[key] == value

    return damage


def _registry(
    change: Callable[[dict[str, list[dict[str, object]]], dict[str, list[str]]], object],
) -> Callable[[Path], None]:
    def damage(folder: Path) -> None:
        path = folder / "models.yaml"
        doc = yaml.safe_load(path.read_text())
        change(doc, doc["model_groups"])
        path.write_text(yaml.safe_dump(doc))

    return damage


@pytest.mark.parametrize("damage", [
    _missing,
    _malformed,
    _registry(lambda doc, _: doc.pop("model_groups")),
    _registry(lambda _, groups: groups["low"].append("LEAKED")),
    _registry(lambda _, groups: groups.update(LEAKED=["unavailable-model"])),
    _registry(lambda doc, _: doc["models"].append({"name": "LEAKED"})),
    _registry(lambda doc, _: doc["models"].append({"id": None})),
    _registry(lambda doc, _: doc["models"].append(doc["models"][0])),
    _registry(lambda doc, _: doc["models"][0].update(route="openrouter", provider="openrouter")),
    _repeated_groups,
    _repeated("provider-rpm.json"),
    _repeated("proxy-settings.json"),
], ids=["missing-input", "bad-setting", "cut-off-registry", "unknown-member", "group-out-of-service", "row-without-id",
        "null-id", "repeated-id", "key-the-router-lacks", "groups-replaced-by-a-bad-merge",
        "limit-given-twice", "setting-given-twice"])
def test_a_release_that_would_serve_fewer_models_is_neither_valid_nor_qualified(
    tmp_path: Path, programs: Callable[..., Path], capfd: pytest.CaptureFixture[str], damage: Callable[[Path], None],
) -> None:
    programs(litellm=0, python=0)
    config = release(tmp_path)
    for step in ("qualify", "config check"):
        assert main([*step.split(), "--config", str(config)]) == 0, "only the damage is refused"
    damage(config.parent)
    for step in ("qualify", "config check"):
        assert main([*step.split(), "--config", str(config)]) == 1, step
    assert "LEAKED" not in capfd.readouterr().err


@pytest.fixture
def programs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Path]:
    """An environment whose programs record their call and exit as told."""
    calls = tmp_path / "calls"

    def install(**exits: int) -> Path:
        (tmp_path / "bin").mkdir(exist_ok=True)
        for name, code in exits.items():
            program = tmp_path / "bin" / name
            program.write_text(f'#!/bin/sh\necho "{name} $1 $PRISMA_BINARY_CACHE_DIR$DATABASE_URL'
                               f'$USE_V2_MIGRATION_RESOLVER" >> {calls}\n'
                               f"exit {code}\n")
            program.chmod(0o755)
        calls.write_text("")
        return calls

    monkeypatch.setattr(host, "VENV", tmp_path)
    return install


@pytest.mark.parametrize("damage, code", [
    (lambda _: None, 0),
    (_registry(lambda doc, _: doc["models"][0].update(rpm="LEAKED")), 1),
], ids=["good", "row-litellm-refuses"])
def test_the_real_litellm_must_accept_every_deployment(
    tmp_path: Path, programs: Callable[..., Path], capfd: pytest.CaptureFixture[str],
    damage: Callable[[Path], None], code: int,
) -> None:
    """The proxy starts without a deployment it refuses, and without every alias of it."""
    programs(litellm=0, python=0)
    (tmp_path / "bin" / "python").write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    config = release(tmp_path)
    damage(config.parent)
    assert main(["qualify", "--config", str(config)]) == code
    err = capfd.readouterr().err
    assert "LEAKED" not in err and '"step": "check_litellm_config"' in err


@pytest.mark.parametrize("failing", [None, "litellm", "python", "engine", "prisma"])
def test_a_release_qualifies_only_if_its_programs_run(
    tmp_path: Path, programs: Callable[..., Path], capfd: pytest.CaptureFixture[str], failing: str | None,
) -> None:
    programs(**{name: int(name == failing) for name in ("litellm", "python", "prisma")})
    if failing == "engine":
        (tmp_path / "bin" / "python").write_text(
            '#!/bin/sh\ncase "$*" in *prisma.engine*) echo LEAKED; echo LEAKED >&2; exit 1;; esac\n')
    assert main(["qualify", "--config", str(release(tmp_path, KEY_STORE))]) == int(failing is not None)
    assert "LEAKED" not in "".join(capfd.readouterr())


@pytest.mark.parametrize("exit_code", [0, 1])
def test_prepare_generates_the_client_inside_the_environment_and_reports_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, programs: Callable[..., Path], exit_code: int,
) -> None:
    calls = programs(prisma=exit_code)
    for name in ("prisma", "litellm"):
        (tmp_path / "lib" / name).mkdir(parents=True)
        (tmp_path / "lib" / name / "__init__.py").touch()
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.syspath_prepend(tmp_path / "lib")
    assert main(["prepare"]) == exit_code
    assert calls.read_text() == f"prisma generate {tmp_path / 'prisma' / 'binaries'}\n"
    # Compiled here: the router's user can't, and would do it again in memory at each start.
    assert len(list((tmp_path / "lib" / "prisma" / "__pycache__").glob("*.pyc"))) == int(exit_code == 0)


@pytest.mark.parametrize("exit_code", [0, 1])
def test_only_migrate_changes_the_key_store_and_it_reports_a_failure(
    tmp_path: Path, programs: Callable[..., Path], capfd: pytest.CaptureFixture[str], exit_code: int,
) -> None:
    calls = programs(litellm=exit_code)
    router, _ = loaded(release(tmp_path, KEY_STORE))
    if exit_code:
        with pytest.raises(host.Refused):
            host.migrate(router, fetch=lambda _name: "dsn-value")
    else:
        host.migrate(router, fetch=lambda _name: "dsn-value")
    # true: litellm's other resolver drops the tables that other products keep in the same schema.
    assert calls.read_text() == f"litellm --skip_server_startup {tmp_path / 'prisma' / 'binaries'}dsn-valuetrue\n"
    assert "dsn-value" not in capfd.readouterr().err


def test_a_router_without_a_key_store_has_nothing_to_migrate(tmp_path: Path, programs: Callable[..., Path]) -> None:
    calls = programs(litellm=0)
    assert main(["migrate", "--config", str(release(tmp_path))]) == 0
    assert calls.read_text() == ""


def _settings(port: int) -> Router:
    return Deployment.model_validate(_set("router", listen={"host": "127.0.0.1", "port": port})).router


def test_the_proxy_is_ready_only_once_it_listens_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    class Waits(Exception):
        pass

    def waits(_seconds: float) -> None:
        raise Waits

    with socket.create_server(("127.0.0.1", 0)) as server, socket.create_connection(server.getsockname()) as client:
        port, client_port = server.getsockname()[1], client.getsockname()[1]
        monkeypatch.setenv("MAINPID", str(os.getpid()))
        host.ready(_settings(port), sleep=waits)
        with pytest.raises(Waits):
            host.ready(_settings(client_port), sleep=waits)  # it uses the port but does not listen on it


#: Stands in for litellm: waits, listens, and answers the one request that the report makes.
PROXY = """
import http.server, os, sys, time
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        right = self.headers["Authorization"] == "Bearer " + os.environ["KEY"] and self.path == "/v1/models"
        answer = os.environ["ANSWER"]
        if answer == "hang up":
            return
        self.send_response(int(os.environ["STATUS"]) if right else 401)
        self.end_headers()
        self.wfile.write(answer.encode())
time.sleep(float(sys.argv[1]))
http.server.HTTPServer(("127.0.0.1", int(sys.argv[2])), Handler).serve_forever()
"""
MODELS = '{"data": [{"id": "m"}]}'


@pytest.fixture
def running(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., tuple[int, Path]]]:
    """A router's process id, and the config of the current release."""
    with socket.create_server(("127.0.0.1", 0)) as server:
        port = cast(int, server.getsockname()[1])
    # What would send the request, or another credential, elsewhere if the report read it.
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("NETRC", str(tmp_path / "netrc"))
    (tmp_path / "netrc").write_text("machine 127.0.0.1 login a password b\n")
    started: list[subprocess.Popen[bytes]] = []

    def start(*, delay: float = 0, started_from: str = "old", key: str = MASTER_KEY, stored: str = MASTER_KEY,
              status: int = 200, answer: str = MODELS, listens: bool = True) -> tuple[int, Path]:
        env = {"KEY": key, "STATUS": str(status), "ANSWER": answer,
               **({host.FOLDER: f"/srv/example/releases/{started_from}/config"} if started_from else {})}
        proxy = subprocess.Popen([sys.executable, "-c", PROXY, str(delay), str(port)], env=env, stderr=subprocess.DEVNULL)
        started.append(proxy)
        monkeypatch.setattr(host, "ssm_secret", lambda _name, region: stored)
        while listens and not host._listens(proxy.pid, port):
            time.sleep(0.05)
        return proxy.pid, release(tmp_path, _set("router", listen={"host": "0.0.0.0", "port": port}))

    yield start
    for proxy in started:
        proxy.kill()
        proxy.wait()


def test_the_report_names_the_release_the_process_runs_not_the_current_one(
    running: Callable[..., tuple[int, Path]], capsys: pytest.CaptureFixture[str],
) -> None:
    """A deploy recorded as live while the router still serves the release before it."""
    pid, config = running(started_from="old")
    assert main(["report", "--config", str(config)]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out) == {"pid": pid, "release": "/srv/example/releases/old/config/config.yaml"}
    assert MASTER_KEY not in out + err


@pytest.mark.parametrize("router, reason", [
    ({"delay": 60, "listens": False}, "0 known processes"),
    ({"stored": "sk-LEAKED"}, "HTTP 401"),
    ({"stored": ""}, "HTTP 401"),
    ({"status": 500}, "HTTP 500"),
    ({"status": 302}, "HTTP 302"),
    ({"answer": "hang up"}, "ConnectionError"),
    ({"answer": "LEAKED"}, "JSONDecodeError"),
    ({"answer": '{"data": []}'}, "no model"),
    ({"stored": "sk-LEAKED\nX: y"}, "InvalidHeader"),
    ({"started_from": ""}, "not started by serve"),
], ids=["dead-port", "wrong-key", "empty-key", "broken-key-store", "redirect", "no-answer", "not-json", "no-models",
        "key-that-breaks-the-header", "another-program-on-the-port"])
def test_a_router_that_could_not_be_asked_is_never_reported(
    running: Callable[..., tuple[int, Path]], capsys: pytest.CaptureFixture[str], router: dict[str, Any], reason: str,
) -> None:
    _, config = running(**router)
    assert main(["report", "--config", str(config)]) == 1
    out, err = capsys.readouterr()
    assert out == "" and reason in err.splitlines()[-1]
    assert "LEAKED" not in err and MASTER_KEY not in err


def test_a_slow_start_is_reported_once_it_serves(running: Callable[..., tuple[int, Path]]) -> None:
    """The deployer looks again within its window; a first look that says yes too early would pass a dead release."""
    pid, config = running(delay=2, listens=False)
    port = Deployment.load(config).router.listen.port
    assert main(["report", "--config", str(config)]) == 1
    while not host._listens(pid, port):
        time.sleep(0.05)
    assert main(["report", "--config", str(config)]) == 0


@pytest.mark.parametrize("step", ["serve", "ready", "qualify", "migrate", "report"])
def test_a_step_that_crashes_fails_and_logs_no_exception_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], step: str,
) -> None:
    def crashes(*_args: object) -> None:
        raise OSError(28, "LEAKED")

    monkeypatch.setattr(f"krepis.router_host.__main__.{step}", crashes)
    assert main([step, "--config", str(release(tmp_path))]) == 1
    [line] = capsys.readouterr().err.splitlines()
    assert "LEAKED" not in line
    assert json.loads(line)["outcome"] == "failed" and "OSError" in json.loads(line)["reason"]
