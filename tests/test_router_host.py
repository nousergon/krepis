"""Router host config, unit, and the steps that a release and the unit run."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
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
PROVIDER = "provider.example.invalid"  # of the registry's model alpha
PROVIDER_KEY = "sk-test-provider-value"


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


def _upstreams(upstreams: dict[str, dict[str, object]]) -> dict[str, object]:
    return _set("router", scan_requests=True, upstreams=upstreams)


UPSTREAM = _upstreams({PROVIDER: {"address": "https://example.com/v1", "key": "/example/provider"}})


def _limited(**budget: object) -> dict[str, object]:
    return _upstreams({PROVIDER: {"address": "https://example.com/v1", "key": "/example/provider",
                                  "budget": {"usd": 10, "per": "1d", **budget}}})


KEY_STORE = _set("router.secrets", database_url="/example/router/dsn")
LOCAL_DSN = "postgresql://example@localhost/example?host=/run/example-db"
LOCAL_DATABASE = {"dsn": LOCAL_DSN, "unit": "example-db.service"}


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
    yaml.safe_dump(_set("router", local_database={**LOCAL_DATABASE, "dsn": LOCAL_DSN.replace("@", ":LEAKED@")})),
    yaml.safe_dump(_set("systemd", restart_metric=None)),
    yaml.safe_dump(_set("router.listen", host=0)),
    yaml.safe_dump(_set("systemd", timeout_start_s=True)),
    yaml.safe_dump(_set("router", scan_requests="off")),
    yaml.safe_dump(_set("router", environment={host.upstream_key_name(PROVIDER): "LEAKED"})),
    yaml.safe_dump(_upstreams({PROVIDER: {"address": "http://LEAKED.example.com", "key": "/x"}})),
    yaml.safe_dump(_upstreams({PROVIDER: {"address": "https://a:LEAKED@example.com", "key": "/x"}})),
    yaml.safe_dump(_upstreams({PROVIDER: {"address": "https://example.com/v1", "key": "sk-LEAKED"}})),
    yaml.safe_dump(_upstreams({"LEAKED_HOST": {"address": "https://example.com/v1", "key": "/x"}})),
    yaml.safe_dump(_limited(usd=0)),
    yaml.safe_dump(_limited(per="LEAKED")),
], ids=["shadowed-secret", "bad-key", "unknown-field", "literal-dsn", "broken-yaml", "wrong-int-tag",
        "wrong-timestamp-tag", "user-directive", "empty-user", "region-directive", "input-of-another-release",
        "input-outside-the-release", "metric-specifier", "namespace-directive", "dimension-space",
        "migrations-back-on-at-start", "migration-that-drops-tables", "blank-key-store", "password-for-a-local-database",
        "blank-metric",
        "address-that-is-a-number", "time-that-is-not-a-number", "scan-switch-that-is-text", "shadowed-provider-key",
        "key-sent-in-the-clear", "key-in-the-address", "literal-provider-key", "upstream-that-is-not-a-host",
        "budget-that-litellm-takes-for-no-limit", "period-that-litellm-cannot-read"])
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
                        "PRISMA_BINARY_CACHE_DIR", "PRISMA_NODEENV_CACHE_DIR", host.FOLDER, "INVOCATION_ID"}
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


def test_an_upstream_moves_its_own_models_past_the_proxy_and_changes_no_other(tmp_path: Path) -> None:
    router, folder = loaded(release(tmp_path, _set("router", scan_requests=True)))
    before = yaml.safe_load(host.proxy_config(router, folder))
    after = yaml.safe_load(host.proxy_config(Deployment.model_validate(UPSTREAM).router, folder))
    old, new = ({row["model_name"]: row["litellm_params"] for row in config.pop("model_list")} for config in (before, after))
    assert before == after and old.keys() == new.keys() and any(old[name] == new[name] for name in old)
    for name, params in new.items():
        if old[name].get("extra_headers") == {"X-Upstream-Host": PROVIDER}:
            assert params == {key: value for key, value in old[name].items() if key != "extra_headers"} | {
                "api_base": "https://example.com/v1", "api_key": f"os.environ/{host.upstream_key_name(PROVIDER)}"}
        else:
            assert params == old[name]


@pytest.mark.parametrize("model, wire, path, header, value", [
    ("m", "openai", "/base/chat/completions", "authorization", f"Bearer {PROVIDER_KEY}"),
    ("responses/m", "openai", "/base/responses", "authorization", f"Bearer {PROVIDER_KEY}"),
    ("m", "anthropic", "/base/v1/messages", "x-api-key", PROVIDER_KEY),
], ids=["openai", "responses", "anthropic"])
def test_the_real_litellm_gives_each_kind_of_provider_its_key_and_no_header_of_the_proxy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str, wire: str, path: str, header: str, value: str,
) -> None:
    import litellm

    received: list[tuple[str, dict[str, str]]] = []

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            received.append((self.path, {name.lower(): text for name, text in self.headers.items()}))
            self.send_error(400)  # a refusal is enough: only the request matters

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - the base class names it
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        address = f"http://127.0.0.1:{server.server_port}/base"
        config = release(tmp_path, _upstreams({PROVIDER: {"address": address, "key": "/x"}}))
        _registry(lambda doc, _: doc["models"][0].update(model=model, endpoints={wire: "http://127.0.0.1:9"}))(config.parent)
        generated = yaml.safe_load(host.proxy_config(*loaded(config)))
        monkeypatch.setenv(host.upstream_key_name(PROVIDER), PROVIDER_KEY)
        monkeypatch.setenv(host.model_registry.EGRESS_PLACEHOLDER_ENV, "x")
        with pytest.raises(litellm.exceptions.BadRequestError):
            litellm.Router(generated["model_list"]).completion("alpha", [{"role": "user", "content": "x"}])
        server.shutdown()
    [(sent_to, headers)] = received
    assert (sent_to, headers.get(header)) == (path, value)
    assert "x-upstream-host" not in headers and sum(PROVIDER_KEY in text for text in headers.values()) == 1


def _key(answer: object) -> Callable[[str], str]:
    """A secret store that gives *answer* for the provider's key."""
    def fetch(name: str) -> str:
        if name == "/example/provider" and isinstance(answer, Exception):
            raise answer
        return str(answer) if name == "/example/provider" else MASTER_KEY

    return fetch


@pytest.mark.parametrize("answer", [f"{PROVIDER_KEY}\n", " \n", KeyError("LEAKED")], ids=["key", "empty", "missing"])
def test_a_provider_without_a_key_loses_its_own_models_only_and_the_log_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], answer: object,
) -> None:
    monkeypatch.setenv("RUNTIME_DIRECTORY", str(tmp_path))
    calls: Calls = []
    with pytest.raises(Exec):
        host.serve(*loaded(release(tmp_path, UPSTREAM)), fetch=_key(answer), execve=capture_exec(calls))
    text, err = (tmp_path / "litellm_config.yaml").read_text(), capsys.readouterr().err
    has_key = PROVIDER_KEY in str(answer)
    assert calls[0][2].get(host.upstream_key_name(PROVIDER)) == (PROVIDER_KEY if has_key else None)
    config = yaml.safe_load(text)
    names = {row["model_name"] for row in config["model_list"]}
    settings = config["router_settings"]
    assert ("alpha" in names) == has_key and "beta" in names
    assert settings["model_group_alias"]["low"] == ("low-alpha" if has_key else "low-beta")
    assert {name for chain in settings["fallbacks"] for members in chain.values() for name in members} <= names
    assert PROVIDER_KEY not in text + err and "LEAKED" not in err
    [line] = [json.loads(line) for line in err.splitlines() if "resolve_upstream_key" in line]
    assert (line["target"], line["outcome"]) == (PROVIDER, "ok" if has_key else "not_served")


@pytest.mark.parametrize("answer, code", [(PROVIDER_KEY, 0), ("", 1), (KeyError("LEAKED"), 1)], ids=["key", "empty", "missing"])
def test_a_release_whose_provider_has_no_key_is_never_activated(
    tmp_path: Path, programs: Callable[..., Path], monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str], answer: object, code: int,
) -> None:
    programs(litellm=0, python=0)
    monkeypatch.setattr(host, "ssm_secret", lambda name, region: _key(answer)(name))
    assert main(["qualify", "--config", str(release(tmp_path, UPSTREAM))]) == code
    err = capfd.readouterr().err
    assert "LEAKED" not in err and PROVIDER_KEY not in err
    assert (f"no key for {PROVIDER}" in err) == bool(code)


def test_an_upstream_that_no_model_uses_is_refused(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    """A misspelled host would leave its models on the proxy, and nobody would see it."""
    doc = _upstreams({"provider.example.com": {"address": "https://example.com/v1", "key": "/x"}})
    assert main(["config", "check", "--config", str(release(tmp_path, doc))]) == 1
    assert "no egress_proxy row names" in capfd.readouterr().err


def test_a_provider_is_never_called_with_a_request_that_was_not_scanned(
    tmp_path: Path, capfd: pytest.CaptureFixture[str],
) -> None:
    doc = _set("router", upstreams={PROVIDER: {"address": "https://example.com/v1", "key": "/x"}})
    with pytest.raises(SystemExit):
        main(["config", "check", "--config", str(release(tmp_path, doc))])
    assert "router: upstreams_need_scan_requests" in capfd.readouterr().err


def _speaks_anthropic(doc: Any, _: Path) -> None:
    doc["models"][0]["endpoints"] = {"anthropic": "http://127.0.0.1:9"}


def test_one_budget_holds_for_all_models_of_a_host(tmp_path: Path) -> None:
    config = release(tmp_path, _limited())
    _registry(_speaks_anthropic)(config.parent)
    generated = yaml.safe_load(host.proxy_config(*loaded(config)))
    assert generated["router_settings"]["provider_budget_config"] == {"anthropic": {"budget_limit": 10, "time_period": "1d"}}
    assert generated["litellm_settings"]["global_disable_no_log_param"] is True
    for row in generated["model_list"]:
        by_id = row.get("model_info", {}).get("id")
        assert by_id == (row["model_name"] if row["litellm_params"]["model"].startswith("anthropic/") else None)


def _shares_its_wire(doc: Any, folder: Path) -> None:
    _speaks_anthropic(doc, folder)
    doc["models"][1]["endpoints"] = doc["models"][0]["endpoints"]


def _has_no_price(doc: Any, folder: Path) -> None:
    _speaks_anthropic(doc, folder)
    del doc["models"][0]["cost_per_1m_output"]


@pytest.mark.parametrize("broken, reason", [
    (_shares_its_wire, "another host speaks the same one"), (_has_no_price, "no input or output price"),
], ids=["cost-of-another-host-counts-too", "cost-that-is-never-counted"])
def test_a_budget_that_litellm_would_count_wrong_is_refused(
    tmp_path: Path, capfd: pytest.CaptureFixture[str], broken: Callable[[Any, Path], None], reason: str,
) -> None:
    config = release(tmp_path, _limited())
    _registry(broken)(config.parent)
    assert main(["config", "check", "--config", str(config)]) == 1
    assert reason in capfd.readouterr().err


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
    # The suite's litellm has no proxy: router_scan_smoke.py loads the config with the one that is released.
    (tmp_path / "bin" / "python").write_text(
        f'#!/bin/sh\ncase "$3" in *ProxyConfig*) exit 0;; esac\nexec {sys.executable} "$@"\n')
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


def test_the_scan_switch_adds_the_scan_and_nothing_else_and_a_broken_scanner_is_never_activated(
    tmp_path: Path, programs: Callable[..., Path],
) -> None:
    off, on = release(tmp_path / "off"), release(tmp_path / "on", _set("router", scan_requests=True))
    generated = [yaml.safe_load(host.proxy_config(loaded(config)[0], off.parent)) for config in (off, on)]
    assert generated[1]["litellm_settings"].pop("callbacks") == ["krepis.router_host.request_scan.scan"]
    assert generated[0] == generated[1]
    programs(litellm=0, python=0)
    (tmp_path / "bin" / "python").write_text('#!/bin/sh\ncase "$*" in *request_scan*) exit 1;; esac\n')
    assert [main(["qualify", "--config", str(config)]) for config in (off, on)] == [0, 1]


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


def test_a_local_database_is_checked_migrated_and_served_without_a_secret(
    tmp_path: Path, programs: Callable[..., Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Left out of one of these steps, the router would run without its keys, or on a store that was never migrated."""
    def fetch(name: str) -> str:
        assert name == "/example/router/master-key"
        return MASTER_KEY

    monkeypatch.setenv("RUNTIME_DIRECTORY", str(tmp_path))
    calls = programs(litellm=0, python=0, prisma=0)
    router, folder = loaded(release(tmp_path, _set("router", local_database=LOCAL_DATABASE)))
    host.qualify(router, folder, fetch=fetch)
    assert "prisma --version" in calls.read_text()
    host.migrate(router, fetch=fetch)
    assert f"{LOCAL_DSN}true\n" in calls.read_text()
    served: Calls = []
    with pytest.raises(Exec):
        host.serve(router, folder, fetch=fetch, execve=capture_exec(served))
    assert served[0][2]["DATABASE_URL"] == LOCAL_DSN


def test_the_router_starts_after_its_local_database(tmp_path: Path) -> None:
    """After a reboot nothing else starts that server, and without it the router has no keys."""
    config = release(tmp_path, _set("router", local_database=LOCAL_DATABASE))
    assert main(["deploy", "--config", str(config), "--render", str(tmp_path / "units")]) == 0
    unit = (tmp_path / "units" / "litellm-proxy.service").read_text().splitlines()
    assert {f"{name}=network-online.target example-db.service" for name in ("After", "Wants")} < set(unit)


def test_a_router_with_two_key_stores_is_refused(tmp_path: Path) -> None:
    """Which of the two holds the keys would not be known."""
    doc = _set("router.secrets", database_url="/example/router/dsn")
    cast("dict[str, object]", doc["router"])["local_database"] = LOCAL_DATABASE
    with pytest.raises(SystemExit):
        _ = main(["config", "check", "--config", str(release(tmp_path, doc))])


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
              status: int = 200, answer: str = MODELS, listens: bool = True,
              upstream_key: str | None = None) -> tuple[int, Path]:
        env = {"KEY": key, "STATUS": str(status), "ANSWER": answer,
               **({host.upstream_key_name(PROVIDER): PROVIDER_KEY} if upstream_key == "held" else {}),
               **({host.FOLDER: f"/srv/example/releases/{started_from}/config"} if started_from else {})}
        proxy = subprocess.Popen([sys.executable, "-c", PROXY, str(delay), str(port)], env=env, stderr=subprocess.DEVNULL)
        started.append(proxy)
        monkeypatch.setattr(host, "ssm_secret", lambda _name, region: stored)
        while listens and not host._listens(proxy.pid, port):
            time.sleep(0.05)
        upstreams = {PROVIDER: {"address": "https://example.com/v1", "key": "/x"}} if upstream_key else {}
        return proxy.pid, release(tmp_path, _set("router", listen={"host": "0.0.0.0", "port": port}, scan_requests=True, upstreams=upstreams))

    yield start
    for proxy in started:
        proxy.kill()
        proxy.wait()


def test_the_report_names_the_release_the_process_runs_not_the_current_one(
    running: Callable[..., tuple[int, Path]], capsys: pytest.CaptureFixture[str],
) -> None:
    """A deploy recorded as live while the router still serves the release before it."""
    pid, config = running(started_from="old", upstream_key="held")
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
    ({"upstream_key": "missing"}, f"without the models of {PROVIDER}"),
], ids=["dead-port", "wrong-key", "empty-key", "broken-key-store", "redirect", "no-answer", "not-json", "no-models",
        "key-that-breaks-the-header", "another-program-on-the-port", "provider-without-its-key"])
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


@pytest.mark.parametrize("block", ["metadata", "litellm_metadata"])
@pytest.mark.parametrize(("outcome", "failed"), [
    ("clean", False), ("redacted", False), ("blocked", False), ("scan_error", True), ("exception", True)])
def test_the_time_of_every_scan_is_on_the_call(
    monkeypatch: pytest.MonkeyPatch, block: str, outcome: str, failed: bool,
) -> None:
    from krepis.router_host import request_scan
    from krepis.session_dlp import DLP_BLOCKED, DLP_OK, DLP_SCAN_ERROR, DLPVerdict

    text = "request text that must not be recorded"
    now = iter([10.0, 10.1234])

    def redact(data: dict[str, object], block: str | None) -> DLPVerdict:
        if outcome == "exception":
            raise RuntimeError(text)
        if outcome == "blocked":
            return DLPVerdict(DLP_BLOCKED, text, 0.0, 1.0)
        if outcome == "scan_error":
            return DLPVerdict(DLP_SCAN_ERROR, text, 0.0, 1.0)
        if outcome == "redacted":
            return DLPVerdict(DLP_OK, "", 0.0, 1.0, ("rule",))
        return DLPVerdict(DLP_OK, "", 0.0, 1.0)

    monkeypatch.setattr(request_scan, "_redact", redact)
    monkeypatch.setattr(request_scan, "time", SimpleNamespace(monotonic=lambda: next(now)))
    monkeypatch.setattr(request_scan, "TOLD", SimpleNamespace(found=lambda *_args: None))
    data: dict[str, object] = {
        block: {"user_api_key_hash": "hash", "spend_logs_metadata": {
            "callsite_id": "site", "scan_seconds": 99, "scan_failed": not failed}},
        "messages": [{"role": "user", "content": text}],
    }
    key = SimpleNamespace(request_route="/v1/messages" if block == "litellm_metadata" else "/chat/completions",
                          key_alias="probe")
    refused = outcome in {"blocked", "scan_error", "exception"}
    try:
        result = asyncio.run(request_scan.scan.async_pre_call_hook(key, None, data, "acompletion"))
    except request_scan.Refusal as error:
        assert refused and error.status_code == (400 if outcome == "blocked" else 503)
        result = data
    else:
        assert not refused and result is data
    own = data[block]
    assert isinstance(own, dict)
    logs = own["spend_logs_metadata"]
    assert logs == {"callsite_id": "site", "scan_seconds": 0.123, "scan_failed": failed}
    assert text not in json.dumps(logs)
    if refused:
        metadata = data["metadata"]
        assert isinstance(metadata, dict)
        assert metadata["spend_logs_metadata"] is logs
    elif block == "litellm_metadata":
        assert "metadata" not in data


@pytest.mark.parametrize(("route", "call_type"), [
    ("/backend-api/codex/responses", "pass_through_endpoint"),
    ("/v1/messages", "anthropic_messages"), ("/v1/responses", "aresponses"), ("/responses", "aresponses")])
def test_a_callers_key_hash_does_not_put_scan_times_in_the_provider_request(
    monkeypatch: pytest.MonkeyPatch, route: str, call_type: str,
) -> None:
    from krepis.router_host import request_scan
    from krepis.session_dlp import DLP_OK, DLPVerdict

    monkeypatch.setattr(request_scan, "_redact", lambda *_: DLPVerdict(DLP_OK, "", 0.0, 1.0))
    key = SimpleNamespace(request_route=route, key_alias="probe")
    data: dict[str, object] = {"metadata": {"user_api_key_hash": "caller"}}
    if call_type != "pass_through_endpoint":
        data["litellm_metadata"] = {"user_api_key_hash": "hash", "spend_logs_metadata": "bad"}
    asyncio.run(request_scan.scan.async_pre_call_hook(key, None, data, call_type))
    assert data["metadata"] == {"user_api_key_hash": "caller"}
    if call_type == "pass_through_endpoint":
        assert "litellm_metadata" not in data
    else:
        own = data["litellm_metadata"]
        assert isinstance(own, dict)
        logs = own["spend_logs_metadata"]
        assert logs["scan_seconds"] >= 0 and logs["scan_failed"] is False
