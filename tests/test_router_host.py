"""Router host config, unit rendering, serve and reconcile."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Callable, NoReturn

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
        monkeypatch.delenv(name, raising=False)


def document(root: Path = Path("/srv/example")) -> dict[str, object]:
    checkout = root / "registry-checkout"
    return {
        "deploy": {"release": {"version": "1.2.3", "lock_sha256": "0" * 64}},
        "router": {
            "user": "router",
            "path": ["/usr/local/bin", "/usr/bin", "/bin"],
            "venv": "/srv/example/venv",
            "litellm_bin": str(root / "bin" / "litellm"),
            "config_dir": str(root / "litellm"),
            "region": "example-region-1",
            "listen": {"host": "127.0.0.1", "port": 4000},
            "secrets": {"master_key": "/example/router/master-key"},
            "inputs": {
                "checkout": str(checkout),
                "registry": "registry/models.yaml",
                "provider_rpm": str(checkout / "settings" / "provider-rpm.json"),
                "proxy_settings": str(checkout / "settings" / "proxy-settings.json"),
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


def test_config_check_rejects_a_static_env_that_shadows_a_resolved_secret(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    doc = document()
    router_doc = doc["router"]
    assert isinstance(router_doc, dict)
    router_doc["environment"] = {"LITELLM_MASTER_KEY": "literal"}
    config = tmp_path / "router.yaml"
    config.write_text(yaml.safe_dump(doc))
    with pytest.raises(SystemExit) as error:
        main(["config", "check", "--config", str(config)])
    assert error.value.code == 2
    assert "LITELLM_MASTER_KEY" in capsys.readouterr().err


class Exec(Exception):
    pass


def capture_exec(calls: list[tuple[str, list[str], dict[str, str]]]) -> Callable[[str, list[str], dict[str, str]], NoReturn]:
    def execve(path: str, argv: list[str], env: dict[str, str]) -> NoReturn:
        calls.append((path, argv, env))
        raise Exec

    return execve


def stub_generation(monkeypatch: pytest.MonkeyPatch, root: Path, *, ok: bool) -> None:
    monkeypatch.setattr(host, "refresh_checkout", lambda _router: True)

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
        host.serve(deployment.router, fetch=lambda _name: MASTER_KEY, execve=capture_exec(calls))
    [(path, argv, env)] = calls
    config = str(tmp_path / "litellm" / reconcile_litellm_config.CONFIG_FILENAME)
    assert argv == [path, "--config", config, "--port", "4000", "--host", "127.0.0.1"]
    assert env["LITELLM_MASTER_KEY"] == MASTER_KEY
    assert "DATABASE_URL" not in env  # an empty DSN crashes Prisma; unset runs keyless
    assert set(env) == {"LITELLM_MASTER_KEY", "HOME", "PATH", "AWS_DEFAULT_REGION",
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
    with pytest.raises(host.Refused, match="DATABASE_URL"):
        host.serve(deployment.router, fetch=fetch, execve=capture_exec([]))


def test_serve_degrades_only_to_the_last_stamped_config_when_generation_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_generation(monkeypatch, tmp_path, ok=False)
    deployment = router(tmp_path)
    with pytest.raises(host.Refused, match="no generated config"):
        host.serve(deployment.router, fetch=lambda _name: MASTER_KEY, execve=capture_exec([]))
    last = tmp_path / "litellm" / reconcile_litellm_config.CONFIG_FILENAME
    last.parent.mkdir(parents=True)
    last.write_text("general_settings: {}\n")
    calls: list[tuple[str, list[str], dict[str, str]]] = []
    with pytest.raises(Exec):
        host.serve(deployment.router, fetch=lambda _name: MASTER_KEY, execve=capture_exec(calls))
    assert calls[0][1][2] == str(last)


def test_prisma_generate_runs_only_for_an_ungenerated_client(tmp_path: Path) -> None:
    python = tmp_path / "python3"
    python.write_text("")
    python.chmod(0o755)
    litellm = tmp_path / "litellm"
    litellm.write_text(f"#!{python}\n")
    schema = tmp_path / "schema.prisma"
    schema.write_text("")
    deployment = router(tmp_path)
    deployment = deployment.model_copy(
        update={"router": deployment.router.model_copy(update={"litellm_bin": str(litellm)})}
    )
    ran: list[list[str]] = []
    generated = [False]

    def run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        if cmd[1:3] == ["-m", "prisma"]:
            generated[0] = True
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if "find_spec" in cmd[-1]:
            return subprocess.CompletedProcess(cmd, 0, f"{schema}\n", "")
        if generated[0]:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 1, "", "RuntimeError: The Client hasn't been generated yet")

    host.ensure_prisma_client(deployment.router, run)
    assert [str(python), "-m", "prisma", "generate", "--schema", str(schema)] in ran
    ran.clear()
    host.ensure_prisma_client(deployment.router, run)
    assert len(ran) == 1  # a generated client costs one import probe


def test_reconcile_does_not_run_on_a_checkout_off_its_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    deployment = router(tmp_path)
    checkout = deployment.router.inputs.checkout
    subprocess.run(["git", "init", "-q", "-b", "stale-branch", checkout], check=True)
    monkeypatch.setattr(reconcile_litellm_config, "main", pytest.fail)
    assert host.reconcile(deployment.router) == 2
    outcomes = [json.loads(line)["outcome"] for line in capsys.readouterr().err.splitlines()]
    assert outcomes == ["wrong_branch", "could_not_run"]


def test_reconcile_fast_forwards_the_registry_before_checking_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    deployment = router(tmp_path)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"]
    origin = tmp_path / "origin"
    subprocess.run([*git, "init", "-q", "-b", "main", str(origin)], check=True)
    subprocess.run([*git, "-C", str(origin), "commit", "-q", "--allow-empty", "-m", "one"], check=True)
    checkout = deployment.router.inputs.checkout
    subprocess.run(["git", "clone", "-q", str(origin), checkout], check=True)
    subprocess.run([*git, "-C", str(origin), "commit", "-q", "--allow-empty", "-m", "merged"], check=True)
    seen: list[str] = []

    def checked(argv: list[str]) -> int:
        head = ["git", "-C", checkout, "log", "-1", "--format=%s"]
        seen.append(subprocess.run(head, check=True, capture_output=True, text=True).stdout.strip())
        return 0

    monkeypatch.setattr(reconcile_litellm_config, "main", checked)
    assert host.reconcile(deployment.router) == 0
    assert seen == ["merged"]
    outcomes = [json.loads(line)["outcome"] for line in capsys.readouterr().err.splitlines()]
    assert outcomes == ["ok", "fresh_or_fixed"]
