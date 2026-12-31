"""Deployment checks for the public agent-slot CLI and metrics contract."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

# The deployment file's deploy section is nousergon_lib.host_deploy's (agent-slot-host extra).
pytest.importorskip("nousergon_lib.host_deploy")

from krepis.agent_slot import context, image, live, slot
from krepis.agent_slot.__main__ import main
from krepis.agent_slot.deployment import Deployment
from krepis.agent_slot.metrics import HEALTH_COLUMNS, write_health_record
from krepis.agent_slot.render import render
from krepis.agent_slot.settings import LeadSettings, LiveSettings, Runtime, Settings
from tests import test_agent_slot

candidate = test_agent_slot.candidate
deployment = test_agent_slot.deployment
settings = test_agent_slot.settings

UNITS = Path(__file__).with_name("fixtures") / "agent_slot_units"


@pytest.mark.parametrize(("keys", "value", "message"), [
    (("deploy", "root"), "/srv/ex ample", "deploy.root"),
    (("deploy", "home"), "/srv/50%h", "deploy.home"),
    (("deploy", "product"), "a b", "deploy.product"),
    (("live", "assistant", "health_publish", "label"), 'Gen 100%q "x"', "health_publish.label"),
])
def test_config_check_refuses_a_unit_value_with_a_space_percent_or_quote(
    tmp_path: Path, settings: Settings, deployment: LiveSettings, capsys: pytest.CaptureFixture[str],
    keys: tuple[str, ...], value: str, message: str,
) -> None:
    document = test_agent_slot.config_document(settings, deployment)
    section = document
    for key in keys[:-1]:
        section = section[key]
    section[keys[-1]] = value
    config = tmp_path / "agent.yaml"
    config.write_text(yaml.safe_dump(document))
    with pytest.raises(SystemExit) as error:
        main(["config", "check", "--config", str(config)])
    assert error.value.code == 2
    err = capsys.readouterr().err
    assert message in err
    assert value not in err


def test_render_keeps_the_committed_systemd_directives(
    tmp_path: Path, settings: Settings, deployment: LiveSettings,
) -> None:
    document = test_agent_slot.config_document(settings, deployment)
    document["slot"]["state_root"] = "/var/lib/example-slot"
    document["live"][test_agent_slot.AGENT]["root"] = "/var/lib/example-agent/assistant"
    config = tmp_path / "agent.yaml"
    config.write_text(yaml.safe_dump(document))
    output = tmp_path / "units"
    assert main(["deploy", "--render", str(output), "--config", str(config)]) == 0
    assert {path.name: path.read_bytes() for path in output.iterdir()} == {
        path.name: path.read_bytes() for path in UNITS.iterdir()
    }


def test_render_derives_two_agents_timers_accounts_and_state_folders(
    tmp_path: Path, settings: Settings, deployment: LiveSettings,
) -> None:
    from nousergon_lib import host_deploy, host_release

    document = test_agent_slot.config_document(settings, deployment)
    document["slot"]["state_root"] = "/var/lib/example-slot"
    document["deploy"]["enable"] = ["assistant-deploy.timer"]
    for name in ("assistant", "second"):
        block = test_agent_slot.config_document(settings, deployment, agent=name)["live"][name]
        block.update(account=f"svc-{name}", root=f"/var/lib/swap/{name}", state=f"/var/lib/{name}/state.db",
                     wiki={"remote": "git@github.com:example/wiki.git", "key_repo": f"/srv/{name}",
                           "key": "/wiki", "known_hosts": ["github.com ssh-ed25519 AAAA"]},
                     state_backup={"bucket": "example-backups", "key_prefix": "db", "check_id": "backup",
                                   "label": "Daily backup", "stale_after_s": 129600},
                     inputs={"bucket": "example-inputs", "files": {"record": "record"},
                             "check_id": "inputs", "label": "Inputs"})
        document["live"][name] = block
    document["live"]["assistant"].update(uid=987, leads={"secrets": {}})
    staged = tmp_path / "release.new"
    config = staged / "config/agent.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(yaml.safe_dump(document))
    output = staged / "systemd"
    assert main(["deploy", "--render", str(output), "--config", str(config)]) == 0
    deploy = host_deploy.load(config)
    assert sorted(deploy.enable) == sorted([
        "assistant-deploy.timer",
        "agent-slot@assistant.timer", "agent-swap@assistant.timer", "agent-wiki-assistant.timer",
        "assistant-state-backup.timer", "assistant-inputs.timer", "assistant-health.timer",
        "agent-lead-assistant-check.timer",
        "agent-slot@second.timer", "agent-swap@second.timer", "agent-wiki-second.timer",
        "second-state-backup.timer", "second-inputs.timer", "second-health.timer",
    ])
    host_release.Units(deploy.workers, deploy.enable).check(output)
    # Every later program of the release loads this rewritten copy; refusing it stops every deploy.
    assert Deployment.load(config).deploy.enable == tuple(deploy.enable)
    assert not (output / "agent-lead-second-check.timer").exists()
    assert {p.name: p.read_text() for p in (staged / "sysusers.d").iterdir()} == {
        "agent-assistant.conf": "u svc-assistant 987\n",
        "agent-second.conf": "u svc-second -\n",
    }
    assert {p.name: p.read_text() for p in (staged / "tmpfiles.d").iterdir()} == {
        "agent-assistant.conf": "d /var/lib/assistant 0700 svc-assistant svc-assistant -\n"
                                "d /var/lib/swap/assistant 0700 root root -\n"
                                "d /var/lib/example-slot/assistant 0700 root root -\n",
        "agent-second.conf": "d /var/lib/second 0700 svc-second svc-second -\n"
                             "d /var/lib/swap/second 0700 root root -\n"
                             "d /var/lib/example-slot/second 0700 root root -\n",
    }


@pytest.fixture
def wiki_config(tmp_path: Path, settings: Settings, deployment: LiveSettings) -> Path:
    from tests.test_agent_slot_wiki import WIKI

    config = test_agent_slot._agens_folder(tmp_path / "release.new", settings, deployment, shared=True)
    config = config.parent.rename(config.parent.with_name("config")) / config.name
    document = yaml.safe_load(config.read_text())
    document["slot"]["state_root"] = "/var/lib/example-slot"
    document["live"]["assistant"].update(root="/var/lib/swap/assistant", state="/var/lib/example/state.db",
                                         health_path="/var/lib/example/health.json", wiki=WIKI.model_dump())
    config.write_text(yaml.safe_dump(document))
    return config


def test_report_waits_for_the_hour(wiki_config: Path) -> None:
    from nousergon_lib import host_deploy, host_release

    output = wiki_config.parent.parent / "systemd"
    assert main(["deploy", "--render", str(output), "--config", str(wiki_config)]) == 0
    deploy = host_deploy.load(wiki_config)
    assert {"agent-wiki-assistant.path", "agent-wiki-assistant.timer"} <= set(deploy.enable)
    host_release.Units(deploy.workers, deploy.enable).check(output)
    assert Deployment.load(wiki_config).deploy.enable == tuple(deploy.enable)
    watch = output / "agent-wiki-assistant.path"
    assert {"PathExistsGlob=/var/lib/example/reports-outbox/*.md", "Unit=agent-wiki-assistant.service",
            "WantedBy=paths.target"} <= set(watch.read_text().splitlines())


def test_unpublishable_report_restarts_forever(wiki_config: Path, tmp_path: Path) -> None:
    render(Deployment.load(wiki_config), tmp_path / "units")
    watch = tmp_path / "units/agent-wiki-assistant.path"
    assert {"TriggerLimitIntervalSec=10min", "TriggerLimitBurst=3"} <= set(watch.read_text().splitlines())


@pytest.mark.skipif(not shutil.which("systemd-analyze"), reason="needs systemd")
def test_systemd_accepts_the_wiki_path_unit(wiki_config: Path, tmp_path: Path) -> None:
    render(Deployment.load(wiki_config), tmp_path / "units")
    watch = tmp_path / "units/agent-wiki-assistant.path"
    done = subprocess.run(["systemd-analyze", "verify", str(watch)], capture_output=True, text=True, check=False)
    if "Failed to setup working directory: Permission denied" in done.stderr:
        pytest.skip("systemd-analyze cannot create its working directory")
    assert done.returncode == 0 and watch.name not in done.stderr, done.stderr


@pytest.mark.parametrize("disabled", [{}, {"reports": None}],
                         ids=["path_unit_without_an_outbox", "reports_switched_off_with_null"])
def test_disabled_reports_keep_only_the_timer(wiki_config: Path, tmp_path: Path, disabled: dict[str, object]) -> None:
    path = wiki_config.parent / "assistant/agens-config.json"
    own = json.loads(path.read_text())
    reports = own.pop("reports")
    shared = {"reports": reports} if disabled else {}
    (wiki_config.parent / "agens-defaults.json").write_text(json.dumps(shared))
    path.write_text(json.dumps({**own, **disabled}))
    for command in (["config", "check"], ["check-agents"], ["deploy", "--render", str(tmp_path / "units")]):
        assert main([*command, "--config", str(wiki_config)]) == 0
    assert "agent-wiki-assistant.path" not in Deployment.load(wiki_config).deploy.enable
    assert not (tmp_path / "units/agent-wiki-assistant.path").exists()
    assert (tmp_path / "units/agent-wiki-assistant.timer").exists()
    (tmp_path / "CONTEXT.md").write_text("context")
    merged = context.with_defaults(shared, disabled, "assistant")
    assert slot.pin_role(merged, tmp_path).get("reports") is None


def test_non_mapping_reports_cannot_silently_disable_the_watcher(wiki_config: Path) -> None:
    (wiki_config.parent / "assistant/agens-config.json").write_text('{"reports": false}')
    with pytest.raises(ValueError, match="config reports"):
        Deployment.load(wiki_config)


def test_every_agent_slot_service_declares_memory_high_and_max(
    tmp_path: Path, settings: Settings, deployment: LiveSettings,
) -> None:
    """A host that totals its units' memory limits refuses to deploy when a unit lacks either one."""
    document = test_agent_slot.config_document(settings, deployment)
    document["slot"]["state_root"] = "/var/lib/example-slot"
    document["live"][test_agent_slot.AGENT]["root"] = "/var/lib/example-agent/assistant"
    output = tmp_path / "units"
    render(Deployment.model_validate(document), output)
    services = {path.name: path.read_text().splitlines() for path in output.glob("*.service")}
    assert len(services) == 6
    for name, lines in services.items():
        for setting in ("MemoryHigh", "MemoryMax"):
            assert sum(line.startswith(f"{setting}=") for line in lines) == 1, (name, setting)


def test_second_agent_renders_and_upserts_with_its_configured_identity(
    tmp_path: Path, settings: Settings, deployment: LiveSettings,
) -> None:
    document = test_agent_slot.config_document(settings, deployment, agent="worker")
    document["slot"]["state_root"] = "/var/lib/example-slot"
    document["live"]["worker"]["root"] = "/var/lib/example-agent/worker"
    config = Deployment.model_validate(document)
    health = config.live["worker"].health_publish
    assert health is not None
    output = tmp_path / "units"
    render(config, output)
    units = {path.name: path.read_text() for path in output.iterdir()}
    assert "--agent worker" in units["worker-health.service"]
    assert "Unit=worker-health.service" in units["worker-health.timer"].splitlines()
    writes: list[tuple[str, tuple[object, ...]]] = []

    class Connection:
        def cursor(self) -> Connection:
            return self

        def execute(self, sql: str, parameters: tuple[object, ...]) -> None:
            writes.append((sql, parameters))

        def commit(self) -> None:
            pass

        def close(self) -> None:
            pass

    sample = {
        "run_id": "sample_check:2025-01-02",
        "observed_at": "2025-01-02T23:59:00Z",
        "state": "degraded",
        "state_reason": "agent disconnected",
        "sample": {"jobs": {"delivered": 7, "failed": 2}},
    }
    assert write_health_record(sample, connect=Connection, health=health) is None
    [(sql, parameters)] = writes
    row = dict(zip(HEALTH_COLUMNS, parameters, strict=True))
    assert "INSERT INTO praxis.runs" in sql
    assert row["run_id"] == "worker-checks:2025-01-02"
    assert row["key"] == row["kind"] == "worker-heartbeat"
    assert row["name"] == "Worker heartbeat"
    assert row["source"] == "worker-publisher"
    assert re.search(r"\bgen\b|gen-", str((units, row)), re.IGNORECASE) is None
    assert row["call_count"] == 7 and row["doing"] == '{"failed": 2, "tool_failures": null}'


def test_every_live_agent_gets_its_own_health_and_job_units_and_shares_the_swap(
    tmp_path: Path, settings: Settings, deployment: LiveSettings,
) -> None:
    """A second agent in `live` is watched like the first: without its own health units nobody is told it stopped.
    A root that is not `<one folder>/<agent>` is refused, because the shared swap template derives it."""
    document = test_agent_slot.config_document(settings, deployment)
    document["slot"]["state_root"] = "/var/lib/example-slot"
    first = document["live"][test_agent_slot.AGENT]
    first["root"] = "/var/lib/example-agent/assistant"
    second = json.loads(json.dumps(first))
    second.update(root="/var/lib/example-agent/second", unit="second.service", container_name="second")
    second["health_publish"].update(check_id="second_health", label="Second agent")
    document["live"]["second"] = second
    output = tmp_path / "units"
    render(Deployment.model_validate(document), output)
    names = {path.name for path in output.iterdir()}
    for agent in (test_agent_slot.AGENT, "second"):
        assert {f"{agent}-health.service", f"{agent}-health.timer", f"agent-job-{agent}@.service"} <= names
    assert "--agent second" in (output / "second-health.service").read_text()
    assert "StateDirectory=example-agent/%i\n" in (output / "agent-swap@.service").read_text()
    second["root"] = "/var/lib/elsewhere/second"
    with pytest.raises(ValueError, match="<one folder>/<its name>"):
        Deployment.model_validate(document)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("drift", [None, "state_path", "health_path"])
def test_config_check_refuses_an_agent_config_whose_state_or_heartbeat_differs_from_live(
    tmp_path: Path, settings: Settings, deployment: LiveSettings, capsys: pytest.CaptureFixture[str],
    drift: str | None, shared: bool,
) -> None:
    """A backup or health check that reads another file than the agent writes still looks sound, so the two homes of
    each path must agree before a release is activated."""
    agent = test_agent_slot.AGENT
    document = test_agent_slot.config_document(settings, deployment)
    document["layout"] = {"agents_dir": "host"}
    if shared:
        document["layout"]["manifest_defaults"] = {"slot": {"config": "host/{agent}/agens.json"}}
    document["deploy"]["source"]["config"] = "host/config.yaml"
    folder = tmp_path / "host"
    (folder / agent).mkdir(parents=True)
    config = folder / "config.yaml"
    config.write_text(yaml.safe_dump(document))
    live = document["live"][agent]
    own = {"state_path": live["state"], "health_path": live["health_path"]}
    if drift:
        own[drift] = "/var/lib/elsewhere/file"
    (folder / agent / "agent.yaml").write_text(
        f"name: {agent}\n" + ("" if shared else f"slot:\n  config: host/{agent}/agens.json\n"))
    (folder / agent / "agens.json").write_text(json.dumps(own))
    if drift is None:
        assert main(["config", "check", "--config", str(config)]) == 0
        return
    with pytest.raises(SystemExit) as error:
        main(["config", "check", "--config", str(config)])
    assert error.value.code == 2
    assert f"{drift} in its agent config differs from live.{agent}" in capsys.readouterr().err


@pytest.mark.parametrize("unit", ["--force", "a.service b.service", "a.timer", "a.service\n"])
def test_systemctl_options_and_non_service_names_are_refused(unit: str) -> None:
    with pytest.raises(ValueError, match="units"):
        LeadSettings(units=[unit])


def test_only_the_operators_units_reach_the_release(
    tmp_path: Path, candidate: tuple[Path, str], settings: Settings, deployment: LiveSettings,
    capsys: pytest.CaptureFixture[str],
) -> None:
    agent = test_agent_slot.AGENT
    repo, sha = candidate
    document = test_agent_slot.config_document(settings, deployment)
    units = ["job@daily.service"]
    document["live"][agent]["leads"] = {"units": units}
    document["layout"] = {"agents_dir": "host"}
    document["deploy"]["source"]["config"] = "host/config.yaml"
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(document))
    folder = tmp_path / agent
    folder.mkdir()
    (folder / image.ROLE_BRIEF).write_bytes(test_agent_slot.ROLE)
    (folder / "agent.yaml").write_text(f"name: {agent}\nslot:\n  config: host/{agent}/agens.json\n")
    own = {"state_path": deployment.state, "health_path": document["live"][agent]["health_path"],
           "leads": {"tracks": []}, "approvals": {"units": ["other.service"]}}
    (folder / "agens.json").write_text(json.dumps(own))
    with pytest.raises(SystemExit):
        main(["config", "check", "--config", str(config)])
    assert "approvals.units" in capsys.readouterr().err
    (folder / "agens.json").write_text(json.dumps({**own, "approvals": None}))
    assert main(["config", "check", "--config", str(config)]) == 0
    release = image.read_release(config, agent)
    before = context.stage(repo, sha, agent, tmp_path / "before", settings.layout, role=release.role,
                           digest=release.pin.digest)
    after = context.stage(repo, sha, agent, tmp_path / "after", settings.layout, role=release.role,
                          digest=release.pin.digest, units=release.units)
    assert before != after
    assert context.pin_units({"approvals": None}, release.units) == {"approvals": {"units": units}}
    assert json.loads((tmp_path / "after/config.json").read_text())["approvals"]["units"] == units
    assert context.pin_units({"approvals": {"repos": []}}, ())["approvals"] == {"repos": [], "units": []}


@pytest.mark.parametrize(("secrets", "runner"), [({"ROUTINE_TOKEN": "/x"}, "routine"),
                                               ({"ROUTINE_TOKEN": "/x", "APP_ID": "/a", "APP_KEY": "/k"}, "routine"),
                                               ({}, "api")])
def test_config_check_refuses_leads_without_the_github_app_credentials_their_check_reads(
    tmp_path: Path, settings: Settings, deployment: LiveSettings, capsys: pytest.CaptureFixture[str],
    secrets: dict[str, str], runner: str,
) -> None:
    """A routine lead's container holds only `leads.secrets`; without the App's credentials every check fails and a
    fire's lease is never settled. API-only leads read no comments, so they pass with none."""
    agent = test_agent_slot.AGENT
    document = test_agent_slot.config_document(settings, deployment)
    document["layout"] = {"agents_dir": "host"}
    document["deploy"]["source"]["config"] = "host/config.yaml"
    document["live"][agent]["leads"] = {"secrets": secrets}
    folder = tmp_path / "host"
    (folder / agent).mkdir(parents=True)
    config = folder / "config.yaml"
    config.write_text(yaml.safe_dump(document))
    live = document["live"][agent]
    own = {"state_path": live["state"], "health_path": live["health_path"],
           "bash": {"github_app": {"app_id_env": "APP_ID", "private_key_env": "APP_KEY"}},
           "leads": {"tracks": [{"runner": runner, "repo": "example/tools", "number": 7}]}}
    (folder / agent / "agent.yaml").write_text(f"name: {agent}\nslot:\n  config: host/{agent}/agens.json\n")
    (folder / agent / "agens.json").write_text(json.dumps(own))
    if "APP_KEY" in secrets or runner == "api":
        assert main(["config", "check", "--config", str(config)]) == 0
        return
    with pytest.raises(SystemExit):
        main(["config", "check", "--config", str(config)])
    assert "leads.secrets lacks its agent config's GitHub App credentials" in capsys.readouterr().err


def test_live_defaults_give_every_agent_the_settings_its_name_implies_and_its_own_block_wins(
    tmp_path: Path, settings: Settings, deployment: LiveSettings,
) -> None:
    """An agent's own block that only repeats its name can drift; one that is lost in the merge runs the wrong agent."""
    document = test_agent_slot.config_document(settings, deployment, agent="worker")
    block = document["live"]["worker"]
    block["root"] = "/var/lib/example-agent/worker"
    config = tmp_path / "agent.yaml"
    config.write_text(yaml.safe_dump(document))
    full = Deployment.load(config)
    shared = json.loads(json.dumps(block).replace("worker", "{agent}").replace("Worker", "{Agent}"))
    label = shared["health_publish"].pop("label")
    document["live_defaults"] = shared
    document["live"]["worker"] = {"health_publish": {"label": label}}
    config.write_text(yaml.safe_dump(document))
    assert Deployment.load(config) == full
    assert Runtime.read(config).live == full.live
    document["live"]["worker"]["state"] = "/var/lib/elsewhere/state.db"
    config.write_text(yaml.safe_dump(document))
    assert Deployment.load(config).live["worker"].state == "/var/lib/elsewhere/state.db"
    document["live_defaults"]["untrue"] = 1
    config.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="untrue"):
        Deployment.load(config)


def _commit(repo: Path) -> str:
    git = test_agent_slot.git
    git(repo, "add", ".")
    git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "candidate")
    return git(repo, "rev-parse", "HEAD")


def test_factoring_two_agents_defaults_does_not_change_bench_or_swap_inputs(
    settings: Settings, deployment: LiveSettings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = Path(settings.repo)
    repo.mkdir(parents=True)
    git = test_agent_slot.git
    git(repo, "init", "-q")
    # These are not part of the released product and must not shadow its defaults.
    (repo / "agent_defaults.yaml").write_text("not a mapping\n")
    (repo / "agens-defaults.json").write_text("not JSON\n")
    product = repo / "host"
    document = test_agent_slot.config_document(settings, deployment)
    document["layout"] = {"agents_dir": "host"}
    document["deploy"]["source"]["config"] = "host/config.yaml"
    names = (test_agent_slot.AGENT, "worker")
    for name in names:
        block = test_agent_slot.config_document(settings, deployment, agent=name)["live"][name]
        block.update(root=str(tmp_path / "live" / name), state=str(tmp_path / name / "state.db"),
                     health_path=str(tmp_path / name / "health.json"), limits={"memory_max": 1024, "tasks_max": 10})
        document["live"][name] = block
        (product / name).mkdir(parents=True)
        (product / name / image.ROLE_BRIEF).write_bytes(test_agent_slot.ROLE)
    (product / "config.yaml").write_text(yaml.safe_dump(document))
    (product / "policies.md").write_text("Shared policy\n")
    Path(deployment.generator).touch()
    monkeypatch.setattr(live.pwd, "getpwnam", lambda _: (live.pwd.struct_passwd(("test", "x", 40, 41, "", "", ""))))
    monkeypatch.setattr(live, "ensure_image", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(image, "ensure_spec", lambda *_args, **_kwargs: {})

    def materialize(shared: bool) -> tuple[str, Path]:
        if shared:
            (product / "agent_defaults.yaml").write_text(
                "image: {policies: [host/policies.md]}\nslot:\n  config: host/{agent}/agens-config.json\n"
                "  prompts: [{case: hello, kind: talk, text: 'Hi {Agent}'}]\n")
            (product / "agens-defaults.json").write_text(
                json.dumps({"health_path": str(tmp_path / "{agent}" / "health.json"),
                            "bash": {"timeout_s": 5, "workdir": "/work"}}))
        for name in names:
            manifest = f"name: {name}\nslot:\n"
            if not shared:
                manifest += (f"  config: host/{name}/agens-config.json\n"
                             f"  prompts: [{{case: hello, kind: talk, text: Hi {name.title()}}}]\n"
                             "image: {policies: [host/policies.md]}\n")
            else:
                manifest = f"name: {name}\n"
            (product / name / "agent.yaml").write_text(manifest)
            block = document["live"][name]
            bash = '{"timeout_s": 9}' if shared else '{"workdir": "/work", "timeout_s": 9}'
            health = "" if shared else f'    "health_path": "{block["health_path"]}",\n'
            (product / name / "agens-config.json").write_text(
                f'{{\n    "state_path": "{block["state"]}",\n{health}    "bash": {bash}\n}}\n')
        sha = _commit(repo)
        tree = git(repo, "rev-parse", f"{sha}:host")
        directory = Path(settings.deploy_root) / "releases" / tree / "config"
        shutil.copytree(product, directory)
        return sha, directory / "config.yaml"

    def inputs(sha: str, config: Path, name: str) -> tuple[str, bytes, bytes, bytes, bytes]:
        loaded, agents = Settings.load(config)
        release = image.read_release(config, name)
        calls: dict[str, bytes] = {}

        def run(argv: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
            if argv[0] == loaded.cosign:
                return test_agent_slot.cosign_ok(argv)
            if "run" in argv:
                binding = next(arg for arg in argv if arg.endswith(":/slot:rw,U"))
                directory = Path(binding.removeprefix("--volume=").split(":")[0])
                for file in ("config.json", "events.json", "role/pinned-policies.md"):
                    calls[file] = (directory / file).read_bytes()
                events = json.loads(calls["events.json"])
                (directory / "results.json").write_text(json.dumps([
                    {"event_id": event["event_id"], "status": "delivered", "reply": "Hello there.", "seconds": 1}
                    for event in events]))
            return subprocess.CompletedProcess(argv, 0, "", "")

        agent = agents[name]
        Path(agent.state).parent.mkdir(exist_ok=True)
        root = Path(agent.root)
        root.mkdir(parents=True, exist_ok=True)
        record = slot.slot_run(agent=name, s3=test_agent_slot.ObjectStore(), repo=repo,
                               state_dir=tmp_path / sha / name, run=run, settings=loaded,
                               now=datetime(2026, 1, 1, tzinfo=timezone.utc), cgroup="/test/containers",
                               store_fn=lambda _: None, release_fn=lambda: release, lock=test_agent_slot.held)
        assert record["verdict"] == "pass", record["reason"]
        live.BoxRuntime(root, repo, agent=name, settings=loaded, deployment=agent, run=run).prepare(record, release)
        identity = str(record["inputs_sha256"])
        return (identity, calls["config.json"], calls["events.json"], calls["role/pinned-policies.md"],
                (root / f"rel-{identity}" / "config.json").read_bytes())

    full_sha, full = materialize(False)
    expected = {name: inputs(full_sha, full, name) for name in names}
    shared_sha, shared = materialize(True)
    for name in names:
        assert inputs(shared_sha, shared, name) == expected[name]
    assert main(["config", "check", "--config", str(shared)]) == 0
    # A torn release is refused before Podman or systemd can act on it.
    loaded, agents = Settings.load(shared)
    name = names[0]
    release = image.read_release(shared, name)
    missing = shared.with_name("agens-defaults.json")
    body = missing.read_bytes()
    missing.unlink()

    def no_bench(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        pytest.fail("an incomplete release reached Podman")

    record = slot.slot_run(agent=name, s3=test_agent_slot.ObjectStore(), repo=repo, state_dir=tmp_path / "missing",
                           run=no_bench, settings=loaded, now=datetime(2026, 1, 1, tzinfo=timezone.utc),
                           cgroup="/test/containers", store_fn=lambda _: None, release_fn=lambda: release,
                           lock=test_agent_slot.held)
    assert record["verdict"] == "unknown" and "missing from" in str(record["reason"])
    runtime = live.BoxRuntime(Path(agents[name].root), repo, agent=name, settings=loaded,
                              deployment=agents[name], run=no_bench)
    with pytest.raises(ValueError, match="missing from"):
        runtime.prepare({"ops_sha": shared_sha, "image": release.pin.reference}, release)
    missing.write_bytes(body)
    # Later HEAD adds shared files; the older release is still checked against its own tree.
    assert main(["config", "check", "--config", str(full)]) == 0
    # Later HEAD removes shared files; it must not hide missing copies from the shared release.
    for filename in ("agent_defaults.yaml", "agens-defaults.json"):
        (product / filename).unlink()
    _commit(repo)
    for filename in ("agent_defaults.yaml", "agens-defaults.json"):
        path = shared.with_name(filename)
        body = path.read_bytes()
        path.unlink()
        with pytest.raises(SystemExit) as error:
            main(["config", "check", "--config", str(shared)])
        assert error.value.code == 2
        path.write_bytes(body)


@pytest.mark.parametrize(("filename", "body"), [
    ("agent_defaults.yaml", " \n"),
    ("agent_defaults.yaml", "slot: {env: PRIVATE}\nslot: {}\n"),
    ("agens-defaults.json", " \n"),
    ("agens-defaults.json", '{"bash": {}, "bash": "PRIVATE"}'),
    ("agent_defaults.yaml", "slot: {env: {'{agent}': PRIVATE, assistant: duplicate}}"),
    ("agent_defaults.yaml", "{'{agent}': {secrets: {KEY: /PRIVATE}}}"),
])
def test_invalid_shared_defaults_publish_unknown_without_quoting_the_input(
    candidate: tuple[Path, str], settings: Settings, tmp_path: Path, filename: str, body: str,
) -> None:
    repo, _ = candidate
    product = repo / "images"
    (product / filename).write_text(body)
    settings = settings.model_copy(update={"config_folder": "images"})
    agent = "slot" if "secrets" in body else test_agent_slot.AGENT
    if agent == "slot":
        shutil.copytree(product / "assistant", product / agent)
        manifest = product / agent / "agent.yaml"
        manifest.write_text(manifest.read_text().replace("assistant", agent))
    sha = _commit(repo)
    tree = test_agent_slot.git(repo, "rev-parse", f"{sha}:images")
    store = test_agent_slot.ObjectStore()

    def no_bench(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        pytest.fail("an invalid candidate reached Podman")

    record = slot.slot_run(agent=agent, s3=store, repo=repo, state_dir=tmp_path / "last", run=no_bench,
                           settings=settings, now=datetime(2026, 1, 1, tzinfo=timezone.utc), cgroup="/test/containers",
                           store_fn=lambda _: None, release_fn=lambda: replace(test_agent_slot.RELEASE, id=tree),
                           lock=test_agent_slot.held)
    assert record["verdict"] == "unknown"
    assert "PRIVATE" not in json.dumps(record)
    assert store.objects


def test_corrupt_committed_defaults_are_not_optional(candidate: tuple[Path, str]) -> None:
    repo, _ = candidate
    (repo / "images/agens-defaults.json").write_text('{"example": true}')
    commit = _commit(repo)
    tree = test_agent_slot.git(repo, "rev-parse", f"{commit}:images")
    blob = test_agent_slot.git(repo, "rev-parse", f"{tree}:agens-defaults.json")
    (repo / ".git/objects" / blob[:2] / blob[2:]).unlink()
    with pytest.raises(ValueError, match="committed shared defaults could not be read"):
        context.shared_defaults(context.Layout("images"), "images", source=(repo, tree))
