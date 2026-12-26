"""Deployment checks for the public agent-slot CLI and metrics contract."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

# The deployment file's deploy section is nousergon_lib.host_deploy's (agent-slot-host extra).
pytest.importorskip("nousergon_lib.host_deploy")

from krepis.agent_slot.__main__ import main
from krepis.agent_slot.deployment import Deployment
from krepis.agent_slot.metrics import HEALTH_COLUMNS, write_health_record
from krepis.agent_slot.render import render
from krepis.agent_slot.settings import LiveSettings, Runtime, Settings
from tests import test_agent_slot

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
    row = dict(zip(HEALTH_COLUMNS, parameters))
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
    document["deploy"]["enable"].append(f"agent-lead-{agent}-check.timer")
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
