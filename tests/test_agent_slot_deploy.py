"""Deployment checks for the public agent-slot CLI and metrics contract."""

from __future__ import annotations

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
from krepis.agent_slot.settings import LiveSettings, Settings
from tests import test_agent_slot

deployment = test_agent_slot.deployment
settings = test_agent_slot.settings

UNITS = Path(__file__).with_name("fixtures") / "agent_slot_units"


def test_config_check_rejects_a_misspelled_host_setting(
    tmp_path: Path, settings: Settings, deployment: LiveSettings, capsys: pytest.CaptureFixture[str],
) -> None:
    document = test_agent_slot.config_document(settings, deployment)
    document["systemd"]["pth"] = document["systemd"].pop("path")
    config = tmp_path / "agent.yaml"
    config.write_text(yaml.safe_dump(document))
    with pytest.raises(SystemExit) as error:
        main(["config", "check", "--config", str(config)])
    assert error.value.code == 2
    assert "systemd.pth" in capsys.readouterr().err


@pytest.mark.parametrize(("keys", "value", "message"), [
    (("deploy", "root"), "/srv/ex ample", "deploy.root is not safe to write into a systemd unit"),
    (("deploy", "home"), "/srv/50%h", "deploy.home is not safe to write into a systemd unit"),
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


def test_config_check_refuses_a_repeated_key_without_quoting_it(
    tmp_path: Path, settings: Settings, deployment: LiveSettings, capsys: pytest.CaptureFixture[str],
) -> None:
    text = yaml.safe_dump(test_agent_slot.config_document(settings, deployment))
    config = tmp_path / "agent.yaml"
    config.write_text(text + "deploy:\n  home: /srv/hidden-value\n")
    with pytest.raises(SystemExit) as error:
        main(["config", "check", "--config", str(config)])
    assert error.value.code == 2
    err = capsys.readouterr().err
    assert f"line {text.count(chr(10)) + 1}: a mapping repeats a key" in err
    assert "hidden-value" not in err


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
    assert row["call_count"] == 7 and row["doing"] == '{"failed": 2}'
