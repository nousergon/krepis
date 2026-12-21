"""Deployment checks for the public agent-slot CLI and metrics contract."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from krepis.agent_slot.__main__ import main
from krepis.agent_slot.metrics import HEALTH_COLUMNS, write_health_record
from krepis.agent_slot.settings import LiveSettings, Settings
from tests import test_agent_slot

deployment = test_agent_slot.deployment
settings = test_agent_slot.settings

UNITS = Path(__file__).with_name("fixtures") / "agent_slot_units"


def test_config_check_rejects_a_misspelled_host_setting(
    tmp_path: Path, settings: Settings, deployment: LiveSettings, capsys: pytest.CaptureFixture[str],
) -> None:
    document = test_agent_slot.config_document(settings, deployment)
    document["systemd"]["config_pth"] = document["systemd"].pop("config_path")
    config = tmp_path / "agent.yaml"
    config.write_text(yaml.safe_dump(document))
    with pytest.raises(SystemExit) as error:
        main(["config", "check", "--config", str(config)])
    assert error.value.code == 2
    assert "systemd.config_pth" in capsys.readouterr().err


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


def test_daily_agens_health_upsert_keeps_its_run_id_and_counters() -> None:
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
    assert write_health_record(sample, connect=Connection, details_key="sample") is None
    [(sql, parameters)] = writes
    row = dict(zip(HEALTH_COLUMNS, parameters))
    assert "INSERT INTO praxis.runs" in sql
    assert row["run_id"] == "gen-health:agens:2025-01-02"
    assert row["call_count"] == 7 and row["doing"] == '{"failed": 2}'
