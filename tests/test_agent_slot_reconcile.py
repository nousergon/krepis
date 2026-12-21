"""The agent-slot host deploy's facts for nousergon_lib.host_release."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from krepis.agent_slot import deploy
from krepis.agent_slot.settings import Deployment, LiveSettings, Settings
from tests import test_agent_slot

deployment = test_agent_slot.deployment
settings = test_agent_slot.settings
TIMERS = ("agent-slot@assistant.timer", "assistant-deploy.timer", "assistant-health.timer")


def fake_lib() -> Any:
    """host_release's constructors as plain records; it lives in the agent-slot-host extra."""
    return SimpleNamespace(
        ReleasePin=lambda version, lock_sha256, staged: SimpleNamespace(version=version, staged=staged),
        HealthObservation=lambda pid, config: SimpleNamespace(pid=pid, config=config),
        ReleaseSpec=lambda **facts: facts,
        installable=lambda directory: (*TIMERS, "assistant-other.service"),
    )


@pytest.mark.parametrize("staged", [True, False], ids=["staged", "installed"])
def test_a_staged_release_never_probes_units_another_deployer_owns_and_each_installed_timer_must_be_active(
    tmp_path: Path, settings: Settings, deployment: LiveSettings, staged: bool,
) -> None:
    document = test_agent_slot.config_document(settings, deployment)
    document["deploy"]["root"] = str(tmp_path / "root")
    document["deploy"]["release"]["staged"] = staged
    release = tmp_path / "root/releases" / ("a" * 40)
    (release / "config").mkdir(parents=True)
    _ = (release / "config/agent.yaml").write_text(yaml.safe_dump(document))
    (tmp_path / "root/current").symlink_to(release)
    facts = deploy.spec(Deployment.model_validate(document), fake_lib())
    calls: list[list[str]] = []

    def run(argv: Sequence[str]) -> str:
        calls.append(list(argv))
        return ""

    observed = facts["health_probe"](tmp_path / "root/current", run)
    assert observed.pid is None and observed.config == str(release.resolve() / "config/agent.yaml")
    systemctl = [call for call in calls if call[0] == "systemctl"]
    assert systemctl == ([] if staged else [["systemctl", "is-active", "--quiet", timer] for timer in TIMERS])
    helper = facts["credential_helper"](Path("/release/bin"))
    grants = yaml.safe_load((tmp_path / "root/github-app.yaml").read_text())["github_app"]
    assert grants["modes"] == {"deploy": {"permissions": {"contents": "read"}, "repositories": ["host-config"]}}
    assert helper.endswith("--mode deploy")


def test_a_running_deployer_reads_the_pin_of_a_newer_release_whose_config_it_cannot_validate(
    tmp_path: Path, settings: Settings, deployment: LiveSettings,
) -> None:
    document = test_agent_slot.config_document(settings, deployment)
    document["systemd"]["field_from_a_newer_release"] = True
    config = tmp_path / "config.yaml"
    _ = config.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="field_from_a_newer_release"):
        _ = Deployment.load(config)
    pin = deploy.spec(Deployment.model_validate(test_agent_slot.config_document(settings, deployment)),
                      fake_lib())["load_pin"](config)
    assert (pin.version, pin.staged) == ("1.2.3", False)
