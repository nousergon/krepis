"""The agent-slot host deploy through nousergon_lib.host_release."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import pytest
import yaml
from nousergon_lib import host_release

from krepis.agent_slot import deploy
from krepis.agent_slot.__main__ import main
from krepis.agent_slot.settings import Deployment, LiveSettings, Settings
from tests import test_agent_slot

deployment = test_agent_slot.deployment
settings = test_agent_slot.settings
LOCK = b"krepis==1.2.3 --hash=sha256:example\n"


class Host:
    """A fake box: the configuration repository's head, and every command the deploy runs."""

    def __init__(self, tmp_path: Path, document: dict[str, dict[str, object]]) -> None:
        self.root, self.checkout, self.units = tmp_path / "gen", tmp_path / "source", tmp_path / "units"
        self.units.mkdir()
        self.document = document
        self.document["deploy"].update(root=str(self.root), source={
            "url": "https://example.com/example/host-config.git", "checkout": str(self.checkout),
            "config": "agent/config.yaml", "lock": "agent/host.lock"})
        self.commit, self.calls = "a" * 40, list[list[str]]()

    def head(self, *, staged: bool, commit: str) -> None:
        release = {"version": "1.2.3", "lock_sha256": hashlib.sha256(LOCK).hexdigest(), "staged": staged}
        self.document["deploy"]["release"] = release
        self.commit = commit

    def run(self, argv: Sequence[str]) -> str:
        argv = list(argv)
        self.calls.append(argv)
        if argv[:2] == ["git", "init"]:
            (Path(argv[3]) / ".git").mkdir(parents=True)
        elif "FETCH_HEAD" in argv:
            (self.checkout / "agent").mkdir(parents=True, exist_ok=True)
            _ = (self.checkout / "agent/config.yaml").write_text(yaml.safe_dump(self.document))
            _ = (self.checkout / "agent/host.lock").write_bytes(LOCK)
        elif "rev-parse" in argv:
            return self.commit
        elif argv[1:3] == ["-m", "venv"]:
            (Path(argv[3]) / "bin").mkdir(parents=True)
        elif argv[1:4] == ["-I", "-m", "krepis.agent_slot"]:
            assert main(argv[4:]) == 0  # the release's own CLI: render, or check its config
        return ""

    def deployer(self) -> host_release.Deployer:
        spec = deploy.spec(Deployment.load(self.checkout / "agent/config.yaml"))
        return host_release.Deployer(spec, run=self.run, units_dir=self.units, sleep=lambda _: None,
                                     bin=Path("/release/bin"))

    def systemctl(self) -> list[str]:
        return [" ".join(call) for call in self.calls if call[0] == "systemctl"]


def test_a_staged_release_leaves_the_ops_owned_units_alone_until_a_commit_clears_staged(
    tmp_path: Path, settings: Settings, deployment: LiveSettings,
) -> None:
    document = test_agent_slot.config_document(settings, deployment)
    document["slot"]["state_root"] = "/var/lib/example-slot"
    document["live"][test_agent_slot.AGENT]["root"] = "/var/lib/example-agent/assistant"
    host = Host(tmp_path, document)
    host.head(staged=True, commit="a" * 40)
    host.checkout.mkdir()
    (host.checkout / "agent").mkdir()
    _ = (host.checkout / "agent/config.yaml").write_text(yaml.safe_dump(document))
    assert host.deployer().deploy() == ("ok", f"{'a' * 12} running")
    assert host.systemctl() == [] and list(host.units.iterdir()) == []
    grants = yaml.safe_load((host.root / "github-app.yaml").read_text())["github_app"]
    assert grants["modes"] == {"deploy": {"permissions": {"contents": "read"}, "repositories": ["host-config"]}}
    fetch = next(call for call in host.calls if "fetch" in call)
    assert f"credential.helper=!/release/bin/git-credential-github-app --config {host.root}/github-app.yaml" \
        " --mode deploy" in fetch

    host.head(staged=False, commit="b" * 40)
    assert host.deployer().deploy() == ("ok", f"{'b' * 12} running")
    timers = ["agent-slot@assistant.timer", "assistant-deploy.timer", "assistant-health.timer"]
    assert f"systemctl enable {' '.join(timers)}" in host.systemctl()
    assert f"systemctl is-active --quiet {' '.join(timers)}" in host.systemctl()
    assert {path.name for path in host.units.iterdir()} == {
        path.name for path in (host.root / "current/systemd").iterdir()}


def test_a_running_deployer_reads_the_pin_of_a_newer_release_whose_config_it_cannot_validate(
    tmp_path: Path, settings: Settings, deployment: LiveSettings,
) -> None:
    document = test_agent_slot.config_document(settings, deployment)
    document["systemd"]["field_from_a_newer_release"] = True
    config = tmp_path / "config.yaml"
    _ = config.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="field_from_a_newer_release"):
        _ = Deployment.load(config)
    assert deploy.load_pin(config) == host_release.ReleasePin("1.2.3", "a" * 64, False)
