"""krepis.gateway_keys: what the model gateway would do without a right key."""
import hashlib
import sys
import tomllib
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from krepis import gateway_keys

SETTINGS = gateway_keys.Settings.model_validate({
    "region": "us-east-1",
    "keys": {"openai": "/x/openai", "deepinfra": "/x/deepinfra", "anthropic": {
        "address": "https://a.example/v1/oauth/token", "audience": "https://a.example", "ids": {"federation_rule_id": "rule"}}},
    "callers": {"SHIPRU": "/x/shipru"},
})


@pytest.fixture
def aws(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    client.get_parameter.side_effect = lambda Name, WithDecryption: {"Parameter": {"Value": f"key of {Name}\n"}}
    client.get_web_identity_token.return_value = {"WebIdentityToken": "proof"}
    monkeypatch.setitem(sys.modules, "litellm", None)  # the job's own packages have none
    monkeypatch.setattr("boto3.client", lambda service, region_name: client)
    monkeypatch.setattr("krepis.router_host.identity._sts", lambda: client)
    answer = MagicMock(json=lambda: {"access_token": "token"})
    client.post = MagicMock(return_value=answer)
    monkeypatch.setattr(gateway_keys.requests, "post", client.post)
    return client


def test_a_provider_or_a_caller_gets_a_wrong_key(aws: MagicMock, tmp_path: Path) -> None:
    assert gateway_keys.bring(SETTINGS, tmp_path) == 0
    assert {file.name: file.read_text() for file in tmp_path.iterdir()} == {
        "openai": "key of /x/openai", "deepinfra": "key of /x/deepinfra", "anthropic": "token",
        "callers.env": f"SHIPRU=sha256:{hashlib.sha256(b'sk-key of /x/shipru').hexdigest()}",
    }
    assert all(file.stat().st_mode & 0o777 == 0o600 for file in tmp_path.iterdir())
    assert aws.post.call_args.kwargs["json"] == {
        "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer", "assertion": "proof", "federation_rule_id": "rule"}


def test_one_failed_key_takes_the_others_or_its_old_file_or_shows_itself(
    aws: MagicMock, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ("openai", "callers.env"):
        (tmp_path / name).write_text("old")

    def read(Name: str, WithDecryption: bool) -> dict[str, dict[str, str]]:
        if Name == "/x/openai":
            raise RuntimeError("sk-the-key")
        return {"Parameter": {"Value": " " if Name == "/x/shipru" else "new"}}

    aws.get_parameter.side_effect = read
    assert gateway_keys.bring(SETTINGS, tmp_path) == 1
    assert {file.name: file.read_text() for file in tmp_path.iterdir()} == {
        "openai": "old", "deepinfra": "new", "anthropic": "token", "callers.env": "old"}
    said = capsys.readouterr().out
    assert '"name": "openai", "outcome": "failed", "why": "RuntimeError' in said and "sk-the-key" not in said


def test_a_broken_settings_file_is_quoted_in_the_log(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "keys.yaml").write_text("keys: {openai: sk-the-key")
    assert gateway_keys.main(str(tmp_path / "keys.yaml")) == 1
    out = capsys.readouterr()
    assert '"name": "settings", "outcome": "failed"' in out.out and "sk-the-key" not in out.out + out.err


def test_a_rule_of_ours_changes_for_one_scan_only() -> None:
    """Until LiteLLM goes its scan reads the same patterns in gitleaks' format, which Kingfisher refuses."""
    root = Path(__file__).parents[1]
    today, gateway = (
        {rule["id"]: rule["regex"].removeprefix("(?m)") for rule in tomllib.loads((root / path).read_text())["rules"]}
        for path in ("src/krepis/dlp_config/gitleaks-custom.toml", "router/rules.toml"))
    assert {name: gateway.get(name) for name in today} == today


def test_the_scan_can_not_read_how_a_plan_stands_or_a_plan_without_a_meter_is_quiet(
    aws: MagicMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RUNTIME_DIRECTORY", str(tmp_path))
    monkeypatch.setenv("STATE_DIRECTORY", str(tmp_path / "kept"))
    monkeypatch.setattr(gateway_keys, "s3", lambda: MagicMock(get_object=MagicMock(side_effect=OSError("no such object"))))
    settings = tmp_path / "keys.yaml"
    settings.write_text("{region: r, keys: {}, callers: {}, plans: {claude-plan: {record: 's3:" + "//example/a', percent: 98, hours: 153}}}")
    assert gateway_keys.main(str(settings)) == 1
    said = tmp_path / "plans.json"
    assert (said.read_text(), said.stat().st_mode & 0o777) == ('{"claude-plan": {"open": null}}', 0o644)
    assert '"name": "claude-plan", "outcome": "failed"' in capsys.readouterr().out
