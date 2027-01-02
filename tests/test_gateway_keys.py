"""krepis.gateway_keys: what the model gateway would do without a right key."""
import hashlib
import io
import json
import os
import subprocess
import sys
import tomllib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError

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
    monkeypatch.setattr("krepis.host_identity._sts", lambda: client)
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


@pytest.fixture
def timer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ("runtime", "state"):
        folder = tmp_path / name
        folder.mkdir()
        monkeypatch.setenv(name.upper() + "_DIRECTORY", str(folder))
    plan = {"record": "s3://example/plan/current.json", "percent": 98, "hours": 153, "free": 50}
    plans = {"first": plan, "second": dict(plan, record="s3://example/other.json")}
    path = tmp_path / "keys.yaml"
    path.write_text(json.dumps(SETTINGS.model_dump() | {"plans": plans}))
    return path


NOW = datetime.now(timezone.utc).replace(microsecond=0)
START = NOW - timedelta(hours=26)


def meter(used: int, age: int = 0) -> dict[str, io.BytesIO]:
    body = {"utc": (NOW - timedelta(hours=age)).isoformat(), "weekly": {
        "week_start": START.isoformat(), "resets_at": (START + timedelta(days=7)).isoformat(), "used_percent": used}}
    return {"Body": io.BytesIO(json.dumps(body).encode())}


def test_a_second_run_forgets_or_rewrites_the_first_reading(aws: MagicMock, timer: Path) -> None:
    aws.get_object.side_effect = [meter(50, 2), meter(30), meter(62), meter(30)]
    assert gateway_keys.main(str(timer)) == 0
    state, = (timer.parent / "state").iterdir()
    before = state.stat()
    assert gateway_keys.main(str(timer)) == 0
    assert state.stat().st_ino == before.st_ino
    report = timer.parent / "runtime/plans.json"
    assert report.stat().st_mode & 0o777 == 0o644
    assert json.loads(report.read_text())["first"] == {
        "opens_at": int((START + timedelta(hours=56.25)).timestamp()),
        "until": int((NOW + timedelta(hours=6)).timestamp()), "full": False}


@pytest.mark.parametrize("bad", [
    meter(50, 7),
    meter(False),
    ClientError({"Error": {"Code": "AccessDenied", "Message": "sk-private"}}, "GetObject"),
    {"Body": io.BytesIO(b"sk-private")},
], ids=["stale", "boolean usage", "denied", "malformed"])
def test_a_failed_meter_stays_open_or_stops_other_plans_and_keys(
    bad: object, aws: MagicMock, timer: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime = timer.parent / "runtime"
    (runtime / "plans.json").write_text('{"first": {}}')
    aws.get_object.side_effect = [bad, meter(30)]
    assert gateway_keys.main(str(timer)) == 1
    assert (runtime / "openai").read_text() == "key of /x/openai"
    assert set(json.loads((runtime / "plans.json").read_text())) == {"second"}
    out = capsys.readouterr()
    assert '"name": "first"' in out.out and "sk-private" not in out.out + out.err


@pytest.mark.parametrize("broken", ['{"first": "sk-private"}', '{"first": {"week_start": 0, "reached": 0}}'])
def test_broken_moments_are_guessed_or_stop_the_keys(
    broken: str, aws: MagicMock, timer: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    aws.get_object.side_effect = [meter(50), meter(60)]
    assert gateway_keys.main(str(timer)) == 0
    state, = (timer.parent / "state").iterdir()
    state.write_text(broken)
    runtime = timer.parent / "runtime"
    (runtime / "openai").unlink()
    assert gateway_keys.main(str(timer)) == 1
    assert state.read_text() == broken
    assert (runtime / "openai").is_file() and json.loads((runtime / "plans.json").read_text()) == {}
    out = capsys.readouterr()
    assert '"name": "plans"' in out.out and "sk-private" not in out.out + out.err


def test_bad_plan_settings_stop_the_keys_or_show_the_rejected_value(
    aws: MagicMock, timer: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    timer.write_text(json.dumps(SETTINGS.model_dump() | {"plans": {"first": {"record": "sk-private"}}}))
    assert gateway_keys.main(str(timer)) == 1
    assert (timer.parent / "runtime/openai").read_text() == "key of /x/openai"
    out = capsys.readouterr()
    assert '"name": "plans"' in out.out and "sk-private" not in out.out + out.err


def test_keys_alone_need_state_or_s3(aws: MagicMock, timer: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STATE_DIRECTORY")
    timer.write_text(SETTINGS.model_dump_json(exclude={"plans"}))
    assert gateway_keys.main(str(timer)) == 0
    assert json.loads((timer.parent / "runtime/plans.json").read_text()) == {}
    aws.get_object.assert_not_called()


def test_the_gateway_does_not_need_the_old_router() -> None:
    modules = ("gateway_keys", "gateway_plans", "model_check", "edge_keys", "edge_secrets", "agent_slot.slot")
    barred = "import sys; sys.modules['krepis.router_host'] = None; import " + ", ".join(f"krepis.{name}" for name in modules)
    subprocess.run([sys.executable, "-c", barred], check=True)


@pytest.fixture
def brought(timer: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The folder as the timer leaves it, where asking for a secret or a token fails the test."""
    monkeypatch.setattr(gateway_keys, "ssm_secret", MagicMock(side_effect=AssertionError))
    monkeypatch.setattr(gateway_keys.requests, "post", MagicMock(side_effect=AssertionError))
    monkeypatch.delenv("RUNTIME_DIRECTORY")
    runtime = timer.parent / "runtime"
    for name in (*SETTINGS.keys, "callers.env"):
        (runtime / name).write_text("sk-private")
    until = int(NOW.timestamp())
    (runtime / "plans.json").write_text(json.dumps({"first": {"until": until}, "second": {"until": until - 1800}}))
    return runtime


def checked(timer: Path, folder: Path, capsys: pytest.CaptureFixture[str]) -> tuple[int, list[str]]:
    code = gateway_keys.main(str(timer), "--check", str(folder))
    out = capsys.readouterr()
    assert "sk-private" not in out.out + out.err
    line = json.loads(out.out)
    assert line == {"step": "gateway_keys_check", "outcome": "failed" if code else "ok", "problems": line["problems"]}
    return code, line["problems"]


def test_a_current_folder_stops_a_deploy_or_the_check_writes_to_it(
    brought: Path, timer: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = {file.name: file.stat() for file in brought.iterdir()}
    assert checked(timer, brought, capsys) == (0, [])
    assert {file.name: file.stat().st_mtime_ns for file in brought.iterdir()} == {
        name: file.st_mtime_ns for name, file in before.items()}


def test_a_key_that_the_timer_no_longer_brings_passes_a_deploy(
    brought: Path, timer: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old = (NOW - timedelta(minutes=10)).timestamp()
    os.utime(brought / "openai", (old, old))
    assert checked(timer, brought, capsys) == (1, ["openai: older than 8 minutes"])
    (brought / "deepinfra").write_text("")
    (brought / "anthropic").unlink()
    (brought / "callers.env").unlink()
    (brought / "callers.env").mkdir()
    assert checked(timer, brought, capsys) == (1, [
        "openai: older than 8 minutes", "deepinfra: empty", "anthropic: FileNotFoundError", "callers.env: not a file"])


@pytest.mark.parametrize(("plans", "problems"), [
    (None, ["plans.json: FileNotFoundError"]),
    ("sk-private", ["plans.json: JSONDecodeError"]),
    ('["sk-private"]', ["plans.json: not an object"]),
    ({"first": {"until": int(NOW.timestamp()) - 3600}}, ["plan first: out of date", "plan second: no time until which it holds"]),
    ({"first": {"until": "sk-private"}, "second": {"until": True}},
     ["plan first: no time until which it holds", "plan second: no time until which it holds"]),
], ids=["missing", "unreadable", "a list", "old and absent", "no whole number"])
def test_a_plan_without_a_current_standing_passes_a_deploy(
    brought: Path, timer: Path, capsys: pytest.CaptureFixture[str], plans: object, problems: list[str]
) -> None:
    (brought / "plans.json").unlink()
    if plans is not None:
        (brought / "plans.json").write_text(plans if isinstance(plans, str) else json.dumps(plans))
    assert checked(timer, brought, capsys) == (1, problems)


def test_settings_that_cannot_be_read_pass_a_deploy_or_crash_the_check(
    brought: Path, timer: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    timer.write_text(json.dumps(SETTINGS.model_dump() | {"plans": {"first": {"record": "sk-private"}}}))
    code, (problem,) = checked(timer, brought, capsys)
    assert code == 1 and problem.startswith("plans in the settings: ValidationError")
    timer.write_text("keys: {openai: sk-private")
    code, (problem,) = checked(timer, brought, capsys)
    assert code == 1 and problem.startswith("settings: ")
