"""The command against moto's S3 through real boto3, which signs, parses and raises as in production."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import boto3
import pytest
import yaml
from botocore.awsrequest import AWSResponse
from botocore.exceptions import ClientError, ConnectTimeoutError
from moto import mock_aws

from krepis import publish_llm_model_registry as mod

FIXTURES = Path(__file__).parent / "fixtures"
SETTINGS = FIXTURES / "publisher-settings.json"
BUCKET, KEY, CHECK_KEY = "fixture-bucket", "registry.yaml", "checks/latest.json"
PUBLIC = "# kept: \u00e9\n" + (FIXTURES / "registry.yaml").read_text()
PRIVATE = (FIXTURES / "private-sections.yaml").read_text()
NATIVE, AGENT = PRIVATE[:PRIVATE.index("agent_registry")], PRIVATE[PRIVATE.index("agent_registry"):]


class Killed(BaseException):
    """The process dies here."""


class Raw(BytesIO):
    def stream(self, *_args, **_kwargs):
        yield self.read()


def answer(status: int, body: bytes = b"", length: int | None = None) -> AWSResponse:
    return AWSResponse("https://s3", status, {"Content-Length": str(len(body) if length is None else length)}, Raw(body))


DENIED = ClientError({"Error": {"Code": "AccessDenied", "Message": "LEAKED"},
                      "ResponseMetadata": {"HTTPStatusCode": 403}}, "LEAKED")


class Publisher:
    """``nousergon_lib.fleet_check_result``'s contract: a failed write is swallowed and gives None."""

    def __init__(self, s3):
        self.s3 = s3
        self.written = []

    def build(self, **fields):
        return {**fields, "ran_at": datetime.now(timezone.utc).isoformat()}

    def emit(self, envelope, *, dry_run):
        if dry_run:
            return None
        try:
            self.s3().put_object(Bucket=BUCKET, Key=CHECK_KEY, Body=json.dumps(envelope).encode())
        except Exception:
            return None
        self.written.append(envelope)
        return f"s3://{BUCKET}/{CHECK_KEY}"


@pytest.fixture
def world(monkeypatch, tmp_path):
    """``faults`` maps (operation, key, nth call) to an answer, an exception or a side effect.

    An answer replaces only what the caller sees: moto still acts. So a write is failed with an exception.
    """
    monkeypatch.setenv("AWS_MAX_ATTEMPTS", "1")
    with mock_aws():
        real = boto3.client
        bucket = real("s3", region_name="us-east-1")
        bucket.create_bucket(Bucket=BUCKET)

        class World:
            source = tmp_path / "source.yaml"

            def client(self, _service="s3"):
                client = real("s3", region_name="us-east-1")
                client.meta.events.register_first("before-send.s3", self.send)
                return client

            def send(self, request, event_name, **_):
                call = (event_name.rsplit(".", 1)[1], CHECK_KEY if CHECK_KEY in request.url else KEY)
                seen = self.calls[call] = self.calls.get(call, 0) + 1
                fault = self.faults.get((*call, seen))
                if isinstance(fault, BaseException):
                    raise fault
                return fault() if callable(fault) else fault

            def put(self, body, key=KEY):
                bucket.put_object(Bucket=BUCKET, Key=key, Body=body)

            def get(self, key=KEY):
                listed = bucket.list_objects_v2(Bucket=BUCKET, Prefix=key).get("Contents")
                return bucket.get_object(Bucket=BUCKET, Key=key)["Body"].read() if listed else None

            def check(self):
                return json.loads(self.get(CHECK_KEY) or "null")

            def run(self, event="push", *more):
                self.calls = {}
                return mod.main(["--settings", str(SETTINGS), "--registry", str(self.source), "--event-name", event, *more])

        it = World()
        it.faults, it.calls = {}, {}
        it.source.write_text(PUBLIC + NATIVE + AGENT, encoding="utf-8")
        it.publisher = Publisher(it.client)
        monkeypatch.setattr(mod.boto3, "client", it.client)
        monkeypatch.setattr(mod, "_publisher", lambda: it.publisher)
        yield it


@pytest.mark.parametrize("event", ["push", "schedule", "workflow_dispatch"])
def test_an_object_that_is_already_right_is_still_recorded_so_the_check_does_not_go_stale(world, event):
    world.put(PUBLIC.encode())
    assert world.run(event) == 0
    assert world.check()["status"] == "ok"
    assert [row["key"] for row in world.check()["findings"]] == ["fixture"]


@pytest.mark.parametrize("text", [PUBLIC + NATIVE + AGENT, NATIVE + PUBLIC + AGENT, AGENT + NATIVE + PUBLIC])
def test_a_private_section_never_reaches_the_published_object_wherever_it_stands(world, text):
    world.source.write_text(text, encoding="utf-8")
    assert world.run() == 0
    assert b"LEAKED" not in world.get()
    assert yaml.safe_load(world.get()) == yaml.safe_load(PUBLIC)


def test_the_published_bytes_are_the_sources_own_so_a_yaml_release_cannot_look_like_drift(world):
    assert world.run() == 0
    assert world.get() == PUBLIC.encode()


NATIVE_ROW = "models:\n  - {id: native-row, execution_transport: native}\n"
REFUSED = {
    "empty": "",
    "not a mapping": "- LEAKED\n",
    "not YAML": PUBLIC + "LEAKED: [\n" + NATIVE + AGENT,
    "truncated": PUBLIC,
    "misspelled private section": PUBLIC + NATIVE.replace("native_registry", "native_registy") + AGENT,
    "invalid agents": PUBLIC + NATIVE + AGENT.replace("kind: agent", "kind: LEAKED"),
    "repeated key": PUBLIC + "schema_version: 2\n" + NATIVE + AGENT,
    "no API models": "schema_version: 1\n" + NATIVE + AGENT,
    "models of the wrong type": "models: 7\n" + NATIVE + AGENT,
    "native row among the API models": PUBLIC.replace("models:\n", NATIVE_ROW, 1) + NATIVE + AGENT,
    "flow style, which cannot be cut": json.dumps(yaml.safe_load(PUBLIC + NATIVE + AGENT)),
    "explicit key, which cannot be cut": PUBLIC + "? native_registry\n: {schema_version: 1}\n" + AGENT,
    "a private anchor used by a public section": "native_registry: {models: &m []}\nextra: *m\n" + PUBLIC + AGENT,
}


@pytest.mark.parametrize("text", REFUSED.values(), ids=REFUSED)
def test_a_refused_source_leaves_the_old_copy_and_turns_the_check_red(world, capfd, text):
    assert world.run() == 0
    world.source.write_text(text, encoding="utf-8")
    assert world.run() == 2
    assert world.get() == PUBLIC.encode()
    assert world.check()["status"] == "error"
    assert "left as it was" in world.check()["summary"]
    assert "LEAKED" not in json.dumps(world.check()) + "".join(capfd.readouterr())


def test_a_source_file_that_is_missing_or_not_text_is_refused_and_recorded(world):
    world.source.write_bytes(b"\xff\xfe")
    assert world.run() == 2
    world.source.unlink()
    assert world.run() == 2
    assert world.check()["status"] == "error"


@pytest.mark.parametrize("fault", [DENIED, ConnectTimeoutError(endpoint_url="https://LEAKED")], ids=["denied", "timeout"])
def test_a_failed_upload_leaves_the_old_copy_and_turns_the_check_red(world, capfd, fault):
    world.put(b"old")
    world.faults = {("PutObject", KEY, 1): fault}
    assert world.run() == 1
    assert world.get() == b"old"
    assert world.check()["status"] == "error"
    assert "The fixture registry is stale" in world.check()["summary"]
    assert "LEAKED" not in json.dumps(world.check()) + "".join(capfd.readouterr())


def test_a_run_that_could_not_upload_is_red_even_when_the_copy_is_right(world):
    world.put(PUBLIC.encode())
    world.faults = {("PutObject", KEY, 1): DENIED}
    assert world.run() == 1
    assert "could not upload" in world.check()["summary"]
    assert "HTTP 403" in world.check()["findings"][0]["detail"]


@pytest.mark.parametrize("fault", [DENIED, answer(200, PUBLIC.encode()[:50], len(PUBLIC.encode())), answer(200, b"other")],
                         ids=["denied", "cut off", "different"])
def test_a_read_back_that_is_not_the_whole_source_is_never_ok(world, fault):
    world.faults = {("GetObject", KEY, 2): fault}
    assert world.run() == 1
    assert world.check()["status"] == "error"


@pytest.mark.parametrize("before", [None, b"edited by hand"], ids=["absent", "different"])
def test_a_scheduled_run_repairs_the_copy_and_reports_that_no_push_run_had(world, before):
    if before:
        world.put(before)
    assert world.run("schedule") == 1
    assert world.get() == PUBLIC.encode()
    assert world.check()["status"] == "error"
    assert "no push run" in world.check()["summary"]


def test_a_scheduled_run_killed_after_its_repair_has_already_reported_the_fault(world):
    world.put(b"edited by hand")
    world.faults = {("GetObject", KEY, 2): Killed()}
    with pytest.raises(Killed):
        world.run("schedule")
    assert world.get() == PUBLIC.encode()
    assert world.check()["status"] == "error"


@pytest.mark.parametrize("step", [("PutObject", KEY, 1), ("GetObject", KEY, 2), ("PutObject", CHECK_KEY, 1)],
                         ids=["at the upload", "before the read-back", "before the record"])
def test_a_run_killed_at_any_step_records_nothing_as_ok_and_a_rerun_completes_it(world, step):
    world.put(b"old")
    world.faults = {step: Killed()}
    with pytest.raises(Killed):
        world.run()
    assert world.check() is None
    world.faults = {}
    assert world.run() == 0
    assert (world.get(), world.check()["status"]) == (PUBLIC.encode(), "ok")


def test_of_two_overlapping_runs_the_one_whose_copy_was_replaced_is_red(world):
    world.faults = {("GetObject", KEY, 2): lambda: world.put(b"the other run's registry")}
    assert world.run() == 1
    assert world.check()["status"] == "error"


@pytest.mark.parametrize("fault", [
    {("PutObject", CHECK_KEY, 1): DENIED},
    {("GetObject", CHECK_KEY, 1): DENIED},
    {("GetObject", CHECK_KEY, 1): answer(200, b'{"ran_at": "another run"}')},
], ids=["not written", "not readable", "another run's"])
def test_a_check_that_was_not_stored_fails_the_run_so_an_old_ok_is_not_trusted(world, fault):
    world.faults = fault
    assert world.run() == 1


def test_missing_credentials_fail_the_run_without_a_traceback(world, capfd):
    with pytest.MonkeyPatch.context() as patch:  # undone before moto takes its own credentials away
        for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE"):
            patch.delenv(name, raising=False)
        patch.setenv("AWS_EC2_METADATA_DISABLED", "true")
        for name in ("AWS_SHARED_CREDENTIALS_FILE", "AWS_CONFIG_FILE"):
            patch.setenv(name, "/dev/null")
        patch.setattr(mod.boto3, "client", lambda _service: boto3.session.Session().client("s3"))
        world.publisher.s3 = lambda: mod.boto3.client("s3")
        assert world.run() == 1
    printed = "".join(capfd.readouterr())
    assert "NoCredentialsError" in printed
    assert "Traceback" not in printed


def test_a_client_that_cannot_be_made_is_reported_by_type_only(world, monkeypatch, capfd):
    def refuse(_service):
        raise ValueError("LEAKED")

    monkeypatch.setattr(mod.boto3, "client", refuse)
    assert world.run() == 1
    printed = "".join(capfd.readouterr())
    assert "ValueError" in printed
    assert "LEAKED" not in printed


def test_a_dry_run_grades_the_source_and_touches_nothing(world):
    assert world.run("push", "--dry-run") == 0
    world.source.write_text("LEAKED")
    assert world.run("push", "--dry-run") == 2
    assert world.calls == {}


VALID = json.loads(SETTINGS.read_text())


@pytest.mark.parametrize("text", [
    "", "[]", "{", json.dumps({**VALID, "LEAKED": 1}), json.dumps({**VALID, "consumers": {}}),
    json.dumps({**VALID, "check_id": "LEAKED/check"}), json.dumps({**VALID, "registry_uri": "s3://LEAKED/key/"}),
    json.dumps(VALID)[:-1] + ', "label": "LEAKED"}',
], ids=["empty", "list", "cut off", "unknown field", "no readers", "nested check id", "prefix", "repeated key"])
def test_unusable_settings_stop_the_run_before_it_publishes(world, tmp_path, capfd, text):
    settings = tmp_path / "settings.json"
    settings.write_text(text)
    with pytest.raises(SystemExit) as stopped:
        mod.main(["--settings", str(settings), "--registry", str(world.source), "--event-name", "push"])
    assert stopped.value.code == 2
    assert world.get() is None
    assert "LEAKED" not in "".join(capfd.readouterr())
