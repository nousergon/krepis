"""The host stores every trace that an agent's model calls leave, and deletes a file only once it is stored."""
from __future__ import annotations

import gzip
import io
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from botocore.exceptions import ClientError

from krepis.agent_slot import failure_page, live, slot, swap, traces
from krepis.agent_slot.settings import S3Prefix, UnitLimits
from tests import test_agent_slot as sample

settings = sample.settings
deployment = sample.deployment
candidate = sample.candidate
AGENT = sample.AGENT
PLACE = S3Prefix(bucket="example-traces", key_prefix="api/agents")
NOW = datetime(2028, 3, 2, 10, tzinfo=timezone.utc)
RELEASE = "c" * 64


def trace(number: int) -> bytes:
    span = {"traceId": f"{number:032x}", "spanId": "01" * 8, "name": "invoke_agent", "kind": 1}
    return gzip.compress(json.dumps({"scopeSpans": [{"scope": {"name": "agens"}, "spans": [span]}]}).encode() + b"\n")


class Store:
    """S3 as far as this needs it: a conditional put, a get, and the keys it refuses."""

    def __init__(self):
        self.objects, self.refused = {}, set()

    def put_object(self, *, Bucket, Key, Body, ContentType, IfNoneMatch=None):
        if any(part in Key for part in self.refused):
            raise ClientError({"Error": {"Code": "AccessDenied", "Message": "PRIVATE"}}, "PutObject")
        if IfNoneMatch and (Bucket, Key) in self.objects:
            raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "PutObject")
        self.objects[Bucket, Key] = Body

    def get_object(self, *, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Bucket, Key])}

    def traces(self):
        return sorted(key for bucket, key in self.objects if bucket == PLACE.bucket)


@pytest.fixture
def agent(settings, deployment):
    """A live release with a destination, its traces folder, and one hourly run of it."""
    root = Path(deployment.root)
    release = root / f"rel-{RELEASE}"
    release.mkdir(parents=True)
    swap.atomic_json(root / "pointer.json", {"current": f"rel:{RELEASE}", "previous": None, "pending": False})
    swap.atomic_json(release / traces.DESTINATION, PLACE.model_dump())
    folder = Path(deployment.state).parent / traces.FOLDER
    folder.mkdir(parents=True)
    store = Store()

    def write(number, day, body=None):
        path = folder / f"trace-{number}.jsonl.gz"
        path.write_bytes(trace(number) if body is None else body)
        at = datetime(2028, 3, day, 23, 59, 59, tzinfo=timezone.utc).timestamp()
        os.utime(path, (at, at))
        return path

    def run():
        status, line = traces.run(settings=settings, deployment=deployment, agent=AGENT, s3=store, now=NOW,
                                  build=lambda **fields: {**fields, "now": fields["now"].isoformat()})
        key = settings.bucket, settings.check_path(f"{traces.check_id(AGENT)}/latest.json")
        return status, line, json.loads(store.objects.pop(key)) if key in store.objects else None

    return SimpleNamespace(folder=folder, release=release, store=store, write=write, run=run)


def key(number: int, day: int) -> str:
    return f"api/agents/date=2028-03-0{day}/{number:032x}.jsonl.gz"


def test_good_traces_are_kept_on_the_host_or_stored_under_another_day(agent):
    for number, day in (1, 1), (2, 1), (3, 2):
        agent.write(number, day)
    unfinished = agent.folder / ".0102.tmp"
    unfinished.write_bytes(b"half")
    status, line, record = agent.run()
    assert (status, line["stored"], line["left"], record["status"]) == (0, 3, 0, "ok")
    assert agent.store.traces() == [key(1, 1), key(2, 1), key(3, 2)]
    assert agent.store.objects[PLACE.bucket, key(3, 2)] == trace(3)
    assert list(agent.folder.iterdir()) == [unfinished]


def test_a_trace_is_deleted_before_it_is_stored(agent):
    left = agent.write(1, 1)
    agent.write(2, 1)
    agent.store.refused = {f"{1:032x}"}
    status, line, record = agent.run()
    assert (status, record["status"], line["stored"]) == (0, "attention", 1)
    assert {"key": "first_reason", "detail": "ClientError"} in record["findings"] and "PRIVATE" not in json.dumps(record)
    assert left.exists()
    # The same bytes in the store count as stored: the run before stopped between storing and deleting.
    agent.store.refused = set()
    agent.store.objects[PLACE.bucket, key(1, 1)] = trace(1)
    assert agent.run()[2]["status"] == "ok" and not left.exists()


def test_an_invalid_file_stops_the_others_or_is_reported_as_well(agent):
    broken = agent.write(1, 1, b"no gzip")
    outside = agent.folder.parent / "outside"
    outside.write_bytes(trace(9))
    link = agent.folder / "trace-9.jsonl.gz"
    link.symlink_to(outside)
    agent.write(2, 1)
    _, line, record = agent.run()
    assert (line["stored"], line["left"], record["status"]) == (1, 2, "attention")
    assert {"key": "first_reason", "detail": "BadGzipFile"} in record["findings"]
    assert agent.store.traces() == [key(2, 1)] and broken.exists() and link.is_symlink() and outside.exists()


def test_a_release_without_traces_or_a_missing_folder_fails(agent):
    agent.folder.rmdir()
    status, line, record = agent.run()
    assert (status, line["stored"], record["status"]) == (0, 0, "ok")
    (agent.release / traces.DESTINATION).unlink()
    assert agent.run()[2]["status"] == "ok"


def test_a_folder_that_cannot_be_read_looks_healthy(agent):
    agent.folder.rmdir()
    agent.folder.symlink_to(agent.release)
    status, line, record = agent.run()
    assert (status, line["reason"], record) == (1, "traces_unread", None)


def test_the_bench_and_the_live_agent_share_a_folder_or_a_config_names_its_own(tmp_path):
    role = tmp_path / "role"
    role.mkdir()
    (role / "CONTEXT.md").write_text("brief")
    committed: dict[str, object] = {"state_path": "/var/lib/agent/state.db"}
    assert slot.pin_role(committed, role, traced=True)["traces_path"] == "/var/lib/agent/traces"
    assert slot.slot_config(committed, role, traced=True)["traces_path"] == f"{slot.SLOT_MOUNT}/state/traces"
    assert "traces_path" not in slot.pin_role(committed, role)
    for traced in (True, False):
        with pytest.raises(ValueError, match="traces_path"):
            slot.pin_role({**committed, "traces_path": "/elsewhere"}, role, traced=traced)
    for wrong in ({}, None, {**PLACE.model_dump(), "region": "x"}, {"bucket": "example-traces", "key_prefix": "/x"}):
        with pytest.raises(ValueError, match=r"live\.traces needs"):
            traces.destination({"live": {"traces": wrong}})


@pytest.fixture
def committed(candidate):
    """The candidate with `live.traces` in its manifest."""
    repo, _ = candidate
    folder = repo / "images" / AGENT
    (folder / "agent.yaml").write_text((folder / "agent.yaml").read_text() + f"live: {{traces: {json.dumps(PLACE.model_dump())}}}\n")
    (folder / "settings.json").write_text(json.dumps({"health_path": "/run/example/health.json",
                                                      "state_path": "/var/lib/agent/state.db"}))
    sample.git(repo, "add", ".")
    sample.git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "traces")
    sha = sample.git(repo, "rev-parse", "HEAD")
    release = sample.image.Release(id=sample.git(repo, "rev-parse", f"{sha}:images/{AGENT}"), pin=sample.PIN,
                                   role=sample.ROLE)
    return repo, sha, release


@pytest.mark.parametrize("refused", [False, True])
@pytest.mark.parametrize("code", [0, 1])
def test_a_bench_loses_its_traces_or_is_judged_by_them(committed, settings, tmp_path, capsys, refused, code):
    repo, sha, release = committed
    sample.git(repo, "update-ref", settings.ref, sha)
    store = Store()
    store.refused = {"api/"} if refused else set()

    def run(argv, *, timeout):
        if argv[0] == settings.cosign:
            return sample.cosign_ok(argv)
        if "run" in argv:
            binding = next(arg for arg in argv if arg.endswith(":/slot:rw,U"))
            directory = Path(binding.removeprefix("--volume=").split(":")[0])
            assert json.loads((directory / "config.json").read_text())["traces_path"] == "/slot/state/traces"
            (directory / "state/traces/trace-1.jsonl.gz").write_bytes(trace(1))
            events = json.loads((directory / "events.json").read_text())
            (directory / "results.json").write_text(json.dumps([
                {"event_id": e["event_id"], "status": "delivered", "reply": "Hello there.", "seconds": 1.5} for e in events]))
            return subprocess.CompletedProcess(argv, code, "", "")
        return subprocess.CompletedProcess(argv, 0, "", "")

    record = slot.slot_run(agent=AGENT, s3=store, repo=repo, state_dir=tmp_path / "bench", run=run, settings=settings,
                           cgroup="/test/containers", store_fn=lambda _: None, release_fn=lambda: release,
                           lock=sample.held, now=NOW)
    assert record["verdict"] == ("unknown" if code else "pass")
    assert len(store.traces()) == (0 if refused else 1)
    [line] = [json.loads(text) for text in capsys.readouterr().out.splitlines() if "agent_slot_traces" in text]
    assert (line["stored"], line["lost"]) == ((0, 1) if refused else (1, 0))


def test_a_live_release_does_not_know_where_its_traces_go(committed, settings, deployment, tmp_path, monkeypatch):
    repo, sha, release = committed
    Path(deployment.generator).touch()
    Path(deployment.root).mkdir()
    monkeypatch.setattr(live.pwd, "getpwnam", lambda _: SimpleNamespace(pw_uid=40, pw_gid=41))

    def run(argv, *, timeout):
        return subprocess.CompletedProcess(argv, 0, sample.DIGEST if "inspect" in argv else "", "")

    inputs = sample.context.stage(repo, sha, AGENT, tmp_path / "reference", settings.layout, role=sample.ROLE,
                                  digest=sample.DIGEST)["agent_inputs_sha256"]
    limited = deployment.model_copy(update={"limits": UnitLimits(memory_max=1 << 30, tasks_max=64)})
    runtime = live.BoxRuntime(Path(deployment.root), repo, agent=AGENT, settings=settings, deployment=limited, run=run)
    runtime.prepare({"ops_sha": sha, "image": sample.PIN.reference, "image_digest": sample.DIGEST,
                     "inputs_sha256": inputs}, release)
    staged = Path(deployment.root) / f"rel-{inputs}"
    assert json.loads((staged / traces.DESTINATION).read_text()) == PLACE.model_dump()
    assert json.loads((staged / "config.json").read_text())["traces_path"] == "/var/lib/agent/traces"


@pytest.mark.parametrize("enabled", [True, False])
def test_an_agent_gets_the_unit_without_the_setting_or_no_unit_with_it(committed, settings, deployment, tmp_path,
                                                                     enabled):
    from krepis.agent_slot.__main__ import main
    from krepis.agent_slot.deployment import Deployment

    repo, _, _ = committed
    release = tmp_path / "release.new"
    config = release / "config/config.yaml"
    (config.parent / AGENT).mkdir(parents=True)
    manifest = yaml.safe_load((repo / "images" / AGENT / "agent.yaml").read_text())
    (config.parent / AGENT / "agent.yaml").write_text(yaml.safe_dump(manifest if enabled else {**manifest, "live": {}}))
    document = sample.config_document(settings, deployment)
    document["deploy"]["source"]["config"] = "images/config.yaml"
    document["slot"]["state_root"] = "/var/lib/example-slot"
    document["live"][AGENT].update(root=f"/var/lib/example-agent/{AGENT}", state=f"/var/lib/example/{AGENT}/state.db")
    config.write_text(yaml.safe_dump(document))
    units = release / "systemd"
    assert main(["deploy", "--config", str(config), "--render", str(units)]) == 0
    base = f"agent-traces-{AGENT}"
    assert (f"{base}.timer" in Deployment.load(config).deploy.enable) is enabled
    folders = (release / "tmpfiles.d" / f"agent-{AGENT}.conf").read_text()
    account = deployment.account
    assert (f"d /var/lib/example/{AGENT}/traces 0700 {account} {account} -\n" in folders) is enabled
    assert len(list(units.glob(f"{base}.*"))) == (2 if enabled else 0)
    if enabled:
        assert "OnCalendar=hourly" in (units / f"{base}.timer").read_text()
        service = (units / f"{base}.service").read_text()
        assert "-m krepis.agent_slot.traces" in service and "failure_page traces" in service
        assert failure_page.identity(settings, {}, AGENT, "traces")[:2] == (base, 60)
