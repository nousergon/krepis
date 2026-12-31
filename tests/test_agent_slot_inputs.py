"""Records an agent judges from, copied in by the host: atomic copies, a failed record keeps the last good one."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from krepis.agent_slot import failure_page, fetch_inputs, live
from krepis.agent_slot.settings import InputSettings, PageSource, Settings
from tests import test_agent_slot
from tests.test_agent_slot_state_backup import NOW, ClientError, Store, build

deployment = test_agent_slot.deployment
settings = test_agent_slot.settings

INPUTS = InputSettings(bucket="example-records", check_id="sample_inputs", label="Sample agent records",
                       files={"tool-a.json": "ops/checks/tool-a/latest.json",
                              "tool-b.json": "ops/checks/tool-b/latest.json"})


class Missing(Store):
    def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
        if Key.endswith("tool-b/latest.json"):
            raise ClientError("NoSuchKey")
        return super().get_object(Bucket=Bucket, Key=Key)


def run(settings: Settings, deployment: live.LiveSettings, s3: Store,
        inputs: InputSettings = INPUTS) -> tuple[int, dict[str, object]]:
    return fetch_inputs.run(settings=settings, agent="assistant", deployment=deployment, inputs=inputs, s3=s3,
                            build=build, now=NOW)


def test_records_are_copied_where_the_sandbox_reads_them_and_a_missing_one_keeps_the_last_copy(
        settings: Settings, deployment: live.LiveSettings) -> None:
    s3 = Store()
    s3.objects[INPUTS.bucket, "ops/checks/tool-a/latest.json"] = b'{"a": 1}'
    s3.objects[INPUTS.bucket, "ops/checks/tool-b/latest.json"] = b'{"b": 1}'
    assert run(settings, deployment, s3)[0] == 0
    folder = Path(deployment.state).parent / "inputs"
    assert (folder / "tool-b.json").read_bytes() == b'{"b": 1}'
    assert (folder / "tool-a.json").stat().st_mode & 0o777 == 0o644
    envelope = json.loads(s3.objects[settings.bucket, settings.check_path(f"{INPUTS.check_id}/latest.json")])
    assert envelope["status"] == "ok"

    missing = Missing()
    missing.objects[INPUTS.bucket, "ops/checks/tool-a/latest.json"] = b'{"a": 2}'
    status, line = run(settings, deployment, missing)
    assert status == 1 and line["failed"] == [{"key": "ops/checks/tool-b/latest.json", "reason": "read_failed",
                                               "error_code": "NoSuchKey"}]
    assert (folder / "tool-a.json").read_bytes() == b'{"a": 2}'
    assert (folder / "tool-b.json").read_bytes() == b'{"b": 1}'
    assert not [p for p in folder.iterdir() if p.name.startswith(".fetch-")]
    envelope = json.loads(missing.objects[settings.bucket, settings.check_path(f"{INPUTS.check_id}/latest.json")])
    assert envelope["status"] == "error"


def test_a_file_with_its_own_bucket_is_not_read_from_the_shared_one(
        settings: Settings, deployment: live.LiveSettings) -> None:
    inputs = InputSettings.model_validate({**INPUTS.model_dump(), "files": {
        "shared.json": "record.json", "other.json": {"bucket": "other-records", "key": "record.json"}}})
    s3 = Store()
    s3.objects[inputs.bucket, "record.json"] = b"shared"
    s3.objects["other-records", "record.json"] = b"other"
    assert run(settings, deployment, s3, inputs)[0] == 0
    folder = Path(deployment.state).parent / "inputs"
    assert (folder / "shared.json").read_bytes() == b"shared"
    assert (folder / "other.json").read_bytes() == b"other"
    with pytest.raises(ValueError, match="need a bucket"):
        InputSettings.model_validate(inputs.model_dump(exclude={"bucket"}))


REPORT = InputSettings.model_validate({
    "check_id": INPUTS.check_id, "label": INPUTS.label,
    "files": {"summary.json": {"bucket": "other-records", "key": "reports/{newest}/summary.json"}}})


class Reports(Store):
    def __init__(self, days: int = 3) -> None:
        super().__init__()
        self.folders = [f"reports/2025-01-{day:02}/" for day in range(1, days + 1)]
        self.reads: list[str] = []

    def list_objects_v2(self, *, Bucket: str, Prefix: str, Delimiter: str,
                        ContinuationToken: str | None = None) -> dict[str, object]:
        assert (Bucket, Prefix, Delimiter) == ("other-records", "reports/", "/")
        if ContinuationToken is None:
            return {"CommonPrefixes": [{"Prefix": folder} for folder in self.folders[:2]],
                    "IsTruncated": True, "NextContinuationToken": "more"}
        assert ContinuationToken == "more"
        folders = self.folders[2:] + ["reports/2025-02-30/", "reports/latest/"]
        return {"CommonPrefixes": [{"Prefix": folder} for folder in folders], "IsTruncated": False}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
        self.reads.append(Key)
        if self.fail:
            raise ClientError(self.fail)
        if (Bucket, Key) not in self.objects:
            raise ClientError("NoSuchKey")
        return super().get_object(Bucket=Bucket, Key=Key)


def test_newest_report_on_the_second_page_is_copied_and_named(
        settings: Settings, deployment: live.LiveSettings) -> None:
    s3 = Reports()
    for folder in s3.folders:
        s3.objects["other-records", folder + "summary.json"] = folder.encode()
    status, line = run(settings, deployment, s3, REPORT)
    newest = "reports/2025-01-03/summary.json"
    assert status == 0 and line["copied_keys"] == s3.reads == [newest]
    assert (Path(deployment.state).parent / "inputs/summary.json").read_bytes() == s3.folders[-1].encode()
    envelope = json.loads(s3.objects[settings.bucket, settings.check_path(f"{REPORT.check_id}/latest.json")])
    assert envelope["findings"][0]["key"] == newest


def test_newest_daily_file_on_the_second_page_is_copied_and_named(
        settings: Settings, deployment: live.LiveSettings) -> None:
    class Books(Reports):
        def list_objects_v2(self, *, Bucket: str, Prefix: str, Delimiter: str,
                            ContinuationToken: str | None = None) -> dict[str, object]:
            assert (Bucket, Prefix, Delimiter) == ("other-records", "books/", "/")
            if ContinuationToken is None:
                return {"Contents": [{"Key": listed[0]}], "IsTruncated": True, "NextContinuationToken": "more"}
            assert ContinuationToken == "more"
            return {"Contents": [{"Key": key} for key in listed[1:]], "IsTruncated": False}

    inputs = InputSettings(bucket="other-records", check_id=REPORT.check_id, label=REPORT.label,
                           files={"day.json": "books/{newest}.json"})
    s3 = Books()
    newest = "books/2025-01-03.json"
    listed = ["books/2025-01-02.json", newest, "books/2025-02-30.json", "books/latest.json"]
    for key in listed:
        s3.objects[inputs.bucket, key] = key.encode()
    status, line = run(settings, deployment, s3, inputs)
    assert status == 0 and line["copied_keys"] == s3.reads == [newest]
    copy = Path(deployment.state).parent / "inputs/day.json"
    assert copy.read_bytes() == newest.encode()
    envelope = json.loads(s3.objects[settings.bucket, settings.check_path(f"{inputs.check_id}/latest.json")])
    assert envelope["findings"][0]["key"] == newest

    # A file that disappeared after listing must not be replaced by an older day.
    del s3.objects[inputs.bucket, newest]
    s3.reads.clear()
    status, line = run(settings, deployment, s3, inputs)
    assert status == 1 and s3.reads == [newest]
    assert line["failed"] == [{"key": "books/{newest}.json", "reason": "read_failed", "error_code": "NoSuchKey"}]

    del listed[:2]
    status, line = run(settings, deployment, s3, inputs)
    assert status == 1 and line["failed"] == [{"key": "books/{newest}.json", "reason": "no_dated_record"}]
    assert copy.read_bytes() == newest.encode()


def test_unwritten_report_falls_back_but_five_misses_keep_the_last_copy(
        settings: Settings, deployment: live.LiveSettings) -> None:
    s3 = Reports(6)
    keys = [folder + "summary.json" for folder in reversed(s3.folders)]
    inputs = InputSettings(bucket="other-records", check_id=REPORT.check_id, label=REPORT.label,
                           files={"summary.json": "reports/{newest}/summary.json"})
    s3.objects[inputs.bucket, keys[1]] = b"good"
    s3.objects[inputs.bucket, keys[-1]] = b"too old"
    status, line = run(settings, deployment, s3, inputs)
    assert status == 0 and s3.reads == keys[:2]
    assert line["copied_keys"] == [keys[1]]
    envelope = json.loads(s3.objects[settings.bucket, settings.check_path(f"{inputs.check_id}/latest.json")])
    assert envelope["findings"][0]["key"] == keys[1]
    s3.reads.clear()
    del s3.objects[inputs.bucket, keys[1]]
    status, line = run(settings, deployment, s3, inputs)
    assert status == 1 and s3.reads == keys[:5]
    assert line["failed"] == [{"key": "reports/{newest}/summary.json", "reason": "no_dated_record"}]
    assert (Path(deployment.state).parent / "inputs/summary.json").read_bytes() == b"good"


def test_a_short_report_body_keeps_the_last_copy_without_trying_older_dates(
        settings: Settings, deployment: live.LiveSettings) -> None:
    class Truncated(Reports):
        def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
            return {**super().get_object(Bucket=Bucket, Key=Key), "ContentLength": 4}

    s3 = Truncated()
    newest = "reports/2025-01-03/summary.json"
    s3.objects["other-records", newest] = b"good"
    assert run(settings, deployment, s3, REPORT)[0] == 0
    s3.reads.clear()
    s3.objects["other-records", newest] = b"pa"
    status, line = run(settings, deployment, s3, REPORT)
    assert status == 1 and s3.reads == [newest] and line["copied_keys"] == []
    assert (Path(deployment.state).parent / "inputs/summary.json").read_bytes() == b"good"


def test_an_incomplete_listing_never_copies_from_the_first_page(
        settings: Settings, deployment: live.LiveSettings) -> None:
    class Interrupted(Reports):
        def list_objects_v2(self, **kwargs: str) -> dict[str, object]:
            if "ContinuationToken" in kwargs:
                raise ClientError("SlowDown")
            return super().list_objects_v2(**kwargs)

    s3 = Interrupted()
    status, line = run(settings, deployment, s3, REPORT)
    assert status == 1 and not s3.reads
    assert line["failed"] == [{"key": "reports/{newest}/summary.json", "reason": "read_failed",
                               "error_code": "SlowDown"}]


def test_access_denied_on_newest_report_never_reads_an_older_one(
        settings: Settings, deployment: live.LiveSettings) -> None:
    s3 = Reports()
    s3.fail = "AccessDenied"
    status, line = run(settings, deployment, s3, REPORT)
    assert status == 1 and s3.reads == ["reports/2025-01-03/summary.json"]
    assert line["failed"] == [{"key": "reports/{newest}/summary.json", "reason": "read_failed",
                               "error_code": "AccessDenied"}]


@pytest.mark.parametrize("key", ["{latest}/a", "{newest}/{newest}/a", "x{newest}/a", "a/{newest}", "a}",
                                 "x{newest}.json", "{newest}.csv", "{newest}/{newest}.json"])
def test_bad_placeholders_are_never_treated_as_literal_keys(key: str) -> None:
    for source in (key, {"bucket": "other-records", "key": key}):
        with pytest.raises(ValueError):
            InputSettings.model_validate({**INPUTS.model_dump(), "files": {"record.json": source}})


def test_input_units_render_only_when_configured(tmp_path: Path, settings: Settings,
                                                 deployment: live.LiveSettings) -> None:
    from krepis.agent_slot.deployment import Deployment
    from krepis.agent_slot.render import render

    names: list[set[str]] = []
    for on in (False, True):
        document = test_agent_slot.config_document(settings, deployment)
        document["slot"]["state_root"] = "/var/lib/example-slot"
        document["live"][test_agent_slot.AGENT]["root"] = "/var/lib/example-agent/assistant"
        if on:
            document["live"][test_agent_slot.AGENT]["inputs"] = INPUTS.model_dump()
        output = tmp_path / str(on)
        render(Deployment.model_validate(yaml.safe_load(yaml.safe_dump(document))), output)
        names.append({path.name for path in output.iterdir()})
    assert names[1] - names[0] == {"assistant-inputs.service", "assistant-inputs.timer"}
    timer = (tmp_path / "True" / "assistant-inputs.timer").read_text().splitlines()
    assert {"OnCalendar=*:0/15", "X-DeadManStaleness=45m", "Unit=assistant-inputs.service"} <= set(timer)
    # A failed copy pages under the run's own check id and cadence.
    assert failure_page.identity(settings, {"assistant": deployment.model_copy(update={"inputs": INPUTS})},
                                 "assistant", "inputs") == ("sample_inputs", 15, "Sample agent records")


def test_listed_pages_are_copied_as_text_and_a_page_no_longer_listed_is_removed(
        settings: Settings, deployment: live.LiveSettings) -> None:
    index = "http://127.0.0.1:5190/next/text"
    inputs = InputSettings(check_id="sample_inputs", label="Sample agent records",
                           pages=PageSource(index=index, folder="console"))
    served = {index: b"home\nruns\n", f"{index}/home": b"# Home", f"{index}/runs": b"# Runs"}

    def fetch(url: str) -> bytes:
        if url not in served:
            raise OSError("refused")
        return served[url]

    def once(store: Store) -> tuple[int, dict[str, object]]:
        return fetch_inputs.run(settings=settings, agent="assistant", deployment=deployment, inputs=inputs,
                                s3=store, build=build, now=NOW, fetch=fetch)

    status, line = once(Store())
    assert status == 0 and line["copied_keys"] == []
    pages = Path(deployment.state).parent / "inputs" / "console"
    assert sorted(p.name for p in pages.iterdir()) == ["home.txt", "runs.txt"]
    served[index] = b"home\n"
    served[f"{index}/home"] = b"# Home v2"
    assert once(Store())[0] == 0
    assert [p.name for p in pages.iterdir()] == ["home.txt"] and (pages / "home.txt").read_bytes() == b"# Home v2"
    # A broken, empty or repeated index, or a name that could leave the folder, keeps every last copy and fails.
    for body in (None, b"../etc\n", b"", b" \n", b"home\nhome\n"):
        if body is None:
            served.pop(index, None)
        else:
            served[index] = body
        status, line = once(Store())
        assert status == 1 and line["copied"] == 0
        assert (pages / "home.txt").read_bytes() == b"# Home v2"


def test_a_page_redirect_is_refused_never_followed(monkeypatch) -> None:
    import http.server
    import threading
    import urllib.error


    class Redirect(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - the server's hook name
            self.send_response(302)
            self.send_header("Location", "http://example.com/latest/")
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    # An ambient proxy is ignored too: the request goes straight to the named loopback port.
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    try:
        with pytest.raises(urllib.error.HTTPError) as refused:
            fetch_inputs.http_get(f"http://127.0.0.1:{server.server_port}/next/text")
        assert refused.value.code == 302
    finally:
        server.shutdown()


def test_a_page_index_must_be_a_plain_loopback_url_and_its_folder_no_file_name() -> None:
    from pydantic import ValidationError

    for index in ("http://localhost:5190.example.com/next", "http://user@127.0.0.1:5190/next",
                  "https://127.0.0.1:5190/next", "http://127.0.0.1:5190/next?x=1", "http://example.com:5190/next"):
        with pytest.raises(ValidationError):
            PageSource(index=index, folder="console")
    with pytest.raises(ValidationError, match="must not be a file name"):
        InputSettings(check_id="sample_inputs", label="Sample agent records", bucket="example-records",
                      files={"console": "k"},
                      pages=PageSource(index="http://127.0.0.1:5190/next/text", folder="console"))


def test_a_copied_record_can_not_take_the_name_of_a_file_a_job_writes():
    with pytest.raises(ValueError, match="the jobs write those"):
        InputSettings(check_id="sample_inputs", label="Sample agent records", bucket="example-records",
                      files={"sweep.new.json": "k"})
