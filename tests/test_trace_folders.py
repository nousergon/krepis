"""The host stores only finished traces and reports what it could not collect."""
from __future__ import annotations

import gzip
import os
from datetime import datetime, timedelta, timezone

import boto3
import pytest
import yaml
from botocore.exceptions import ClientError
from moto import mock_aws
from nousergon_lib import fleet_check_result
from pydantic import ValidationError

from krepis import trace_folders

from .test_trace_store import ROOT, trace_line

BUCKET = "example-traces"
DAY = datetime(2026, 12, 31, 23, 59, tzinfo=timezone.utc)


@pytest.fixture
def settings(tmp_path):
    return {"bucket": BUCKET, "programs": [
        {"name": name, "folder": str(tmp_path / name), "key_prefix": f"runs/{name}"} for name in ("one", "two")]}


@pytest.fixture
def collect(tmp_path, settings, monkeypatch):
    config = tmp_path / "host.yaml"
    config.write_text(yaml.safe_dump({"trace_folders": settings}))
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
    records = []
    monkeypatch.setattr(fleet_check_result, "emit", lambda record, **kwargs: records.append(record) or "written")

    def run():
        assert trace_folders.main(["--config", str(config)]) == 0
        record = records.pop()
        assert record["check_id"] == "trace_folders"
        return record

    with mock_aws():
        s3 = boto3.client("s3")
        s3.create_bucket(Bucket=BUCKET)
        monkeypatch.setattr(boto3, "client", lambda service: s3)
        yield run, s3


def write(folder, number):
    trace_id = f"{number:032x}"
    path = folder / f"trace-{number}.jsonl.gz"
    path.write_bytes(gzip.compress(trace_line({**ROOT, "traceId": trace_id})))
    os.utime(path, (DAY.timestamp(), DAY.timestamp()))
    return path


def test_only_confirmed_files_disappear_and_the_check_names_the_backlog(tmp_path, collect):
    run, s3 = collect
    expected = {}
    for name, numbers in (("one", [1, 2, 3]), ("two", [1])):
        for number in numbers:
            path = write(tmp_path / name, number)
            expected[f"runs/{name}/date={DAY.date()}/{number:032x}.jsonl.gz"] = path.read_bytes()
    invalid = tmp_path / "two/trace-private.jsonl.gz"
    invalid.write_bytes(b"PRIVATE")
    pending = tmp_path / "one/trace-working.jsonl.gz.tmp"
    pending.touch()
    result = run()
    assert result["status"] == "attention"
    assert "one: 3 stored, 0 remaining" in result["summary"]
    assert result["findings"] == [{"key": "two", "detail": "1 stored, 1 remaining (BadGzipFile)"}]
    assert "PRIVATE" not in str(result) and "private" not in str(result)
    assert set(tmp_path.glob("*/*")) == {invalid, pending}
    assert {item["Key"]: s3.get_object(Bucket=BUCKET, Key=item["Key"])["Body"].read()
            for item in s3.list_objects_v2(Bucket=BUCKET)["Contents"]} == expected


def test_a_failed_put_does_not_block_another_program_or_the_retry(tmp_path, collect, monkeypatch):
    run, s3 = collect
    first, second = write(tmp_path / "one", 1), write(tmp_path / "two", 2)
    put = s3.put_object

    def denied(**fields):
        if fields["Key"].startswith("runs/one/"):
            raise ClientError({"Error": {"Code": "AccessDenied", "Message": "PRIVATE"}}, "PutObject")
        return put(**fields)

    with monkeypatch.context() as patch:
        patch.setattr(s3, "put_object", denied)
        result = run()
    assert result["status"] == "attention" and "PRIVATE" not in str(result)
    assert first.exists() and not second.exists()
    assert "one: 1 stored, 0 remaining" in run()["summary"]
    assert not first.exists() and s3.list_objects_v2(Bucket=BUCKET)["KeyCount"] == 2


def test_a_failed_unlink_retries_the_same_key_and_bytes(tmp_path, collect, monkeypatch):
    run, s3 = collect
    path = write(tmp_path / "one", 1)

    def refused(*args, **kwargs):
        raise PermissionError("PRIVATE")

    with monkeypatch.context() as patch:
        patch.setattr(os, "unlink", refused)
        assert run()["status"] == "attention"
    assert path.exists() and s3.list_objects_v2(Bucket=BUCKET)["KeyCount"] == 1
    assert "one: 1 stored, 0 remaining" in run()["summary"]
    assert not path.exists() and s3.list_objects_v2(Bucket=BUCKET)["KeyCount"] == 1


def test_a_conflicting_trace_stays_but_the_same_id_on_a_later_day_can_be_stored(tmp_path, collect):
    run, s3 = collect
    path = write(tmp_path / "one", 1)
    original = path.read_bytes()
    assert run()["status"] == "ok"
    key = s3.list_objects_v2(Bucket=BUCKET)["Contents"][0]["Key"]
    path.write_bytes(original + gzip.compress(b""))
    os.utime(path, (DAY.timestamp(), DAY.timestamp()))
    result = run()
    assert result["status"] == "attention" and "trace_conflict" in result["summary"]
    assert path.exists() and s3.get_object(Bucket=BUCKET, Key=key)["Body"].read() == original
    later = (DAY + timedelta(minutes=1)).timestamp()
    os.utime(path, (later, later))
    assert run()["status"] == "ok" and not path.exists()
    assert s3.list_objects_v2(Bucket=BUCKET)["KeyCount"] == 2


def test_a_missing_folder_is_not_an_empty_folder(tmp_path, collect):
    run, _ = collect
    result = run()
    assert result["status"] == "ok" and "one: 0 stored, 0 remaining" in result["summary"]
    (tmp_path / "one").rmdir()
    result = run()
    assert result["status"] == "attention" and result["findings"][0]["key"] == "one"
    assert "remaining unknown" in result["summary"]


@pytest.mark.parametrize("field", ["name", "folder", "key_prefix"])
def test_two_programs_cannot_claim_the_same_source_or_destination(settings, field):
    first, second = settings["programs"]
    second[field] = first[field]
    with pytest.raises(ValidationError, match="duplicate_program_field"):
        trace_folders.Settings.model_validate(settings)


def test_a_replacement_during_upload_is_left_for_the_next_run(tmp_path, collect, monkeypatch):
    run, s3 = collect
    path = write(tmp_path / "one", 1)
    put = s3.put_object

    def replace(**fields):
        write(path.parent, 2).replace(path)
        return put(**fields)

    with monkeypatch.context() as patch:
        patch.setattr(s3, "put_object", replace)
        assert "trace_changed" in run()["summary"]
    assert path.exists() and run()["status"] == "ok"
    assert s3.list_objects_v2(Bucket=BUCKET)["KeyCount"] == 2


def test_an_unreadable_folder_does_not_hide_the_next_program(tmp_path, collect, monkeypatch):
    run, _ = collect
    path = write(tmp_path / "two", 1)
    open_folder = trace_folders.agent_folder.open_folder

    def denied(folder):
        if folder.name == "one":
            raise PermissionError("PRIVATE")
        return open_folder(folder)

    monkeypatch.setattr(trace_folders.agent_folder, "open_folder", denied)
    result = run()
    assert result["status"] == "attention" and "PRIVATE" not in str(result)
    assert "PermissionError" in result["summary"] and not path.exists()


def test_a_relative_folder_fails_the_job_without_reporting_its_value(tmp_path, settings, monkeypatch):
    settings["programs"][0]["folder"] = "PRIVATE"
    config = tmp_path / "bad.yaml"
    config.write_text(yaml.safe_dump({"trace_folders": settings}))
    records = []
    monkeypatch.setattr(fleet_check_result, "emit", lambda record, **kwargs: records.append(record) or "written")
    assert trace_folders.main(["--config", str(config)]) == 2
    assert records[0]["status"] == "error" and "PRIVATE" not in str(records)


def test_an_unpublished_ok_fails_the_unit(tmp_path, collect, monkeypatch):
    monkeypatch.setattr(fleet_check_result, "emit", lambda record, **kwargs: None)
    assert trace_folders.main(["--config", str(tmp_path / "host.yaml")]) == 2
