from datetime import datetime, timezone

import pytest
from botocore.exceptions import ClientError
from krepis import publish_llm_model_registry_check as mod

REPO_SHA = "a" * 64
PRE_SHA_STALE = "b" * 64
POST_SHA_MISMATCH = "c" * 64


@pytest.fixture
def settings():
    return mod.CheckSettings(
        check_id="model-registry-published",
        label="Model registry publication",
        cadence_minutes=1440,
        registry_uri="s3://fixture-bucket/model-registry.yaml",
        consumers={"first-reader": "First reader.", "second-reader": "Second reader."},
        failure_impact="readers may see stale registry data",
    )


class FakePublisher:
    RESEARCH_BUCKET = "fixture-checks"

    def build(self, *, check_id, label, cadence_minutes, status, summary, findings):
        return {
            "check_id": check_id,
            "label": label,
            "cadence_minutes": cadence_minutes,
            "status": status,
            "summary": summary,
            "findings": findings,
            "ran_at": datetime.now(timezone.utc).isoformat(),
        }

    def key_for(self, check_id):
        return f"fixture-checks/{check_id}.json"

    def emit(self, envelope, *, dry_run):
        return (
            None
            if dry_run
            else f"s3://{self.RESEARCH_BUCKET}/{self.key_for(envelope['check_id'])}"
        )


@pytest.fixture
def publisher(monkeypatch):
    fake = FakePublisher()
    monkeypatch.setattr(mod, "_publisher", lambda: fake)
    return fake


def test_check_id_must_be_a_single_path_segment(settings):
    values = settings.model_dump()
    with pytest.raises(ValueError, match="check_id"):
        mod.CheckSettings.model_validate({**values, "check_id": "namespace/check"})


def test_each_configured_reader_is_reported_in_order(settings):
    verdict = mod.build_verdict(
        settings,
        event_name="push",
        repo_sha=REPO_SHA,
        pre_sha=REPO_SHA,
        post_sha=REPO_SHA,
    )
    assert [f["key"] for f in verdict["findings"]] == ["first-reader", "second-reader"]


def test_push_with_matching_readback_is_ok(settings):
    verdict = mod.build_verdict(
        settings,
        event_name="push",
        repo_sha=REPO_SHA,
        pre_sha=PRE_SHA_STALE,
        post_sha=REPO_SHA,
    )
    assert verdict["status"] == "ok"
    assert verdict["exit"] == 0
    assert "drifted_before_publish=True" in verdict["findings"][0]["detail"]
    assert "verified=True" in verdict["findings"][0]["detail"]


def test_absent_pre_publish_object_on_schedule_is_an_error(settings):
    verdict = mod.build_verdict(
        settings,
        event_name="schedule",
        repo_sha=REPO_SHA,
        pre_sha=mod.ABSENT,
        post_sha=REPO_SHA,
    )
    assert verdict["status"] == "error"


def test_a_readback_that_does_not_match_is_an_error(settings):
    verdict = mod.build_verdict(
        settings,
        event_name="push",
        repo_sha=REPO_SHA,
        pre_sha=PRE_SHA_STALE,
        post_sha=POST_SHA_MISMATCH,
    )
    assert verdict["status"] == "error"
    assert verdict["exit"] == 1
    assert "did not match the repo" in verdict["summary"]


def test_rejects_an_unknown_event_name(settings):
    with pytest.raises(ValueError, match="event_name"):
        mod.build_verdict(
            settings,
            event_name="pull_request",
            repo_sha=REPO_SHA,
            pre_sha=REPO_SHA,
            post_sha=REPO_SHA,
        )


class FakeS3:
    def __init__(self, body=None, *, deny=False):
        self.body = body
        self.deny = deny

    def get_object(self, *, Bucket, Key):
        if self.deny or self.body is None:
            code = "AccessDenied" if self.deny else "NoSuchKey"
            raise ClientError({"Error": {"Code": code}}, "GetObject")
        from io import BytesIO

        return {"Body": BytesIO(self.body)}


@pytest.mark.parametrize("deny", [False, True], ids=["missing", "read-denied"])
def test_unreadable_envelope_did_not_land(publisher, deny):
    envelope = {"check_id": "model-registry-published", "ran_at": "now"}
    assert mod._verify_envelope_landed(FakeS3(deny=deny), publisher, envelope) is False


def test_envelope_with_different_run_time_did_not_land(publisher):
    envelope = {"check_id": "model-registry-published", "ran_at": "later"}
    s3 = FakeS3(b'{"ran_at": "earlier"}')
    assert mod._verify_envelope_landed(s3, publisher, envelope) is False


def _cli_args(settings, tmp_path, post_sha):
    path = tmp_path / "publisher.json"
    path.write_text(settings.model_dump_json())
    return [
        "--settings",
        str(path),
        "--event-name",
        "push",
        "--repo-sha",
        REPO_SHA,
        "--pre-sha",
        PRE_SHA_STALE,
        "--post-sha",
        post_sha,
    ]


def test_ok_verdict_but_unreadable_envelope_exits_nonzero(
    settings, publisher, monkeypatch, tmp_path
):
    monkeypatch.setattr(mod.boto3, "client", lambda *_a, **_k: FakeS3())
    assert mod.main(_cli_args(settings, tmp_path, REPO_SHA)) == 1


def test_dry_run_never_touches_s3_and_reports_the_verdict_exit(
    settings, publisher, monkeypatch, tmp_path
):
    def fail_client(*_a, **_k):
        raise AssertionError("dry-run must not construct an S3 client")

    monkeypatch.setattr(mod.boto3, "client", fail_client)
    assert (
        mod.main([*_cli_args(settings, tmp_path, POST_SHA_MISMATCH), "--dry-run"]) == 1
    )
