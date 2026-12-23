"""
Unit tests for ``krepis.fleet_events`` and the chokepoint instrumentation.

Pins the Overseer intake contract (alpha-engine-config-I2822): event shape
against the shipped v1 schema, transport fallback order (PutEvents → S3 →
WARNING log, never raises), the test-env guard, severity normalization /
silent-flag proxying, and — critically — the no-double-emit invariant:
one ``alerts.publish`` call produces exactly ONE event even though it
routes through ``telegram.send_message`` internally.
"""

from __future__ import annotations

import json
import logging
from unittest.mock import MagicMock, patch

import pytest

from krepis import alerts, fleet_events, telegram


@pytest.fixture(autouse=True)
def _allow_test_events(monkeypatch):
    """This suite exercises emission against mocked transports."""
    monkeypatch.setenv("NOUSERGON_ALLOW_TEST_EVENTS", "1")
    monkeypatch.setenv("ALPHA_ENGINE_ALLOW_TEST_ALERTS", "1")
    monkeypatch.setattr(telegram, "_SEVERITY_DEPRECATION_LOGGED", set())


@pytest.fixture
def fake_events_boto3():
    """boto3 stub with a mocked events client (and S3 for fallback tests)."""
    events_client = MagicMock()
    events_client.put_events.return_value = {"FailedEntryCount": 0, "Entries": [{}]}
    s3_client = MagicMock()
    sts_client = MagicMock()
    sts_client.get_caller_identity.return_value = {"Account": "711398986525"}
    sns_client = MagicMock()
    sns_client.publish.return_value = {"MessageId": "m-1"}

    fake = MagicMock()

    def _client(service: str, **kwargs):
        return {
            "events": events_client,
            "s3": s3_client,
            "sts": sts_client,
            "sns": sns_client,
        }[service]

    fake.client.side_effect = _client
    return fake, events_client, s3_client


def _emitted_detail(events_client) -> dict:
    entries = events_client.put_events.call_args.kwargs["Entries"]
    assert len(entries) == 1
    return json.loads(entries[0]["Detail"])


class TestNormalizeSeverity:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("error", "error"),
            ("CRITICAL", "critical"),
            ("Info", "info"),
            ("warn", "warning"),
            ("warning", "warning"),
            ("bogus-tier", "warning"),
            (None, "info"),
            ("", "info"),
        ],
    )
    def test_mapping(self, raw, expected):
        assert fleet_events.normalize_severity(raw) == expected


class TestEmitAlertEvent:
    def test_put_events_entry_shape(self, fake_events_boto3):
        fake, events_client, _ = fake_events_boto3
        with patch.dict("sys.modules", {"boto3": fake}):
            ok = fleet_events.emit_alert_event(
                origin="alerts.publish",
                body="boom",
                severity_raw="error",
                source="unit-test",
                dedup_key="k1",
                channels={"sns": True, "telegram": False},
            )
        assert ok is True
        entry = events_client.put_events.call_args.kwargs["Entries"][0]
        assert entry["Source"] == fleet_events.EVENT_SOURCE
        assert entry["DetailType"] == fleet_events.DETAIL_TYPE
        assert entry["EventBusName"] == fleet_events.DEFAULT_BUS_NAME
        detail = json.loads(entry["Detail"])
        assert detail["schema_version"] == 1
        assert detail["severity"] == "error"
        assert detail["severity_raw"] == "error"
        assert detail["source"] == "unit-test"
        assert detail["dedup_key"] == "k1"
        assert detail["channels"] == {"sns": True, "telegram": False}

    def test_detail_validates_against_shipped_schema(self, fake_events_boto3):
        jsonschema = pytest.importorskip("jsonschema")
        from pathlib import Path

        schema = json.loads(
            (
                Path(fleet_events.__file__).parent / "fleet_event_schema_v1.json"
            ).read_text()
        )
        fake, events_client, _ = fake_events_boto3
        with patch.dict("sys.modules", {"boto3": fake}):
            fleet_events.emit_alert_event(
                origin="telegram.send_message",
                body="digest",
                disable_notification=True,
                channels={"sns": None, "telegram": True},
            )
        jsonschema.validate(_emitted_detail(events_client), schema)

    def test_registry_unreadable_reaches_the_event_and_validates(
        self, fake_events_boto3
    ):
        jsonschema = pytest.importorskip("jsonschema")
        from pathlib import Path

        schema = json.loads(
            (
                Path(fleet_events.__file__).parent / "fleet_event_schema_v1.json"
            ).read_text()
        )
        fake, events_client, _ = fake_events_boto3
        with patch.dict("sys.modules", {"boto3": fake}):
            fleet_events.emit_alert_event(
                origin="alerts.publish",
                body="x",
                registry_drift=True,
                registry_unreadable=True,
            )
        detail = _emitted_detail(events_client)
        assert detail["registry_unreadable"] is True
        jsonschema.validate(detail, schema)

    def test_event_without_registry_unreadable_still_validates(self):
        """Backward compatibility: the field is optional, so an event from an
        older producer (key absent) validates against the new schema."""
        jsonschema = pytest.importorskip("jsonschema")
        from pathlib import Path

        schema = json.loads(
            (
                Path(fleet_events.__file__).parent / "fleet_event_schema_v1.json"
            ).read_text()
        )
        assert "registry_unreadable" not in schema["required"]
        detail = fleet_events._build_detail(
            origin="alerts.publish", body="x", severity_raw="error",
            source="s", dedup_key=None, channels=None,
            disable_notification=None,
        )
        del detail["registry_unreadable"]
        jsonschema.validate(detail, schema)

    def test_bus_env_override(self, fake_events_boto3, monkeypatch):
        fake, events_client, _ = fake_events_boto3
        monkeypatch.setenv(fleet_events.BUS_ENV, "custom-bus")
        with patch.dict("sys.modules", {"boto3": fake}):
            fleet_events.emit_alert_event(origin="alerts.publish", body="x")
        assert (
            events_client.put_events.call_args.kwargs["Entries"][0]["EventBusName"]
            == "custom-bus"
        )

    def test_body_truncated(self, fake_events_boto3):
        fake, events_client, _ = fake_events_boto3
        with patch.dict("sys.modules", {"boto3": fake}):
            fleet_events.emit_alert_event(origin="alerts.publish", body="x" * 9000)
        assert len(_emitted_detail(events_client)["body"]) == fleet_events.MAX_BODY_CHARS

    def test_lambda_env_source_attribution(self, fake_events_boto3, monkeypatch):
        fake, events_client, _ = fake_events_boto3
        monkeypatch.setenv("AWS_LAMBDA_FUNCTION_NAME", "freshness-monitor")
        with patch.dict("sys.modules", {"boto3": fake}):
            fleet_events.emit_alert_event(origin="telegram.send_message", body="x")
        detail = _emitted_detail(events_client)
        assert detail["source"] == "freshness-monitor"
        assert detail["runtime"]["lambda_function_name"] == "freshness-monitor"

    def test_put_events_failure_falls_back_to_s3(self, fake_events_boto3):
        fake, events_client, s3_client = fake_events_boto3
        events_client.put_events.side_effect = RuntimeError("AccessDenied")
        with patch.dict("sys.modules", {"boto3": fake}):
            ok = fleet_events.emit_alert_event(origin="alerts.publish", body="boom")
        assert ok is True
        kwargs = s3_client.put_object.call_args.kwargs
        assert kwargs["Bucket"] == fleet_events.DEFAULT_FALLBACK_BUCKET
        assert kwargs["Key"].startswith(fleet_events.FALLBACK_PREFIX + "/")
        payload = json.loads(kwargs["Body"].decode("utf-8"))
        assert payload["detail_type"] == fleet_events.DETAIL_TYPE
        assert payload["detail"]["body"] == "boom"

    def test_rejected_entry_falls_back_to_s3(self, fake_events_boto3):
        fake, events_client, s3_client = fake_events_boto3
        events_client.put_events.return_value = {
            "FailedEntryCount": 1,
            "Entries": [{"ErrorCode": "InternalFailure", "ErrorMessage": "nope"}],
        }
        with patch.dict("sys.modules", {"boto3": fake}):
            assert fleet_events.emit_alert_event(origin="alerts.publish", body="b")
        assert s3_client.put_object.called

    def test_both_transports_failing_never_raises(self, fake_events_boto3, caplog):
        fake, events_client, s3_client = fake_events_boto3
        events_client.put_events.side_effect = RuntimeError("down")
        s3_client.put_object.side_effect = RuntimeError("also down")
        with patch.dict("sys.modules", {"boto3": fake}):
            ok = fleet_events.emit_alert_event(origin="alerts.publish", body="b")
        assert ok is False
        assert "NOUSERGON_ALERT_EVENT_EMIT_FAILED" in caplog.text

    def test_test_env_guard_suppresses(self, fake_events_boto3, monkeypatch):
        fake, events_client, _ = fake_events_boto3
        monkeypatch.delenv("NOUSERGON_ALLOW_TEST_EVENTS")
        with patch.dict("sys.modules", {"boto3": fake}):
            ok = fleet_events.emit_alert_event(origin="alerts.publish", body="b")
        assert ok is False
        events_client.put_events.assert_not_called()


class TestChokepointIntegration:
    """The instrumented chokepoints emit exactly one event per alert."""

    def test_alerts_publish_emits_one_rich_event(self, fake_events_boto3):
        fake, events_client, _ = fake_events_boto3
        with patch.dict("sys.modules", {"boto3": fake}), patch(
            "krepis.telegram.send_message", return_value=True
        ):
            result = alerts.publish(
                "disk full", severity="critical", source="probe", dedup_key="dk"
            )
        assert result.sns.ok and result.telegram.ok
        assert events_client.put_events.call_count == 1
        detail = _emitted_detail(events_client)
        assert detail["origin"] == "alerts.publish"
        assert detail["severity"] == "critical"
        assert detail["source"] == "probe"
        assert detail["dedup_key"] == "dk"
        assert detail["channels"] == {"sns": True, "telegram": True}
        # The chokepoint passes the RAW message; formatting stays human-side.
        assert detail["body"] == "disk full"

    def test_publish_through_real_send_message_does_not_double_emit(
        self, fake_events_boto3, monkeypatch
    ):
        """End-to-end through the REAL telegram.send_message (mocked HTTP):
        the suppression contextvar must hold the auto-emit hook quiet."""
        fake, events_client, _ = fake_events_boto3
        monkeypatch.setenv("ALPHA_ENGINE_SECRETS_SOURCE", "env")
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
        monkeypatch.setenv("TELEGRAM_CHAT_ID", "c")
        resp = MagicMock(status_code=200)
        with patch.dict("sys.modules", {"boto3": fake}), patch(
            "krepis.telegram.requests.post", return_value=resp
        ):
            alerts.publish("boom", severity="error", sns=False)
        assert events_client.put_events.call_count == 1
        assert _emitted_detail(events_client)["origin"] == "alerts.publish"

    def test_dedup_skip_does_not_emit(self, fake_events_boto3):
        fake, events_client, _ = fake_events_boto3
        with patch.dict("sys.modules", {"boto3": fake}), patch.object(
            alerts, "_check_dedup_marker", return_value=(True, "within window")
        ):
            result = alerts.publish("boom", dedup_key="dk", telegram=False)
        assert result.dedup_skipped
        events_client.put_events.assert_not_called()

    def test_direct_send_message_emits_basic_event(self, fake_events_boto3, monkeypatch):
        fake, events_client, _ = fake_events_boto3
        monkeypatch.setenv("ALPHA_ENGINE_SECRETS_SOURCE", "env")
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
        monkeypatch.setenv("TELEGRAM_CHAT_ID", "c")
        resp = MagicMock(status_code=200)
        with patch.dict("sys.modules", {"boto3": fake}), patch(
            "krepis.telegram.requests.post", return_value=resp
        ):
            assert telegram.send_message("digest line", disable_notification=True)
        detail = _emitted_detail(events_client)
        assert detail["origin"] == "telegram.send_message"
        assert detail["severity"] == "info"
        assert detail["channels"] == {"sns": None, "telegram": True}

    def test_an_info_send_records_severity_and_its_source(
        self, fake_events_boto3, monkeypatch, caplog
    ):
        fake, events_client, _ = fake_events_boto3
        monkeypatch.setenv("ALPHA_ENGINE_SECRETS_SOURCE", "env")
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
        monkeypatch.setenv("TELEGRAM_CHAT_ID", "c")
        resp = MagicMock(status_code=200)
        with patch.dict("sys.modules", {"boto3": fake}), patch(
            "krepis.telegram.requests.post", return_value=resp
        ), caplog.at_level(logging.WARNING, logger="krepis.telegram"):
            assert telegram.send_message(
                "fill", severity="info", source="crucible-executor/trade-fill"
            )
        detail = _emitted_detail(events_client)
        assert detail["severity"] == "info"
        assert detail["severity_raw"] == "info"
        assert detail["source"] == "crucible-executor/trade-fill"
        assert "deprecated" not in caplog.text

    def test_a_non_silent_send_without_severity_records_warning_and_logs_deprecation(
        self, fake_events_boto3, monkeypatch, caplog
    ):
        fake, events_client, _ = fake_events_boto3
        monkeypatch.setenv("ALPHA_ENGINE_SECRETS_SOURCE", "env")
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
        monkeypatch.setenv("TELEGRAM_CHAT_ID", "c")
        monkeypatch.delenv("KREPIS_EVENT_SOURCE", raising=False)
        monkeypatch.delenv("AWS_LAMBDA_FUNCTION_NAME", raising=False)
        resp = MagicMock(status_code=200)
        with patch.dict("sys.modules", {"boto3": fake}), patch(
            "krepis.telegram.requests.post", return_value=resp
        ), caplog.at_level(logging.WARNING, logger="krepis.telegram"):
            assert telegram.send_message("legacy loud send", disable_notification=False)
        detail = _emitted_detail(events_client)
        assert detail["severity"] == "warning"
        assert detail["severity_raw"] == "warning"
        deprecations = [r for r in caplog.records if "deprecated" in r.getMessage()]
        assert len(deprecations) == 1
        assert "test_a_non_silent_send_without_severity_records_warning_and_logs_deprecation" in (
            deprecations[0].getMessage()
        )

    def test_send_rollup_forwards_severity_and_source(
        self, fake_events_boto3, monkeypatch
    ):
        fake, events_client, _ = fake_events_boto3
        monkeypatch.setenv("ALPHA_ENGINE_SECRETS_SOURCE", "env")
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
        monkeypatch.setenv("TELEGRAM_CHAT_ID", "c")
        resp = MagicMock(status_code=200)
        with patch.dict("sys.modules", {"boto3": fake}), patch(
            "krepis.telegram.requests.post", return_value=resp
        ):
            assert telegram.send_rollup(
                ["one finding"], severity="warning", source="unit-test/rollup"
            )
        detail = _emitted_detail(events_client)
        assert detail["severity"] == "warning"
        assert detail["severity_raw"] == "warning"
        assert detail["source"] == "unit-test/rollup"

    def test_unconfigured_send_message_does_not_emit(self, fake_events_boto3, monkeypatch):
        fake, events_client, _ = fake_events_boto3
        monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
        monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
        with patch.dict("sys.modules", {"boto3": fake}), patch(
            "krepis.secrets.get_secret", return_value=None
        ), patch("krepis.telegram.get_secret", return_value=None):
            assert telegram.send_message("x") is False
        events_client.put_events.assert_not_called()

    def test_send_failure_still_emits_with_failed_channel(
        self, fake_events_boto3, monkeypatch
    ):
        fake, events_client, _ = fake_events_boto3
        monkeypatch.setenv("ALPHA_ENGINE_SECRETS_SOURCE", "env")
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
        monkeypatch.setenv("TELEGRAM_CHAT_ID", "c")
        resp = MagicMock(status_code=500, text="err")
        with patch.dict("sys.modules", {"boto3": fake}), patch(
            "krepis.telegram.requests.post", return_value=resp
        ):
            assert telegram.send_message("x") is False
        assert _emitted_detail(events_client)["channels"]["telegram"] is False

    def test_emission_failure_never_breaks_the_alert(self, monkeypatch):
        """PutEvents AND S3 down: publish still delivers and returns normally."""
        broken = MagicMock()
        broken.client.side_effect = RuntimeError("aws is down")
        with patch.dict("sys.modules", {"boto3": broken}), patch.object(
            alerts, "_publish_sns", return_value=alerts.ChannelResult(ok=True)
        ), patch("krepis.telegram.send_message", return_value=True):
            result = alerts.publish("boom", severity="error")
        assert result.any_ok


class TestRuntimeResource:
    """The runtime resource a consumer resolves to the emitting component, from scheduler state only."""

    def test_systemd_unit_is_the_last_service_in_the_cgroup(self, tmp_path):
        cgroup = tmp_path / "cgroup"
        cgroup.write_text("0::/system.slice/box-health.service\n")
        assert fleet_events._systemd_unit(str(cgroup)) == "box-health.service"
        cgroup.write_text("0::/user.slice/user-1000.slice/user@1000.service/app.slice/praxis-run.service\n")
        assert fleet_events._systemd_unit(str(cgroup)) == "praxis-run.service"
        cgroup.write_text("0::/user.slice/user-1000.slice/session-3.scope\n")
        assert fleet_events._systemd_unit(str(cgroup)) is None
        assert fleet_events._systemd_unit(str(tmp_path / "absent")) is None
        cgroup.write_bytes(b"0::/system.slice/caf\xe9.service\n")
        assert fleet_events._systemd_unit(str(cgroup)) is None

    def test_systemd_unit_rides_the_emitted_event(self, fake_events_boto3, monkeypatch, tmp_path):
        fake, events_client, _ = fake_events_boto3
        cgroup = tmp_path / "cgroup"
        cgroup.write_text("0::/system.slice/box-health.service\n")
        monkeypatch.setattr(fleet_events, "CGROUP_PATH", str(cgroup))
        with patch.dict("sys.modules", {"boto3": fake}):
            fleet_events.emit_alert_event(origin="alerts.publish", body="x")
        assert _emitted_detail(events_client)["runtime"]["systemd_unit"] == "box-health.service"

    def test_outside_every_scheduler_each_field_is_null(self, fake_events_boto3, monkeypatch, tmp_path):
        fake, events_client, _ = fake_events_boto3
        for name in ("AWS_LAMBDA_FUNCTION_NAME", "XPC_SERVICE_NAME", "GITHUB_WORKFLOW_REF"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(fleet_events, "CGROUP_PATH", str(tmp_path / "absent"))
        with patch.dict("sys.modules", {"boto3": fake}):
            fleet_events.emit_alert_event(origin="alerts.publish", body="x")
        runtime = _emitted_detail(events_client)["runtime"]
        assert {key: runtime[key] for key in ("lambda_function_name", "systemd_unit", "launchd_label",
                                               "github_workflow_ref")} == dict.fromkeys(
            ("lambda_function_name", "systemd_unit", "launchd_label", "github_workflow_ref"))

    def test_scheduler_fields_ride_every_event(self, fake_events_boto3, monkeypatch):
        fake, events_client, _ = fake_events_boto3
        monkeypatch.setenv("XPC_SERVICE_NAME", "ai.nousergon.router-canary")
        monkeypatch.setenv("GITHUB_WORKFLOW_REF", "o/r/.github/workflows/x.yml@refs/heads/main")
        with patch.dict("sys.modules", {"boto3": fake}):
            fleet_events.emit_alert_event(origin="alerts.publish", body="x")
        runtime = _emitted_detail(events_client)["runtime"]
        assert runtime["launchd_label"] == "ai.nousergon.router-canary"
        assert runtime["github_workflow_ref"] == "o/r/.github/workflows/x.yml@refs/heads/main"
        assert set(runtime) == {"lambda_function_name", "systemd_unit", "launchd_label",
                                "github_workflow_ref", "hostname"}
        monkeypatch.setenv("XPC_SERVICE_NAME", "0")
        with patch.dict("sys.modules", {"boto3": fake}):
            fleet_events.emit_alert_event(origin="alerts.publish", body="x")
        assert _emitted_detail(events_client)["runtime"]["launchd_label"] is None


def _isolate_source_runtime(monkeypatch, tmp_path) -> None:
    """Drop every source and runtime identity the process might inherit."""
    for name in (
        "KREPIS_EVENT_SOURCE",
        "AWS_LAMBDA_FUNCTION_NAME",
        "XPC_SERVICE_NAME",
        "GITHUB_WORKFLOW_REF",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(fleet_events, "CGROUP_PATH", str(tmp_path / "absent-cgroup"))


class TestResolveSourceRuntimeFallback:
    """When the caller and KREPIS_EVENT_SOURCE leave source unset, attribute the runtime."""

    def test_systemd_unit_without_suffix_is_the_source(
        self, fake_events_boto3, monkeypatch, tmp_path
    ):
        fake, events_client, _ = fake_events_boto3
        _isolate_source_runtime(monkeypatch, tmp_path)
        cgroup = tmp_path / "cgroup"
        cgroup.write_text("0::/system.slice/disk-watch.service\n")
        monkeypatch.setattr(fleet_events, "CGROUP_PATH", str(cgroup))
        with patch.dict("sys.modules", {"boto3": fake}):
            fleet_events.emit_alert_event(origin="alerts.publish", body="x")
        detail = _emitted_detail(events_client)
        assert detail["source"] == "disk-watch"
        assert detail["runtime"]["systemd_unit"] == "disk-watch.service"
        monkeypatch.setattr(fleet_events, "_systemd_unit", lambda path=None: "nightly-sync.timer")
        with patch.dict("sys.modules", {"boto3": fake}):
            fleet_events.emit_alert_event(origin="alerts.publish", body="x")
        assert _emitted_detail(events_client)["source"] == "nightly-sync"

    def test_launchd_label_is_the_source(self, fake_events_boto3, monkeypatch, tmp_path):
        fake, events_client, _ = fake_events_boto3
        _isolate_source_runtime(monkeypatch, tmp_path)
        monkeypatch.setenv("XPC_SERVICE_NAME", "com.example.nightly-sync")
        with patch.dict("sys.modules", {"boto3": fake}):
            fleet_events.emit_alert_event(origin="alerts.publish", body="x")
        assert _emitted_detail(events_client)["source"] == "com.example.nightly-sync"

    def test_workflow_file_without_ref_is_the_source(
        self, fake_events_boto3, monkeypatch, tmp_path
    ):
        fake, events_client, _ = fake_events_boto3
        _isolate_source_runtime(monkeypatch, tmp_path)
        monkeypatch.setenv(
            "GITHUB_WORKFLOW_REF",
            "example/repo/.github/workflows/nightly.yml@refs/heads/main",
        )
        with patch.dict("sys.modules", {"boto3": fake}):
            fleet_events.emit_alert_event(origin="alerts.publish", body="x")
        assert (
            _emitted_detail(events_client)["source"]
            == "example/repo/.github/workflows/nightly.yml"
        )

    def test_source_stays_null_when_no_runtime_is_present(
        self, fake_events_boto3, monkeypatch, tmp_path
    ):
        fake, events_client, _ = fake_events_boto3
        _isolate_source_runtime(monkeypatch, tmp_path)
        with patch.dict("sys.modules", {"boto3": fake}):
            fleet_events.emit_alert_event(origin="alerts.publish", body="x")
        assert _emitted_detail(events_client)["source"] is None

    def test_runtime_fallback_does_not_override_explicit_env_or_lambda(
        self, fake_events_boto3, monkeypatch, tmp_path
    ):
        fake, events_client, _ = fake_events_boto3
        _isolate_source_runtime(monkeypatch, tmp_path)
        cgroup = tmp_path / "cgroup"
        cgroup.write_text("0::/system.slice/disk-watch.service\n")
        monkeypatch.setattr(fleet_events, "CGROUP_PATH", str(cgroup))
        monkeypatch.setenv("XPC_SERVICE_NAME", "com.example.nightly-sync")
        monkeypatch.setenv(
            "GITHUB_WORKFLOW_REF",
            "example/repo/.github/workflows/nightly.yml@refs/heads/main",
        )
        monkeypatch.setenv("AWS_LAMBDA_FUNCTION_NAME", "freshness-monitor")
        monkeypatch.setenv("KREPIS_EVENT_SOURCE", "env-source")
        with patch.dict("sys.modules", {"boto3": fake}):
            fleet_events.emit_alert_event(
                origin="alerts.publish", body="x", source="caller-source"
            )
        assert _emitted_detail(events_client)["source"] == "caller-source"
        with patch.dict("sys.modules", {"boto3": fake}):
            fleet_events.emit_alert_event(origin="alerts.publish", body="x")
        assert _emitted_detail(events_client)["source"] == "env-source"
        monkeypatch.delenv("KREPIS_EVENT_SOURCE")
        with patch.dict("sys.modules", {"boto3": fake}):
            fleet_events.emit_alert_event(origin="alerts.publish", body="x")
        assert _emitted_detail(events_client)["source"] == "freshness-monitor"
