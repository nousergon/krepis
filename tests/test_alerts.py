"""
Unit tests for ``krepis.alerts``.

Pins the fan-out contract that shell callers rely on: per-channel independence
(SNS failure doesn't block Telegram and vice versa), severity-to-push
mapping (error/critical push, info/warning silent), CLI exit codes
(0 if any channel succeeded, 1 only if both failed), and message
formatting (``[SEVERITY] source: body``).
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

import krepis.telegram as alerts_mod_tg

from krepis import alerts


@pytest.fixture
def fake_boto3():
    """boto3 stub that returns mocked SNS + STS clients keyed by service."""
    sts_client = MagicMock()
    sts_client.get_caller_identity.return_value = {"Account": "123456789012"}
    sns_client = MagicMock()
    sns_client.publish.return_value = {"MessageId": "test-msg-id-abc123"}

    fake = MagicMock()

    def _client(service: str, **kwargs):
        if service == "sts":
            return sts_client
        if service == "sns":
            return sns_client
        raise AssertionError(f"unexpected boto3 client request: {service}")

    fake.client.side_effect = _client
    return fake, sts_client, sns_client


class TestFormatMessage:
    def test_with_source(self):
        assert alerts._format_message("boom", "error", "spot_backtest.sh") == "[ERROR] spot_backtest.sh: boom"

    def test_without_source(self):
        assert alerts._format_message("boom", "warning", None) == "[WARNING] boom"

    def test_severity_uppercased(self):
        assert alerts._format_message("x", "Info", "src") == "[INFO] src: x"


class TestResolveSnsTopicArn:
    def test_explicit_override(self, monkeypatch):
        arn = "arn:aws:sns:us-west-2:000000000000:custom-topic"
        assert alerts._resolve_sns_topic_arn(arn) == arn

    def test_defaults_from_env_and_sts(self, monkeypatch, fake_boto3):
        fake, sts, _ = fake_boto3
        monkeypatch.setenv("AWS_REGION", "us-east-1")
        with patch.object(alerts, "__name__", alerts.__name__):
            with patch.dict("sys.modules", {"boto3": fake}):
                result = alerts._resolve_sns_topic_arn(None)
        assert result == "arn:aws:sns:us-east-1:123456789012:alpha-engine-alerts"
        sts.get_caller_identity.assert_called_once()

    def test_returns_none_when_sts_fails(self, monkeypatch):
        monkeypatch.setenv("AWS_REGION", "us-east-1")
        fake = MagicMock()
        fake.client.side_effect = RuntimeError("no creds")
        with patch.dict("sys.modules", {"boto3": fake}):
            assert alerts._resolve_sns_topic_arn(None) is None


class TestPublish:
    @pytest.mark.parametrize("options,legacy,attempted", [
        ({"destination": "console_only", "console_artifact": "report.json"}, True, False),
        ({"telegram": False}, None, False),
        ({}, False, True),
    ])
    def test_unsent_publish_has_no_action_evidence(self, fake_boto3, options, legacy, attempted):
        fake, _, _ = fake_boto3
        with (
            patch.dict("sys.modules", {"boto3": fake}),
            patch.object(alerts.fleet_events, "emit_alert_event", return_value=True) as event,
            patch.object(alerts_mod_tg, "send_message", return_value=False) as send,
        ):
            alerts.publish("boom", severity="info", action="Check disk", **options)
        assert send.called is attempted
        event.assert_called_once()
        assert event.call_args.kwargs["channels"] == {
            "sns": True, "telegram": legacy, "telegram_delivered": False,
        }

    def test_stored_publish_success_is_not_a_telegram_delivery(self, fake_boto3):
        row = alerts.alert_send.SendDecision(rule="row", send="stored")
        with (
            patch.dict("sys.modules", {"boto3": fake_boto3[0]}),
            patch.object(alerts.alert_send, "decide", return_value=row),
            patch.object(alerts.fleet_events, "emit_alert_event", return_value=True) as event,
            patch.object(alerts, "_publish_telegram") as send,
        ):
            result = alerts.publish("boom", source="probe", sns=False, action="Check disk")
        assert result.telegram.ok
        send.assert_not_called()
        event.assert_called_once()
        assert event.call_args.kwargs["channels"] == {
            "sns": None, "telegram": True, "telegram_delivered": False,
        }

    def test_console_details_omitted_from_telegram_do_not_request_action(self, fake_boto3):
        with (
            patch.dict("sys.modules", {"boto3": fake_boto3[0]}),
            patch.object(alerts.fleet_events, "emit_alert_event", return_value=True) as event,
            patch.object(alerts_mod_tg, "send_message", return_value=True) as send,
        ):
            alerts.publish("boom\n\nYou: Check disk", sns=False, details_url="https://example.org")
        assert "Check disk" not in send.call_args.args[0]
        assert event.call_args.kwargs["channels"]["telegram_action_requested"] is False

    def test_both_channels_succeed(self, fake_boto3):
        fake, _sts, sns = fake_boto3
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(alerts, "_publish_telegram", return_value=alerts.ChannelResult(ok=True, detail="sent")):
                result = alerts.publish("boom", source="spot_backtest.sh")
        assert result.sns.ok is True
        assert result.telegram.ok is True
        assert result.any_ok is True
        assert result.all_ok is True
        # SNS publish was called with severity-tagged message + readable subject
        kwargs = sns.publish.call_args.kwargs
        assert "[ERROR] spot_backtest.sh: boom" in kwargs["Message"]
        assert kwargs["Subject"].startswith("Alpha Engine alert [ERROR]")

    def test_sns_failure_doesnt_block_telegram(self, fake_boto3):
        fake, _sts, sns = fake_boto3
        sns.publish.side_effect = RuntimeError("topic ARN bad")
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(alerts, "_publish_telegram", return_value=alerts.ChannelResult(ok=True, detail="sent")):
                result = alerts.publish("boom", source="x")
        assert result.sns.ok is False
        assert "sns error" in result.sns.detail
        assert result.telegram.ok is True
        assert result.any_ok is True
        assert result.all_ok is False

    def test_telegram_failure_doesnt_block_sns(self, fake_boto3):
        fake, _sts, _sns = fake_boto3
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(alerts, "_publish_telegram", return_value=alerts.ChannelResult(ok=False, detail="creds missing")):
                result = alerts.publish("boom", source="x")
        assert result.sns.ok is True
        assert result.telegram.ok is False
        assert result.any_ok is True

    def test_both_failures(self, fake_boto3):
        """Both human channels down. Under `raise_on_total_failure=False` the
        structured result is returned and reports the failure. The default path
        raises `AlertDeliveryError`; `tests/test_alert_total_delivery_failure.py`
        covers it.
        """
        fake, _sts, sns = fake_boto3
        sns.publish.side_effect = RuntimeError("nope")
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(alerts, "_publish_telegram", return_value=alerts.ChannelResult(ok=False, detail="creds missing")):
                result = alerts.publish(
                    "boom", source="x", raise_on_total_failure=False,
                )
        assert result.any_ok is False
        assert result.all_ok is False

    def test_sns_disabled(self, fake_boto3):
        fake, _sts, sns = fake_boto3
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(alerts, "_publish_telegram", return_value=alerts.ChannelResult(ok=True, detail="sent")):
                result = alerts.publish("boom", sns=False)
        sns.publish.assert_not_called()
        assert result.sns.ok is False
        assert "not attempted" in result.sns.detail
        assert result.telegram.ok is True

    def test_telegram_disabled(self, fake_boto3):
        fake, _sts, _sns = fake_boto3
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(alerts, "_publish_telegram") as tg:
                result = alerts.publish("boom", telegram=False)
        tg.assert_not_called()
        assert result.sns.ok is True
        assert result.telegram.ok is False

    def test_severity_push_mapping(self, fake_boto3):
        """error/critical → disable_notification=False (push);
        info/warning → disable_notification=True (no push — still sent,
        see test_non_push_severity_still_delivers_to_telegram below)."""
        fake, _sts, _sns = fake_boto3
        from krepis import telegram as tg_mod

        with patch.dict("sys.modules", {"boto3": fake}):
            for sev, expect_silent in [
                ("error", False),
                ("critical", False),
                ("warning", True),
                ("info", True),
            ]:
                with patch.object(tg_mod, "send_message", return_value=True) as send:
                    alerts.publish("x", severity=sev)
                    silent_kwarg = send.call_args.kwargs.get("disable_notification")
                    assert silent_kwarg is expect_silent, f"severity={sev}: expected silent={expect_silent} got {silent_kwarg}"

    def test_non_push_severity_still_delivers_to_telegram(self, fake_boto3):
        """A severity outside SEVERITY_PHONE_PUSH is NOT a delivery gate. Both
        SNS and Telegram are invoked exactly as at 'error', only without a phone
        buzz."""
        fake, _sts, sns = fake_boto3
        from krepis import telegram as tg_mod

        with patch.dict("sys.modules", {"boto3": fake}):
            for sev in ("info", "warning"):
                sns.publish.reset_mock()
                with patch.object(tg_mod, "send_message", return_value=True) as send:
                    result = alerts.publish("x", severity=sev, source="test")

                sns.publish.assert_called_once()
                send.assert_called_once()
                assert result.sns.ok is True
                assert result.telegram.ok is True
                # No-push, not no-send: disable_notification=True, message sent.
                assert send.call_args.kwargs.get("disable_notification") is True
                sent_text = send.call_args.args[0] if send.call_args.args else send.call_args.kwargs.get("message")
                # Informational sends carry no footer.
                assert sent_text == (
                    f"[{sev.upper()}] test: x"
                    if sev.lower() in {"info", "debug", "notice"}
                    else f"[{sev.upper()}] test: x\n\n*Auto-fix:* "
                    + alerts_mod_tg.DEFAULT_AUTO_FIX
                    + "\n*You:* "
                    + alerts_mod_tg.DEFAULT_ACTION
                )

    def test_declared_resolution_reaches_every_channel(self, fake_boto3):
        """Every alert names the issue that resolves it."""
        fake, _sts, sns = fake_boto3
        from krepis import telegram as tg_mod

        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(tg_mod, "send_message", return_value=True) as send:
                alerts.publish(
                    "x", severity="error", source="test",
                    auto_fix="retry at 06:10",
                    resolution="example-repo#123 — widen the window",
                )
        sent = send.call_args.args[0]
        assert sent.endswith(
            "*Auto-fix:* retry at 06:10\n"
            "*Resolution:* example-repo#123 — widen the window\n"
            "*You:* nothing."
        )
        assert "Resolution: example-repo#123" in sns.publish.call_args.kwargs["Message"].replace("*", "")

    def test_severity_phone_push_alias_matches_canonical(self):
        """SEVERITY_PUSH is a deprecated alias (CONTRIBUTING.md additive-only
        API rule) for SEVERITY_PHONE_PUSH — same object, same members."""
        assert alerts.SEVERITY_PUSH is alerts.SEVERITY_PHONE_PUSH
        assert alerts.SEVERITY_PHONE_PUSH == frozenset({"error", "critical"})

    def test_sns_subject_truncated_and_sanitized(self, fake_boto3):
        fake, _sts, sns = fake_boto3
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(alerts, "_publish_telegram", return_value=alerts.ChannelResult(ok=True)):
                alerts.publish("body", source="x" * 150)
        subject = sns.publish.call_args.kwargs["Subject"]
        assert len(subject) <= 100
        assert "\n" not in subject

    def test_never_raises_on_a_TRANSPORT_exception(self, fake_boto3):
        """An exception thrown by a transport never escapes as itself.

        It becomes a structured `ChannelResult`. The deliberate raise on total
        non-delivery is a separate property, so this test opts out of it.

        The boto3 and telegram stubs are required: on a machine with real
        credentials an unmocked call would publish to the live topic.
        """
        fake, _sts, sns = fake_boto3
        sns.publish.side_effect = RuntimeError("simulated SNS unreachable")
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(
                alerts, "_publish_telegram",
                return_value=alerts.ChannelResult(ok=False, detail="simulated"),
            ):
                result = alerts.publish(
                    "boom", source="test", sns_topic_arn=None,
                    raise_on_total_failure=False,
                )
        # Structured result returned despite both channels failing.
        assert isinstance(result, alerts.PublishResult)
        assert result.any_ok is False
        assert result.all_ok is False


class TestCli:
    def test_publish_subcommand_calls_publish(self, fake_boto3):
        fake, _sts, sns = fake_boto3
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(alerts, "_publish_telegram", return_value=alerts.ChannelResult(ok=True, detail="sent")):
                rc = alerts.main([
                    "publish",
                    "--message", "boom",
                    "--severity", "error",
                    "--source", "spot_backtest.sh",
                ])
        assert rc == 0
        assert sns.publish.called

    def test_exit_code_1_when_both_channels_fail(self, fake_boto3):
        fake, _sts, sns = fake_boto3
        sns.publish.side_effect = RuntimeError("nope")
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(alerts, "_publish_telegram", return_value=alerts.ChannelResult(ok=False, detail="creds missing")):
                rc = alerts.main([
                    "publish",
                    "--message", "boom",
                ])
        assert rc == 1

    def test_exit_code_0_when_only_one_channel_ok(self, fake_boto3):
        fake, _sts, sns = fake_boto3
        sns.publish.side_effect = RuntimeError("nope")
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(alerts, "_publish_telegram", return_value=alerts.ChannelResult(ok=True, detail="sent")):
                rc = alerts.main([
                    "publish",
                    "--message", "boom",
                ])
        assert rc == 0

    def test_no_sns_flag(self, fake_boto3):
        fake, _sts, sns = fake_boto3
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(alerts, "_publish_telegram", return_value=alerts.ChannelResult(ok=True, detail="sent")):
                rc = alerts.main(["publish", "--message", "x", "--no-sns"])
        sns.publish.assert_not_called()
        assert rc == 0

    def test_no_telegram_flag(self, fake_boto3):
        fake, _sts, _sns = fake_boto3
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(alerts, "_publish_telegram") as tg:
                rc = alerts.main(["publish", "--message", "x", "--no-telegram"])
        tg.assert_not_called()
        assert rc == 0

    def test_custom_sns_topic_arn(self, fake_boto3):
        fake, _sts, sns = fake_boto3
        custom = "arn:aws:sns:us-west-2:000000000000:custom"
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(alerts, "_publish_telegram", return_value=alerts.ChannelResult(ok=True, detail="sent")):
                alerts.main(["publish", "--message", "x", "--sns-topic-arn", custom])
        assert sns.publish.call_args.kwargs["TopicArn"] == custom

    def test_missing_message_arg_fails(self):
        with pytest.raises(SystemExit):
            alerts.main(["publish"])


# ─── Dedup (v0.24.0) ─────────────────────────────────────────────────────────


@pytest.fixture
def fake_boto3_with_s3():
    """boto3 stub extending fake_boto3 with an S3 client + in-memory key store.

    Returns ``(fake, sts, sns, s3, store)`` where ``store`` is a dict
    mapping S3 keys → JSON bodies; tests can pre-populate to simulate
    existing markers + read it back after writes.
    """
    from botocore.exceptions import ClientError

    sts_client = MagicMock()
    sts_client.get_caller_identity.return_value = {"Account": "123456789012"}
    sns_client = MagicMock()
    sns_client.publish.return_value = {"MessageId": "test-msg-id-abc123"}

    s3_client = MagicMock()
    store: dict[str, bytes] = {}

    def _get_object(*, Bucket, Key):
        if Key not in store:
            raise ClientError(
                {"Error": {"Code": "NoSuchKey", "Message": "absent"}},
                "GetObject",
            )
        body = MagicMock()
        body.read.return_value = store[Key]
        return {"Body": body, "ETag": str(hash(store[Key]))}

    def _put_object(*, Bucket, Key, Body, ContentType=None, IfNoneMatch=None, IfMatch=None):
        present = Key in store
        if (IfNoneMatch == "*" and present) or (
            IfMatch is not None and (not present or IfMatch != str(hash(store[Key])))
        ):
            raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "PutObject")
        store[Key] = Body if isinstance(Body, bytes) else Body.encode()
        return {"ETag": str(hash(store[Key]))}

    def _delete_object(*, Bucket, Key):
        store.pop(Key, None)
        return {}

    s3_client.get_object.side_effect = _get_object
    s3_client.put_object.side_effect = _put_object
    s3_client.delete_object.side_effect = _delete_object

    fake = MagicMock()

    def _client(service: str, **kwargs):
        if service == "sts":
            return sts_client
        if service == "sns":
            return sns_client
        if service == "s3":
            return s3_client
        raise AssertionError(f"unexpected boto3 client request: {service}")

    fake.client.side_effect = _client
    return fake, sts_client, sns_client, s3_client, store


class TestDedupMarkerKey:
    """``_dedup_marker_key`` is the deterministic S3 key derivation."""

    def test_deterministic_for_same_input(self):
        a = alerts._dedup_marker_key("cost-anomaly")
        b = alerts._dedup_marker_key("cost-anomaly")
        assert a == b

    def test_different_inputs_yield_different_keys(self):
        a = alerts._dedup_marker_key("k1")
        b = alerts._dedup_marker_key("k2")
        assert a != b

    def test_key_format(self):
        k = alerts._dedup_marker_key("anything")
        assert k.startswith(f"{alerts.DEDUP_MARKER_PREFIX}/")
        assert k.endswith(".json")
        # Hashed segment is 16 hex chars
        stem = k.split("/")[-1].removesuffix(".json")
        assert len(stem) == 16
        assert all(c in "0123456789abcdef" for c in stem)

    def test_long_dedup_key_does_not_blow_up_path(self):
        # Even a 10 KB dedup_key produces a fixed-width 16-char hash.
        long_input = "x" * 10240
        k = alerts._dedup_marker_key(long_input)
        assert len(k.split("/")[-1]) == len("XXXXXXXXXXXXXXXX.json")


class TestCheckDedupMarker:
    """Marker check is fail-safe: any uncertainty → ``False`` so caller publishes."""

    def test_nosuchkey_returns_false_with_no_marker_reason(self, fake_boto3_with_s3):
        fake, *_ = fake_boto3_with_s3
        with patch.dict("sys.modules", {"boto3": fake}):
            within, reason = alerts._check_dedup_marker(
                "alpha-engine-research",
                alerts._dedup_marker_key("never-published"),
                dedup_window_min=60,
            )
        assert within is False
        assert reason == "no marker"

    def test_marker_within_window_returns_true(self, fake_boto3_with_s3):
        from datetime import datetime, timezone

        fake, _sts, _sns, _s3, store = fake_boto3_with_s3
        marker_key = alerts._dedup_marker_key("test-key")
        # Published 5 minutes ago + 60-minute window ⇒ within
        five_min_ago = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        import json as _json
        store[marker_key] = _json.dumps({
            "dedup_key": "test-key",
            "first_published_at": five_min_ago,
            "last_published_at": five_min_ago,
            "publish_count": 1,
        }).encode()
        with patch.dict("sys.modules", {"boto3": fake}):
            within, reason = alerts._check_dedup_marker(
                "alpha-engine-research", marker_key, dedup_window_min=60,
            )
        assert within is True
        assert "within 60min window" in reason

    def test_marker_expired_returns_false(self, fake_boto3_with_s3):
        from datetime import datetime, timedelta, timezone

        fake, _sts, _sns, _s3, store = fake_boto3_with_s3
        marker_key = alerts._dedup_marker_key("test-key")
        # Published 90 minutes ago + 60-minute window ⇒ expired
        ninety_min_ago = (
            datetime.now(timezone.utc) - timedelta(minutes=90)
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        import json as _json
        store[marker_key] = _json.dumps({
            "dedup_key": "test-key",
            "first_published_at": ninety_min_ago,
            "last_published_at": ninety_min_ago,
            "publish_count": 1,
        }).encode()
        with patch.dict("sys.modules", {"boto3": fake}):
            within, reason = alerts._check_dedup_marker(
                "alpha-engine-research", marker_key, dedup_window_min=60,
            )
        assert within is False
        assert "marker expired" in reason

    def test_window_none_means_forever(self, fake_boto3_with_s3):
        from datetime import datetime, timedelta, timezone

        fake, _sts, _sns, _s3, store = fake_boto3_with_s3
        marker_key = alerts._dedup_marker_key("test-key")
        # Published 30 days ago + window=None ⇒ still suppressed
        long_ago = (
            datetime.now(timezone.utc) - timedelta(days=30)
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        import json as _json
        store[marker_key] = _json.dumps({
            "dedup_key": "test-key",
            "first_published_at": long_ago,
            "last_published_at": long_ago,
            "publish_count": 1,
        }).encode()
        with patch.dict("sys.modules", {"boto3": fake}):
            within, reason = alerts._check_dedup_marker(
                "alpha-engine-research", marker_key, dedup_window_min=None,
            )
        assert within is True
        assert "forever" in reason

    def test_clienterror_fails_safe_to_publish(self):
        """Transient S3 error other than NoSuchKey → publish anyway."""
        from botocore.exceptions import ClientError

        fake = MagicMock()
        s3 = MagicMock()
        s3.get_object.side_effect = ClientError(
            {"Error": {"Code": "ServiceUnavailable", "Message": "transient"}},
            "GetObject",
        )
        fake.client.return_value = s3
        with patch.dict("sys.modules", {"boto3": fake}):
            within, reason = alerts._check_dedup_marker(
                "alpha-engine-research",
                alerts._dedup_marker_key("k"),
                dedup_window_min=60,
            )
        assert within is False
        assert "marker check error" in reason

    def test_corrupt_marker_falls_safe_to_publish(self, fake_boto3_with_s3):
        fake, _sts, _sns, _s3, store = fake_boto3_with_s3
        marker_key = alerts._dedup_marker_key("test-key")
        store[marker_key] = b"{ not json"
        with patch.dict("sys.modules", {"boto3": fake}):
            within, reason = alerts._check_dedup_marker(
                "alpha-engine-research", marker_key, dedup_window_min=60,
            )
        assert within is False
        assert "marker parse error" in reason


class TestWriteDedupMarker:
    """Marker write is read-modify-write: ``first_published_at`` is stable."""

    def test_first_write_creates_count_1(self, fake_boto3_with_s3):
        fake, _sts, _sns, _s3, store = fake_boto3_with_s3
        marker_key = alerts._dedup_marker_key("fresh")
        with patch.dict("sys.modules", {"boto3": fake}):
            alerts._write_dedup_marker(
                "alpha-engine-research", marker_key,
                dedup_key="fresh", formatted_message="[ERROR] x: boom",
            )
        import json as _json
        payload = _json.loads(store[marker_key])
        assert payload["publish_count"] == 1
        assert payload["dedup_key"] == "fresh"
        assert payload["first_published_at"] == payload["last_published_at"]
        assert payload["message_preview"] == "[ERROR] x: boom"

    def test_second_write_increments_count_preserves_first_published_at(
        self, fake_boto3_with_s3,
    ):
        import json as _json

        fake, _sts, _sns, _s3, store = fake_boto3_with_s3
        marker_key = alerts._dedup_marker_key("recur")
        with patch.dict("sys.modules", {"boto3": fake}):
            alerts._write_dedup_marker(
                "alpha-engine-research", marker_key,
                dedup_key="recur", formatted_message="msg1",
            )
            first_payload = _json.loads(store[marker_key])
            first_published_at = first_payload["first_published_at"]

            # Second write — simulate elapsed time (just rewrite same call)
            alerts._write_dedup_marker(
                "alpha-engine-research", marker_key,
                dedup_key="recur", formatted_message="msg2",
            )
        second_payload = _json.loads(store[marker_key])
        assert second_payload["publish_count"] == 2
        assert second_payload["first_published_at"] == first_published_at
        assert second_payload["message_preview"] == "msg2"

    def test_write_failure_swallowed_does_not_raise(self):
        fake = MagicMock()
        s3 = MagicMock()
        s3.get_object.side_effect = Exception("RMW read failed")
        s3.put_object.side_effect = Exception("AccessDenied")
        fake.client.return_value = s3
        with patch.dict("sys.modules", {"boto3": fake}):
            # Must not raise.
            alerts._write_dedup_marker(
                "alpha-engine-research", "_alerts/_dedup/abc.json",
                dedup_key="k", formatted_message="x",
            )


class TestPublishWithDedup:
    """End-to-end: ``publish(dedup_key=...)`` suppresses repeats within window."""

    def test_first_publish_fires_and_writes_marker(self, fake_boto3_with_s3):
        fake, _sts, sns, _s3, store = fake_boto3_with_s3
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(
                alerts, "_publish_telegram",
                return_value=alerts.ChannelResult(ok=True, detail="sent"),
            ):
                result = alerts.publish(
                    "anomaly",
                    severity="error",
                    source="cost_report.py",
                    dedup_key="cost-anomaly",
                )
        assert result.dedup_skipped is False
        assert result.any_ok is True
        assert sns.publish.call_count == 1
        # Marker landed in S3.
        marker_key = alerts._dedup_marker_key("cost-anomaly")
        assert marker_key in store

    def test_second_publish_within_window_is_suppressed(self, fake_boto3_with_s3):
        fake, _sts, sns, _s3, _store = fake_boto3_with_s3
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(
                alerts, "_publish_telegram",
                return_value=alerts.ChannelResult(ok=True, detail="sent"),
            ):
                # First call publishes.
                alerts.publish(
                    "anomaly", source="cost_report.py",
                    dedup_key="recur-key",
                )
                # Reset sns spy so second-call assertions are clean.
                sns.publish.reset_mock()
                # Second call within window suppresses.
                result = alerts.publish(
                    "anomaly", source="cost_report.py",
                    dedup_key="recur-key",
                )
        assert result.dedup_skipped is True
        assert "within 60min window" in result.dedup_reason
        assert result.any_ok is True  # treats suppressed as success
        sns.publish.assert_not_called()

    @pytest.mark.chat_cooldown
    def test_dated_keys_page_on_consecutive_days(self, fake_boto3_with_s3, monkeypatch):
        fake, _sts, sns, _s3, store = fake_boto3_with_s3

        class Clock(datetime):
            now_at = datetime(2026, 12, 21, 14, 31, tzinfo=timezone.utc)

            @classmethod
            def now(cls, tz=None):
                return cls.now_at.astimezone(tz)

        monkeypatch.setattr(alerts._dedup, "datetime", Clock)
        page_topic = "arn:aws:sns:us-east-1:000000000000:page"
        monkeypatch.setattr(alerts, "_muted_topic_arn", lambda _: page_topic + "-muted")
        monkeypatch.setattr(alerts.fleet_events, "emit_alert_event", lambda **_: True)
        with (
            patch.dict("sys.modules", {"boto3": fake}),
            patch.object(alerts, "_publish_telegram", return_value=alerts.ChannelResult(ok=True)) as chat,
        ):
            for day, minute in ((21, 31), (22, 30)):
                Clock.now_at = datetime(2026, 12, day, 14, minute, tzinfo=timezone.utc)
                result = alerts.publish(
                    f"Gateway unavailable on {Clock.now_at.date()}",
                    severity="critical",
                    source="test-gateway",
                    sns_topic_arn=page_topic,
                    dedup_key=f"gateway-unavailable-{Clock.now_at.date()}",
                    chat_cooldown="key",
                )
                assert result.tier == "page"
                assert result.telegram.ok
                assert not result.chat_cooldown_held

            Clock.now_at = Clock.now_at.replace(hour=16)
            repeat = alerts.publish(
                "Gateway unavailable on 2026-12-22",
                severity="critical",
                source="test-gateway",
                sns_topic_arn=page_topic,
                dedup_key="gateway-unavailable-2026-12-22",
                chat_cooldown="key",
            )
        assert chat.call_count == 2
        assert [call.kwargs["TopicArn"] for call in sns.publish.call_args_list] == [
            page_topic, page_topic, page_topic + "-muted",
        ]
        assert repeat.chat_cooldown_held
        assert not repeat.telegram.ok
        assert repeat.any_ok
        assert sum(key.endswith(".operator_chat.json") for key in store) == 2

    @pytest.mark.chat_cooldown
    def test_keyed_telegram_outage_does_not_page_sns_on_every_retry(
        self, fake_boto3_with_s3, monkeypatch,
    ) -> None:
        fake, _sts, sns, _s3, _store = fake_boto3_with_s3
        page_topic = "test-page"
        muted_topic = "test-muted"
        monkeypatch.setattr(alerts, "_resolve_sns_topic_arn", lambda _: page_topic)
        monkeypatch.setattr(alerts, "_muted_topic_arn", lambda _: muted_topic)
        monkeypatch.setattr(alerts.fleet_events, "emit_alert_event", lambda **_: True)
        failed = alerts.ChannelResult(ok=False, detail="Telegram unavailable")
        sent = alerts.ChannelResult(ok=True, detail="sent")

        def publish() -> alerts.PublishResult:
            return alerts.publish(
                "Service unavailable",
                severity="critical",
                dedup_key="service-unavailable-2026-12-21",
                chat_cooldown="key",
                action="Check the service",
            )

        with (
            patch.dict("sys.modules", {"boto3": fake}),
            patch.object(alerts, "_publish_telegram") as chat,
        ):
            def send_chat(_message, **_options) -> alerts.ChannelResult:
                if chat.call_count == 1:
                    assert publish().chat_cooldown_held
                return sent if chat.call_count == 5 else failed

            chat.side_effect = send_chat
            results = [publish() for _ in range(6)]
        assert [call.kwargs["TopicArn"] for call in sns.publish.call_args_list] == [
            page_topic, muted_topic,
        ]
        assert chat.call_count == 5
        assert [result.telegram.ok for result in results[:5]] == [False] * 4 + [True]
        assert all(result.sns.ok for result in results[:5])
        assert results[-1].dedup_skipped

    @pytest.mark.chat_cooldown
    def test_held_emission_refreshes_dedup_to_avoid_repeated_muted_records(
        self, fake_boto3_with_s3, monkeypatch,
    ) -> None:
        fake, _sts, sns, _s3, _store = fake_boto3_with_s3
        start = datetime(2026, 12, 21, tzinfo=timezone.utc)

        class Clock(datetime):
            now_at = start

            @classmethod
            def now(cls, tz=None):
                return cls.now_at.astimezone(tz)

        monkeypatch.setattr(alerts._dedup, "datetime", Clock)
        monkeypatch.setattr(alerts, "_resolve_sns_topic_arn", lambda _: "test-page")
        monkeypatch.setattr(alerts, "_muted_topic_arn", lambda _: "test-muted")
        with (
            patch.dict("sys.modules", {"boto3": fake}),
            patch.object(alerts.fleet_events, "emit_alert_event", return_value=True) as event,
            patch.object(alerts, "_publish_telegram", return_value=alerts.ChannelResult(ok=True)),
        ):
            results = []
            for minute in range(0, 121, 20):
                Clock.now_at = start + timedelta(minutes=minute)
                results.append(alerts.publish(
                    "Service unavailable",
                    severity="critical",
                    dedup_key="service-unavailable",
                    action="Check the service",
                ))
        assert [result.dedup_skipped for result in results] == [
            False, True, True, False, True, True, False,
        ]
        assert [result.chat_cooldown_held for result in results[3:]] == [True, False, False, True]
        assert [call.kwargs["TopicArn"] for call in sns.publish.call_args_list] == [
            "test-page", "test-muted", "test-muted",
        ]
        assert event.call_count == 3
        for held in event.call_args_list[1:]:
            assert held.kwargs["channels"] == {
                "sns": True, "telegram": False, "telegram_delivered": False,
            }

    @pytest.mark.chat_cooldown
    def test_per_run_keys_still_obey_folded_message_cooldown(
        self, fake_boto3_with_s3, monkeypatch,
    ) -> None:
        fake, _sts, _sns, _s3, _store = fake_boto3_with_s3
        monkeypatch.setattr(alerts.fleet_events, "emit_alert_event", lambda **_: True)
        with (
            patch.dict("sys.modules", {"boto3": fake}),
            patch.object(alerts, "_publish_telegram", return_value=alerts.ChannelResult(ok=True)) as chat,
        ):
            results = [
                alerts.publish(
                    f"Job {job} is stuck",
                    severity="critical",
                    sns=False,
                    dedup_key=f"stuck-job-{job}",
                    action="Restart the job",
                )
                for job in range(3)
            ]
        assert chat.call_count == 1
        assert [result.chat_cooldown_held for result in results] == [False, True, True]
        assert [result.any_ok for result in results] == [True, False, False]

    @pytest.mark.chat_cooldown
    def test_log_chat_notice_does_not_hold_operator_page(
        self, fake_boto3_with_s3, monkeypatch,
    ) -> None:
        fake, _sts, _sns, _s3, _store = fake_boto3_with_s3
        monkeypatch.setattr(alerts, "_resolve_log_chat", lambda: ("test-chat", None))
        monkeypatch.setattr(alerts.fleet_events, "emit_alert_event", lambda **_: True)
        with (
            patch.dict("sys.modules", {"boto3": fake}),
            patch.object(alerts, "_publish_telegram", return_value=alerts.ChannelResult(ok=True)) as chat,
        ):
            def publish(severity, destination, **options):
                return alerts.publish(
                    "Gateway unavailable",
                    severity=severity,
                    destination=destination,
                    sns=False,
                    dedup_key="gateway-unavailable",
                    chat_cooldown="key",
                    action="Check the gateway",
                    **options,
                )

            notice = publish("warning", alerts.DESTINATION_LOG_CHAT)
            page = publish("critical", alerts.DESTINATION_OPERATOR_CHAT)
            log_repeat = publish("warning", alerts.DESTINATION_LOG_CHAT, dedup_window_min=0)
            page_repeat = publish("critical", alerts.DESTINATION_OPERATOR_CHAT, dedup_window_min=0)
        assert [call.kwargs["destination"] for call in chat.call_args_list] == [
            alerts.DESTINATION_LOG_CHAT, alerts.DESTINATION_OPERATOR_CHAT,
        ]
        assert notice.telegram.ok
        assert page.telegram.ok and page.tier == "page"
        assert log_repeat.chat_cooldown_held
        assert page_repeat.chat_cooldown_held

    def test_expired_window_allows_fresh_publish(self, fake_boto3_with_s3):
        """A marker older than the window should allow a fresh publish.

        We simulate "expired" by pre-populating a marker with an
        old timestamp, then calling publish with a 60min window.
        """
        from datetime import datetime, timedelta, timezone
        import json as _json

        fake, _sts, sns, _s3, store = fake_boto3_with_s3
        marker_key = alerts._dedup_marker_key("expired-key")
        ninety_min_ago = (
            datetime.now(timezone.utc) - timedelta(minutes=90)
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        store[marker_key] = _json.dumps({
            "dedup_key": "expired-key",
            "first_published_at": ninety_min_ago,
            "last_published_at": ninety_min_ago,
            "publish_count": 1,
        }).encode()

        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(
                alerts, "_publish_telegram",
                return_value=alerts.ChannelResult(ok=True, detail="sent"),
            ):
                result = alerts.publish(
                    "anomaly", source="cost_report.py",
                    dedup_key="expired-key", dedup_window_min=60,
                )
        assert result.dedup_skipped is False
        assert sns.publish.call_count == 1
        # publish_count incremented + first_published_at preserved
        payload = _json.loads(store[marker_key])
        assert payload["publish_count"] == 2
        assert payload["first_published_at"] == ninety_min_ago

    def test_dedup_key_none_disables_dedup(self, fake_boto3_with_s3):
        """``dedup_key=None`` is the legacy path — marker never touched."""
        fake, _sts, sns, s3, _store = fake_boto3_with_s3
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(
                alerts, "_publish_telegram",
                return_value=alerts.ChannelResult(ok=True, detail="sent"),
            ):
                result = alerts.publish("anomaly", source="x")  # no dedup_key
        assert result.dedup_skipped is False
        # No DEDUP MARKER activity. Other S3 reads are allowed: `publish` also
        # reads the delivery-tier registry on every emission.
        marker_reads = [
            c for c in s3.get_object.call_args_list
            if alerts.DEDUP_MARKER_PREFIX in str(c.kwargs.get("Key", ""))
        ]
        assert marker_reads == []
        s3.put_object.assert_not_called()

    def test_failed_publish_does_not_write_marker(self, fake_boto3_with_s3):
        """A publish that failed in both channels MUST NOT latch out
        future retries by writing a marker."""
        fake, _sts, sns, s3, store = fake_boto3_with_s3
        sns.publish.side_effect = RuntimeError("sns down")
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(
                alerts, "_publish_telegram",
                return_value=alerts.ChannelResult(ok=False, detail="creds"),
            ):
                result = alerts.publish(
                    "anomaly", source="x", dedup_key="no-marker-on-fail",
                    # This test is about the MARKER, so it opts out of the raise
                    # on total non-delivery.
                    raise_on_total_failure=False,
                )
        assert result.any_ok is False
        marker_key = alerts._dedup_marker_key("no-marker-on-fail")
        assert marker_key not in store

    def test_window_none_publishes_once_then_suppresses_indefinitely(
        self, fake_boto3_with_s3,
    ):
        fake, _sts, sns, _s3, _store = fake_boto3_with_s3
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(
                alerts, "_publish_telegram",
                return_value=alerts.ChannelResult(ok=True, detail="sent"),
            ):
                alerts.publish(
                    "x", source="y", dedup_key="forever", dedup_window_min=None,
                )
                sns.publish.reset_mock()
                result = alerts.publish(
                    "x", source="y", dedup_key="forever", dedup_window_min=None,
                )
        assert result.dedup_skipped is True
        assert "forever" in result.dedup_reason
        sns.publish.assert_not_called()


class TestCliDedup:
    """CLI flag wiring for the new dedup params."""

    def test_dedup_key_flag_passes_through(self, fake_boto3_with_s3):
        fake, _sts, sns, _s3, store = fake_boto3_with_s3
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(
                alerts, "_publish_telegram",
                return_value=alerts.ChannelResult(ok=True, detail="sent"),
            ):
                rc = alerts.main([
                    "publish", "--message", "x", "--severity", "error",
                    "--dedup-key", "canary-rollback-2026052116",
                ])
        assert rc == 0
        marker_key = alerts._dedup_marker_key("canary-rollback-2026052116")
        assert marker_key in store

    def test_dedup_window_min_zero_maps_to_none(self, fake_boto3_with_s3):
        """CLI convention: --dedup-window-min 0 = forever (Python ``None``)."""
        from datetime import datetime, timedelta, timezone
        import json as _json

        fake, _sts, sns, _s3, store = fake_boto3_with_s3
        # Pre-populate a 30-day-old marker; with --dedup-window-min 0 it
        # should still suppress (forever).
        marker_key = alerts._dedup_marker_key("k")
        long_ago = (
            datetime.now(timezone.utc) - timedelta(days=30)
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        store[marker_key] = _json.dumps({
            "dedup_key": "k",
            "first_published_at": long_ago,
            "last_published_at": long_ago,
            "publish_count": 1,
        }).encode()
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(
                alerts, "_publish_telegram",
                return_value=alerts.ChannelResult(ok=True, detail="sent"),
            ):
                rc = alerts.main([
                    "publish", "--message", "x",
                    "--dedup-key", "k",
                    "--dedup-window-min", "0",
                ])
        # Exit 0 because dedup_skipped → any_ok=True
        assert rc == 0
        sns.publish.assert_not_called()

    def test_dedup_skipped_stderr_message(self, fake_boto3_with_s3, capsys):
        fake, _sts, _sns, _s3, _store = fake_boto3_with_s3
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(
                alerts, "_publish_telegram",
                return_value=alerts.ChannelResult(ok=True, detail="sent"),
            ):
                # First call publishes + writes marker.
                alerts.main([
                    "publish", "--message", "x", "--dedup-key", "k",
                ])
                capsys.readouterr()  # drain
                # Second call within window suppresses.
                rc = alerts.main([
                    "publish", "--message", "x", "--dedup-key", "k",
                ])
        captured = capsys.readouterr()
        assert rc == 0
        assert "dedup_skipped=True" in captured.err


class TestTestEnvGuard:
    """The ``PYTEST_CURRENT_TEST`` guard short-circuits real fan-out from
    inside any test process unless ``ALPHA_ENGINE_ALLOW_TEST_ALERTS`` is set,
    so that no consumer's test suite can page the operator."""

    def test_suppressed_in_test_env_without_optin(self, monkeypatch):
        # The autouse conftest sets the escape hatch for the whole lib suite;
        # remove it here to observe the guard's default-on behaviour.
        monkeypatch.delenv("ALPHA_ENGINE_ALLOW_TEST_ALERTS", raising=False)
        monkeypatch.setenv("PYTEST_CURRENT_TEST", "test_guard (call)")
        # If the guard fails to short-circuit, these explode the test rather
        # than silently reaching a real channel.
        boom_sns = MagicMock(side_effect=AssertionError("SNS reached in test env!"))
        boom_tg = MagicMock(side_effect=AssertionError("Telegram reached in test env!"))
        monkeypatch.setattr(alerts, "_publish_sns", boom_sns)
        monkeypatch.setattr(alerts, "_publish_telegram", boom_tg)

        result = alerts.publish("boom", source="x", sns=True, telegram=True)

        assert result.sns.ok is False
        assert result.telegram.ok is False
        assert "suppressed in test env" in result.sns.detail
        assert result.any_ok is False
        boom_sns.assert_not_called()
        boom_tg.assert_not_called()

    def test_optin_escape_hatch_re_enables_fanout(self, monkeypatch, fake_boto3):
        fake, _sts, _sns = fake_boto3
        monkeypatch.setenv("ALPHA_ENGINE_ALLOW_TEST_ALERTS", "1")
        monkeypatch.setenv("AWS_REGION", "us-east-1")
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(
                alerts, "_publish_telegram",
                return_value=alerts.ChannelResult(ok=True, detail="sent"),
            ):
                result = alerts.publish("boom", source="x")
        # Guard did NOT short-circuit — the mocked transports ran.
        assert result.any_ok is True


class TestDryRun:
    """``dry_run=True`` verifies a call site's argument shape without sending
    anything, also outside a test process."""

    def test_never_constructs_boto3_client(self, monkeypatch):
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        boom = MagicMock(side_effect=AssertionError("boto3.client() reached in dry-run!"))
        fake_boto3_module = MagicMock()
        fake_boto3_module.client = boom
        with patch.dict("sys.modules", {"boto3": fake_boto3_module}):
            result = alerts.publish("boom", source="x", dry_run=True)
        boom.assert_not_called()
        assert result.sns.ok is True
        assert result.telegram.ok is True

    def test_never_touches_telegram_transport(self, monkeypatch):
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        with patch.object(
            alerts, "_publish_telegram",
            side_effect=AssertionError("_publish_telegram reached in dry-run!"),
        ) as tg:
            result = alerts.publish("boom", source="x", dry_run=True)
        tg.assert_not_called()
        assert result.telegram.ok is True
        assert result.telegram.detail == "dry-run: would send"

    def test_never_calls_publish_sns(self, monkeypatch):
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        with patch.object(
            alerts, "_publish_sns",
            side_effect=AssertionError("_publish_sns reached in dry-run!"),
        ) as sns_fn:
            result = alerts.publish("boom", source="x", dry_run=True)
        sns_fn.assert_not_called()
        assert result.sns.ok is True
        assert result.sns.detail == "dry-run: would send"

    def test_writes_no_dedup_marker(self, monkeypatch):
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        with patch.object(
            alerts, "_write_dedup_marker",
            side_effect=AssertionError("_write_dedup_marker reached in dry-run!"),
        ) as write_marker:
            result = alerts.publish(
                "boom", source="x", dedup_key="dry-run-key", dry_run=True,
            )
        write_marker.assert_not_called()
        assert result.dedup_skipped is False
        assert result.sns.ok is True
        assert result.telegram.ok is True

    def test_emits_no_overseer_intake_event(self, monkeypatch):
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        from krepis import fleet_events

        with patch.object(
            fleet_events, "emit_alert_event",
            side_effect=AssertionError("emit_alert_event reached in dry-run!"),
        ) as emit:
            alerts.publish("boom", source="x", dry_run=True)
        emit.assert_not_called()

    def test_dry_run_result_shape(self, monkeypatch):
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        result = alerts.publish("boom", severity="error", source="x", dry_run=True)
        assert isinstance(result, alerts.PublishResult)
        assert result.sns == alerts.ChannelResult(ok=True, detail="dry-run: would send")
        assert result.telegram == alerts.ChannelResult(ok=True, detail="dry-run: would send")
        assert result.any_ok is True
        assert result.all_ok is True
        assert result.dedup_skipped is False

    def test_dry_run_respects_channel_disable(self, monkeypatch):
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        result = alerts.publish("boom", source="x", sns=False, telegram=False, dry_run=True)
        assert result.sns.ok is True
        assert "sns disabled" in result.sns.detail
        assert result.telegram.ok is True
        assert "telegram disabled" in result.telegram.detail

    def test_cli_dry_run_flag_returns_0(self, monkeypatch):
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        boom = MagicMock(side_effect=AssertionError("boto3.client() reached in dry-run!"))
        fake_boto3_module = MagicMock()
        fake_boto3_module.client = boom
        with patch.dict("sys.modules", {"boto3": fake_boto3_module}):
            with patch.object(
                alerts, "_publish_telegram",
                side_effect=AssertionError("_publish_telegram reached in dry-run!"),
            ):
                rc = alerts.main([
                    "publish", "--dry-run",
                    "--message", "x", "--severity", "error", "--source", "y",
                ])
        assert rc == 0
        boom.assert_not_called()


# ─── No source mute: the take-down list is the only way to quiet an alert ────


def test_publish_reads_no_mute_list(fake_boto3):
    """The SSM source mute is removed. A source the old mute named publishes
    normally, and publish never asks for an SSM client to look one up."""
    fake, _sts, sns = fake_boto3
    with patch.dict("sys.modules", {"boto3": fake}):
        with patch.object(
            alerts, "_publish_telegram",
            return_value=alerts.ChannelResult(ok=True, detail="sent"),
        ):
            result = alerts.publish("deploy failed", source="metron/deploy")
    assert result.muted is False
    sns.publish.assert_called_once()
    assert "ssm" not in [c.args[0] for c in fake.client.call_args_list]
    assert not hasattr(alerts, "DEFAULT_MUTE_SSM_PARAM")


# ── Condition lifecycle: the open/clear pair ─────────────────────────────────
#
# A clear has to be PAIRABLE (identity_key), MACHINE-READABLE (state on the
# event), and must NEVER PUSH.


class TestFormatMessageState:
    def test_cleared_carries_visible_marker(self):
        out = alerts._format_message("disk high", "info", "box-health", "cleared")
        assert out == "[INFO] box-health: RESOLVED — disk high"

    def test_opened_renders_exactly_as_before(self):
        assert (
            alerts._format_message("boom", "error", "src", "opened")
            == "[ERROR] src: boom"
        )

    def test_still_open_renders_exactly_as_before(self):
        assert (
            alerts._format_message("boom", "error", "src", "still_open")
            == "[ERROR] src: boom"
        )

    def test_default_state_is_opened(self):
        assert alerts._format_message("boom", "error", "src") == "[ERROR] src: boom"


class TestPublishState:
    def test_unknown_state_raises(self, fake_boto3):
        with pytest.raises(ValueError, match="unknown state"):
            alerts.publish("boom", state="resolved")

    def test_state_and_identity_reach_the_event(self, fake_boto3, monkeypatch):
        monkeypatch.setenv("ALPHA_ENGINE_ALLOW_TEST_ALERTS", "1")
        monkeypatch.setenv("AWS_REGION", "us-east-1")
        fake, _sts, _sns = fake_boto3
        captured = {}

        def _capture(**kwargs):
            captured.update(kwargs)
            return True

        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(
                alerts, "_publish_telegram",
                return_value=alerts.ChannelResult(ok=True, detail="sent"),
            ):
                with patch.object(alerts.fleet_events, "emit_alert_event", _capture):
                    result = alerts.publish(
                        "boom", source="box-health",
                        state="still_open", identity_key="unit-x-1234",
                    )
        assert captured["state"] == "still_open"
        assert captured["identity_key"] == "unit-x-1234"
        assert result.state == "still_open"
        assert result.identity_key == "unit-x-1234"

    def test_identity_key_defaults_to_dedup_key(self, fake_boto3, monkeypatch):
        # Pre-existing dedup-keyed publishers become pairable without touching
        # their call sites.
        monkeypatch.setenv("ALPHA_ENGINE_ALLOW_TEST_ALERTS", "1")
        monkeypatch.setenv("AWS_REGION", "us-east-1")
        fake, _sts, _sns = fake_boto3
        captured = {}

        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(alerts, "_check_dedup_marker", return_value=(False, "")):
                with patch.object(alerts, "_write_dedup_marker"):
                    with patch.object(
                        alerts, "_publish_telegram",
                        return_value=alerts.ChannelResult(ok=True, detail="sent"),
                    ):
                        with patch.object(
                            alerts.fleet_events, "emit_alert_event",
                            lambda **kw: captured.update(kw),
                        ):
                            result = alerts.publish("boom", dedup_key="dk-1")
        assert captured["identity_key"] == "dk-1"
        assert result.identity_key == "dk-1"

    def test_default_state_is_opened_on_the_event(self, fake_boto3, monkeypatch):
        monkeypatch.setenv("ALPHA_ENGINE_ALLOW_TEST_ALERTS", "1")
        monkeypatch.setenv("AWS_REGION", "us-east-1")
        fake, _sts, _sns = fake_boto3
        captured = {}
        with patch.dict("sys.modules", {"boto3": fake}):
            with patch.object(
                alerts, "_publish_telegram",
                return_value=alerts.ChannelResult(ok=True, detail="sent"),
            ):
                with patch.object(
                    alerts.fleet_events, "emit_alert_event",
                    lambda **kw: captured.update(kw),
                ):
                    alerts.publish("boom")
        assert captured["state"] == "opened"


class TestPublishTelegramSilent:
    def test_silent_true_forces_no_push_at_pushing_severity(self):
        sent = {}

        def _send(msg, disable_notification=False, **kwargs):
            # `**kwargs` absorbs the destination overrides (`chat_id`,
            # `message_thread_id`) the routing tier passes; these cases pin
            # the BUZZ decision, which routing must not disturb.
            sent["disable_notification"] = disable_notification
            sent["chat_id"] = kwargs.get("chat_id")
            return True

        with patch.dict(
            "sys.modules",
            {"krepis.telegram": MagicMock(send_message=_send)},
        ):
            alerts._publish_telegram("m", severity="critical", silent=True)
        assert sent["disable_notification"] is True

    def test_silent_none_keeps_severity_default(self):
        sent = {}

        def _send(msg, disable_notification=False, **kwargs):
            # `**kwargs` absorbs the destination overrides (`chat_id`,
            # `message_thread_id`) the routing tier passes; these cases pin
            # the BUZZ decision, which routing must not disturb.
            sent["disable_notification"] = disable_notification
            sent["chat_id"] = kwargs.get("chat_id")
            return True

        with patch.dict(
            "sys.modules",
            {"krepis.telegram": MagicMock(send_message=_send)},
        ):
            alerts._publish_telegram("m", severity="critical", silent=None)
        assert sent["disable_notification"] is False

    def test_silent_false_forces_push_at_non_pushing_severity(self):
        sent = {}

        def _send(msg, disable_notification=False, **kwargs):
            # `**kwargs` absorbs the destination overrides (`chat_id`,
            # `message_thread_id`) the routing tier passes; these cases pin
            # the BUZZ decision, which routing must not disturb.
            sent["disable_notification"] = disable_notification
            sent["chat_id"] = kwargs.get("chat_id")
            return True

        with patch.dict(
            "sys.modules",
            {"krepis.telegram": MagicMock(send_message=_send)},
        ):
            alerts._publish_telegram("m", severity="info", silent=False)
        # `silent=False` is an EXPLICIT push override, symmetric with
        # `silent=True`, not a synonym for `None`. A daily digest that must be
        # seen is a legitimate `info`-severity push; severity stays the
        # routing key, `silent` is the push key.
        assert sent["disable_notification"] is False

    def test_silent_none_keeps_the_severity_default_at_non_pushing_severity(
        self,
    ):
        sent = {}

        def _send(msg, disable_notification=False, **kwargs):
            sent["disable_notification"] = disable_notification
            return True

        with patch.dict(
            "sys.modules",
            {"krepis.telegram": MagicMock(send_message=_send)},
        ):
            alerts._publish_telegram("m", severity="info", silent=None)
        assert sent["disable_notification"] is True


class TestPublishClear:
    def test_requires_identity_key(self):
        with pytest.raises(ValueError, match="identity_key is required"):
            alerts.publish_clear("all good", identity_key="")

    def test_clear_is_info_cleared_silent_and_undeduped(self, monkeypatch):
        monkeypatch.setattr(alerts.alert_tiers, "clear_streak", lambda *a: None)
        captured = {}

        def _fake_publish(message, **kwargs):
            captured["message"] = message
            captured.update(kwargs)
            return alerts.PublishResult()

        monkeypatch.setattr(alerts, "publish", _fake_publish)
        alerts.publish_clear(
            "timer job failing: x", identity_key="key-1", source="box-health"
        )
        assert captured["severity"] == alerts.CLEAR_SEVERITY == "info"
        assert captured["state"] == "cleared"
        assert captured["identity_key"] == "key-1"
        assert captured["silent"] is True
        # The load-bearing one: a clear must NOT carry the page's dedup key,
        # or the page's own still-live marker swallows its terminator.
        assert captured["dedup_key"] is None

    def test_clear_never_pushes_even_if_info_starts_pushing(
        self, fake_boto3, monkeypatch
    ):
        # Guards against widening SEVERITY_PHONE_PUSH, which would make every
        # all-clear buzz a phone.
        monkeypatch.setenv("ALPHA_ENGINE_ALLOW_TEST_ALERTS", "1")
        monkeypatch.setenv("AWS_REGION", "us-east-1")
        monkeypatch.setattr(
            alerts, "SEVERITY_PHONE_PUSH",
            frozenset({"info", "warning", "error", "critical"}),
        )
        fake, _sts, _sns = fake_boto3
        sent = {}

        def _send(msg, disable_notification=False, **kwargs):
            sent["disable_notification"] = disable_notification
            sent["text"] = msg
            sent["chat_id"] = kwargs.get("chat_id")
            return True

        with patch.dict("sys.modules", {"boto3": fake, "krepis.telegram": MagicMock(send_message=_send)}):
            with patch.object(alerts.fleet_events, "emit_alert_event", lambda **kw: True):
                alerts.publish_clear(
                    "disk high: root >=80% used",
                    identity_key="k", source="box-health",
                )
        assert sent["disable_notification"] is True
        assert sent["text"].startswith("[INFO] box-health: RESOLVED — ")

    def test_clear_dry_run_sends_nothing_and_reports_state(self):
        result = alerts.publish_clear("x", identity_key="k", dry_run=True)
        assert result.any_ok is True
        assert result.state == "cleared"
        assert result.identity_key == "k"


@pytest.fixture
def streak_env(tmp_path, monkeypatch, fake_boto3_with_s3):
    """A page row behind a streak gate, with the real S3 marker functions.

    The registry is a local file; the S3 client is backed by the fixture's
    in-memory store, so ``record_open`` writes are what ``consecutive_count``
    reads on the next call. None of the three streak functions is replaced.
    """
    fake, _sts, _sns, s3, store = fake_boto3_with_s3
    monkeypatch.setenv("ALPHA_ENGINE_ALLOW_TEST_ALERTS", "1")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setattr(alerts.fleet_events, "emit_alert_event", lambda **_: True)
    monkeypatch.setattr(
        alerts, "_publish_telegram",
        lambda *a, **k: alerts.ChannelResult(ok=True, detail="sent"),
    )
    monkeypatch.setattr(alerts, "_resolve_log_chat", lambda: (None, None))
    registry_path = tmp_path / "alert_tier_registry.json"

    def set_entries(entries):
        doc = {
            "schema_version": 1,
            "generated_at": "2026-09-09T00:00:00+00:00",
            "source_digest": "sha256:test",
            "colliding_sources": [],
            "entries": entries,
            "muted_topics": {},
        }
        registry_path.write_text(json.dumps(doc))
        monkeypatch.setenv(alerts.alert_tiers.REGISTRY_PATH_ENV, str(registry_path))
        alerts.alert_tiers.reset_cache()

    set_entries([
        {"class": "box_health", "source": "box-health", "tier": "page",
         "severities": ["critical"], "page_after_consecutive": 2},
    ])
    with patch.dict("sys.modules", {"boto3": fake}):
        yield set_entries, s3, store
    alerts.alert_tiers.reset_cache()


class TestConsecutiveDetectionGate:
    """``publish`` holds the first detection and pages on the second."""

    SOURCE = "box-health"
    IDENTITY = "box-health:timer-1"
    TOPIC = "arn:aws:sns:us-east-1:000000000000:alpha-engine-alerts"

    def _publish(self, identity=None):
        return alerts.publish(
            "box health check failed",
            severity="critical",
            source=self.SOURCE,
            identity_key=identity or self.IDENTITY,
            sns_topic_arn=self.TOPIC,
        )

    def test_first_detection_is_held_then_second_pages(self, streak_env):
        _set_entries, _s3, _store = streak_env
        first = self._publish()
        second = self._publish()
        assert first.tier == alerts.alert_tiers.TIER_NOTIFY_SILENT
        assert first.streak_held is True
        assert second.tier == alerts.alert_tiers.TIER_PAGE
        assert second.streak_held is False

    def test_clear_resets_the_streak_so_the_next_detection_is_held_again(
        self, streak_env
    ):
        _set_entries, _s3, _store = streak_env
        first = self._publish()
        second = self._publish()
        assert first.streak_held is True
        assert second.tier == alerts.alert_tiers.TIER_PAGE
        alerts.publish_clear(
            "box health recovered",
            identity_key=self.IDENTITY,
            source=self.SOURCE,
            sns_topic_arn=self.TOPIC,
        )
        after_clear = self._publish()
        assert after_clear.tier == alerts.alert_tiers.TIER_NOTIFY_SILENT
        assert after_clear.streak_held is True

    def test_access_denied_reading_the_count_pages_the_first_detection(
        self, streak_env
    ):
        from botocore.exceptions import ClientError

        _set_entries, s3, _store = streak_env
        s3.get_object.side_effect = ClientError(
            {"Error": {"Code": "AccessDenied", "Message": "denied"}},
            "GetObject",
        )
        result = self._publish()
        assert result.tier == alerts.alert_tiers.TIER_PAGE
        assert result.streak_held is False
        assert "streak state unreadable" in result.tier_reason

    def test_another_identity_has_its_own_count(self, streak_env):
        _set_entries, _s3, _store = streak_env
        first_a = self._publish("identity-a")
        first_b = self._publish("identity-b")
        second_a = self._publish("identity-a")
        second_b = self._publish("identity-b")
        assert first_a.streak_held is True
        assert first_b.streak_held is True
        assert second_a.tier == alerts.alert_tiers.TIER_PAGE
        assert second_b.tier == alerts.alert_tiers.TIER_PAGE

    def test_row_without_page_after_consecutive_pages_first_and_writes_no_count(
        self, streak_env
    ):
        set_entries, _s3, store = streak_env
        set_entries([
            {"class": "box_health", "source": "box-health", "tier": "page",
             "severities": ["critical"]},
        ])
        result = self._publish()
        assert result.tier == alerts.alert_tiers.TIER_PAGE
        assert result.streak_held is False
        assert not any(
            key.startswith(alerts.alert_tiers.STREAK_MARKER_PREFIX)
            for key in store
        )


class TestCliLifecycle:
    def test_clear_subcommand_dry_run_exits_zero(self, capsys):
        rc = alerts.main(
            ["clear", "--message", "ok now", "--identity-key", "k-1", "--dry-run"]
        )
        assert rc == 0
        assert "identity_key='k-1'" in capsys.readouterr().err

    def test_clear_subcommand_requires_identity_key(self):
        with pytest.raises(SystemExit):
            alerts.main(["clear", "--message", "ok now"])

    def test_publish_state_flag_rejects_unknown_value(self):
        with pytest.raises(SystemExit):
            alerts.main(["publish", "--message", "m", "--state", "resolved"])

    def test_publish_forwards_state_and_identity(self, monkeypatch):
        captured = {}

        def _fake_publish(message, **kwargs):
            captured.update(kwargs)
            return alerts.PublishResult(
                sns=alerts.ChannelResult(ok=True, detail="ok")
            )

        monkeypatch.setattr(alerts, "publish", _fake_publish)
        rc = alerts.main(
            [
                "publish", "--message", "m",
                "--state", "still_open", "--identity-key", "id-9",
            ]
        )
        assert rc == 0
        assert captured["state"] == "still_open"
        assert captured["identity_key"] == "id-9"


# ── Delivery DESTINATION tier ────────────────────────────────────────────────
# These assert the DESTINATION and the delivery decision, never the message
# text: the same body is correct in the operator chat and in the log chat, so a
# test that pins the string cannot catch a wrong tier.


class TestResolveDestination:
    """The pure decision function. No secrets, no transport."""

    def test_incident_severity_goes_to_the_operator_chat(self):
        for sev in sorted(alerts.SEVERITY_PHONE_PUSH):
            dest, _ = alerts.resolve_destination(sev, log_chat_id="-100777")
            assert dest == alerts.DESTINATION_OPERATOR_CHAT

    def test_incident_severity_is_not_diverted_by_a_console_artifact(self):
        # An artifact argument is evidence for a NON-incident finding. It must
        # never be a way to keep a real page out of the incident channel.
        dest, _ = alerts.resolve_destination(
            "critical", console_artifact="s3://console/x.json", log_chat_id="-100777"
        )
        assert dest == alerts.DESTINATION_OPERATOR_CHAT

    def test_non_incident_severity_goes_to_the_log_chat_when_configured(self):
        for sev in ("info", "warning", "notice"):
            dest, _ = alerts.resolve_destination(sev, log_chat_id="-100777")
            assert dest == alerts.DESTINATION_LOG_CHAT

    def test_console_artifact_used_only_when_no_log_chat(self):
        dest, _ = alerts.resolve_destination(
            "info", console_artifact="s3://console/x.json", log_chat_id=None
        )
        assert dest == alerts.DESTINATION_CONSOLE_ONLY

    def test_log_chat_wins_over_console_artifact(self):
        # Both configured is not ambiguous: a chat a human reads beats a
        # surface they must go and look at.
        dest, _ = alerts.resolve_destination(
            "info", console_artifact="s3://console/x.json", log_chat_id="-100777"
        )
        assert dest == alerts.DESTINATION_LOG_CHAT

    def test_neither_configured_falls_back_to_the_operator_chat(self, caplog):
        with caplog.at_level("WARNING"):
            dest, reason = alerts.resolve_destination("info")
        assert dest == alerts.DESTINATION_OPERATOR_CHAT
        assert reason.startswith("fallback")
        assert any(r.levelname == "WARNING" for r in caplog.records)

    def test_explicit_operator_chat_override(self):
        dest, _ = alerts.resolve_destination(
            "info",
            destination=alerts.DESTINATION_OPERATOR_CHAT,
            log_chat_id="-100777",
        )
        assert dest == alerts.DESTINATION_OPERATOR_CHAT

    def test_explicit_log_chat_without_config_falls_back_loudly(self, caplog):
        with caplog.at_level("WARNING"):
            dest, reason = alerts.resolve_destination(
                "info", destination=alerts.DESTINATION_LOG_CHAT, log_chat_id=None
            )
        assert dest == alerts.DESTINATION_OPERATOR_CHAT
        assert reason.startswith("fallback")
        assert any(r.levelname == "WARNING" for r in caplog.records)

    def test_explicit_console_only_without_evidence_falls_back_loudly(self, caplog):
        # console_artifact is the EVIDENCE, not a formality: without it,
        # console_only is indistinguishable from a drop.
        with caplog.at_level("WARNING"):
            dest, reason = alerts.resolve_destination(
                "info", destination=alerts.DESTINATION_CONSOLE_ONLY
            )
        assert dest == alerts.DESTINATION_OPERATOR_CHAT
        assert reason.startswith("fallback")
        assert any(r.levelname == "WARNING" for r in caplog.records)

    def test_no_input_combination_resolves_to_nothing(self):
        # The invariant, exhaustively: every reachable combination names a
        # destination that DELIVERS. There is no "dropped" outcome to return.
        for sev in ("info", "warning", "error", "critical"):
            for dest_arg in (None, *alerts.ALERT_DESTINATIONS):
                for artifact in (None, "s3://console/x.json"):
                    for log_chat in (None, "-100777"):
                        dest, reason = alerts.resolve_destination(
                            sev,
                            destination=dest_arg,
                            console_artifact=artifact,
                            log_chat_id=log_chat,
                        )
                        assert dest in alerts.ALERT_DESTINATIONS
                        assert reason
                        if dest == alerts.DESTINATION_CONSOLE_ONLY:
                            assert artifact, (
                                "console_only without an artifact is a silent drop"
                            )
                        if dest == alerts.DESTINATION_LOG_CHAT:
                            assert log_chat

    def test_unknown_destination_raises(self):
        with pytest.raises(ValueError, match="unknown destination"):
            alerts.resolve_destination("info", destination="somewhere-else")


class TestResolveLogChat:
    """Secret resolution for the log destination."""

    def test_unset_secret_resolves_to_no_log_chat(self, monkeypatch):
        monkeypatch.setattr(
            "krepis.secrets.get_secret", lambda name, **kw: None
        )
        assert alerts._resolve_log_chat() == (None, None)

    def test_chat_and_thread_are_resolved(self, monkeypatch):
        values = {
            alerts.TELEGRAM_LOG_CHAT_PARAM: "-1001234",
            alerts.TELEGRAM_LOG_THREAD_PARAM: "42",
        }
        monkeypatch.setattr(
            "krepis.secrets.get_secret", lambda name, **kw: values.get(name)
        )
        assert alerts._resolve_log_chat() == ("-1001234", 42)

    def test_unparseable_thread_id_degrades_to_the_chat_not_to_nothing(
        self, monkeypatch, caplog
    ):
        values = {
            alerts.TELEGRAM_LOG_CHAT_PARAM: "-1001234",
            alerts.TELEGRAM_LOG_THREAD_PARAM: "general",
        }
        monkeypatch.setattr(
            "krepis.secrets.get_secret", lambda name, **kw: values.get(name)
        )
        with caplog.at_level("WARNING"):
            assert alerts._resolve_log_chat() == ("-1001234", None)
        assert any(r.levelname == "WARNING" for r in caplog.records)

    def test_thread_lookup_failure_still_yields_the_chat(self, monkeypatch):
        # A readable chat id plus an unreadable topic id must degrade to
        # "the log chat, no topic", not to "no log chat" — the latter would
        # push routine traffic back into the incident channel.
        def _get(name, **kw):
            if name == alerts.TELEGRAM_LOG_CHAT_PARAM:
                return "-1001234"
            raise RuntimeError("ssm unreachable for the thread id")

        monkeypatch.setattr("krepis.secrets.get_secret", _get)
        assert alerts._resolve_log_chat() == ("-1001234", None)

    def test_secrets_backend_failure_is_not_fatal(self, monkeypatch):
        def _boom(name, **kw):
            raise RuntimeError("ssm unreachable")

        monkeypatch.setattr("krepis.secrets.get_secret", _boom)
        assert alerts._resolve_log_chat() == (None, None)


@pytest.fixture
def routed_publish(monkeypatch, fake_boto3):
    """Run a REAL ``alerts.publish`` with every transport captured.

    Returns ``(run, sends, sns_client)``. ``run(log_chat=..., **kwargs)``
    publishes with the log-chat config named by ``log_chat`` (a
    ``(chat_id, thread_id)`` tuple, i.e. what ``_resolve_log_chat`` would
    return) and appends one dict per Telegram send to ``sends`` — so an
    empty ``sends`` list is itself the assertion that no chat was touched.
    """
    fake, _sts, sns_client = fake_boto3
    monkeypatch.setenv("ALPHA_ENGINE_ALLOW_TEST_ALERTS", "1")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setattr(alerts.fleet_events, "emit_alert_event", lambda **kw: True)
    sends: list[dict] = []

    def _send(
        text,
        disable_notification=False,
        bot_token=None,
        chat_id=None,
        message_thread_id=None,
    ):
        sends.append(
            {
                "text": text,
                "disable_notification": disable_notification,
                "chat_id": chat_id,
                "message_thread_id": message_thread_id,
            }
        )
        return True

    def _run(log_chat=(None, None), **kwargs):
        monkeypatch.setattr(alerts, "_resolve_log_chat", lambda: log_chat)
        with patch.dict(
            "sys.modules",
            {"boto3": fake, "krepis.telegram": MagicMock(send_message=_send)},
        ):
            return alerts.publish("boom", source="box-health", **kwargs)

    return _run, sends, sns_client


class TestPublishDestinationRouting:
    """End-to-end: which chat did the message actually go to?"""

    def test_error_reaches_the_operator_chat_with_the_buzz(self, routed_publish):
        run, sends, _sns = routed_publish
        result = run(log_chat=("-1001234", None), severity="error")
        assert result.telegram_destination == alerts.DESTINATION_OPERATOR_CHAT
        assert len(sends) == 1
        # chat_id=None means send_message resolves TELEGRAM_CHAT_ID — the
        # operator channel — rather than being handed the log override.
        assert sends[0]["chat_id"] is None
        assert sends[0]["disable_notification"] is False

    def test_critical_reaches_the_operator_chat_with_the_buzz(self, routed_publish):
        run, sends, _sns = routed_publish
        result = run(log_chat=("-1001234", None), severity="critical")
        assert result.telegram_destination == alerts.DESTINATION_OPERATOR_CHAT
        assert sends[0]["chat_id"] is None
        assert sends[0]["disable_notification"] is False

    def test_info_with_a_log_chat_goes_there_and_not_to_the_operator(
        self, routed_publish
    ):
        run, sends, _sns = routed_publish
        result = run(log_chat=("-1001234", 42), severity="info")
        assert result.telegram_destination == alerts.DESTINATION_LOG_CHAT
        assert len(sends) == 1
        assert sends[0]["chat_id"] == "-1001234"
        assert sends[0]["message_thread_id"] == 42
        assert "log_chat" in result.telegram.detail

    def test_warning_with_a_log_chat_goes_there_and_not_to_the_operator(
        self, routed_publish
    ):
        run, sends, _sns = routed_publish
        result = run(log_chat=("-1001234", None), severity="warning")
        assert result.telegram_destination == alerts.DESTINATION_LOG_CHAT
        assert sends[0]["chat_id"] == "-1001234"
        assert sends[0]["message_thread_id"] is None

    def test_console_artifact_and_no_log_chat_touches_neither_chat(
        self, routed_publish
    ):
        run, sends, _sns = routed_publish
        result = run(
            log_chat=(None, None),
            severity="info",
            console_artifact="s3://alpha-engine-console/fleet_checks/box-health.json",
        )
        assert result.telegram_destination == alerts.DESTINATION_CONSOLE_ONLY
        assert sends == []
        # Delivered, not failed: the finding is on the console and the SNS
        # record was written. A Bash caller's `|| echo failed` must not fire.
        assert result.telegram.ok is True
        assert result.any_ok is True
        assert "console_only" in result.telegram.detail
        assert "s3://alpha-engine-console/fleet_checks/box-health.json" in (
            result.telegram.detail
        )

    def test_console_only_still_pages_at_an_incident_severity(self, routed_publish):
        run, sends, _sns = routed_publish
        result = run(
            log_chat=(None, None),
            severity="error",
            console_artifact="s3://console/x.json",
        )
        assert result.telegram_destination == alerts.DESTINATION_OPERATOR_CHAT
        assert sends[0]["chat_id"] is None
        assert sends[0]["disable_notification"] is False

    def test_neither_configured_falls_back_to_the_operator_chat_loudly(
        self, routed_publish, caplog
    ):
        # THE invariant: without configuration nothing is routed away from the
        # operator chat. Noisy, and never silent.
        run, sends, _sns = routed_publish
        with caplog.at_level("WARNING"):
            result = run(log_chat=(None, None), severity="warning")
        assert result.telegram_destination == alerts.DESTINATION_OPERATOR_CHAT
        assert len(sends) == 1
        assert sends[0]["chat_id"] is None
        # Still no buzz — the buzz tier is unchanged by this work.
        assert sends[0]["disable_notification"] is True
        assert result.destination_reason.startswith("fallback")
        assert any(r.levelname == "WARNING" for r in caplog.records)

    def test_explicit_destination_overrides_the_severity_default(
        self, routed_publish
    ):
        run, sends, _sns = routed_publish
        result = run(
            log_chat=("-1001234", None),
            severity="error",
            destination=alerts.DESTINATION_LOG_CHAT,
        )
        assert result.telegram_destination == alerts.DESTINATION_LOG_CHAT
        assert sends[0]["chat_id"] == "-1001234"

    def test_unknown_destination_raises_from_publish(self, routed_publish):
        run, _sends, _sns = routed_publish
        with pytest.raises(ValueError, match="unknown destination"):
            run(severity="info", destination="nowhere")

    def test_telegram_false_records_no_destination(self, routed_publish):
        run, sends, _sns = routed_publish
        result = run(log_chat=("-1001234", None), severity="info", telegram=False)
        assert sends == []
        assert result.telegram_destination is None


class TestSnsIsUnaffectedByRouting:
    """SNS is the durable record. Routing must not move, mute or reshape it."""

    def _sns_call(self, run, sns_client, **kwargs):
        sns_client.publish.reset_mock()
        run(**kwargs)
        assert sns_client.publish.call_count == 1
        return dict(sns_client.publish.call_args.kwargs)

    def test_identical_across_every_destination(self, routed_publish):
        run, _sends, sns_client = routed_publish
        to_log = self._sns_call(
            run, sns_client, log_chat=("-1001234", None), severity="warning"
        )
        to_console = self._sns_call(
            run,
            sns_client,
            log_chat=(None, None),
            severity="warning",
            console_artifact="s3://console/x.json",
        )
        fallback = self._sns_call(
            run, sns_client, log_chat=(None, None), severity="warning"
        )
        assert to_log == to_console == fallback

    def test_sns_still_publishes_when_telegram_is_console_only(self, routed_publish):
        run, _sends, sns_client = routed_publish
        result = run(
            log_chat=(None, None),
            severity="info",
            console_artifact="s3://console/x.json",
        )
        assert sns_client.publish.call_count == 1
        assert result.sns.ok is True

    def test_incident_and_non_incident_differ_only_by_the_severity_tag(
        self, routed_publish
    ):
        run, _sends, sns_client = routed_publish
        err = self._sns_call(
            run, sns_client, log_chat=("-1001234", None), severity="error"
        )
        warn = self._sns_call(
            run, sns_client, log_chat=("-1001234", None), severity="warning"
        )
        assert err["TopicArn"] == warn["TopicArn"]
        assert err["Message"].replace("[ERROR]", "") == warn["Message"].replace(
            "[WARNING]", ""
        )


class TestPublishClearRouting:
    """A recovery inherits the routing; it is not a special case."""

    def test_clear_goes_to_the_log_chat_when_configured(
        self, monkeypatch, fake_boto3
    ):
        fake, _sts, _sns = fake_boto3
        monkeypatch.setenv("ALPHA_ENGINE_ALLOW_TEST_ALERTS", "1")
        monkeypatch.setenv("AWS_REGION", "us-east-1")
        monkeypatch.setattr(alerts.fleet_events, "emit_alert_event", lambda **kw: True)
        monkeypatch.setattr(alerts, "_resolve_log_chat", lambda: ("-1005555", 7))
        sends: list[dict] = []

        def _send(text, disable_notification=False, chat_id=None, message_thread_id=None, bot_token=None):
            sends.append({"chat_id": chat_id, "thread": message_thread_id,
                          "disable_notification": disable_notification})
            return True

        with patch.dict(
            "sys.modules",
            {"boto3": fake, "krepis.telegram": MagicMock(send_message=_send)},
        ):
            result = alerts.publish_clear(
                "disk high cleared", identity_key="k-1", source="box-health"
            )
        assert result.telegram_destination == alerts.DESTINATION_LOG_CHAT
        assert sends[0]["chat_id"] == "-1005555"
        assert sends[0]["thread"] == 7
        assert sends[0]["disable_notification"] is True

    def test_clear_with_a_console_artifact_touches_no_chat(
        self, monkeypatch, fake_boto3
    ):
        fake, _sts, sns_client = fake_boto3
        monkeypatch.setenv("ALPHA_ENGINE_ALLOW_TEST_ALERTS", "1")
        monkeypatch.setenv("AWS_REGION", "us-east-1")
        monkeypatch.setattr(alerts.fleet_events, "emit_alert_event", lambda **kw: True)
        monkeypatch.setattr(alerts, "_resolve_log_chat", lambda: (None, None))
        sends: list[dict] = []

        def _send(text, **kw):
            sends.append(kw)
            return True

        with patch.dict(
            "sys.modules",
            {"boto3": fake, "krepis.telegram": MagicMock(send_message=_send)},
        ):
            result = alerts.publish_clear(
                "disk high cleared",
                identity_key="k-1",
                console_artifact="s3://console/box-health.json",
            )
        assert result.telegram_destination == alerts.DESTINATION_CONSOLE_ONLY
        assert sends == []
        # The durable record of the recovery is still written.
        assert sns_client.publish.call_count == 1
        assert result.any_ok is True

    def test_clear_falls_back_to_the_operator_chat_when_unconfigured(
        self, monkeypatch, fake_boto3, caplog
    ):
        fake, _sts, _sns = fake_boto3
        monkeypatch.setenv("ALPHA_ENGINE_ALLOW_TEST_ALERTS", "1")
        monkeypatch.setenv("AWS_REGION", "us-east-1")
        monkeypatch.setattr(alerts.fleet_events, "emit_alert_event", lambda **kw: True)
        monkeypatch.setattr(alerts, "_resolve_log_chat", lambda: (None, None))
        sends: list[dict] = []

        def _send(text, disable_notification=False, chat_id=None, message_thread_id=None, bot_token=None):
            sends.append({"chat_id": chat_id, "disable_notification": disable_notification})
            return True

        with patch.dict(
            "sys.modules",
            {"boto3": fake, "krepis.telegram": MagicMock(send_message=_send)},
        ):
            with caplog.at_level("WARNING"):
                result = alerts.publish_clear("cleared", identity_key="k-1")
        assert result.telegram_destination == alerts.DESTINATION_OPERATOR_CHAT
        assert sends[0]["chat_id"] is None
        assert sends[0]["disable_notification"] is True
        assert result.destination_reason.startswith("fallback")
        assert any(r.levelname == "WARNING" for r in caplog.records)

    def test_clear_passes_routing_arguments_through(self, monkeypatch):
        monkeypatch.setattr(alerts.alert_tiers, "clear_streak", lambda *a: None)
        captured = {}

        def _fake_publish(message, **kwargs):
            captured.update(kwargs)
            return alerts.PublishResult()

        monkeypatch.setattr(alerts, "publish", _fake_publish)
        alerts.publish_clear(
            "x",
            identity_key="k",
            destination=alerts.DESTINATION_LOG_CHAT,
            console_artifact="s3://console/x.json",
        )
        assert captured["destination"] == alerts.DESTINATION_LOG_CHAT
        assert captured["console_artifact"] == "s3://console/x.json"


class TestPublicDestinationApi:
    def test_legacy_severity_names_are_still_exported(self):
        # CONTRIBUTING.md: the public API is additive-only. Consumers pin
        # krepis; a rename breaks them at import time.
        assert alerts.SEVERITY_PHONE_PUSH == frozenset({"error", "critical"})
        assert alerts.SEVERITY_PUSH is alerts.SEVERITY_PHONE_PUSH

    def test_destination_constants_are_public_and_complete(self):
        assert alerts.ALERT_DESTINATIONS == (
            alerts.DESTINATION_OPERATOR_CHAT,
            alerts.DESTINATION_LOG_CHAT,
            alerts.DESTINATION_CONSOLE_ONLY,
        )
        assert alerts.TELEGRAM_LOG_CHAT_PARAM == "TELEGRAM_LOG_CHAT_ID"
        assert alerts.TELEGRAM_LOG_THREAD_PARAM == "TELEGRAM_LOG_MESSAGE_THREAD_ID"

    def test_parameter_constants_are_named_for_what_they_hold(self):
        # They hold a PARAMETER NAME, never a value. The `_PARAM` suffix is
        # what keeps a reader — and CodeQL's clear-text-logging name
        # heuristic — from treating a logged config key as a logged
        # credential. Renaming them back re-raises 3 of the 4 alerts this
        # module was red for.
        assert not any(
            n.endswith("_SECRET")
            for n in dir(alerts)
            if n.startswith("TELEGRAM_")
        )


class TestCliDestination:
    def test_flags_forward_to_publish(self, monkeypatch):
        captured = {}

        def _fake_publish(message, **kwargs):
            captured.update(kwargs)
            return alerts.PublishResult(sns=alerts.ChannelResult(ok=True, detail="ok"))

        monkeypatch.setattr(alerts, "publish", _fake_publish)
        rc = alerts.main(
            [
                "publish", "--message", "m", "--severity", "info",
                "--destination", "console_only",
                "--console-artifact", "s3://console/x.json",
            ]
        )
        assert rc == 0
        assert captured["destination"] == "console_only"
        assert captured["console_artifact"] == "s3://console/x.json"

    def test_clear_flags_forward(self, monkeypatch):
        captured = {}

        def _fake_publish_clear(message, **kwargs):
            captured.update(kwargs)
            return alerts.PublishResult(sns=alerts.ChannelResult(ok=True, detail="ok"))

        monkeypatch.setattr(alerts, "publish_clear", _fake_publish_clear)
        rc = alerts.main(
            [
                "clear", "--message", "m", "--identity-key", "k",
                "--destination", "log_chat",
            ]
        )
        assert rc == 0
        assert captured["destination"] == "log_chat"

    def test_unknown_destination_rejected_by_argparse(self):
        with pytest.raises(SystemExit):
            alerts.main(["publish", "--message", "m", "--destination", "nowhere"])

    def test_stderr_names_the_destination(self, monkeypatch, capsys):
        monkeypatch.setattr(
            alerts, "publish",
            lambda message, **kw: alerts.PublishResult(
                sns=alerts.ChannelResult(ok=True, detail="ok"),
                telegram_destination=alerts.DESTINATION_LOG_CHAT,
            ),
        )
        alerts.main(["publish", "--message", "m", "--severity", "info"])
        assert "destination=log_chat" in capsys.readouterr().err


class TestDestinationReasonLeaksNoChatId:
    """Routing telemetry must be safe to serialize into a run log.

    `PublishResult.destination_reason`, `PublishResult.telegram.detail` and
    every log record of this module end up in shipped logs. A Telegram chat id
    addresses a channel that the bot token can post into, so it must not appear
    there.

    The fake ids below are deliberately distinctive so a passing assertion
    means the value is genuinely absent, not that a substring happened not
    to collide.
    """

    FAKE_CHAT_ID = "-1009876543210XYZZY"
    FAKE_THREAD_ID = 918273645

    def _surfaces(self, result, caplog) -> list[str]:
        """Everything this publish exposed to a log sink, as strings."""
        return [
            result.destination_reason,
            result.telegram.detail,
            result.sns.detail,
            str(result.telegram_destination),
            *[r.getMessage() for r in caplog.records],
        ]

    @pytest.mark.parametrize(
        "severity", ["critical", "error", "warning", "info", "notice", "debug"]
    )
    @pytest.mark.parametrize("log_chat_configured", [True, False])
    @pytest.mark.parametrize("with_artifact", [True, False])
    def test_no_surface_carries_the_resolved_chat_id(
        self, routed_publish, caplog, severity, log_chat_configured, with_artifact
    ):
        run, sends, _sns = routed_publish
        log_chat = (
            (self.FAKE_CHAT_ID, self.FAKE_THREAD_ID)
            if log_chat_configured
            else (None, None)
        )
        kwargs = {"severity": severity}
        if with_artifact:
            kwargs["console_artifact"] = "s3://console/box-health.json"
        with caplog.at_level("DEBUG"):
            result = run(log_chat=log_chat, **kwargs)

        for surface in self._surfaces(result, caplog):
            assert self.FAKE_CHAT_ID not in surface, surface
            assert str(self.FAKE_THREAD_ID) not in surface, surface

        # Not vacuous: the id DID reach the transport whenever routing chose
        # the log chat, so the assertion above is about redaction on the
        # reporting surfaces, not about the id never existing.
        if result.telegram_destination == alerts.DESTINATION_LOG_CHAT:
            assert sends[0]["chat_id"] == self.FAKE_CHAT_ID

        # And the surfaces still say something useful: the destination is
        # always named, and a fallback says whether a log chat was
        # configured — a boolean, not an id.
        assert result.telegram_destination in alerts.ALERT_DESTINATIONS
        assert result.telegram_destination in result.destination_reason or (
            "configured=" in result.destination_reason
            or "incident tier" in result.destination_reason
            or "console_artifact" in result.destination_reason
        )

    def test_an_unparseable_topic_id_is_not_echoed(self, monkeypatch, caplog):
        values = {
            alerts.TELEGRAM_LOG_CHAT_PARAM: self.FAKE_CHAT_ID,
            alerts.TELEGRAM_LOG_THREAD_PARAM: "TOPIC-QUUX-NOT-AN-INT",
        }
        monkeypatch.setattr(
            "krepis.secrets.get_secret", lambda name, **kw: values.get(name)
        )
        with caplog.at_level("DEBUG"):
            chat_id, thread_id = alerts._resolve_log_chat()
        assert (chat_id, thread_id) == (self.FAKE_CHAT_ID, None)
        emitted = " ".join(r.getMessage() for r in caplog.records)
        # The malformed VALUE is what a naive "log it so they can see it"
        # warning would print; it is secrets-resolved, so it must not appear.
        assert "TOPIC-QUUX-NOT-AN-INT" not in emitted
        assert self.FAKE_CHAT_ID not in emitted
        # It still names the parameter to fix — a config key, not a value.
        assert alerts.TELEGRAM_LOG_THREAD_PARAM in emitted
