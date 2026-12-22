"""
Unit tests for :mod:`krepis.locks`.

Pins the producer-side writer-lock contract:

* First writer's conditional PUT succeeds and creates the lock object.
* Concurrent writer (lock present, TTL fresh) raises
  :exc:`LockHeldByAnotherWriterError` carrying the live holder.
* Context manager releases on normal exit AND on exception (try/finally).
* Soft-TTL self-recovery: stale lock (``ttl_epoch < now``) → delete +
  re-acquire in one attempt.
* Release is best-effort: ``delete_object`` failure logs WARN, never
  masks the inner block's exception.
* Lock body shape is the documented contract
  (``{writer_id, started_at, ttl_epoch, hostname, pid}``).

Pinned so the ae-data ``daily_append`` consumer (and any future
adopter — backfill loops, predictor weight-promote, etc.) can rely
on stable behavior across lib versions.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError

from krepis import locks
from krepis.locks import (
    DEFAULT_BUCKET,
    DEFAULT_LOCK_KEY,
    LockHeldByAnotherWriterError,
    LockHolder,
    universe_writer_lock,
)


# ── Test fixtures ────────────────────────────────────────────────────────


@pytest.fixture
def fake_s3():
    """An S3 stub that backs a single in-memory object with conditional
    PUT/DELETE semantics. Mirrors enough of boto3.client('s3') for the
    lock module to drive end-to-end without botocore stubber boilerplate.

    * Every successful write mints a distinct ETag, returned from
      ``put_object`` and ``get_object`` and recorded in
      ``state["put_etags"]`` in write order.
    * Supplied ``IfMatch`` conditions are enforced on BOTH
      ``put_object`` and ``delete_object`` with ``PreconditionFailed``
      on mismatch, and state is preserved on refusal.
    * Successful deletion clears body and ETag together; an
      unconditional delete (no ``IfMatch``) is still permitted — that
      is the stale-recovery path.
    * Seeded objects should set ``state["body"]`` and
      ``state["etag"]`` together (see ``_seed``).
    """

    state: dict = {"body": None, "etag": None, "put_etags": []}

    def _seed(body: bytes, etag: str = '"seeded-etag"') -> None:
        state["body"] = body
        state["etag"] = etag

    state["seed"] = _seed

    client = MagicMock()

    def _precondition_failed(op_name: str) -> ClientError:
        err_response = {
            "Error": {"Code": "PreconditionFailed", "Message": "..."},
            "ResponseMetadata": {"HTTPStatusCode": 412},
        }
        return ClientError(err_response, op_name)

    def _put_object(Bucket, Key, Body, **kwargs):
        if kwargs.get("IfNoneMatch") == "*" and state["body"] is not None:
            raise _precondition_failed("PutObject")
        if_match = kwargs.get("IfMatch")
        if if_match is not None and if_match != state["etag"]:
            raise _precondition_failed("PutObject")
        etag = f'"etag-{len(state["put_etags"]) + 1}"'
        state["body"] = Body
        state["etag"] = etag
        state["put_etags"].append(etag)
        if state.get("omit_etag"):
            return {}
        return {"ETag": etag}

    def _get_object(Bucket, Key, **kwargs):
        if state["body"] is None:
            err_response = {
                "Error": {"Code": "NoSuchKey", "Message": "..."},
                "ResponseMetadata": {"HTTPStatusCode": 404},
            }
            raise ClientError(err_response, "GetObject")
        body = MagicMock()
        body.read.return_value = (
            state["body"] if isinstance(state["body"], bytes)
            else state["body"].encode("utf-8")
        )
        return {"Body": body, "ETag": state["etag"]}

    def _delete_object(Bucket, Key, **kwargs):
        if_match = kwargs.get("IfMatch")
        if if_match is not None and if_match != state["etag"]:
            raise _precondition_failed("DeleteObject")
        state["body"] = None
        state["etag"] = None
        return {}

    client.put_object.side_effect = _put_object
    client.get_object.side_effect = _get_object
    client.delete_object.side_effect = _delete_object
    client._state = state
    return client


@pytest.fixture
def frozen_time(monkeypatch):
    """Freeze ``_now_epoch`` / ``_now_iso`` to a known instant for
    deterministic ttl_epoch assertions."""
    monkeypatch.setattr(locks, "_now_epoch", lambda: 1_700_000_000)
    monkeypatch.setattr(locks, "_now_iso", lambda: "2026-05-27T12:00:00Z")
    return 1_700_000_000


# ── Acquire / release happy path ─────────────────────────────────────────


class TestAcquireHappyPath:
    def test_first_writer_acquires_and_writes_holder(
        self, fake_s3, frozen_time
    ):
        with universe_writer_lock(
            writer_id="daily_append-test", s3_client=fake_s3
        ) as holder:
            assert holder.writer_id == "daily_append-test"
            assert holder.started_at == "2026-05-27T12:00:00Z"
            assert holder.ttl_epoch == frozen_time + 3600

        # PutObject called with IfNoneMatch=*
        put_call = fake_s3.put_object.call_args
        assert put_call.kwargs["IfNoneMatch"] == "*"
        assert put_call.kwargs["Bucket"] == DEFAULT_BUCKET
        assert put_call.kwargs["Key"] == DEFAULT_LOCK_KEY

        # Body is JSON with the holder shape
        body_bytes = put_call.kwargs["Body"]
        body = json.loads(body_bytes.decode("utf-8"))
        assert set(body.keys()) == {
            "writer_id",
            "started_at",
            "ttl_epoch",
            "hostname",
            "pid",
        }
        assert body["writer_id"] == "daily_append-test"

    def test_release_on_normal_exit(self, fake_s3, frozen_time):
        with universe_writer_lock(
            writer_id="test", s3_client=fake_s3
        ):
            pass
        # Release is conditional on the ETag of the acquiring write.
        fake_s3.delete_object.assert_called_once_with(
            Bucket=DEFAULT_BUCKET,
            Key=DEFAULT_LOCK_KEY,
            IfMatch=fake_s3._state["put_etags"][-1],
        )

    def test_release_on_exception_in_block(self, fake_s3, frozen_time):
        with pytest.raises(RuntimeError, match="inner blew up"):
            with universe_writer_lock(
                writer_id="test", s3_client=fake_s3
            ):
                raise RuntimeError("inner blew up")
        # The lock MUST be released even when the inner block raised —
        # otherwise the lock leaks until S3 lifecycle purges it. The
        # release is conditional on the acquiring write's ETag.
        fake_s3.delete_object.assert_called_once_with(
            Bucket=DEFAULT_BUCKET,
            Key=DEFAULT_LOCK_KEY,
            IfMatch=fake_s3._state["put_etags"][-1],
        )


# ── Contention path ──────────────────────────────────────────────────────


class TestContention:
    def test_second_writer_raises_with_live_holder(
        self, fake_s3, frozen_time
    ):
        # First writer acquires.
        with universe_writer_lock(
            writer_id="first", s3_client=fake_s3
        ):
            # Second writer attempts while first still holds.
            with pytest.raises(LockHeldByAnotherWriterError) as excinfo:
                with universe_writer_lock(
                    writer_id="second", s3_client=fake_s3
                ):
                    pass  # pragma: no cover - shouldn't reach
        assert excinfo.value.holder.writer_id == "first"
        assert excinfo.value.lock_uri == (
            f"s3://{DEFAULT_BUCKET}/{DEFAULT_LOCK_KEY}"
        )

    def test_exception_message_includes_writer_id_and_host(
        self, fake_s3, frozen_time
    ):
        with universe_writer_lock(
            writer_id="first-writer", s3_client=fake_s3
        ):
            with pytest.raises(LockHeldByAnotherWriterError) as excinfo:
                with universe_writer_lock(
                    writer_id="second", s3_client=fake_s3
                ):
                    pass  # pragma: no cover
        msg = str(excinfo.value)
        assert "first-writer" in msg
        assert "host=" in msg
        assert "pid=" in msg


# ── Soft-TTL self-recovery ───────────────────────────────────────────────


class TestSoftTTLSelfRecovery:
    def test_stale_lock_is_overridden(self, fake_s3, monkeypatch):
        """A lock body present with ``ttl_epoch < now`` is treated as
        abandoned. The new writer deletes it and re-acquires."""
        # Prime the bucket with a stale lock (ttl_epoch in the past).
        stale = LockHolder(
            writer_id="dead-process",
            started_at="2026-05-27T00:00:00Z",
            ttl_epoch=1_000_000_000,  # ancient
            hostname="dead-host",
            pid=123,
        )
        fake_s3._state["seed"](
            stale.to_json().encode("utf-8"), '"stale-etag"'
        )

        # Freeze "now" well after stale.ttl_epoch.
        monkeypatch.setattr(locks, "_now_epoch", lambda: 2_000_000_000)
        monkeypatch.setattr(
            locks, "_now_iso", lambda: "2033-01-01T00:00:00Z"
        )

        with universe_writer_lock(
            writer_id="recoverer", s3_client=fake_s3
        ) as holder:
            assert holder.writer_id == "recoverer"

        # The stale lock was deleted as part of the recovery sequence.
        # First delete = unconditional stale recovery; second delete =
        # conditional release keyed on the recoverer's own write ETag.
        assert fake_s3.delete_object.call_count == 2
        recovery_call, release_call = (
            fake_s3.delete_object.call_args_list
        )
        assert "IfMatch" not in recovery_call.kwargs
        assert release_call.kwargs["IfMatch"] == (
            fake_s3._state["put_etags"][-1]
        )

    def test_fresh_lock_not_overridden(self, fake_s3, monkeypatch):
        """A lock body present with ``ttl_epoch > now`` is NOT abandoned.
        The new writer raises rather than overriding."""
        fresh = LockHolder(
            writer_id="active-process",
            started_at="2026-05-27T12:00:00Z",
            ttl_epoch=3_000_000_000,  # far future
            hostname="active-host",
            pid=456,
        )
        fake_s3._state["seed"](
            fresh.to_json().encode("utf-8"), '"fresh-etag"'
        )

        monkeypatch.setattr(locks, "_now_epoch", lambda: 2_000_000_000)
        monkeypatch.setattr(
            locks, "_now_iso", lambda: "2033-01-01T00:00:00Z"
        )

        with pytest.raises(LockHeldByAnotherWriterError) as excinfo:
            with universe_writer_lock(
                writer_id="contender", s3_client=fake_s3
            ):
                pass  # pragma: no cover
        assert excinfo.value.holder.writer_id == "active-process"
        # No delete should have been attempted (fresh lock).
        assert fake_s3.delete_object.call_count == 0

    def test_malformed_lock_body_treated_as_stale(
        self, fake_s3, frozen_time
    ):
        """A non-JSON or wrong-shape body is treated as abandoned —
        delete + re-acquire. The S3-lifecycle purger eventually catches
        this anyway, but the immediate self-recovery prevents a fully-
        stuck state."""
        fake_s3._state["seed"](b"NOT_JSON", '"malformed-etag"')

        with universe_writer_lock(
            writer_id="recoverer", s3_client=fake_s3
        ) as holder:
            assert holder.writer_id == "recoverer"


# ── Best-effort release ──────────────────────────────────────────────────


class TestBestEffortRelease:
    def test_delete_failure_does_not_mask_inner_exception(
        self, fake_s3, frozen_time, caplog
    ):
        """If ``delete_object`` raises during release, the original
        block's exception must propagate unchanged. Lock leaks to S3
        lifecycle TTL; never masks user-facing failure."""
        import logging

        def _raise_on_delete(**kwargs):
            raise RuntimeError("simulated S3 outage")

        fake_s3.delete_object.side_effect = _raise_on_delete

        with caplog.at_level(logging.WARNING, logger="krepis.locks"):
            with pytest.raises(RuntimeError, match="inner blew up"):
                with universe_writer_lock(
                    writer_id="test", s3_client=fake_s3
                ):
                    raise RuntimeError("inner blew up")

        warnings = [
            r for r in caplog.records
            if r.levelname == "WARNING"
            and "Failed to release lock" in r.message
        ]
        assert warnings, "Expected a WARN log on release failure"

    def test_delete_failure_on_clean_exit_does_not_raise(
        self, fake_s3, frozen_time, caplog
    ):
        """If the block exits cleanly but ``delete_object`` fails, the
        outer context manager must NOT raise — only log WARN. Inner
        success must reach the caller as success."""
        import logging

        def _raise_on_delete(**kwargs):
            raise RuntimeError("simulated S3 outage")

        fake_s3.delete_object.side_effect = _raise_on_delete

        with caplog.at_level(logging.WARNING, logger="krepis.locks"):
            with universe_writer_lock(
                writer_id="test", s3_client=fake_s3
            ):
                pass  # clean exit

        warnings = [
            r for r in caplog.records
            if r.levelname == "WARNING" and "Failed to release lock" in r.message
        ]
        assert warnings, "Expected a WARN log on release failure"

    def test_conditional_delete_refusal_on_clean_exit_warns_only(
        self, fake_s3, frozen_time, caplog
    ):
        """A PreconditionFailed refusal on the conditional release (the
        lock was replaced while we held it) must not escape a clean
        block exit — only log WARN."""
        import logging

        with caplog.at_level(logging.WARNING, logger="krepis.locks"):
            with universe_writer_lock(
                writer_id="test", s3_client=fake_s3
            ):
                # Simulate a successor having replaced the lock object.
                fake_s3._state["etag"] = '"successor-etag"'

        warnings = [
            r for r in caplog.records
            if r.levelname == "WARNING"
            and "Failed to release lock" in r.message
        ]
        assert warnings, "Expected a WARN log on conditional refusal"
        # The successor's object survived our refused release.
        assert fake_s3._state["etag"] == '"successor-etag"'

    def test_conditional_delete_refusal_preserves_inner_exception(
        self, fake_s3, frozen_time, caplog
    ):
        """A conditional-release refusal must preserve the block's own
        exception, warning instead of replacing or masking it."""
        import logging

        with caplog.at_level(logging.WARNING, logger="krepis.locks"):
            with pytest.raises(RuntimeError, match="inner blew up"):
                with universe_writer_lock(
                    writer_id="test", s3_client=fake_s3
                ):
                    fake_s3._state["etag"] = '"successor-etag"'
                    raise RuntimeError("inner blew up")

        warnings = [
            r for r in caplog.records
            if r.levelname == "WARNING"
            and "Failed to release lock" in r.message
        ]
        assert warnings, "Expected a WARN log on conditional refusal"
        assert fake_s3._state["etag"] == '"successor-etag"'


# ── Missing ETag on acquisition ──────────────────────────────────────────


class TestMissingAcquisitionETag:
    def test_missing_etag_warns_and_skips_release_on_clean_exit(
        self, fake_s3, frozen_time, caplog
    ):
        """A successful put_object response without an ETag cannot
        support a conditional delete: warn, attempt no delete, and let
        the clean exit stand."""
        import logging

        fake_s3._state["omit_etag"] = True
        with caplog.at_level(logging.WARNING, logger="krepis.locks"):
            with universe_writer_lock(
                writer_id="test", s3_client=fake_s3
            ):
                pass  # clean exit

        assert fake_s3.delete_object.call_count == 0
        warnings = [
            r for r in caplog.records
            if r.levelname == "WARNING"
            and "skipping conditional release" in r.message
        ]
        assert warnings, "Expected a WARN log for the missing ETag"
        # The lock body is left for the S3 lifecycle TTL to purge.
        assert fake_s3._state["body"] is not None

    def test_missing_etag_preserves_inner_exception(
        self, fake_s3, frozen_time, caplog
    ):
        """The missing-ETag path must preserve the block's exception and
        still skip the release delete."""
        import logging

        fake_s3._state["omit_etag"] = True
        with caplog.at_level(logging.WARNING, logger="krepis.locks"):
            with pytest.raises(RuntimeError, match="inner blew up"):
                with universe_writer_lock(
                    writer_id="test", s3_client=fake_s3
                ):
                    raise RuntimeError("inner blew up")

        assert fake_s3.delete_object.call_count == 0
        warnings = [
            r for r in caplog.records
            if r.levelname == "WARNING"
            and "skipping conditional release" in r.message
        ]
        assert warnings, "Expected a WARN log for the missing ETag"
        assert fake_s3._state["body"] is not None


# ── Custom bucket / key / TTL ────────────────────────────────────────────


class TestCustomization:
    def test_custom_bucket_and_key(self, fake_s3, frozen_time):
        with universe_writer_lock(
            writer_id="test",
            s3_client=fake_s3,
            bucket="my-bucket",
            lock_key="custom/path.lock",
        ):
            pass
        put_call = fake_s3.put_object.call_args
        assert put_call.kwargs["Bucket"] == "my-bucket"
        assert put_call.kwargs["Key"] == "custom/path.lock"

    def test_custom_ttl(self, fake_s3, frozen_time):
        with universe_writer_lock(
            writer_id="test",
            ttl_seconds=60,
            s3_client=fake_s3,
        ) as holder:
            assert holder.ttl_epoch == frozen_time + 60


# ── LockHolder JSON round-trip ───────────────────────────────────────────


class TestLockHolderSerialization:
    def test_to_from_json_round_trip(self):
        holder = LockHolder(
            writer_id="x",
            started_at="2026-05-27T12:00:00Z",
            ttl_epoch=1_700_003_600,
            hostname="h",
            pid=42,
        )
        restored = LockHolder.from_json(holder.to_json())
        assert restored == holder

    def test_from_json_rejects_malformed(self):
        with pytest.raises((json.JSONDecodeError, KeyError, ValueError)):
            LockHolder.from_json("not json")
        with pytest.raises((KeyError, ValueError)):
            LockHolder.from_json('{"writer_id":"x"}')  # missing fields


# ── Stale writer's release must not delete the successor's lock ──────────


def test_a_writer_past_its_ttl_does_not_release_the_next_writers_lock(
    fake_s3, monkeypatch
):
    """Regression: writer A outlives its soft TTL, writer B recovers the
    stale lock, then A exits while B is still active. A's release must be
    a conditional delete keyed on A's own write ETag, so S3 refuses it
    (PreconditionFailed) and B's body and ETag survive; a third writer is
    refused; B's own conditional release then succeeds.

    Fails against an unconditional ``delete_object`` release: A would
    delete B's lock and the third writer would acquire it.
    """
    now = {"epoch": 1_700_000_000}
    monkeypatch.setattr(locks, "_now_epoch", lambda: now["epoch"])
    monkeypatch.setattr(locks, "_now_iso", lambda: "2026-05-27T12:00:00Z")

    b_cm = None
    try:
        with universe_writer_lock(
            writer_id="writer-a", ttl_seconds=60, s3_client=fake_s3
        ):
            a_etag = fake_s3._state["etag"]
            assert a_etag is not None
            # A's soft TTL elapses while A is still inside its block.
            now["epoch"] += 3600
            b_cm = universe_writer_lock(
                writer_id="writer-b", ttl_seconds=3600, s3_client=fake_s3
            )
            b_holder = b_cm.__enter__()
            assert b_holder.writer_id == "writer-b"
            b_body = fake_s3._state["body"]
            b_etag = fake_s3._state["etag"]
            assert b_etag is not None
            assert b_etag != a_etag
        # A has exited (and attempted its conditional release) while B
        # is still active: B's body and ETag must be untouched.
        assert fake_s3._state["body"] == b_body
        assert fake_s3._state["etag"] == b_etag

        # A third writer is refused while B still holds the lock.
        with pytest.raises(LockHeldByAnotherWriterError) as excinfo:
            with universe_writer_lock(
                writer_id="writer-c", s3_client=fake_s3
            ):
                pass  # pragma: no cover - shouldn't reach
        assert excinfo.value.holder.writer_id == "writer-b"

        # B's own conditional deletion succeeds.
        b_cm.__exit__(None, None, None)
        b_cm = None
        assert fake_s3._state["body"] is None
        assert fake_s3._state["etag"] is None
        fake_s3.delete_object.assert_called_with(
            Bucket=DEFAULT_BUCKET,
            Key=DEFAULT_LOCK_KEY,
            IfMatch=b_etag,
        )
    finally:
        if b_cm is not None:
            b_cm.__exit__(None, None, None)
