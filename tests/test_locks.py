"""
Unit tests for :mod:`krepis.locks`.

Pins the producer-side writer-lock contract:

* First writer's conditional PUT succeeds and creates the lock object.
* Concurrent writer (lock present, TTL fresh) raises
  :exc:`LockHeldByAnotherWriterError` carrying the live holder.
* Context manager releases on normal exit AND on exception (try/finally).
* Soft-TTL self-recovery: stale lock (``ttl_epoch < now``) → conditional
  replace with ``IfMatch`` on the ETag that was read.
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
    """An S3 stub that backs a single in-memory key with conditional-PUT
    semantics. Mirrors enough of boto3.client('s3') for the lock module
    to drive end-to-end without botocore stubber boilerplate.
    """

    state: dict = {"body": None, "etag": None, "put_count": 0}

    client = MagicMock()

    def _put_object(Bucket, Key, Body, **kwargs):
        if kwargs.get("IfNoneMatch") == "*" and state["body"] is not None:
            err_response = {
                "Error": {"Code": "PreconditionFailed", "Message": "..."},
                "ResponseMetadata": {"HTTPStatusCode": 412},
            }
            raise ClientError(err_response, "PutObject")
        if_match = kwargs.get("IfMatch")
        if if_match is not None:
            if state["body"] is None:
                err_response = {
                    "Error": {"Code": "NoSuchKey", "Message": "..."},
                    "ResponseMetadata": {"HTTPStatusCode": 404},
                }
                raise ClientError(err_response, "PutObject")
            if if_match != state["etag"]:
                err_response = {
                    "Error": {"Code": "PreconditionFailed", "Message": "..."},
                    "ResponseMetadata": {"HTTPStatusCode": 412},
                }
                raise ClientError(err_response, "PutObject")
        state["put_count"] += 1
        # A fresh ETag per object version, as S3 does: the second
        # writer's object must not match the first writer's ETag.
        state["etag"] = f'"etag-{state["put_count"]}"'
        state["body"] = Body
        return {"ETag": state["etag"]}

    def _get_object(Bucket, Key, **kwargs):
        if state["body"] is None:
            err_response = {
                "Error": {"Code": "NoSuchKey", "Message": "..."},
                "ResponseMetadata": {"HTTPStatusCode": 404},
            }
            raise ClientError(err_response, "GetObject")
        if state["etag"] is None:
            state["etag"] = '"etag-seeded"'
        body = MagicMock()
        body.read.return_value = (
            state["body"] if isinstance(state["body"], bytes)
            else state["body"].encode("utf-8")
        )
        return {"Body": body, "ETag": state["etag"]}

    def _delete_object(Bucket, Key, **kwargs):
        if_match = kwargs.get("IfMatch")
        if if_match is not None and state["body"] is not None and if_match != state["etag"]:
            err_response = {
                "Error": {"Code": "PreconditionFailed", "Message": "..."},
                "ResponseMetadata": {"HTTPStatusCode": 412},
            }
            raise ClientError(err_response, "DeleteObject")
        if if_match is not None and state["body"] is None:
            err_response = {
                "Error": {"Code": "NoSuchKey", "Message": "..."},
                "ResponseMetadata": {"HTTPStatusCode": 404},
            }
            raise ClientError(err_response, "DeleteObject")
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
        fake_s3.delete_object.assert_called_once_with(
            Bucket=DEFAULT_BUCKET, Key=DEFAULT_LOCK_KEY, IfMatch='"etag-1"'
        )

    def test_release_on_exception_in_block(self, fake_s3, frozen_time):
        with pytest.raises(RuntimeError, match="inner blew up"):
            with universe_writer_lock(
                writer_id="test", s3_client=fake_s3
            ):
                raise RuntimeError("inner blew up")
        # The lock MUST be released even when the inner block raised —
        # otherwise the lock leaks until S3 lifecycle purges it.
        fake_s3.delete_object.assert_called_once_with(
            Bucket=DEFAULT_BUCKET, Key=DEFAULT_LOCK_KEY, IfMatch='"etag-1"'
        )


# ── Conditional release (ETag ownership) ─────────────────────────────────


class TestConditionalRelease:
    def test_the_holder_releases_its_own_lock_by_etag(
        self, fake_s3, frozen_time
    ):
        """Acquire keeps the ETag ``put_object`` returned, and release
        deletes with ``IfMatch`` set to exactly that value."""
        with universe_writer_lock(
            writer_id="owner", s3_client=fake_s3
        ):
            acquired_etag = fake_s3._state["etag"]
            assert fake_s3._state["body"] is not None

        release_call = fake_s3.delete_object.call_args
        assert acquired_etag == '"etag-1"'
        assert release_call.kwargs["IfMatch"] == acquired_etag
        assert release_call.kwargs["Bucket"] == DEFAULT_BUCKET
        assert release_call.kwargs["Key"] == DEFAULT_LOCK_KEY
        # The delete went through: the lock object is gone.
        assert fake_s3._state["body"] is None

    def test_a_writer_past_its_ttl_does_not_release_the_next_writers_lock(
        self, fake_s3, monkeypatch, caplog
    ):
        """A writer that outlives its TTL must not delete the lock a
        newer writer now holds: its stale ``IfMatch`` raises
        ``PreconditionFailed`` and the newer lock object remains."""
        import logging

        # Stub delete calls, so the "does not delete" assertion is exact.
        fake_s3.delete_object.reset_mock()

        def enter(writer_id: str, ttl_seconds: int = 3600):
            # Drive the generator directly so a writer can stay "alive"
            # across another writer's whole lock lifetime.
            cm = universe_writer_lock(
                writer_id=writer_id, ttl_seconds=ttl_seconds, s3_client=fake_s3
            )
            cm.__enter__()  # noqa: PLC2801 - driven on purpose, see above
            return cm

        # Writer A acquires at t=1000 with a short TTL, then hangs.
        monkeypatch.setattr(locks, "_now_epoch", lambda: 1_000)
        writer_a = enter("writer-a", ttl_seconds=10)
        a_etag = fake_s3._state["etag"]

        # Time runs past A's TTL. Writer B overrides A's stale lock and
        # is the live holder when A finally exits.
        monkeypatch.setattr(locks, "_now_epoch", lambda: 5_000)
        writer_b = enter("writer-b")
        b_body = fake_s3._state["body"]
        b_etag = fake_s3._state["etag"]
        assert b_etag != a_etag
        fake_s3.delete_object.reset_mock()

        with caplog.at_level(logging.WARNING, logger="krepis.locks"):
            writer_a.__exit__(None, None, None)

        # A's release was refused on its stale ETag: 412, and B's lock
        # object is untouched.
        fake_s3.delete_object.assert_called_once_with(
            Bucket=DEFAULT_BUCKET, Key=DEFAULT_LOCK_KEY, IfMatch=a_etag
        )
        assert fake_s3._state["body"] == b_body
        assert fake_s3._state["etag"] == b_etag
        assert json.loads(b_body.decode("utf-8"))["writer_id"] == "writer-b"
        messages = [r.getMessage() for r in caplog.records]
        assert any("no longer this writer's" in m for m in messages), messages

        # B's own release, by its own ETag, still works.
        writer_b.__exit__(None, None, None)
        assert fake_s3._state["body"] is None

    def test_takeover_records_the_new_etag(self, fake_s3, monkeypatch):
        """The soft-TTL takeover path records the ETag of the lock it
        rewrote, and releases with that one."""
        stale = LockHolder(
            writer_id="dead-process",
            started_at="2026-05-27T00:00:00Z",
            ttl_epoch=1_000_000_000,
            hostname="dead-host",
            pid=123,
        )
        fake_s3._state["body"] = stale.to_json().encode("utf-8")
        fake_s3._state["etag"] = '"stale-etag"'

        monkeypatch.setattr(locks, "_now_epoch", lambda: 2_000_000_000)
        monkeypatch.setattr(
            locks, "_now_iso", lambda: "2033-01-01T00:00:00Z"
        )

        with universe_writer_lock(
            writer_id="recoverer", s3_client=fake_s3
        ):
            takeover_etag = fake_s3._state["etag"]
            assert takeover_etag != '"stale-etag"'

        assert fake_s3.delete_object.call_args.kwargs["IfMatch"] == takeover_etag
        assert fake_s3._state["body"] is None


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
        abandoned. The new writer replaces it with a conditional PUT."""
        # Prime the bucket with a stale lock (ttl_epoch in the past).
        stale = LockHolder(
            writer_id="dead-process",
            started_at="2026-05-27T00:00:00Z",
            ttl_epoch=1_000_000_000,  # ancient
            hostname="dead-host",
            pid=123,
        )
        fake_s3._state["body"] = stale.to_json().encode("utf-8")
        fake_s3._state["etag"] = '"stale-etag"'

        # Freeze "now" well after stale.ttl_epoch.
        monkeypatch.setattr(locks, "_now_epoch", lambda: 2_000_000_000)
        monkeypatch.setattr(
            locks, "_now_iso", lambda: "2033-01-01T00:00:00Z"
        )

        with universe_writer_lock(
            writer_id="recoverer", s3_client=fake_s3
        ) as holder:
            assert holder.writer_id == "recoverer"
            # The takeover itself does not delete the lock.
            assert fake_s3.delete_object.call_count == 0

        replace_call = fake_s3.put_object.call_args
        assert replace_call.kwargs["IfMatch"] == '"stale-etag"'
        assert "IfNoneMatch" not in replace_call.kwargs
        # Only the release delete happened.
        assert fake_s3.delete_object.call_count == 1

    @pytest.mark.parametrize(
        "body",
        [
            b"NOT_JSON",
            b"\xff",
            b'{"writer_id":"w","started_at":"t","ttl_epoch":1e400,"hostname":"h","pid":1}',
        ],
        ids=["invalid-json", "invalid-utf8", "overflowing-ttl"],
    )
    def test_a_malformed_lock_is_replaced_by_the_version_that_was_read(
        self, fake_s3, frozen_time, body
    ):
        """A malformed lock body still carries the ETag that was read;
        the replacement uses that exact version in one IfMatch PUT."""
        fake_s3._state["body"] = body
        fake_s3._state["etag"] = '"malformed-etag"'

        existing, etag = locks._read_existing_holder(
            fake_s3, DEFAULT_BUCKET, DEFAULT_LOCK_KEY
        )
        assert existing is None
        assert etag == '"malformed-etag"'

        with universe_writer_lock(
            writer_id="recoverer", s3_client=fake_s3
        ) as holder:
            assert holder.writer_id == "recoverer"
            # No unconditional delete during takeover.
            assert fake_s3.delete_object.call_count == 0

        put_calls = fake_s3.put_object.call_args_list
        assert len(put_calls) == 2
        assert put_calls[0].kwargs["IfNoneMatch"] == "*"
        assert put_calls[1].kwargs["IfMatch"] == '"malformed-etag"'
        assert "IfNoneMatch" not in put_calls[1].kwargs
        assert fake_s3.delete_object.call_count == 1

    def test_two_writers_that_read_the_same_stale_lock_never_both_get_it(
        self, fake_s3, monkeypatch
    ):
        """Both writers read the same stale lock; only one takeover can
        win the conditional replace, and the loser raises with the new
        holder instead of deleting the winner's lock."""
        import threading

        stale = LockHolder(
            writer_id="dead-process",
            started_at="2026-05-27T00:00:00Z",
            ttl_epoch=1_000_000_000,
            hostname="dead-host",
            pid=123,
        )
        fake_s3._state["body"] = stale.to_json().encode("utf-8")
        fake_s3._state["etag"] = '"stale-etag"'
        monkeypatch.setattr(locks, "_now_epoch", lambda: 2_000_000_000)
        monkeypatch.setattr(
            locks, "_now_iso", lambda: "2033-01-01T00:00:00Z"
        )

        original_get = fake_s3.get_object.side_effect
        original_put = fake_s3.put_object.side_effect
        original_delete = fake_s3.delete_object.side_effect
        read_barrier = threading.Barrier(2)
        b_took_over = threading.Event()
        a_did_read = threading.Event()
        read_seen = {"writer-a": False, "writer-b": False}
        read_lock = threading.Lock()

        def coordinated_get(Bucket, Key, **kwargs):
            name = threading.current_thread().name
            first = False
            with read_lock:
                if not read_seen[name]:
                    read_seen[name] = True
                    first = True
            if first:
                snapshot = original_get(Bucket=Bucket, Key=Key, **kwargs)
                if name == "writer-a":
                    a_did_read.set()
                read_barrier.wait(timeout=5)
                return snapshot
            return original_get(Bucket=Bucket, Key=Key, **kwargs)

        def coordinated_put(Bucket, Key, Body, **kwargs):
            name = threading.current_thread().name
            if name == "writer-a" and a_did_read.is_set():
                assert b_took_over.wait(timeout=5)
            response = original_put(
                Bucket=Bucket, Key=Key, Body=Body, **kwargs
            )
            if name == "writer-b":
                b_took_over.set()
            return response

        def coordinated_delete(Bucket, Key, **kwargs):
            name = threading.current_thread().name
            if name == "writer-a" and a_did_read.is_set():
                assert b_took_over.wait(timeout=5)
            return original_delete(Bucket=Bucket, Key=Key, **kwargs)

        fake_s3.get_object.side_effect = coordinated_get
        fake_s3.put_object.side_effect = coordinated_put
        fake_s3.delete_object.side_effect = coordinated_delete

        results: dict[str, str] = {}
        attempt_done = threading.Barrier(2)

        def writer(name: str) -> None:
            try:
                with universe_writer_lock(
                    writer_id=name, s3_client=fake_s3
                ):
                    results[name] = "acquired"
                    attempt_done.wait(timeout=5)
            except LockHeldByAnotherWriterError:
                results[name] = "held"
                attempt_done.wait(timeout=5)

        threads = [
            threading.Thread(
                target=writer, args=(name,), name=name
            )
            for name in ("writer-a", "writer-b")
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
            assert not thread.is_alive()

        assert sorted(results.values()) == ["acquired", "held"]
        # Only the winner's release deleted the lock object.
        assert fake_s3.delete_object.call_count == 1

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
        fake_s3._state["body"] = fresh.to_json().encode("utf-8")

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

    @pytest.mark.parametrize("body", [b"NOT_JSON", b"null", b"{}", (
        b'{"writer_id": "w", "started_at": "t", "ttl_epoch": null, "hostname": "h", "pid": 1}')])
    def test_malformed_lock_body_treated_as_stale(
        self, fake_s3, frozen_time, body
    ):
        """A non-JSON or wrong-shape body is treated as abandoned —
        conditionally replace it with the ETag that was read. The
        S3-lifecycle purger eventually catches this anyway, but the
        immediate self-recovery prevents a fully-stuck state."""
        fake_s3._state["body"] = body

        with universe_writer_lock(
            writer_id="recoverer", s3_client=fake_s3
        ) as holder:
            assert holder.writer_id == "recoverer"


# ── Best-effort release ──────────────────────────────────────────────────


class TestBestEffortRelease:
    def test_delete_failure_does_not_mask_inner_exception(
        self, fake_s3, frozen_time
    ):
        """If ``delete_object`` raises during release, the original
        block's exception must propagate unchanged. Lock leaks to S3
        lifecycle TTL; never masks user-facing failure."""

        def _raise_on_delete(**kwargs):
            raise RuntimeError("simulated S3 outage")

        fake_s3.delete_object.side_effect = _raise_on_delete

        with pytest.raises(RuntimeError, match="inner blew up"):
            with universe_writer_lock(
                writer_id="test", s3_client=fake_s3
            ):
                raise RuntimeError("inner blew up")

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
