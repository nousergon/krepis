"""Exactly one concurrent sender wins a chat-cooldown claim."""

from __future__ import annotations

import io
import json
import threading
import tomllib
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError
from packaging.requirements import Requirement

from krepis import _dedup

# Seconds after which a worker counts as stuck. Only a hang may reach it: on a busy machine a new Python alone takes many.
STUCK = 120


class _FakeS3:
    """In-memory S3 with conditional-put semantics (If-None-Match / If-Match)."""

    def __init__(self) -> None:
        self.objs: dict[str, tuple[bytes, str]] = {}
        self.lock = threading.Lock()
        self.n = 0

    def get_object(self, *, Bucket: str, Key: str) -> dict:
        with self.lock:
            if Key not in self.objs:
                raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
            body, etag = self.objs[Key]
        return {"Body": io.BytesIO(body), "ETag": etag}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str, **cond: str) -> dict:
        with self.lock:
            cur = self.objs.get(Key)
            if cond.get("IfNoneMatch") == "*" and cur is not None:
                raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "PutObject")
            if "IfMatch" in cond and (cur is None or cur[1] != cond["IfMatch"]):
                raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "PutObject")
            self.n += 1
            etag = f'"e{self.n}"'
            self.objs[Key] = (Body, etag)
        return {"ETag": etag}


@pytest.fixture
def claim_s3() -> Iterator[_FakeS3]:
    fake = _FakeS3()
    # Worker threads share one client patch for the lifetime of the test.
    with patch("boto3.client", return_value=fake):
        yield fake


def _claim() -> tuple[bool, str]:
    return _dedup.claim_marker("b", "k", dedup_window_min=1440, dedup_key="k")


def test_concurrent_claims_have_exactly_one_winner(claim_s3: _FakeS3) -> None:
    results: list[bool] = []
    barrier = threading.Barrier(30)

    def run() -> None:
        barrier.wait()
        results.append(_claim()[0])

    threads = [threading.Thread(target=run) for _ in range(30)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == len(threads)
    assert results.count(True) == 1


def test_inside_window_is_not_claimed_and_expired_is(claim_s3: _FakeS3) -> None:
    assert _claim()[0] is True
    assert _claim()[0] is False
    old = (datetime.now(timezone.utc) - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    claim_s3.objs["k"] = (json.dumps({"last_published_at": old}).encode(), '"old"')
    assert _claim()[0] is True


def test_unreadable_marker_fails_open(claim_s3: _FakeS3) -> None:
    claim_s3.get_object = MagicMock(side_effect=ClientError({"Error": {"Code": "AccessDenied"}}, "GetObject"))  # type: ignore[method-assign]
    assert _claim()[0] is True


def _observe_episode(s3, deliveries, ready, in_fallback):
    from types import SimpleNamespace
    from krepis.llm import _check_fallback_transition

    def publish(*args, **kwargs):
        deliveries.put(in_fallback)
        return SimpleNamespace(any_ok=True)

    with patch("boto3.client", return_value=s3), patch(
        "krepis.alerts.publish", side_effect=publish,
    ), patch("krepis.alerts.publish_clear", side_effect=publish):
        ready.wait()
        for i in range(10):
            assert _check_fallback_transition("med", in_fallback, f"served-{i}", "primary", "") is None


def test_fifty_calls_across_five_processes_claim_each_transition_once():
    import multiprocessing
    from multiprocessing.managers import SyncManager
    from queue import Empty

    ctx = multiprocessing.get_context("spawn")
    manager = SyncManager(ctx=ctx)
    manager.register("S3", _FakeS3)
    with manager:
        s3 = manager.S3()
        deliveries = manager.Queue()
        for in_fallback in (True, False, True):
            ready = manager.Barrier(5)
            workers = [
                ctx.Process(target=_observe_episode, args=(s3, deliveries, ready, in_fallback))
                for _ in range(5)
            ]
            for worker in workers:
                worker.start()
            try:
                for worker in workers:
                    worker.join(timeout=STUCK)
                    assert worker.exitcode == 0
                assert deliveries.get_nowait() is in_fallback
                try:
                    extra = deliveries.get_nowait()
                except Empty:
                    pass
                else:
                    raise AssertionError(f"duplicate episode delivery: {extra}")
            finally:
                for worker in workers:
                    if worker.is_alive():
                        worker.terminate()
                        worker.join()


class _RacingChatS3(_FakeS3):
    """Return the same receipt snapshot to all workers before any can put."""

    def __init__(self, worker_count: int) -> None:
        super().__init__()
        self.worker_count = worker_count
        self.race = threading.Barrier(worker_count, timeout=STUCK)
        self.armed = False

    def arm(self) -> None:
        self.armed = True

    def get_object(self, *, Bucket: str, Key: str) -> dict:
        with self.lock:
            race = self.armed and Key.endswith(".operator_chat.json") and self.worker_count > 0
            if race:
                self.worker_count -= 1
        try:
            return super().get_object(Bucket=Bucket, Key=Key)
        finally:
            if race:
                self.race.wait()


def _publish_keyed_page(s3, sends, *, send_ok=True):
    from krepis import alerts

    def send(*args, **kwargs):
        sends.put(send_ok)
        return alerts.ChannelResult(ok=send_ok)

    with (
        patch("boto3.client", return_value=s3),
        patch.object(alerts, "takedown_for", return_value=None),
        patch.object(alerts, "_publish_telegram", side_effect=send),
        patch.object(alerts, "_resolve_sns_topic_arn", return_value="page-topic"),
        patch.object(alerts, "_publish_sns", return_value=alerts.ChannelResult(ok=True)),
        patch.object(alerts.fleet_events, "emit_alert_event", return_value=True),
    ):
        return alerts.publish(
            "Gateway unavailable",
            severity="critical",
            dedup_key="gateway-unavailable-today",
            chat_cooldown="key",
            action="Check the gateway",
        )


def test_concurrent_keyed_senders_send_exactly_one_page_after_failed_send() -> None:
    import multiprocessing
    from multiprocessing.managers import SyncManager
    from queue import Empty

    worker_count = 5
    ctx = multiprocessing.get_context("spawn")
    manager = SyncManager(ctx=ctx)
    manager.register("S3", _RacingChatS3)
    with manager:
        s3 = manager.S3(worker_count)
        sends = manager.Queue()
        failed = _publish_keyed_page(s3, sends, send_ok=False)
        assert failed.sns.ok and not failed.telegram.ok
        assert sends.get_nowait() is False
        s3.arm()
        workers = [ctx.Process(target=_publish_keyed_page, args=(s3, sends)) for _ in range(worker_count)]
        for worker in workers:
            worker.start()
        try:
            for worker in workers:
                worker.join(timeout=STUCK)
                assert worker.exitcode == 0
            assert sends.get_nowait() is True
            with pytest.raises(Empty):
                sends.get_nowait()
        finally:
            for worker in workers:
                if worker.is_alive():
                    worker.terminate()
                    worker.join()


def test_boto3_dependency_excludes_versions_without_put_object_if_match() -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    with pyproject.open("rb") as stream:
        dependencies = tomllib.load(stream)["project"]["dependencies"]
    boto3 = next(req for req in map(Requirement, dependencies) if req.name == "boto3")
    assert "1.35.69" not in boto3.specifier
    assert "1.35.70" in boto3.specifier
