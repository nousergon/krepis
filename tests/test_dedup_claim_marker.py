"""Exactly one concurrent sender wins a chat-cooldown claim (I14071, 2026-12-07)."""

from __future__ import annotations

import io
import json
import threading
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from botocore.exceptions import ClientError

from krepis import _dedup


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
            self.objs[Key] = (Body, f'"e{self.n}"')
        return {}


def _claim(fake: _FakeS3) -> tuple[bool, str]:
    boto3 = MagicMock()
    boto3.client.return_value = fake
    with patch.dict("sys.modules", {"boto3": boto3}):
        return _dedup.claim_marker("b", "k", dedup_window_min=1440, dedup_key="k")


def test_concurrent_claims_have_exactly_one_winner() -> None:
    fake = _FakeS3()
    results: list[bool] = []
    barrier = threading.Barrier(30)

    def run() -> None:
        barrier.wait()
        results.append(_claim(fake)[0])

    threads = [threading.Thread(target=run) for _ in range(30)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count(True) == 1


def test_inside_window_is_not_claimed_and_expired_is() -> None:
    fake = _FakeS3()
    assert _claim(fake)[0] is True
    assert _claim(fake)[0] is False
    old = (datetime.now(timezone.utc) - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    fake.objs["k"] = (json.dumps({"last_published_at": old}).encode(), '"old"')
    assert _claim(fake)[0] is True


def test_unreadable_marker_fails_open() -> None:
    fake = _FakeS3()
    fake.get_object = MagicMock(side_effect=ClientError({"Error": {"Code": "AccessDenied"}}, "GetObject"))  # type: ignore[method-assign]
    assert _claim(fake)[0] is True
