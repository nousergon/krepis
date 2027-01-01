"""At most one effect per key and time window, by a marker object in S3.

Used for alerts and email. Each caller passes its own marker prefix, so that their
markers never collide.

Every function here fails open unless its docstring says otherwise: when S3 cannot be
read, the caller goes ahead, because a duplicate message is better than a lost one.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timedelta, timezone
from collections.abc import Callable, Mapping
from typing import Final, Protocol, TypedDict, cast
from uuid import uuid4

logger = logging.getLogger(__name__)


class _StreamingBody(Protocol):
    def read(self) -> bytes: ...


class _GetObjectResponse(TypedDict):
    Body: _StreamingBody
    ETag: str


class _PutObjectResponse(TypedDict, total=False):
    ETag: str


class _S3MarkerClient(Protocol):
    """The boto3 S3 client methods this module calls (boto3 ships no stubs)."""

    def get_object(self, *, Bucket: str, Key: str) -> _GetObjectResponse: ...

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str, **conditions: str) -> _PutObjectResponse: ...

DEFAULT_DEDUP_BUCKET: Final[str] = "alpha-engine-research"

def _s3_client_factory() -> Callable[[], _S3MarkerClient]:
    """Import the optional SDK separately from creating a client, which can also fail."""
    import boto3  # pyright: ignore[reportMissingTypeStubs]  # boto3 ships no stubs

    def make_client() -> _S3MarkerClient:
        return cast("_S3MarkerClient", boto3.client("s3"))  # pyright: ignore[reportUnknownMemberType]  # boto3 ships no stubs

    return make_client


def marker_key(dedup_key: str, *, marker_prefix: str) -> str:
    """Return the S3 key of the marker for ``dedup_key``.

    The key is hashed; the marker's content has the original.
    """
    # This only names an S3 object, not a security use; usedforsecurity=False
    # says so without changing the digest and stranding stored markers.
    digest = hashlib.sha1(
        dedup_key.encode("utf-8"), usedforsecurity=False,
    ).hexdigest()[:16]
    return f"{marker_prefix}/{digest}.json"


def check_marker(
    bucket: str,
    key: str,
    *,
    dedup_window_min: int | None,
) -> tuple[bool, str]:
    """Return ``(within_window, reason)`` for a marker.

    True means that the effect already happened within the window, so skip it. A
    window of ``None`` never ends. An S3 error returns False.
    """
    try:
        make_client = _s3_client_factory()
        from botocore.exceptions import ClientError  # pyright: ignore[reportMissingTypeStubs]  # botocore ships no stubs
    except ImportError as exc:
        return False, f"boto3 unavailable: {exc!r}"
    try:
        client = make_client()
        resp = client.get_object(Bucket=bucket, Key=key)
        payload = json.loads(resp["Body"].read())
    except ClientError as exc:
        # botocore leaves ClientError.response unannotated; it is the parsed
        # error body, whose "Error" member maps string keys to strings.
        code = cast("Mapping[str, Mapping[str, str]]", exc.response).get("Error", {}).get("Code", "")
        if code == "NoSuchKey":
            return False, "no marker"
        logger.warning(
            "dedup: marker check errored (fail-safe to proceed): %s", exc,
        )
        return False, f"marker check error: {exc!r}"
    except Exception as exc:  # boto3 missing, network, JSON parse
        logger.warning(
            "dedup: marker parse failed (fail-safe to proceed): %s", exc,
        )
        return False, f"marker parse error: {exc!r}"

    last_at_str = payload.get("last_published_at") or payload.get("first_published_at")
    if dedup_window_min is None:
        return True, "marker exists; dedup_window_min=None (forever)"

    if not last_at_str:
        return False, "marker missing timestamp"
    try:
        last_at = datetime.fromisoformat(str(last_at_str))
    except ValueError:
        return False, f"marker timestamp unparseable: {last_at_str!r}"

    now = datetime.now(timezone.utc)
    elapsed = now - last_at
    window = timedelta(minutes=dedup_window_min)
    if elapsed < window:
        remaining = window - elapsed
        return True, (
            f"within {dedup_window_min}min window "
            f"(last published {int(elapsed.total_seconds())}s ago; "
            f"{int(remaining.total_seconds())}s remaining)"
        )
    return False, f"marker expired ({int(elapsed.total_seconds())}s ago > {dedup_window_min}min)"


def write_marker(
    bucket: str,
    key: str,
    *,
    dedup_key: str,
    message_preview: str,
) -> None:
    """Write or refresh the marker after a successful effect.

    Counts the effects in ``publish_count``. Never raises; a failure is logged
    and can lead to one duplicate.
    """
    try:
        make_client = _s3_client_factory()
        from botocore.exceptions import ClientError  # pyright: ignore[reportMissingTypeStubs]  # botocore ships no stubs
    except ImportError as exc:
        logger.warning(
            "dedup: marker write skipped — boto3 unavailable: %s", exc,
        )
        return
    client = make_client()
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    first_published_at = now_iso
    publish_count = 1
    try:
        resp = client.get_object(Bucket=bucket, Key=key)
        prior = json.loads(resp["Body"].read())
        first_published_at = prior.get("first_published_at", now_iso)
        publish_count = int(prior.get("publish_count", 0)) + 1
    except ClientError as exc:
        # botocore leaves ClientError.response unannotated; it is the parsed
        # error body, whose "Error" member maps string keys to strings.
        code = cast("Mapping[str, Mapping[str, str]]", exc.response).get("Error", {}).get("Code", "")
        if code != "NoSuchKey":
            logger.warning(
                "dedup: marker RMW read failed (writing fresh): %s", exc,
            )
    except Exception:  # JSON parse / corrupt marker — overwrite
        pass

    payload = {
        "dedup_key": dedup_key,
        "first_published_at": first_published_at,
        "last_published_at": now_iso,
        "publish_count": publish_count,
        "message_preview": message_preview[:200],
    }
    try:
        client.put_object(
            Bucket=bucket,
            Key=key,
            Body=json.dumps(payload).encode("utf-8"),
            ContentType="application/json",
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "dedup: marker write failed (best-effort, swallowed; next call "
            "within window may re-publish): %s", exc,
        )


def claim_marker(
    bucket: str,
    key: str,
    *,
    dedup_key: str,
    dedup_window_min: int = 0,
) -> tuple[bool, str]:
    """Claim a time window atomically.

    Returns ``(claimed, reason)``; only one of several callers gets True. An
    error returns True.
    """
    claimed, reason, _ = _claim_marker(
        bucket, key, dedup_key=dedup_key, dedup_window_min=dedup_window_min,
    )
    return claimed, reason


def claim_chat_marker(
    bucket: str, key: str, *, dedup_key: str, dedup_window_min: int,
) -> tuple[bool, str, Callable[[bool], None] | None]:
    """Claim a chat message before it is sent.

    Returns ``(claimed, reason, settle)``. Call ``settle(sent)``, if it is not
    None, with the outcome: True starts the window, False releases the claim. A
    claim that is never settled expires after five minutes.
    """
    return _claim_marker(
        bucket, key, dedup_key=dedup_key, dedup_window_min=dedup_window_min,
        lease_seconds=300,
    )


def claim_state_marker(
    bucket: str, key: str, *, dedup_key: str, state: bool,
) -> tuple[bool, str, Callable[[bool], None] | None]:
    """Claim a change of a boolean state before it is announced.

    Returns ``(claimed, reason, settle)``. Call ``settle(sent)``, if it is not
    None, with the outcome: True makes the new state final; False leaves the
    claim to expire after five minutes. A marker with the state and no lease
    counts as announced forever. A missing marker means False; errors raise, so
    that no caller announces a change that it did not claim.
    """
    return _claim_marker(
        bucket, key, dedup_key=dedup_key, dedup_window_min=0, state=state,
        lease_seconds=300,
    )


def _held(
    payload: Mapping[str, object],
    now: datetime,
    *,
    dedup_window_min: int,
    state: bool | None,
    lease_seconds: int | None,
) -> str | None:
    """Return the reason an existing marker refuses a claim, or None to go ahead.

    It reads nothing and writes nothing; the caller supplies the marker's payload.
    """
    lease_until = payload.get("lease_until")
    if lease_seconds is not None and lease_until:
        if now < datetime.fromisoformat(str(lease_until)):
            if state is not None:
                return "another sender holds the transition claim"
            return "another sender holds the chat claim"
        # A lease records the attempted transition. For a boolean state,
        # the opposite value is still the last announced state.
        if state is not None and payload.get("state") is not state:
            return "episode state unchanged"
        return None
    if state is not None:
        if payload.get("state") is state:
            return "episode state unchanged"
        return None
    last = payload.get("last_published_at") or payload.get("first_published_at") or ""
    try:
        elapsed = now - datetime.fromisoformat(str(last))
    except ValueError:
        elapsed = timedelta(minutes=dedup_window_min)
    if elapsed < timedelta(minutes=dedup_window_min):
        return (
            f"within {dedup_window_min}min window "
            f"(last sent {int(elapsed.total_seconds())}s ago)"
        )
    return None


def _claim_body(
    dedup_key: str,
    now: datetime,
    *,
    state: bool | None,
    lease_seconds: int | None,
) -> dict[str, object]:
    """Return the marker body that a claim writes, for a window, a state or a lease."""
    if lease_seconds is not None:
        body: dict[str, object] = {
            "dedup_key": dedup_key,
            "generation": uuid4().hex,
            "lease_until": (now + timedelta(seconds=lease_seconds)).isoformat(),
        }
        if state is not None:
            body["state"] = state
        return body
    timestamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "dedup_key": dedup_key,
        "first_published_at": timestamp,
        "last_published_at": timestamp,
        "publish_count": 1,
        "claimed": True,
    }


def _claim_marker(
    bucket: str,
    key: str,
    *,
    dedup_key: str,
    dedup_window_min: int,
    state: bool | None = None,
    lease_seconds: int | None = None,
) -> tuple[bool, str, Callable[[bool], None] | None]:
    try:
        make_client = _s3_client_factory()
        from botocore.exceptions import ClientError  # pyright: ignore[reportMissingTypeStubs]  # botocore ships no stubs
    except ImportError as exc:
        if state is not None:
            raise
        return True, f"boto3 unavailable, not claimed atomically: {exc!r}", None

    now = datetime.now(timezone.utc)
    body = _claim_body(dedup_key, now, state=state, lease_seconds=lease_seconds)

    def error_code(exc: ClientError) -> str:
        resp = cast("Mapping[str, Mapping[str, str]]", exc.response)
        return resp.get("Error", {}).get("Code", "")

    conditions: dict[str, str] = {"IfNoneMatch": "*"}
    try:
        client = make_client()
        try:
            resp = client.get_object(Bucket=bucket, Key=key)
        except ClientError as exc:
            if error_code(exc) != "NoSuchKey":
                raise
            if state is False:
                return False, "no open episode", None
        else:
            payload = cast("Mapping[str, object]", json.loads(resp["Body"].read()))
            held = _held(
                payload, now, dedup_window_min=dedup_window_min,
                state=state, lease_seconds=lease_seconds,
            )
            if held is not None:
                return False, held, None
            conditions = {"IfMatch": str(resp["ETag"])}

        try:
            receipt = client.put_object(
                Bucket=bucket, Key=key, Body=json.dumps(body).encode("utf-8"),
                ContentType="application/json", **conditions,
            )
        except ClientError as exc:
            if error_code(exc) in {"PreconditionFailed", "ConditionalRequestConflict", "412"}:
                return False, "another sender claimed this condition first", None
            raise
    except Exception as exc:  # noqa: BLE001 - only window-mode claims fail open
        if state is not None:
            raise
        logger.warning("dedup: claim errored (fail open): %s", exc)
        return True, f"claim error: {exc!r}", None
    etag = receipt.get("ETag")
    if lease_seconds is None or etag is None:
        return True, "claimed", None

    def settle(sent: bool) -> None:
        # If the lease expired and another sender took over, only that sender
        # can complete its own claim. A failure needs no DeleteObject access.
        if state is not None:
            if not sent:
                # Leave the five-minute claim in place to expire.
                return
            settled: dict[str, object] = {
                "dedup_key": dedup_key,
                "state": state,
                "generation": body["generation"],
                "last_published_at": datetime.now(timezone.utc).isoformat(),
            }
        else:
            settled = {"dedup_key": dedup_key, "generation": body["generation"]}
            if sent:
                settled["last_published_at"] = datetime.now(timezone.utc).isoformat()
        try:
            client.put_object(
                Bucket=bucket, Key=key, Body=json.dumps(settled).encode("utf-8"),
                ContentType="application/json", IfMatch=etag,
            )
        except Exception as exc:  # noqa: BLE001 - an unsettled claim expires
            logger.warning("dedup: could not settle claim: %s", exc)

    return True, "claimed", settle
