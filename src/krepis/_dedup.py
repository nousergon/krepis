"""
Shared S3-marker-backed dedup substrate.

Extracted from :mod:`krepis.alerts` (v0.24.0) when :mod:`krepis.email_sender`
became the second consumer of the identical "at most one effect per key per
window" pattern (config#2291) — per the ``~/Development/CLAUDE.md`` SOTA
rule (lift to lib when >=2 consumers exist), this now lives once and both
``alerts.publish`` and ``email_sender.send_email`` call it. Each caller owns
its own marker *prefix* (``alerts.publish`` uses ``_alerts/_dedup``;
``email_sender.send_email`` uses ``_email/_dedup``) so the two dedup
namespaces never collide even though the underlying mechanism, S3 bucket,
and marker JSON shape are shared.

**Mechanism.** ``check_marker`` reads
``s3://{bucket}/{marker_prefix}/{sha1(dedup_key)[:16]}.json``; if it exists
and is within ``dedup_window_min`` minutes (``None`` = forever), the caller
should skip its effect. After a successful fresh effect, ``write_marker``
persists (read-modify-write) an incremented ``publish_count`` — the field
name is generic ("count of effects gated by this marker"), not specific to
alerts or email.

**Failure behavior.** Fail-safe throughout: any S3/boto3 error, including a
corrupt/unparseable marker, resolves to "no marker" (i.e. the caller
proceeds with its effect) rather than silently suppressing it. An extra
alert/email is preferable to a dropped one because the marker bucket was
transiently unreachable.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timedelta, timezone
from collections.abc import Callable, Mapping
from typing import Final, Protocol, TypedDict, cast
from uuid import uuid4
from krepis import s3_surface

logger = logging.getLogger(__name__)


class _StreamingBody(Protocol):
    def read(self) -> bytes: ...


class _GetObjectResponse(TypedDict):
    Body: _StreamingBody


class _PutObjectResponse(TypedDict, total=False):
    ETag: str


class _S3MarkerClient(Protocol):
    """The boto3 S3 client methods this module calls (boto3 ships no stubs)."""

    def get_object(self, *, Bucket: str, Key: str) -> _GetObjectResponse: ...

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str, **conditions: str) -> _PutObjectResponse: ...

DEFAULT_DEDUP_BUCKET: Final[str] = "alpha-engine-research"

#: Declared S3 surface (``krepis.s3_surface``, alpha-engine-config-I8156).
#: The marker prefix is a REQUIRED keyword of every entry point here
#: (``marker_prefix=``); this module never chooses a namespace of its own, so
#: the grant obligation belongs to whichever consumer picks the prefix.
S3_SURFACE = (
    s3_surface.caller_supplied(
        "every entry point takes marker_prefix= from the caller; this module "
        "names no namespace of its own"
    ),
)


def marker_key(dedup_key: str, *, marker_prefix: str) -> str:
    """Stable S3 key for a dedup_key marker under ``marker_prefix``.

    Hashes the dedup_key so the on-disk path is opaque + bounded length.
    The original dedup_key is preserved inside the marker JSON body for
    debugging.
    """
    digest = hashlib.sha1(dedup_key.encode("utf-8")).hexdigest()[:16]
    return f"{marker_prefix}/{digest}.json"


def check_marker(
    bucket: str,
    key: str,
    *,
    dedup_window_min: int | None,
) -> tuple[bool, str]:
    """Check whether a recent effect for this marker key is still in window.

    Returns ``(within_window, reason)``. ``within_window=True`` means the
    caller should skip its effect (already done within the window);
    ``False`` means proceed.

    Fail-safe: any S3 error other than NoSuchKey returns
    ``(False, "<error description>")`` so the caller proceeds. An extra
    effect (alert / email) is preferable to silently dropping a real one
    because the marker bucket was unreachable.

    ``dedup_window_min=None`` means "forever" — any existing marker
    suppresses subsequent effects indefinitely.
    """
    try:
        import boto3  # pyright: ignore[reportMissingTypeStubs]  # boto3 ships no stubs
        from botocore.exceptions import ClientError  # pyright: ignore[reportMissingTypeStubs]  # botocore ships no stubs
    except ImportError as exc:
        return False, f"boto3 unavailable: {exc!r}"
    try:
        client = cast("_S3MarkerClient", boto3.client("s3"))  # pyright: ignore[reportUnknownMemberType]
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
        last_at = datetime.fromisoformat(last_at_str.replace("Z", "+00:00"))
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
    """Persist (or refresh) the dedup marker after a successful effect.

    Read-modify-write: increments ``publish_count`` if the marker already
    exists, otherwise starts a fresh marker. Best-effort — any failure is
    logged at WARNING and swallowed (worst case: one duplicate effect next
    time within the window).
    """
    try:
        import boto3  # pyright: ignore[reportMissingTypeStubs]  # boto3 ships no stubs
        from botocore.exceptions import ClientError  # pyright: ignore[reportMissingTypeStubs]  # botocore ships no stubs
    except ImportError as exc:
        logger.warning(
            "dedup: marker write skipped — boto3 unavailable: %s", exc,
        )
        return
    client = boto3.client("s3")
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    first_published_at = now_iso
    publish_count = 1
    try:
        resp = cast("_S3MarkerClient", client).get_object(Bucket=bucket, Key=key)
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
        cast("_S3MarkerClient", client).put_object(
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
    state: bool | None = None,
) -> tuple[bool, str]:
    """Atomically claim a new window or a change in boolean episode state.

    With state, a missing marker means False and the marker has no expiry.
    Storage errors propagate in state mode so callers cannot announce a
    transition they did not claim. Window-mode callers retain fail-open behavior.
    """
    claimed, reason, _ = _claim_marker(
        bucket, key, dedup_key=dedup_key, dedup_window_min=dedup_window_min, state=state,
    )
    return claimed, reason


def claim_chat_marker(
    bucket: str, key: str, *, dedup_key: str, dedup_window_min: int,
) -> tuple[bool, str, Callable[[bool], None] | None]:
    """Claim a chat receipt before sending and settle it with the send outcome.

    A confirmed send starts the cooldown. A failed send releases the claim
    with a conditional overwrite. The lease also expires if its owner
    crashes or cannot settle the receipt.
    """
    return _claim_marker(
        bucket, key, dedup_key=dedup_key, dedup_window_min=dedup_window_min,
        lease_seconds=300,
    )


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
        import boto3  # pyright: ignore[reportMissingTypeStubs]  # boto3 ships no stubs
        from botocore.exceptions import ClientError  # pyright: ignore[reportMissingTypeStubs]  # botocore ships no stubs
    except ImportError as exc:
        if state is not None:
            raise
        return True, f"boto3 unavailable, not claimed atomically: {exc!r}", None

    now = datetime.now(timezone.utc)
    timestamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    body: dict[str, object] = {
        "dedup_key": dedup_key,
        "first_published_at": timestamp,
        "last_published_at": timestamp,
        "publish_count": 1,
        "claimed": True,
    }
    if state is not None:
        # Give every state change its own ETag, including open/close/reopen
        # in the same second. A stale writer cannot match a later generation.
        body.update(state=state, generation=uuid4().hex)
    if lease_seconds is not None:
        body = {
            "dedup_key": dedup_key,
            "generation": uuid4().hex,
            "lease_until": (now + timedelta(seconds=lease_seconds)).isoformat(),
        }

    def error_code(exc: ClientError) -> str:
        resp = cast("Mapping[str, Mapping[str, str]]", exc.response)
        return resp.get("Error", {}).get("Code", "")

    conditions: dict[str, str] = {"IfNoneMatch": "*"}
    try:
        client = cast("_S3MarkerClient", boto3.client("s3"))  # pyright: ignore[reportUnknownMemberType]
        try:
            resp = cast("Mapping[str, object]", client.get_object(Bucket=bucket, Key=key))
        except ClientError as exc:
            if error_code(exc) != "NoSuchKey":
                raise
            if state is False:
                return False, "no open episode", None
        else:
            payload = cast("dict[str, object]", json.loads(cast("_StreamingBody", resp["Body"]).read()))
            if state is not None:
                if payload.get("state") is state:
                    return False, "episode state unchanged", None
            elif lease_seconds is not None and payload.get("lease_until"):
                if now < datetime.fromisoformat(str(payload["lease_until"])):
                    return False, "another sender holds the chat claim", None
            else:
                last = payload.get("last_published_at") or payload.get("first_published_at") or ""
                try:
                    elapsed = now - datetime.fromisoformat(str(last).replace("Z", "+00:00"))
                except ValueError:
                    elapsed = timedelta(minutes=dedup_window_min)
                if elapsed < timedelta(minutes=dedup_window_min):
                    return False, (
                        f"within {dedup_window_min}min window "
                        f"(last sent {int(elapsed.total_seconds())}s ago)"
                    ), None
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
        settled = {"dedup_key": dedup_key, "generation": body["generation"]}
        if sent:
            settled["last_published_at"] = datetime.now(timezone.utc).isoformat()
        try:
            client.put_object(
                Bucket=bucket, Key=key, Body=json.dumps(settled).encode("utf-8"),
                ContentType="application/json", IfMatch=etag,
            )
        except Exception as exc:  # noqa: BLE001 - an unsettled claim expires
            logger.warning("dedup: could not settle chat claim: %s", exc)

    return True, "claimed", settle
