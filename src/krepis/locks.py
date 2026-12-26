"""
Producer-side write-coordination locks for Alpha Engine modules.

This module ships the single-writer-per-resource primitive that closes
the producer-side half of the same invariant the L4 SF MutualExclusionGuard
(DynamoDB conditional PUT, ROADMAP L274) enforces at the SF-execution
entry point.

**Why both layers.** The SF mutex catches duplicate cron-fired triggers
into the same Step Function (operator double-paste of
``aws stepfunctions start-execution``, EventBridge internal retry-on-
throttle, cross-region replay coincidence). It does NOT catch
operator-launched manual invocations that bypass the SF entirely —
e.g. ``python -m builders.daily_append`` from a forensic / backfill /
dev shell. Without a producer-side lock those manual runs could race
the SF-driven path at ArcticDB exactly like the 2026-05-26 dup-EB-
target incident did (321 unique-symbol ``E_NON_INCREASING_INDEX_VERSION``
races on the same trading instance). The producer-side lock is the
load-bearing surface for the manual-invocation path; the SF mutex is
the load-bearing surface for the SF-entry path. Both layers, the same
"single writer per resource" invariant.

**API.** :func:`universe_writer_lock` is a context manager:

.. code-block:: python

    from krepis.locks import (
        universe_writer_lock,
        LockHeldByAnotherWriterError,
    )

    try:
        with universe_writer_lock(writer_id="daily_append-prod"):
            daily_append(...)
    except LockHeldByAnotherWriterError as exc:
        # `exc.holder` carries the live lock's body so operators can
        # see who owns it without re-reading S3:
        #   {writer_id, started_at, ttl_epoch, hostname, pid}
        logger.error("daily_append refused: lock held by %s", exc.holder)
        raise SystemExit(1)

The first writer's ``put_object`` with ``IfNoneMatch="*"`` succeeds and
creates ``s3://{bucket}/{lock_key}``. Subsequent writers get
``ClientError`` with code ``PreconditionFailed`` (HTTP 412) and this
module translates that into :exc:`LockHeldByAnotherWriterError`. On
normal exit (success OR exception), the context manager deletes the
lock with ``IfMatch`` set to the ETag the acquiring ``put_object``
returned — so only the writer that holds the lock can release it. A
writer that outlived its TTL and whose lock another writer has since
taken over gets ``PreconditionFailed`` (412) on that delete, logs at
WARNING that the lock is no longer its own, and leaves the object
alone. Release is best-effort; never raises, never masks the inner
exception. The S3 lifecycle rule on the ``locks/`` prefix is the hard
backstop (TTL purge for processes that died uncleanly).

**Soft TTL self-recovery.** If a lock is present but its ``ttl_epoch``
has elapsed, :func:`universe_writer_lock` treats it as abandoned and
replaces it in one conditional PUT with ``IfMatch`` set to the ETag it
read. The soft TTL absorbs the gap between a process dying uncleanly
(kill -9, OOM-killer, SIGTERM cleanup-skip) and the next S3 lifecycle
sweep. The hard TTL (S3 lifecycle ``expires_after_days=1`` on the
``locks/`` prefix) is the authoritative purger — set it operator-side;
this module does not attempt to manage S3 lifecycle config.

**Why S3, not DynamoDB.** ROADMAP L274's SF mutex uses DynamoDB
conditional PUT — appropriate there because the SF state machine
already has DynamoDB grants for other coordination. The producer-side
lock attaches to a process that already has S3 GetObject/PutObject on
``alpha-engine-research/*`` (every ae-data caller does), so S3 keeps
the IAM surface narrow — no new resource grants required.

**Composes with.**

- :mod:`krepis.alerts` — when ``LockHeldByAnotherWriterError``
  fires from a daemon/cron-launched run, the caller's failure handler
  can publish to SNS+Telegram via :func:`krepis.alerts.publish`.
- ROADMAP L274 — the SF MutualExclusionGuard at the SF entry point.
  This module covers the producer-side path; L274 covers the SF path.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import socket
import time
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from typing import Protocol, TypedDict, cast
from krepis import s3_surface

logger = logging.getLogger(__name__)


class _Body(Protocol):
    def read(self) -> bytes: ...


class _S3Object(TypedDict):
    Body: _Body
    ETag: str


class _S3PutResult(TypedDict, total=False):
    ETag: str


class _S3Client(Protocol):
    def get_object(self, *, Bucket: str, Key: str) -> _S3Object: ...
    def put_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Body: bytes,
        ContentType: str,
        IfNoneMatch: str | None = None,
        IfMatch: str | None = None,
    ) -> _S3PutResult: ...
    def delete_object(self, *, Bucket: str, Key: str, IfMatch: str) -> object: ...


DEFAULT_BUCKET = "alpha-engine-research"
DEFAULT_LOCK_KEY = "locks/universe-writer.lock"

#: Declared S3 surface (``krepis.s3_surface``).
#: Conditional-put mutex objects live under the default key's top-level
#: ``locks`` namespace; acquire and release both write, and a stale-lock probe
#: reads. Callers passing their own ``key=`` own that prefix themselves, which
#: is why the caller-supplied entry sits alongside the literal one.
S3_SURFACE = (
    s3_surface.literal("locks", s3_surface.MODE_READWRITE),
    s3_surface.caller_supplied(
        "bucket= and key= are overridable per call site; a caller naming its "
        "own lock key owns that prefix's grant"
    ),
)
DEFAULT_TTL_SECONDS = 3600


def _as_int(value: object) -> int:
    """``int(value)`` for a decoded JSON value."""
    if isinstance(value, (int, float, str)):
        return int(value)
    raise TypeError(f"not a number: {value!r}")


@dataclasses.dataclass(frozen=True)
class LockHolder:
    """The body of a held lock — what was written into S3 at acquire time.

    Operators can inspect this by reading the lock object directly
    (``aws s3 cp s3://{bucket}/{lock_key} -``) to see who owns it
    without invoking this module. The same shape is attached to
    :exc:`LockHeldByAnotherWriterError` so callers see it in
    structured logs.
    """

    writer_id: str
    started_at: str  # ISO-8601 UTC
    ttl_epoch: int  # unix-seconds; soft expiry the next writer honors
    hostname: str
    pid: int

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, payload: str) -> "LockHolder":
        decoded: object = json.loads(payload)
        if not isinstance(decoded, dict):
            raise TypeError("the lock record is not a JSON object")
        d = cast("dict[str, object]", decoded)  # the keys of a JSON object are strings
        return cls(
            writer_id=str(d["writer_id"]),
            started_at=str(d["started_at"]),
            ttl_epoch=_as_int(d["ttl_epoch"]),
            hostname=str(d["hostname"]),
            pid=_as_int(d["pid"]),
        )


class LockHeldByAnotherWriterError(RuntimeError):
    """Raised by :func:`universe_writer_lock` when the lock is currently
    held and its soft TTL has not yet elapsed.

    The :attr:`holder` attribute carries the live lock body so the
    caller can log/render it without re-reading S3.
    """

    def __init__(self, holder: LockHolder, lock_uri: str) -> None:
        self.holder = holder
        self.lock_uri = lock_uri
        super().__init__(
            f"Lock {lock_uri} held by writer_id={holder.writer_id!r} "
            f"(host={holder.hostname} pid={holder.pid} "
            f"started_at={holder.started_at})"
        )


def _now_epoch() -> int:
    """Indirection for monkeypatching in tests."""
    return int(time.time())


def _now_iso() -> str:
    """Indirection for monkeypatching in tests."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _build_holder(writer_id: str, ttl_seconds: int) -> LockHolder:
    return LockHolder(
        writer_id=writer_id,
        started_at=_now_iso(),
        ttl_epoch=_now_epoch() + ttl_seconds,
        hostname=socket.gethostname(),
        pid=os.getpid(),
    )


def _read_existing_holder(
    s3_client: _S3Client, bucket: str, key: str
) -> tuple[LockHolder | None, str | None]:
    """Read + parse the current lock body and return ``(holder, etag)``.

    Returns ``(None, None)`` when the lock is absent. A malformed body
    returns ``(None, etag)`` — it can't be interpreted as "held by
    someone we know about", but the ETag still identifies the exact
    object version the next conditional PUT may replace.
    """
    try:
        from botocore.exceptions import ClientError  # pyright: ignore[reportMissingTypeStubs]  # botocore ships no stubs
    except ImportError:  # pragma: no cover - botocore is a hard dep
        raise

    try:
        obj = s3_client.get_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        # botocore leaves it unannotated; its "Error" member maps strings to strings.
        if cast("Mapping[str, Mapping[str, str]]", exc.response).get("Error", {}).get("Code") in (
            "NoSuchKey",
            "404",
        ):
            return None, None
        raise
    etag = obj.get("ETag")
    body = obj["Body"].read()
    try:
        return LockHolder.from_json(body.decode("utf-8")), etag
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        logger.warning(
            "Malformed lock body at s3://%s/%s — treating as absent: %s",
            bucket,
            key,
            exc,
        )
        return None, etag


def _try_conditional_put(
    s3_client: _S3Client, bucket: str, key: str, holder: LockHolder
) -> str | None:
    """Attempt ``put_object(IfNoneMatch='*')``.

    Returns the ``ETag`` of the object this writer created on success
    (``None`` if the service returned no usable ETag), and ``None`` on
    PreconditionFailed (lock now held by someone else). The ETag is the
    release credential: only the writer that created this exact object
    version passes the conditional delete.
    """
    from botocore.exceptions import ClientError  # pyright: ignore[reportMissingTypeStubs]  # botocore ships no stubs

    try:
        response = s3_client.put_object(
            Bucket=bucket,
            Key=key,
            Body=holder.to_json().encode("utf-8"),
            IfNoneMatch="*",
            ContentType="application/json",
        )
        etag = response.get("ETag")
        return etag if etag else None
    except ClientError as exc:
        # botocore leaves it unannotated; its "Error" member maps strings to strings.
        code = cast("Mapping[str, Mapping[str, str]]", exc.response).get("Error", {}).get("Code")
        # S3 returns "PreconditionFailed" on If-None-Match conflict;
        # legacy mocks / older boto3 surface "412" as the bare HTTP
        # status — accept both.
        if code in ("PreconditionFailed", "412", "ConditionalRequestConflict"):
            return None
        raise


def _try_replace_stale_lock(
    s3_client: _S3Client,
    bucket: str,
    key: str,
    holder: LockHolder,
    existing_etag: str,
) -> str | None:
    """Replace an expired/malformed lock with ``put_object(IfMatch=...)``.

    Returns the new object's ``ETag`` on success (``None`` if the service
    returned no usable ETag), and ``None`` on a lost write. S3 reports
    the lost write as ``PreconditionFailed`` / ``412`` when another
    writer replaced the lock first, ``ConditionalRequestConflict``, or
    ``NoSuchKey`` when the lock disappeared before the replace.
    """
    from botocore.exceptions import ClientError  # pyright: ignore[reportMissingTypeStubs]  # botocore ships no stubs

    try:
        response = s3_client.put_object(
            Bucket=bucket,
            Key=key,
            Body=holder.to_json().encode("utf-8"),
            IfMatch=existing_etag,
            ContentType="application/json",
        )
        etag = response.get("ETag")
        return etag if etag else None
    except ClientError as exc:
        # botocore leaves it unannotated; its "Error" member maps strings to strings.
        code = cast("Mapping[str, Mapping[str, str]]", exc.response).get("Error", {}).get("Code")
        if code in (
            "PreconditionFailed",
            "412",
            "ConditionalRequestConflict",
            "NoSuchKey",
            "404",
        ):
            return None
        raise


def _is_precondition_failed(exc: BaseException) -> bool:
    """True if ``exc`` is an S3 ``PreconditionFailed`` (or bare 412)."""
    from botocore.exceptions import ClientError  # pyright: ignore[reportMissingTypeStubs]  # botocore ships no stubs

    if not isinstance(exc, ClientError):
        return False
    # botocore leaves it unannotated; its "Error" member maps strings to strings,
    # and its "ResponseMetadata" member carries the bare HTTP status.
    response = cast("Mapping[str, object]", exc.response)
    error = cast("Mapping[str, str]", response.get("Error") or {})
    if error.get("Code") in ("PreconditionFailed", "412"):
        return True
    metadata = cast("Mapping[str, object]", response.get("ResponseMetadata") or {})
    return metadata.get("HTTPStatusCode") == 412


@contextmanager
def universe_writer_lock(
    writer_id: str,
    *,
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
    bucket: str = DEFAULT_BUCKET,
    lock_key: str = DEFAULT_LOCK_KEY,
    s3_client: _S3Client | None = None,
) -> Generator[LockHolder, None, None]:
    """Acquire the universe-writer lock; release on context exit.

    Yields the :class:`LockHolder` so the caller can log it / surface it.

    :param writer_id: Logical name of the writer attempting acquisition
        (e.g. ``"daily_append-prod"``, ``"backfill-260530"``). Carried
        into the lock body so a held lock identifies its owner. NOT
        used for acquisition uniqueness — the lock is single-holder
        regardless of writer_id collision.
    :param ttl_seconds: Soft TTL. If a stale lock exists with an
        elapsed ``ttl_epoch``, this writer will replace it conditionally.
        Default 1h matches the longest realistic ``daily_append`` run.
    :param bucket: S3 bucket (default ``alpha-engine-research``).
    :param lock_key: Lock object key (default ``locks/universe-writer.lock``).
    :param s3_client: Optional boto3 S3 client override (for tests).
    :raises LockHeldByAnotherWriterError: If the lock is currently held
        and its soft TTL has not elapsed.
    """
    if s3_client is None:
        import boto3  # pyright: ignore[reportMissingTypeStubs]  # boto3 ships no stubs

        s3_client = cast("_S3Client", boto3.client("s3"))  # pyright: ignore[reportUnknownMemberType]  # boto3 ships no stubs

    lock_uri = f"s3://{bucket}/{lock_key}"
    holder = _build_holder(writer_id=writer_id, ttl_seconds=ttl_seconds)

    # First attempt — conditional PUT. The returned ETag is what makes
    # the release ours alone: a writer whose TTL expired and whose lock
    # was taken over no longer matches and must not delete it.
    etag = _try_conditional_put(s3_client, bucket, lock_key, holder)
    if not etag:
        # Lock is held. Inspect it; if soft TTL has elapsed, treat as
        # abandoned and self-recover. Otherwise raise.
        existing, existing_etag = _read_existing_holder(s3_client, bucket, lock_key)
        if existing is not None and existing.ttl_epoch > _now_epoch():
            raise LockHeldByAnotherWriterError(existing, lock_uri)
        # Stale-or-malformed: replace the exact object version we read in
        # one conditional PUT. If the lock disappeared meanwhile, create
        # it fresh with IfNoneMatch instead.
        logger.warning(
            "Stale or malformed lock at %s — overriding "
            "(existing_ttl_epoch=%s, now=%s)",
            lock_uri,
            getattr(existing, "ttl_epoch", None),
            _now_epoch(),
        )
        if existing_etag is None:
            etag = _try_conditional_put(s3_client, bucket, lock_key, holder)
        else:
            etag = _try_replace_stale_lock(
                s3_client, bucket, lock_key, holder, existing_etag
            )
        if not etag:
            # Someone else raced us to the takeover. Re-read and raise
            # with the new holder. Do NOT loop — caller should retry
            # deliberately with backoff if they want.
            existing, _ = _read_existing_holder(s3_client, bucket, lock_key)
            if existing is None:
                # Race window with no holder visible — fallthrough to
                # raise with a placeholder so the caller doesn't get
                # an empty-handed exception.
                existing = holder  # not us, but shape-compatible
            raise LockHeldByAnotherWriterError(existing, lock_uri)

    logger.info(
        "Acquired universe-writer lock at %s (writer_id=%s, ttl_epoch=%d)",
        lock_uri,
        holder.writer_id,
        holder.ttl_epoch,
    )

    try:
        yield holder
    finally:
        # Release is best-effort. Never raises, never masks the inner
        # exception. The hard S3-lifecycle TTL is the authoritative
        # purger if this delete misses.
        try:
            s3_client.delete_object(Bucket=bucket, Key=lock_key, IfMatch=etag)
            logger.info("Released universe-writer lock at %s", lock_uri)
        except Exception as exc:  # noqa: BLE001 - best-effort cleanup
            if _is_precondition_failed(exc):
                # Another writer took this key over after our soft TTL
                # elapsed. The object there is no longer ours; leave it.
                logger.warning(
                    "Lock at %s is no longer this writer's (ETag %s no "
                    "longer matches) — leaving it in place",
                    lock_uri,
                    etag,
                )
            else:
                logger.warning(
                    "Failed to release lock at %s — relying on S3 lifecycle "
                    "TTL: %s",
                    lock_uri,
                    exc,
                )
