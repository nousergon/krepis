"""Publish the result of verifying a model registry's deployed copy."""

from __future__ import annotations

import argparse
import logging
import sys
from importlib import import_module
from pathlib import Path
from typing import Protocol, TypedDict, cast

import boto3  # pyright: ignore[reportMissingTypeStubs]  # SDK ships without type stubs
from botocore.exceptions import ClientError  # pyright: ignore[reportMissingTypeStubs]  # SDK ships without type stubs
from pydantic import BaseModel, ConfigDict, Field, ValidationError

logger = logging.getLogger("publish_llm_model_registry_check")
ABSENT = "ABSENT"
VALID_EVENTS = ("push", "schedule", "workflow_dispatch")


class CheckSettings(BaseModel):
    """Deployment facts for the registry check and its downstream readers."""

    model_config = ConfigDict(extra="forbid")
    check_id: str = Field(min_length=1, pattern=r"^[^/]+$")
    label: str = Field(min_length=1)
    cadence_minutes: int = Field(gt=0)
    registry_uri: str = Field(pattern=r"^s3://[^/]+/.+")
    consumers: dict[str, str] = Field(min_length=1)
    failure_impact: str = Field(min_length=1)


class Finding(TypedDict):
    key: str
    detail: str


class Verdict(TypedDict):
    status: str
    summary: str
    findings: list[Finding]
    exit: int


class Envelope(TypedDict):
    check_id: str
    ran_at: str
    status: str
    summary: str


class EnvelopePublisher(Protocol):
    RESEARCH_BUCKET: str

    def build(
        self,
        *,
        check_id: str,
        label: str,
        cadence_minutes: int,
        status: str,
        summary: str,
        findings: list[Finding],
    ) -> Envelope: ...

    def emit(self, envelope: Envelope, *, dry_run: bool) -> str | None: ...

    def key_for(self, check_id: str) -> str: ...


class ObjectBody(Protocol):
    def read(self) -> bytes: ...


class ObjectRead(TypedDict):
    Body: ObjectBody


class ObjectReader(Protocol):
    def get_object(self, *, Bucket: str, Key: str) -> ObjectRead: ...


def _short(sha: str) -> str:
    return sha if sha == ABSENT else sha[:12]


def build_verdict(
    settings: CheckSettings,
    *,
    event_name: str,
    repo_sha: str,
    pre_sha: str,
    post_sha: str,
) -> Verdict:
    """Grade the registry comparison supplied by the deployment workflow."""
    if event_name not in VALID_EVENTS:
        raise ValueError(
            f"event_name must be one of {VALID_EVENTS}, got {event_name!r}"
        )

    verified = repo_sha == post_sha
    drifted = pre_sha != repo_sha
    findings: list[Finding] = [
        {
            "key": key,
            "detail": (
                f"{detail} repo sha256 {_short(repo_sha)}, "
                f"pre-publish s3 sha256 {_short(pre_sha)}, "
                f"post-publish s3 sha256 {_short(post_sha)}, "
                f"drifted_before_publish={drifted}, verified={verified}"
            ),
        }
        for key, detail in settings.consumers.items()
    ]

    if not verified:
        return {
            "status": "error",
            "summary": (
                f"readback of {settings.registry_uri} did not match the repo after "
                f"publish (repo {_short(repo_sha)} != published {_short(post_sha)}) "
                f"-- {settings.failure_impact}."
            ),
            "findings": findings,
            "exit": 1,
        }

    if event_name == "schedule" and drifted:
        return {
            "status": "error",
            "summary": (
                f"{settings.registry_uri} had DRIFTED from the repo (pre-publish "
                f"s3 sha256 {_short(pre_sha)}, repo sha256 {_short(repo_sha)}) "
                "and has been republished and verified by the schedule arm "
                "-- the push arm that should have kept it current did not."
            ),
            "findings": findings,
            "exit": 1,
        }

    return {
        "status": "ok",
        "summary": f"{settings.registry_uri} published and verified, sha256 {_short(repo_sha)}.",
        "findings": findings,
        "exit": 0,
    }


def _publisher() -> EnvelopePublisher:
    """Load the shared fleet publisher only for the CLI invocation."""
    return cast(EnvelopePublisher, import_module("nousergon_lib.fleet_check_result"))


def _verify_envelope_landed(
    client: ObjectReader, publisher: EnvelopePublisher, envelope: Envelope
) -> bool:
    """Verify the shared publisher's write because its emit API does not raise."""
    key = publisher.key_for(envelope["check_id"])
    try:
        body = client.get_object(Bucket=publisher.RESEARCH_BUCKET, Key=key)[
            "Body"
        ].read()
    except ClientError as exc:
        logger.error("check envelope not readable at %s: %s", key, exc)
        return False
    return envelope["ran_at"].encode() in body


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--settings", type=Path, required=True, help="JSON deployment settings"
    )
    ap.add_argument("--event-name", required=True, choices=VALID_EVENTS)
    ap.add_argument("--repo-sha", required=True)
    ap.add_argument("--pre-sha", required=True)
    ap.add_argument("--post-sha", required=True)
    ap.add_argument(
        "--dry-run", action="store_true", help="compute the verdict without publishing"
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        settings = CheckSettings.model_validate_json(args.settings.read_bytes())
        publisher = _publisher()
    except (OSError, ImportError, ValidationError) as exc:
        ap.error(str(exc))

    verdict = build_verdict(
        settings,
        event_name=args.event_name,
        repo_sha=args.repo_sha,
        pre_sha=args.pre_sha,
        post_sha=args.post_sha,
    )
    envelope = publisher.build(
        check_id=settings.check_id,
        label=settings.label,
        cadence_minutes=settings.cadence_minutes,
        status=verdict["status"],
        summary=verdict["summary"],
        findings=verdict["findings"],
    )
    uri = publisher.emit(envelope, dry_run=args.dry_run)
    logger.info(
        "%s: %s — %s", envelope["status"], uri or "(not published)", envelope["summary"]
    )
    for finding in verdict["findings"]:
        logger.info("  %s: %s", finding["key"], finding["detail"])

    if not args.dry_run:
        client = cast(ObjectReader, boto3.client("s3"))  # pyright: ignore[reportUnknownMemberType]  # boto3 dynamically generates the client
        if not _verify_envelope_landed(client, publisher, envelope):
            logger.error(
                "the check envelope was not readable back from s3://%s/%s -- "
                "fleet_check_result.emit never raises, so this component's "
                "console row would be silently absent.",
                publisher.RESEARCH_BUCKET,
                publisher.key_for(settings.check_id),
            )
            return 1
    return verdict["exit"]


if __name__ == "__main__":
    sys.exit(main())
