"""Publish the API part of a model registry to S3, prove it arrived, and record the check.

The source holds two sections that the readers of the published copy must not see. The rest is
published byte for byte, comments included, so that its digest changes only when the source does.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sys
from importlib import import_module
from pathlib import Path
from typing import Protocol, TypedDict, cast

import boto3  # pyright: ignore[reportMissingTypeStubs]  # SDK ships without type stubs
import yaml
from botocore.exceptions import BotoCoreError, ClientError  # pyright: ignore[reportMissingTypeStubs]  # SDK ships without type stubs
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from yaml.nodes import MappingNode, ScalarNode

from krepis import s3_surface
from krepis.cost import unpriced_live_primaries
from krepis.model_registry import ModelRegistryDocument, Registry
from krepis.safe_arguments import ArgumentParser
from krepis.safe_errors import failure, invalid_fields, start_logging
from krepis.spot_evidence import parse_s3_uri
from krepis.strict_config import json_document, yaml_document

logger = logging.getLogger("krepis.publish_llm_model_registry")
PRIVATE_SECTIONS = ("native_registry", "agent_registry")
#: In place of a digest. S3 answers 403 for a missing key unless the role may list the bucket,
#: so "absent" and "refused" cannot be told apart, and neither one is a match.
UNREADABLE = "absent or unreadable"
SCHEDULE = "schedule"
S3_SURFACE = (
    s3_surface.caller_supplied("the published object is the settings' registry_uri; the shared check "
                               + "publisher chooses the key of the record"),
)


class PublishSettings(BaseModel):
    """Deployment facts for the published registry, its check and its readers."""

    model_config = ConfigDict(extra="forbid")
    check_id: str = Field(min_length=1, pattern=r"^[^/]+$")
    label: str = Field(min_length=1)
    cadence_minutes: int = Field(gt=0)
    # Every check record is a ``latest.json``, a rehearsal's too, so none can ever replace a YAML object.
    registry_uri: str = Field(pattern=r"^s3://[^/]+/.*[^/]\.ya?ml$")
    consumers: dict[str, str] = Field(min_length=1)
    failure_impact: str = Field(min_length=1)


class Finding(TypedDict):
    key: str
    detail: str


class Envelope(TypedDict):
    check_id: str
    ran_at: str
    status: str
    summary: str


class EnvelopePublisher(Protocol):
    def build(self, *, check_id: str, label: str, cadence_minutes: int, status: str, summary: str,
              findings: list[Finding]) -> Envelope: ...

    def emit(self, envelope: Envelope, *, dry_run: bool) -> str | None: ...


class ObjectBody(Protocol):
    def read(self) -> bytes: ...


class ObjectRead(TypedDict):
    Body: ObjectBody


class ObjectStore(Protocol):
    def get_object(self, *, Bucket: str, Key: str) -> ObjectRead: ...

    def put_object(self, *, Bucket: str, Key: str, Body: bytes) -> object: ...


def _publisher() -> EnvelopePublisher:
    """The fleet's shared check publisher, which only this command needs."""
    return cast(EnvelopePublisher, import_module("nousergon_lib.fleet_check_result"))


def _store() -> ObjectStore:
    return cast(ObjectStore, boto3.client("s3"))  # pyright: ignore[reportUnknownMemberType]  # boto3 dynamically generates the client


def api_projection(path: Path) -> bytes:
    """The registry's own bytes without its private sections, or an error if that is not proven."""
    text = path.read_bytes().decode("utf-8")
    document = yaml_document(text)
    _ = ModelRegistryDocument.model_validate(document)
    sections = cast("dict[str, object]", document)
    registry = Registry(path, sections)  # Safe to index now: every row has its own id.
    if not any(registry.iter_live_groups()):
        raise ValueError("no API group has a live model")
    # A live group's first model with no price card records every call of its model as unpriced, and
    # nothing else fails. Nameless: the source's own text must reach neither the record nor a log.
    if unpriced_live_primaries(registry):
        raise ValueError("a live group's first model has no active price card")

    root = cast(MappingNode, yaml.compose(text, Loader=yaml.SafeLoader))  # pyright: ignore[reportUnknownMemberType]  # as in strict_config
    keys = [cast(ScalarNode, key) for key, _ in root.value]
    starts = [key.start_mark.index for key in keys] + [len(text)]
    kept = text[:starts[0]] + "".join(
        text[start:end] for key, start, end in zip(keys, starts, starts[1:]) if key.value not in PRIVATE_SECTIONS)
    if yaml_document(kept) != {name: value for name, value in sections.items() if name not in PRIVATE_SECTIONS}:
        raise ValueError("the projection would lose or change a section")
    return kept.encode("utf-8")


def _log(step: str, outcome: str, **facts: str | None) -> None:
    logger.info(json.dumps({"step": step, "outcome": outcome, **facts}, sort_keys=True))


def _digest(store: ObjectStore, uri: str, step: str) -> str:
    """The SHA-256 of the whole published object, or :data:`UNREADABLE`."""
    bucket, key = parse_s3_uri(uri)
    try:
        digest = hashlib.sha256(store.get_object(Bucket=bucket, Key=key)["Body"].read()).hexdigest()
    except (BotoCoreError, ClientError) as error:
        _log(step, "unreadable", error=failure(error))
        return UNREADABLE
    _log(step, "read", sha256=digest)
    return digest


class Check:
    """The one stored record of this publish, which the console reads."""

    def __init__(self, settings: PublishSettings, publisher: EnvelopePublisher, *, dry_run: bool) -> None:
        self._settings: PublishSettings = settings
        self._publisher: EnvelopePublisher = publisher
        self._dry_run: bool = dry_run

    def record(self, status: str, summary: str, facts: str) -> bool:
        """Whether the record is stored: the shared publisher logs a failed write and returns."""
        settings = self._settings
        envelope = self._publisher.build(
            check_id=settings.check_id, label=settings.label, cadence_minutes=settings.cadence_minutes,
            status=status, summary=summary,
            findings=[{"key": name, "detail": f"{reader} {facts}"} for name, reader in settings.consumers.items()])
        _log("check", status, summary=summary, facts=facts)
        uri = self._publisher.emit(envelope, dry_run=self._dry_run)
        if self._dry_run:
            return True
        if uri is None:
            _log("check record", "not written")
            return False
        bucket, key = parse_s3_uri(uri)
        try:
            stored = envelope["ran_at"].encode() in _store().get_object(Bucket=bucket, Key=key)["Body"].read()
        except (BotoCoreError, ClientError) as error:
            _log("check record", "unreadable", error=failure(error))
            return False
        _log("check record", "stored" if stored else "another run's")
        return stored


def publish(settings: PublishSettings, check: Check, body: bytes, event_name: str) -> int:
    """Upload *body*, read it back and record the comparison. Returns the exit code."""
    store = _store()
    uri, source = settings.registry_uri, hashlib.sha256(body).hexdigest()
    before = _digest(store, uri, "read before upload")
    # The push run keeps the copy current. A scheduled run that finds another one has found a fault.
    drift = f"{uri} could not be shown to match the source when the scheduled run began" if (
        event_name == SCHEDULE and before != source) else None
    # Recorded first: once the copy is repaired, no later run could see the fault.
    if drift and not check.record("error", f"{drift}; replacing it.", f"source {source}, before {before}"):
        return 1

    upload_error = None
    bucket, key = parse_s3_uri(uri)
    try:
        _ = store.put_object(Bucket=bucket, Key=key, Body=body)
    except (BotoCoreError, ClientError) as error:
        upload_error = failure(error)
    _log("upload", "failed" if upload_error else "sent", error=upload_error)

    after = _digest(store, uri, "read back")
    if after != source:
        status, summary = "error", f"{uri} is not the source's copy after the publish: {settings.failure_impact}."
    elif upload_error:
        status, summary = "error", f"{uri} is the source's copy, but this run could not upload it."
    elif drift:
        status, summary = "error", f"{drift}; it is replaced and read back. Find out why no push run had published it."
    else:
        status, summary = "ok", f"{uri} is published and read back."
    stored = check.record(status, summary, f"source {source}, before {before}, after {after}, "
                          + f"upload {upload_error or 'sent'}")
    return 0 if stored and status == "ok" else 1


def main(argv: list[str] | None = None) -> int:
    """Exit 0 when published, read back and recorded; 1 on a failure; 2 when an input was refused."""
    parser = ArgumentParser(prog="python -m krepis.publish_llm_model_registry", description=__doc__)
    _ = parser.add_argument("--settings", type=Path, required=True, help="JSON deployment settings")
    _ = parser.add_argument("--registry", type=Path, required=True, help="the registry to publish")
    _ = parser.add_argument("--event-name", required=True, choices=("push", SCHEDULE, "workflow_dispatch"))
    _ = parser.add_argument("--dry-run", action="store_true", help="check both files, and read and write nothing")
    args = parser.parse_args(argv)
    start_logging(logger.name)
    try:
        settings = PublishSettings.model_validate(json_document(cast(Path, args.settings).read_text(encoding="utf-8")))
    except ValidationError as error:
        parser.refuse(f"the settings were refused: {invalid_fields(error, PublishSettings)}")
    except (OSError, ValueError) as error:
        parser.refuse(f"the settings were refused: {failure(error)}")

    dry_run = cast(bool, args.dry_run)
    try:
        check = Check(settings, _publisher(), dry_run=dry_run)
        try:
            body = api_projection(cast(Path, args.registry))
        except Exception as error:  # Whatever was wrong with the source, it is not published.
            reason = invalid_fields(error, ModelRegistryDocument) if isinstance(error, ValidationError) else failure(error)
            _ = check.record("error", f"the source registry was refused, so {settings.registry_uri} was left as it was.",
                             f"not measured: {reason}")
            return 2
        if dry_run:
            _ = check.record("ok", "dry run: the source can be published.", "not measured")
            return 0
        return publish(settings, check, body, cast(str, args.event_name))
    except Exception as error:  # No traceback: it can quote what the program was given.
        _log("publish", "stopped", error=failure(error))
        return 1


if __name__ == "__main__":
    sys.exit(main())
