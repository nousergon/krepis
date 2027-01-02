"""Store the finished traces in each program's folder and report what remains."""
from __future__ import annotations

import fcntl
import logging
import os
from datetime import datetime, timezone
from fnmatch import fnmatchcase
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

from pydantic import Field, field_validator, model_validator
from pydantic_core import PydanticCustomError

from krepis import check_record, host_cli, trace_store
from krepis.agent_slot import agent_folder
from krepis.agent_slot.settings import KeyPrefix, S3BucketName, S3Prefix, StrictModel
from krepis.safe_arguments import ArgumentParser
from krepis.safe_errors import failure, start_logging

if TYPE_CHECKING:
    from krepis.agent_slot.slot import ObjectStore

JOB_NAME: Final = "trace-folders"
CHECK_ID = "trace_folders"
logger = logging.getLogger("krepis.trace_folders")


class Program(StrictModel):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    folder: Path
    key_prefix: KeyPrefix

    @field_validator("folder")
    @classmethod
    def _absolute(cls, path: Path) -> Path:
        if path.anchor != "/" or ".." in path.parts or "\0" in str(path):
            raise ValueError("expected an absolute folder without parent references")
        return path


class Settings(StrictModel):
    bucket: S3BucketName
    programs: tuple[Program, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _each_once(self) -> Settings:
        for field in ("name", "folder", "key_prefix"):
            if len({getattr(program, field) for program in self.programs}) != len(self.programs):
                raise PydanticCustomError("duplicate_program_field", f"each program needs its own {field}")
        return self


def _store(folder: int, name: str, s3: ObjectStore, destination: S3Prefix) -> str | None:
    try:
        before = os.stat(name, dir_fd=folder, follow_symlinks=False)
        day = datetime.fromtimestamp(before.st_mtime_ns // 1_000_000_000, timezone.utc).date()
        _, reason = trace_store.upload_trace(folder, name, s3, destination, day.isoformat())
        if reason:
            return reason
        # A producer may have reused the name while S3 was answering.
        after = os.stat(name, dir_fd=folder, follow_symlinks=False)
        if not os.path.samestat(before, after) or before.st_ctime_ns != after.st_ctime_ns:
            return "trace_changed"
        os.unlink(name, dir_fd=folder)
    except OSError as exc:
        return type(exc).__name__
    return None


def _collect(program: Program, destination: S3Prefix, s3: ObjectStore) -> tuple[str, bool]:
    stored = remaining = 0
    first = None
    try:
        folder = agent_folder.open_folder(program.folder)
        try:
            fcntl.flock(folder, fcntl.LOCK_EX)
            for name in sorted(os.listdir(folder)):
                if fnmatchcase(name, "trace-*.jsonl.gz"):
                    reason = _store(folder, name, s3, destination)
                    if reason:
                        first = first or reason
                        remaining += 1
                    else:
                        stored += 1
        finally:
            os.close(folder)
    except OSError as exc:
        return f"{stored} stored, remaining unknown ({type(exc).__name__})", True
    detail = f"{stored} stored, {remaining} remaining"
    return (f"{detail} ({first})" if first else detail), bool(remaining)


def run(settings: Settings, s3: ObjectStore) -> tuple[str, list[dict[str, object]]]:
    summaries: list[str] = []
    findings: list[dict[str, object]] = []
    for program in settings.programs:
        destination = S3Prefix(bucket=settings.bucket, key_prefix=program.key_prefix)
        detail, attention = _collect(program, destination, s3)
        summaries.append(f"{program.name}: {detail}")
        if attention:
            findings.append({"key": program.name, "detail": detail})
    return "; ".join(summaries), findings


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    _ = parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    error = None
    findings: list[dict[str, object]] = []
    try:
        import boto3  # pyright: ignore[reportMissingTypeStubs]

        settings = Settings.model_validate(host_cli.section(cast(Path, args.config), CHECK_ID))
        s3 = cast("ObjectStore", boto3.client("s3"))  # pyright: ignore[reportUnknownMemberType]
        summary, findings = run(settings, s3)
    except Exception as exc:  # noqa: BLE001 - report the failure without the config or provider's text
        error = summary = f"trace collection failed: {failure(exc)}"
    published = check_record.report(CHECK_ID, "Trace folders", error, summary, 60, findings=findings)
    logger.info("%s (published: %s)", summary, published)
    return 0 if error is None and published else 2


if __name__ == "__main__":
    start_logging("krepis.trace_folders")
    raise SystemExit(main())
