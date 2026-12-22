"""Record daily LLM usage or the provider's billed month. Install the agent-slot-host extra.

Each run publishes a check record with its cadence, so a failed or stopped timer turns red.
Exit status: 0 measured, 2 when any input was missing, empty or unreadable.
"""
from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable
from contextlib import ExitStack, closing
from datetime import date, datetime, timezone
from importlib import import_module
from pathlib import Path
from typing import Protocol, cast

from krepis.agent_slot.metrics import connect_store
from krepis.agent_slot.secret_files import ssm_secret

from . import daily, provider_spend
from .settings import S3Object, Settings


class _S3(Protocol):
    def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str) -> object: ...


def publisher(target: S3Object, region: str) -> Callable[[bytes], None]:
    client = cast(Callable[..., _S3], import_module("boto3").client)("s3", region_name=region)

    def publish(body: bytes) -> None:
        _ = client.put_object(Bucket=target.bucket, Key=target.key, Body=body, ContentType="application/json")

    return publish


def report(check_id: str, label: str, error: str | None, summary: str, cadence_minutes: int) -> bool:
    try:
        emit = cast(Callable[..., object], import_module("nousergon_lib.fleet_check_result").emit_result)
        return emit(check_id=check_id, label=label, status="error" if error else "ok", summary=summary,
                    cadence_minutes=cadence_minutes) is not None
    except Exception:  # noqa: BLE001 - the caller reports the loss
        return False


class ExceptionTypes(logging.Handler):
    """Replaces the text of every library's log: a message or traceback can quote a secret or a resource name."""

    def emit(self, record: logging.LogRecord) -> None:
        if record.exc_info and record.exc_info[0]:
            print(f"{record.name} failed: {record.exc_info[0].__name__}", file=sys.stderr)


def failure(exc: BaseException) -> str:
    """Class names and SQLSTATE only: driver and HTTP errors can quote a DSN or an Authorization header."""
    if isinstance(exc, daily.Unmeasured):
        return str(exc)
    names = [type(e).__name__ for e in (exc, exc.__cause__) if e is not None]
    state: object = getattr(exc, "pgcode", None)
    return "failed: " + " from ".join(names) + (f", SQLSTATE {state}" if state else "")


def measure(command: str, settings: Settings, held: ExitStack[bool | None], since: date | None) -> str:
    """Run the command. `held` keeps the table's lock until the check record is out."""
    now = datetime.now(timezone.utc)
    if command == "daily":
        assert settings.daily is not None
        connection = cast(daily.Connection, held.enter_context(
            closing(connect_store(settings.daily.dsn_parameter, region=settings.region))))
        daily.lock(connection, settings.daily)
        return daily.run(connection, settings.daily, publisher(settings.daily.export, settings.region),
                         now=now, since=since)
    assert settings.provider_spend is not None
    return provider_spend.run(ssm_secret(settings.provider_spend.key_parameter, region=settings.region),
                              publisher(settings.provider_spend.reading, settings.region), now=now)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _ = parser.add_argument("command", choices=("daily", "provider-spend", "check-config"))
    _ = parser.add_argument("--config", type=Path, required=True)
    _ = parser.add_argument("--since", type=date.fromisoformat, help="daily: recompute every closed day from this one")
    args = parser.parse_args(argv)
    command = cast(str, args.command)
    if command != "daily" and args.since is not None:
        parser.error("--since applies to daily only")
    try:
        settings = Settings.load(cast(Path, args.config))
    except Exception:  # noqa: BLE001 - YAML and validation errors quote the config
        print("the config is unreadable or invalid", file=sys.stderr)
        return 2
    if command == "check-config":
        return 0
    section = settings.daily if command == "daily" else settings.provider_spend
    if section is None:
        print("the config has no section for this command", file=sys.stderr)
        return 2

    error: str | None = None
    with ExitStack() as held:
        try:
            summary = measure(command, settings, held, cast("date | None", args.since))
        except daily.Busy as exc:
            print(exc, file=sys.stderr)
            return 2
        except Exception as exc:  # noqa: BLE001 - every failure is reported on the check and in the exit status
            summary = error = failure(exc)
        published = report(section.check_id, f"LLM usage: {command}", error, summary, section.cadence_minutes)
    print(summary if published else f"{summary}; check record not published", file=sys.stderr if error else sys.stdout)
    return 0 if error is None and published else 2


if __name__ == "__main__":
    logging.basicConfig(handlers=[ExceptionTypes()], force=True)
    raise SystemExit(main())
