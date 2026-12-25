"""Copy the router's calls into our table. Install the agent-slot-host extra.

With clear_after_days it then deletes older calls from the router's table, if ours holds them.
Each run publishes a check record with its cadence, so a failed or stopped timer turns red.
Exit status: 0 when our table holds every call that the router does and no deletion failed, else 2.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Generator
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol, cast

from pydantic import ValidationError

from krepis.agent_slot.metrics import connect_dsn, connect_store
from krepis.check_record import report
from krepis.safe_arguments import ArgumentParser
from krepis.safe_errors import failure, invalid_fields, start_logging

from .settings import Settings
from .sync import Connection, Result, Unmeasured, clear, logger, sync

CHECK_ID = "router_calls"
CADENCE_MINUTES = 60
APPLICATION = "krepis_router_calls"
#: The closed UTC days whose counts the record names.
DAYS = 3


class _Store(Connection, Protocol):
    autocommit: bool

    def close(self) -> None: ...


@contextmanager
def connected(store: object) -> Generator[Connection]:
    with closing(cast(_Store, store)) as opened:
        opened.autocommit = True
        yield opened


def router_database(settings: Settings) -> object:
    if parameter := settings.source_dsn_parameter:
        return connect_store(parameter, region=settings.region, application_name=APPLICATION)
    return connect_dsn(cast(str, settings.source_dsn), application_name=APPLICATION)


def verdict(result: Result, now: datetime) -> tuple[str | None, str]:
    """The error, if any, and the summary."""
    closed = [day for day in sorted(result.router) if day < now.date()][-DAYS:]
    days = ", ".join(f"{day} {result.router[day]} and {result.router[day] - result.missing[day]}" for day in closed)
    summary = f"sent {result.sent}; calls of the last closed days, the router's and ours: {days or 'none'}"
    if result.oldest_missing is None:
        return None, summary
    hours = (now.replace(tzinfo=None) - result.oldest_missing) // timedelta(hours=1)
    error = f"{result.missing.total()} call(s) missing from our table, the oldest from {hours} hours ago; {summary}"
    return error, error


def run(settings: Settings, now: datetime, run_id: str) -> tuple[str | None, str]:
    """The error, if any, and the summary."""
    days = settings.clear_after_days
    limit = now.replace(tzinfo=None) - timedelta(days=days) if days else None
    with connected(router_database(settings)) as router:
        with connected(connect_store(settings.dsn_parameter, region=settings.region, application_name=APPLICATION)) as ours:
            result = sync(router, ours, settings.table, run_id, clear_before=limit)
        error, summary = verdict(result, now)
        try:
            clear(router, result.clearable, run_id)
        except Exception as exc:  # noqa: BLE001 - reported beside what the copy found
            error = summary = f"clearing the router's table failed: {failure(exc)}; {summary}"
    return error, summary


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _ = parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    now = datetime.now(UTC)
    run_id = f"{now:%Y%m%dT%H%M%SZ}"
    try:
        settings = Settings.load(cast(Path, args.config))
        error, summary = run(settings, now, run_id)
    except Unmeasured as exc:
        error = summary = str(exc)
    except ValidationError as exc:
        error = summary = f"config refused: {invalid_fields(exc, Settings)}"
    except Exception as exc:  # noqa: BLE001 - every failure is reported on the check and in the exit status
        error = summary = f"copy failed: {failure(exc)}"
    published = report(CHECK_ID, "Router calls: hourly copy", error, summary, CADENCE_MINUTES)
    logger.info(json.dumps({"step": "check", "run_id": run_id, "outcome": "error" if error else "ok",
                            "summary": summary, "published": published}))
    return 0 if error is None and published else 2


if __name__ == "__main__":
    start_logging("krepis.router_calls")
    raise SystemExit(main())
