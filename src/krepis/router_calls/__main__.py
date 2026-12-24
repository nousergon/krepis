"""Copy the router's calls into our table. Install the agent-slot-host extra.

Each run publishes a check record with its cadence, so a failed or stopped timer turns red.
Exit status: 0 when our table holds every call that the router does, else 2.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Generator
from contextlib import AbstractContextManager, closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, cast

from pydantic import ValidationError

from krepis.agent_slot.metrics import connect_store
from krepis.check_record import report
from krepis.safe_arguments import ArgumentParser
from krepis.safe_errors import failure, invalid_fields, start_logging

from .settings import Settings
from .sync import Connection, Result, Unmeasured, logger, sync

CHECK_ID = "router_calls"
CADENCE_MINUTES = 60
#: The closed UTC days whose counts the record names.
DAYS = 3


class _Store(Connection, Protocol):
    autocommit: bool

    def close(self) -> None: ...


@contextmanager
def connected(parameter: str, region: str) -> Generator[Connection]:
    with closing(cast(_Store, connect_store(parameter, region=region, application_name="krepis_router_calls"))) as store:
        store.autocommit = True
        yield store


def router_database(settings: Settings) -> AbstractContextManager[Connection]:
    return connected(settings.source_dsn_parameter, settings.region)


def verdict(result: Result, now: datetime) -> tuple[str | None, str]:
    """The error, if any, and the summary."""
    closed = [day for day in sorted(result.router) if day < now.date()][-DAYS:]
    days = ", ".join(f"{day} {result.router[day]} and {result.router[day] - result.missing[day]}" for day in closed)
    summary = f"sent {result.sent}; calls of the last closed days, the router's and ours: {days or 'none'}"
    if not result.missing:
        return None, summary
    first = min(result.missing)
    error = f"{result.missing.total()} call(s) missing from our table, the first of {first}; {summary}"
    return error, error


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _ = parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    now = datetime.now(UTC)
    run_id = f"{now:%Y%m%dT%H%M%SZ}"
    try:
        settings = Settings.load(cast(Path, args.config))
        with router_database(settings) as router, connected(settings.dsn_parameter, settings.region) as ours:
            error, summary = verdict(sync(router, ours, settings.table, run_id), now)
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
