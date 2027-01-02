"""Compare each program's calls of a UTC day with the trace files that are stored for them. Install the agent-slot-host extra.

Each run computes the last closed day and the two before it, so a call that was copied late is compared too.
With --day it computes one earlier day again and leaves the check's record alone.
Exit status: 0 when every day could be compared and the record was written, whatever it found, else 2.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator, Mapping
from datetime import UTC, date, datetime, time, timedelta
from importlib import import_module
from pathlib import Path
from typing import BinaryIO, NamedTuple, Protocol, cast

from pydantic import ValidationError

from krepis.agent_slot.metrics import connect_store
from krepis.check_record import report
from krepis.safe_arguments import ArgumentParser
from krepis.safe_errors import failure, invalid_fields, start_logging
from krepis.strict_config import json_document

from .__main__ import CHECK_ID as COPY_CHECK_ID
from .__main__ import connected
from .settings import COPY_LIMIT_S, Settings, Traces
from .sync import Cursor, Unmeasured, logger

CHECK_ID = "router_traces"
CADENCE_MINUTES = 1440
APPLICATION = "krepis_router_traces"
DAYS = 3
ENDING = ".jsonl.gz"


class _Pages(Protocol):
    def paginate(self, *, Bucket: str, Prefix: str) -> Iterable[Mapping[str, object]]: ...  # noqa: N803 - boto3's names


class _Store(Protocol):
    def get_object(self, *, Bucket: str, Key: str) -> Mapping[str, object]: ...  # noqa: N803 - boto3's names

    def get_paginator(self, name: str) -> _Pages: ...


class Day(NamedTuple):
    """One app's row, in the order of trace_day.sql."""

    app: str
    calls: int
    calls_without_trace: int
    traces: int
    traces_missing: int
    traces_early: int
    bytes_stored: int


def _sql(name: str, **names: str) -> str:
    return Path(__file__).with_name(name).read_text(encoding="utf-8").format(**names)


def copied_until(s3: _Store) -> datetime:
    """The start of the last good copy, at the latest: its record tells when it ended."""
    library = import_module("nousergon_lib.fleet_check_result")
    key = cast(str, library.key_for(COPY_CHECK_ID))
    body = cast(BinaryIO, s3.get_object(Bucket=cast(str, library.RESEARCH_BUCKET), Key=key)["Body"]).read()
    record = json_document(body.decode())
    if not isinstance(record, dict) or cast("dict[str, object]", record).get("status") != "ok":
        raise Unmeasured("the last copy of the calls failed; nothing was compared")
    return datetime.fromisoformat(cast(str, record["ran_at"])) - timedelta(seconds=COPY_LIMIT_S)


def files(s3: _Store, traces: Traces, day: date) -> Iterator[dict[str, object]]:
    """A run that crosses midnight is stored under the day on which it ended, and a day's first call can belong to an older run."""
    pages = s3.get_paginator("list_objects_v2")
    for app, prefixes in traces.apps.items():
        for prefix in prefixes:
            for near in (day - timedelta(days=1), day, day + timedelta(days=1)):
                folder = f"{prefix}/date={near}/"
                for page in pages.paginate(Bucket=traces.bucket, Prefix=folder):
                    for item in cast("list[dict[str, object]]", page.get("Contents", [])):
                        name = cast(str, item["Key"]).removeprefix(folder)
                        if name.endswith(ENDING):
                            yield {"app": app, "trace_id": name.removesuffix(ENDING), "bytes": item["Size"],
                                   "stored_at": cast(datetime, item["LastModified"]).isoformat()}


def compare(cursor: Cursor, settings: Settings, traces: Traces, s3: _Store, day: date) -> list[Day]:
    """Replace the day's rows, and return them."""
    cursor.execute(_sql("trace_day.sql", table=settings.table), {"day": day, "files": json.dumps([*files(s3, traces, day)])})
    found = [Day(*cast("tuple[str, int, int, int, int, int, int]", tuple(row))) for row in cursor.fetchall()]
    if not found:
        raise Unmeasured(f"{day} has no call; nothing was compared")
    kept = [row for row in found if row.app not in traces.ignored]
    rows = json.dumps([{"day": day.isoformat(), **row._asdict()} for row in kept])
    columns = ", ".join(("day", *Day._fields))
    # Both statements are one transaction, so a reader never sees the day without its rows.
    cursor.execute(f"DELETE FROM {settings.trace_days} WHERE day = %(day)s; INSERT INTO {settings.trace_days} ({columns}) "
                   f"SELECT {columns} FROM json_populate_recordset(NULL::{settings.trace_days}, %(rows)s)",
                   {"day": day, "rows": rows})
    return kept


def told(day: date, row: Day) -> str:
    early = f", {row.traces_early} with a file from before its last call" if row.traces_early else ""
    return (f"{day}: {row.calls_without_trace} of {row.calls} calls without a trace id, "
            f"{row.traces_missing} of {row.traces} traces without a file{early}")


def run(settings: Settings, days: list[date]) -> tuple[str | None, str, list[dict[str, object]]]:
    """The error, if any, the summary, and a finding for each app and day that lacks a trace."""
    if (traces := settings.traces) is None:
        raise Unmeasured("the config has no router_calls.traces")
    import boto3  # pyright: ignore[reportMissingTypeStubs]

    s3 = cast(_Store, boto3.client("s3", region_name=settings.region))  # pyright: ignore[reportUnknownMemberType]
    until = copied_until(s3)
    findings, unknown, calls = list[dict[str, object]](), list[str](), 0
    lacking, unrecorded = dict[str, None](), dict[str, str]()
    with connected(connect_store(settings.dsn_parameter, region=settings.region, application_name=APPLICATION,
                                 scripts=True)) as ours:
        cursor = ours.cursor()
        cursor.execute(_sql("traces.sql", days=settings.trace_days, console_schema=traces.console_schema))
        # Until the connection closes, no other run reads or replaces a day: an older reading would overwrite a newer one.
        cursor.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (settings.trace_days,))
        for day in days:
            if until < datetime.combine(day + timedelta(days=1), time(), UTC):
                unknown.append(f"{day} is not wholly copied yet")
                continue
            try:
                rows = compare(cursor, settings, traces, s3, day)
            except Unmeasured as exc:  # the other days can still be compared
                unknown.append(str(exc))
                continue
            calls += sum(row.calls for row in rows)
            for row in rows:
                if row.app in traces.untraced:
                    unrecorded[row.app] = traces.untraced[row.app]
                elif (row.calls_without_trace or row.traces_missing or row.traces_early):
                    findings.append({"key": row.app, "detail": told(day, row)})
                    lacking[row.app] = None
    summary = f"{calls} call(s) from {min(days)} to {max(days)}: " + (
        f"traces are missing for {', '.join(lacking)}" if lacking else "each has its trace")
    if unrecorded:
        summary += "; no recorder yet: " + ", ".join(f"{app} ({issue})" for app, issue in unrecorded.items())
    error = "; ".join(unknown) or None
    return error, f"{error}; {summary}" if error else summary, findings


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _ = parser.add_argument("--config", type=Path, required=True)
    _ = parser.add_argument("--day", type=date.fromisoformat, help="compute only this UTC day again")
    args = parser.parse_args(argv)
    now, again = datetime.now(UTC), cast("date | None", args.day)
    days = [again] if again else [now.date() - timedelta(days=back) for back in range(DAYS, 0, -1)]
    findings = list[dict[str, object]]()
    try:
        error, summary, findings = run(Settings.load(cast(Path, args.config)), days)
    except Unmeasured as exc:
        error = summary = str(exc)
    except ValidationError as exc:
        error = summary = f"config refused: {invalid_fields(exc, Settings)}"
    except Exception as exc:  # noqa: BLE001 - every failure is reported on the check and in the exit status
        error = summary = f"comparison failed: {failure(exc)}"
    published = None if again else report(CHECK_ID, "Router calls: each has its trace", error, summary, CADENCE_MINUTES,
                                          findings=findings)
    logger.info(json.dumps({"step": "traces", "run_id": f"{now:%Y%m%dT%H%M%SZ}", "summary": summary, "published": published,
                            "outcome": "error" if error else "attention" if findings else "ok"}))
    return 2 if error or published is False else 0


if __name__ == "__main__":
    start_logging("krepis.router_calls")
    raise SystemExit(main())
