"""Publish a configured Agens heartbeat using the fleet envelope from router-tools.

The slot metrics integration supplies `metrics_write_window` and
`write_health_record`. The row writer returns None after persisting the sample,
or an error string to retain it in the outbox for retry.
"""
from __future__ import annotations

import argparse
import json
import runpy
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from typing import Protocol, cast

from pydantic import TypeAdapter

from . import live, metrics, slot
from .context import mapping
from .settings import Settings, load_integration


@dataclass(frozen=True)
class HealthPublishSettings:
    check_id: str
    label: str
    cadence_minutes: int
    stale_after_s: int
    record_key: str
    details_key: str
    metrics_outbox: str


class BuildEnvelope(Protocol):
    def __call__(self, *, check_id: str, label: str, status: str, summary: str,
                 cadence_minutes: int, findings: list[dict[str, str]],
                 now: datetime) -> dict[str, object]: ...


def health_record(path: Path, now: datetime, freshness: int, stale_after: int,
                  details_key: str) -> dict[str, object]:
    heartbeat = live.object_file(path)
    reasons: list[str] = []
    updated = heartbeat.get("updated")
    timestamp = now.timestamp()
    if not heartbeat:
        state = "unobserved"
        reasons.append("Agens heartbeat missing or unreadable")
    else:
        if (isinstance(updated, bool) or not isinstance(updated, (int, float))
                or not timestamp - freshness <= updated <= timestamp):
            reasons.append("Agens heartbeat stale")
        if heartbeat.get("connected") is not True:
            reasons.append("agent disconnected")
        if heartbeat.get("inference_available") is not True:
            reasons.append("inference unavailable")
        if heartbeat.get("recovery_fenced") is True:
            reasons.append("recovery fenced")
        state = "degraded" if reasons else "healthy"

    details = {key: heartbeat[key] for key in ("connected", "inference_available")
               if isinstance(heartbeat.get(key), bool)}
    if not isinstance(updated, bool) and isinstance(updated, (int, float)) and float("-inf") < updated < float("inf"):
        details["updated"] = updated
    jobs = heartbeat.get("jobs")
    if isinstance(jobs, dict):
        counters = cast(dict[str, object], jobs)
        details["jobs"] = {key: counters[key] for key in ("delivered", "failed")
                           if type(counters.get(key)) is int}
    return {
        "schema_version": 1,
        "observed_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stale_after_s": stale_after,
        "state": state,
        "state_reason": "; ".join(reasons),
        details_key: {**details, "status": state, "reasons": reasons},
    }


def publish(record: dict[str, object], *, now: datetime, settings: Settings,
            health: HealthPublishSettings, s3: slot.ObjectStore, build: BuildEnvelope,
            write_window: Callable[[datetime], datetime | None],
            write_health: Callable[[dict[str, object]], str | None]) -> None:
    state = str(record["state"])
    reason = str(record["state_reason"])
    healthy = state == "healthy"
    envelope = build(check_id=health.check_id, label=health.label, status="ok" if healthy else "attention",
                     summary=f"{health.label} is healthy" if healthy else reason,
                     cadence_minutes=health.cadence_minutes, findings=[{"key": "state", "detail": state}],
                     now=now)
    s3.put_object(Bucket=settings.bucket, Key=settings.check_path(health.record_key),
                  Body=(json.dumps(record, sort_keys=True) + "\n").encode(), ContentType="application/json")

    # Replace the pending sample for this UTC day and retain unflushed prior days.
    outbox = Path(health.metrics_outbox)
    error = metrics.queue_metrics({**record, "run_id": f"{health.check_id}:{now.date().isoformat()}"}, outbox)
    if error:
        raise RuntimeError(error)
    metrics.flush_metrics(outbox, window_at=write_window, store_row=write_health)

    s3.put_object(Bucket=settings.bucket, Key=settings.check_path(f"{health.check_id}/latest.json"),
                  Body=json.dumps(envelope, sort_keys=True).encode(), ContentType="application/json")
    print(json.dumps({"event": "agens_health", "state": state, "reason": reason,
                      "observed_at": record["observed_at"], "published": True}))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--agent", required=True)
    parser.add_argument("--emit-stop-post", type=Path, metavar="WRITER")
    args = parser.parse_args(argv)
    settings, agents = Settings.load(args.config)
    raw = mapping(agents[args.agent], "live agent")
    deployment = TypeAdapter(live.LiveSettings).validate_python(raw)
    if "health_publish" not in raw:
        parser.error("agent health publication settings are required")
    health = TypeAdapter(HealthPublishSettings).validate_python(raw["health_publish"])
    if args.emit_stop_post:
        writer = cast(Callable[[list[str]], int], runpy.run_path(str(args.emit_stop_post))["main"])
        return writer([health.check_id, str(health.cadence_minutes), health.label])

    if not deployment.health_path or not settings.metrics_module:
        parser.error("heartbeat path and metrics integration are required")
    integration = load_integration("agent_slot_metrics", settings.metrics_module)
    envelope = import_module("nousergon_lib.fleet_check_result")
    now = datetime.now(timezone.utc)
    record = health_record(Path(deployment.health_path), now, deployment.health_fresh_seconds,
                           health.stale_after_s, health.details_key)
    publish(record, now=now, settings=settings, health=health, s3=slot.s3_client(settings.region),
            build=envelope.build, write_window=integration.metrics_write_window,
            write_health=integration.write_health_record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
