"""Publish a configured Agens heartbeat and queue its daily database record.

Each run also probes the live container's network isolation (`network.probe`): a missing guard
table or a reached host or metadata address fails the record, so it pages. An agent that was never
installed here (`live.never_installed`) has no container to probe and no heartbeat to expect: its
record reads `not_installed`, which needs attention but does not page."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import Protocol, cast

from krepis.safe_arguments import ArgumentParser

from . import job, lead_rows, lead_run, live, metrics, network, post_rows, slot
from .settings import HealthPublishSettings as HealthPublishSettings
from .settings import Settings


class BuildEnvelope(Protocol):
    def __call__(self, *, check_id: str, label: str, status: str, summary: str,
                 cadence_minutes: int, findings: list[dict[str, str]],
                 now: datetime, grace_minutes: int | None = None) -> dict[str, object]: ...


def load_builder() -> BuildEnvelope:
    """`nousergon_lib.fleet_check_result.build`, from the agent-slot-host extra."""
    return cast(BuildEnvelope, import_module("nousergon_lib.fleet_check_result").build)


def publish_envelope(s3: slot.ObjectStore, settings: Settings, check_id: str, envelope: dict[str, object]) -> None:
    """Write a check's `latest.json`, the record the console and the freshness monitor read."""
    s3.put_object(Bucket=settings.bucket, Key=settings.check_path(f"{check_id}/latest.json"),
                  Body=json.dumps(envelope, sort_keys=True).encode(), ContentType="application/json")


#: The fields of a failed run's structured line that its error envelope shows: fixed codes and numbers, never text.
FAILURE_FIELDS = ("reason", "step", "exit_code", "error_type", "timed_out", "invocation_id", lead_run.TRACE_UPLOAD_ERROR,
                  lead_rows.STORE_ERROR)
#: An Agens code: anything else in its fields is left out, so the envelope never carries free text.
CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")


def publish_failure(s3: slot.ObjectStore, settings: Settings, build: BuildEnvelope, *, check_id: str, label: str,
                    cadence_minutes: int, line: dict[str, object], now: datetime) -> bool:
    """Publish a failed run's own error envelope, with the reason its structured line gives, so the cause is read off
    the box and not only in its journal. Skipped when the run already published its verdict (`verdict_published`). Whether it
    was written; a failed write leaves the stop hook's generic failure envelope as the backstop."""
    if line.get("outcome") != "error" or line.get("verdict_published") is True:
        return False
    findings = [{"key": key, "detail": str(line[key])} for key in FAILURE_FIELDS if line.get(key) is not None]
    agens = line.get("agens")
    if isinstance(agens, dict):
        reported = cast(dict[str, object], agens)
        findings += [{"key": f"agens_{key}", "detail": str(reported[key])} for key in ("event", "error", "reason")
                     if isinstance(reported.get(key), str) and CODE.fullmatch(str(reported[key]))]
        # The cause Agens gives an unnamed error (`unexpected_error`): its system code and error class, kept in the
        # same fixed shape as a warning's (`job.CAUSE`), so the record says EACCES or ENOENT without the journal.
        findings += [{"key": f"agens_{key}", "detail": str(reported[key])} for key in ("code", "name")
                     if job.CAUSE[key](reported.get(key))]
    warnings = line.get("agens_warnings")
    if isinstance(warnings, list):
        # One finding per distinct warning (at most job.MAX_WARNINGS), repeats counted, so no cut drops a cause.
        events = Counter(_warning(cast(dict[str, object], w)) for w in cast(list[object], warnings)
                         if isinstance(w, dict) and CODE.fullmatch(str(cast(dict[str, object], w).get("event"))))
        findings += [{"key": "agens_warning", "detail": e + (f" x{n}" if n > 1 else "")} for e, n in events.items()]
    try:
        envelope = build(check_id=check_id, label=label, status="error",
                         summary=f"{label}: failed ({line.get('reason')})"[:300], cadence_minutes=cadence_minutes,
                         findings=findings, now=now)
        publish_envelope(s3, settings, check_id, envelope)
    except Exception:  # noqa: BLE001 - the stop hook's failure envelope still stands
        return False
    return True


def _warning(warning: dict[str, object]) -> str:
    """A warning's event with the cause `job.agens_warnings` kept for it, each a fixed token
    (`bash_sandbox_unavailable(code=EACCES exit=1)`), so the published record says why without the journal."""
    cause = [f"{key}={value}" for key in ("code", "name") if isinstance(value := warning.get(key), str)]
    cause += [f"exit={warning['exit']}"] if type(warning.get("exit")) is int else []
    return f"{warning['event']}({' '.join(cause)})" if cause else str(warning["event"])


def tool_failures(heartbeat: dict[str, object]) -> tuple[int, str] | None:
    """The heartbeat's count of tool calls that could not run in its window, and the last fixed reason."""
    tools = heartbeat.get("tools")
    if not isinstance(tools, dict):
        return None
    entry = cast(dict[str, object], tools)
    failed, last = entry.get("failed"), entry.get("last")
    if type(failed) is not int or failed < 0:
        return None
    return failed, last if isinstance(last, str) and last.isidentifier() else "other"


#: A model name as a configuration may hold it. Any other entry is left out, so no free text reaches the record.
MODEL = re.compile(r"[A-Za-z0-9._:/-]{1,128}")


def broken_models(heartbeat: dict[str, object]) -> list[str]:
    """The models whose last call failed for their sign-in or setup. Agens answered with its next model meanwhile.
    None where the heartbeat has no such list, as from an Agens that does not write one yet."""
    names = heartbeat.get("models_setup_failed")
    return [n for n in cast(list[object], names) if isinstance(n, str) and MODEL.fullmatch(n)] if isinstance(names, list) else []


SLACK_SCOPE = re.compile(r"[a-z][a-z0-9_]*(?:[.:][a-z0-9_]+)*")


def slack_reason(scopes: list[str]) -> str:
    return f"Slack app lacks: {', '.join(scopes)}. Add them under OAuth & Permissions and reinstall the app"


#: The UTC ISO times that the record accepts. Any other text is refused, so no free text reaches the record.
UTC_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,9})?(?:Z|\+00:00)")


def _is_utc_time(value: object) -> bool:
    if not isinstance(value, str) or not UTC_TIME.fullmatch(value):
        return False
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def github_limit(heartbeat: dict[str, object]) -> dict[str, object] | None:
    """The GitHub App's hourly request limit as Agens last read it. None unless all four values are well formed,
    so a partial reading is never published as a limit."""
    reading = heartbeat.get("github_limit")
    if not isinstance(reading, dict):
        return None
    entry = cast(dict[str, object], reading)
    counts = {key: entry.get(key) for key in ("limit", "remaining")}
    times = {key: entry.get(key) for key in ("resets", "read_at")}
    if not all(type(n) is int and n >= 0 for n in counts.values()) or not all(map(_is_utc_time, times.values())):
        return None
    return {**counts, **times}


def _stale_detail(age: float | None, started: object, now: float) -> str:
    """Why a beat is stale: a restart that has not beaten yet, or a process up but not beating."""
    if (age is None or isinstance(started, bool) or not isinstance(started, (int, float))
            or not math.isfinite(started) or not started <= now):
        return ""
    uptime = int(now - started)
    if uptime < age:
        return f": no beat for {int(age)} s; restarted {uptime} s ago"
    return f": no beat for {int(age)} s; process up {uptime} s, so it stopped beating"


def health_record(path: Path, clock: Callable[[], datetime], freshness: int, stale_after: int,
                  details_key: str, *, isolation: network.Isolation,
                  tool_failure_limit: int | None = None) -> dict[str, object]:
    heartbeat = live.object_file(path)
    # The clock is read after the heartbeat, so a beat written while the record was being built
    # (the network probe takes seconds) is never newer than `now`. A beat from the future then
    # means the clocks disagree, which is reported as that, not as a stale beat.
    now = clock()
    reasons: list[str] = [*isolation.failed, *isolation.degraded]
    tools = tool_failures(heartbeat)
    # Past the limit the agent cannot do its work even while it answers: red, like a down agent.
    tools_failing = tools is not None and tool_failure_limit is not None and tools[0] >= tool_failure_limit
    broken = broken_models(heartbeat)
    scopes = heartbeat.get("slack_scopes_missing")
    if scopes is not None and (not isinstance(scopes, list) or not all(
            isinstance(s, str) and SLACK_SCOPE.fullmatch(s) for s in cast(list[object], scopes))):
        raise ValueError("invalid slack_scopes_missing")
    updated = heartbeat.get("updated")
    timestamp = now.timestamp()
    # Down: no proof of life for longer than the published record's own stale limit. It pages.
    down = True
    if not heartbeat:
        state = "unobserved"
        reasons.append("Agens heartbeat missing or unreadable")
    else:
        age = (timestamp - updated if not isinstance(updated, bool) and isinstance(updated, (int, float))
               else None)
        if age is not None and age < 0:
            reasons.append(f"Agens heartbeat clock wrong: beat {-age:.1f} s in the future")
        elif age is None or age > freshness:
            reasons.append("Agens heartbeat stale" + _stale_detail(age, heartbeat.get("started"), timestamp))
        down = age is None or not 0 <= age <= stale_after
        if heartbeat.get("connected") is not True:
            reasons.append("agent disconnected")
        if heartbeat.get("inference_available") is not True:
            reasons.append("inference unavailable")
        if heartbeat.get("recovery_fenced") is True:
            reasons.append("recovery fenced")
        if tools_failing and tools is not None:
            reasons.append(f"{tools[0]} tool calls could not run in the last hour (last: {tools[1]})")
        if broken:
            shown = broken[:5]
            hidden = len(broken) - len(shown)
            reasons.append(f"model setup broken: {', '.join(shown)}" + (f" and {hidden} more" if hidden else ""))
        if scopes:
            reasons.append(slack_reason(cast(list[str], scopes)))
        state = "degraded" if reasons else "healthy"

    details = {key: heartbeat[key] for key in ("connected", "inference_available")
               if isinstance(heartbeat.get(key), bool)}
    if not isinstance(updated, bool) and isinstance(updated, (int, float)) and float("-inf") < updated < float("inf"):
        details["updated"] = updated
    started = heartbeat.get("started")
    if not isinstance(started, bool) and isinstance(started, (int, float)) and math.isfinite(started):
        details["started"] = started
    jobs = heartbeat.get("jobs")
    if isinstance(jobs, dict):
        counters = cast(dict[str, object], jobs)
        details["jobs"] = {key: counters[key] for key in ("delivered", "failed")
                           if type(counters.get(key)) is int}
    if tools is not None:
        details["tool_failures"] = tools[0]
    details["models_setup_failed"] = broken
    details["slack_scopes_missing"] = scopes
    details["github_limit"] = github_limit(heartbeat)
    return {
        "schema_version": 1,
        "observed_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stale_after_s": stale_after,
        "state": state,
        "state_reason": "; ".join(reasons),
        "down": down,
        # The guard is gone, or the container reached what it denies: fails the unit, so it pages.
        "breached": bool(isolation.failed),
        "tools_failing": tools_failing,
        # A person must sign in again or repair the setup: no later call does it.
        "setup_failing": bool(broken),
        details_key: {**details, "network": isolation.details, "status": state, "reasons": reasons},
    }


def not_installed_record(now: datetime, stale_after: int, details_key: str) -> dict[str, object]:
    """The record of an agent that was never installed: unknown, so never healthy, but nothing is down."""
    reason = "never installed here: no release has been promoted"
    return {
        "schema_version": 1,
        "observed_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stale_after_s": stale_after,
        "state": "not_installed",
        "state_reason": reason,
        "down": False,
        "breached": False,
        details_key: {"status": "not_installed", "reasons": [reason]},
    }


def failing(record: dict[str, object]) -> bool:
    """Down, breached, unable to run its tools, or with a model whose setup is broken: red, and the unit fails so that it pages."""
    return bool(record["down"] or record["breached"] or record.get("tools_failing") or record.get("setup_failing"))


def publish(record: dict[str, object], *, now: datetime, settings: Settings,
            health: HealthPublishSettings, s3: slot.ObjectStore, build: BuildEnvelope,
            write_window: Callable[[datetime], datetime | None],
            write_health: Callable[[dict[str, object]], str | None]) -> None:
    state = str(record["state"])
    reason = str(record["state_reason"])
    healthy = state == "healthy"
    status = "ok" if healthy else "error" if failing(record) else "attention"
    findings = [{"key": "state", "detail": state}]
    details = cast(dict[str, object], record.get(health.details_key, {}))
    if scopes := details.get("slack_scopes_missing"):
        findings.append({"key": "slack_scopes", "detail": slack_reason(cast(list[str], scopes))})
    if unkept := details.get("posts_unkept"):
        findings.append({"key": "posts_unkept", "detail": str(unkept)})
    summary = f"{health.label} is healthy" if healthy else reason
    s3.put_object(Bucket=settings.bucket, Key=settings.check_path(health.record_key),
                  Body=(json.dumps(record, sort_keys=True) + "\n").encode(), ContentType="application/json")

    # Replace the pending sample for this UTC day and retain unflushed prior days.
    outbox = Path(health.metrics_outbox)
    error = metrics.queue_metrics({**record, "run_id": f"{health.check_id}:{now.date().isoformat()}"}, outbox)
    if error:
        raise RuntimeError(error)
    unstored: Exception | None = None
    try:
        metrics.flush_metrics(outbox, window_at=write_window, store_row=write_health)
    except Exception as failed:  # noqa: BLE001 - fails the unit below, once the check says why
        unstored, status, summary = failed, "error", f"{health.label}: the daily rows could not be stored"
        findings.append({"key": "daily_rows", "detail": "unwritten"})

    publish_envelope(s3, settings, health.check_id, build(
        check_id=health.check_id, label=health.label, status=status, summary=summary,
        cadence_minutes=health.cadence_minutes, findings=findings, now=now))
    if unstored:
        raise unstored
    print(json.dumps({"event": "agens_health", "state": state, "status": status, "reason": reason,
                      "observed_at": record["observed_at"], "published": True}))


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--agent", required=True)
    args = parser.parse_args(argv)
    settings, agents = Settings.load(args.config)
    deployment = agents.get(args.agent)
    if deployment is None or deployment.health_publish is None:
        parser.refuse("agent health publication settings are required")
    health = deployment.health_publish
    if not deployment.health_path:
        parser.refuse("heartbeat path is required")
    connect = partial(metrics.connect_store, settings.metrics_dsn_parameter, region=settings.region)
    if live.never_installed(Path(deployment.root), deployment):
        record = not_installed_record(datetime.now(timezone.utc), health.stale_after_s, health.details_key)
    else:
        isolation = network.probe(slot.run_command, podman=settings.podman, container=deployment.container_name,
                                  config=deployment.config_target)
        record = health_record(Path(deployment.health_path), partial(datetime.now, timezone.utc),
                               deployment.health_fresh_seconds, health.stale_after_s, health.details_key,
                               isolation=isolation, tool_failure_limit=health.tool_failure_limit)
        # Once an hour, when the database is awake for the other rows. The record names why, and its state stays.
        if metrics.metrics_write_window(datetime.now(timezone.utc)):
            cast(dict[str, object], record[health.details_key])["posts_unkept"] = post_rows.keep(
                args.agent, slot.run_command, podman=settings.podman, container=deployment.container_name,
                config=deployment.config_target, connect=connect)
    now = datetime.now(timezone.utc)
    publish(record, now=now, settings=settings, health=health, s3=slot.s3_client(settings.region),
            build=load_builder(), write_window=metrics.metrics_write_window,
            write_health=partial(metrics.write_health_record, connect=connect, health=health))
    # A failing agent fails the unit after publishing, so its ExecStopPost (failure_page) pages.
    return 1 if failing(record) else 0


if __name__ == "__main__":
    raise SystemExit(main())
