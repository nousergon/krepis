"""The `ExecStopPost=` of the slot, health, state-backup, inputs, wiki and job units: page on a failed run, and
publish a failure envelope when the run left none of its own.

systemd sets `SERVICE_RESULT`, `EXIT_CODE` and `EXIT_STATUS` for `ExecStopPost=` (systemd.exec(5)).
A failed result pages with the operator's text from
`$UNIT_FAILURE_ALERT_REGISTRY/<check_id>.yaml` (`unit_failure_alert`), unless a job already published
its own fresh failure. The health unit still relies on this hook to page after its error envelope.
The hook writes a fallback envelope only when there is no fresh error."""
from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import BinaryIO, cast

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from krepis.safe_arguments import ArgumentParser
from krepis.strict_config import json_document, yaml_document

from . import backup_state, job, lead, questions, slot, traces, wiki
from .publish_agens_health import BuildEnvelope, publish_failure
from .settings import LeadSettings, LiveSettings, Settings, StrictModel

#: Results that are not failures: success, and an ExecCondition= skip (systemd.service(5)).
NOT_FAILED = frozenset({"success", "exec-condition"})
#: Maximum age of the stopping run's envelope (the operator writer's rule).
FRESH_S = 900

Page = Callable[[str, str], None]


class FailureAlert(StrictModel):
    headline: str
    impact: str
    auto_fix: str
    action: str


class Registration(BaseModel):
    """One operator registry file; only its page text is read."""

    model_config = ConfigDict(extra="ignore", frozen=True, hide_input_in_errors=True)

    unit_failure_alert: FailureAlert | None = None


def identity(settings: Settings, agents: Mapping[str, LiveSettings], agent: str, unit: str,
             job_name: str | None = None, *, op: str = "check") -> tuple[str, int, str]:
    """The check id, cadence and label the unit's own run publishes under."""
    if unit == "questions":
        return questions.check_id(agent), questions.CADENCE_MINUTES, questions.label(agent)
    if unit == "traces":
        return traces.check_id(agent), traces.CADENCE_MINUTES, traces.label(agent)
    if unit == "slot":
        return slot.check_id(agent), settings.slot_cadence, slot.label(agent)
    if unit == "job":
        if job_name is None:
            raise ValueError("a job unit needs its job name")
        return job.check_id(agent, job_name), job.FAILED_CADENCE_MINUTES, job.label(agent, job_name)
    deployment = agents.get(agent)
    if unit == "lead":
        # A lead run stopped after a deploy took its leads out of the config still pages under its fixed check id, at
        # the default cadence then.
        leads = deployment.leads if deployment is not None else None
        minutes = leads.check_minutes if leads is not None else LeadSettings.model_fields["check_minutes"].default
        return lead.check_id(agent, op), lead.cadence(op, minutes), lead.label(agent, op)
    if unit == "wiki":
        # A night's run pages under its fixed check id, also after a deploy took the wiki out of the config.
        return wiki.check_id(agent), 24 * 60, wiki.label(agent)
    if unit == "state-backup":
        backup = deployment.state_backup if deployment is not None else None
        if backup is None:
            raise ValueError("agent has no state backup settings")
        return backup.check_id, backup_state.CADENCE_MINUTES, backup.label
    if unit == "inputs":
        inputs = deployment.inputs if deployment is not None else None
        if inputs is None:
            raise ValueError("agent has no inputs settings")
        return inputs.check_id, inputs.every_minutes, inputs.label
    health = deployment.health_publish if deployment is not None else None
    if health is None:
        raise ValueError("agent has no health publication settings")
    return health.check_id, health.cadence_minutes, health.label


def publish_run_failure(status: int, line: dict[str, object], *, settings: Settings,
                        agents: Mapping[str, LiveSettings], agent: str, unit: str,
                        s3: slot.ObjectStore, build: BuildEnvelope, job_name: str | None = None,
                        op: str = "check") -> None:
    """Publish a failed run's own error envelope with its reason and record whether it was written."""
    if not status:
        return
    check, cadence, title = identity(settings, agents, agent, unit, job_name, op=op)
    if unit == "job" and (invocation := os.environ.get("INVOCATION_ID")):
        line["invocation_id"] = invocation
    line["failure_published"] = publish_failure(s3, settings, build, check_id=check, label=title,
                                                cadence_minutes=cadence, line=line, now=datetime.now(timezone.utc))


def page_text(registry: str | None, check_id: str) -> str | None:
    """The page for `check_id`, or None when the operator registered none."""
    path = Path(registry or "") / f"{check_id}.yaml"
    if not registry or not path.is_file():
        return None
    rule = Registration.model_validate(yaml_document(path.read_text(encoding="utf-8"))).unit_failure_alert
    if rule is None:
        return None
    return f"{rule.headline}\nImpact: {rule.impact}\nAuto-fix: {rule.auto_fix}\nYou: {rule.action}"


def _fallback_key(check_id: str) -> str:
    return f"{check_id}/killed"


def fresh(s3: slot.ObjectStore, settings: Settings, check_id: str, now: datetime, *,
          invocation_id: str | None = None) -> bool:
    """Whether the check's latest envelope is a failure verdict published within FRESH_S, which the stopping run
    may have written itself. An ok envelope is never kept for a failed run, however recent: it is an earlier run's.
    A systemd job must match the stopping invocation. Unreadable is not fresh."""
    try:
        body = cast(BinaryIO, s3.get_object(Bucket=settings.bucket,
                                            Key=f"{settings.check_path(check_id)}/latest.json")["Body"])
        try:
            latest = cast(dict[str, object], json_document(body.read().decode()))
        finally:
            body.close()
        # ISO 8601 either way: the envelope builder writes `+00:00`, older writers `Z`. A time without a zone is not
        # one this hook can compare, so it is not fresh.
        at = datetime.fromisoformat(str(latest.get("ran_at")).replace("Z", "+00:00"))
        if at.tzinfo is None:
            return False
    except Exception:  # noqa: BLE001 - no object, no access, malformed: publish the failure
        return False
    if invocation_id:
        findings = latest.get("findings")
        if not isinstance(findings, list) or {"key": "invocation_id", "detail": invocation_id} not in findings:
            return False
    # Our fallback can precede a failed page delivery. Let the shared dedup marker decide a retry.
    match latest.get("findings"):
        case [{"key": str(key)}] if key == _fallback_key(check_id):
            return False
        case _:
            return latest.get("status") == "error" and timedelta(0) <= now - at <= timedelta(seconds=FRESH_S)


def default_page(message: str, check_id: str) -> None:
    from krepis.alerts import publish

    _ = publish(message, source=check_id, severity="error", dedup_key=f"{check_id}:unit-failure")


def stop_post(*, settings: Settings, check_id: str, cadence: int, label: str, env: Mapping[str, str],
              s3: slot.ObjectStore, page: Page | None, now: datetime, is_job: bool = False) -> dict[str, object]:
    """Handle one stopping run; the structured log line it returns is printed by `main`."""
    result = env.get("SERVICE_RESULT", "unknown")
    event: dict[str, object] = {"event": "unit_failure_page", "check_id": check_id, "result": result,
                                "invocation_id": env.get("INVOCATION_ID", "")}
    if result in NOT_FAILED:
        return {**event, "outcome": "not_failed"}
    status = f"result={result} exit_code={env.get('EXIT_CODE', '')} exit_status={env.get('EXIT_STATUS', '')}"
    event["envelope"] = "kept"
    try:
        if fresh(s3, settings, check_id, now, invocation_id=env.get("INVOCATION_ID") if is_job else None):
            if is_job:
                return {**event, "outcome": "already_published"}
        else:
            envelope = {"schema_version": 1, "check_id": check_id, "label": label,
                        "ran_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "cadence_minutes": cadence,
                        "status": "error", "summary": f"{check_id}: stopped before publishing its own verdict ({status})",
                        "deep_link": None, "findings": [{"key": _fallback_key(check_id), "detail": f"systemd {status}"}]}
            s3.put_object(Bucket=settings.bucket, Key=f"{settings.check_path(check_id)}/latest.json",
                          Body=json.dumps(envelope, sort_keys=True).encode(), ContentType="application/json")
            event["envelope"] = "published"
    except Exception as error:  # noqa: BLE001 - a failed envelope must not stop the page
        event["envelope"] = f"error:{type(error).__name__}"
    if page is None:
        return {**event, "outcome": "page_disabled"}
    try:
        message = page_text(env.get("UNIT_FAILURE_ALERT_REGISTRY"), check_id)
    except (OSError, ValueError, ValidationError, yaml.YAMLError) as error:
        return {**event, "outcome": f"page_file_invalid:{type(error).__name__}"}
    if message is None:
        return {**event, "outcome": "no_page_file"}
    try:
        page(message, check_id)
    except Exception as error:  # noqa: BLE001 - reported on the log line, never raised
        return {**event, "outcome": f"page_error:{type(error).__name__}"}
    return {**event, "outcome": "paged"}


def main(argv: list[str] | None = None, *, s3: slot.ObjectStore | None = None, page: Page = default_page) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("unit", choices=("slot", "health", "state-backup", "job", "questions", "lead", "inputs", "wiki", "traces"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--agent", required=True)
    parser.add_argument("--job")
    parser.add_argument("--op", default="check", help="a lead unit's instance name: a run pages under its own check")
    args = parser.parse_args(argv)
    settings, agents = Settings.load(args.config)
    check_id, cadence, label = identity(settings, agents, args.agent, args.unit, args.job, op=args.op)
    line = stop_post(settings=settings, check_id=check_id, cadence=cadence, label=label, env=os.environ,
                     s3=s3 or slot.s3_client(settings.region), page=None if args.unit == "questions" else page,
                     now=datetime.now(timezone.utc), is_job=args.unit == "job")
    print(json.dumps(line, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
