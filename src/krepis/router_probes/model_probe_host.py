"""Run :mod:`krepis.model_probe` on a host, subscription lanes included.

The API models are probed by :func:`krepis.model_probe.probe_all` through the
router at its default thinking level. A subscription CLI's sign-in belongs to
its own host user, so each lane runs as a separate step under that user:

``prepare``  (probe user) opens a new cycle, resolves each configured CLI
             lane's agent through :func:`krepis.router.resolve_agent_structured`
             and writes the cycle's request for each lane, then its marker.
``agent ID`` (the lane's user) runs the resolved CLI with ``--json`` under
             :func:`krepis.native_cli.run_supervised` and grades its event
             stream: every line must parse and the turn must complete
             (``stream_broken``), the answer must be right, and a reasoning
             item or reasoning tokens mean thinking was observed.
``native``   (the native router's admitted identity) asks the native router
             whether it is ready and, if so, submits the prompt and grades
             the answer.
``publish``  (probe user) consumes the marker, so a cycle publishes once,
             probes the API models, folds in each lane's result for THIS
             cycle, accounts for every active registry target, writes one row
             per model to ``praxis.router_model_probe`` and publishes the
             check.

A lane step claims its cycle with an exclusive file before it sends anything,
so a second run, a crash or a restart never sends twice. A cycle older than
:data:`CYCLE_MAX_AGE` is never sent or published. Each state file is a typed
document bound to its cycle and lane.

Exit: 0 every owed target answered and is ok; 3 every owed target answered
and there is a finding; 2 an owed target gave no answer that could be graded
(no lane here, not run this cycle, unusable stream, client or CLI that could
not start), or the step's input was missing or malformed. ``publish`` makes
the check ``error`` then. A target in ``skipped_lanes`` is not owed; it is
reported as skipped, which :func:`krepis.model_probe.build_record` grades
``attention`` (exit 3).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from importlib import import_module
from pathlib import Path
from typing import Annotated, Literal, Optional, Protocol, cast
from uuid import uuid4

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

from krepis import model_probe as mp
from krepis import model_registry as mr

from ._common import (
    EXIT_OK,
    EXIT_UNMEASURABLE,
    HostIO,
    Unmeasured,
    exit_code,
    failure,
    finding,
    live_io,
    load_registry,
    log_step,
    publish_unmeasured,
    run_stamp,
    write_rows,
)
from .settings import AgentId, NativeLane, RouterProbeSettings

logger = logging.getLogger("krepis.router_probes.model_probe_host")

LABEL = "Router model probe (every model answers, thinking on)"
CADENCE_MINUTES = 1440
TABLE = "praxis.router_model_probe"
COLUMNS = ("run_id", "model", "ran_at", "exec_context", "status", "reason", "thinking", "thinking_level",
           "calls", "reasoning_tokens", "output_tokens", "elapsed_ms", "detail")
#: The table's schema, unchanged from the store it continues. Keys (run_id,
#: model). Units: elapsed_ms milliseconds, tokens provider-reported, both
#: summed over the model's calls (2 for a model that declares thinking).
DDL = (
    "CREATE SCHEMA IF NOT EXISTS praxis",
    """CREATE TABLE IF NOT EXISTS praxis.router_model_probe (
    run_id text NOT NULL,
    model text NOT NULL,
    ran_at timestamptz NOT NULL,
    exec_context text NOT NULL,
    status text NOT NULL,
    reason text,
    thinking text,
    thinking_level text,
    calls integer NOT NULL,
    reasoning_tokens integer NOT NULL,
    output_tokens integer NOT NULL,
    elapsed_ms integer NOT NULL,
    detail text NOT NULL DEFAULT '',
    written_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, model)
)""",
    "CREATE INDEX IF NOT EXISTS router_model_probe_model_ran_at ON praxis.router_model_probe (model, ran_at)",
)
NATIVE_REFUSALS = frozenset({"no_qualified_route", "capacity_unavailable", "native_socket_unavailable",
                             "native_response_unavailable", "readiness_invalid", "readiness_stale",
                             "readiness_observation_failed"})
#: The lanes of one cycle finish within minutes; the next daily cycle must never see this one's marker.
CYCLE_MAX_AGE = timedelta(hours=6)

Doc = dict[str, object]
Tokens = Annotated[int, Field(ge=0)]


class _State(BaseModel):
    """One JSON document a step leaves for another step, which runs as a different user."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    def write(self, path: Path) -> None:
        """Atomic and world-readable."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.tmp")
        _ = tmp.write_text(self.model_dump_json())
        tmp.chmod(0o644)
        _ = tmp.replace(path)


class Cycle(_State):
    id: Annotated[str, StringConstraints(pattern=r"^[0-9TZ]+-[0-9a-f]{32}$")]
    prepared_at: AwareDatetime

    def fresh(self, now: datetime) -> bool:
        return abs(now - self.prepared_at) <= CYCLE_MAX_AGE


class LaneRequest(_State):
    cycle: Cycle
    lane: AgentId
    prompt: str
    prompt_channel: Literal["stdin", "arg"] = "stdin"
    argv: tuple[str, ...] = ()


class LaneResult(_State):
    """What one lane answered. No free text: it comes from another user and is published."""

    cycle: str
    lane: AgentId
    #: The lane gave an answer that could be graded.
    measured: bool
    #: None only for a right answer.
    reason: Optional[str]
    thinking: Literal["observed", "not_observed", "cli_internal"]
    error: Optional[Annotated[str, StringConstraints(pattern=r"^\w{1,100}$")]] = None
    reasoning_tokens: Tokens = 0
    output_tokens: Tokens = 0
    elapsed_ms: Tokens

    @model_validator(mode="after")
    def _consistent(self) -> LaneResult:
        if not (self.measured if self.reason is None else self.reason in mp.REASONS):
            raise ValueError("a lane result is a right answer or carries a known reason")
        return self

    @property
    def status(self) -> str:
        return "unavailable" if not self.measured else "fail" if self.reason else "ok"

    def probe_result(self) -> mp.ProbeResult:
        call: Doc = {"measured": True, "stream": self.thinking != "cli_internal", "status": self.status,
                     **self.model_dump(include={"reason", "reasoning_tokens", "output_tokens", "elapsed_ms"})}
        return mp.ProbeResult(self.lane, "agent", "subscription", self.status, reason=self.reason,
                              detail=self.error or "", thinking=self.thinking, calls=[call] if self.measured else [])


def _request_path(settings: RouterProbeSettings, lane: str) -> Path:
    return settings.state_dir / "requests" / f"{lane}.json"


def _result_path(settings: RouterProbeSettings, lane: str) -> Path:
    return settings.state_dir / "results" / f"{lane}.json"


def _marker(settings: RouterProbeSettings) -> Path:
    return settings.state_dir / "requests" / "cycle"


def lane_command(argv: Sequence[str], flags: Sequence[str]) -> list[str]:
    """The router's argv with the lane's flags right after ``exec``."""
    out = list(argv)
    if "exec" not in out:
        raise ValueError("lane argv has no exec subcommand")
    at = out.index("exec") + 1
    return out[:at] + [f for f in flags if f not in out] + out[at:]


def grade_codex_events(stdout: bytes) -> Doc:
    """The :class:`LaneResult` fields a ``codex exec --json`` event stream supports. Pure."""
    reasoning_items = 0
    messages: list[str] = []
    usage: Mapping[str, object] = {}
    completed = False
    broken: Doc = {"measured": False, "reason": "stream_broken", "thinking": "not_observed"}
    try:
        for line in stdout.decode("utf-8").splitlines():
            if not line.strip():
                continue
            event: object = json.loads(line)
            if not isinstance(event, dict):
                return broken
            ev = cast(Doc, event)
            item = ev.get("item")
            if ev.get("type") == "item.completed" and isinstance(item, dict):
                fields = cast(Doc, item)
                if fields.get("type") == "reasoning":
                    reasoning_items += 1
                elif fields.get("type") == "agent_message" and isinstance(fields.get("text"), str):
                    messages.append(cast(str, fields["text"]))
            elif ev.get("type") == "turn.completed":
                completed = True
                if isinstance(ev.get("usage"), dict):
                    usage = cast(Doc, ev["usage"])
            elif ev.get("type") in ("turn.failed", "error"):
                return {"measured": True, "reason": "agent_failed", "thinking": "not_observed"}
    except ValueError:
        return broken
    if not completed:
        return broken
    reasoning = usage.get("reasoning_output_tokens") or 0
    return {"measured": True, "reason": mp.grade_text("\n".join(messages))[1],
            "thinking": "observed" if reasoning_items or reasoning else "not_observed",
            "reasoning_tokens": reasoning, "output_tokens": usage.get("output_tokens") or 0}


def prepare(settings: RouterProbeSettings, *, resolve: Callable[[str], Mapping[str, object]],
            now: datetime) -> tuple[Cycle, list[str]]:
    """Write a new cycle's requests, then its marker. Returns the lanes that could not be resolved."""
    cycle = Cycle(id=f"{run_stamp(now)}-{uuid4().hex}", prepared_at=now)
    prompt = f"{mp.PROMPT_SYSTEM} {mp.PROMPT_USER}"
    failed: list[str] = []
    for lane in settings.cli_lanes:
        try:
            answer = resolve(lane)
            request = LaneRequest.model_validate({"cycle": cycle, "lane": lane, "prompt": prompt,
                                                  "prompt_channel": answer["prompt"],
                                                  "argv": tuple(cast("Sequence[str]", answer["argv"]))})
            request.write(_request_path(settings, lane))
        except Exception as exc:  # noqa: BLE001 - this lane goes unmeasured; publish reports it
            log_step(logger, "prepare", run_id=cycle.id, outcome="unresolved", lane=lane, error=failure(exc))
            failed.append(lane)
    if settings.native_lane is not None:
        lane = settings.native_lane.agent_id
        LaneRequest(cycle=cycle, lane=lane, prompt=prompt).write(_request_path(settings, lane))
    cycle.write(_marker(settings))
    return cycle, failed


def run_lane(settings: RouterProbeSettings, lane: str, ask: Callable[[LaneRequest], Doc], *,
             now: datetime | None = None) -> LaneResult:
    """Claim the lane's request, ask once, and write the graded result."""
    request = LaneRequest.model_validate_json(_request_path(settings, lane).read_text())
    if request.lane != lane or not request.cycle.fresh(now or datetime.now(timezone.utc)):
        raise Unmeasured("the lane's request is not for this lane or its cycle is too old")
    path = _result_path(settings, lane)
    path.parent.mkdir(parents=True, exist_ok=True)
    claim = path.with_name(f"{request.cycle.id}.{lane}.claim")
    try:
        claim.touch(exist_ok=False)
    except FileExistsError:
        raise Unmeasured("the lane was already asked this cycle") from None
    for old in path.parent.glob("*.claim"):
        if old != claim and old.name.partition(".")[2] == f"{lane}.claim":
            old.unlink(missing_ok=True)
    started = time.monotonic()

    def result(outcome: Doc) -> LaneResult:
        return LaneResult.model_validate({**outcome, "cycle": request.cycle.id, "lane": lane,
                                          "elapsed_ms": int((time.monotonic() - started) * 1000)})

    try:
        out = result(ask(request))
    except Exception as exc:  # noqa: BLE001 - no answer that could be graded; sent or not, it is not sent again
        reason = "cli_not_installed" if isinstance(exc, FileNotFoundError) else "agent_failed"
        out = result({"measured": False, "reason": reason, "thinking": "not_observed", "error": type(exc).__name__})
    out.write(path)
    return out


def ask_cli(request: LaneRequest, flags: Sequence[str], run: Callable[[list[str], bytes], bytes]) -> Doc:
    argv = lane_command(request.argv, flags)
    if request.prompt_channel == "arg":
        return grade_codex_events(run([*argv, request.prompt], b""))
    return grade_codex_events(run(argv, request.prompt.encode()))


class _Readiness(Protocol):
    ready: bool
    reason: str


class _Answer(Protocol):
    text: str


class NativeClient(Protocol):
    def readiness(self) -> _Readiness: ...

    def submit(self, request_id: str, content: str) -> _Answer: ...


def ask_native(request: LaneRequest, client: NativeClient) -> Doc:
    """One readiness question and at most one submit. A refusal is the router's answer, recorded as such."""
    readiness = client.readiness()
    if not readiness.ready:
        reason = readiness.reason if readiness.reason in NATIVE_REFUSALS else "readiness_reason_unavailable"
        return {"measured": False, "reason": reason, "thinking": "cli_internal"}
    answer = client.submit(f"model-probe-{request.cycle.id}", request.prompt)
    return {"measured": True, "reason": mp.grade_text(answer.text)[1], "thinking": "cli_internal"}


def consume_cycle(settings: RouterProbeSettings, now: datetime) -> str | None:
    """Take the cycle marker, so it publishes once; None when it is absent, unreadable or too old."""
    taken = _marker(settings).with_suffix(".published")
    try:
        _ = _marker(settings).replace(taken)
        cycle = Cycle.model_validate_json(taken.read_text())
    except (OSError, ValueError):
        return None
    return cycle.id if cycle.fresh(now) else None


def lane_results(settings: RouterProbeSettings, cycle: str | None) -> list[mp.ProbeResult]:
    """Each configured lane's result for THIS cycle; anything else is unmeasured, never ok."""
    def one(lane: str) -> mp.ProbeResult:
        reason = "cycle_missing"
        if cycle is not None:
            try:
                result = LaneResult.model_validate_json(_result_path(settings, lane).read_text())
                if result.lane != lane:
                    reason = "lane_result_invalid"
                elif result.cycle != cycle:
                    reason = "lane_not_run_this_cycle"
                else:
                    return result.probe_result()
            except FileNotFoundError:
                reason = "lane_result_missing"
            except (OSError, ValueError):
                reason = "lane_result_invalid"
        return mp.ProbeResult(lane, "agent", "subscription", "unavailable", reason=reason)

    native = [settings.native_lane.agent_id] if settings.native_lane else []
    return [one(lane) for lane in [*settings.cli_lanes, *native]] + [
        mp.ProbeResult(lane, "agent", "subscription", "skipped", reason="unsupported_probe_transport", detail=why)
        for lane, why in settings.skipped_lanes.items()]


def lane_targets(registry: mr.Registry) -> list[mp.ProbeResult]:
    """Every live agent and native target the registry names, as unmeasured until a lane says otherwise."""
    out: list[mp.ProbeResult] = []
    if "agent_registry" in registry.doc:
        out += [mp.ProbeResult(mid, "agent", "subscription", "unavailable", reason="agent_lane_unavailable")
                for mid, row in mr.load_agents(registry).agents.items() if row["status"] not in mr.EXCLUDED_STATUSES]
    native = [registry]
    if "native_registry" in registry.doc:
        native.append(mr.Registry(registry.path, cast("mr.RegistryMapping", registry.doc["native_registry"])))
    return out + [mp.ProbeResult(mid, "native", "subscription", "unavailable", reason="native_lane_unavailable")
                  for source in native for mid in source.live_models_for("native")]


def store_rows(record: Mapping[str, object], *, run_id: str, ran_at: str, context: str) -> list[tuple[object, ...]]:
    rows: list[tuple[object, ...]] = []
    for r in cast("list[Mapping[str, object]]", record["results"]):
        calls = cast("list[Mapping[str, object]]", r.get("calls") or [])
        rows.append((run_id, r["id"], ran_at, context, r["status"], r.get("reason"), r.get("thinking"),
                     r.get("thinking_level"), len(calls),
                     sum(int(cast(int, c.get("reasoning_tokens") or 0)) for c in calls),
                     sum(int(cast(int, c.get("output_tokens") or 0)) for c in calls),
                     sum(int(cast(int, c.get("elapsed_ms") or 0)) for c in calls),
                     str(r.get("detail") or "")[:300]))
    return rows


def publish(settings: RouterProbeSettings, io: HostIO, *, api: Callable[..., mp.ProbeResult] = mp.probe_api_model,
            now: datetime | None = None) -> tuple[Doc, int]:
    ran_at = now or datetime.now(timezone.utc)
    context = settings.exec_context
    run_id = f"{context}/{run_stamp(ran_at)}"
    cycle = consume_cycle(settings, ran_at)
    try:
        registry = load_registry(settings)
        revision = registry.snapshot_revision()
        lanes = {r.id: r for r in [*lane_targets(registry), *lane_results(settings, cycle)]}
        if any(mr.entry_transport(row) == "api" for mid, row in registry.models.items() if mid in lanes):
            raise Unmeasured("a lane is named like an API model")
        log_step(logger, "fold_lanes", run_id=run_id, outcome="ok", cycle=cycle,
                 lanes={r.id: r.reason or r.status for r in lanes.values()})
        models = [r for r in mp.probe_all(registry, exec_context=context, kinds=("api",), api=api) if r.id not in lanes]
    except Exception as exc:  # noqa: BLE001 - what is owed is unknown: unmeasurable, reported
        log_step(logger, "publish", run_id=run_id, outcome="unmeasurable", detail=failure(exc))
        return publish_unmeasured(io, check_id=mp.CHECK_ID, label=LABEL, cadence_minutes=CADENCE_MINUTES,
                                  run_id=run_id, reason=failure(exc))
    results = sorted([*models, *lanes.values()], key=lambda r: r.id)
    log_step(logger, "probe_api", run_id=run_id, outcome="ok", models=len(models))
    unmeasured = [r.id for r in results if r.status != "skipped" and not r.measured]
    record = mp.build_record(results, ran_at=ran_at.isoformat(), cadence_minutes=CADENCE_MINUTES)
    if unmeasured:
        record.update(status="error", summary=f"NOT MEASURED: {', '.join(unmeasured)}. {record['summary']}")
    rows = store_rows(record, run_id=run_id, ran_at=ran_at.isoformat(), context=context)
    store = write_rows(io.connect, ddl=DDL, table=TABLE, columns=COLUMNS, rows=rows)
    log_step(logger, "store", run_id=run_id, outcome="error" if store["error"] else "ok", table=TABLE, rows=len(rows))
    findings = cast("list[dict[str, object]]", record["findings"])
    status = str(record["status"])
    if store["error"]:
        findings.append(finding(f"postgres:{context}", f"{TABLE} not written: {store['error']}"))
        status = "attention" if status == "ok" else status
    record.update(status=status, run_id=run_id, krepis_version=_version(), registry_revision=revision)
    io.publish_check(check_id=mp.CHECK_ID, label=LABEL, status=status, summary=str(record["summary"]),
                     cadence_minutes=CADENCE_MINUTES, findings=findings, deep_link=None,
                     extra={k: record[k] for k in ("results", "run_id", "registry_revision", "krepis_version")})
    log_step(logger, "publish", run_id=run_id, outcome=status, unmeasured=unmeasured)
    return record, exit_code(measured_all=not unmeasured, finding=status != "ok")


def _version() -> str:
    from importlib.metadata import version

    return version("krepis")


def _run_supervised(argv: list[str], stdin: bytes) -> bytes:  # pragma: no cover - live CLI
    from krepis.native_cli import run_supervised

    with tempfile.TemporaryDirectory() as work, tempfile.TemporaryFile() as handle:
        _ = handle.write(stdin)
        _ = handle.seek(0)
        return run_supervised(argv, cwd=Path(work), environment=dict(os.environ), stdin=handle.fileno(),
                              deadline=time.monotonic() + mp.AGENT_DEADLINE_S, cancelled=lambda: False, markers=())


def _native_client(lane: NativeLane) -> NativeClient:  # pragma: no cover - live socket
    if str(lane.client_root) not in sys.path:
        sys.path.insert(0, str(lane.client_root))
    module, _, name = lane.client.partition(":")
    factory = cast("Callable[..., NativeClient]", getattr(import_module(module), name))
    return factory(str(lane.socket), timeout=mp.AGENT_DEADLINE_S)


def main(argv: Sequence[str] | None = None, *, io: HostIO | None = None,
         resolve: Callable[[str], Mapping[str, object]] | None = None,
         run_cli: Callable[[list[str], bytes], bytes] | None = None,
         native: NativeClient | None = None, api: Callable[..., mp.ProbeResult] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Router model probe (host steps).")
    _ = parser.add_argument("--config", type=Path, required=True)
    _ = parser.add_argument("step", choices=("prepare", "agent", "native", "publish"))
    _ = parser.add_argument("agent_id", nargs="?")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    step = cast(str, args.step)
    try:
        settings = RouterProbeSettings.load(cast(Path, args.config))
        settings.export_router_env()
        if step == "prepare":
            from krepis import router

            cycle, failed = prepare(settings, resolve=resolve or router.resolve_agent_structured,
                                    now=datetime.now(timezone.utc))
            log_step(logger, "prepare", run_id=cycle.id, outcome="partial" if failed else "ok", unresolved=failed)
            return EXIT_UNMEASURABLE if failed else EXIT_OK
        if step == "publish":
            record, code = publish(settings, io or live_io(settings, "router_model_probe"),
                                   api=api or mp.probe_api_model)
        else:
            if step == "agent":
                lane = cast(Optional[str], args.agent_id) or ""
                if lane not in settings.cli_lanes:
                    raise Unmeasured("the agent id is not a configured cli lane")
                run = run_cli or _run_supervised
                result = run_lane(settings, lane, lambda q: ask_cli(q, settings.cli_lanes[lane], run))
            else:
                native_lane = settings.native_lane
                if native_lane is None:
                    raise Unmeasured("no native lane is configured")
                result = run_lane(settings, native_lane.agent_id,
                                  lambda q: ask_native(q, native or _native_client(native_lane)))
            log_step(logger, step, run_id=result.cycle, lane=result.lane, outcome=result.status, reason=result.reason)
            return exit_code(measured_all=result.measured, finding=result.reason is not None)
    except Exception as exc:  # noqa: BLE001 - the step's input is missing or malformed: unmeasurable
        log_step(logger, step, run_id="", outcome="unmeasurable", detail=failure(exc))
        return EXIT_UNMEASURABLE
    print(json.dumps({"status": record["status"], "summary": record["summary"], "run_id": record["run_id"]}))
    return code


if __name__ == "__main__":
    sys.exit(main())
