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
``publish``  (probe user) probes the API models, folds in each lane's result
             for THIS cycle, writes one row per model to
             ``praxis.router_model_probe``, publishes the check and, last,
             records the cycle as published.

``prepare`` and ``publish`` each hold one lock for the whole step. A repeated
``publish`` returns the recorded exit code; one that was killed, or that could
not measure or deliver everything, is done again under the same cycle id. That
costs a few small API calls per model and never asks a lane. One that refuses
its input forgets that the cycle was published, so the next one measures again
(unless it refused the ``requests`` directory itself, where it touches nothing).
A lane step holds its own lane's lock from reading the request to writing the
result, and records the cycle as asked before it sends anything. So a second
run, a crash or a restart never sends a cycle twice, and an older cycle's result
never replaces a newer one. With no cycle, or one older than :data:`CYCLE_MAX_AGE`,
nothing is sent and the check is an error. Each state file is a typed
document bound to its cycle and lane, in a directory the host gives to that
lane's user alone.

``publish`` owes every live API model reachable from here and every live
agent and native target the registry names, except ``skipped_lanes``. A
target is measured only by an answer that could be graded.
:class:`~krepis.router_probes._common.Account` turns how each ended into the
check status and every step's exit code.
"""
from __future__ import annotations

import logging
import os
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from importlib import import_module
from pathlib import Path
from typing import Annotated, Literal, Optional, Protocol, cast
from uuid import uuid4

from pydantic import (
    AwareDatetime,
    Field,
    StringConstraints,
    model_validator,
)

from krepis import model_probe as mp
from krepis import model_registry as mr
from krepis.agent_slot.live import atomic_text
from krepis.safe_arguments import ArgumentParser
from krepis.safe_errors import start_logging
from krepis.strict_config import json_document

from ._common import (
    Account,
    HostIO,
    State,
    Unmeasured,
    cause,
    checked_dir,
    exclusive,
    live_io,
    load_registry,
    log_step,
    native_registry,
    read_state,
    run_stamp,
    write_rows,
)
from .settings import AgentId, NativeLane, RouterProbeSettings

logger = logging.getLogger("krepis.router_probes.model_probe_host")

LABEL = "Router model probe (every model answers, thinking on)"
TABLE = "praxis.router_model_probe"
COLUMNS = ("run_id", "model", "ran_at", "exec_context", "status", "reason", "thinking", "thinking_level",
           "calls", "reasoning_tokens", "output_tokens", "elapsed_ms", "detail", "usage_unknown")
#: The table's schema: the store it continues, plus usage_unknown. Keys (run_id,
#: model). Units: elapsed_ms milliseconds, tokens provider-reported, both
#: summed over the model's calls (2 for a model that declares thinking).
#: usage_unknown: a call reported no usage, so the sums are too low; NULL when
#: the row has no call, or is older than the column. reasoning_tokens is a share
#: of output_tokens, and 0 also when the provider reports usage without the split.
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
    "ALTER TABLE praxis.router_model_probe ADD COLUMN IF NOT EXISTS usage_unknown boolean",
    "CREATE INDEX IF NOT EXISTS router_model_probe_model_ran_at ON praxis.router_model_probe (model, ran_at)",
)
NATIVE_REFUSALS = frozenset({"no_qualified_route", "capacity_unavailable", "native_socket_unavailable",
                             "native_response_unavailable", "readiness_invalid", "readiness_stale",
                             "readiness_observation_failed"})
#: The lanes of one cycle finish within minutes; the next daily cycle must never see this one's marker.
CYCLE_MAX_AGE = timedelta(hours=6)

Doc = dict[str, object]
Tokens = Annotated[int, Field(ge=0)]


class Cycle(State):
    id: Annotated[str, StringConstraints(pattern=r"^[0-9TZ]+-[0-9a-f]{32}$")]
    prepared_at: AwareDatetime

    def fresh(self, now: datetime) -> bool:
        return abs(now - self.prepared_at) <= CYCLE_MAX_AGE


class Published(State):
    """The last cycle measured in full, with its rows and check delivered, and that publish's exit code."""

    id: str
    code: int


class LaneRequest(State):
    cycle: Cycle
    lane: AgentId
    prompt: str
    prompt_channel: Literal["stdin", "arg"] = "stdin"
    argv: tuple[str, ...] = ()


class Asked(State):
    """The last cycle this lane was asked in, written before the prompt is sent."""

    cycle: str


class LaneResult(State):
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
    #: Whether the tokens above are only defaults. A result that does not say is one that does not know.
    usage_unknown: bool = True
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
                     **self.model_dump(include={"reason", "reasoning_tokens", "output_tokens", "usage_unknown", "elapsed_ms"})}
        return mp.ProbeResult(self.lane, "agent", "subscription", self.status, reason=self.reason,
                              detail=self.error or "", thinking=self.thinking, calls=[call] if self.measured else [])


def _requests(settings: RouterProbeSettings) -> Path:
    return checked_dir(settings.state_dir / "requests")


def lane_command(argv: Sequence[str], flags: Sequence[str]) -> list[str]:
    """The router's argv with the lane's flags, unchanged, right after ``exec``. Refused when
    the argv sets one of them itself, because one of the two would silently lose."""
    options = {f.partition("=")[0] for f in flags if f.startswith("-")}
    if "exec" not in argv or options & {a.partition("=")[0] for a in argv}:
        raise Unmeasured("lane argv has no exec subcommand or already sets one of the lane's flags")
    at = list(argv).index("exec") + 1
    return [*argv[:at], *flags, *argv[at:]]


def grade_codex_events(stdout: bytes) -> Doc:
    """The :class:`LaneResult` fields a ``codex exec --json`` event stream supports. Pure."""
    reasoning_items = 0
    messages: list[str] = []
    usage: Mapping[str, object] = {}
    completed = False
    broken: Doc = {"measured": False, "reason": "stream_broken", "thinking": "not_observed"}
    try:
        for line in stdout.decode("utf-8").split("\n"):
            if not line.strip():
                continue
            event = json_document(line)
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
            elif ev.get("type") == "turn.failed":  # an ``error`` event may be a retry that succeeds
                return {"measured": True, "reason": "agent_failed", "thinking": "not_observed"}
    except ValueError:
        return broken
    if not completed:
        return broken
    reasoning = usage.get("reasoning_output_tokens") or 0
    return {"measured": True, "reason": mp.grade_text("\n".join(messages))[1],
            "thinking": "observed" if reasoning_items or reasoning else "not_observed",
            # A turn always has input: without any, the CLI filled in zeros for usage that its provider did not report.
            "reasoning_tokens": reasoning, "output_tokens": usage.get("output_tokens") or 0,
            "usage_unknown": not usage.get("input_tokens") or usage.get("output_tokens") is None}


def prepare(settings: RouterProbeSettings, *, resolve: Callable[[str], Mapping[str, object]],
            now: datetime) -> Account:
    """Write a new cycle's requests, then the cycle. Owes every configured lane a request."""
    cycle = Cycle(id=f"{run_stamp(now)}-{uuid4().hex}", prepared_at=now)
    account = Account(logger, cycle.id, ["cycle marker", *settings.lanes])
    requests = _requests(settings)
    (requests / "cycle").unlink(missing_ok=True)  # killed before the end: no cycle, never the last one
    prompt = f"{mp.PROMPT_SYSTEM} {mp.PROMPT_USER}"
    for lane in settings.lanes:
        request: Doc = {"cycle": cycle, "lane": lane, "prompt": prompt}
        try:
            if lane in settings.cli_lanes:
                answer = resolve(lane)
                request.update(prompt_channel=answer["prompt"], argv=tuple(cast("Sequence[str]", answer["argv"])))
            atomic_text(requests / f"{lane}.json", LaneRequest.model_validate(request).model_dump_json())
            account.ok(lane)
        except Exception as exc:  # noqa: BLE001 - this lane goes unmeasured; publish reports it
            account.unmeasured(lane, cause(exc))
    atomic_text(requests / "cycle", cycle.model_dump_json())
    account.ok("cycle marker")
    return account


def run_lane(settings: RouterProbeSettings, lane: str, ask: Callable[[LaneRequest], Doc], *,
             now: datetime | None = None) -> LaneResult:
    """Ask the lane's request of the current cycle, once, and write the graded result."""
    own = checked_dir(settings.state_dir / "results" / lane, {os.geteuid()})
    with exclusive(own):  # a run that waited here reads what is current now, not what was when it started
        return _ask_once(settings, lane, own, ask, now or datetime.now(timezone.utc))


def _ask_once(settings: RouterProbeSettings, lane: str, own: Path, ask: Callable[[LaneRequest], Doc],
              now: datetime) -> LaneResult:
    requests = _requests(settings)
    request, cycle = read_state(requests / f"{lane}.json", LaneRequest), read_state(requests / "cycle", Cycle)
    if request.lane != lane or request.cycle != cycle or not cycle.fresh(now):
        raise Unmeasured("the lane's request is not for this lane and the current cycle, or the cycle is too old")
    asked = own / "asked"
    if asked.exists() and read_state(asked, Asked).cycle == cycle.id:
        raise Unmeasured("the lane was already asked this cycle")
    atomic_text(asked, Asked(cycle=cycle.id).model_dump_json())
    started = time.monotonic()

    def result(outcome: Doc) -> LaneResult:
        return LaneResult.model_validate({**outcome, "cycle": cycle.id, "lane": lane,
                                          "elapsed_ms": int((time.monotonic() - started) * 1000)})

    try:
        out = result(ask(request))
    except Exception as exc:  # noqa: BLE001 - no answer that could be graded; sent or not, it is not sent again
        reason = "cli_not_installed" if isinstance(exc, FileNotFoundError) else "agent_failed"
        out = result({"measured": False, "reason": reason, "thinking": "not_observed", "error": type(exc).__name__})
    atomic_text(own / "result.json", out.model_dump_json())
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


def lane_result(settings: RouterProbeSettings, lane: str, cycle: Cycle) -> mp.ProbeResult:
    """The lane's result for THIS cycle; anything else is unmeasured, never ok."""
    try:
        own = checked_dir(checked_dir(settings.state_dir / "results", {0, os.geteuid()}) / lane)
        path = own / "result.json"
        result = LaneResult.parse(path.read_text())
        if result.lane != lane or path.lstat().st_uid != own.lstat().st_uid:
            reason = "lane_result_invalid"
        elif result.cycle != cycle.id:
            reason = "lane_not_run_this_cycle"
        else:
            return result.probe_result()
    except FileNotFoundError:
        reason = "lane_result_missing"
    except (OSError, ValueError, Unmeasured):
        reason = "lane_result_invalid"
    return mp.ProbeResult(lane, "agent", "subscription", "unavailable", reason=reason)


def lane_targets(registry: mr.Registry) -> list[mp.ProbeResult]:
    """Every live agent and native target the registry names, as unmeasured until a lane says otherwise."""
    out: list[mp.ProbeResult] = []
    if "agent_registry" in registry.doc:
        out += [mp.ProbeResult(mid, "agent", "subscription", "unavailable", reason="agent_lane_unavailable")
                for mid, row in mr.load_agents(registry).agents.items() if row["status"] not in mr.EXCLUDED_STATUSES]
    return out + [mp.ProbeResult(mid, "native", "subscription", "unavailable", reason="native_lane_unavailable")
                  for source in (registry, native_registry(registry)) if source is not None
                  for mid in source.live_models_for("native")]


def lane_difference(settings: RouterProbeSettings, registry: mr.Registry) -> str:
    """How the lanes and skipped lanes differ from the registry's live targets; empty if they agree.
    It names only ids that the registry declares."""
    targets, stated = {r.id for r in lane_targets(registry)}, {*settings.lanes, *settings.skipped_lanes}
    missing, unknown = sorted(targets - stated), len(stated - targets)
    return "; ".join([*([f"neither a lane nor skipped: {', '.join(missing)}"] if missing else []),
                      *([f"{unknown} of the lanes and skipped lanes are no live target of the registry"] if unknown else [])])


def account_result(account: Account, r: mp.ProbeResult) -> None:
    if r.status == "skipped":
        return
    account.owe(r.id)
    if not r.measured:
        account.unmeasured(r.id, f"{r.reason} {r.detail}".strip())
    elif r.status != "ok":
        account.find(r.id, f"{r.reason} {r.detail}".strip(), failing=r.status == "fail")
    elif r.thinking == "not_observed":
        account.find(r.id, "thinking not observed")
    else:
        account.ok(r.id)


def store_rows(results: object, *, run_id: str, ran_at: str, context: str) -> list[tuple[object, ...]]:
    rows: list[tuple[object, ...]] = []
    for r in cast("list[Mapping[str, object]]", results):
        calls = cast("list[Mapping[str, object]]", r.get("calls") or [])
        rows.append((run_id, r["id"], ran_at, context, r["status"], r.get("reason"), r.get("thinking"),
                     r.get("thinking_level"), len(calls),
                     sum(int(cast(int, c.get("reasoning_tokens") or 0)) for c in calls),
                     sum(int(cast(int, c.get("output_tokens") or 0)) for c in calls),
                     sum(int(cast(int, c.get("elapsed_ms") or 0)) for c in calls),
                     str(r.get("detail") or "")[:300],
                     any(c.get("usage_unknown") is True or c.get("output_tokens") is None for c in calls) if calls else None))
    return rows


def publish(settings: RouterProbeSettings, io: HostIO, *, api: Callable[..., mp.ProbeResult] = mp.probe_api_model,
            now: datetime | None = None) -> int:
    ran_at = now or datetime.now(timezone.utc)
    context = settings.exec_context
    run_id = f"{context}/{run_stamp(ran_at)}"
    try:
        cycle, last = read_state(_requests(settings) / "cycle", Cycle), _requests(settings) / "published"  # no suffix: a lane may have any name
        if not cycle.fresh(ran_at):
            raise Unmeasured("the cycle is too old: prepare did not run")
        run_id = f"{context}/{cycle.id}"  # done again, a cycle keeps its rows' key
        earlier = read_state(last, Published) if last.exists() else None
        if earlier and earlier.id == cycle.id:
            log_step(logger, "publish", run_id=run_id, outcome="already published", exit_code=earlier.code)
            return earlier.code
        registry = load_registry(settings)
        revision = registry.snapshot_revision()
        lanes = {r.id: r for r in lane_targets(registry)}
        lanes.update({lane: lane_result(settings, lane, cycle) for lane in settings.lanes})
        lanes.update({lane: mp.ProbeResult(lane, "agent", "subscription", "skipped", detail=why,
                                           reason="unsupported_probe_transport")
                      for lane, why in settings.skipped_lanes.items()})
        if any(mr.entry_transport(row) == "api" for mid, row in registry.models.items() if mid in lanes):
            raise Unmeasured("a lane is named like an API model")
        models = [r for r in mp.probe_all(registry, exec_context=context, kinds=("api",), api=api) if r.id not in lanes]
    except Exception as exc:  # noqa: BLE001 - what is owed is unknown: unmeasurable, reported
        with suppress(OSError, Unmeasured):  # its check turns to error, so no later run may replay a success
            (_requests(settings) / "published").unlink(missing_ok=True)
        return Account.refused(logger, run_id, exc).finish(io, check_id=mp.CHECK_ID, label=LABEL)
    # A target that gave no answer to grade is unavailable, not failing.
    results = [replace(r, status="unavailable") if r.status == "fail" and not r.measured else r
               for r in sorted([*models, *lanes.values()], key=lambda r: r.id)]
    account = Account(logger, run_id)
    for result in results:
        account_result(account, result)
    published = mp.build_record(results)["results"]
    rows = store_rows(published, run_id=run_id, ran_at=ran_at.isoformat(), context=context)
    account.deliver(TABLE, lambda: write_rows(io.connect, ddl=DDL, table=TABLE, columns=COLUMNS, rows=rows))
    code = account.finish(io, check_id=mp.CHECK_ID, label=LABEL, extra={
        "results": published, "registry_revision": revision, "krepis_version": _version()})
    if code != 2:  # everything owed was measured and delivered
        atomic_text(last, Published(id=cycle.id, code=code).model_dump_json())
    return code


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
    parser = ArgumentParser(description="Router model probe (host steps).")
    _ = parser.add_argument("--config", type=Path, required=True)
    _ = parser.add_argument("step", choices=("prepare", "agent", "native", "publish"))
    _ = parser.add_argument("agent_id", nargs="?")
    args = parser.parse_args(argv)
    start_logging("krepis.router_probes")
    step = cast(str, args.step)
    check_io: HostIO | None = None
    try:
        settings = RouterProbeSettings.load(cast(Path, args.config))
        settings.export_router_env()
        if step == "prepare":
            from krepis import router

            with exclusive(_requests(settings)):
                return prepare(settings, resolve=resolve or router.resolve_agent_structured,
                               now=datetime.now(timezone.utc)).finish()
        if step == "publish":
            check_io = io or live_io(settings, "router_model_probe")
            with exclusive(_requests(settings)):
                return publish(settings, check_io, api=api or mp.probe_api_model)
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
        account = Account(logger, result.cycle)
        account_result(account, result.probe_result())
        return account.finish()
    except Exception as exc:  # noqa: BLE001 - the step's input is missing or malformed: unmeasurable
        return Account.refused(logger, "", exc).finish(check_io, check_id=mp.CHECK_ID, label=LABEL)


if __name__ == "__main__":
    sys.exit(main())
