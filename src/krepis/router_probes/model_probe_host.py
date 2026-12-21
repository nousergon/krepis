"""Run :mod:`krepis.model_probe` on a host, subscription lanes included.

The API models are probed by :func:`krepis.model_probe.probe_all` through the
router at its default thinking level. A subscription CLI's sign-in belongs to
its own host user, so each lane runs as a separate step under that user:

``prepare``  (probe user) resolves each configured CLI lane's agent through
             :func:`krepis.router.resolve_agent_structured` and writes this
             cycle's request for it, and for the native lane.
``agent ID`` (the lane's user) runs the resolved CLI with ``--json`` under
             :func:`krepis.native_cli.run_supervised` and grades its event
             stream: every line must parse and the turn must complete
             (``stream_broken``), the answer must be right, and a reasoning
             item or reasoning tokens mean thinking was observed.
``native``   (the native router's admitted identity) asks the native router
             whether it is ready and, if so, submits the prompt once. A
             refusal is the router's answer, recorded as such; no retry.
``publish``  (probe user) probes the API models, folds in each lane's result
             for THIS cycle (a missing or older one is unmeasured, never ok),
             accounts for every active registry target, writes one row per
             model to ``praxis.router_model_probe`` and publishes the check.

Exit: 0 all owed targets measured and ok; 3 all measured with a finding; 2 a
configured lane or owed model was not measured this cycle, or the step's
input was missing or malformed.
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
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from typing import Optional, Protocol, cast

from krepis import model_probe as mp
from krepis.model_registry import EXCLUDED_STATUSES, Registry

from ._common import (
    EXIT_FINDING,
    EXIT_OK,
    EXIT_UNMEASURABLE,
    HostIO,
    exit_code,
    finding,
    live_io,
    log_step,
    run_stamp,
    write_rows,
)
from .settings import NativeLane, RouterProbeSettings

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
#: Reasons that mean this host owed the target a measurement and has none.
NOT_MEASURED_REASONS = frozenset({"probe_not_run", "cycle_missing", "lane_not_run_this_cycle", "lane_result_missing",
                        "lane_result_invalid"})
NATIVE_REFUSALS = frozenset({"no_qualified_route", "capacity_unavailable", "native_socket_unavailable",
                             "native_response_unavailable", "readiness_invalid", "readiness_stale",
                             "readiness_observation_failed"})
NATIVE_TEXT_CHARS = 200

Doc = dict[str, object]


def _write_json(path: Path, doc: Mapping[str, object]) -> None:
    """Atomic, world-readable: each step runs as a different user."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    _ = tmp.write_text(json.dumps(doc))
    tmp.chmod(0o644)
    _ = tmp.replace(path)


def _read_json(path: Path) -> Doc:
    value: object = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise TypeError(f"{path.name} is not an object")
    return cast(Doc, value)


def lane_command(argv: Sequence[str], flags: Sequence[str]) -> list[str]:
    """The router's argv with the lane's flags right after ``exec``."""
    out = list(argv)
    if "exec" not in out:
        raise ValueError("lane argv has no exec subcommand")
    at = out.index("exec") + 1
    return out[:at] + [f for f in flags if f not in out] + out[at:]


def grade_codex_events(stdout: bytes) -> Doc:
    """Grade a ``codex exec --json`` event stream. Pure."""
    reasoning_items = 0
    messages: list[str] = []
    usage: Mapping[str, object] = {}
    completed = False
    try:
        for line in stdout.decode("utf-8").splitlines():
            if not line.strip():
                continue
            event: object = json.loads(line)
            if not isinstance(event, dict):
                raise TypeError("event is not an object")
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
                return {"status": "fail", "reason": "agent_failed", "thinking": "not_observed"}
    except (UnicodeDecodeError, ValueError):
        return {"status": "fail", "reason": "stream_broken", "thinking": "not_observed"}
    reasoning = int(cast(int, usage.get("reasoning_output_tokens") or 0))
    base: Doc = {"thinking": "observed" if reasoning_items or reasoning else "not_observed",
                 "reasoning_tokens": reasoning, "output_tokens": int(cast(int, usage.get("output_tokens") or 0))}
    if not completed:
        return {**base, "status": "fail", "reason": "stream_broken"}
    status, reason = mp.grade_text("\n".join(messages))
    return {**base, "status": status, "reason": reason}


def prepare(settings: RouterProbeSettings, cycle: str, *, resolve: Callable[[str], Mapping[str, object]]) -> list[str]:
    """Write this cycle's request per lane. Returns the lanes that could not be resolved."""
    requests = settings.state_dir / "requests"
    prompt = f"{mp.PROMPT_SYSTEM} {mp.PROMPT_USER}"
    failed: list[str] = []
    for agent_id in settings.cli_lanes:
        try:
            answer = resolve(agent_id)
            _write_json(requests / f"{agent_id}.json", {"cycle": cycle, "agent_id": agent_id, "argv": answer["argv"],
                                                        "prompt_channel": answer.get("prompt"), "prompt": prompt})
        except Exception as exc:  # noqa: BLE001 - this lane goes unmeasured; publish reports it
            log_step(logger, "prepare", run_id=cycle, outcome="unresolved", lane=agent_id, error=type(exc).__name__)
            failed.append(agent_id)
    if settings.native_lane is not None:
        lane = settings.native_lane.agent_id
        _write_json(requests / f"{lane}.json", {"cycle": cycle, "agent_id": lane, "prompt": prompt})
    requests.mkdir(parents=True, exist_ok=True)
    _ = (requests / "cycle").write_text(cycle)
    return failed


def run_lane(settings: RouterProbeSettings, agent_id: str, *,
             run: Callable[[list[str], bytes], bytes]) -> Doc:
    """Run one CLI lane's request under this process's identity; write its result."""
    request = _read_json(settings.state_dir / "requests" / f"{agent_id}.json")
    argv = lane_command(cast("list[str]", request["argv"]), settings.cli_lanes[agent_id])
    prompt = str(request["prompt"]).encode()
    argv, stdin = ([*argv, prompt.decode()], b"") if request.get("prompt_channel") == "arg" else (argv, prompt)
    started = time.monotonic()
    try:
        graded = grade_codex_events(run(argv, stdin))
    except FileNotFoundError:
        graded = {"status": "unavailable", "reason": "cli_not_installed", "thinking": "not_observed"}
    except Exception as exc:  # noqa: BLE001 - recorded as the lane's failure with its type only
        graded = {"status": "fail", "reason": "agent_failed", "thinking": "not_observed", "detail": type(exc).__name__}
    result: Doc = {"id": agent_id, "kind": "agent", "billing": "subscription", "status": graded["status"],
                   "reason": graded.get("reason"), "detail": str(graded.get("detail") or ""),
                   "thinking": graded["thinking"], "thinking_level": None,
                   "calls": [{"stream": True, "status": graded["status"], "reason": graded.get("reason"),
                              "reasoning_tokens": graded.get("reasoning_tokens", 0),
                              "output_tokens": graded.get("output_tokens", 0),
                              "elapsed_ms": int((time.monotonic() - started) * 1000)}]}
    _write_json(settings.state_dir / "results" / f"{agent_id}.json", {"cycle": request["cycle"], "result": result})
    return result


class _Readiness(Protocol):
    ready: bool
    reason: str


class _Answer(Protocol):
    text: str
    served_model: str


class NativeClient(Protocol):
    def readiness(self) -> _Readiness: ...

    def submit(self, request_id: str, content: str) -> _Answer: ...


def run_native(settings: RouterProbeSettings, client: NativeClient, *,
               clock: Callable[[], float] = time.monotonic) -> Doc:
    """One readiness question and at most one submit; the raw outcome for this cycle."""
    lane = cast(NativeLane, settings.native_lane)
    request = _read_json(settings.state_dir / "requests" / f"{lane.agent_id}.json")
    cycle = str(request["cycle"])
    started = clock()
    out: Doc = {"cycle": cycle, "lane": lane.agent_id}
    try:
        readiness = client.readiness()
        if not readiness.ready:
            out.update(outcome="refused", reason=readiness.reason)
        else:
            try:
                answer = client.submit(f"model-probe-{cycle}", str(request["prompt"]))
                out.update(outcome="completed", text=answer.text[:NATIVE_TEXT_CHARS],
                           served_model=answer.served_model[:200])
            except Exception as exc:  # noqa: BLE001 - a send without a trusted answer is uncertain, never replayed
                out.update(outcome="uncertain", error=type(exc).__name__)
    except Exception:  # noqa: BLE001 - nothing was sent
        out.update(outcome="refused", reason="readiness_observation_failed")
    out["elapsed_ms"] = int((clock() - started) * 1000)
    _write_json(settings.state_dir / "results" / f"{lane.agent_id}.json", out)
    return out


def _unmeasured(agent_id: str, reason: str, detail: str) -> Doc:
    return {"id": agent_id, "kind": "agent", "billing": "subscription", "status": "unavailable", "reason": reason,
            "detail": detail, "thinking": "not_observed", "thinking_level": None, "calls": []}


def _cycle_doc(path: Path, cycle: str | None) -> tuple[Doc | None, str]:
    """This cycle's result document, or None with the reason it is not usable."""
    if cycle is None:
        return None, "cycle_missing"
    try:
        doc = _read_json(path)
    except FileNotFoundError:
        return None, "lane_result_missing"
    except (OSError, ValueError):
        return None, "lane_result_invalid"
    return (doc, "") if doc.get("cycle") == cycle else (None, "lane_not_run_this_cycle")


def lane_results(settings: RouterProbeSettings, cycle: str | None) -> list[Doc]:
    """Each configured lane's result for THIS cycle; anything else is unmeasured, never ok."""
    results = settings.state_dir / "results"
    out: list[Doc] = []
    for agent_id in settings.cli_lanes:
        doc, why = _cycle_doc(results / f"{agent_id}.json", cycle)
        result = doc.get("result") if doc else None
        out.append(cast(Doc, result) if isinstance(result, dict)
                   else _unmeasured(agent_id, why or "lane_result_invalid", "cli lane: no result for this cycle"))
    if settings.native_lane is not None:
        lane = settings.native_lane.agent_id
        doc, why = _cycle_doc(results / f"{lane}.json", cycle)
        if doc is None:
            out.append(_unmeasured(lane, why, "native lane: no result for this cycle"))
        else:
            out.append(native_result(lane, doc))
    for agent_id, why in settings.skipped_lanes.items():
        skipped: Doc = {"id": agent_id, "kind": "agent", "billing": "subscription", "status": "skipped",
                        "reason": "unsupported_probe_transport", "detail": why, "thinking": "cli_internal",
                        "thinking_level": None, "calls": []}
        out.append(skipped)
    return out


def native_result(lane: str, raw: Mapping[str, object]) -> Doc:
    base: Doc = {"id": lane, "kind": "agent", "billing": "subscription", "thinking": "cli_internal",
                 "thinking_level": None}
    elapsed = int(cast(int, raw.get("elapsed_ms") or 0))
    if raw.get("outcome") == "refused":
        reason = raw.get("reason") if raw.get("reason") in NATIVE_REFUSALS else "readiness_reason_unavailable"
        return {**base, "status": "unavailable", "reason": reason, "detail": f"native readiness: {reason}", "calls": []}
    if raw.get("outcome") == "completed":
        status, reason = mp.grade_text(str(raw.get("text") or ""))
        detail = f"served {str(raw.get('served_model') or '?')[:100]}"
    else:
        status, reason, detail = "fail", "stream_broken", f"no trusted response ({raw.get('error') or raw.get('outcome')})"
    return {**base, "status": status, "reason": reason, "detail": detail,
            "calls": [{"stream": False, "status": status, "reason": reason, "elapsed_ms": elapsed}]}


def coverage_results(registry: Registry, observed: Sequence[mp.ProbeResult]) -> list[mp.ProbeResult]:
    """One result per active registry target and per configured lane, so none is silently absent."""
    expected: dict[str, tuple[str, str]] = {}
    for mid, row in registry.models.items():
        if row.get("status") not in EXCLUDED_STATUSES:
            kind = "native" if row.get("execution_transport", "api") == "native" else "api"
            expected[mid] = kind, "native_lane_unavailable" if kind == "native" else "probe_not_run"
    doc: Mapping[str, object] = registry.doc
    for section, member, kind, reason in (("agent_registry", "agents", "agent", "agent_lane_unavailable"),
                                          ("native_registry", "models", "native", "native_lane_unavailable")):
        rows: object = cast("Mapping[str, object]", doc.get(section) or {}).get(member) or []
        for item in cast("list[Mapping[str, object]]", rows):
            if item.get("status") in EXCLUDED_STATUSES:
                continue
            mid = item.get("id")
            if not isinstance(mid, str) or not mid or mid in expected:
                raise ValueError("unique registry target identity required")
            expected[mid] = kind, reason
    by_id: dict[str, mp.ProbeResult] = {}
    duplicates: set[str] = set()
    for result in observed:
        if result.id in by_id:
            duplicates.add(result.id)
        by_id[result.id] = result
    out: list[mp.ProbeResult] = []
    for mid, (kind, missing) in sorted(expected.items()):
        if mid in by_id and mid not in duplicates:
            out.append(by_id[mid])
        else:
            out.append(mp.ProbeResult(id=mid, kind=kind, billing="api" if kind == "api" else "subscription",
                                      status="fail" if mid in duplicates else "unavailable",
                                      reason="duplicate_probe_result" if mid in duplicates else missing,
                                      detail="no lane on this host measures it"
                                      if missing.endswith("lane_unavailable") else "not measured"))
    # A configured lane the registry does not list is still owed: keep its result.
    out += [by_id[mid] for mid in sorted(by_id) if mid not in expected]
    return out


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


def publish(settings: RouterProbeSettings, io: HostIO, *, registry: Registry,
            api: Callable[..., mp.ProbeResult] = mp.probe_api_model, now: datetime | None = None) -> tuple[Doc, int]:
    ran_at = now or datetime.now(timezone.utc)
    context = settings.exec_context
    run_id = f"{context}/{run_stamp(ran_at)}"
    try:
        cycle: str | None = (settings.state_dir / "requests" / "cycle").read_text().strip() or None
    except OSError:
        cycle = None
    results = mp.probe_all(registry, exec_context=context, kinds=("api",), api=api)
    log_step(logger, "probe_api", run_id=run_id, outcome="ok", models=len(results))
    lanes = [mp.ProbeResult(**r) for r in lane_results(settings, cycle)]  # pyright: ignore[reportArgumentType]
    log_step(logger, "fold_lanes", run_id=run_id, outcome="ok", cycle=cycle,
             lanes={r.id: r.reason or r.status for r in lanes})
    record = mp.build_record(coverage_results(registry, [*results, *lanes]), ran_at=ran_at.isoformat(),
                             cadence_minutes=CADENCE_MINUTES)
    rows = store_rows(record, run_id=run_id, ran_at=ran_at.isoformat(), context=context)
    store = write_rows(io.connect, ddl=DDL, table=TABLE, columns=COLUMNS, rows=rows)
    log_step(logger, "store", run_id=run_id, outcome="error" if store["error"] else "ok", table=TABLE, rows=len(rows))
    findings = cast("list[dict[str, object]]", record["findings"])
    status = str(record["status"])
    if store["error"]:
        findings.append(finding(f"postgres:{context}", f"{TABLE} not written: {store['error']}"))
        status = "attention" if status == "ok" else status
    record.update(status=status, run_id=run_id, krepis_version=_version(),
                  registry_revision=registry.snapshot_revision())
    io.publish_check(check_id=mp.CHECK_ID, label=LABEL, status=status, summary=str(record["summary"]),
                     cadence_minutes=CADENCE_MINUTES, findings=findings, deep_link=None,
                     extra={k: record[k] for k in ("results", "run_id", "registry_revision", "krepis_version")})
    unmeasured = sorted(str(r["id"]) for r in cast("list[Doc]", record["results"]) if r.get("reason") in NOT_MEASURED_REASONS)
    log_step(logger, "publish", run_id=run_id, outcome=status, unmeasured=unmeasured)
    return record, exit_code(measured_all=bool(record["results"]) and not unmeasured, finding=status != "ok")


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

            cycle = run_stamp(datetime.now(timezone.utc))
            failed = prepare(settings, cycle, resolve=resolve or router.resolve_agent_structured)
            log_step(logger, "prepare", run_id=cycle, outcome="partial" if failed else "ok", unresolved=failed)
            return EXIT_UNMEASURABLE if failed else EXIT_OK
        if step == "agent":
            agent_id = cast(Optional[str], args.agent_id)
            if agent_id not in settings.cli_lanes:
                raise ValueError(f"{agent_id!r} is not a configured cli lane")
            result = run_lane(settings, agent_id, run=run_cli or _run_supervised)
            log_step(logger, "agent", run_id=agent_id, outcome=str(result["status"]), reason=result["reason"])
            return {"ok": EXIT_OK, "fail": EXIT_FINDING}.get(str(result["status"]), EXIT_UNMEASURABLE)
        if step == "native":
            if settings.native_lane is None:
                raise ValueError("no native lane is configured")
            raw = run_native(settings, native or _native_client(settings.native_lane))
            log_step(logger, "native", run_id=str(raw["cycle"]), outcome=str(raw["outcome"]), reason=raw.get("reason"))
            return EXIT_OK if raw["outcome"] == "completed" else EXIT_UNMEASURABLE
        from krepis import model_registry

        registry = model_registry.load_registry(settings.registry_path)
        record, code = publish(settings, io or live_io(settings, "router_model_probe"), registry=registry,
                               api=api or mp.probe_api_model)
    except Exception as exc:  # noqa: BLE001 - the step's input is missing or malformed: unmeasurable
        log_step(logger, step, run_id="", outcome="unmeasurable", detail=f"{type(exc).__name__}: {exc}"[:300])
        return EXIT_UNMEASURABLE
    print(json.dumps({"status": record["status"], "summary": record["summary"], "run_id": record["run_id"]}))
    return code


if __name__ == "__main__":
    sys.exit(main())
