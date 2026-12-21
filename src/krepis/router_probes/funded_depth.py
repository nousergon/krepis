"""Can each model the router offers actually serve, and how deep is each group?

One ``max_tokens=1`` completion per entry through the router's authenticated
edge, with the probe's own consumer credential so its calls are attributable.
The verdict is the HTTP answer, classified by
``nousergon_lib.llm_endpoint_probe.classify`` (``servable``, ``unfunded``,
``unauthorized``, ``route_unconfigured``, ``wrong_path``, ``cooled_down``,
``not_served``, ``timeout``, ``unreachable``, ``dlp_blocked``, ``error``). A
balance read cannot answer this: it is per account, needs an adapter per
provider, and money in an account does not prove a model answers.

The population is the union of what the router offers (``GET /v1/models``)
and every registry row that is active and reachable from this host's declared
``exec_context``. Group aliases and ``{group}-{entry}`` deployment names are
second addresses and are recorded as skipped. ``native_egress`` rows are not
router-served and are recorded as skipped. ``chaos_probe`` rows are probed
and stored but kept out of the depth and alert arithmetic, because they are
unservable by design.

Per group the run reports which members serve and how many providers they
span. A group with no servable member is ``error``; anything else wrong is
``attention``. Each run writes one row per entry to
``praxis.router_funded_depth``, one record to the object store, the check
envelope, and an alert only when a human must act today (money ran out, or a
group can serve nothing).

Exit: 0 every owed entry measured and nothing wrong; 3 every owed entry
measured and a finding; 2 the population could not be established (empty
offer and registry, unreadable registry or model list) or an owed entry was
not measured.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from typing import cast

from ._common import (
    EXIT_UNMEASURABLE,
    HostIO,
    StoreOutcome,
    exit_code,
    finding,
    live_io,
    log_step,
    run_stamp,
    write_rows,
)
from .settings import RouterProbeSettings

logger = logging.getLogger("krepis.router_probes.funded_depth")

COMPONENT_ID = "router-funded-depth"
LABEL = "Router funded depth (can each model actually serve?)"
CADENCE_MINUTES = 1440
TABLE = "praxis.router_funded_depth"
COLUMNS = ("run_id", "model", "ran_at", "exec_context", "population", "offered",
           "verdict", "http_status", "duration_s", "detail")
#: The table's schema, unchanged from the store it continues. Keys (run_id,
#: model); run_id is '<exec_context>/<stamp>' and names the run's record
#: object. ran_at UTC; duration_s seconds; http_status the router's status
#: (0 = no response, NULL = not probed).
DDL = (
    "CREATE SCHEMA IF NOT EXISTS praxis",
    """CREATE TABLE IF NOT EXISTS praxis.router_funded_depth (
    run_id text NOT NULL,
    model text NOT NULL,
    ran_at timestamptz NOT NULL,
    exec_context text NOT NULL,
    population text NOT NULL CHECK (population IN ('production', 'chaos_probe')),
    offered boolean NOT NULL,
    verdict text NOT NULL,
    http_status integer,
    duration_s double precision,
    detail text NOT NULL DEFAULT '',
    written_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, model)
)""",
    "CREATE INDEX IF NOT EXISTS router_funded_depth_model_ran_at ON praxis.router_funded_depth (model, ran_at)",
)
#: Verdicts meaning "a caller cannot reach this entry right now".
NON_SERVING = frozenset({"unfunded", "unauthorized", "route_unconfigured", "wrong_path", "cooled_down",
                         "not_served", "timeout", "unreachable", "dlp_blocked", "error", "not_probed"})
#: Our own misconfiguration rather than a provider condition: it will not clear by waiting.
OUR_FAULT = frozenset({"route_unconfigured", "wrong_path", "not_served"})

Entry = dict[str, object]


@dataclass(frozen=True)
class RouterIO:
    """The router edge: its offer list, and one serve probe per model."""

    list_models: Callable[[], list[str]]
    #: model -> (verdict, http_status, body head)
    serve: Callable[[str], tuple[str, int, str]]


@dataclass(frozen=True)
class Population:
    probe: list[str]
    owed: list[str]
    offered: frozenset[str]
    skipped: list[dict[str, str]]
    chaos: frozenset[str]
    chaos_groups: frozenset[str]
    groups: dict[str, list[str]]
    providers: dict[str, str]


def _rows(registry: Mapping[str, object]) -> list[Mapping[str, object]]:
    models = registry.get("models")
    if not isinstance(models, list):
        raise TypeError("registry models must be a list")
    rows = [cast("Mapping[str, object]", m) for m in cast("list[object]", models) if isinstance(m, Mapping)]
    if len(rows) != len(cast("list[object]", models)):
        raise TypeError("every registry model must be a mapping")
    return rows


def population(registry: Mapping[str, object], offered: Sequence[str], context: str) -> Population:
    """Who this run owes a measurement, from the registry's claim and the router's offer."""
    rows = _rows(registry)
    raw_groups: object = registry.get("model_groups") or {}
    if not isinstance(raw_groups, Mapping):
        raise TypeError("registry model_groups must be a mapping")
    groups = {str(g): [str(m) for m in cast("list[object]", members or [])]
              for g, members in cast("Mapping[object, object]", raw_groups).items()}
    chaos = frozenset(str(r["id"]) for r in rows if r.get("id") and r.get("chaos_probe") is True)
    chaos_groups = frozenset(g for g, members in groups.items() if members and set(members) <= chaos)
    owed: list[str] = []
    native: list[str] = []
    for row in rows:
        mid = row.get("id")
        if not isinstance(mid, str) or not mid or row.get("status") != "active":
            continue
        # A missing reachable_from is a validator failure upstream; owing it is
        # louder than dropping it from the denominator.
        contexts = row.get("reachable_from")
        if contexts is not None and context not in cast("Sequence[object]", contexts):
            continue
        (native if row.get("native_egress") is True else owed).append(mid)
    skipped = [{"model": m, "reason": "native_egress: not router-served"} for m in sorted(native)]
    probe: list[str] = []
    for mid in offered:
        if mid in groups:
            skipped.append({"model": mid, "reason": "group alias"})
        elif any(mid.startswith(f"{g}-") for g in groups):
            skipped.append({"model": mid, "reason": "group deployment name"})
        elif mid not in probe:
            probe.append(mid)
    probe += [m for m in sorted(owed) if m not in probe]
    providers = {str(r["id"]): str(r.get("provider") or "") for r in rows if r.get("id")}
    return Population(probe=probe, owed=sorted(owed), offered=frozenset(offered), skipped=skipped,
                      chaos=chaos, chaos_groups=chaos_groups, groups=groups, providers=providers)


def probe_entries(pop: Population, serve: Callable[[str], tuple[str, int, str]]) -> list[Entry]:
    """One result per model in the population; a probe that raised is ``not_probed``."""
    out: list[Entry] = []
    for model in pop.probe:
        started = time.monotonic()
        try:
            verdict, status, body = serve(model)
        except Exception as exc:  # noqa: BLE001 - recorded as unmeasured, never as a verdict
            out.append({"model": model, "verdict": "not_probed", "http_status": None,
                        "detail": f"probe raised {type(exc).__name__}", "duration_s": 0.0})
            continue
        out.append({"model": model, "verdict": verdict, "http_status": status,
                    "detail": "" if verdict == "servable" else body[:400].replace("\n", " ").strip(),
                    "duration_s": round(time.monotonic() - started, 2)})
    return out


def group_depth(results: Sequence[Entry], pop: Population) -> list[dict[str, object]]:
    by_model = {str(r["model"]): r for r in results}
    out: list[dict[str, object]] = []
    for group, members in sorted(pop.groups.items()):
        if group in pop.chaos_groups:
            continue
        servable: list[str] = []
        providers: set[str] = set()
        non_serving: list[dict[str, str]] = []
        for member in members:
            result = by_model.get(member)
            verdict = "not_offered_by_router" if result is None else str(result["verdict"])
            if verdict == "servable":
                servable.append(member)
                if pop.providers.get(member):
                    providers.add(pop.providers[member])
            else:
                non_serving.append({"model": member, "verdict": verdict})
        out.append({"group": group, "declared_members": len(members), "servable_members": servable,
                    "servable_providers": sorted(providers), "non_serving": non_serving})
    return out


def _named(results: Sequence[Entry], verdicts: frozenset[str]) -> str:
    grouped: dict[str, list[str]] = {}
    for r in results:
        if r["verdict"] in verdicts:
            grouped.setdefault(str(r["verdict"]), []).append(str(r["model"]))
    return "; ".join(f"{v}: {', '.join(sorted(ms))}" for v, ms in sorted(grouped.items()))


def grade(results: Sequence[Entry], groups: Sequence[Mapping[str, object]]) -> tuple[str, str, list[dict[str, object]]]:
    """``(status, summary, findings)``: the cause is in the summary line itself."""
    empty = [str(g["group"]) for g in groups if not g["servable_members"]]
    thin = [str(g["group"]) for g in groups if len(cast("list[str]", g["servable_providers"])) < 2]
    bad = [r for r in results if r["verdict"] in NON_SERVING]
    findings = [finding(r["model"], f"{r['verdict']} (HTTP {r['http_status']}): {r['detail']}") for r in bad]
    findings += [finding(f"group:{g['group']}",
                         f"{len(cast('list[str]', g['servable_members']))}/{g['declared_members']} members serve, "
                         f"providers: {', '.join(cast('list[str]', g['servable_providers'])) or 'NONE'}")
                 for g in groups if str(g["group"]) in thin]
    parts: list[str] = []
    if bad:
        ours = sum(1 for r in bad if r["verdict"] in OUR_FAULT)
        parts.append(f"{len(bad)} of {len(results)} entries cannot serve ({_named(results, NON_SERVING)})"
                     + (f"; {ours} are our configuration and will not clear on their own" if ours else ""))
    if thin:
        parts.append(f"single-provider group(s): {', '.join(thin)} (R3 requires two)")
    if empty:
        return "error", f"group(s) {', '.join(empty)} have NO servable member. " + "; ".join(parts), findings
    if parts:
        return "attention", "; ".join(parts), findings
    return "ok", f"all {len(results)} entries serve; every group spans two or more providers", findings


def check_id_for(context: str) -> str:
    """``ec2`` keeps the bare id the console already shows; other contexts are suffixed."""
    return COMPONENT_ID if context == "ec2" else f"{COMPONENT_ID}-{context}"


def alert_text(unfunded: Sequence[str], empty: Sequence[str], groups: Sequence[Mapping[str, object]]) -> tuple[str, str]:
    """``(severity, message)``: issue, impact, auto-fix, action."""
    issue = f"{len(unfunded)} entr{'y is' if len(unfunded) == 1 else 'ies are'} out of credit ({', '.join(sorted(unfunded))})" if unfunded else ""
    if empty:
        causes = {str(m["verdict"]) for g in groups if g["group"] in empty
                  for m in cast("list[Mapping[str, object]]", g["non_serving"])}
        action = ("fund the provider today, or rule on dropping the group" if causes == {"unfunded"}
                  else f"fix the members' cause ({', '.join(sorted(causes)) or 'not recorded'}); funding fixes only unfunded entries")
        head = f"group(s) {', '.join(empty)} can serve NOTHING" + (f"; {issue}" if issue else "")
        return "CRITICAL", (f"router: {head}.\nImpact: every call routed to {', '.join(empty)} fails now.\n"
                            f"Auto-fix: none.\nYou: {action}.")
    return "WARNING", (f"router: {issue}.\nImpact: calls still serve from the group's other providers.\n"
                       "Auto-fix: the router falls back within each group.\n"
                       "You: top up that provider's credit, or ask to retire the entries.")


def run(settings: RouterProbeSettings, io: HostIO, router: RouterIO, *, dry_run: bool,
        now: datetime | None = None) -> tuple[dict[str, object], int]:
    context = settings.exec_context
    ran_at = now or datetime.now(timezone.utc)
    run_id = f"{context}/{run_stamp(ran_at)}"
    problem: str | None = None
    try:
        import yaml

        registry = yaml.safe_load(settings.registry_path.read_text(encoding="utf-8"))
        if not isinstance(registry, Mapping):
            raise TypeError("registry is not a mapping")
        offered = router.list_models()
        pop = population(cast("Mapping[str, object]", registry), offered, context)
        if not pop.probe:
            problem = "the router offered nothing and the registry owes nothing here"
    except Exception as exc:  # noqa: BLE001 - the population is unknown: unmeasurable, reported
        problem = f"population unknown: {type(exc).__name__}: {exc}"[:300]
        pop = None
    if pop is None or problem:
        log_step(logger, "population", run_id=run_id, outcome="unmeasurable", detail=problem)
        if not dry_run:
            io.publish_check(check_id=check_id_for(context), label=LABEL, status="error",
                             summary=f"NOT MEASURED: {problem}", cadence_minutes=CADENCE_MINUTES,
                             findings=[finding(f"coverage:{context}", problem)], deep_link=None,
                             extra={"run_id": run_id})
        return {"run_id": run_id, "status": "error", "summary": problem}, EXIT_UNMEASURABLE
    log_step(logger, "population", run_id=run_id, outcome="ok", probe=len(pop.probe), owed=len(pop.owed),
             skipped=len(pop.skipped))

    results = probe_entries(pop, router.serve)
    production = [r for r in results if r["model"] not in pop.chaos]
    chaos = [r for r in results if r["model"] in pop.chaos]
    unmeasured = sorted(str(r["model"]) for r in results if r["verdict"] == "not_probed")
    log_step(logger, "probe", run_id=run_id, outcome="partial" if unmeasured else "ok",
             probed=len(results), unmeasured=len(unmeasured))
    groups = group_depth(results, pop)
    status, summary, findings = grade(production, groups)
    undeclared = sorted(pop.offered & set(pop.probe) - set(pop.owed) - pop.chaos)
    if undeclared:
        findings.append(finding(f"offered-not-active:{context}", "the router offers " + ", ".join(undeclared)
                                + " but the registry does not declare it active here"))
        status = "attention" if status == "ok" else status

    store: StoreOutcome = {"table": TABLE, "rows": len(results), "error": "dry run"}
    if not dry_run:
        rows = [(run_id, r["model"], ran_at.isoformat(), context,
                 "chaos_probe" if r["model"] in pop.chaos else "production", r["model"] in pop.offered,
                 r["verdict"], r["http_status"], r["duration_s"], r["detail"]) for r in results]
        store = write_rows(io.connect, ddl=DDL, table=TABLE, columns=COLUMNS, rows=rows)
        if store["error"]:
            findings.append(finding(f"postgres:{context}", f"{TABLE} not written: {store['error']}"))
            status = "attention" if status == "ok" else status
    log_step(logger, "store", run_id=run_id, outcome="error" if store["error"] else "ok",
             table=TABLE, rows=store["rows"])

    record: dict[str, object] = {
        "schema_version": 2, "component": COMPONENT_ID, "exec_context": context, "ran_at": ran_at.isoformat(),
        "run_id": run_id, "store": store, "status": status, "summary": summary, "findings": findings,
        "entries": production, "skipped": pop.skipped, "groups": groups,
        "coverage": {"owed": pop.owed, "unmeasured": unmeasured, "offered_but_undeclared": undeclared},
        "chaos_probe": {"entries": chaos},
    }
    location = None
    if not dry_run:
        body = json.dumps(record, indent=2, default=str).encode()
        prefix = f"{settings.funded_depth_prefix}/hosts/{context}"
        key = f"{prefix}/runs/{run_stamp(ran_at)}.json"
        io.put_object(settings.results_bucket, key, body, None)
        io.put_object(settings.results_bucket, f"{prefix}/latest.json", body, None)
        location = f"s3://{settings.results_bucket}/{key}"
        io.publish_check(check_id=check_id_for(context), label=LABEL, status=status, summary=summary,
                         cadence_minutes=CADENCE_MINUTES, findings=findings, deep_link=location,
                         extra={"coverage": record["coverage"], "run_id": run_id})
        unfunded = [str(r["model"]) for r in production if r["verdict"] == "unfunded"]
        empty = [str(g["group"]) for g in groups if not g["servable_members"]]
        if unfunded or empty:
            severity, message = alert_text(unfunded, empty, groups)
            io.alert(message, severity=severity, source=COMPONENT_ID,
                     dedup_key=f"{COMPONENT_ID}:{severity}:{','.join(sorted(unfunded + empty))}",
                     details_url=settings.details_url or location)
    log_step(logger, "publish", run_id=run_id, outcome=status, location=location)
    record["location"] = location
    return record, exit_code(measured_all=not unmeasured, finding=status != "ok")


def live_router(settings: RouterProbeSettings, key: str) -> RouterIO:  # pragma: no cover - live router edge
    import requests

    from krepis.http_retry import request_with_retry

    probe_lib = import_module("nousergon_lib.llm_endpoint_probe")
    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {key}"

    def list_models() -> list[str]:
        resp = request_with_retry(f"{settings.router_url}/v1/models", session=session, timeout=30, label="router /v1/models")
        resp.raise_for_status()
        data = cast("dict[str, list[dict[str, object]]]", resp.json())["data"]
        return [str(m["id"]) for m in data if m.get("id")]

    def serve(model: str) -> tuple[str, int, str]:
        status, body = cast("tuple[int, str]", probe_lib.request(
            settings.router_url, wire="openai", model=model, path="/chat/completions",
            headers={"Authorization": f"Bearer {key}"}, timeout=settings.request_timeout_s))
        return cast(str, probe_lib.classify(status, body)), status, body

    return RouterIO(list_models=list_models, serve=serve)


def main(argv: Sequence[str] | None = None, *, io: HostIO | None = None,
         router: RouterIO | None = None) -> int:
    parser = argparse.ArgumentParser(description="Router funded-depth probe.")
    _ = parser.add_argument("--config", type=Path, required=True)
    _ = parser.add_argument("--dry-run", action="store_true", help="probe; write, publish and alert nothing")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        settings = RouterProbeSettings.load(cast(Path, args.config))
        host = io or live_io(settings, "router_funded_depth")
        edge = router or live_router(settings, host.get_secret(settings.router_credential_secret))
    except Exception as exc:  # noqa: BLE001 - nothing can be measured without these
        log_step(logger, "configure", run_id="", outcome="unmeasurable", detail=f"{type(exc).__name__}: {exc}"[:300])
        return EXIT_UNMEASURABLE
    record, code = run(settings, host, edge, dry_run=bool(args.dry_run))
    print(json.dumps({k: record.get(k) for k in ("run_id", "status", "summary", "location")}, default=str))
    return code


if __name__ == "__main__":
    sys.exit(main())
