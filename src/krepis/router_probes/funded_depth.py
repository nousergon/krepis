"""Can each model the router offers actually serve, and how deep is each group?

One ``max_tokens=1`` completion per entry through the router's authenticated
edge, with the probe's own consumer credential so its calls are attributable.
The verdict is the HTTP answer, read by the same
:func:`krepis.provider_answer.classify` the daily model probe uses
(``servable``, ``unfunded``, ``unauthorized``, ``route_unconfigured``,
``wrong_path``, ``cooled_down``, ``not_served``, ``timeout``, ``unreachable``,
``dlp_blocked``, ``error``). A balance read cannot answer this: it is per
account, needs an adapter per provider, and money in an account does not prove
a model answers.

The population is the union of what the router offers (``GET /v1/models``)
and every registry row that is active and reachable from this host's declared
``exec_context``. Group aliases and group deployment names, exactly as
:func:`krepis.generate_litellm_proxy_config.generate` names them, are second
addresses and are recorded as skipped. ``native_egress`` rows are not
router-served and are recorded as skipped. ``chaos_probe`` rows are probed
and stored but kept out of the depth and alert arithmetic, because they are
unservable by design.

A status of 0 means our own router gave no answer, so the entry is
unmeasured, not failing. Per group the run reports which members serve and how
many providers they span: none is ``error``, fewer than ``group_providers``
is ``attention``, and an unmeasured member leaves the group unmeasured unless
enough providers serve anyway. A group that serves nothing is asked a second time before that is
said (:func:`confirm_empty_groups`). Each run writes one row per entry to ``praxis.router_funded_depth``,
one record to the object store, the check envelope, and an alert only when a
human must act today (money ran out, or a group can serve nothing).

It owes every offered and every declared entry and every production group; :class:`~krepis.router_probes._common.Account` turns how each
ended into the check status and the exit code.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, cast

from pydantic import BaseModel, Field, StringConstraints, ValidationError

from krepis.model_registry import EXCLUDED_STATUSES, Registry, entry_reachable_from
from krepis.provider_answer import ask, classify
from krepis.safe_arguments import ArgumentParser
from krepis.safe_errors import start_logging
from krepis.strict_config import json_document

from ._common import (
    Account,
    HostIO,
    Notice,
    Unmeasured,
    cause,
    live_io,
    load_registry,
    log_step,
    run_stamp,
    wire_routes,
    write_rows,
)
from .settings import RouterProbeSettings

logger = logging.getLogger("krepis.router_probes.funded_depth")

#: Seconds before the members of a group that served nothing are asked again. Longer than the router's
#: cooldown, inside which it refuses a member without asking its provider.
CONFIRM_AFTER_S = 150

COMPONENT_ID = "router-funded-depth"
LABEL = "Router funded depth (can each model actually serve?)"
CADENCE_MINUTES = 60  # a missed run must not leave the last answer looking fresh for a day
TABLE = "praxis.router_funded_depth"
COLUMNS = ("run_id", "model", "ran_at", "exec_context", "population", "offered",
           "verdict", "http_status", "duration_s", "detail")
#: The table's schema. Keys (run_id, model); run_id is '<exec_context>/<stamp>' and
#: names the run's record object. ran_at UTC; duration_s seconds; http_status the
#: router's status (0 = no response, NULL = not probed).
DDL = (
    # Not IF NOT EXISTS: that needs the right to create schemas even when the schema is there.
    "DO $$ BEGIN IF to_regnamespace('praxis') IS NULL THEN CREATE SCHEMA praxis; END IF; END $$",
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
Entry = dict[str, object]


@dataclass(frozen=True)
class RouterIO:
    """The router edge: its offer list, and one serve probe per model."""

    #: The ``/v1/models`` payload, unvalidated.
    list_models: Callable[[], object]
    #: model -> (verdict, http_status)
    serve: Callable[[str], tuple[str, int]]


class _OfferEntry(BaseModel):
    id: Annotated[str, StringConstraints(strict=True, min_length=1)]


class _Offer(BaseModel):
    data: Annotated[list[_OfferEntry], Field(min_length=1)]


def offered_ids(payload: object) -> list[str]:
    """Every offered id, or a refusal when the list is empty or any entry has none."""
    try:
        return [entry.id for entry in _Offer.model_validate(payload).data]
    except ValidationError as exc:
        raise Unmeasured("the router's offer list is empty or has an entry without an id") from exc


@dataclass(frozen=True)
class Population:
    probe: list[str]
    owed: list[str]
    offered: frozenset[str]
    skipped: list[dict[str, str]]
    chaos: frozenset[str]
    groups: dict[str, list[str]]
    providers: dict[str, str]

    @property
    def production_groups(self) -> dict[str, list[str]]:
        return {g: m for g, m in sorted(self.groups.items()) if not set(m) <= self.chaos}


def population(registry: Registry, offered: Sequence[str], context: str) -> Population:
    """Who this run owes a measurement, from the registry's claim and the router's offer."""
    # A missing reachable_from is a validator failure upstream; owing it is
    # louder than dropping it from the denominator.
    here = {mid for mid, row in registry.models.items() if row.get("status") not in EXCLUDED_STATUSES
            and ("reachable_from" not in row or entry_reachable_from(row, context))}
    owed = sorted(here & set(registry.live_models))
    chaos = frozenset(mid for mid, row in registry.models.items() if row.get("chaos_probe") is True)
    second = set(wire_routes(registry)) - set(registry.models)
    skipped = [{"model": mid, "reason": "native_egress: not router-served"} for mid in sorted(here)
               if registry.models[mid].get("native_egress") is True]
    skipped += [{"model": mid, "reason": "group alias or deployment name"} for mid in offered if mid in second]
    return Population(probe=list(dict.fromkeys([*(m for m in offered if m not in second), *owed])), owed=owed,
                      offered=frozenset(offered), skipped=skipped, chaos=chaos,
                      groups=registry.groups,
                      providers={mid: str(row.get("provider") or "") for mid, row in registry.models.items()})


def probe_entries(models: Sequence[str], serve: Callable[[str], tuple[str, int]]) -> list[Entry]:
    """One result per model; ``not_probed`` when the router itself gave no answer."""
    out: list[Entry] = []
    for model in models:
        started = time.monotonic()
        try:
            verdict, status = serve(model)
            detail = "" if status else f"no answer from the router: {verdict}"
        except Exception as exc:  # noqa: BLE001 - recorded as unmeasured, never as a verdict
            verdict, status, detail = "", 0, f"probe raised {cause(exc)}"
        out.append({"model": model, "verdict": verdict if status else "not_probed", "http_status": status or None,
                    "detail": detail, "duration_s": round(time.monotonic() - started, 2)})
    return out


def confirm_empty_groups(results: Sequence[Entry], pop: Population, serve: Callable[[str], tuple[str, int]],
                         run_id: str) -> list[Entry]:
    """*results*, with the members of each group that served nothing asked once more after a pause.

    One refused call is not an outage, and this verdict pages a person. An empty account does not refill
    by itself, so an ``unfunded`` member keeps its first answer."""
    first = {str(r["model"]): str(r["verdict"]) for r in results}
    again = {m for members in pop.production_groups.values() if "servable" not in {first.get(m) for m in members}
             for m in members if m in first and first[m] != "unfunded"}
    if not again:
        return list(results)
    log_step(logger, "confirm", run_id=run_id, outcome="waiting", models=sorted(again), seconds=CONFIRM_AFTER_S)
    time.sleep(CONFIRM_AFTER_S)
    second = {str(r["model"]): r for r in probe_entries([m for m in pop.probe if m in again], serve)}
    return [second.get(str(r["model"]), r) for r in results]


def account_entries(account: Account, results: Sequence[Entry], pop: Population) -> None:
    for r in results:
        model, verdict = str(r["model"]), r["verdict"]
        if verdict == "not_probed":
            account.unmeasured(model, str(r["detail"]))
        elif model in pop.chaos:
            account.ok(model)  # unservable by design
        elif verdict != "servable":
            account.find(model, f"{verdict} (HTTP {r['http_status']})", condition=model if verdict == "unfunded" else "", cause=str(verdict))
        elif model not in pop.owed:
            account.find(model, "offered by the router but not declared active here")
        else:
            account.ok(model)


def account_groups(account: Account, results: Sequence[Entry], pop: Population, needed: int) -> list[dict[str, object]]:
    verdicts = {str(r["model"]): str(r["verdict"]) for r in results}
    out: list[dict[str, object]] = []
    for group, members in pop.production_groups.items():
        by_member = {m: verdicts.get(m, "not_offered_by_router") for m in members}
        servable = [m for m, v in by_member.items() if v == "servable"]
        providers = sorted({pop.providers[m] for m in servable if pop.providers[m]})
        out.append({"group": group, "declared_members": len(members), "servable_members": servable,
                    "servable_providers": providers,
                    "non_serving": [{"model": m, "verdict": v} for m, v in by_member.items() if v != "servable"]})
        item, depth = f"group:{group}", f"{len(servable)}/{len(members)} members serve, providers: {', '.join(providers) or 'NONE'}"
        if len(providers) >= needed:
            account.ok(item)
        elif "not_probed" in by_member.values():
            account.unmeasured(item, depth, condition=group)
        else:
            non_serving = {v for v in by_member.values() if v != "servable"}
            account.find(item, f"{depth} ({needed} required)", failing=not servable, condition="" if servable else group,
                         cause="unfunded" if non_serving == {"unfunded"} else "group_depth")
    return out


def check_id_for(context: str) -> str:
    """``ec2`` keeps the bare id the console already shows; other contexts are suffixed."""
    return COMPONENT_ID if context == "ec2" else f"{COMPONENT_ID}-{context}"


def notice(unfunded: Sequence[str], empty: Sequence[str], unknown: Sequence[str], groups: Sequence[Mapping[str, object]]) -> Notice:
    """What to say of the entries out of credit, the groups that serve nothing and those whose depth is *unknown*."""
    issue = f"{len(unfunded)} entr{'y is' if len(unfunded) == 1 else 'ies are'} out of credit ({', '.join(sorted(unfunded))})" if unfunded else ""
    if empty:
        causes = {str(m["verdict"]) for g in groups if g["group"] in empty
                  for m in cast("list[Mapping[str, object]]", g["non_serving"])}
        action = ("fund the provider today, or rule on dropping the group" if causes == {"unfunded"}
                  else f"fix the members' cause ({', '.join(sorted(causes)) or 'not recorded'}); funding fixes only unfunded entries")
        head = f"group(s) {', '.join(empty)} can serve NOTHING" + (f"; {issue}" if issue else "")
        return Notice(severity="CRITICAL", issue=f"router: {head}", action=action,
                      impact=f"every call routed to {', '.join(empty)} fails now")
    if unknown:
        return Notice(issue=f"router: group(s) {', '.join(unknown)} could not be measured" + (f"; {issue}" if issue else ""),
                      impact="nobody knows whether those groups can serve", auto_fix="the next run asks again",
                      action="read the cause of each member in the run record; if it lasts, repair the router or that provider's row")
    return Notice(issue=f"router: {issue}", impact="calls still serve from the group's other providers",
                  auto_fix="the router falls back within each group",
                  action="top up that provider's credit, or ask to retire the entries")


def run(settings: RouterProbeSettings, io: HostIO, router: RouterIO, *, dry_run: bool,
        now: datetime | None = None) -> tuple[dict[str, object], int]:
    context = settings.exec_context
    ran_at = now or datetime.now(timezone.utc)
    run_id = f"{context}/{run_stamp(ran_at)}"
    published = None if dry_run else io
    try:
        registry = load_registry(settings)
        pop = population(registry, offered_ids(router.list_models()), context)
        account = Account(logger, run_id, [*pop.probe, *(f"group:{g}" for g in pop.production_groups)],
                          switched_off=registry.switched_off)
    except Exception as exc:  # noqa: BLE001 - what is owed is unknown: unmeasurable, reported
        return {}, Account.refused(logger, run_id, exc).finish(published, check_id=check_id_for(context),
                                                              label=LABEL, cadence_minutes=CADENCE_MINUTES)
    log_step(logger, "population", run_id=run_id, outcome="ok", probe=len(pop.probe), owed=len(pop.owed),
             skipped=len(pop.skipped))
    results = confirm_empty_groups(probe_entries(pop.probe, router.serve), pop, router.serve, run_id)
    account_entries(account, results, pop)
    groups = account_groups(account, results, pop, settings.group_providers)
    prefix = f"{settings.funded_depth_prefix}/hosts/{context}"
    key = f"{prefix}/runs/{run_stamp(ran_at)}.json"
    location = f"s3://{settings.results_bucket}/{key}"
    if not dry_run:
        rows = [(run_id, r["model"], ran_at.isoformat(), context,
                 "chaos_probe" if r["model"] in pop.chaos else "production", r["model"] in pop.offered,
                 r["verdict"], r["http_status"], r["duration_s"], r["detail"]) for r in results]
        account.deliver(TABLE, lambda: write_rows(io.connect, ddl=DDL, table=TABLE, columns=COLUMNS, rows=rows))
    unfunded = [str(r["model"]) for r in results if r["verdict"] == "unfunded" and r["model"] not in pop.chaos]
    empty = [str(g["group"]) for g in groups if f"group:{g['group']}" in account.failing()]
    unknown = [str(g["group"]) for g in groups if not account.measured(f"group:{g['group']}")]
    record: dict[str, object] = {}

    def store() -> None:
        record.update({
            "schema_version": 3, "component": COMPONENT_ID, "exec_context": context, "ran_at": ran_at.isoformat(),
            "run_id": run_id, "status": account.status, "summary": account.summary, "findings": account.findings(),
            "coverage": account.coverage, "skipped": pop.skipped, "groups": groups,
            "entries": [r for r in results if r["model"] not in pop.chaos],
            "chaos_probe": {"entries": [r for r in results if r["model"] in pop.chaos]},
        })
        if not dry_run:
            body = json.dumps(record, indent=2, default=str).encode()
            for name in (key, f"{prefix}/latest.json"):
                account.deliver(name, lambda name=name: io.put_object(settings.results_bucket, name, body, None))

    return record, account.finish(published, check_id=check_id_for(context), source=COMPONENT_ID, label=LABEL,
                                  cadence_minutes=CADENCE_MINUTES, deep_link=location, notice=notice(unfunded, empty, unknown, groups), record=store)


def live_router(settings: RouterProbeSettings, key: str) -> RouterIO:
    import requests

    from krepis.http_retry import request_with_retry

    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {key}"

    def list_models() -> object:
        resp = request_with_retry(f"{settings.router_url}/v1/models", session=session, timeout=30, label="router /v1/models")
        resp.raise_for_status()
        return json_document(resp.content.decode())

    def serve(model: str) -> tuple[str, int]:
        status, body = ask(settings.router_url, model=model, key=key, timeout=settings.request_timeout_s)
        return classify(status, body), status

    return RouterIO(list_models=list_models, serve=serve)


def main(argv: Sequence[str] | None = None, *, io: HostIO | None = None,
         router: RouterIO | None = None) -> int:
    parser = ArgumentParser(description="Router funded-depth probe.")
    _ = parser.add_argument("--config", type=Path, required=True)
    _ = parser.add_argument("--dry-run", action="store_true", help="ask the models, but do not write, publish or alert")
    args = parser.parse_args(argv)
    start_logging("krepis.router_probes")
    check_io, check_id = None, ""
    try:
        settings = RouterProbeSettings.load(cast(Path, args.config))
        host = io or live_io(settings, "router_funded_depth")
        check_io, check_id = None if args.dry_run else host, check_id_for(settings.exec_context)
        edge = router or live_router(settings, host.get_secret(settings.router_credential_secret))
        return run(settings, host, edge, dry_run=bool(args.dry_run))[1]
    except Exception as exc:  # noqa: BLE001 - nothing can be measured without these
        return Account.refused(logger, "", exc).finish(check_io, check_id=check_id, label=LABEL, cadence_minutes=CADENCE_MINUTES)


if __name__ == "__main__":
    sys.exit(main())
