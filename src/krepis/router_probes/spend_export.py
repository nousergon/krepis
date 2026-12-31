"""Export the router's calls to a runtime-neutral artifact.

:mod:`krepis.router_calls` keeps them in a table of our own. This writes that
table daily as gzipped JSON with an explicit ``schema_version``, under the names
of :data:`SPEND_FIELDS`. No key, key hash or key fragment is in it: a record names
its caller by the key's alias. No text that a caller controls is copied: what it
declares about a call is kept only in the shape of :data:`DECLARED`, and a failed
call's names only when the registry knows them (:func:`known_names`).

Each run grades every UTC day that closed since the last day that was measured
and delivered. A missed, unmeasured or undelivered day is graded again by the
next run until it is :data:`MAX_DAYS` old, and is then reported once as given
up (:class:`Covered`). Per day it owes every call: one is graded only when its
requested name resolves through the generated proxy config, its served model
matches one registry row, that row has a price card and LiteLLM recorded
whether a fallback answered. A failed call that named no model, or one the
router does not offer, is counted in ``rejected_requests``, a finding at
:data:`TRAFFIC_MIN_CALLS` a day. Any other call is ungraded with a reason.
The config is today's, so a served call may have asked for a name removed since:
once a name was last served before the newest graded day, its calls need no route,
and ``calls_of_removed_names`` counts them. One still served stays ungraded.
A day is graded only once the table has a later call (:func:`check_holds`).
The three counts must equal the rows read, and a day with no graded call is
unmeasured. It also owes every group asked for in :data:`TRAFFIC_MIN_CALLS`
calls, graded or not, a finding when callers got errors or mostly a fallback's
answer, and unmeasured when a call does not say which it got; a smaller one is
listed in ``low_traffic``, neither owed nor healthy. A call with a plan's sign-in,
such as Codex and Claude Code make, asks for no model of ours and has no bill: it is only counted, in
``chatgpt_calls`` or ``claude_plan_calls``. One that used tokens but has no model is a finding, and so is one
that was billed all the same, as extra usage past the plan. A model
is a finding when calls were priced $0 against a non-zero card. A consumer and model
whose registry row declares ``prompt_caching`` is a finding when enough answered calls
with input at least its ``cache_min_tokens`` got nothing from the cache, and the day's
``cached_share`` records their share of the input tokens. A day with at least
:data:`TRAFFIC_MIN_CALLS` calls that recorded a scan time owes ``scans:<day>``,
a finding when more than one in 100 scans failed, and its ``scans`` record keeps
their count, failures and p99 and maximum seconds.
:class:`~krepis.router_probes._common.Account` turns that into the check
status and the exit code.

Nothing purges the table, so its rows are read, graded and written one at
a time: only counts, scan times and the compressed file stay in memory.
"""
from __future__ import annotations

import gzip
import hashlib
import io as _io
import json
import logging
import math
import os
import re
import sys
from collections import Counter
from collections.abc import Container, Iterator, Mapping, Sequence
from contextlib import closing, nullcontext
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Literal, NamedTuple, Optional, Protocol, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from krepis.agent_slot.live import atomic_text
from krepis.model_registry import Registry, RegistryMapping, entry_transport, litellm_model
from krepis.safe_arguments import ArgumentParser
from krepis.safe_errors import start_logging

from ._common import (
    Account,
    HostIO,
    Notice,
    Route,
    State,
    Unmeasured,
    checked_dir,
    exclusive,
    live_io,
    load_registry,
    read_state,
    run_stamp,
    wire_routes,
)
from .settings import RouterProbeSettings

logger = logging.getLogger("krepis.router_probes.spend_export")

CHECK_ID = "router-spend-export"
LABEL = "Router spend export"
#: 8: ``cached_share`` records each consumer and model's cached share of its input tokens.
#: 7: ``scan_seconds`` and ``scan_failed`` record the secret scan's time and whether it failed.
#: 6: ``consumer_records``, the settings of each key, are gone: nothing read them.
#: 5: nothing a caller can write. ``end_user`` and ``run_id`` are gone (``trace_id`` joins a call
#: to its run), ``request_id`` is ``request_id_sha256``, ``callsite_id``, ``trace_id`` and ``span_id``
#: are null unless well-formed, and a failed call names only a group, model or provider we know and
#: has no ``call_type`` or ``cache_hit``.
SCHEMA_VERSION = 8
#: Of the findings, these kinds are alerted, though the check stays ``attention``.
NOTICE = Notice(impact="callers in a traffic item got errors or another model than they asked for; "
                       "requests refused because the secret scan did not finish are not served; "
                       "the spend of a zero_priced item is missing from every total; "
                       "an uncached item repeats its prompt with nothing from the cache",
                auto_fix="the router falls back within each group; a missing price has none; "
                         "a scan that ran out of time has none; prompt caching has no fallback",
                action="repair that group's first model, its price in the registry, the secret scan's time limit, "
                       "or the model's prompt caching")
#: Column of the table -> field of the export.
SPEND_FIELDS = {
    "request_id": "request_id_sha256", "call_type": "call_type", "spend_usd": "spend_usd",
    "total_tokens": "tokens_total", "input_tokens": "tokens_prompt", "output_tokens": "tokens_completion",
    "cached_tokens": "tokens_cached", "started_at": "started_at", "ended_at": "ended_at", "model": "model_served",
    "group_asked": "model_group_requested", "fallbacks": "attempted_fallbacks", "provider": "provider",
    "cache_hit": "cache_hit", "status": "status", "app": "consumer", "callsite": "callsite_id", "trace_id": "trace_id",
    "span_id": "span_id", "scan_seconds": "scan_seconds", "scan_failed": "scan_failed",
}
#: What a request may declare about itself, and the one shape each is kept in: words joined into a
#: program name, none long or mixed enough to be a token, and the W3C ids ``krepis.llm`` sends.
_WORD = "[a-z]{1,16}[0-9]{0,3}"
DECLARED = {"callsite_id": re.compile(rf"(?=.{{1,64}}\Z){_WORD}([._:/-]{_WORD})*"),
            "trace_id": re.compile("[0-9a-f]{32}"), "span_id": re.compile("[0-9a-f]{16}")}
#: Fewer calls than this in a day say too little to grade a group, or to call refused names a finding.
TRAFFIC_MIN_CALLS = 10
TRAFFIC_ERROR_SHARE = 0.10
TRAFFIC_FALLBACK_SHARE = 0.50
#: A day is graded once its last calls are written. LiteLLM writes a call when it ends, so this is longer than one may take.
SETTLE = timedelta(hours=1)
#: A closed day is graded, or graded again, until it is this old.
MAX_DAYS = 7
#: LiteLLM's own ``model`` for a request it refused because it named none or one it does not offer.
NOT_OFFERED = "unknown-model"
#: The provider of a call that the router passed on with the caller's own sign-in, as router_calls names it.
CHATGPT, CLAUDE_PLAN = PLANS = "chatgpt", "claude-plan"
#: LiteLLM's name for the model of a request that named none. Codex asks for its list of models that way, at no tokens.
NO_MODEL = "unknown"

Record = dict[str, object]


class Cursor(Protocol):
    def execute(self, sql: str) -> object: ...

    def __iter__(self) -> Iterator[tuple[object, ...]]: ...

    def close(self) -> None: ...


class Connection(Protocol):
    def cursor(self, name: str) -> Cursor:
        """With a *name* the server holds the result, not the driver."""
        ...

    def close(self) -> None: ...


def _jsonable(value: object) -> object:
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None  # JSON has no NaN or infinity
    return value


def copied_until(conn: Connection, table: str) -> datetime:
    """Every call that started before this is in *table*. Each pass of the copy compares all the router's calls, in the
    order of their start, so one that sent this newest call also sent what the router had written until about then; and
    a call is written within SETTLE of its start."""
    with closing(conn.cursor("newest_call")) as cur:
        _ = cur.execute(f"select max(started_at) from {table}")
        newest = cast("datetime | None", next(iter(cur))[0])
    if newest is None:
        raise Unmeasured(f"{table} has no rows")
    return newest.astimezone(timezone.utc) - SETTLE


def _scan_seconds(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
        return float(value)
    return None


def spend_records(conn: Connection, table: str) -> Iterator[Record]:
    """Every row of *table* under the export's names, as the server sends it."""
    with closing(conn.cursor("spend_export")) as cur:
        _ = cur.execute(f"select {', '.join(SPEND_FIELDS)} from {table}")
        for row in cur:
            rec: Record = dict(zip(SPEND_FIELDS.values(), map(_jsonable, row), strict=True))
            for field, shape in DECLARED.items():
                if not (isinstance(value := rec[field], str) and shape.fullmatch(value)):
                    rec[field] = None
            if rec["tokens_cached"] is None:
                del rec["tokens_cached"]
            rec["scan_seconds"] = _scan_seconds(rec["scan_seconds"])
            # A caller can choose it. A digest still tells rows apart, and its prefix keeps it from being the
            # stored hash of a key sent there.
            rec["request_id_sha256"] = hashlib.sha256(f"request_id:{rec['request_id_sha256']}".encode()).hexdigest()
            yield rec


Count = Annotated[int, Field(ge=0)]


class Call(BaseModel):
    """The fields of a spend record the grades need; a record without them cannot be graded."""

    model_config = ConfigDict(strict=True, frozen=True)

    status: Literal["success", "failure"]
    model_group_requested: str
    model_served: str
    attempted_fallbacks: Optional[Count]
    spend_usd: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    tokens_prompt: Count
    tokens_completion: Count
    cache_hit: object = None


class Card(NamedTuple):
    """One LiteLLM string, its price and its prompt-caching minimum; ``None`` when no row prices it or two rows disagree."""

    model: str
    usd_per_1m: tuple[float, float] | None
    prompt_caching: bool = False
    cache_min_tokens: int | None = None


class ServedModels:
    """The one matcher from what a spend row says served a call to a registry row: the
    LiteLLM string, or its unique bare name without the provider and optional ``responses/`` prefixes."""

    def __init__(self, registry: Registry) -> None:
        prices: dict[str, set[tuple[float, float] | None]] = {}
        caching: dict[str, list[tuple[bool, int | None]]] = {}
        for row in registry.models.values():
            if entry_transport(row) == "api":
                model = litellm_model(row).lower()
                price = row.get("cost_per_1m_input"), row.get("cost_per_1m_output")
                prices.setdefault(model, set()).add(
                    None if None in price else cast("tuple[float, float]", price))
                caps: RegistryMapping = row.get("capabilities") or {}
                minimum = caps.get("cache_min_tokens")
                minimum = minimum if isinstance(minimum, int) and not isinstance(minimum, bool) and minimum > 0 else None
                caching.setdefault(model, []).append((caps.get("prompt_caching") is True, minimum))
        self._cards: dict[str, Card] = {}
        for model, price in prices.items():
            cap_rows = caching.get(model, [])
            prompt_caching = bool(cap_rows) and all(flag for flag, _ in cap_rows)
            minima = [value for flag, value in cap_rows if flag]
            known = [value for value in minima if value is not None]
            minimum = max(known) if minima and len(known) == len(minima) else None
            self._cards[model] = Card(model, next(iter(price)) if len(price) == 1 else None,
                                      prompt_caching, minimum)
        self.providers = {model.partition("/")[0] for model in prices}
        self._bare: dict[str, list[Card]] = {}
        for model, card in self._cards.items():
            bare = model.partition("/")[2].removeprefix("responses/")
            self._bare.setdefault(bare, []).append(card)

    def match(self, served: str) -> Card | None:
        bare = self._bare.get(served.lower(), [])
        return self._cards.get(served.lower()) or (bare[0] if len(bare) == 1 else None)


def known_names(r: Record, routes: Mapping[str, Route], models: ServedModels) -> None:
    """Keep on a call that was not served only names we know. LiteLLM 1.114.2 builds such a row from
    the request body and headers, so a caller can write any of these five fields; a served one gets
    them from the route that answered. The name such a call asked for is also in ``model``, so when the
    group is a name that the caller made up, an offered one there counts."""
    if r["status"] == "success":
        return
    group, served = str(r["model_group_requested"] or ""), str(r["model_served"] or "")
    if group not in routes and served in routes:
        group, served = served, ""
    r["model_group_requested"] = group if not group or group in routes else NOT_OFFERED
    r["model_served"] = served if not served or models.match(served) else NOT_OFFERED
    r["provider"] = r["provider"] if r["provider"] in models.providers | {*PLANS} else None
    r["call_type"] = r["cache_hit"] = None


def ungraded(call: Call, models: ServedModels) -> str | None:
    """Why this call cannot be graded, whatever name it asked for, or None."""
    if call.status == "failure":
        return None
    if call.attempted_fallbacks is None:
        return "served without saying whether by a fallback"
    card = models.match(call.model_served)
    if card is None:
        return "served by a model no registry row matches"
    return None if card.usd_per_1m else "served by a model with no single price card"


class Day:
    """One closed day's calls, counted as they are read."""

    def __init__(self, day: date, probe_consumer: Optional[str] = None, uncached_calls: int = 20) -> None:
        self.day = day
        self.probe_consumer = probe_consumer
        self.uncached_calls = uncached_calls
        self.read = self.graded = self.rejected = self.nameless = self.probe_calls = 0
        self.plans: Counter[str] = Counter()
        self.extra_usage: list[float] = []
        self.reasons: Counter[str] = Counter()
        #: Calls that could be graded, but asked for a name the config does not have; by that name.
        self.unrouted: Counter[str] = Counter()
        self.removed = 0
        self.groups: dict[str, Counter[str]] = {}
        self.probe_groups: set[str] = set()
        self.chaos: set[str] = set()
        self.zero: dict[str, Counter[str]] = {}
        #: Consumer -> model -> calls, input tokens, reported cached tokens and calls that reported none.
        self.cache: dict[str, dict[str, Counter[str]]] = {}
        self.scan_times: list[float] = []
        self.scan_failed = 0

    def add(self, r: Mapping[str, object], routes: Mapping[str, Route], models: ServedModels) -> None:
        if (seconds := _scan_seconds(r.get("scan_seconds"))) is not None:
            self.scan_times.append(seconds)
            if r.get("scan_failed") is True:
                self.scan_failed += 1
        if r["provider"] in PLANS:
            self.plans[str(r["provider"])] += 1
            if isinstance(spend := r["spend_usd"], (int, float)) and spend > 0:
                self.extra_usage.append(spend)
            self.nameless += r["status"] == "success" and r["model_served"] in {NO_MODEL, "", None} and bool(r["tokens_total"])
            return
        self._cache(r, models)
        self.read += 1
        route = routes.get(str(r["model_group_requested"]))
        if route:
            if self.probe_consumer is not None and r.get("consumer") == self.probe_consumer:
                self.probe_calls += 1
                self.probe_groups.add(route.group)
            else:
                self._traffic(route, r)
        try:
            c = Call.model_validate(r)
        except ValidationError as exc:
            self.reasons["without a usable " + ", ".join(sorted({str(e["loc"][0]) for e in exc.errors()}))] += 1
            return
        if c.status == "failure" and c.model_group_requested not in routes:
            self.rejected += 1
            return
        why = ungraded(c, models)
        if why:
            self.reasons[why] += 1
            return
        if c.model_group_requested in routes:
            self.graded += 1
        else:
            self.unrouted[c.model_group_requested] += 1
        if c.status == "failure":
            return
        card = cast(Card, models.match(c.model_served))
        usd_in, usd_out = cast("tuple[float, float]", card.usd_per_1m)
        if c.spend_usd == 0 and str(c.cache_hit).lower() != "true" and usd_in * c.tokens_prompt + usd_out * c.tokens_completion > 0:
            self.zero.setdefault(card.model, Counter()).update(calls=1, tokens=c.tokens_prompt + c.tokens_completion)

    def settle(self, removed: Container[str]) -> None:
        """Every call is read: grade those that asked for a *removed* name."""
        self.removed = sum(calls for name, calls in self.unrouted.items() if name in removed)
        self.graded += self.removed
        if left := self.unrouted.total() - self.removed:
            self.reasons["requested a name the proxy config does not have"] += left

    def _cache(self, r: Mapping[str, object], models: ServedModels) -> None:
        """Count an answered call whose model declares prompt caching, if its input clears the row's minimum."""
        consumer = r.get("consumer")
        if not isinstance(consumer, str) or not consumer:
            return
        if self.probe_consumer is not None and consumer == self.probe_consumer:
            return
        if r.get("status") != "success":
            return
        card = models.match(str(r.get("model_served") or ""))
        if card is None or not card.prompt_caching or card.cache_min_tokens is None:
            return
        input_tokens = r.get("tokens_prompt")
        if (not isinstance(input_tokens, int) or isinstance(input_tokens, bool)
                or input_tokens < card.cache_min_tokens):
            return
        seen = self.cache.setdefault(consumer, {}).setdefault(card.model, Counter())
        seen["calls"] += 1
        seen["input"] += input_tokens
        cached = r.get("tokens_cached")
        if isinstance(cached, int) and not isinstance(cached, bool) and cached >= 0:
            seen["cached"] += cached
        else:
            seen["unreported"] += 1

    def _traffic(self, route: Route, r: Mapping[str, object]) -> None:
        """What its caller got, whether or not the call can be priced: a share of the priced ones alone is not true."""
        seen = self.groups.setdefault(route.group, Counter())
        seen["calls"] += 1
        if route.chaos:
            self.chaos.add(route.group)
        if r["status"] == "failure":
            seen["failed"] += 1
        elif r["status"] == "success" and r["attempted_fallbacks"] is not None:
            seen["by_fallback"] += bool(r["attempted_fallbacks"])
        else:
            seen["unknown"] += 1


def grade_day(account: Account, d: Day) -> Record:
    """Owe and end one closed day: its calls, its scans, each group they asked for, and any model priced $0."""
    day, groups = d.day, d.groups
    account.tally(f"calls:{day}", read=d.read, graded=d.graded, ungraded=d.reasons, refused=d.rejected)
    times = sorted(d.scan_times)
    calls = len(times)
    scans: Record = {"calls": calls, "failed": d.scan_failed, "p99_seconds": None, "max_seconds": None}
    if times:
        rank = (99 * calls + 99) // 100
        scans["p99_seconds"], scans["max_seconds"] = times[rank - 1], times[-1]
    if calls >= TRAFFIC_MIN_CALLS:
        item = f"scans:{day}"
        account.owe(item)
        if d.scan_failed * 100 > calls:
            account.find(item, f"{d.scan_failed} of {calls} requests were refused because the secret scan "
                               f"did not finish; 99 of 100 scans took {scans['p99_seconds']} s", condition="scans")
        else:
            account.ok(item)
    if d.rejected >= TRAFFIC_MIN_CALLS:  # more than a typo: a consumer may depend on a dropped group
        account.owe(f"not_offered:{day}")
        account.find(f"not_offered:{day}", f"{d.rejected} calls refused: no model name, or one the router does not offer")
    if d.nameless:
        account.owe(f"no_model:{day}")
        account.find(f"no_model:{day}", f"{d.nameless} calls of a plan used tokens, and the router kept no model for them",
                     condition="no_model")
    if d.extra_usage:
        account.owe(f"extra_usage:{day}")
        account.find(f"extra_usage:{day}", f"{len(d.extra_usage)} calls of a plan were billed as extra usage: ${sum(d.extra_usage):.2f}",
                     condition="extra_usage")
    low = {g: dict(seen) for g, seen in sorted(groups.items()) if seen["calls"] < TRAFFIC_MIN_CALLS}
    for group, seen in sorted(groups.items()):
        if group in low:
            continue
        item, served = f"traffic:{group}:{day}", seen["calls"] - seen["failed"]
        account.owe(item)
        if group in d.chaos:
            account.ok(item)
        # True whatever a call of unknown outcome did: that counts here as served by the group's first model.
        elif (seen["failed"] >= TRAFFIC_ERROR_SHARE * seen["calls"]
              or seen["by_fallback"] > TRAFFIC_FALLBACK_SHARE * served):
            account.find(item, f"{seen['failed']} of {seen['calls']} calls failed; "
                               f"a fallback answered {seen['by_fallback']} of {served}", condition=f"traffic:{group}")
        elif seen["unknown"]:
            account.unmeasured(item, f"{seen['unknown']} of {seen['calls']} calls do not say whether they failed or a fallback answered")
        else:
            account.ok(item)
    for model, seen in sorted(d.zero.items()):
        account.owe(f"zero_priced:{model}:{day}")
        account.find(f"zero_priced:{model}:{day}", f"{seen['calls']} calls, {seen['tokens']} tokens at $0 against a non-zero card",
                     condition=f"zero_priced:{model}")
    cached_share: dict[str, dict[str, float | None]] = {}
    for consumer, by_model in sorted(d.cache.items()):
        cached_share[consumer] = {}
        for model, seen in sorted(by_model.items()):
            unknown = seen["unreported"] > 0
            share = None if unknown else (
                min(1.0, seen["cached"] / seen["input"]) if seen["input"] else 0.0)
            cached_share[consumer][model] = share
            if not unknown and seen["calls"] >= d.uncached_calls and seen["cached"] == 0:
                item = f"uncached:{consumer}:{model}:{day}"
                account.owe(item)
                account.find(item, f"{seen['calls']:,} calls, {seen['input']:,} input tokens, none from the cache",
                             condition=f"uncached:{consumer}:{model}")
    return {"day": str(day), "calls_read": d.read, "calls_graded": d.graded, "calls_ungraded": dict(d.reasons),
            "calls_of_removed_names": d.removed, "rejected_requests": d.rejected, "chatgpt_calls": d.plans[CHATGPT],
            "claude_plan_calls": d.plans[CLAUDE_PLAN], "plan_calls_billed": len(d.extra_usage),
            "probe_calls": d.probe_calls, "scans": scans,
            "groups": {g: dict(seen) for g, seen in sorted(groups.items()) if g not in low}, "low_traffic": low,
            "zero_priced": {m: dict(seen) for m, seen in sorted(d.zero.items())},
            "cached_share": cached_share}


class Covered(State):
    """``covered_through``: what the last delivered run left to do."""

    #: The last day settled, measured or given up, before that run and after it.
    since: date
    through: date
    #: The last closed day that run saw. A second run for it starts from ``since`` again,
    #: so it reports the same days.
    closed: date


def read_covered(path: Path, now: datetime) -> tuple[Covered, date]:
    """Where this run starts, and the last closed day. With no file it starts at that day."""
    closed = (now.astimezone(timezone.utc) - SETTLE).date() - timedelta(days=1)
    before = closed - timedelta(days=1)
    if not path.exists():
        return Covered(since=before, through=before, closed=closed), closed
    covered = read_state(path, Covered)
    if not covered.since <= covered.through <= covered.closed <= closed:
        raise Unmeasured(f"state file {path.name} has days out of order or not closed yet")
    return covered, closed


class Grades:
    """The closed days a run owes, counted as their calls are read."""

    def __init__(self, days: Sequence[date], registry: Registry, routes: Mapping[str, Route], models: ServedModels,
                 probe_consumer: Optional[str] = None, uncached_calls: int = 20) -> None:
        self.days = {day: Day(day, probe_consumer, uncached_calls) for day in days}
        self.registry, self.routes, self.models = registry, routes, models
        #: The last day each name without a route was served, over the whole table.
        self.last_served: dict[str, date] = {}

    def add(self, r: Mapping[str, object]) -> None:
        day = datetime.fromisoformat(str(r["started_at"])).date()
        name = str(r["model_group_requested"])
        if r["status"] == "success" and name not in self.routes and r["provider"] not in PLANS:
            self.last_served[name] = max(day, self.last_served.get(name, day))
        if day in self.days:
            self.days[day].add(r, self.routes, self.models)

    def close(self, account: Account) -> list[Record]:
        removed = {name for name, last in self.last_served.items() if last < max(self.days, default=last)}
        graded: list[Record] = []
        for d in self.days.values():
            d.settle(removed)
            record = grade_day(account, d)
            # The probe also asks for model IDs that are groups of their own.
            record["groups_without_calls"] = sorted((set(self.registry.groups) | d.probe_groups) - d.groups.keys())
            graded.append(record)
        return graded


def _dumps(value: object) -> str:
    return json.dumps(value, separators=(",", ":"), default=str)


def run(settings: RouterProbeSettings, io: HostIO, *, dry_run: bool, now: datetime | None = None) -> int:
    now = now or datetime.now(timezone.utc)
    run_id = f"{settings.exec_context}/{run_stamp(now)}"
    published = None if dry_run else io
    try:
        account = Account(logger, run_id)
        state = checked_dir(settings.state_dir / "spend", {os.geteuid()}) / "covered_through"
        covered, closed = read_covered(state, now)
        since = covered.since if covered.closed == closed else covered.through
        start = max(since + timedelta(days=1), closed - timedelta(days=MAX_DAYS - 1))
        days = [start + timedelta(days=n) for n in range((closed - start).days + 1)]
        if not dry_run and not state.exists():  # so that a first run that fails still owes its day
            atomic_text(state, covered.model_dump_json())
        registry = load_registry(settings)
        routes, models = wire_routes(registry), ServedModels(registry)
        body = _io.BytesIO()
        with closing(cast(Connection, io.connect())) as conn, gzip.GzipFile(fileobj=body, mode="wb", mtime=0) as gz:
            until = copied_until(conn, settings.router_calls_table)
            grades = Grades([day for day in days if day < until.date()], registry, routes, models,
                            settings.probe_consumer, settings.uncached_calls)
            head = {"schema_version": SCHEMA_VERSION, "exported_at": now.isoformat(),
                    "source": {"runtime": "litellm", "field_maps": "krepis.router_probes.spend_export"}}
            opening = _dumps(head)[:-1] + ',"spend_records":['
            for r in spend_records(conn, settings.router_calls_table):
                known_names(r, routes, models)
                grades.add(r)
                _ = gz.write((opening + _dumps(r)).encode())
                opening = ","
            graded = grades.close(account)
            for day in days:
                if day not in grades.days:
                    account.owe(f"calls:{day}")
                    account.unmeasured(f"calls:{day}", f"{settings.router_calls_table} may lack calls of {day}: its copy is behind")
            given_up = (start - since).days - 1
            if given_up:
                account.owe("days given up")
                account.unmeasured("days given up", f"{since + timedelta(days=1)} to {start - timedelta(days=1)}, "
                                                    f"not measured within {MAX_DAYS} days")
            tail = {"days": graded, "coverage": account.coverage}
            _ = gz.write(("]," + _dumps(tail)[1:]).encode())
    except Exception as exc:  # noqa: BLE001 - reported as unmeasurable, never as an empty store
        return Account.refused(logger, run_id, exc).finish(published, check_id=CHECK_ID, label=LABEL)
    key = f"{settings.spend_export_prefix}/{now:%Y/%m/%d}/router-spend-{run_stamp(now)}.json.gz"
    if not dry_run:
        account.deliver("export", lambda: io.put_object(settings.results_bucket, key, body.getvalue(), "gzip"))
    code = account.finish(published, check_id=CHECK_ID, label=LABEL, deep_link=f"s3://{settings.results_bucket}/{key}",
                          extra={"days": graded}, notice=NOTICE)
    if account.delivered:
        unmeasured = next((day for day in days if not account.measured(f"calls:{day}")), closed + timedelta(days=1))
        atomic_text(state, Covered(since=since, through=unmeasured - timedelta(days=1), closed=closed).model_dump_json())
    return code


def main(argv: Sequence[str] | None = None, *, io: HostIO | None = None) -> int:
    parser = ArgumentParser(description="Router spend export.")
    _ = parser.add_argument("--config", type=Path, required=True)
    _ = parser.add_argument("--dry-run", action="store_true", help="read and grade only: no export, state or check")
    args = parser.parse_args(argv)
    start_logging("krepis.router_probes")
    check_io: HostIO | None = None
    try:
        settings = RouterProbeSettings.load(cast(Path, args.config))
        host = io or live_io(settings, "router_spend_export")
        check_io = None if args.dry_run else host
        with nullcontext() if args.dry_run else exclusive(checked_dir(settings.state_dir / "spend", {os.geteuid()})):
            return run(settings, host, dry_run=bool(args.dry_run))
    except Exception as exc:  # noqa: BLE001 - no settings, no state directory, or its lock or file failed
        return Account.refused(logger, "", exc).finish(check_io, check_id=CHECK_ID, label=LABEL)


if __name__ == "__main__":
    sys.exit(main())
