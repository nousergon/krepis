"""Export the router's spend and key metadata to a runtime-neutral artifact.

The router runtime (LiteLLM) keeps spend history and per-consumer keys in its
own Postgres tables. They are fleet facts that happen to be stored by the
runtime, so this writes them daily as gzipped JSON with an explicit
``schema_version`` and field names of our choosing (:data:`SPEND_FIELDS`,
:data:`TOKEN_FIELDS`), not a ``pg_dump`` and not LiteLLM's column names: a
runtime swap re-points those maps and every field keeps its meaning. No key,
key hash or key fragment is selected: a spend row names its caller by the
key's alias. No text that a caller controls is copied: what it declares about a
call is kept only in the shape of :data:`DECLARED`, and a failed call's names
only when the registry knows them (:func:`known_names`). A mapped column that
disappears from the live schema is reported, not silently dropped.

Each run grades every UTC day that closed since the last day that was measured
and delivered. A missed, unmeasured or undelivered day is graded again by the
next run until it is :data:`MAX_DAYS` old, and is then reported once as given
up (:class:`Covered`). Per day it owes every call: one is graded only when its
requested name resolves through the generated proxy config, its served model
matches one registry row, that row has a price card and LiteLLM recorded
whether a fallback answered. A failed call that named no model, or one the
router does not offer, is counted in ``rejected_requests``, a finding at
:data:`TRAFFIC_MIN_CALLS` a day. Any other call is ungraded with a reason.
The three counts must equal the rows read, and a day with no graded call is
unmeasured. It also owes every group asked for in :data:`TRAFFIC_MIN_CALLS`
calls, graded or not, a finding when callers got errors or mostly a fallback's
answer, and unmeasured when a call does not say which it got; a smaller one is
listed in ``low_traffic``, neither owed nor healthy. A call with a ChatGPT sign-in,
such as Codex makes, asks for no model of ours and has no bill: it is only counted, in
``chatgpt_calls``. A model
is a finding when calls were priced $0 against a non-zero card.
:class:`~krepis.router_probes._common.Account` turns that into the check
status and the exit code.

Nothing purges the spend table, so its rows are read, graded and written one at
a time: only counts and the compressed file stay in memory.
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
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing, nullcontext
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal, NamedTuple, Optional, Protocol, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from krepis.agent_slot.live import atomic_text
from krepis.model_registry import Registry, entry_transport, litellm_model
from krepis.safe_arguments import ArgumentParser
from krepis.safe_errors import start_logging
from krepis.strict_config import json_document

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
#: 5: nothing a caller can write. ``end_user`` and ``run_id`` are gone (``trace_id`` joins a call
#: to its run), ``request_id`` is ``request_id_sha256``, ``callsite_id``, ``trace_id`` and ``span_id``
#: are null unless well-formed, and a failed call names only a group, model or provider we know and
#: has no ``call_type`` or ``cache_hit``.
#: 6: ``scan_seconds`` and ``scan_failed`` record the secret scan's time and whether it failed.
SCHEMA_VERSION = 6
#: Of the findings, these two kinds are alerted, though the check stays ``attention``.
NOTICE = Notice(impact="callers in a traffic item got errors or another model than they asked for; "
                       "the spend of a zero_priced item is missing from every total; "
                       "callers in a scans item were refused because the secret scan did not finish",
                auto_fix="the router falls back within each group; a missing price has none; "
                         "a scan past its time limit has none",
                action="repair that group's first model, or its price in the registry; "
                       "for scans, raise the time limit or repair the scanner")
SPEND_TABLE = "LiteLLM_SpendLogs"
TOKEN_TABLE = "LiteLLM_VerificationToken"
#: LiteLLM column -> our field. Their schema is theirs to change; ours is the contract.
SPEND_FIELDS = {
    "request_id": "request_id_sha256", "call_type": "call_type",
    "spend": "spend_usd", "total_tokens": "tokens_total", "prompt_tokens": "tokens_prompt",
    "completion_tokens": "tokens_completion", "startTime": "started_at", "endTime": "ended_at",
    "model": "model_served", "model_group": "model_group_requested", "custom_llm_provider": "provider",
    "cache_hit": "cache_hit", "status": "status",
}
#: Key metadata only: never ``token`` (the key's hash) or ``key_name`` (its last characters).
TOKEN_FIELDS = {
    "key_alias": "consumer", "spend": "spend_usd", "max_budget": "max_budget_usd",
    "tpm_limit": "tpm_limit", "rpm_limit": "rpm_limit", "budget_duration": "budget_duration",
    "created_at": "created_at", "expires": "expires_at",
}
#: Read for attribution, never copied: an allowlist of keys inside them is.
ATTRIBUTION_COLUMNS = ("metadata", "request_tags")
#: What a request may declare about itself, and the one shape each is kept in: words joined into a
#: program name, none long or mixed enough to be a token, and the W3C ids ``krepis.llm`` sends.
_WORD = "[a-z]{1,16}[0-9]{0,3}"
DECLARED = {"callsite_id": re.compile(rf"(?=.{{1,64}}\Z){_WORD}([._:/-]{_WORD})*"),
            "trace_id": re.compile("[0-9a-f]{32}"), "span_id": re.compile("[0-9a-f]{16}")}
CALLSITE_TAG = "callsite:"
#: Fewer calls than this in a day say too little to grade a group, or to call refused names a finding.
TRAFFIC_MIN_CALLS = 10
TRAFFIC_ERROR_SHARE = 0.10
TRAFFIC_FALLBACK_SHARE = 0.50
#: A day is graded once its last calls have had time to be written.
SETTLE = timedelta(hours=1)
#: A closed day is graded, or graded again, until it is this old.
MAX_DAYS = 7
#: LiteLLM's own ``model`` for a request it refused because it named none or one it does not offer.
NOT_OFFERED = "unknown-model"
#: LiteLLM's provider for a call that it passed on with the caller's own ChatGPT sign-in.
CHATGPT = "chatgpt"

Record = dict[str, object]


class Cursor(Protocol):
    def execute(self, sql: str, params: Sequence[object] | None = ...) -> object: ...

    def __iter__(self) -> Iterator[tuple[object, ...]]: ...

    def close(self) -> None: ...


class Connection(Protocol):
    def cursor(self, name: str | None = ...) -> Cursor:
        """Without a *name*, the driver holds the whole result; with one, the server does."""
        ...

    def close(self) -> None: ...


def _json(value: object) -> object:
    if isinstance(value, str):
        try:
            return json_document(value)
        except ValueError:
            return None
    return value


def _mapping(value: object) -> Mapping[str, object]:
    parsed = _json(value)
    return cast("Mapping[str, object]", parsed) if isinstance(parsed, dict) else {}


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _declared(field: str, value: object) -> str | None:
    return value if isinstance(value, str) and DECLARED[field].fullmatch(value) else None


def _scan_seconds(value: object) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    # Not math.isfinite: it raises on an integer too large for a float, which a caller can send.
    return value if 0 <= value <= sys.float_info.max else None


def attribution(metadata: object, request_tags: object) -> Record:
    """The key alias the router recorded, and the call site and trace the request
    declared; ``None`` per field it did not send in its shape."""
    declared = _mapping(_mapping(metadata).get("spend_logs_metadata"))
    out: Record = {f: _declared(f, declared.get(f)) for f in DECLARED}
    out["consumer"] = _text(_mapping(metadata).get("user_api_key_alias"))
    out["scan_seconds"] = _scan_seconds(declared.get("scan_seconds"))
    failed = declared.get("scan_failed")
    out["scan_failed"] = failed if isinstance(failed, bool) else None
    tags = _json(request_tags)
    if out["callsite_id"] is None and isinstance(tags, list):
        out["callsite_id"] = next((_declared("callsite_id", t[len(CALLSITE_TAG):]) for t in cast("list[object]", tags)
                                   if isinstance(t, str) and t.startswith(CALLSITE_TAG)), None)
    return out


def cached_tokens(metadata: object) -> int | None:
    """Provider prompt-cache read tokens (OpenAI or Anthropic usage shape), or None."""
    usage = _mapping(_mapping(metadata).get("usage_object"))
    for value in (_mapping(usage.get("prompt_tokens_details")).get("cached_tokens"), usage.get("cache_read_input_tokens")):
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def _jsonable(value: object) -> object:
    if isinstance(value, datetime):
        # LiteLLM's timestamps carry no zone and are UTC.
        return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).astimezone(timezone.utc).isoformat()
    if isinstance(value, (float, Decimal)):
        return float(value) if math.isfinite(value) else None  # JSON has no NaN or infinity
    return value


def export_table(conn: Connection, table: str, fields: Mapping[str, str],
                 attribution_columns: Sequence[str] = (), *, empty_ok: bool = False) -> Iterator[Record]:
    """Every row of *table* under our field names, as the server sends it. Raises :class:`Unmeasured` for
    an absent table, a mapped column the live schema no longer has or, unless *empty_ok*, an empty table."""
    with closing(conn.cursor()) as cur:
        _ = cur.execute("select column_name from information_schema.columns "
                        "where table_schema = 'public' and table_name = %s", (table,))
        present = {str(r[0]) for r in cur}
    if not present:
        raise Unmeasured(f"{table} does not exist")
    missing = sorted((set(fields) | set(attribution_columns)) - present)
    if missing:
        raise Unmeasured(f"{table}: mapped columns absent from the live schema: {', '.join(missing)}")
    columns = [*fields, *attribution_columns]
    with closing(conn.cursor(f"export_{table}")) as cur:
        _ = cur.execute("select " + ", ".join(f'"{c}"' for c in columns) + f' from "{table}"')
        empty = True
        for row in cur:
            empty = False
            values = dict(zip(columns, row))
            rec: Record = {}
            if attribution_columns:
                rec.update(attribution(values["metadata"], values["request_tags"]))
                metadata = _mapping(values["metadata"])
                fallbacks = metadata.get("attempted_fallbacks")
                rec["attempted_fallbacks"] = fallbacks if type(fallbacks) is int and fallbacks >= 0 else None
                # LiteLLM overwrites ``model_group`` with the group that answered; what the caller asked for
                # is in its metadata. A call refused before routing has neither, and no fallback.
                asked = _text(metadata.get("original_model_group"))
                if asked or fallbacks:
                    values["model_group"] = asked
                cached = cached_tokens(metadata)
                if cached is not None:
                    rec["tokens_cached"] = cached
                # A caller sets it with a header when no answer brings one. A digest still tells rows apart,
                # and its prefix keeps it from being the stored hash of a key sent there.
                values["request_id"] = hashlib.sha256(f"request_id:{values['request_id']}".encode()).hexdigest()
            for column, name in fields.items():
                rec[name] = _jsonable(values[column])
            yield rec
        if empty and not empty_ok:
            raise Unmeasured(f"{table} has no rows")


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
    """One LiteLLM string and its price; ``None`` when no row prices it or two rows disagree."""

    model: str
    usd_per_1m: tuple[float, float] | None


class ServedModels:
    """The one matcher from what a spend row says served a call to a registry row: the
    LiteLLM string, or that string without its provider prefix when only one has it."""

    def __init__(self, registry: Registry) -> None:
        prices: dict[str, set[tuple[float, float] | None]] = {}
        for row in registry.models.values():
            if entry_transport(row) == "api":
                price = row.get("cost_per_1m_input"), row.get("cost_per_1m_output")
                prices.setdefault(litellm_model(row).lower(), set()).add(
                    None if None in price else cast("tuple[float, float]", price))
        self._cards = {m: Card(m, next(iter(p)) if len(p) == 1 else None) for m, p in prices.items()}
        self.providers = {model.partition("/")[0] for model in prices}
        self._bare: dict[str, list[Card]] = {}
        for model, card in self._cards.items():
            self._bare.setdefault(model.partition("/")[2], []).append(card)

    def match(self, served: str) -> Card | None:
        bare = self._bare.get(served.lower(), [])
        return self._cards.get(served.lower()) or (bare[0] if len(bare) == 1 else None)


def known_names(r: Record, routes: Mapping[str, Route], models: ServedModels) -> None:
    """Keep on a call that was not served only names we know. LiteLLM 1.114.2 builds such a row from
    the request body and headers, so a caller can write any of these five fields; a served one gets
    them from the route that answered.

    It also leaves ``model_group`` blank on a call it refused before routing (a spent budget, a
    malformed request) and puts the requested name in ``model``; an offered one goes to our field for it."""
    if r["status"] == "success":
        return
    group, served = str(r["model_group_requested"] or ""), str(r["model_served"] or "")
    if group not in routes and served in routes:
        group, served = served, ""
    r["model_group_requested"] = group if not group or group in routes else NOT_OFFERED
    r["model_served"] = served if not served or models.match(served) else NOT_OFFERED
    r["provider"] = r["provider"] if r["provider"] in models.providers | {CHATGPT} else None
    r["call_type"] = r["cache_hit"] = None


def ungraded(call: Call, routes: Mapping[str, Route], models: ServedModels) -> str | None:
    """Why this call cannot be graded, or None."""
    if call.model_group_requested not in routes:
        return "requested a name the proxy config does not have"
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

    def __init__(self, day: date) -> None:
        self.day = day
        self.read = self.graded = self.rejected = self.chatgpt = 0
        self.reasons: Counter[str] = Counter()
        self.groups: dict[str, Counter[str]] = {}
        self.chaos: set[str] = set()
        self.zero: dict[str, Counter[str]] = {}
        self.scan_times: list[int | float] = []
        self.scan_failed = 0

    def add(self, r: Mapping[str, object], routes: Mapping[str, Route], models: ServedModels) -> None:
        seconds = _scan_seconds(r.get("scan_seconds"))
        if seconds is not None:
            self.scan_times.append(seconds)
            if r.get("scan_failed") is True:
                self.scan_failed += 1
        if r["provider"] == CHATGPT:
            self.chatgpt += 1
            return
        self.read += 1
        route = routes.get(str(r["model_group_requested"]))
        if route:
            self._traffic(route, r)
        try:
            c = Call.model_validate(r)
        except ValidationError as exc:
            self.reasons["without a usable " + ", ".join(sorted({str(e["loc"][0]) for e in exc.errors()}))] += 1
            return
        if c.status == "failure" and c.model_group_requested not in routes:
            self.rejected += 1
            return
        why = ungraded(c, routes, models)
        if why:
            self.reasons[why] += 1
            return
        self.graded += 1
        if c.status == "failure":
            return
        card = cast(Card, models.match(c.model_served))
        usd_in, usd_out = cast("tuple[float, float]", card.usd_per_1m)
        if c.spend_usd == 0 and str(c.cache_hit).lower() != "true" and usd_in * c.tokens_prompt + usd_out * c.tokens_completion > 0:
            self.zero.setdefault(card.model, Counter()).update(calls=1, tokens=c.tokens_prompt + c.tokens_completion)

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


def _nearest_rank(values: Sequence[int | float], percentile: int) -> int | float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile / 100 * len(ordered)))
    return ordered[rank - 1]


def grade_day(account: Account, d: Day) -> Record:
    """Owe and end one closed day: its calls, each group they asked for, and any model priced $0."""
    day, groups = d.day, d.groups
    account.tally(f"calls:{day}", read=d.read, graded=d.graded, ungraded=d.reasons, refused=d.rejected)
    if d.rejected >= TRAFFIC_MIN_CALLS:  # more than a typo: a consumer may depend on a dropped group
        account.owe(f"not_offered:{day}")
        account.find(f"not_offered:{day}", f"{d.rejected} calls refused: no model name, or one the router does not offer")
    scan_calls, scan_p99 = len(d.scan_times), _nearest_rank(d.scan_times, 99)
    scans = {"calls": scan_calls, "failed": d.scan_failed, "p99_seconds": scan_p99,
             "max_seconds": max(d.scan_times) if d.scan_times else None}
    if scan_calls >= TRAFFIC_MIN_CALLS:
        item = f"scans:{day}"
        account.owe(item)
        if d.scan_failed * 100 > scan_calls:
            account.find(item, f"{d.scan_failed} of {scan_calls} requests were refused because the secret scan did not finish; "
                               f"99 of 100 scans took {scan_p99} s", condition="scans")
        else:
            account.ok(item)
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
    return {"day": str(day), "calls_read": d.read, "calls_graded": d.graded, "calls_ungraded": dict(d.reasons),
            "rejected_requests": d.rejected, "chatgpt_calls": d.chatgpt, "scans": scans,
            "groups": {g: dict(seen) for g, seen in sorted(groups.items()) if g not in low}, "low_traffic": low,
            "zero_priced": {m: dict(seen) for m, seen in sorted(d.zero.items())}}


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

    def __init__(self, days: Sequence[date], registry: Registry, routes: Mapping[str, Route], models: ServedModels) -> None:
        self.days = {day: Day(day) for day in days}
        self.registry, self.routes, self.models = registry, routes, models
        self.undated = 0

    def add(self, r: Mapping[str, object]) -> None:
        try:
            day = datetime.fromisoformat(str(r["started_at"])).date()
        except ValueError:
            self.undated += 1
            return
        if day in self.days:
            self.days[day].add(r, self.routes, self.models)

    def close(self, account: Account) -> list[Record]:
        if self.undated:
            account.tally("calls:undated", read=self.undated, graded=0, ungraded={"without a usable started_at": self.undated})
        graded = [grade_day(account, day) for day in self.days.values()]
        # Nothing is owed for a group nobody called, but the check says which they were.
        return [{**d, "groups_without_calls": sorted(
            set(self.registry.groups) - set(cast(Record, d["groups"])) - set(cast(Record, d["low_traffic"])))} for d in graded]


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
        grades = Grades(days, registry, routes, models)
        body = _io.BytesIO()
        with closing(cast(Connection, io.connect())) as conn, gzip.GzipFile(fileobj=body, mode="wb", mtime=0) as gz:
            head = {"schema_version": SCHEMA_VERSION, "exported_at": now.isoformat(),
                    "source": {"runtime": "litellm", "field_maps": "krepis.router_probes.spend_export"}}
            opening = _dumps(head)[:-1] + ',"spend_records":['
            for r in export_table(conn, SPEND_TABLE, SPEND_FIELDS, ATTRIBUTION_COLUMNS):
                known_names(r, routes, models)
                grades.add(r)
                _ = gz.write((opening + _dumps(r)).encode())
                opening = ","
            # A router whose callers share its master key has no keys: true, worth saying, no reason to lose the spend.
            keys = list(export_table(conn, TOKEN_TABLE, TOKEN_FIELDS, empty_ok=True))
            if not keys:
                account.owe("consumer keys")
                account.find("consumer keys", f"{TOKEN_TABLE} has no rows: no call can be told apart by its key")
            graded = grades.close(account)
            given_up = (start - since).days - 1
            if given_up:
                account.owe("days given up")
                account.unmeasured("days given up", f"{since + timedelta(days=1)} to {start - timedelta(days=1)}, "
                                                    f"not measured within {MAX_DAYS} days")
            tail = {"consumer_records": keys, "days": graded, "coverage": account.coverage}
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
