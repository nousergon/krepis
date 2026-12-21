"""Export the router's spend and key metadata to a runtime-neutral artifact.

The router runtime (LiteLLM) keeps spend history and per-consumer keys in its
own Postgres tables. They are fleet facts that happen to be stored by the
runtime, so this writes them daily as gzipped JSON with an explicit
``schema_version`` and field names of our choosing (:data:`SPEND_FIELDS`,
:data:`TOKEN_FIELDS`), not a ``pg_dump`` and not LiteLLM's column names: a
runtime swap re-points those maps and every field keeps its meaning. No key,
key hash or key fragment is selected: a spend row names its caller by the
key's alias. A mapped column that disappears from the live schema is
reported, not silently dropped.

Each run grades every UTC day that closed since the last confirmed publish,
at most :data:`MAX_DAYS` back; a day a missed run left behind is graded by the
next one, and days past that limit are reported as not covered. Per day it
owes every call: one is graded only when its requested name resolves through
the generated proxy config, its served model matches one registry row and that
row has a price card. A failed call for a name the router does not offer is a
client's mistake it refused, counted in ``rejected_requests``, and a finding
when one name is refused :data:`TRAFFIC_MIN_CALLS` times. Any other call is
ungraded with a reason. The three counts must equal the rows read, and a day
with no graded call is unmeasured. It
also owes every group with :data:`TRAFFIC_MIN_CALLS` graded calls, a finding
when callers got errors or mostly a fallback; a smaller one is listed in
``low_traffic``, neither owed nor healthy. A model is a finding when calls
were priced $0 against a non-zero card.
:class:`~krepis.router_probes._common.Account` turns that into the check
status and the exit code.
"""
from __future__ import annotations

import argparse
import gzip
import io as _io
import json
import logging
import os
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Literal, NamedTuple, Protocol, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from krepis.model_registry import Registry, entry_transport, litellm_model

from ._common import (
    Account,
    HostIO,
    Route,
    Unmeasured,
    checked_dir,
    live_io,
    load_registry,
    run_stamp,
    wire_routes,
    write_atomic,
)
from .settings import RouterProbeSettings

logger = logging.getLogger("krepis.router_probes.spend_export")

CHECK_ID = "router-spend-export"
LABEL = "Router spend export"
#: 4: no key-derived field; a spend record names its caller in ``consumer``, the key's alias.
SCHEMA_VERSION = 4
SPEND_TABLE = "LiteLLM_SpendLogs"
TOKEN_TABLE = "LiteLLM_VerificationToken"
#: LiteLLM column -> our field. Their schema is theirs to change; ours is the contract.
SPEND_FIELDS = {
    "request_id": "request_id", "call_type": "call_type",
    "spend": "spend_usd", "total_tokens": "tokens_total", "prompt_tokens": "tokens_prompt",
    "completion_tokens": "tokens_completion", "startTime": "started_at", "endTime": "ended_at",
    "model": "model_served", "model_group": "model_group_requested", "custom_llm_provider": "provider",
    "cache_hit": "cache_hit", "end_user": "end_user", "status": "status",
}
#: Key metadata only: never ``token`` (the key's hash) or ``key_name`` (its last characters).
TOKEN_FIELDS = {
    "key_alias": "consumer", "spend": "spend_usd", "max_budget": "max_budget_usd",
    "tpm_limit": "tpm_limit", "rpm_limit": "rpm_limit", "budget_duration": "budget_duration",
    "created_at": "created_at", "expires": "expires_at",
}
#: Read for attribution, never copied: an allowlist of keys inside them is.
ATTRIBUTION_COLUMNS = ("metadata", "request_tags")
ATTRIBUTION_FIELDS = ("callsite_id", "run_id", "trace_id", "span_id")
CALLSITE_TAG = "callsite:"
ATTRIBUTION_MAX_CHARS = 200
#: Fewer calls than this in a day say too little about a group, or a name not offered, to grade it.
TRAFFIC_MIN_CALLS = 10
TRAFFIC_ERROR_SHARE = 0.10
TRAFFIC_PRIMARY_SHARE = 0.50
#: A day is graded once its last calls have had time to be written.
SETTLE = timedelta(hours=1)
MAX_DAYS = 31

Record = dict[str, object]


class Cursor(Protocol):
    def execute(self, sql: str, params: Sequence[object] | None = ...) -> object: ...

    def fetchall(self) -> list[tuple[object, ...]]: ...


def _json(value: object) -> object:
    if isinstance(value, (str, bytes, bytearray)):
        try:
            return cast(object, json.loads(value))
        except ValueError:
            return None
    return value


def _mapping(value: object) -> Mapping[str, object]:
    parsed = _json(value)
    return cast("Mapping[str, object]", parsed) if isinstance(parsed, dict) else {}


def _bounded(value: object) -> str | None:
    return value if isinstance(value, str) and 0 < len(value) <= ATTRIBUTION_MAX_CHARS else None


def attribution(metadata: object, request_tags: object) -> Record:
    """The key alias the router recorded, and the call site, run and trace the
    request declared; ``None`` per field it did not send."""
    declared = _mapping(_mapping(metadata).get("spend_logs_metadata"))
    out: Record = {f: _bounded(declared.get(f)) for f in ATTRIBUTION_FIELDS}
    out["consumer"] = _bounded(_mapping(metadata).get("user_api_key_alias"))
    tags = _json(request_tags)
    if out["callsite_id"] is None and isinstance(tags, list):
        out["callsite_id"] = next((_bounded(t[len(CALLSITE_TAG):]) for t in cast("list[object]", tags)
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
    return float(cast(float, value)) if hasattr(value, "quantize") else value


def export_table(cur: Cursor, table: str, fields: Mapping[str, str],
                 attribution_columns: Sequence[str] = ()) -> list[Record]:
    """Every row of *table* under our field names. Raises :class:`Unmeasured` for an
    absent or empty table or a mapped column the live schema no longer has."""
    _ = cur.execute("select column_name from information_schema.columns "
                    "where table_schema = 'public' and table_name = %s", (table,))
    present = {str(r[0]) for r in cur.fetchall()}
    if not present:
        raise Unmeasured(f"{table} does not exist")
    missing = sorted((set(fields) | set(attribution_columns)) - present)
    if missing:
        raise Unmeasured(f"{table}: mapped columns absent from the live schema: {', '.join(missing)}")
    columns = [*fields, *attribution_columns]
    _ = cur.execute("select " + ", ".join(f'"{c}"' for c in columns) + f' from "{table}"')
    out: list[Record] = []
    for row in cur.fetchall():
        values = dict(zip(columns, row))
        rec: Record = {}
        if attribution_columns:
            rec.update(attribution(values["metadata"], values["request_tags"]))
            cached = cached_tokens(values["metadata"])
            if cached is not None:
                rec["tokens_cached"] = cached
        for column, name in fields.items():
            rec[name] = _jsonable(values[column])
        out.append(rec)
    if not out:
        raise Unmeasured(f"{table} has no rows")
    return out


Count = Annotated[int, Field(ge=0)]


class Call(BaseModel):
    """The fields of a spend record the grades need; a record without them cannot be graded."""

    model_config = ConfigDict(strict=True, frozen=True)

    status: Literal["success", "failure"]
    model_group_requested: str
    model_served: str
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
        self._bare: dict[str, list[Card]] = {}
        for model, card in self._cards.items():
            self._bare.setdefault(model.partition("/")[2], []).append(card)

    def match(self, served: str) -> Card | None:
        bare = self._bare.get(served.lower(), [])
        return self._cards.get(served.lower()) or (bare[0] if len(bare) == 1 else None)


def ungraded(call: Call, routes: Mapping[str, Route], models: ServedModels) -> str | None:
    """Why this call cannot be graded, or None."""
    if call.model_group_requested not in routes:
        return "requested a name the proxy config does not have"
    if call.status == "failure":
        return None
    card = models.match(call.model_served)
    if card is None:
        return "served by a model no registry row matches"
    return None if card.usd_per_1m else "served by a model with no single price card"


def grade_day(account: Account, day: date, rows: Sequence[Mapping[str, object]], routes: Mapping[str, Route],
              models: ServedModels) -> Record:
    """Owe and end one closed day: its calls, each group they asked for, and any model priced $0."""
    calls: list[Call] = []
    reasons: Counter[str] = Counter()
    rejected: Counter[str] = Counter()
    for r in rows:
        try:
            call = Call.model_validate(r)
        except ValidationError as exc:
            reasons["without a usable " + ", ".join(sorted({str(e["loc"][0]) for e in exc.errors()}))] += 1
            continue
        if call.status == "failure" and call.model_group_requested not in routes:
            rejected[call.model_group_requested] += 1
            continue
        why = ungraded(call, routes, models)
        if why:
            reasons[why] += 1
        else:
            calls.append(call)
    account.tally(f"calls:{day}", read=len(rows), graded=len(calls), ungraded=reasons, refused=sum(rejected.values()))
    wanted = [n for n in rejected.values() if n >= TRAFFIC_MIN_CALLS]
    if wanted:  # not a typo: a consumer depends on a name the router lacks, perhaps a dropped group
        account.owe(f"not_offered:{day}")
        account.find(f"not_offered:{day}", f"{len(wanted)} names are requested but not offered, {sum(wanted)} calls refused")
    groups: dict[str, Counter[str]] = {}
    chaos: set[str] = set()
    zero: dict[str, Counter[str]] = {}
    for c in calls:
        route = routes[c.model_group_requested]
        seen = groups.setdefault(route.group, Counter())
        seen["calls"] += 1
        if route.chaos:
            chaos.add(route.group)
        if c.status == "failure":
            seen["failed"] += 1
            continue
        card = cast(Card, models.match(c.model_served))
        seen["on_primary"] += card == models.match(route.primary)
        usd_in, usd_out = cast("tuple[float, float]", card.usd_per_1m)
        if c.spend_usd == 0 and str(c.cache_hit).lower() != "true" and usd_in * c.tokens_prompt + usd_out * c.tokens_completion > 0:
            zero.setdefault(card.model, Counter()).update(calls=1, tokens=c.tokens_prompt + c.tokens_completion)
    low = {g: dict(seen) for g, seen in sorted(groups.items()) if seen["calls"] < TRAFFIC_MIN_CALLS}
    for group, seen in sorted(groups.items()):
        if group in low:
            continue
        item, served = f"traffic:{group}:{day}", seen["calls"] - seen["failed"]
        account.owe(item)
        if group not in chaos and (seen["failed"] >= TRAFFIC_ERROR_SHARE * seen["calls"]
                                   or seen["on_primary"] < TRAFFIC_PRIMARY_SHARE * served):
            account.find(item, f"{seen['failed']} of {seen['calls']} calls failed; "
                               f"the primary answered {seen['on_primary']} of {served}")
        else:
            account.ok(item)
    for model, seen in sorted(zero.items()):
        account.owe(f"zero_priced:{model}:{day}")
        account.find(f"zero_priced:{model}:{day}", f"{seen['calls']} calls, {seen['tokens']} tokens at $0 against a non-zero card")
    return {"day": str(day), "calls_read": len(rows), "calls_graded": len(calls), "calls_ungraded": dict(reasons),
            # Names are the clients' own text, so only how many there were is kept.
            "rejected_requests": {"calls": sum(rejected.values()), "distinct_names": len(rejected)},
            "groups": {g: dict(seen) for g, seen in sorted(groups.items()) if g not in low}, "low_traffic": low,
            "zero_priced": {m: dict(seen) for m, seen in sorted(zero.items())}}


def days_to_grade(state: Path, now: datetime) -> tuple[list[date], str]:
    """The closed days not yet covered, oldest first, and a note on any past the limit."""
    last = (now.astimezone(timezone.utc) - SETTLE).date() - timedelta(days=1)
    if not state.exists():
        return [last], ""
    covered = date.fromisoformat(state.read_text().strip())
    first = min(covered + timedelta(days=1), last)
    start = max(first, last - timedelta(days=MAX_DAYS - 1))
    note = f"{first} to {start - timedelta(days=1)} closed more than {MAX_DAYS} days ago" if start > first else ""
    return [start + timedelta(days=n) for n in range((last - start).days + 1)], note


def grade_calls(account: Account, spend: Sequence[Mapping[str, object]], days: Sequence[date], registry: Registry) -> list[Record]:
    by_day: dict[date, list[Mapping[str, object]]] = {day: [] for day in days}
    undated = 0
    for r in spend:
        try:
            day = datetime.fromisoformat(str(r["started_at"])).date()
        except ValueError:
            undated += 1
            continue
        if day in by_day:
            by_day[day].append(r)
    if undated:
        account.tally("calls:undated", read=undated, graded=0, ungraded={"without a usable started_at": undated})
    routes, models = wire_routes(registry), ServedModels(registry)
    graded = [grade_day(account, day, rows, routes, models) for day, rows in by_day.items()]
    # Nothing is owed for a group nobody called, but the check says which they were.
    return [{**d, "groups_without_calls": sorted(
        set(registry.groups) - set(cast(Record, d["groups"])) - set(cast(Record, d["low_traffic"])))} for d in graded]


def run(settings: RouterProbeSettings, io: HostIO, *, dry_run: bool, now: datetime | None = None) -> tuple[Record, int]:
    now = now or datetime.now(timezone.utc)
    run_id = f"{settings.exec_context}/{run_stamp(now)}"
    account = Account(logger, run_id)
    published = None if dry_run else io
    try:
        state = checked_dir(settings.state_dir / "spend", {os.geteuid()}) / "covered_through"
        days, past_limit = days_to_grade(state, now)
        registry = load_registry(settings)
        conn = io.connect()
        try:
            cur = cast(Cursor, conn.cursor())
            spend = export_table(cur, SPEND_TABLE, SPEND_FIELDS, ATTRIBUTION_COLUMNS)
            keys = export_table(cur, TOKEN_TABLE, TOKEN_FIELDS)
        finally:
            conn.close()
        graded = grade_calls(account, spend, days, registry)
    except Exception as exc:  # noqa: BLE001 - reported as unmeasurable, never as an empty store
        return {}, Account.refused(logger, run_id, exc).finish(published, check_id=CHECK_ID, label=LABEL)
    if past_limit:
        account.owe("days past the limit")
        account.unmeasured("days past the limit", past_limit)
    payload: Record = {
        "schema_version": SCHEMA_VERSION, "exported_at": now.isoformat(),
        "source": {"runtime": "litellm", "field_maps": "krepis.router_probes.spend_export"},
        "spend_records": spend, "consumer_records": keys, "days": graded, "coverage": account.coverage,
    }
    key = f"{settings.spend_export_prefix}/{now:%Y/%m/%d}/router-spend-{run_stamp(now)}.json.gz"
    if not dry_run:
        body = _io.BytesIO()
        with gzip.GzipFile(fileobj=body, mode="wb", mtime=0) as gz:
            _ = gz.write(json.dumps(payload, separators=(",", ":"), default=str).encode())
        account.attempt("export", lambda: io.put_object(settings.results_bucket, key, body.getvalue(), "gzip"))
    code = account.finish(published, check_id=CHECK_ID, label=LABEL, deep_link=f"s3://{settings.results_bucket}/{key}",
                          extra={"days": graded})
    if account.published:
        write_atomic(state, str(days[-1]))
    return payload, code


def main(argv: Sequence[str] | None = None, *, io: HostIO | None = None) -> int:
    parser = argparse.ArgumentParser(description="Router spend export.")
    _ = parser.add_argument("--config", type=Path, required=True)
    _ = parser.add_argument("--dry-run", action="store_true", help="read and grade; write, publish and alert nothing")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        settings = RouterProbeSettings.load(cast(Path, args.config))
        host = io or live_io(settings, "router_spend_export")
    except Exception as exc:  # noqa: BLE001 - nothing can be read or published without settings
        return Account.refused(logger, "", exc).finish()
    return run(settings, host, dry_run=bool(args.dry_run))[1]


if __name__ == "__main__":
    sys.exit(main())
