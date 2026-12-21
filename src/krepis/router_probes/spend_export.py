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

From the rows of the last 24 hours it grades each group's traffic (error
share, share served by the group's primary route, in the live group order the
proxy config is generated from) and flags calls priced $0 against a non-zero
registry price card.

Exit: 0 every table exported and nothing to report; 3 every table exported
and a finding (a zero-priced route, a group failing or on its fallback); 2
part of the input was missing or unusable (database, an absent or empty
table, a mapped column, a timestamp, no call in the window, a field the
grades need, or the registry): the check is ``error`` and nothing is exported.
"""
from __future__ import annotations

import argparse
import gzip
import io as _io
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Literal, Protocol, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from krepis.model_registry import Registry, litellm_model

from ._common import (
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
)
from .settings import RouterProbeSettings

logger = logging.getLogger("krepis.router_probes.spend_export")

CHECK_ID = "router-spend-export"
LABEL = "Router spend export"
CADENCE_MINUTES = 1440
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
#: A group needs this many calls in the window before it is graded at all.
TRAFFIC_MIN_CALLS = 10
TRAFFIC_ERROR_SHARE = 0.10
TRAFFIC_PRIMARY_SHARE = 0.50
WINDOW_HOURS = 24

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
    #: Empty for a call that named no group; such a call is no group's traffic.
    model_group_requested: str
    model_served: str
    spend_usd: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    tokens_prompt: Count
    tokens_completion: Count
    cache_hit: object = None

    @model_validator(mode="after")
    def _served(self) -> Call:
        if self.status == "success" and not self.model_served:
            raise ValueError("a successful call names the model that served it")
        return self


def window_calls(spend: Sequence[Mapping[str, object]], now: datetime) -> list[Call]:
    """The calls started in the 24 hours before *now*, which both grades use."""
    since = now - timedelta(hours=WINDOW_HOURS)
    out: list[Call] = []
    for r in spend:
        try:
            started = datetime.fromisoformat(str(r["started_at"]).replace("Z", "+00:00"))
        except ValueError:
            raise Unmeasured(f"{SPEND_TABLE}: a row has no usable started_at") from None
        if not since <= (started if started.tzinfo else started.replace(tzinfo=timezone.utc)) <= now:
            continue
        try:
            out.append(Call.model_validate(r))
        except ValidationError as exc:
            fields = {str(e["loc"][0]) if e["loc"] else "model_served" for e in exc.errors()}
            raise Unmeasured(f"{SPEND_TABLE}: a row in the window has no usable {', '.join(sorted(fields))}") from None
    if not out:
        raise Unmeasured(f"{SPEND_TABLE}: no call in the last {WINDOW_HOURS} hours")
    return out


def pricing_findings(calls: Sequence[Call], registry: Registry) -> list[Record]:
    """Models with calls recorded at $0 that their price card says cost money: invisible spend."""
    cards = {litellm_model(row): row for row in registry.live_models.values()}
    zero: dict[str, tuple[int, int, float]] = {}
    for c in calls:
        card = cards.get(c.model_served) or {}
        cost = (c.tokens_prompt * float(card.get("cost_per_1m_input") or 0)
                + c.tokens_completion * float(card.get("cost_per_1m_output") or 0)) / 1_000_000
        if cost > 0 and c.spend_usd == 0 and str(c.cache_hit).lower() != "true":
            n, tokens, expected = zero.get(c.model_served, (0, 0, 0.0))
            zero[c.model_served] = n + 1, tokens + c.tokens_prompt + c.tokens_completion, expected + cost
    return [{"model_served": model, "calls": n, "tokens_total": tokens, "expected_usd_at_card": round(expected, 6)}
            for model, (n, tokens, expected) in sorted(zero.items())]


def _is_primary(served: str, primary: str) -> bool:
    """A served string with a route prefix must match the primary route exactly;
    a bare name, which carries no route, matches on the name."""
    text = served.lower()
    return text == (primary if "/" in text else primary.rsplit("/", 1)[-1]).lower()


def traffic_health(calls: Sequence[Call], registry: Registry) -> Record:
    """Each group graded from the calls it served in the window; too little traffic is ``not_graded``."""
    primaries = {group: litellm_model(registry.models[ids[0]]) for group, ids in registry.iter_live_groups()}
    by_group: dict[str, list[Call]] = {}
    for c in calls:
        by_group.setdefault(c.model_group_requested or "(none)", []).append(c)
    graded: list[Record] = []
    for group, rows in sorted(by_group.items()):
        served = [c for c in rows if c.status == "success"]
        failed = len(rows) - len(served)
        primary = primaries.get(group)
        on_primary = sum(1 for c in served if primary and _is_primary(c.model_served, primary))
        problems: list[str] = []
        verdict = "not_graded"
        if primary and len(rows) >= TRAFFIC_MIN_CALLS:
            if failed / len(rows) >= TRAFFIC_ERROR_SHARE:
                problems.append("errors")
            if served and on_primary / len(served) < TRAFFIC_PRIMARY_SHARE:
                problems.append("fallback")
            verdict = "attention" if problems else "ok"
        graded.append({"group": group, "calls": len(rows), "failed": failed, "primary": primary,
                       "served_by_primary": on_primary, "verdict": verdict, "problems": problems})
    return {"window_hours": WINDOW_HOURS, "calls": len(calls), "groups": graded}


def build(cur: Cursor, registry: Registry, now: datetime) -> Record:
    spend = export_table(cur, SPEND_TABLE, SPEND_FIELDS, ATTRIBUTION_COLUMNS)
    keys = export_table(cur, TOKEN_TABLE, TOKEN_FIELDS)
    calls = window_calls(spend, now)
    return {
        "schema_version": SCHEMA_VERSION, "exported_at": now.isoformat(),
        "source": {"runtime": "litellm", "field_maps": "krepis.router_probes.spend_export"},
        "spend_records": spend, "consumer_records": keys,
        "attribution": {"rows": len(spend), "with_callsite_id": sum(1 for r in spend if r.get("callsite_id")),
                        "with_trace_id": sum(1 for r in spend if r.get("trace_id"))},
        "pricing_findings": pricing_findings(calls, registry), "traffic_health": traffic_health(calls, registry),
    }


def findings(payload: Mapping[str, object]) -> list[dict[str, object]]:
    out = [finding(f"zero_priced:{f['model_served']}", f"{f['calls']} calls, {f['tokens_total']} tokens recorded "
                    f"at $0 against a card implying ${f['expected_usd_at_card']}")
            for f in cast("list[Record]", payload["pricing_findings"])]
    health = cast(Record, payload["traffic_health"])
    out += [finding(f"traffic:{g['group']}", f"last {health['window_hours']}h: {g['failed']}/{g['calls']} calls "
                    f"failed; primary {g['primary']} answered {g['served_by_primary']} "
                    f"({', '.join(cast('list[str]', g['problems']))})")
            for g in cast("list[Record]", health["groups"]) if g["verdict"] == "attention"]
    return out


def run(settings: RouterProbeSettings, io: HostIO, *, dry_run: bool, now: datetime | None = None) -> tuple[Record, int]:
    now = now or datetime.now(timezone.utc)
    run_id = f"{settings.exec_context}/{run_stamp(now)}"
    try:
        registry = load_registry(settings)
        conn = io.connect()
        try:
            payload = build(cast(Cursor, conn.cursor()), registry, now)
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 - reported as unmeasurable, never as an empty store
        log_step(logger, "export", run_id=run_id, outcome="unmeasurable", detail=failure(exc))
        return publish_unmeasured(None if dry_run else io, check_id=CHECK_ID, label=LABEL,
                                  cadence_minutes=CADENCE_MINUTES, run_id=run_id, reason=failure(exc))
    log_step(logger, "export", run_id=run_id, outcome="ok", spend_rows=len(cast("list[Record]", payload["spend_records"])),
             consumer_rows=len(cast("list[Record]", payload["consumer_records"])))
    found = findings(payload)
    status = "attention" if found else "ok"
    key = f"{settings.spend_export_prefix}/{now:%Y/%m/%d}/router-spend-{run_stamp(now)}.json.gz"
    location = f"s3://{settings.results_bucket}/{key}"
    summary = (f"{len(cast('list[Record]', payload['spend_records']))} spend + "
               f"{len(cast('list[Record]', payload['consumer_records']))} consumer rows exported")
    if not dry_run:
        body = _io.BytesIO()
        with gzip.GzipFile(fileobj=body, mode="wb", mtime=0) as gz:
            _ = gz.write(json.dumps(payload, separators=(",", ":"), default=str).encode())
        io.put_object(settings.results_bucket, key, body.getvalue(), "gzip")
        io.publish_check(check_id=CHECK_ID, label=LABEL, status=status, summary=summary,
                         cadence_minutes=CADENCE_MINUTES, findings=found, deep_link=location, extra={"run_id": run_id})
        if found:
            io.alert(f"router spend export: {len(found)} finding(s): " + "; ".join(str(f["key"]) for f in found)
                     + ".\nImpact: spend is untracked, or callers got errors or a fallback model.\n"
                       "Auto-fix: none.\nYou: nothing; the details page names each.",
                     severity="WARNING", source=CHECK_ID,
                     dedup_key=f"{CHECK_ID}:" + ",".join(sorted(str(f["key"]) for f in found)),
                     details_url=settings.details_url or location)
    log_step(logger, "publish", run_id=run_id, outcome=status, location=None if dry_run else location,
             findings=len(found))
    return {"run_id": run_id, "status": status, "summary": summary, "findings": found}, exit_code(
        measured_all=True, finding=bool(found))


def main(argv: Sequence[str] | None = None, *, io: HostIO | None = None) -> int:
    parser = argparse.ArgumentParser(description="Router spend export.")
    _ = parser.add_argument("--config", type=Path, required=True)
    _ = parser.add_argument("--dry-run", action="store_true", help="read and grade; write, publish and alert nothing")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        settings = RouterProbeSettings.load(cast(Path, args.config))
    except Exception as exc:  # noqa: BLE001 - nothing can be read without settings
        log_step(logger, "configure", run_id="", outcome="unmeasurable", detail=failure(exc))
        return EXIT_UNMEASURABLE
    record, code = run(settings, io or live_io(settings, "router_spend_export"), dry_run=bool(args.dry_run))
    print(json.dumps({k: record.get(k) for k in ("run_id", "status", "summary")}))
    return code


if __name__ == "__main__":
    sys.exit(main())
