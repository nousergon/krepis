"""Export the router's spend and key metadata to a runtime-neutral artifact.

The router runtime (LiteLLM) keeps spend history and per-consumer keys in its
own Postgres tables. They are fleet facts that happen to be stored by the
runtime, so this writes them daily as gzipped JSON with an explicit
``schema_version`` and field names of our choosing (:data:`SPEND_FIELDS`,
:data:`TOKEN_FIELDS`), not a ``pg_dump`` and not LiteLLM's column names: a
runtime swap re-points those maps and every field keeps its meaning. The key
hash column is never selected; a mapped column that disappears from the live
schema is reported, not silently dropped.

From the same rows it grades the last day's real traffic per group (error
share, share served by the group's primary route) and flags calls priced
$0 against a non-zero registry price card, using the registry the settings
file names.

Exit: 0 every table exported and nothing to report; 1 every table exported
and a finding (an empty table, a zero-priced route, a group failing or on its
fallback); 2 the export could not read all of its input (database, a table, a
mapped column, or the registry).
"""
from __future__ import annotations

import argparse
import gzip
import io as _io
import json
import logging
import sys
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol, cast

from krepis.model_registry import Registry

from ._common import (
    EXIT_UNMEASURABLE,
    HostIO,
    exit_code,
    finding,
    live_io,
    log_step,
    run_stamp,
)
from .settings import RouterProbeSettings

logger = logging.getLogger("krepis.router_probes.spend_export")

CHECK_ID = "router-spend-export"
LABEL = "Router spend export"
CADENCE_MINUTES = 1440
#: 3: every spend record carries callsite_id, run_id, trace_id and span_id.
SCHEMA_VERSION = 3
SPEND_TABLE = "LiteLLM_SpendLogs"
TOKEN_TABLE = "LiteLLM_VerificationToken"
#: LiteLLM column -> our field. Their schema is theirs to change; ours is the contract.
SPEND_FIELDS = {
    "request_id": "request_id", "call_type": "call_type",
    "api_key": "consumer_key_hash_prefix",  # truncated: enough to correlate, never a credential
    "spend": "spend_usd", "total_tokens": "tokens_total", "prompt_tokens": "tokens_prompt",
    "completion_tokens": "tokens_completion", "startTime": "started_at", "endTime": "ended_at",
    "model": "model_served", "model_group": "model_group_requested", "custom_llm_provider": "provider",
    "cache_hit": "cache_hit", "end_user": "end_user", "status": "status",
}
#: Key metadata only; the ``token`` hash is never exported.
TOKEN_FIELDS = {
    "key_alias": "consumer", "key_name": "key_name", "spend": "spend_usd", "max_budget": "max_budget_usd",
    "tpm_limit": "tpm_limit", "rpm_limit": "rpm_limit", "budget_duration": "budget_duration",
    "created_at": "created_at", "expires": "expires_at",
}
#: Read for attribution, never copied: an allowlist of keys inside them is.
ATTRIBUTION_COLUMNS = ("metadata", "request_tags")
ATTRIBUTION_FIELDS = ("callsite_id", "run_id", "trace_id", "span_id")
CALLSITE_TAG = "callsite:"
ATTRIBUTION_MAX_CHARS = 200
FORBIDDEN_COLUMNS = frozenset({"token", "key", "api_key_secret", "password", "secret"})
#: A group needs this many calls in the window before it is graded at all.
TRAFFIC_MIN_CALLS = 10
TRAFFIC_ERROR_SHARE = 0.10
TRAFFIC_PRIMARY_SHARE = 0.50
TRAFFIC_WINDOW_HOURS = 24

Record = dict[str, object]


class Cursor(Protocol):
    def execute(self, sql: str, params: Sequence[object] | None = ...) -> object: ...

    def fetchall(self) -> list[tuple[object, ...]]: ...


class Unmeasurable(RuntimeError):
    """The export could not read part of its input."""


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
    """The call site, run and trace an edge request declared; ``None`` per field it did not send."""
    declared = _mapping(_mapping(metadata).get("spend_logs_metadata"))
    out: Record = {f: _bounded(declared.get(f)) for f in ATTRIBUTION_FIELDS}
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
        return value.astimezone(timezone.utc).isoformat()
    return float(cast(float, value)) if hasattr(value, "quantize") else value


def export_table(cur: Cursor, table: str, fields: Mapping[str, str],
                 attribution_columns: Sequence[str] = ()) -> list[Record]:
    """Every row of *table* under our field names. Raises :class:`Unmeasurable`
    for an absent table or a mapped column the live schema no longer has."""
    _ = cur.execute("select column_name from information_schema.columns "
                    "where table_schema = 'public' and table_name = %s", (table,))
    present = {str(r[0]) for r in cur.fetchall()}
    if not present:
        raise Unmeasurable(f"{table} does not exist")
    if FORBIDDEN_COLUMNS & set(fields):
        raise ValueError(f"{table}: the field map names a credential column")
    missing = sorted((set(fields) | set(attribution_columns)) - present)
    if missing:
        raise Unmeasurable(f"{table}: mapped columns absent from the live schema: {', '.join(missing)}")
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
            value = values[column]
            rec[name] = value[:12] if name == "consumer_key_hash_prefix" and isinstance(value, str) else _jsonable(value)
        out.append(rec)
    return out


def registry_cards(registry: Registry) -> tuple[dict[str, Record], dict[str, list[str]], dict[str, str]]:
    """``(price card, group members, provider)`` keyed by the derived LiteLLM model
    string, which is what a spend row's ``model_served`` carries."""
    from krepis import model_registry as mr

    cards: dict[str, Record] = {}
    strings: dict[str, str] = {}
    providers: dict[str, str] = {}
    for mid, entry in registry.models.items():
        try:
            model = mr.litellm_model(entry)
        except Exception as exc:  # noqa: BLE001 - a row that derives no string is not served under one
            logger.warning(json.dumps({"step": "registry", "outcome": "no_litellm_model", "model": mid,
                                       "error": type(exc).__name__}))
            continue
        strings[mid] = model
        providers[model] = str(entry.get("provider") or "unknown")
        cards[model] = {"cost_per_1m_input": entry.get("cost_per_1m_input"),
                        "cost_per_1m_output": entry.get("cost_per_1m_output")}
    groups = {g: [strings[m] for m in members if m in strings]
              for g, members in registry.groups.items()}
    return cards, groups, providers


def _num(value: object) -> float:
    return float(cast(float, value)) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


def _by_model(spend: Iterable[Mapping[str, object]]) -> dict[str, dict[str, float]]:
    agg: dict[str, dict[str, float]] = {}
    for r in spend:
        model = r.get("model_served")
        if isinstance(model, str) and model:
            a = agg.setdefault(model, {"calls": 0, "tokens_total": 0, "tokens_completion": 0, "spend_usd": 0.0})
            a["calls"] += 1
            for field in ("tokens_total", "tokens_completion", "spend_usd"):
                a[field] += _num(r.get(field))
    return agg


def pricing_findings(spend: Sequence[Mapping[str, object]], cards: Mapping[str, Mapping[str, object]]) -> list[Record]:
    """Models that recorded tokens at $0 against a non-zero price card: invisible spend."""
    out: list[Record] = []
    for model, a in sorted(_by_model(spend).items()):
        card = cards.get(model) or {}
        rate = max(_num(card.get("cost_per_1m_input")), _num(card.get("cost_per_1m_output")))
        if a["tokens_total"] > 0 and a["spend_usd"] == 0 and rate > 0:
            out.append({"model_served": model, "calls": int(a["calls"]), "tokens_total": int(a["tokens_total"]),
                        "expected_usd_at_card": round(a["tokens_total"] * rate / 1_000_000, 6)})
    return out


def cost_summary(spend: Sequence[Mapping[str, object]]) -> list[Record]:
    """Implied $/1M completion tokens from what was billed, so a wrong card shows as an odd number."""
    return [{"model_served": model, "calls": int(a["calls"]), "tokens_total": int(a["tokens_total"]),
             "tokens_completion": int(a["tokens_completion"]), "spend_usd": round(a["spend_usd"], 6),
             "implied_usd_per_1m_completion": round(a["spend_usd"] / a["tokens_completion"] * 1_000_000, 6)
             if a["tokens_completion"] else None}
            for model, a in sorted(_by_model(spend).items())]


def _is_primary(served: object, primary: str) -> bool:
    """A served string with a route prefix must match the primary route exactly;
    a bare name, which carries no route, matches on the name."""
    text = str(served or "").lower()
    if "/" in text:
        return text == primary.lower()
    return text == primary.rsplit("/", 1)[-1].lower()


def traffic_health(spend: Sequence[Mapping[str, object]], groups: Mapping[str, Sequence[str]],
                   providers: Mapping[str, str], now: datetime) -> Record:
    """Each group graded from the calls it served in the window; too little traffic is ``not_graded``."""
    since = now - timedelta(hours=TRAFFIC_WINDOW_HOURS)
    window: list[Mapping[str, object]] = []
    for r in spend:
        try:
            started = datetime.fromisoformat(str(r.get("started_at")).replace("Z", "+00:00"))
        except ValueError:
            started = since
        if (started if started.tzinfo else started.replace(tzinfo=timezone.utc)) >= since:
            window.append(r)
    by_group: dict[str, list[Mapping[str, object]]] = {}
    for r in window:
        by_group.setdefault(str(r.get("model_group_requested") or "(none)"), []).append(r)
    graded: list[Record] = []
    for group, rows in sorted(by_group.items()):
        failed = sum(1 for r in rows if str(r.get("status") or "").lower() == "failure")
        served = [r for r in rows if str(r.get("status") or "").lower() != "failure"]
        primary = (list(groups.get(group) or []) or [""])[0]
        on_primary = sum(1 for r in served if primary and _is_primary(r.get("model_served"), primary))
        problems: list[str] = []
        if group in groups and len(rows) >= TRAFFIC_MIN_CALLS:
            if failed / len(rows) >= TRAFFIC_ERROR_SHARE:
                problems.append("errors")
            if served and primary and on_primary / len(served) < TRAFFIC_PRIMARY_SHARE:
                problems.append("fallback")
            verdict = "attention" if problems else "ok"
        else:
            verdict = "not_graded"
        graded.append({"group": group, "calls": len(rows), "failed": failed, "primary": primary or None,
                       "served_by_primary": on_primary, "verdict": verdict, "problems": problems})
    by_provider: dict[str, Record] = {}
    for r in window:
        provider = providers.get(str(r.get("model_served") or "")) or str(r.get("provider") or "unknown")
        p = by_provider.setdefault(provider, {"calls": 0, "spend_usd": 0.0})
        p["calls"] = cast(int, p["calls"]) + 1
        p["spend_usd"] = round(cast(float, p["spend_usd"]) + _num(r.get("spend_usd")), 6)
    return {"window_hours": TRAFFIC_WINDOW_HOURS, "calls": len(window), "groups": graded,
            "by_provider": dict(sorted(by_provider.items()))}


def build(cur: Cursor, registry: Registry, now: datetime) -> Record:
    spend = export_table(cur, SPEND_TABLE, SPEND_FIELDS, ATTRIBUTION_COLUMNS)
    keys = export_table(cur, TOKEN_TABLE, TOKEN_FIELDS)
    cards, groups, providers = registry_cards(registry)
    return {
        "schema_version": SCHEMA_VERSION, "exported_at": now.isoformat(),
        "source": {"runtime": "litellm", "field_maps": "krepis.router_probes.spend_export"},
        "spend_records": spend, "consumer_records": keys,
        "attribution": {"rows": len(spend), "with_callsite_id": sum(1 for r in spend if r.get("callsite_id")),
                        "with_trace_id": sum(1 for r in spend if r.get("trace_id"))},
        "pricing_findings": pricing_findings(spend, cards), "model_cost_summary": cost_summary(spend),
        "traffic_health": traffic_health(spend, groups, providers, now),
    }


def findings(payload: Mapping[str, object]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for table, key in ((SPEND_TABLE, "spend_records"), (TOKEN_TABLE, "consumer_records")):
        if not payload[key]:
            out.append(finding(f"empty:{table}", f"{table} exported 0 rows"
                               + (": no per-consumer key exists, so spend cannot be attributed or limited per consumer"
                                  if table == TOKEN_TABLE else "")))
    out += [finding(f"zero_priced:{f['model_served']}", f"{f['calls']} calls, {f['tokens_total']} tokens recorded "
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
        from krepis import model_registry

        registry = model_registry.load_registry(settings.registry_path)
        conn = io.connect()
        try:
            payload = build(cast(Cursor, conn.cursor()), registry, now)
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 - reported as unmeasurable, never as an empty store
        detail = f"{type(exc).__name__}: {exc}"[:300].replace("\n", " ")
        log_step(logger, "export", run_id=run_id, outcome="unmeasurable", detail=detail)
        if not dry_run:
            io.publish_check(check_id=CHECK_ID, label=LABEL, status="error", summary=f"export could not run: {detail}",
                             cadence_minutes=CADENCE_MINUTES, findings=[finding("could_not_run", detail)],
                             deep_link=None, extra={"run_id": run_id})
        return {"run_id": run_id, "status": "error", "summary": detail}, EXIT_UNMEASURABLE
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
        log_step(logger, "configure", run_id="", outcome="unmeasurable", detail=f"{type(exc).__name__}: {exc}"[:300])
        return EXIT_UNMEASURABLE
    record, code = run(settings, io or live_io(settings, "router_spend_export"), dry_run=bool(args.dry_run))
    print(json.dumps({k: record.get(k) for k in ("run_id", "status", "summary")}))
    return code


if __name__ == "__main__":
    sys.exit(main())
