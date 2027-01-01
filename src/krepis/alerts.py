"""
Unified failure-surveillance fan-out for Alpha Engine modules.

Canonical Python primitive for firing an operator alert from a failure
site. Shared delivery logic keeps failure handling consistent across
consumers instead of duplicating transport calls. Bash callers reach it
via the CLI entry (``python -m krepis.alerts publish ...``) —
mirrors the the transparency CLI ``--cadence daily/weekly``
CLI convention.

**Public API:**

- :func:`publish` — fan-out to both SNS (``alpha-engine-alerts`` topic →
  email) and Telegram (``@nous_ergon_alerts_bot`` channel) by default.
  Each channel is independently best-effort — failure in one does not
  block the other. Returns a :class:`PublishResult` dataclass with the
  per-channel outcome for caller observability.
- :func:`publish_clear` — the OTHER half of the pair. A publisher
  that tracks a set of currently-true conditions calls this for each
  condition that has left the set, passing the same ``identity_key`` its
  page carried. Delivered at ``info`` severity, silent (no phone push),
  ``state="cleared"``, no dedup key. Before this existed every alert in the
  fleet was WRITE-ONCE: a condition that cleared emitted nothing, so no page
  could be told from a live outage.
- :func:`resolve_destination` — the pure severity/config → destination
  decision, exposed so a call site (or a test) can assert on where a finding
  WOULD go without publishing it. Destinations are
  :data:`DESTINATION_OPERATOR_CHAT`, :data:`DESTINATION_LOG_CHAT` and
  :data:`DESTINATION_CONSOLE_ONLY` (:data:`ALERT_DESTINATIONS`), reported
  back on :attr:`PublishResult.telegram_destination`.
- CLI: ``python -m krepis.alerts publish --message "..."
  --severity error --source "..."`` and ``python -m krepis.alerts clear
  --message "..." --identity-key "..."``. Designed for Bash failure-trap
  callers (``cleanup()`` in spot dispatchers, ``deploy.sh`` rollback
  branches). Exit code is ``0`` if *either* channel succeeded, ``1`` if
  *both* failed.

**Dry-run** (``--dry-run`` CLI flag / ``dry_run=True`` kwarg).
Runs argument parsing + ``_format_message`` and reports a synthetic
``ok=True, detail="dry-run: would send"`` :class:`ChannelResult` per
channel — no SNS publish, no Telegram call, no dedup marker write, no
Overseer intake event, and no boto3 client construction. The
short-circuit fires before the dedup check and before the
``PYTEST_CURRENT_TEST`` guard, so it is deterministic in every caller
environment. Use it to verify a delivery call site's argument shape
without paging the operator. Test-environment suppression alone does not
protect callers outside pytest.

**Reaching the dry-run without touching the call site**
(:data:`DRY_RUN_ENV_VAR` = ``KREPIS_ALERT_DRY_RUN``). The
``dry_run=`` kwarg only helps a caller who can EDIT the caller. A CLI, a
systemd unit, a hand-run of a detector module or a one-off shell loop has
no such edit; the dry-run must be reachable without changing each caller. Setting
``KREPIS_ALERT_DRY_RUN`` to ``1``/``true``/``yes`` (case-insensitive,
surrounding whitespace ignored; every other value, including ``0`` and
``false``, is OFF) turns the dry-run on for every ``publish`` in that
process, with zero code change anywhere. The variable is ONE-WAY: an
explicit ``dry_run=True`` from the caller still wins, and no value of the
variable can turn a caller's dry-run into a real send. Each suppressed
publish logs one WARNING naming the variable, so a dry-run is never
mistaken afterwards for a delivered alert.

**Demonstrating that a detector fires** — the rule this module asks call
sites to follow. Use ``dry_run`` / ``KREPIS_ALERT_DRY_RUN`` to exercise a
detector's fire path. NEVER force the detector's input condition true
against the live transport: synthetic conditions and wiring probes can
otherwise page the operator as if they were real production failures.

**Provenance on an alert that no scheduled unit produced**
(:data:`PROVENANCE_PREFIX`). Dry-run requires callers to opt in, so an alert
published outside a scheduled context also gets a factual line naming the
host and pid in the DELIVERED MESSAGE, making hand-run provenance visible.
"Scheduled" is decided by the presence of any variable in
:data:`SCHEDULED_CONTEXT_ENV_VARS` — systemd sets ``JOURNAL_STREAM`` and
``INVOCATION_ID`` for every unit it runs, GitHub Actions sets
``GITHUB_ACTIONS``, the Lambda runtime sets ``AWS_LAMBDA_FUNCTION_NAME``,
and pytest sets ``PYTEST_CURRENT_TEST``. An alert published from ANY of
those is byte-identical to what it was before this existed — this is not on
the normal path.

Four properties, each load-bearing:

1. **It marks; it never suppresses.** A hand-run alert is delivered exactly
   as it would have been. Deciding that a human's alert is unwanted is a
   different and much worse failure than an unmarked one.
2. **It is outside the dedup identity.** The dedup key is
   ``sha1(dedup_key)`` — the caller's own opaque string, never the message
   text (:func:`_dedup_marker_key`) — so a provenance suffix cannot enter
   it. If it could, every hand-run would mint its own episode and defeat the
   dedup this library exists to provide. ``TestProvenanceIsOutsideDedupIdentity``
   pins it.
3. **It changes no other field.** Severity, tier, destination, the push
   decision, ``identity_key``, the dedup window and the ``nousergon.alert.v1``
   event schema are untouched, and the event's ``body`` stays the caller's
   raw message.
4. **It is a statement, not an instruction.** The fleet alert-message lint
   (``nousergon-data/infrastructure/overseer/alert_message_lint.py``,
   ALERT001/ALERT002) fails a message that asks the reader for a decision or
   tells them to go inspect a surface. This line does neither: it names the
   host and the pid and stops.

**Severity gates DESTINATION and BUZZ. It never gates DELIVERY.**
``severity`` is a free-form string prepended to the message (``[ERROR]
...`` / ``[WARNING] ...``) for both channels. It decides two things and
only two:

1. **Which Telegram destination the message goes to.** Severities in
   :data:`SEVERITY_PHONE_PUSH` go to the operator incident channel
   (:data:`DESTINATION_OPERATOR_CHAT`). Every other severity goes to a
   NON-operator destination — the log channel
   (:data:`DESTINATION_LOG_CHAT`) when ``TELEGRAM_LOG_CHAT_ID`` is
   configured, or nowhere on Telegram at all
   (:data:`DESTINATION_CONSOLE_ONLY`) when the caller passes
   ``console_artifact=`` naming the durable surface the finding is ALSO
   published to.
2. **Whether the send buzzes the phone** (``disable_notification``).
   ``error``/``critical`` buzz; nothing else does — *by default*.

**The push is overridable in BOTH directions; the destination is not.**
``publish(..., silent=...)`` is three-state: ``None`` (default) keeps the
severity-derived push above, ``True`` forces the silent delivery, and
``False`` forces the phone push. Severity stays the **routing** key — which
Telegram destination — and ``silent`` is the **push** key, so the two are
decided separately and neither has to be distorted to get the other.

That symmetry is the point. ``True`` exists so :func:`publish_clear` never
depends on ``info`` staying outside :data:`SEVERITY_PHONE_PUSH`.
``False`` exists because **a daily digest that must be seen is a legitimate
``info``-severity push**: a report is not an incident, so publishing it at
``error`` to buy a buzz corrupts the severity taxonomy and the operator
channel routing along with it, while leaving it silent means the operator
does not know it arrived. Treat ``False`` separately from ``None`` so an
explicit request for a push cannot silently use the severity default.

**SNS delivery is byte-identical at every severity.** Routing is a
Telegram-only concept; the durable record on ``alpha-engine-alerts``
does not move, whatever the destination resolves to.

**The fallback rule — a finding is NEVER dropped.** A non-pushing
severity with NEITHER a configured log chat NOR a ``console_artifact``
falls back to the operator chat exactly as it did before this routing
existed, and logs at WARNING that it did so. There is no code path in
this module that discards a finding because of its severity: the worst
case is that it lands in the incident channel and the operator sees a
WARNING in the log explaining that the routing was unconfigured. Do not
choose ``info``/``warning`` believing the finding will be invisible, and
do not pass ``console_artifact`` for a surface you have not actually
published to — that argument is the EVIDENCE that makes skipping the
operator chat safe, and it is the only thing that does.

Severity moves a message to a different destination — it never removes
it from delivery.

**SNS topic resolution.** Defaults to
``arn:aws:sns:{region}:{account_id}:alpha-engine-alerts``, with
``region`` from ``AWS_REGION``/``AWS_DEFAULT_REGION`` (fallback
``us-east-1``) and ``account_id`` resolved via ``sts:GetCallerIdentity``.
Override with the ``--sns-topic-arn`` CLI flag or ``sns_topic_arn``
kwarg.

**Failure behavior.** A transport exception never escapes as itself: SNS
errors (boto3 ``ClientError``, network) and Telegram errors both log at
WARNING and return a :class:`PublishResult` with the failed channel marked
``ok=False``. A PARTIAL failure is by design — the caller is already in a
failure path and secondary surveillance failure must not mask the primary
error.

**TOTAL non-delivery does raise** (:class:`AlertDeliveryError`, default
``raise_on_total_failure=True``). When every
requested human channel failed AND the Overseer intake event failed on both
of its transports, the alert reached nothing at all. Raise rather than
report success so a transport failure cannot hide an ongoing regression.
Callers with a genuine reason to survive that pass
``raise_on_total_failure=False`` with a written rationale.
"""

from __future__ import annotations

import importlib
import logging
import os
import re
import socket
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Final, Literal, Protocol, TypedDict, cast

from krepis import _dedup, alert_send, alert_tiers, fleet_events, s3_surface
from krepis import telegram as _telegram
from krepis.logging import redact_secrets
from krepis.telegram import (
    BRIEF_MAX_CHARS,
    INFORMATIONAL,
    brief_alert,
    brief_headline,
    declares_operator_action,
    has_auto_fix_line,
    is_informational,
    with_footer,
)
from krepis.telegram import PARSE_MODE as TELEGRAM_PARSE_MODE

_validate_parse_mode = cast(
    "Callable[[str | None], None]",
    getattr(_telegram, "_validate_parse_mode"),
)

logger = logging.getLogger(__name__)

DEFAULT_SNS_TOPIC_NAME: Final[str] = "alpha-engine-alerts"
DEFAULT_REGION: Final[str] = "us-east-1"

# Severities that trigger a Telegram PHONE-PUSH notification
# (``disable_notification=False``) AND route to the operator incident chat.
# Membership here is still NOT a delivery gate: every severity is published
# to SNS byte-identically, and every severity is delivered on Telegram — a
# non-member goes to the LOG chat when one is configured, to the console
# alone when the caller names the artifact it is published to, and otherwise
# to this same operator chat with a WARNING logged. Read the module
# docstring's "Severity gates DESTINATION and BUZZ" paragraph before writing
# a new call site that picks a severity believing it will be unseen — it
# will not be. See :func:`resolve_destination`.
SEVERITY_PHONE_PUSH: Final[frozenset[str]] = frozenset({"error", "critical"})

# Deprecated alias — kept additive-only per CONTRIBUTING.md ("renaming or
# removing an exported name breaks consumers at import time"). Keep the
# alias in case an external consumer imports it. The OLD name is
# exactly the naming defect this rename fixes: a reader can misparse
# "SEVERITY_PUSH" as "severities that get pushed [and everything else is
# not]" rather than its true meaning, "severities that get a phone buzz on
# top of the delivery every severity already gets." Prefer
# :data:`SEVERITY_PHONE_PUSH` in new code. Remove once a migration window
# has passed with no external usage confirmed.
SEVERITY_PUSH: Final[frozenset[str]] = SEVERITY_PHONE_PUSH

# ── Delivery DESTINATION ────────────
# Routing must choose WHICH CHAT receives a message: changing its buzz or
# repeat interval alone cannot keep non-incidents out of the incident channel.
#
# A destination is therefore a first-class, named concept — not an implicit
# consequence of a boolean. Three of them, and every publish resolves to
# exactly one:
#
#   operator_chat  the incident channel the operator reads (TELEGRAM_CHAT_ID). Where
#                  error/critical go, and where EVERYTHING goes when nothing
#                  else is configured.
#   log_chat       a second Telegram destination (TELEGRAM_LOG_CHAT_ID, plus
#                  an optional forum-topic thread id). Delivered, readable,
#                  out of the incident channel.
#   console_only   no Telegram send at all — legal ONLY when the caller names
#                  the durable surface the finding is also published to.
#
# `console_only` is the one that could become a silent drop, so it is the one
# that requires evidence: `console_artifact` must name the artifact / envelope
# URI. A box-health report is the pattern it encodes: that report routes its
# `notice` tier to the console alone and is safe for reasons this argument is
# asserting on the caller's behalf: the envelope is published on EVERY run
# including clean ones, `ran_at` + `cadence_minutes` make a dead emitter read
# STALE rather than green, and a missing artifact renders `unreadable`, never
# `ok`. A destination that can go dark without saying so is a drop with extra
# steps.
DESTINATION_OPERATOR_CHAT: Final[str] = "operator_chat"
DESTINATION_LOG_CHAT: Final[str] = "log_chat"
DESTINATION_CONSOLE_ONLY: Final[str] = "console_only"
ALERT_DESTINATIONS: Final[tuple[str, ...]] = (
    DESTINATION_OPERATOR_CHAT,
    DESTINATION_LOG_CHAT,
    DESTINATION_CONSOLE_ONLY,
)

# ── Naming, and why it is not cosmetic ─────────────────────────────────────
# These two constants hold the NAME of a parameter, never its value. They are
# suffixed ``_PARAM`` rather than ``_SECRET`` for that reason, and the
# distinction is load-bearing twice over:
#
#   * A reader (and CodeQL's `py/clear-text-logging-sensitive-data`
#     name heuristic) treats an identifier ending ``_SECRET`` as holding
#     secret material. Logging one is then indistinguishable from logging a
#     credential, whether or not it is. Naming the thing for what it holds —
#     a parameter name — is the honest fix; suppressing the rule would not
#     have made the code any easier to read correctly.
#   * The VALUES these name are resolved by :func:`_resolve_log_chat` and are
#     credential-adjacent: a chat id addresses a channel the bot token can
#     post to. Nothing in this module may log a resolved chat or thread id,
#     put one in :attr:`PublishResult.destination_reason`, or return one in a
#     :class:`ChannelResult` detail — those surfaces are shipped to journald,
#     CloudWatch and S3 run logs. Routing facts are reported as a DESTINATION name plus a
#     configured/not-configured boolean, which is everything an operator
#     needs to diagnose routing and nothing an attacker needs to reach the
#     chat. `TestDestinationReasonLeaksNoChatId` pins that.
#
#: Name of the parameter holding the non-operator Telegram chat id. Resolved
#: through :func:`krepis.secrets.get_secret` with ``required=False``, exactly
#: like ``TELEGRAM_CHAT_ID`` — absent is a normal, supported state (it is what
#: every fleet box looks like until an operator configures one), and the
#: fallback rule covers it.
TELEGRAM_LOG_CHAT_PARAM: Final[str] = "TELEGRAM_LOG_CHAT_ID"
#: Name of the parameter holding an optional forum-topic id within the log
#: chat, for a supergroup that files alert traffic into a topic rather than a
#: whole separate chat. Ignored unless :data:`TELEGRAM_LOG_CHAT_PARAM` also
#: resolves.
TELEGRAM_LOG_THREAD_PARAM: Final[str] = "TELEGRAM_LOG_MESSAGE_THREAD_ID"

# ── Dedup (v0.24.0; marker mechanism lifted to krepis._dedup in v0.NEXT) ────
# When the caller passes a ``dedup_key``, ``publish`` writes a marker at
# ``s3://{dedup_bucket}/{DEDUP_MARKER_PREFIX}/{sha1(dedup_key)[:16]}.json``
# after the first successful publish. Subsequent calls with the same
# ``dedup_key`` within ``dedup_window_min`` minutes find the marker and
# skip the publish. See the :func:`publish` docstring. The underlying
# S3-marker check/write mechanism now lives in :mod:`krepis._dedup`
# (shared with :mod:`krepis.email_sender`); this module keeps
# its own ``DEDUP_MARKER_PREFIX`` namespace so the two dedup domains never
# collide.
DEFAULT_DEDUP_BUCKET: Final[str] = _dedup.DEFAULT_DEDUP_BUCKET
DEDUP_MARKER_PREFIX: Final[str] = "_alerts/_dedup"
DEFAULT_DEDUP_WINDOW_MIN: Final[int] = 60

# ── Chat cooldown: one chat message per key per 24 hours ─────────────
# By default the cooldown follows the visible condition: source and message
# with digits folded, so timestamps and per-run keys do not create new pages.
# A cooled emission still reaches the muted SNS topic and the incident bus.
CHAT_COOLDOWN_MIN: Final[int] = 1440
CHAT_COOLDOWN_PREFIX: Final[str] = "_alerts/_chat_cooldown"
_DIGITS = re.compile(r"\d+")
_SPACE = re.compile(r"\s+")


# ── Take-down list: a listed alert kind reaches its console record only ────
# An operator's tooling may publish, in the dedup bucket, a list of alert
# kinds that an open incident already owns. While a kind is listed, a publish
# of it is delivered tracked-only: no chat message and the muted SNS topic (no
# inbox), but the bus event still fires, so the alert stays on the console and
# the incident keeps its evidence. The list is rebuilt by its publisher on
# every pass, so a kind leaves it (and alerts again) once its incident closes.
#
# A kind is ``(source, alert_class)`` and is matched by :func:`alert_kind_key`.
# It fails OPEN everywhere: an absent, unreadable, disabled or stale list, or
# an entry without a key, takes nothing down. An entry is REFUSED (the alert
# still sends) when the publish is ``critical`` severity, or when its source or
# class matches a critical pattern: the built-in ones below, plus any the list
# itself declares under ``critical_patterns``. Set the environment variable
# ``KREPIS_ALERT_TAKEDOWN=off`` to skip the read entirely.
TAKEDOWN_KEY: Final[str] = "_alerts/_takedown/active.json"
TAKEDOWN_ENV: Final[str] = "KREPIS_ALERT_TAKEDOWN"
#: How long one read of the list is reused within a process.
TAKEDOWN_TTL_SECONDS: Final[float] = 300.0
#: A list whose ``at`` is older than this is ignored (its publisher stopped).
TAKEDOWN_MAX_AGE_SECONDS: Final[float] = 2 * 3600.0
#: Kinds no take-down may ever silence, whatever the list says.
TAKEDOWN_CRITICAL_PATTERN: Final[str] = (
    r"secur|secret|credential|leak|trad(?:e|er|ing)|\border|broker|ledger|"
    r"payment|billing|money|balance|outage|\bdown\b|unreachable"
)
_TakedownEntry = dict[str, object]
_TAKEDOWN_CACHE: dict[str, tuple[float, dict[str, _TakedownEntry], list[str]]] = {}


class _TakedownBody(Protocol):
    def read(self) -> bytes: ...


class _TakedownClient(Protocol):
    def get_object(self, *, Bucket: str, Key: str) -> Mapping[str, _TakedownBody]: ...


class _CallerIdentity(TypedDict):
    Account: str


class _StsClient(Protocol):
    def get_caller_identity(self) -> _CallerIdentity: ...


class _SnsPublishResponse(TypedDict, total=False):
    MessageId: str


class _SnsClient(Protocol):
    def publish(self, **kwargs: str) -> _SnsPublishResponse: ...


class _DigestS3Client(Protocol):
    def put_object(
        self, *, Bucket: str, Key: str, Body: bytes, ContentType: str
    ) -> object: ...


def alert_kind_key(source: str | None, alert_class: str | None) -> str:
    """The 16-hex key of an alert kind, ``(source, alert_class)``. A publish
    with no source is recorded under its origin, ``alerts.publish``."""
    import hashlib

    kind = f"{source or 'alerts.publish'}\0{alert_class or ''}"
    return hashlib.sha256(kind.encode()).hexdigest()[:16]


def _fetch_takedown_list(bucket: str) -> dict[str, object] | None:
    """Read the take-down list. ``None`` on any failure: fail-open, nothing is
    taken down. The failure is logged at WARNING here, which is its record."""
    try:
        import boto3  # pyright: ignore[reportMissingTypeStubs]  # boto3 ships no stubs
    except ImportError:
        return None
    import json

    try:
        client = cast("_TakedownClient", boto3.client("s3"))  # pyright: ignore[reportUnknownMemberType]  # boto3 ships no stubs
        doc = cast(object, json.loads(client.get_object(Bucket=bucket, Key=TAKEDOWN_KEY)["Body"].read()))
    except Exception as exc:  # noqa: BLE001 - absent, denied, network, JSON: fail-open, recorded by this log line
        absent = "NoSuchKey" in repr(exc) or "Not Found" in repr(exc)
        (logger.debug if absent else logger.warning)(
            "alerts.publish: take-down list unreadable (fail-open): %s", exc)
        return None
    return cast("dict[str, object]", doc) if isinstance(doc, dict) else None


def _takedown_entries(bucket: str, now: float | None = None) -> tuple[dict[str, _TakedownEntry], list[str]]:
    """The usable list as ``({kind_key: entry}, critical patterns)``, cached for the TTL."""
    import time
    from datetime import datetime, timezone

    clock = time.monotonic() if now is None else now
    cached = _TAKEDOWN_CACHE.get(bucket)
    if cached is not None and clock - cached[0] < TAKEDOWN_TTL_SECONDS:
        return cached[1], cached[2]
    doc = _fetch_takedown_list(bucket) or {}
    entries: dict[str, _TakedownEntry] = {}
    patterns = [TAKEDOWN_CRITICAL_PATTERN]
    try:
        written = datetime.fromisoformat(str(doc.get("at")).replace("Z", "+00:00"))
        if written.tzinfo is None:
            written = written.replace(tzinfo=timezone.utc)
        age: float | None = (datetime.now(timezone.utc) - written).total_seconds()
    except ValueError:
        age = None
    demoted = doc.get("demoted")
    if doc.get("enabled") is True and age is not None and age <= TAKEDOWN_MAX_AGE_SECONDS \
            and isinstance(demoted, list):
        extra = doc.get("critical_patterns")
        if isinstance(extra, dict):
            patterns += [str(v) for v in cast("dict[str, object]", extra).values()]
        for raw in cast("list[object]", demoted):
            if not isinstance(raw, dict):
                continue
            entry = cast("_TakedownEntry", raw)
            key = entry.get("kind_key")
            if not isinstance(key, str):
                continue
            text = f"{entry.get('source') or ''} {entry.get('alert_class') or ''}"
            if any(_safe_search(p, text) for p in patterns):
                continue  # refused: a critical kind always alerts
            entries[key] = entry
    _TAKEDOWN_CACHE[bucket] = (clock, entries, patterns)
    return entries, patterns


def _safe_search(pattern: str, text: str) -> bool:
    """A pattern that does not compile counts as a match: refusing keeps alerting."""
    try:
        return re.search(pattern, text, re.IGNORECASE) is not None
    except re.error:
        return True


def takedown_for(source: str | None, alert_class: str | None, severity: str, *,
                 bucket: str) -> _TakedownEntry | None:
    """The list entry that takes this publish down, or ``None`` (it sends)."""
    if os.environ.get(TAKEDOWN_ENV, "").lower() == "off" or severity.lower() == "critical":
        return None
    entries, patterns = _takedown_entries(bucket)
    hit = entries.get(alert_kind_key(source, alert_class))
    if hit is None:
        return None
    text = f"{source or ''} {alert_class or ''}"
    if any(_safe_search(p, text) for p in patterns):
        return None
    return hit


def chat_cooldown_key(source: str | None, message: str) -> str:
    """The identity a reader would call "the same alert again"."""
    folded = _SPACE.sub(" ", _DIGITS.sub("#", message)).strip().lower()
    return f"chat24h:{source or ''}:{folded[:2000]}"


# ── No operator action → no chat message ──
# The chat is for operator actions, the order book, pipeline status and
# market open/close; everything else belongs in the evening sweep's alert-log
# queue to avoid unactionable noise. A warning/error/critical whose sender
# declares NO operator action is recorded tracked-only: muted SNS topic,
# alert log, overseer bus, console, sweep — no Telegram.
#
# Only QUIETENS, and only on positive evidence: a declared `action=` (or a
# body "You:" line) that is not "nothing" keeps the chat, as does an explicit
# `destination`, `silent=False`, a cleared state, and the sources below whose
# messages ARE the exempt classes (trading, order book, pipeline status, market).
NO_ACTION_CHAT_EXEMPT_PREFIXES: Final[tuple[str, ...]] = (
    "crucible", "executor", "trading", "order", "pipeline", "market",
    "data-collection", "flow-doctor:sf-telegram-notifier",
)


def _no_action_held(
    source: str | None, severity: str, message: str, action: str | None,
) -> bool:
    """Should this emission stay off the chat because nobody has to act?"""
    if severity.lower() not in {"warning", "warn", "error", "critical"}:
        return False
    if (source or "").lower().startswith(NO_ACTION_CHAT_EXEMPT_PREFIXES):
        return False
    return not declares_operator_action(message, action)


# ── Environment-reachable dry-run + ad-hoc provenance ────
# Dry-run must be reachable without editing callers so detector checks do
# not page for synthetic conditions. Mark ad-hoc provenance on any alert
# that still reaches live transport so its origin is visible.
#
#: Environment variable that turns the dry-run on for every ``publish`` in the
#: process. ONE-WAY by construction (see :func:`_env_dry_run`).
DRY_RUN_ENV_VAR: Final[str] = "KREPIS_ALERT_DRY_RUN"
#: The exhaustive set of values that mean ON, lower-cased and stripped. A
#: closed set rather than a truthiness test: `KREPIS_ALERT_DRY_RUN=0` and
#: `=false` must mean OFF, and an unparseable value must mean OFF, because the
#: failure mode of guessing wrong here is a SUPPRESSED REAL ALERT.
DRY_RUN_TRUE_VALUES: Final[frozenset[str]] = frozenset({"1", "true", "yes"})

#: Environment variables whose presence proves a SCHEDULED context ran this
#: publish, so no provenance line is appended and the delivered bytes are
#: unchanged. Presence is the signal — the value is never read, because
#: `GITHUB_ACTIONS=true` and systemd's `JOURNAL_STREAM=8:12345` share nothing
#: but being set by the thing that started the process.
#:
#:   JOURNAL_STREAM / INVOCATION_ID  systemd sets both for every unit it runs
#:   GITHUB_ACTIONS / CI             GitHub Actions and the generic CI contract
#:   AWS_LAMBDA_FUNCTION_NAME        the Lambda runtime
#:   PYTEST_CURRENT_TEST             a test process (which `publish` already
#:                                   short-circuits unless a suite opts in via
#:                                   ALPHA_ENGINE_ALLOW_TEST_ALERTS). Listed so
#:                                   this lib's own suite and every consumer
#:                                   suite assert on the same bytes on a laptop
#:                                   and in CI — a message that differs between
#:                                   the two is a test that grades the runner.
#:
#: Additive by design: a new managed runtime adds a row here. The failure mode
#: of a MISSING row is a scheduled alert wearing an extra factual line; the
#: failure mode of a WRONG row is an ad-hoc page that stays anonymous, which is
#: the defect this exists to close. Err toward too few rows.
SCHEDULED_CONTEXT_ENV_VARS: Final[tuple[str, ...]] = (
    "JOURNAL_STREAM",
    "INVOCATION_ID",
    "GITHUB_ACTIONS",
    "CI",
    "AWS_LAMBDA_FUNCTION_NAME",
    "PYTEST_CURRENT_TEST",
)

#: Leading marker on the appended provenance line. Deliberately not a severity
#: word: the alert's severity is the caller's and this must not read as one.
PROVENANCE_PREFIX: Final[str] = "[ad-hoc]"

#: Characters kept from the hostname. A hostname is attacker-influencable in
#: principle and lands in a Telegram message and an SNS body; restricting it to
#: the DNS-label alphabet means nothing in it can be markup, a newline, or a
#: second line pretending to be part of the alert.
_HOST_SAFE = re.compile(r"[^A-Za-z0-9._-]")
_HOST_MAX_CHARS: Final[int] = 63


def _env_dry_run() -> bool:
    """Is the dry-run turned on by :data:`DRY_RUN_ENV_VAR`?

    One-way: this can only return True (turning a real publish into a
    dry-run). :func:`publish` never consults it to turn a caller's explicit
    ``dry_run=True`` off, so no environment can make a call site that asked
    for a dry-run send for real.
    """
    raw = os.environ.get(DRY_RUN_ENV_VAR)
    if raw is None:
        return False
    return raw.strip().lower() in DRY_RUN_TRUE_VALUES


def _scheduled_context_var() -> str | None:
    """Name of the variable proving a scheduled context, or ``None``.

    Returns the NAME rather than a bool so the reason is reportable and
    testable. An empty value does not count as set: systemd, Actions and the
    Lambda runtime all set a non-empty value, and an exported-but-empty
    variable is what a shell profile leaves behind.
    """
    for name in SCHEDULED_CONTEXT_ENV_VARS:
        if os.environ.get(name):
            return name
    return None


def _publishing_host() -> str:
    """Hostname for the provenance line, sanitised and never raising.

    ``socket.gethostname`` can fail on a misconfigured box. A provenance line
    is diagnostic metadata on somebody else's alert and must never be the
    reason that alert does not go out, so the failure is RECORDED (a WARNING
    naming it, plus a literal ``<host-unavailable>`` in the delivered line
    that a reader cannot mistake for a machine name) rather than raised.
    """
    try:
        raw = socket.gethostname()
    except Exception as exc:  # pragma: no cover - platform-dependent
        logger.warning(
            "alerts: socket.gethostname() failed (%s); the ad-hoc provenance "
            "line will name the pid only.", exc,
        )
        return "<host-unavailable>"
    cleaned = _HOST_SAFE.sub("", raw or "")[:_HOST_MAX_CHARS]
    return cleaned or "<host-unavailable>"


def _provenance_suffix() -> str | None:
    """The line to append, or ``None`` when a scheduled context ran this.

    ``None`` is the normal path and it is the one that must stay free: a
    scheduled unit's alert is byte-identical to what it was before this
    function existed.

    The wording is a STATEMENT of two facts and contains no imperative and no
    named surface to go and read — the two shapes the fleet alert-message lint
    fails (ALERT001 / ALERT002).
    """
    if _scheduled_context_var() is not None:
        return None
    return (
        f"\n{PROVENANCE_PREFIX} published outside a scheduled unit "
        f"and outside CI — host={_publishing_host()} pid={os.getpid()}"
    )


# ── Condition lifecycle: the open/clear pair ────
# Every alert this module publishes used to be WRITE-ONCE: a publisher emitted
# on detection and emitted nothing when the condition ended, so a page and a
# live outage were indistinguishable to every downstream consumer — a human
# reading a digest, the Overseer alert-drain (which ingests events as evidence
# of a CURRENT condition), and the console (whose last known state stayed the
# failure forever). The absence of a terminator must not render as an
# ongoing outage, indefinitely.
#
# The fix is a first-class LIFECYCLE on the record rather than a second prose
# email. A publisher that tracks a condition set declares which of three
# things this emission is:
#
#   opened      the condition was not present at the previous observation
#   still_open  the condition was present then and is present now
#   cleared     the condition was present then and is ABSENT now
#
# `state` rides on the `nousergon.alert.v1` event (additive, optional) so
# `alert_drain_ingest.py` and the console adapter can pair a page to its clear
# WITHOUT string-matching prose. `identity_key` is what they pair ON: the
# publisher's own stable identity for the condition (for box-health's timer
# findings, unit name + the failing run's InactiveExitTimestamp), deliberately
# NOT a computed relative age and not
# the message text.
#
# WHY identity_key IS SEPARATE FROM dedup_key EVEN WHEN THEY CARRY THE SAME
# STRING. dedup_key is a SUPPRESSION input: passing it makes `publish` check
# the S3 marker and skip. A clear that reused the page's dedup_key would be
# suppressed by the page's own still-live marker — the terminator swallowed by
# the mechanism that rate-limits the thing it terminates. So the clear carries
# `identity_key` (correlation, never suppression) and no `dedup_key`, and the
# drain's `compute_corr_key` reads `identity_key` first so both land on one
# incident anyway.
ALERT_STATE_OPENED: Final[str] = "opened"
ALERT_STATE_STILL_OPEN: Final[str] = "still_open"
ALERT_STATE_CLEARED: Final[str] = "cleared"
ALERT_STATES: Final[tuple[str, ...]] = (
    ALERT_STATE_OPENED,
    ALERT_STATE_STILL_OPEN,
    ALERT_STATE_CLEARED,
)

# Severity a recovery is published at. `info`, never `error`/`critical`:
# Severity does NOT gate delivery
# here (every severity reaches SNS, and reaches a Telegram destination) — it
# gates the phone push and WHICH destination. A clear that buzzes the
# operator's phone is a second alert, not
# a resolution, so the recovery is delivered and silent. `publish_clear` also
# forces `silent=True` explicitly rather than leaning on `info` being outside
# SEVERITY_PHONE_PUSH, so a future widening of that set cannot turn every
# all-clear in the fleet into a push.
CLEAR_SEVERITY: Final[str] = "info"

# Human-facing prefix on a cleared emission. A reader scanning a channel must
# be able to tell a resolution from a fresh page in the first two words,
# without parsing the JSON that machines read.
CLEAR_MESSAGE_PREFIX: Final[str] = "RESOLVED"


# ── Environment alert routing ──────────
# The environment decides where an alert goes BEFORE the tier registry, the
# log-chat fallback or the total-failure raise run, because each of
# those fails toward the operator's phone, which is right for prod and wrong
# for staging. `nousergon_lib.env` (the environment registry) declares
# `alert_routing` per environment: `page` (prod, and by schema the default)
# or `digest` (staging). Under `digest` there is one destination and no
# fallback: a JSON record in the environment's own crucible bucket under
# `alerts/{UTC date}/{event_id}.json`, which the daily digest's staging section
# and the console staging pane read. No Telegram, no SNS, no dedup, no tier
# lookup and no Overseer intake event (all prod surfaces).
#
# Fails UPWARD: NE_ENV unset, nousergon-lib absent, an unknown environment, a
# registry without the field, or any other error resolves to `page`, the
# unchanged path. Only an explicit registry `digest` changes anything.
ALERT_ROUTING_PAGE: Final[str] = "page"
ALERT_ROUTING_DIGEST: Final[str] = "digest"
DIGEST_RECORD_PREFIX: Final[str] = "alerts"
DIGEST_RECORD_SCHEMA: Final[str] = "krepis.alert_digest_record.v1"
#: The registry bucket role a digest record is written to (staging's own store).
DIGEST_BUCKET_ROLE: Final[str] = "crucible"

#: Declared S3 surface (``krepis.s3_surface``). The
#: only S3 write here is the digest record, and it happens only in an
#: environment whose registry says ``alert_routing: digest`` (staging), into
#: THAT environment's own ``crucible`` bucket under ``alerts/``. The bucket is
#: an environment fact, so no prod consumer's role is obliged to grant it; the
#: staging stack's roles grant ``alerts/`` themselves.
S3_SURFACE = (
    s3_surface.caller_supplied(
        "the digest record's bucket comes from the environment registry "
        "(NE_ENV with alert_routing=digest, staging only); prod roles never write it"
    ),
)


#: The delivery each registry-row ``send`` value means.
_SEND_TIER: Final[dict[str, str]] = {
    alert_send.SEND_PAGE: alert_tiers.TIER_PAGE,
    alert_send.SEND_SILENT: alert_tiers.TIER_NOTIFY_SILENT,
    alert_send.SEND_STORED: alert_tiers.TIER_TRACKED_ONLY,
}


class DigestEnvironment(Protocol):
    """The slice of ``nousergon_lib.env.Environment`` the digest writer reads."""

    name: str
    region: str

    def bucket(self, role: str) -> str: ...


def resolve_alert_routing() -> tuple[str, str, DigestEnvironment | None]:
    """``(routing, reason, environment)`` for this process; fails upward to ``page``.

    ``environment`` is the resolved ``nousergon_lib.env.Environment`` when the
    routing is ``digest`` (the writer needs its bucket and region), else ``None``.
    """
    name = os.environ.get("NE_ENV", "").strip()
    if not name:
        return ALERT_ROUTING_PAGE, "NE_ENV unset: the default environment pages", None
    try:
        # Imported by name: nousergon-lib is an OPTIONAL dependency of krepis,
        # so a static import would not resolve where it is absent.
        ne_env = importlib.import_module("nousergon_lib.env")
        resolve_env = cast("Callable[[str], DigestEnvironment]", getattr(ne_env, "resolve"))
        resolved = resolve_env(name)
        routing: object = getattr(resolved, "alert_routing", None)
    except Exception as exc:  # absent lib, unknown env, unreadable registry
        return (
            ALERT_ROUTING_PAGE,
            f"fail-upward: NE_ENV={name!r} did not resolve ({type(exc).__name__}: {exc})",
            None,
        )
    if routing == ALERT_ROUTING_DIGEST:
        return ALERT_ROUTING_DIGEST, f"NE_ENV={name!r}: registry alert_routing=digest", resolved
    if routing == ALERT_ROUTING_PAGE:
        return ALERT_ROUTING_PAGE, f"NE_ENV={name!r}: registry alert_routing=page", None
    return (
        ALERT_ROUTING_PAGE,
        f"fail-upward: NE_ENV={name!r} registry declares no usable alert_routing ({routing!r})",
        None,
    )


def _digest_s3_client(region: str) -> _DigestS3Client:
    import boto3  # pyright: ignore[reportMissingTypeStubs]  # boto3 ships no stubs

    return cast("_DigestS3Client", boto3.client("s3", region_name=region))  # pyright: ignore[reportUnknownMemberType]  # boto3 ships no stubs


def _write_digest_record(
    environment: DigestEnvironment, record: dict[str, object]
) -> tuple[ChannelResult, str | None]:
    """PUT one digest record; ``(result, s3_uri)``. Never raises."""
    try:
        import json
        import uuid
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc)
        event_id = f"{now.strftime('%Y%m%dT%H%M%S%fZ')}-{uuid.uuid4().hex[:12]}"
        bucket = environment.bucket(DIGEST_BUCKET_ROLE)
        key = f"{DIGEST_RECORD_PREFIX}/{now.strftime('%Y-%m-%d')}/{event_id}.json"
        body: dict[str, object] = {**record, "schema": DIGEST_RECORD_SCHEMA, "event_id": event_id, "published_at": now.isoformat()}
        _digest_s3_client(environment.region).put_object(
            Bucket=bucket,
            Key=key,
            Body=json.dumps(body, sort_keys=True).encode(),
            ContentType="application/json",
        )
    except Exception as exc:  # boto3 missing, denied, network, unknown role
        return ChannelResult(ok=False, detail=f"digest record write failed: {type(exc).__name__}: {exc}"), None
    uri = f"s3://{bucket}/{key}"
    return ChannelResult(ok=True, detail=f"digest record {uri}"), uri


class AlertDeliveryError(RuntimeError):
    """Every requested delivery surface failed. Raised by :func:`publish`.

    WHY THIS EXISTS
    -------------------------------------------
    Raise by default when nothing was delivered so callers cannot silently
    continue as if they had paged. A returned failure result can be ignored,
    hiding an ongoing regression from the operator.

    WHAT IT DOES NOT COVER
    ----------------------
    A partial failure is not this. One channel failing while another
    delivers is the designed behaviour (`PublishResult.sns` and
    `.telegram` are independent, and the module has always fanned out
    best-effort per channel). This is raised only when the alert reached
    *nothing*: no requested human channel, and not the machine-readable
    Overseer intake either.

    Raising prevents callers from continuing as if they had paged, but an
    unread exit code alone cannot make transport failure visible. An
    independent transport-liveness check must report on the console and
    render a missing verdict as `MISSED`.
    """


@dataclass
class ChannelResult:
    """Per-channel outcome from a :func:`publish` call."""

    ok: bool
    detail: str = ""


@dataclass
class PublishResult:
    """Aggregated outcome from a :func:`publish` call.

    ``sns`` and ``telegram`` are independent — a publish may succeed in
    one channel and fail in the other. :attr:`any_ok` is the typical
    caller gate (success = at least one channel delivered the alert);
    :attr:`all_ok` is the strict variant for callers that want both.

    When the caller passes ``dedup_key`` and an earlier publish for the
    same key is still within window, :attr:`dedup_skipped` is True and
    neither channel is attempted; :attr:`any_ok` still reports True
    (the alert is logically in the operator's hands by virtue of the
    earlier successful publish).

    A chat cooldown hold sets :attr:`chat_cooldown_held` and reports
    ``telegram.ok=False``. Successful delivery to the muted SNS topic
    keeps :attr:`any_ok` true. With Telegram alone, :attr:`any_ok` is false
    and the publish CLI exits 1, even if the intake event was recorded.
    """

    sns: ChannelResult = field(default_factory=lambda: ChannelResult(ok=False, detail="not attempted"))
    telegram: ChannelResult = field(default_factory=lambda: ChannelResult(ok=False, detail="not attempted"))
    #: Did the machine-readable Overseer intake event reach EITHER of its two
    #: transports (EventBridge, then the S3 drop zone)? ``None`` when emission
    #: was not attempted at all (dry-run, dedup skip, test guard). This
    #: is the third delivery surface; record its outcome explicitly so
    #: successful delivery can be distinguished from a logged failure.
    event_emitted: bool | None = None
    dedup_skipped: bool = False
    #: True when the 24h chat cooldown demoted this emission to tracked-only.
    chat_cooldown_held: bool = False
    #: True when no operator action was declared, so it was kept off the chat.
    no_action_held: bool = False
    #: The component row's decision (``page``/``silent``/``stored``), or None when no row decided.
    send: str | None = None
    #: How it was reached: ``row``, ``unset`` (no row: today's routing) or ``unreadable`` (today's routing).
    send_rule: str | None = None
    #: True when the take-down list (:data:`TAKEDOWN_KEY`) demoted this
    #: emission to tracked-only: an open incident owns its kind.
    taken_down: bool = False
    dedup_reason: str = ""
    #: Always False. The source mute it reported is removed; the take-down
    #: list (:data:`TAKEDOWN_KEY`, :attr:`taken_down`) is the only way to
    #: quiet an alert. Kept one release for readers that still test it.
    muted: bool = False
    #: Condition lifecycle this publish carried. Echoed back so a
    #: caller that computed it from a set difference can assert on it without
    #: re-deriving, and so a test can tell an ``opened`` from a ``cleared``.
    state: str = "opened"
    #: The condition identity a consumer pairs page-to-clear on; falls back to
    #: ``dedup_key`` when the caller passed one and no explicit identity.
    identity_key: str | None = None
    #: Which Telegram destination this publish resolved to — one of
    #: :data:`ALERT_DESTINATIONS`, or ``None`` when the Telegram leg was not
    #: reached at all (``telegram=False``, dry-run, dedup-skip, test-env
    #: guard). Machine-readable on purpose: a caller or a test asserting on
    #: routing must not have to parse :attr:`ChannelResult.detail` prose, and
    #: a test that asserts the message TEXT cannot catch a wrong TIER.
    telegram_destination: str | None = None
    #: Why the destination resolved the way it did — in particular, whether a
    #: non-pushing severity reached the operator chat because it was ROUTED
    #: there or because nothing else was configured (the routing fallback).
    destination_reason: str = ""

    # ── Delivery TIER ────────────────
    #: The delivery tier this emission resolved to, from the alert-class
    #: registry keyed on ``source`` — one of :data:`krepis.alert_tiers.TIERS`,
    #: or ``None`` when the tier gate was not reached (dry-run, test guard). This, not ``severity``, is what decided whether the operator's phone
    #: buzzed and whether the operator's inbox received anything.
    tier: str | None = None
    #: How the tier was derived: the matched registry class, a dynamic-row
    #: resolution, a collision resolved to the strictest claim, or a
    #: fail-upward. Recorded so a routed PAGE can be told from a fallback one.
    tier_reason: str = ""
    #: The registry class name that owns this source, when one matched.
    alert_class: str | None = None
    #: True when the source had no registry row or the registry was
    #: unreadable. The emission PAGED either way; this is what makes the gap
    #: countable rather than merely survivable.
    registry_drift: bool = False
    #: True only when the registry could not be read at all (as opposed to a
    #: readable registry lacking a row for the source). Implies
    #: ``registry_drift``; the emission paged either way.
    registry_unreadable: bool = False
    #: True when a ``page``-tier emission was delivered at ``notify-silent``
    #: because the condition has not yet survived ``page_after_consecutive``
    #: consecutive detections — a self-healing blip on a job whose own next
    #: run precedes any human action.
    streak_held: bool = False
    #: The environment's routing: ``page`` (the normal path) or
    #: ``digest`` (one record for the environment's daily digest, never a page).
    alert_routing: str = ALERT_ROUTING_PAGE
    #: Why :attr:`alert_routing` resolved the way it did (incl. a fail-upward).
    alert_routing_reason: str = ""
    #: Under ``digest``: the outcome of the record write, the ONLY channel.
    digest: ChannelResult | None = None
    #: Under ``digest``: the ``s3://`` URI of the record written.
    digest_record: str | None = None

    @property
    def any_ok(self) -> bool:
        if self.dedup_skipped:
            return True
        if self.digest is not None:
            return self.digest.ok
        return self.sns.ok or self.telegram.ok

    @property
    def all_ok(self) -> bool:
        if self.dedup_skipped:
            return True
        if self.digest is not None:
            return self.digest.ok
        return self.sns.ok and self.telegram.ok


def _resolve_sns_topic_arn(explicit: str | None) -> str | None:
    """Return the SNS topic ARN, resolving from env + STS if not explicit."""
    if explicit:
        return explicit
    from krepis.aws_region import resolve_region

    region = resolve_region()
    try:
        import boto3  # pyright: ignore[reportMissingTypeStubs]  # boto3 ships no stubs

        sts = cast("_StsClient", boto3.client("sts", region_name=region))  # pyright: ignore[reportUnknownMemberType]  # boto3 ships no stubs
        account_id = sts.get_caller_identity()["Account"]
    except Exception as exc:  # boto3 missing, STS unreachable, creds bad
        logger.warning("alerts.publish: SNS topic ARN resolution failed: %s", exc)
        return None
    return f"arn:aws:sns:{region}:{account_id}:{DEFAULT_SNS_TOPIC_NAME}"


def _muted_topic_arn(page_arn: str | None) -> str | None:
    """The declared zero-subscriber sibling of a resolved topic ARN, or
    ``None``.

    Reads :func:`krepis.alert_tiers.muted_sibling_topic_name`, which resolves
    the topic's sibling from the ``muted_topics`` block of the same published
    registry document :func:`~krepis.alert_tiers.resolve_tier` reads. Use the
    declared sibling rather than guessing `<topic>-muted`, because a naming
    convention does not establish that a topic exists or is authorized.

    ``None`` means "this topic has no declared muted sibling — publish to it
    unchanged": the email leg stays, the Telegram leg is still suppressed by
    the tier, and the caller sees a WARNING naming the gap. Losing the durable
    SNS record to a topic the caller's role may not be granted to publish to
    would be worse than one extra email. CloudWatch alarms publishing
    directly bypass this function, so their email leg must be controlled
    at the alarm layer.
    """
    if not page_arn:
        return None
    head, _, name = page_arn.rpartition(":")
    sibling = alert_tiers.muted_sibling_topic_name(name)
    if not sibling:
        logger.warning(
            "alerts: no muted sibling is declared in the published registry "
            "for SNS topic %r, so this non-page emission keeps the email leg. "
            "Add a `muted_topics` row for it in the published registry.", name,
        )
        return None
    return f"{head}:{sibling}"


#: Severities whose default ``Auto-fix:`` line is "none needed" rather than
#: the nightly-sweep fallback: nothing failed.
_AUTO_FIX_INFORMATIONAL_SEVERITIES: Final[frozenset[str]] = frozenset(
    {"info", "debug", "notice", "ok", "success"}
)


def _format_message(
    message: str,
    severity: str,
    source: str | None,
    state: str = ALERT_STATE_OPENED,
) -> str:
    """Prepend severity tag + source prefix (+ RESOLVED marker) to the body.

    ``opened`` and ``still_open`` render exactly as before — the lifecycle is
    carried on the event, not spelled into every page. Only ``cleared`` adds a
    visible marker, because a human scanning the channel has to tell a
    resolution from a fresh page without reading the JSON.
    """
    tag = f"[{severity.upper()}]"
    body = message
    if state == ALERT_STATE_CLEARED:
        body = f"{CLEAR_MESSAGE_PREFIX} — {message}"
    if source:
        return f"{tag} {source}: {body}"
    return f"{tag} {body}"


def _publish_sns(arn: str, message: str, subject: str | None = None) -> ChannelResult:
    try:
        import boto3  # pyright: ignore[reportMissingTypeStubs]  # boto3 ships no stubs

        region = arn.split(":")[3] if ":" in arn else DEFAULT_REGION
        client = cast("_SnsClient", boto3.client("sns", region_name=region))  # pyright: ignore[reportUnknownMemberType]  # boto3 ships no stubs
        # The SNS leg fans out to email, so it gets the same redaction pass as
        # the Telegram leg.
        kwargs: dict[str, str] = {"TopicArn": arn, "Message": redact_secrets(message)}
        if subject:
            # SNS subject is limited to 100 chars + ASCII + no newlines.
            cleaned = redact_secrets(subject).replace("\n", " ").replace("\r", " ")[:100]
            kwargs["Subject"] = cleaned
        resp = client.publish(**kwargs)
        return ChannelResult(ok=True, detail=resp.get("MessageId", "<no id>"))
    except Exception as exc:
        logger.warning("alerts.publish: SNS publish failed: %s", exc)
        return ChannelResult(ok=False, detail=f"sns error: {exc!r}")


def _resolve_log_chat() -> tuple[str | None, int | None]:
    """Resolve the non-operator Telegram destination from secrets.

    Returns ``(chat_id, message_thread_id)``; ``(None, None)`` when no log
    chat is configured. Both are optional secrets — an unconfigured fleet is
    the normal state, and :func:`resolve_destination` handles it by falling
    back rather than by dropping.

    A thread id that will not parse as an int is dropped with a WARNING and
    the chat is still used: a malformed topic id must degrade to "the log
    chat, no topic", never to "no delivery".

    **Neither resolved value is ever logged or returned in a message.** Both
    come from :func:`krepis.secrets.get_secret`, and a chat id addresses a
    channel this bot token can post into — it is credential-adjacent, and
    every surface that would carry it (WARNING logs, ``destination_reason``,
    ``ChannelResult.detail``) is shipped off the box. The WARNING below
    therefore reports that the topic id is unparseable and names the
    parameter to fix; it does not echo what was read.
    """
    from krepis.secrets import get_secret

    try:
        chat_id = get_secret(TELEGRAM_LOG_CHAT_PARAM, required=False)
    except Exception as exc:  # secrets backend unreachable — never fatal here
        logger.warning(
            "alerts: log-chat secret lookup failed (%s); routing falls back", exc
        )
        return None, None
    if chat_id in (None, ""):
        return None, None

    thread_id: int | None = None
    try:
        raw_thread = get_secret(TELEGRAM_LOG_THREAD_PARAM, required=False)
    except Exception:
        raw_thread = None
    if raw_thread not in (None, ""):
        try:
            thread_id = int(str(raw_thread).strip())
        except (TypeError, ValueError):
            # The VALUE is deliberately absent from this line. "which
            # parameter, and what is wrong with it" is the whole of what an
            # operator needs to fix it; the value itself would put a
            # secrets-resolved string into journald.
            logger.warning(
                "alerts: the configured Telegram log topic id is not an "
                "integer — delivering to the log chat without a thread. Fix "
                "the value of the %s parameter (value not logged).",
                TELEGRAM_LOG_THREAD_PARAM,
            )
    return str(chat_id), thread_id


def resolve_destination(
    severity: str,
    *,
    destination: str | None = None,
    console_artifact: str | None = None,
    log_chat_id: str | None = None,
) -> tuple[str, str]:
    """Decide which destination an emission goes to, and say why.

    Pure given its inputs — the secret lookup happens in
    :func:`_resolve_log_chat` and is passed in as ``log_chat_id`` — so the
    decision itself is testable without a secrets backend.

    Order, and the ONLY order (see the module docstring):

    1. An explicit ``destination`` is the caller's intent and is honoured
       where it can be. It is still subject to steps 3 and 4: asking for a
       log chat that is not configured, or for ``console_only`` with no
       artifact named, cannot delete a finding.
    2. A severity in :data:`SEVERITY_PHONE_PUSH` goes to the operator chat.
       Nothing overrides this away except an explicit ``destination``.
    3. Otherwise: the log chat if one is configured, else console-only if the
       caller supplied evidence of a durable surface.
    4. Otherwise: the operator chat, logged at WARNING. This is the
       delivery invariant — there is no fourth branch, and
       no branch that returns "delivered nowhere".

    :returns: ``(destination, reason)`` — ``reason`` is recorded on
        :attr:`PublishResult.destination_reason` so an operator reading a
        result can tell a ROUTED operator-chat delivery from a fallback one.
        It names the DESTINATION and, where it matters, whether a log chat
        was configured — a boolean. It NEVER carries a resolved chat or
        thread id: the reason is serialized into run logs, and the id is
        credential-adjacent (see the ``_PARAM`` naming note above).
        ``log_chat_id`` is read here only for its truthiness.
    """
    if destination is not None and destination not in ALERT_DESTINATIONS:
        raise ValueError(
            f"alerts: unknown destination {destination!r}; expected one of "
            f"{ALERT_DESTINATIONS}"
        )

    if destination == DESTINATION_OPERATOR_CHAT:
        return DESTINATION_OPERATOR_CHAT, "explicit destination=operator_chat"

    if destination == DESTINATION_LOG_CHAT:
        if log_chat_id:
            return (
                DESTINATION_LOG_CHAT,
                "explicit destination=log_chat; log_chat configured=True",
            )
        logger.warning(
            "alerts: destination=log_chat requested but %s is not configured — "
            "delivering to the OPERATOR chat instead. A finding is never "
            "dropped for want of routing config.",
            TELEGRAM_LOG_CHAT_PARAM,
        )
        return (
            DESTINATION_OPERATOR_CHAT,
            "fallback: destination=log_chat requested but log_chat "
            "configured=False",
        )

    if destination == DESTINATION_CONSOLE_ONLY:
        if console_artifact:
            return (
                DESTINATION_CONSOLE_ONLY,
                f"explicit destination=console_only, published to {console_artifact}",
            )
        logger.warning(
            "alerts: destination=console_only requested with no "
            "console_artifact naming where the finding IS published — "
            "delivering to the OPERATOR chat instead. console_artifact is the "
            "evidence that makes skipping the chat safe.",
        )
        return (
            DESTINATION_OPERATOR_CHAT,
            "fallback: destination=console_only requested with no console_artifact",
        )

    # ── Severity-derived routing (no explicit destination) ───────────────
    if severity.lower() in SEVERITY_PHONE_PUSH:
        return (
            DESTINATION_OPERATOR_CHAT,
            f"severity={severity!r} is an incident tier",
        )

    if log_chat_id:
        return (
            DESTINATION_LOG_CHAT,
            f"severity={severity!r} is not an incident tier; "
            f"log_chat configured=True",
        )

    if console_artifact:
        return (
            DESTINATION_CONSOLE_ONLY,
            f"severity={severity!r} is not an incident tier; also published to "
            f"{console_artifact}",
        )

    logger.warning(
        "alerts: severity=%r is not an incident tier, but neither %s nor a "
        "console_artifact is configured for this call — delivering to the "
        "OPERATOR chat. This is the fallback, not the intent: configure the "
        "log chat, or pass console_artifact naming the durable surface this "
        "finding is also published to. A finding is never dropped.",
        severity, TELEGRAM_LOG_CHAT_PARAM,
    )
    return (
        DESTINATION_OPERATOR_CHAT,
        f"fallback: severity={severity!r} is non-pushing; log_chat "
        f"configured=False and no console_artifact was supplied",
    )


def _publish_telegram(
    message: str,
    severity: str,
    silent: bool | None = None,
    *,
    destination: str = DESTINATION_OPERATOR_CHAT,
    chat_id: str | None = None,
    message_thread_id: int | None = None,
    parse_mode: str | None = TELEGRAM_PARSE_MODE,
    informational: bool = False,
) -> ChannelResult:
    """Send one message to the resolved Telegram ``destination``.

    ``chat_id`` / ``message_thread_id`` are the log-chat overrides;
    ``None`` means "the operator chat resolved from ``TELEGRAM_CHAT_ID``",
    which is what :func:`krepis.telegram.send_message` does by default.
    ``destination`` is carried through only to name itself in the returned
    :attr:`ChannelResult.detail` — the routing decision was already made by
    :func:`resolve_destination`. ``parse_mode`` is passed straight through to
    :func:`krepis.telegram.send_message`; the
    default is that function's own default, so no existing caller changes.
    """
    # OUTSIDE the try below, on purpose: a caller's typo (`"markdown"`) is a
    # defect at the call site, and the `except Exception` that turns a
    # transport failure into `ok=False` would otherwise swallow it — and with
    # SNS also delivering, `publish` would not even raise on total failure.
    _validate_parse_mode(parse_mode)
    try:
        from krepis.telegram import send_message

        # Every severity reaches the chat. `disable_push` only controls
        # whether THIS send also triggers a phone buzz (error/critical do;
        # everything else still posts, just without the buzz) — it is never
        # a delivery gate. See SEVERITY_PHONE_PUSH and the module docstring.
        #
        # `silent` is an explicit caller override of that severity-derived
        # decision, in BOTH directions — it is three-state:
        #   None  → keep the severity-derived default (SEVERITY_PHONE_PUSH)
        #   True  → force silent delivery, whatever the severity
        #   False → force the phone push, whatever the severity
        #
        # True exists so `publish_clear` does not depend on `info` staying
        # outside SEVERITY_PHONE_PUSH forever — a recovery must never
        # push, whatever that set becomes.
        #
        # False exists because a daily digest that MUST be seen is a
        # legitimate `info`-severity push. Severity is the ROUTING key, not
        # the push key: a report is not an incident and must not be published
        # at `error` merely to buzz a phone, nor must it be silent merely
        # because it is not an incident. Distinguish `False` from `None` so
        # an explicit push request cannot silently use the severity default.
        disable_push = severity.lower() not in SEVERITY_PHONE_PUSH
        if silent is not None:
            disable_push = bool(silent)
        # `parse_mode` is forwarded ONLY when a caller chose one. The default
        # is the transport's own default, and not naming it keeps the call
        # shape byte-identical for every existing caller AND every existing
        # test double of `send_message` (several accept an explicit kwarg
        # list, and an unexpected kwarg there would read as "Telegram
        # fan-out failed" — a fake transport failure manufactured by a
        # signature change).
        transport_kwargs: dict[str, str | None] = {}
        if parse_mode != TELEGRAM_PARSE_MODE:
            transport_kwargs["parse_mode"] = parse_mode
        # Informational: without the scope the transport would append its
        # default footer to a report `publish` deliberately left without one.
        # A context scope, not a kwarg, so test doubles of `send_message` with
        # an explicit kwarg list keep working (see the note above).
        from krepis.telegram import informational_scope

        with informational_scope(informational):
            ok = send_message(
                message,
                disable_notification=disable_push,
                chat_id=chat_id,
                message_thread_id=message_thread_id,
                **transport_kwargs,
            )
        # The destination is named in `detail` as well as on
        # `PublishResult.telegram_destination` so a human reading a CLI
        # stderr line (which prints only the detail) can tell the operator
        # channel from the log channel without re-running anything.
        detail = (
            f"sent (destination={destination})"
            if ok
            else f"send_message returned False (destination={destination})"
        )
        return ChannelResult(ok=bool(ok), detail=detail)
    except Exception as exc:  # send_message itself never raises, but defensive
        logger.warning("alerts.publish: Telegram fan-out failed: %s", exc)
        return ChannelResult(
            ok=False, detail=f"telegram error (destination={destination}): {exc!r}"
        )


def _dedup_marker_key(dedup_key: str) -> str:
    """Stable S3 key for a dedup_key marker under this module's namespace.

    Thin wrapper over :func:`krepis._dedup.marker_key` — kept as a
    module-level function (rather than inlining the call at each call
    site) so existing tests / callers that reach into
    ``alerts._dedup_marker_key`` keep working unchanged.
    """
    return _dedup.marker_key(dedup_key, marker_prefix=DEDUP_MARKER_PREFIX)


def _check_dedup_marker(
    bucket: str,
    marker_key: str,
    *,
    dedup_window_min: int | None,
) -> tuple[bool, str]:
    """Check whether a recent publish for this dedup_key is still in window.

    Thin wrapper over :func:`krepis._dedup.check_marker` — see that
    function's docstring for the fail-safe contract.
    """
    return _dedup.check_marker(bucket, marker_key, dedup_window_min=dedup_window_min)


def _write_dedup_marker(
    bucket: str,
    marker_key: str,
    *,
    dedup_key: str,
    formatted_message: str,
) -> None:
    """Persist (or refresh) the dedup marker after a successful publish.

    Thin wrapper over :func:`krepis._dedup.write_marker`.
    """
    _dedup.write_marker(
        bucket, marker_key,
        dedup_key=dedup_key, message_preview=formatted_message,
    )


def resolve_delivery_tier(
    source: str | None,
    severity: str,
    *,
    alert_class: str | None = None,
    state: str = ALERT_STATE_OPENED,
    episode_attributes: Mapping[str, object] | None = None,
) -> tuple[alert_tiers.TierDecision, alert_send.SendDecision]:
    """Resolve the declared tier and component send rule before runtime delivery holds."""
    row = alert_send.decide(source, alert_class)
    # Keep the tier registry's class metadata even when the component row sets the tier.
    decision = alert_tiers.resolve_tier(source, severity, episode_attributes)
    if row.send is None:
        return decision, row
    # Under a component row a clear is recorded, never pushed. A missing tier-registry class is not drift.
    return replace(
        decision,
        tier=alert_tiers.TIER_TRACKED_ONLY if state == ALERT_STATE_CLEARED else _SEND_TIER[row.send],
        reason=f"send={row.send} from the registry row of {row.component_id or row.kind}",
        registry_drift=False,
        registry_unreadable=False,
    ), row


def publish(
    message: str,
    *,
    severity: str = "error",
    source: str | None = None,
    sns: bool = True,
    telegram: bool = True,
    sns_topic_arn: str | None = None,
    dedup_key: str | None = None,
    dedup_window_min: int | None = DEFAULT_DEDUP_WINDOW_MIN,
    chat_cooldown: Literal["message", "key"] = "message",
    dedup_bucket: str | None = None,
    dry_run: bool = False,
    state: str = ALERT_STATE_OPENED,
    identity_key: str | None = None,
    silent: bool | None = None,
    destination: str | None = None,
    console_artifact: str | None = None,
    episode_attributes: Mapping[str, object] | None = None,
    raise_on_total_failure: bool = True,
    parse_mode: str | None = TELEGRAM_PARSE_MODE,
    auto_fix: str | None = None,
    resolution: str | None = None,
    impact: str | None = None,
    action: str | None = None,
    details_url: str | None = None,
    alert_class: str | None = None,
) -> PublishResult:
    """Fan out a failure alert to the operator-surveillance channels.

    Default: publish to both ``alpha-engine-alerts`` SNS (→ email) AND
    Telegram (``@nous_ergon_alerts_bot``). Pass ``sns=False`` /
    ``telegram=False`` to suppress individual channels (useful for
    tests, or for callers that have a narrower target).

    **Dedup** (v0.24.0). When ``dedup_key`` is provided, the call
    checks an S3 marker under ``_alerts/_dedup/`` named for the hashed key.
    If the marker exists and the last publish for that key is within
    ``dedup_window_min`` minutes (default ``60``; ``None`` = forever),
    the publish is suppressed and :attr:`PublishResult.dedup_skipped`
    is True. After a successful fresh publish, the marker is written
    (or refreshed) with an incremented ``publish_count``. Use cases:

    - **One email per cost anomaly** even when ``evaluate.py`` runs
      multiple times for the same date — pass a deterministic
      ``dedup_key`` derived from the anomaly inputs.
    - **One alert per Lambda canary rollback episode** even when 8
      Lambda repos cascade-fail from one shared lib regression — pass
      ``dedup_key=f"canary-rollback-{lib_pin_sha}"`` so the cascading
      deploys all collapse to one operator email.
    - **Once-per-hour throttling** on noisy WARN paths — pass any
      stable key + leave the default 60min window.

    Dedup is best-effort: any S3 error during the check falls through
    to publish (better an extra alert than a silent drop). Marker
    write failure after a successful publish is logged but does NOT
    propagate (worst case is one duplicate next call within window).

    :param message: The alert body. Severity tag + source prefix are
        prepended automatically (e.g. ``"[ERROR] spot_backtest.sh: <body>"``).
    :param severity: Free-form severity string. Delivered to both channels
        at every severity — ``error`` / ``critical`` additionally trigger a
        Telegram phone push; everything else still posts to the chat, only
        without the buzz (NOT suppressed; see :data:`SEVERITY_PHONE_PUSH`).
        The tag is uppercased in the rendered message.
    :param source: Optional source identifier (script path, repo, Lambda
        name) inserted between the tag and the message body. Helps the
        operator triage at a glance.
    :param episode_attributes: Per-episode facts the emitter knows and the
        alert CLASS does not — e.g. ``{"synthetic": True}`` for a deliberate
        fault-injection replay, or ``{"close_source": "substitution"}`` for a
        scheduled vendor swap. Matched against a registry row's
        ``episode_overrides``; ignored when the row declares none, which is
        every row today. See :func:`krepis.alert_tiers.resolve_tier`.
    :param raise_on_total_failure: When ``True`` (the default), raise
        :class:`AlertDeliveryError` if every requested human channel failed
        AND the Overseer intake event failed on both of its transports —
        i.e. the alert reached nothing at all. A partial failure never
        raises. Pass ``False`` only with a written rationale naming the
        failure mode being swallowed and the surface that records it.
    :param sns: When ``False``, skip the SNS publish entirely.
    :param telegram: When ``False``, skip the Telegram fan-out entirely.
    :param sns_topic_arn: Explicit topic ARN. Defaults to
        ``arn:aws:sns:{region}:{account_id}:alpha-engine-alerts`` resolved
        from env + STS.
    :param dedup_key: Opaque caller-chosen string. Same key + same
        window ⇒ at most one publish per window. ``None`` (default)
        disables dedup entirely; legacy callers behave unchanged.
    :param dedup_window_min: Window in minutes after which a fresh
        publish is allowed for the same ``dedup_key``. Default
        ``60``. Pass ``None`` for "forever" (publish once per
        ``dedup_key`` for the lifetime of the marker bucket).
    :param chat_cooldown: Identity for the 24-hour chat cooldown. The
        default, ``"message"``, folds digits and whitespace in the message
        and includes the source. Use ``"key"`` with a stable ``dedup_key``,
        such as a dated condition that should page again on the next date.
        Operator chat and log chat have separate cooldown receipts. In key
        mode the publish dedup window is also scoped to the chat destination,
        and a failed chat send can retry independently of an SNS delivery
        already recorded for that topic within the publish window.
    :param dedup_bucket: S3 bucket holding the markers. Defaults to
        ``alpha-engine-research`` (the shared corpus bucket).
    :param dry_run: Also turned on, for every ``publish`` in the process,
        by the ``KREPIS_ALERT_DRY_RUN`` environment variable
        (``1``/``true``/``yes``, case-insensitive) — the reachable form for
        a caller that cannot be edited. The variable is
        one-way: an explicit ``True`` here always wins, and no value of it
        can turn a caller's dry-run into a real send.
        When ``True``, short-circuits before the dedup
        check and before any boto3 client construction. Argument
        parsing, ``_format_message``, and (if ``sns`` and an explicit
        ``sns_topic_arn`` were given) topic-ARN echoing still run; no
        SNS publish, no Telegram call, no dedup marker write, and no
        Overseer intake event fire. Returns a :class:`PublishResult`
        with ``ok=True, detail="dry-run: would send"`` per attempted
        channel so callers verifying a delivery call site's shape exit
        ``0`` without paging the operator.
    :param state: Condition lifecycle for this emission — one of
        :data:`ALERT_STATES` (``opened`` / ``still_open`` / ``cleared``).
        Defaults to ``opened``, which is what every legacy call site
        means. Rides on the ``nousergon.alert.v1`` event so a consumer can
        pair a page to its terminator without string-matching prose. An
        unrecognised value raises :class:`ValueError` — a lifecycle field
        nobody validates is a field consumers cannot trust, and the
        fail-loud default applies.
    :param identity_key: The publisher's own stable identity for the
        CONDITION (not for this emission): a page and its later clear carry
        the same one. Correlation only — unlike ``dedup_key`` it never
        suppresses, which is what lets a clear reference a page whose dedup
        marker is still live. Defaults to ``dedup_key`` when that is set and
        this is not, so existing dedup-keyed publishers become pairable
        without touching their call sites.
    :param silent: Three-state explicit override of the severity-derived
        phone push, in BOTH directions. ``None`` (default) keeps the
        severity-derived behaviour (:data:`SEVERITY_PHONE_PUSH`). ``True``
        forces silent delivery — delivered to the chat, no phone push —
        whatever the severity. ``False`` forces the phone push whatever the
        severity, for the caller whose message must be SEEN at a non-incident
        severity (a daily digest is a legitimate ``info``-severity push).
        Neither value changes the destination: severity remains the routing
        key, and this argument is only the push key. Distinguishing ``False``
        from ``None`` prevents explicit push requests from becoming silent.
    :param parse_mode: Telegram parse mode for the body, passed through to
        :func:`krepis.telegram.send_message`.
        ``"Markdown"`` (default) is today's behaviour, byte for byte. ``"HTML"``
        sends the body unescaped — the caller owns the markup and has run every
        interpolated string through :func:`krepis.telegram.escape_html`,
        INCLUDING ``source``, which this function splices into the prefix
        verbatim. ``None`` sends plain text with no ``parse_mode`` key.
    :param auto_fix: Plain text saying what is being fixed automatically, who
        owns it and when — for example ``"retrying at 06:10 UTC; filed as
        example-repo#123 for tonight's sweep"``. Rendered as the
        ``Auto-fix:`` line on every channel. ``None`` falls back to
        :data:`krepis.telegram.AUTO_FIX_NOT_NEEDED` for a recovery or an
        info/debug message, and to :data:`krepis.telegram.DEFAULT_AUTO_FIX`
        otherwise. A body that already carries an ``Auto-fix:`` line keeps it.
    :param resolution: Plain text naming the tracked issue or in-flight PR
        that will end the problem, with a one-line plan — for example
        ``"example-repo#123 — widen the retry window"`` — or, when none
        exists, the options and a recommendation. Rendered as the
        ``Resolution:`` line directly under ``Auto-fix:`` on every channel.
        ``None`` falls back to
        :data:`krepis.telegram.AUTO_FIX_NOT_NEEDED` for a recovery or an
        info/debug message, and to :data:`krepis.telegram.DEFAULT_RESOLUTION`
        otherwise. A body that already carries a ``Resolution:`` line keeps it.
    :param impact: Why the operator should care — what breaks, for whom, by
        when. Rendered as ``Impact:``. Every non-informational alert should
        pass it; one that does not is logged ``ALERT_FOOTER_UNDECLARED``.
    :param details_url: Console page holding the persistent detail. When set,
        the Telegram leg sends only the brief form
        (:func:`krepis.telegram.brief_alert`): the message's first paragraph cut
        to three sentences, the Impact/Auto-fix/You lines and a link to this
        page. SNS email keeps the full body. A long body sent without one logs
        ``ALERT_DETAIL_UNLINKED`` so the sweep can count senders that owe a link.
    :param action: What the operator must do, with the exact link or command,
        rendered as ``You:``; ``None`` renders ``You: nothing.``.
        Info/debug/cleared messages with no ``auto_fix``/``action`` carry no
        footer at all.
    :param destination: Explicit override of the severity-derived Telegram
        destination — one of :data:`ALERT_DESTINATIONS`. ``None`` (default)
        derives it from ``severity``. An override is honoured where it can
        be, and is still subject to the fallback rule: asking for
        ``log_chat`` with no ``TELEGRAM_LOG_CHAT_ID`` configured, or for
        ``console_only`` with no ``console_artifact``, delivers to the
        operator chat and logs at WARNING rather than dropping the finding.
        An unrecognised value raises :class:`ValueError`.
    :param console_artifact: URI/identifier of the durable non-channel
        surface this finding is ALSO published to — a console artifact, a
        ``nousergon_lib.fleet_check_result`` envelope, an S3 key. Supplying
        it is what makes ``console_only`` legal: it is the evidence that the
        finding is readable somewhere the operator can find it without the
        chat. Do not pass it for a surface you did not actually write. It
        does not override an incident-tier severity — ``error``/``critical``
        still page.
    :param sns: SNS delivery is unaffected by all of the above. It is
        byte-identical at every severity and every destination; routing is a
        Telegram-only concept and the durable record never moves.
    :returns: :class:`PublishResult` — caller can inspect per-channel
        outcomes. :attr:`PublishResult.any_ok` is the typical success
        gate; :attr:`PublishResult.all_ok` is the strict variant.
        On dedup-skip, :attr:`PublishResult.dedup_skipped` is True and
        :attr:`PublishResult.dedup_reason` explains why.
    """
    if state not in ALERT_STATES:
        raise ValueError(
            f"alerts.publish: unknown state {state!r}; expected one of {ALERT_STATES}"
        )
    if chat_cooldown not in ("message", "key"):
        raise ValueError("alerts.publish: chat_cooldown must be 'message' or 'key'")
    if chat_cooldown == "key" and not dedup_key:
        raise ValueError("alerts.publish: chat_cooldown='key' requires a dedup_key")
    # An emission that carries a dedup_key already has a stable condition
    # identity; reuse it so pre-existing publishers pair for free. The reverse
    # is NEVER done — identity_key is not fed back into the dedup check, or a
    # clear would suppress itself against its own page's marker.
    effective_identity = identity_key or dedup_key

    result = PublishResult()
    result.state = state
    result.identity_key = effective_identity
    # A bad `parse_mode` is the caller's defect and raises HERE, before the
    # dry-run short-circuit, the test-env guard and the channel fan-out —
    # none of which may turn it into a quiet `ok=False`.
    _validate_parse_mode(parse_mode)
    formatted = _format_message(message, severity, source, state)

    # ── Ad-hoc provenance ──────────────────────────────
    # Appended to the DELIVERED TEXT only, and only when no scheduled context
    # is detectable. It cannot reach the dedup identity, which is
    # `sha1(dedup_key)` over the caller's own opaque string and never over the
    # message (see `_dedup_marker_key`), and it cannot reach the bus event,
    # which carries `body=message` — the caller's raw text — below. Marks,
    # never suppresses: the alert is delivered exactly as it would have been.
    # ── Auto-fix line ────────────────────────────────
    # Every alert says what is being fixed automatically. Added to the
    # delivered text on every channel (SNS email included), never to the ordinary
    # bus event's raw `body` or the dedup identity. Before the provenance suffix,
    # which stays the last line.
    # Informational (a report, a recovery, a digest) carries NO footer
    # (boilerplate under a report is noise). Everything
    # else carries Impact (when declared) / Auto-fix / Resolution (when
    # declared) / You — see `krepis.telegram.with_footer`.
    informational = is_informational(auto_fix) or (
        not (auto_fix or "").strip()
        and not (action or "").strip()
        and (
            state == ALERT_STATE_CLEARED
            or severity.lower() in _AUTO_FIX_INFORMATIONAL_SEVERITIES
        )
    )
    if informational:
        auto_fix = INFORMATIONAL
    elif not (impact or "").strip() and not has_auto_fix_line(formatted):
        # Measurable, not silent: the sweep counts senders that still owe
        # their alerts a "why it matters" line.
        logger.warning(
            "ALERT_FOOTER_UNDECLARED source=%s impact=%s auto_fix=%s",
            source, bool((impact or "").strip()), bool((auto_fix or "").strip()),
        )
    # Telegram's brief form is built from the caller's raw message, before
    # the full footer is attached to the SNS/email text below.
    telegram_text: str | None = None
    if (details_url or "").strip():
        telegram_text = brief_alert(
            _format_message(brief_headline(message, parse_mode), severity, source, state),
            details_url or "",
            impact=impact, auto_fix=auto_fix, action=action, parse_mode=parse_mode,
        )
    elif len((message or "").strip()) > BRIEF_MAX_CHARS:
        logger.warning(
            "ALERT_DETAIL_UNLINKED source=%s chars=%d", source, len(message.strip()),
        )
    formatted = with_footer(
        formatted, impact=impact, auto_fix=auto_fix, resolution=resolution,
        action=action, parse_mode=parse_mode,
    )

    provenance = _provenance_suffix()
    if provenance:
        formatted = f"{formatted}{provenance}"
        if telegram_text is not None:
            telegram_text = f"{telegram_text}{provenance}"
    if telegram_text is None:
        telegram_text = formatted

    # ── Environment-reachable dry-run ──────────────────
    # ONE-WAY, and the direction is the whole design: the variable can only
    # turn a real publish INTO a dry-run. An explicit `dry_run=True` is never
    # read back out of the environment, so nothing outside a call site can make
    # a call site that asked to be silent send for real.
    if not dry_run and _env_dry_run():
        dry_run = True
        # WARNING, not DEBUG. A suppressed publish that logged nothing is
        # indistinguishable afterwards from a delivered one, which is the
        # failure this whole change exists to prevent — one level down.
        logger.warning(
            "alerts.publish: SUPPRESSED by the environment — %s is set, so "
            "this alert was NOT delivered to any channel. severity=%r "
            "source=%r. Unset %s to deliver.",
            DRY_RUN_ENV_VAR, severity, source, DRY_RUN_ENV_VAR,
        )

    # ── Dry-run short-circuit ─────────────────────────────
    # Fires before the dedup check and before any boto3 client construction
    # (SNS ARN resolution's ``sts.get_caller_identity`` call included) so a
    # caller verifying a delivery call site's argument shape never pages
    # the operator and never depends on AWS credentials being present.
    # Deliberately does NOT attempt live SNS topic-ARN resolution — only an
    # already-explicit ``sns_topic_arn`` is echoed — so this path never
    # imports boto3. No dedup marker write, no Overseer intake event
    # (full suppression; no ``dry_run`` field added to the event schema).
    if dry_run:
        detail = "dry-run: would send"
        if sns:
            sns_detail = f"{detail} to {sns_topic_arn}" if sns_topic_arn else detail
            result.sns = ChannelResult(ok=True, detail=sns_detail)
        else:
            result.sns = ChannelResult(ok=True, detail="dry-run: sns disabled (sns=False)")
        if telegram:
            result.telegram = ChannelResult(ok=True, detail=detail)
        else:
            result.telegram = ChannelResult(ok=True, detail="dry-run: telegram disabled (telegram=False)")
        return result

    # ── Test-environment guard (defense-in-depth) ────────────────────────
    # NEVER fan out a real SNS / Telegram alert from inside a test process.
    # pytest sets ``PYTEST_CURRENT_TEST`` for the duration of each test; when
    # it is present we short-circuit to a no-op result so any consumer test
    # that exercises a ``publish`` call site without stubbing it cannot page
    # the operator for real. Consumer repos SHOULD also stub ``publish`` in
    # their own conftest; this shared guard catches forgotten stubs. Escape hatch:
    # ``ALPHA_ENGINE_ALLOW_TEST_ALERTS=1`` re-enables the real path — used
    # ONLY by this lib's own ``test_alerts`` suite, which deliberately
    # exercises the fan-out logic against mocked boto3 / Telegram transports.
    if os.environ.get("PYTEST_CURRENT_TEST") and not os.environ.get(
        "ALPHA_ENGINE_ALLOW_TEST_ALERTS"
    ):
        detail = "suppressed in test env (PYTEST_CURRENT_TEST set)"
        result.sns = ChannelResult(ok=False, detail=detail)
        result.telegram = ChannelResult(ok=False, detail=detail)
        return result

    # ── Environment alert routing ─────
    # After dry-run and the test guard (both still win), before the
    # tier gate, dedup and every channel. See resolve_alert_routing: only an
    # explicit registry `digest` leaves the normal path; everything else pages.
    routing, routing_reason, routing_env = resolve_alert_routing()
    result.alert_routing = routing
    result.alert_routing_reason = routing_reason
    if routing == ALERT_ROUTING_DIGEST and routing_env is not None:
        not_attempted = f"not attempted: alert_routing=digest ({routing_reason})"
        result.sns = ChannelResult(ok=False, detail=not_attempted)
        result.telegram = ChannelResult(ok=False, detail=not_attempted)
        result.destination_reason = routing_reason
        # The record leaves the process like an SNS body does, so it gets the
        # same redaction pass (the SNS leg below) to avoid writing secrets to S3.
        def _clean(value: object) -> object:
            return redact_secrets(value) if isinstance(value, str) else value

        record: dict[str, object] = {
            "env": routing_env.name,
            "message": _clean(formatted),
            "severity": severity,
            "source": _clean(source),
            "state": state,
            "identity_key": _clean(effective_identity),
            "auto_fix": _clean(auto_fix),
            "resolution": _clean(resolution),
            "host": _publishing_host(),
        }
        result.digest, result.digest_record = _write_digest_record(routing_env, record)
        if not result.digest.ok:
            # The digest is the only channel, so its failure is total
            # non-delivery: loud, and raised unless the caller opted out.
            detail = (
                f"NOUSERGON_ALERT_TOTAL_DELIVERY_FAILURE: alert_routing=digest and "
                f"{result.digest.detail}. severity={severity!r} source={source!r}."
            )
            logger.error(detail)
            if raise_on_total_failure:
                raise AlertDeliveryError(detail)
        return result

    bucket = dedup_bucket or DEFAULT_DEDUP_BUCKET

    # ── Delivery TIER gate ───────────
    # Runs BEFORE dedup, so a tracked-only emission still writes its dedup marker
    # and still lands on the bus — the tier changes WHERE it is delivered,
    # never WHETHER it is recorded.
    #
    # This is the line that stops severity from deciding delivery. Severity
    # remains diagnostic metadata and still picks the Telegram phone push
    # within the `page` tier; it no longer decides whether the operator is reached.
    decision, row = resolve_delivery_tier(
        source, severity, alert_class=alert_class, state=state, episode_attributes=episode_attributes,
    )
    result.tier = decision.tier
    result.tier_reason = decision.reason
    result.alert_class = alert_class or decision.alert_class
    result.send, result.send_rule = row.send, row.rule
    result.registry_drift = decision.registry_drift
    result.registry_unreadable = decision.registry_unreadable
    # A component row replaces the streak gate, the take-down list and the no-action hold.
    row_decides = row.send is not None
    if result.registry_drift:
        # ERROR, not WARNING: an unroutable source is a REGISTRY gap, and the
        # emission paged to cover for it. A WARNING is what this class of gap
        # wore for the whole time nobody counted it.
        logger.error(
            "alerts.publish: %s — this emission PAGED as the fail-upward "
            "default. Countable on the bus event's `registry_drift` field.",
            decision.reason,
        )

    # The consecutive-detection gate. A `page` row whose registry-derived
    # `page_after_consecutive` exceeds 1 belongs to a job that retries itself
    # before a human could act, so a first detection is delivered silently and
    # only a condition that SURVIVES pages. Errs upward on any uncertainty.
    if (
        not row_decides
        and decision.tier == alert_tiers.TIER_PAGE
        and decision.page_after_consecutive > 1
        and state != ALERT_STATE_CLEARED
        and effective_identity
    ):
        seen = alert_tiers.consecutive_count(bucket, effective_identity)
        if seen is None:
            result.tier_reason += (
                "; streak state unreadable — paging (the gate may only quieten "
                "an alert on positive evidence)"
            )
        else:
            streak = seen + 1
            alert_tiers.record_open(bucket, effective_identity, streak)
            if streak < decision.page_after_consecutive:
                result.tier = alert_tiers.TIER_NOTIFY_SILENT
                result.streak_held = True
                result.tier_reason += (
                    f"; held at notify-silent — detection {streak} of "
                    f"{decision.page_after_consecutive} required consecutive "
                    f"detections (the emitting job's own next run precedes any "
                    f"human action)"
                )

    # ── Take-down list (only quietens; never drops the bus event) ────────
    if not row_decides and result.tier != alert_tiers.TIER_TRACKED_ONLY:
        down = takedown_for(source, result.alert_class, severity, bucket=bucket)
        if down is not None:
            result.tier = alert_tiers.TIER_TRACKED_ONLY
            result.taken_down = True
            result.tier_reason += (
                f"; held tracked-only — taken down while {down.get('sev') or 'its incident'} "
                f"is open (kind {down.get('kind_key')})"
            )

    # ── No operator action → tracked-only ─────────────
    if (
        telegram
        and result.tier != alert_tiers.TIER_TRACKED_ONLY
        and state != ALERT_STATE_CLEARED
        and destination is None
        and silent is not False
        and not row_decides
        and _no_action_held(source, severity, message, action)
    ):
        result.tier = alert_tiers.TIER_TRACKED_ONLY
        result.no_action_held = True
        result.tier_reason += (
            "; held tracked-only — no operator action declared, so it goes to "
            "the alert log and the evening sweep, not the chat"
        )

    tier = result.tier
    resolved = None
    destination_reason = ""
    log_chat_id, log_thread_id = (None, None)
    settle_chat: Callable[[bool], None] | None = None
    if telegram and tier != alert_tiers.TIER_TRACKED_ONLY:
        # ── Destination resolution ───────────
        # Runs here rather than at the top of `publish` so the dry-run
        # short-circuit and the test-env guard keep their promise of
        # constructing no client and reading no secret. Every path out of
        # `resolve_destination` names a destination that DELIVERS: the
        # unconfigured case is the operator chat plus a WARNING, never a
        # drop.
        if destination != DESTINATION_OPERATOR_CHAT:
            # Skip the secret read entirely when the caller (or the severity,
            # checked below) can only mean the operator chat — an incident
            # must not wait on a secrets round-trip for a destination it was
            # never going to use.
            if (
                destination is not None
                or tier != alert_tiers.TIER_PAGE
                or severity.lower() not in SEVERITY_PHONE_PUSH
            ):
                log_chat_id, log_thread_id = _resolve_log_chat()
        # A notify-silent emission prefers the LOG chat when one is
        # configured: delivered and readable, out of the incident channel.
        # `resolve_destination`'s own fallback still applies — an unconfigured
        # log chat delivers to the operator chat rather than dropping the
        # finding.
        effective_destination = destination
        if effective_destination is None and row_decides and tier == alert_tiers.TIER_PAGE:
            # A row's page is for the operator, whatever severity was typed.
            effective_destination = DESTINATION_OPERATOR_CHAT
        if effective_destination is None and tier == alert_tiers.TIER_NOTIFY_SILENT:
            effective_destination = DESTINATION_LOG_CHAT
        resolved, destination_reason = resolve_destination(
            severity,
            destination=effective_destination,
            console_artifact=console_artifact,
            log_chat_id=log_chat_id,
        )

    # ── Dedup check (pre-publish) ────────────────────────────────────────
    keyed_marker = _dedup_marker_key(dedup_key) if dedup_key else None
    marker_key = keyed_marker
    if keyed_marker and chat_cooldown == "key" and resolved == DESTINATION_LOG_CHAT:
        # A recent log notice has its own publish receipt as well as its own
        # cooldown. The publish window must also leave an operator page free.
        marker_key = f"{keyed_marker.removesuffix('.json')}.log_notice.json"
    if marker_key:
        within_window, reason = _check_dedup_marker(
            bucket, marker_key, dedup_window_min=dedup_window_min,
        )
        if within_window:
            result.dedup_skipped = True
            result.dedup_reason = reason
            result.sns = ChannelResult(ok=False, detail="suppressed by dedup")
            result.telegram = ChannelResult(ok=False, detail="suppressed by dedup")
            logger.info(
                "alerts.publish: skipped publish for dedup_key=%r (%s)",
                dedup_key, reason,
            )
            return result

    sends_to_chat = resolved in (DESTINATION_OPERATOR_CHAT, DESTINATION_LOG_CHAT)
    keyed_chat = chat_cooldown == "key" and sends_to_chat
    awaiting_chat_delivery = False
    if sends_to_chat:
        if chat_cooldown == "key" and keyed_marker and dedup_key:
            # Keep keyed chat receipts under the existing dedup grant.
            cooldown_id = dedup_key
            cooldown_marker = f"{keyed_marker.removesuffix('.json')}.{resolved}.json"
        else:
            cooldown_id = chat_cooldown_key(source, message)
            cooldown_marker = _dedup.marker_key(
                cooldown_id, marker_prefix=CHAT_COOLDOWN_PREFIX,
            )
            if resolved == DESTINATION_LOG_CHAT:
                cooldown_marker = f"{cooldown_marker.removesuffix('.json')}.{resolved}.json"
        claimed, reason, settle_chat = _dedup.claim_chat_marker(
            bucket, cooldown_marker, dedup_key=cooldown_id,
            dedup_window_min=CHAT_COOLDOWN_MIN,
        )
        if not claimed:
            tier = result.tier = alert_tiers.TIER_TRACKED_ONLY
            result.chat_cooldown_held = True
            result.tier_reason += f"; held tracked-only — chat cooldown ({reason})"
            if keyed_chat:
                # A lease can hold this send while the other sender is still
                # trying Telegram. Only a confirmed cooldown can close retries.
                delivered, _ = _check_dedup_marker(
                    bucket, cooldown_marker, dedup_window_min=CHAT_COOLDOWN_MIN,
                )
                awaiting_chat_delivery = not delivered

    retryable_chat = keyed_chat and not result.chat_cooldown_held

    # ── Publish ──────────────────────────────────────────────────────────
    if sns:
        arn = _resolve_sns_topic_arn(sns_topic_arn)
        if arn is not None and tier != alert_tiers.TIER_PAGE:
            # `None` back from the rewrite means "no muted sibling declared" —
            # keep the caller's topic rather than dropping the record.
            # Topics without subscription filters email every emission, so
            # non-page emissions need a topic with no email subscriber.
            # The record is kept, not dropped.
            arn = _muted_topic_arn(arn) or arn
        if arn is None:
            result.sns = ChannelResult(ok=False, detail="topic ARN resolution failed")
        else:
            sns_marker = None
            sns_already_delivered = False
            if retryable_chat and keyed_marker:
                # Scope the receipt to the actual topic so a muted delivery
                # cannot suppress a later page. Write it before trying chat.
                sns_marker = _dedup.marker_key(
                    arn, marker_prefix=f"{keyed_marker.removesuffix('.json')}.sns",
                )
                sns_already_delivered, _ = _check_dedup_marker(
                    bucket, sns_marker, dedup_window_min=dedup_window_min,
                )
            if sns_already_delivered:
                result.sns = ChannelResult(ok=True, detail="already delivered within dedup window")
            else:
                subject = f"Alpha Engine alert [{severity.upper()}]"
                if source:
                    subject += f" — {source}"
                result.sns = _publish_sns(arn, formatted, subject=subject)
                if result.sns.ok and sns_marker and dedup_key:
                    _write_dedup_marker(
                        bucket, sns_marker,
                        dedup_key=dedup_key, formatted_message=formatted,
                    )

    telegram_delivered = False
    # An explicit push choice wins. Without one, a page row buzzes and
    # a page without a row keeps the severity default.
    chat_silent = silent if silent is not None else (
        tier != alert_tiers.TIER_PAGE or (False if row_decides else None)
    )

    def emit(handed_over: bool = False) -> bool:
        chat_options: fleet_events.ChatOptions = {}
        body = message
        if handed_over:
            body = _telegram.escape_for_delivery(_telegram.redact_message(telegram_text, parse_mode), parse_mode)
            chat_options.update(handed_over=True, disable_notification=chat_silent)
            if parse_mode is not None:
                chat_options["parse_mode"] = parse_mode
        return fleet_events.emit_alert_event(
            origin="alerts.publish",
            body=body,
            severity_raw=severity,
            source=source,
            dedup_key=dedup_key,
            channels={
                "sns": result.sns.ok if sns else None,
                "telegram": result.telegram.ok if telegram and not handed_over else None,
                **_telegram.delivery_evidence(telegram_delivered, telegram_text, action),
            },
            state=state,
            identity_key=effective_identity,
            delivery_tier=result.tier,
            alert_class=result.alert_class,
            registry_drift=result.registry_drift,
            registry_unreadable=result.registry_unreadable,
            send=result.send,
            send_rule=result.send_rule,
            **chat_options,
        )

    if telegram and tier == alert_tiers.TIER_TRACKED_ONLY:
        # TRACKED-ONLY: zero notification. The SNS leg above and the bus
        # event below carry the record; the detail says which of them did.
        # Intentional tracked-only routing counts as reaching its declared
        # surface. A cooldown hold records that the chat send was suppressed.
        result.telegram = ChannelResult(ok=not result.chat_cooldown_held)
    elif resolved is not None:
        result.telegram_destination = resolved
        result.destination_reason = destination_reason

        if resolved == DESTINATION_CONSOLE_ONLY:
            # Delivered, not dropped: the caller named the durable surface it
            # is published to, so `ok=True` — a Bash caller's `|| echo
            # 'alert failed'` fallback must not fire for a finding that IS
            # readable, and the SNS leg above already wrote the durable
            # record regardless.
            result.telegram = ChannelResult(
                ok=True,
                detail=(
                    f"not sent (destination={DESTINATION_CONSOLE_ONLY}); "
                    f"published to {console_artifact}"
                ),
            )
        else:
            # Suppress send_message's auto-emit hook — this publish call emits
            # one rich event itself below; without the guard every publish
            # would land twice on the Overseer intake bus.
            try:
                if alert_send.try_hand_over(row, destination, emit):
                    result.event_emitted = True
                    result.telegram = ChannelResult(ok=True, detail="handed over")
                else:
                    with fleet_events.suppress_emission():
                        result.telegram = _publish_telegram(
                            telegram_text,
                            severity=severity,
                            silent=chat_silent,
                            parse_mode=parse_mode,
                            informational=informational,
                            destination=resolved,
                            chat_id=log_chat_id if resolved == DESTINATION_LOG_CHAT else None,
                            message_thread_id=(
                                log_thread_id if resolved == DESTINATION_LOG_CHAT else None
                            ),
                        )
                        telegram_delivered = result.telegram.ok
            finally:
                if settle_chat is not None:
                    settle_chat(result.telegram.ok)

    # Leave the combined receipt open while keyed chat still needs delivery.
    chat_retry_pending = awaiting_chat_delivery or (retryable_chat and not result.telegram.ok)
    if (
        marker_key and dedup_key and not chat_retry_pending
        and (result.sns.ok or result.telegram.ok)
    ):
        _write_dedup_marker(
            bucket, marker_key,
            dedup_key=dedup_key, formatted_message=formatted,
        )

    # ── Overseer intake event (side-channel; best-effort, never raises) ──
    # Emitted only when channels were actually attempted: the test-env
    # guard and dedup-skip paths return earlier, so suppressed repeats and
    # test runs never reach the bus.
    if not result.event_emitted:
        result.event_emitted = emit()
    if telegram and tier == alert_tiers.TIER_TRACKED_ONLY:
        # Only now is it known who holds the record. A sender without AWS
        # credentials reaches neither, and must not claim otherwise.
        records = [name for name, wrote in (("SNS", result.sns.ok), ("the overseer bus", result.event_emitted)) if wrote]
        result.telegram.detail = (
            f"not sent (tier={alert_tiers.TIER_TRACKED_ONLY}); "
            f"{'recorded on ' + ' and '.join(records) if records else 'NOT RECORDED: neither SNS nor the overseer bus took it'}"
            f" — {result.tier_reason}"
        )

    # ── Total non-delivery is LOUD ───────────
    # Reached only when channels were actually attempted: dry-run, the test
    # guard and a dedup skip all return earlier, so none of
    # them can trip this.
    #
    # "Total" is deliberately strict. Every surface the caller ASKED for has
    # to have failed, AND the machine-readable Overseer intake has to have
    # failed on both of ITS transports. A partial failure stays exactly as it
    # was — per-channel best-effort — because a caller in a failure path that
    # reached one channel has been heard.
    #
    # A caller with a genuine reason to survive total non-delivery passes
    # `raise_on_total_failure=False`, which requires a written rationale naming the failure mode swallowed and the
    # surface that records it. There is no environment variable for this: a
    # tolerance that can be switched on from outside the call site is not
    # reviewable at the call site.
    requested_any_human_channel = sns or telegram
    if requested_any_human_channel and not result.any_ok and not result.event_emitted:
        detail = (
            f"NOUSERGON_ALERT_TOTAL_DELIVERY_FAILURE: alert reached NOTHING — "
            f"sns.ok={result.sns.ok} ({result.sns.detail}); "
            f"telegram.ok={result.telegram.ok} ({result.telegram.detail}); "
            f"overseer_event_emitted=False (both EventBridge and the S3 "
            f"fallback failed). severity={severity!r} source={source!r}. "
            f"The most common cause is an identity missing events:PutEvents "
            f"on the nousergon-alerts bus, sns:Publish on alpha-engine-alerts, "
            f"and s3:PutObject on overseer/intake-fallback/* — check with "
            f"`aws iam simulate-principal-policy`, not by reading a log."
        )
        # ERROR, not WARNING: a WARNING is what this failure wore for the
        # whole time it was invisible.
        logger.error(detail)
        if raise_on_total_failure:
            raise AlertDeliveryError(detail)

    return result


def publish_clear(
    message: str,
    *,
    identity_key: str,
    source: str | None = None,
    sns: bool = True,
    telegram: bool = True,
    sns_topic_arn: str | None = None,
    dry_run: bool = False,
    destination: str | None = None,
    console_artifact: str | None = None,
    alert_class: str | None = None,
) -> PublishResult:
    """Publish the terminator for a condition previously alerted on.

    The other half of the open/clear pair. A
    publisher that keeps a set of currently-true conditions calls this for
    each condition that has left the set, passing the SAME ``identity_key``
    the page carried.

    Three things are fixed here rather than left to the caller, because each
    of them was got wrong at least once by a call site that tried:

    - **``severity="info"``.** A recovery is not an incident. It is still
      delivered on both channels — severity has never been a delivery gate
      here.
    - **``silent=True``.** Explicitly, not by relying on ``info`` sitting
      outside :data:`SEVERITY_PHONE_PUSH`. A clear that buzzes a phone is a
      second alert.
    - **no ``dedup_key``.** The identity travels as ``identity_key``, which
      correlates without suppressing. Passing the page's dedup key here would
      let the page's own live marker swallow its terminator.

    **Routing is inherited, not special-cased.** A clear is published at
    ``info``, so it resolves to the same non-operator destination any other
    non-incident severity does — the log chat when one is configured, the
    console when the caller names an artifact, and the operator chat (with a
    WARNING) when neither exists. ``destination`` / ``console_artifact``
    pass straight through to :func:`publish`. A recovery landing in the
    incident channel was the most-reported instance of the noise this tier
    exists to remove, and it is fixed by the general rule rather than by a
    branch that only clears take.

    :param message: What cleared, in the publisher's own words. The
        ``RESOLVED — `` marker is prepended by :func:`_format_message`.
    :param identity_key: The originating page's condition identity. Required
        — a clear nobody can pair to a page is prose, which is the thing this
        primitive exists to stop emitting.
    :returns: :class:`PublishResult`, same contract as :func:`publish`.
    """
    if not identity_key:
        raise ValueError(
            "alerts.publish_clear: identity_key is required — an unpairable "
            "clear is prose, not a terminator"
        )
    # Reset the consecutive-detection streak: the condition ended, so the
    # NEXT occurrence is a fresh first detection and must not inherit credit
    # from this one. Best-effort — a failed reset errs UPWARD (the next
    # occurrence pages sooner), which is the safe direction.
    if not dry_run:
        alert_tiers.clear_streak(DEFAULT_DEDUP_BUCKET, identity_key)

    return publish(
        message,
        severity=CLEAR_SEVERITY,
        source=source,
        sns=sns,
        telegram=telegram,
        sns_topic_arn=sns_topic_arn,
        dedup_key=None,
        dry_run=dry_run,
        state=ALERT_STATE_CLEARED,
        identity_key=identity_key,
        silent=True,
        destination=destination,
        console_artifact=console_artifact,
        alert_class=alert_class,
    )


# ─── CLI entry ──────────────────────────────────────────────────────────────
# Designed for Bash callers that need failure surveillance from a script
# (spot dispatcher `cleanup` traps, deploy.sh rollback branches, etc.).
# Mirrors the the transparency CLI ``python -m`` pattern so
# Bash callers reach this primitive without bootstrapping a full Python
# project. Exit code is 0 if *any* channel succeeded, 1 if both failed.


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m krepis.alerts",
        description=(
            "Publish a failure alert to alpha-engine's operator-surveillance "
            "channels (SNS topic alpha-engine-alerts + Telegram). Designed "
            "for Bash callers — exit code 0 if any channel succeeded, 1 if "
            "both failed. Never raises."
        ),
    )
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    pub = subparsers.add_parser("publish", help="Publish an alert message.")
    pub.add_argument("--message", required=True, help="Alert body text.")
    pub.add_argument(
        "--severity",
        default="error",
        help=(
            "Severity tag (default: error). Delivered at every severity — "
            "'error' and 'critical' additionally trigger a Telegram phone "
            "push; all others still post to the channel, just without the "
            "buzz (never suppressed)."
        ),
    )
    pub.add_argument(
        "--source",
        default=None,
        help=(
            "Optional source identifier (script path, repo, Lambda name) "
            "rendered between the severity tag and the message body."
        ),
    )
    pub.add_argument(
        "--auto-fix",
        default=None,
        help=(
            "What is being fixed automatically, who owns it and when. "
            "Rendered as the alert's 'Auto-fix:' line; omitted means the "
            "default line (nightly sweep) is used."
        ),
    )
    pub.add_argument(
        "--resolution",
        default=None,
        help=(
            "The tracked issue or PR that will resolve the problem, with a "
            "one-line plan. Rendered as the alert's 'Resolution:' line; "
            "omitted means the default line (none tracked yet; nightly sweep "
            "files one) is used."
        ),
    )
    pub.add_argument(
        "--impact",
        default=None,
        help="Why the operator should care. Rendered as the 'Impact:' line.",
    )
    pub.add_argument(
        "--action",
        default=None,
        help=(
            "What the operator must do (link or exact command). Rendered as "
            "the 'You:' line; omitted renders 'You: nothing.'."
        ),
    )
    pub.add_argument(
        "--details-url",
        default=None,
        help=(
            "Console page holding the persistent detail. Telegram then gets a "
            "brief: first paragraph (max 3 sentences), Impact/Auto-fix/You and "
            "this link. Email keeps the full body."
        ),
    )
    pub.add_argument("--no-sns", action="store_true", help="Skip SNS publish.")
    pub.add_argument("--no-telegram", action="store_true", help="Skip Telegram fan-out.")
    pub.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Verify the delivery call site's argument shape without "
            "sending anything: runs arg parsing + message formatting, "
            "attempts no SNS publish, no Telegram call, writes no dedup "
            "marker, and never constructs a boto3 client. Exits 0. "
            "Use this to smoke-test a call site's flags instead of "
            "issuing a real (or synthetic-ERROR) alert. "
            "The environment variable KREPIS_ALERT_DRY_RUN=1 does the same "
            "for every publish in the process, including from callers that "
            "expose no flag. Demonstrate that a detector "
            "FIRES this way; never by forcing its input condition true "
            "against the live transport."
        ),
    )
    pub.add_argument(
        "--sns-topic-arn",
        default=None,
        help=(
            "Override the SNS topic ARN. Defaults to "
            "arn:aws:sns:{region}:{account_id}:alpha-engine-alerts."
        ),
    )
    pub.add_argument(
        "--dedup-key",
        default=None,
        help=(
            "Optional opaque dedup key. When set, ``publish`` checks an "
            "S3 marker first and suppresses the alert if an earlier "
            "publish for the same key is within --dedup-window-min. "
            "Use for cost anomalies / canary rollback episodes / any "
            "noisy WARN path that benefits from rate-limiting. Bash "
            "callers typically pass a bucketed timestamp, e.g. "
            "--dedup-key \"canary-rollback-$(date -u +%%Y%%m%%d%%H)\"."
        ),
    )
    pub.add_argument(
        "--chat-cooldown",
        choices=("message", "key"),
        default="message",
        help="24-hour chat cooldown identity. Key mode requires --dedup-key.",
    )
    pub.add_argument(
        "--dedup-window-min",
        type=int,
        default=DEFAULT_DEDUP_WINDOW_MIN,
        help=(
            f"Window in minutes after which a fresh publish is allowed for "
            f"the same --dedup-key (default: {DEFAULT_DEDUP_WINDOW_MIN}). "
            "Pass 0 for 'forever' (publish once per --dedup-key for the "
            "lifetime of the marker bucket)."
        ),
    )
    pub.add_argument(
        "--dedup-bucket",
        default=None,
        help=(
            f"S3 bucket holding the dedup markers. Defaults to "
            f"{DEFAULT_DEDUP_BUCKET!r}."
        ),
    )
    pub.add_argument(
        "--state",
        default=ALERT_STATE_OPENED,
        choices=list(ALERT_STATES),
        help=(
            "Condition lifecycle for this emission (default: opened). "
            "Rides on the nousergon.alert.v1 event so a consumer can pair a "
            "page to its terminator. Prefer the `clear` subcommand over "
            "`publish --state cleared`: it also forces info severity and "
            "silent delivery."
        ),
    )
    pub.add_argument(
        "--alert-class",
        default=None,
        help=(
            "The kind of alert, when one source sends several (e.g. "
            "box_health.timer_failed). The component registry row's send "
            "decision is looked up by this, else by --source."
        ),
    )
    pub.add_argument(
        "--identity-key",
        default=None,
        help=(
            "Stable identity of the CONDITION (not this emission), carried "
            "by both the page and its later clear. Correlation only — never "
            "suppression. Defaults to --dedup-key when that is given."
        ),
    )
    pub.add_argument(
        "--destination",
        default=None,
        choices=list(ALERT_DESTINATIONS),
        help=(
            "Override the severity-derived Telegram destination: "
            "operator_chat (the incident channel), log_chat "
            "(TELEGRAM_LOG_CHAT_ID), or console_only (no Telegram send, "
            "legal only with --console-artifact). Never drops the finding: "
            "an unconfigured log chat or a console_only with no artifact "
            "falls back to the operator chat and logs a WARNING."
        ),
    )
    pub.add_argument(
        "--console-artifact",
        default=None,
        help=(
            "URI of the durable surface this finding is ALSO published to "
            "(console artifact, fleet_check_result envelope, S3 key). This "
            "is the evidence that makes console_only delivery safe — pass it "
            "only for a surface you actually wrote."
        ),
    )

    clr = subparsers.add_parser(
        "clear",
        help=(
            "Publish the terminator for a condition previously alerted on: "
            "info severity, silent delivery (no phone push), state=cleared, "
            "no dedup. Bash callers that track a condition set call this for "
            "each condition that has LEFT the set."
        ),
    )
    clr.add_argument(
        "--message", required=True,
        help="What cleared, in the publisher's own words. 'RESOLVED — ' is prepended.",
    )
    clr.add_argument(
        "--alert-class",
        default=None,
        help=(
            "The kind of alert, when one source sends several (e.g. "
            "box_health.timer_failed). The component registry row's send "
            "decision is looked up by this, else by --source."
        ),
    )
    clr.add_argument(
        "--identity-key", required=True,
        help=(
            "The originating page's condition identity. Required: an "
            "unpairable clear is prose, not a terminator."
        ),
    )
    clr.add_argument(
        "--source", default=None,
        help="Source identifier, matching the page's --source.",
    )
    clr.add_argument("--no-sns", action="store_true", help="Skip SNS publish.")
    clr.add_argument("--no-telegram", action="store_true", help="Skip Telegram fan-out.")
    clr.add_argument(
        "--sns-topic-arn", default=None, help="Override the SNS topic ARN.",
    )
    clr.add_argument(
        "--dry-run", action="store_true",
        help="Verify the call site's argument shape without sending anything.",
    )
    clr.add_argument(
        "--destination",
        default=None,
        choices=list(ALERT_DESTINATIONS),
        help=(
            "Override the severity-derived Telegram destination: "
            "operator_chat (the incident channel), log_chat "
            "(TELEGRAM_LOG_CHAT_ID), or console_only (no Telegram send, "
            "legal only with --console-artifact). Never drops the finding: "
            "an unconfigured log chat or a console_only with no artifact "
            "falls back to the operator chat and logs a WARNING."
        ),
    )
    clr.add_argument(
        "--console-artifact",
        default=None,
        help=(
            "URI of the durable surface this finding is ALSO published to "
            "(console artifact, fleet_check_result envelope, S3 key). This "
            "is the evidence that makes console_only delivery safe — pass it "
            "only for a surface you actually wrote."
        ),
    )

    args = parser.parse_args(argv)

    if args.cmd == "clear":
        logging.basicConfig(level=logging.WARNING)
        clear_result = publish_clear(
            args.message,
            identity_key=args.identity_key,
            source=args.source,
            sns=not args.no_sns,
            telegram=not args.no_telegram,
            sns_topic_arn=args.sns_topic_arn,
            dry_run=args.dry_run,
            destination=args.destination,
            console_artifact=args.console_artifact,
            alert_class=args.alert_class,
        )
        print(
            f"alerts.clear: identity_key={args.identity_key!r} "
            f"sns.ok={clear_result.sns.ok} ({clear_result.sns.detail}); "
            f"telegram.ok={clear_result.telegram.ok} ({clear_result.telegram.detail})",
            file=sys.stderr,
        )
        return 0 if clear_result.any_ok else 1

    logging.basicConfig(level=logging.WARNING)

    # CLI convention: --dedup-window-min 0 = forever; map to None for the
    # Python API (whose default is 60 + None=forever).
    window_min: int | None
    if args.dedup_window_min == 0:
        window_min = None
    else:
        window_min = args.dedup_window_min

    try:
        result = publish(
            args.message,
            severity=args.severity,
            source=args.source,
            sns=not args.no_sns,
            telegram=not args.no_telegram,
            sns_topic_arn=args.sns_topic_arn,
            dedup_key=args.dedup_key,
            chat_cooldown=args.chat_cooldown,
            dedup_window_min=window_min,
            dedup_bucket=args.dedup_bucket,
            dry_run=args.dry_run,
            state=args.state,
            identity_key=args.identity_key,
            destination=args.destination,
            console_artifact=args.console_artifact,
            auto_fix=args.auto_fix,
            resolution=args.resolution,
            impact=args.impact,
            action=args.action,
            details_url=args.details_url,
            alert_class=args.alert_class,
        )
    except AlertDeliveryError as exc:
        # The CLI is the Bash-caller surface, so the diagnosis goes to stderr
        # as one greppable line and the exit code is 1. Not re-raised: a
        # traceback out of `python -m krepis.alerts` tells a shell caller
        # nothing the message does not, and it buries the marker.
        print(f"alerts.publish: {exc}", file=sys.stderr)
        return 1

    # One-line status to stderr (stdout reserved for structured output if
    # any caller starts parsing it). Bash callers can ignore.
    if result.dedup_skipped:
        print(
            f"alerts.publish: dedup_skipped=True ({result.dedup_reason})",
            file=sys.stderr,
        )
    else:
        print(
            f"alerts.publish: sns.ok={result.sns.ok} ({result.sns.detail}); "
            f"telegram.ok={result.telegram.ok} ({result.telegram.detail}); "
            f"destination={result.telegram_destination}",
            file=sys.stderr,
        )

    return 0 if result.any_ok else 1


if __name__ == "__main__":
    sys.exit(main())
