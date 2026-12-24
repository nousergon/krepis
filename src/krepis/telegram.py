"""
Telegram push-notification client for Alpha Engine modules.

Consolidation substrate for Telegram sends across consumer repos. Before this
module, ``alpha-engine/executor/notifier.py`` was the only Telegram producer
and duplicated token/chat_id resolution, markdown escaping, and the
fire-and-forget request shape inline. With the executor surveillance Lambda
arc (ROADMAP L1067, 2026-05-13), a second producer (``alpha-engine-research``)
needs the same send path — consolidating here prevents the
"two writers diverged silently" antipattern.

**Public API:**

- :func:`send_message` — primitive single-message send. Returns ``bool``,
  never raises. Misconfigured secrets resolve to a logged warning + ``False``,
  not an exception, so caller code can be fire-and-forget at every site.
- :func:`send_rollup` — convenience wrapper that joins a list of findings
  into a single bulleted message, defaulting to ``disable_notification=True``
  (in-channel surveillance digest without push buzz).

**Severity tiering via ``disable_notification``.** Telegram's
``disable_notification`` flag delivers the message into the chat silently —
visible in-channel but no phone-buzz notification. Use this to send a single
channel both loud (critical alerts: daemon-down, position drawdown) and
silent (surveillance digests: untouched buy-candidates). Critical alerts:
``send_message(text)`` (defaults to push). Informational digests:
``send_rollup(findings)`` (defaults to silent). The alert-event severity is
declared explicitly with ``send_message(..., severity=..., source=...)``;
omitting it keeps the one-release fallback derived from
``disable_notification`` and logs a deprecation line.

**Secret resolution.** Both ``TELEGRAM_BOT_TOKEN`` and ``TELEGRAM_CHAT_ID``
are loaded via :func:`krepis.secrets.get_secret` with
``required=False``. If either is absent, the call logs a warning and returns
``False`` — matches the legacy ``notifier.py`` behavior so callers can be
configured-or-no-op without conditional branching.

**Failure behavior.** Network errors, HTTP non-200 responses, and timeouts
are logged at WARNING and returned as ``False``. No exceptions propagate.
This is by design — a failed Telegram notification must never block trade
execution or surveillance Lambda completion.

**Message length.** ``text`` over ``TELEGRAM_MESSAGE_MAX_CHARS`` (4096, the
Bot API's hard limit) is truncated rather than sent as-is and rejected —
config-I3301: an oversized message used to fail Telegram silently (HTTP 400)
while a parallel SNS publish in the same ``krepis.alerts.publish`` call
succeeded, masking the failure entirely from the caller.

**Migration arc**: ``alpha-engine-config/private-docs/ROADMAP.md`` L1067
("Intraday data store → executor surveillance Lambda"), PR 1 of the 3-PR
sequence.
"""

from __future__ import annotations

import contextlib
import contextvars
import inspect
import json
import logging
import re
from collections.abc import Generator
from typing import Final

import requests

from krepis import alert_send, fleet_events
from krepis.logging import redact_secrets
from krepis.secrets import get_secret

#: Markers :func:`redact_secrets` writes (`<REDACTED>`, `<AWS_ACCESS_KEY_REDACTED>`...).
_REDACTION_MARKER_RE = re.compile(r"<([A-Z_]*REDACTED)>")

logger = logging.getLogger(__name__)

TELEGRAM_API_URL: Final[str] = "https://api.telegram.org/bot{token}/sendMessage"
TELEGRAM_TIMEOUT_SEC: Final[int] = 5
PARSE_MODE: Final[str] = "Markdown"
# Telegram's hard per-message limit (Bot API `sendMessage.text`). A message
# over this returns HTTP 400 with no partial delivery — and until
# config-I3301, that failure was silent from the caller's perspective
# whenever a parallel channel (e.g. `krepis.alerts.publish`'s SNS leg)
# succeeded, masking it. First observed live 2026-07-22:
# `alpha-engine-dashboard/infrastructure/alert_on_failure.sh` builds its
# message from up to 30 raw `journalctl` lines with no length guard.
TELEGRAM_MESSAGE_MAX_CHARS: Final[int] = 4096
#: The parse modes a caller may ask for (alpha-engine-config-I9925). ``None``
#: is also accepted and means "send with NO ``parse_mode`` key" — plain text —
#: which is distinct from the default: the payload omits the key rather than
#: sending ``null``, because Telegram rejects an explicit null.
PARSE_MODE_HTML: Final[str] = "HTML"
PARSE_MODES: Final[tuple[str, ...]] = (PARSE_MODE, PARSE_MODE_HTML)
# Telegram's 400 `description` when the entity parser reaches the end of the
# body with an entity still open, or meets a tag it does not know. The same
# marker opens BOTH the Markdown-v1 and the HTML variants (measured against the
# Bot API: `can't parse entities: Can't find end of the entity starting at
# byte offset 355` for v1, `can't parse entities: Unsupported start tag "x" at
# byte offset 3` and `... Unclosed start tag at byte offset 12` for HTML), so
# one predicate covers every mode this module can send. See
# `_is_entity_parse_error` for why this is matched on text rather than a
# status code.
_ENTITY_PARSE_ERROR_MARKER: Final[str] = "can't parse entities"
#: Tags Telegram's HTML mode accepts. Anything else is an "Unsupported start
#: tag" 400 and, on our side, a truncation boundary that must not be crossed.
_HTML_TAGS: Final[frozenset[str]] = frozenset({
    "b", "strong", "i", "em", "u", "ins", "s", "strike", "del", "span",
    "tg-spoiler", "tg-emoji", "a", "code", "pre", "blockquote",
})


#: The label every Telegram alert body carries (Brian, 2026-10-23: "when we
#: post any alert or error in telegram i want a description of what solution
#: is being automatically implemented"). Rule: observability-policy.md
#: § Notification — auto-fix line. :func:`send_message` guarantees it: a body
#: without the line gets one appended, so no sender can skip it.
AUTO_FIX_LABEL: Final[str] = "Auto-fix:"
#: Appended when the sender declared nothing. Honest about what happens by
#: default: every send lands on the overseer alert intake, and the nightly
#: sweep owns failures nobody else owns. A sender that has a real automatic
#: fix (a retry, a self-heal, a filed issue with an owner) passes
#: ``auto_fix=`` to say so; this default is the fallback, not the target.
DEFAULT_AUTO_FIX: Final[str] = (
    "none declared; tonight's sweep (7pm PT) root-causes it and files the fix."
)
#: What an informational message (a report, a recovery, a digest) passes as
#: ``auto_fix``. It is a SENTINEL, not text: an informational message carries
#: NO footer at all (Brian, 2026-11-04: "Any error or alert that is not
#: including this information is just causing noise" -- two "none needed"
#: lines under a report are exactly that noise).
AUTO_FIX_NOT_NEEDED: Final[str] = "none needed (informational, nothing is broken)."
#: Alias that reads as what it is at a call site.
INFORMATIONAL: Final[str] = AUTO_FIX_NOT_NEEDED


_INFORMATIONAL_SCOPE: "contextvars.ContextVar[bool]" = contextvars.ContextVar(
    "krepis_telegram_informational", default=False
)


@contextlib.contextmanager
def informational_scope(active: bool = True) -> "Generator[None, None, None]":
    """Sends inside this scope carry no footer (``krepis.alerts.publish`` uses
    it for info/debug/cleared messages)."""
    token = _INFORMATIONAL_SCOPE.set(bool(active))
    try:
        yield
    finally:
        _INFORMATIONAL_SCOPE.reset(token)


def is_informational(auto_fix: str | None) -> bool:
    """True when ``auto_fix`` marks the message as informational (no footer)."""
    return (auto_fix or "").strip() == AUTO_FIX_NOT_NEEDED or _INFORMATIONAL_SCOPE.get()


#: Brian, 2026-11-04: every alert says what the issue is, WHY he should care,
#: and whether it is fixed automatically or what he must do. ``Impact:`` is
#: the why; ``You:`` is the operator action ("nothing." when the auto-fix
#: covers it). Rule: observability-policy.md § Notification — auto-fix line.
IMPACT_LABEL: Final[str] = "Impact:"
ACTION_LABEL: Final[str] = "You:"
#: Rendered when the sender declared no operator action.
DEFAULT_ACTION: Final[str] = "nothing."
# A caller-written line counts in any of the three body formats:
# `Auto-fix: x`, `*Auto-fix:* x`, `<b>Auto-fix:</b> x` (case-insensitive,
# at the start of a line, optionally after an emoji/bullet).
_AUTO_FIX_RE = re.compile(
    r"(?im)^[ \t]*(?:[-•*_]|[^\w\s<]{1,2})?[ \t]*(?:<b>|<strong>)?[*_]?"
    r"auto-fix[*_]?[ \t]*:"
)


def has_auto_fix_line(text: str) -> bool:
    """True when ``text`` already carries an ``Auto-fix:`` line."""
    return bool(_AUTO_FIX_RE.search(text or ""))


def auto_fix_line(auto_fix: str | None = None, parse_mode: str | None = PARSE_MODE) -> str:
    """Render the ``Auto-fix:`` line for ``parse_mode``.

    ``auto_fix`` is plain text; under HTML it is escaped here. An empty or
    missing value falls back to :data:`DEFAULT_AUTO_FIX` — the field is never
    blank.
    """
    detail = (auto_fix or "").strip() or DEFAULT_AUTO_FIX
    if parse_mode == PARSE_MODE_HTML:
        return f"<b>{AUTO_FIX_LABEL}</b> {escape_html(detail)}"
    if parse_mode == PARSE_MODE:
        return f"*{AUTO_FIX_LABEL}* {detail}"
    return f"{AUTO_FIX_LABEL} {detail}"


def with_auto_fix(
    text: str,
    auto_fix: str | None = None,
    parse_mode: str | None = PARSE_MODE,
) -> str:
    """Return ``text`` with an ``Auto-fix:`` line, appending one if absent.

    A line the caller already wrote wins over ``auto_fix``: the body is the
    caller's, and two contradictory lines are worse than one.
    """
    if has_auto_fix_line(text):
        return text
    return f"{text}\n\n{auto_fix_line(auto_fix, parse_mode)}"


#: The second footer label (Brian, 2026-10-24: "All errors and alerts from
#: now on should be paired with an issue/method for resolution"). Rule:
#: observability-policy.md § Notification — auto-fix line (§7.4b, the
#: resolution half). ``Auto-fix:`` says what runs by itself; ``Resolution:``
#: names the tracked issue or in-flight PR that will END the problem, or says
#: none is tracked and who files one with the options and a recommendation.
#: :func:`send_message` guarantees it exactly as it guarantees ``Auto-fix:``.
RESOLUTION_LABEL: Final[str] = "Resolution:"
#: Kept for callers that render it themselves. The transport no longer
#: appends it: a default Resolution line under a default Auto-fix line said
#: the same thing twice (Brian, 2026-11-04). It never invents an issue number.
DEFAULT_RESOLUTION: Final[str] = (
    "none tracked yet; tonight's sweep (7pm PT) files one with options."
)
#: What an informational message says when its sender declared nothing.
RESOLUTION_NOT_NEEDED: Final[str] = AUTO_FIX_NOT_NEEDED
_RESOLUTION_RE = re.compile(
    r"(?im)^[ \t]*(?:[-•*_]|[^\w\s<]{1,2})?[ \t]*(?:<b>|<strong>)?[*_]?"
    r"resolution[*_]?[ \t]*:"
)


def has_resolution_line(text: str) -> bool:
    """True when ``text`` already carries a ``Resolution:`` line."""
    return bool(_RESOLUTION_RE.search(text or ""))


def resolution_line(
    resolution: str | None = None, parse_mode: str | None = PARSE_MODE
) -> str:
    """Render the ``Resolution:`` line for ``parse_mode``.

    ``resolution`` is plain text; under HTML it is escaped here. An empty or
    missing value falls back to :data:`DEFAULT_RESOLUTION`.
    """
    detail = (resolution or "").strip() or DEFAULT_RESOLUTION
    if parse_mode == PARSE_MODE_HTML:
        return f"<b>{RESOLUTION_LABEL}</b> {escape_html(detail)}"
    if parse_mode == PARSE_MODE:
        return f"*{RESOLUTION_LABEL}* {detail}"
    return f"{RESOLUTION_LABEL} {detail}"


def with_resolution(
    text: str,
    resolution: str | None = None,
    parse_mode: str | None = PARSE_MODE,
) -> str:
    """Return ``text`` with a ``Resolution:`` line, appending one if absent.

    A line the caller already wrote wins over ``resolution``.
    """
    if has_resolution_line(text):
        return text
    return f"{text}\n{resolution_line(resolution, parse_mode)}"


_IMPACT_RE = re.compile(
    r"(?im)^[ \t]*(?:[-•*_]|[^\w\s<]{1,2})?[ \t]*(?:<b>|<strong>)?[*_]?"
    r"impact[*_]?[ \t]*:"
)
_ACTION_RE = re.compile(
    r"(?im)^[ \t]*(?:[-•*_]|[^\w\s<]{1,2})?[ \t]*(?:<b>|<strong>)?[*_]?"
    r"you[*_]?[ \t]*:"
)


def _label_line(label: str, detail: str, parse_mode: str | None) -> str:
    if parse_mode == PARSE_MODE_HTML:
        return f"<b>{label}</b> {escape_html(detail)}"
    if parse_mode == PARSE_MODE:
        return f"*{label}* {detail}"
    return f"{label} {detail}"


def impact_line(impact: str, parse_mode: str | None = PARSE_MODE) -> str:
    """Render the ``Impact:`` line (why the operator should care)."""
    return _label_line(IMPACT_LABEL, impact.strip(), parse_mode)


def action_line(action: str | None = None, parse_mode: str | None = PARSE_MODE) -> str:
    """Render the ``You:`` line; ``None``/blank renders :data:`DEFAULT_ACTION`."""
    return _label_line(ACTION_LABEL, (action or "").strip() or DEFAULT_ACTION, parse_mode)


#: Canonical footer order: why it matters, what fixes it, what tracks it,
#: what the operator does.
_FOOTER_FIELDS: Final[tuple[str, ...]] = ("impact", "auto_fix", "resolution", "action")


def _footer_regex(field: str) -> "re.Pattern[str]":
    return {
        "impact": _IMPACT_RE,
        "auto_fix": _AUTO_FIX_RE,
        "resolution": _RESOLUTION_RE,
        "action": _ACTION_RE,
    }[field]


def _footer_plan(
    text: str,
    *,
    impact: str | None,
    auto_fix: str | None,
    resolution: str | None,
    action: str | None,
    parse_mode: str | None,
) -> dict[str, str]:
    """Rendered lines for the footer fields ``text`` does not already carry.

    Informational messages (``auto_fix`` is :data:`INFORMATIONAL`) get none.
    A body whose sender wrote its own ``Auto-fix:`` line owns its footer: only
    fields the sender ALSO passed explicitly are added, never a default — a
    default ``You: nothing.`` under a hand-written "this is Brian's call" line
    would contradict it. Otherwise ``Auto-fix:`` and ``You:`` always render
    (with defaults), ``Impact:`` and ``Resolution:`` only when declared.
    """
    if is_informational(auto_fix):
        return {}
    owned = has_auto_fix_line(text)
    plan: dict[str, str] = {}
    declared = {
        "impact": (impact or "").strip(),
        "auto_fix": (auto_fix or "").strip(),
        "resolution": (resolution or "").strip(),
        "action": (action or "").strip(),
    }
    for field in _FOOTER_FIELDS:
        if _footer_regex(field).search(text or ""):
            continue
        value = declared[field]
        if not value and (owned or field in ("impact", "resolution")):
            continue
        if field == "impact":
            plan[field] = impact_line(value, parse_mode)
        elif field == "auto_fix":
            plan[field] = auto_fix_line(value, parse_mode)
        elif field == "resolution":
            plan[field] = resolution_line(value, parse_mode)
        else:
            plan[field] = action_line(value, parse_mode)
    return plan


#: Brian, 2026-11-04: a Telegram alert is two or three sentences plus a link to
#: the console page that holds the details, never the details themselves.
BRIEF_MAX_SENTENCES: Final[int] = 3
BRIEF_MAX_CHARS: Final[int] = 320
DETAILS_TEXT: Final[str] = "Details on console"
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")


def brief_headline(message: str, parse_mode: str | None = PARSE_MODE) -> str:
    """The first paragraph of ``message``, cut to :data:`BRIEF_MAX_SENTENCES`
    sentences and :data:`BRIEF_MAX_CHARS` characters (an ellipsis marks a cut).

    Under ``parse_mode="HTML"`` either cut can drop a closing tag the caller
    wrote (``<b>A. B. C. D.</b>``) or land inside one (``<a href="…``), and
    Telegram rejects the whole message for an unclosed or partial tag. So in
    that mode a trailing partial tag is dropped and every tag still open is
    re-closed, with room for the closers reserved inside the char budget —
    the same repair :func:`_truncate_html` makes for long bodies.
    """
    para = (message or "").strip().split("\n\n", 1)[0].strip()
    para = " ".join(line.strip() for line in para.splitlines() if line.strip())
    sentences = _SENTENCE_END_RE.split(para)
    out = " ".join(sentences[:BRIEF_MAX_SENTENCES])
    html = parse_mode == PARSE_MODE_HTML
    reserve = _max_open_tag_closer_length(out) if html else 0
    cut = len(out) > BRIEF_MAX_CHARS
    if cut:
        out = out[: max(BRIEF_MAX_CHARS - 1 - reserve, 0)]
    if html:
        lt = out.rfind("<")
        if lt != -1 and out.find(">", lt) == -1:
            out = out[:lt]
    if cut:
        out = out.rstrip() + "…"
    if html:
        out += "".join(f"</{tag}>" for tag in reversed(_open_tags(out)))
    return out


def details_line(url: str, parse_mode: str | None = PARSE_MODE) -> str:
    """A link to the console page carrying the alert's persistent detail."""
    url = url.strip()
    if parse_mode == PARSE_MODE_HTML:
        return f'<a href="{escape_html(url)}">{DETAILS_TEXT}</a>'
    # Markdown gets the bare URL, not ``[text](url)``: :func:`send_message`
    # escapes ``[`` and ``]`` for that mode, which turned the link into
    # literal ``[Details on console](…)`` text. Telegram links a bare URL.
    return f"{DETAILS_TEXT}: {url}"


def brief_alert(
    headline: str,
    details_url: str,
    *,
    impact: str | None = None,
    auto_fix: str | None = None,
    action: str | None = None,
    parse_mode: str | None = PARSE_MODE,
) -> str:
    """The short Telegram form: ``headline``, then ``Impact:`` and ``Auto-fix:``
    (not for informational messages), ``You:`` only when an action is declared,
    then the console link. ``Resolution:`` lives on the console page."""
    lines = [headline]
    if not is_informational(auto_fix):
        if (impact or "").strip():
            lines.append(impact_line(impact or "", parse_mode))
        lines.append(auto_fix_line(auto_fix, parse_mode))
        if (action or "").strip():
            lines.append(action_line(action, parse_mode))
    lines.append(details_line(details_url, parse_mode))
    return "\n".join(lines)


def with_footer(
    text: str,
    *,
    impact: str | None = None,
    auto_fix: str | None = None,
    resolution: str | None = None,
    action: str | None = None,
    parse_mode: str | None = PARSE_MODE,
) -> str:
    """Return ``text`` carrying the alert footer (see :func:`_footer_plan`).

    Lines go at the tail as one block, or — when the sender wrote its own
    ``Auto-fix:`` line — ``Impact:`` directly above it and the rest directly
    under it, so the block reads together.
    """
    plan = _footer_plan(
        text, impact=impact, auto_fix=auto_fix, resolution=resolution,
        action=action, parse_mode=parse_mode,
    )
    if not plan:
        return text
    if has_auto_fix_line(text):
        out = text
        after = [plan[f] for f in ("resolution", "action") if f in plan]
        if after:
            out = _insert_after_line(out, _AUTO_FIX_RE, "\n".join(after))
        m = _AUTO_FIX_RE.search(out)
        if "impact" in plan and m is not None:
            out = f"{out[:m.start()]}{plan['impact']}\n{out[m.start():]}"
        return out
    block = "\n".join(plan[f] for f in _FOOTER_FIELDS if f in plan)
    return f"{text}\n\n{block}"


def _split_line(text: str, pattern: "re.Pattern[str]") -> tuple[str, str | None]:
    """Pull the first line matching ``pattern`` out of ``text``."""
    m = pattern.search(text)
    if not m:
        return text, None
    end = text.find("\n", m.start())
    end = len(text) if end == -1 else end
    line = text[m.start():end]
    rest = (text[: m.start()] + text[end:]).rstrip("\n")
    return rest, line


def _insert_after_line(text: str, pattern: "re.Pattern[str]", line: str) -> str:
    """Insert ``line`` right after the first line matching ``pattern``."""
    m = pattern.search(text)
    if not m:
        return f"{text}\n{line}"
    end = text.find("\n", m.start())
    if end == -1:
        return f"{text}\n{line}"
    return f"{text[:end]}\n{line}{text[end:]}"


def _is_entity_parse_error(description: str) -> bool:
    """True when a Telegram 400 was caused by unparseable entities, in any mode.

    Telegram returns HTTP 400 for many unrelated conditions (chat not found,
    bot blocked, message too long), and the status code alone cannot tell them
    apart — only the ``description`` string can. Matching on it is therefore
    not a shortcut; it is the only signal the API provides.

    Deliberately narrow: a formatting failure is the one 400 that a plain-text
    retry can fix. Retrying the others would send the same doomed request
    twice and delay the failure log. Markdown v1 and HTML share the marker (see
    the constant), so a caller switching modes does not switch off the retry.
    """
    return _ENTITY_PARSE_ERROR_MARKER in description.lower()


def escape_html(text: str) -> str:
    """Escape ``& < >`` so ``text`` renders literally under ``parse_mode="HTML"``.

    Under HTML mode the CALLER owns the markup — a heading is ``<b>…</b>`` in
    the text it passes — so :func:`send_message` escapes nothing for that mode
    (escaping the whole body would destroy the caller's own tags). Every piece
    of interpolated content therefore goes through this first. It is public
    because it is the caller's job; keeping it private would make every caller
    write its own, which is how three escapers diverge.

    Only the three characters Telegram's HTML parser treats as syntax are
    escaped. Quotes are not: they are only special inside an attribute value,
    which this helper is not for (a caller building ``<a href="…">`` escapes
    the URL as an attribute itself).
    """
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _validate_parse_mode(parse_mode: "str | None") -> None:
    """Fail loud on a mode this module cannot escape or truncate for.

    A typo like ``"markdown"`` (Telegram is case-sensitive: it accepts
    ``Markdown`` and ``MarkdownV2``, not ``markdown``) would otherwise be sent
    as-is, rejected with a 400 that looks like a formatting error, and then
    retried as plain text — a silent downgrade of every message from that
    caller. Raising at the call site is the honest outcome: the caller asked
    for something this transport does not do.
    """
    if parse_mode is not None and parse_mode not in PARSE_MODES:
        raise ValueError(
            f"parse_mode must be one of {PARSE_MODES!r} or None (plain text), "
            f"got {parse_mode!r}"
        )


def _truncate_for_telegram(text: str, limit: int = TELEGRAM_MESSAGE_MAX_CHARS) -> str:
    """Truncate ``text`` to fit Telegram's ``TELEGRAM_MESSAGE_MAX_CHARS``
    hard limit, appending a marker noting how much was cut. No-op when
    already within the limit.

    Keeps the HEAD of the message and truncates the TAIL: callers
    front-load the identifying summary (severity/source/what-failed) per
    ``krepis.alerts._format_message``'s convention and append supplementary
    detail (journal excerpts, stack traces, findings lists) after — so
    trimming the tail preserves the part an operator needs to triage at a
    glance, at the cost of the least-essential detail.
    """
    if len(text) <= limit:
        return text
    suffix = f"\n…(truncated, showing {limit} of {len(text)} chars)"
    keep = limit - len(suffix)
    return text[:keep] + suffix


def _truncate_html(text: str, limit: int = TELEGRAM_MESSAGE_MAX_CHARS) -> str:
    """Truncate an HTML-mode body to a TAG BOUNDARY, then close what is open.

    :func:`_truncate_for_telegram` cuts at a character count. Under
    ``parse_mode="HTML"`` a cut can land inside ``<co`` (Telegram: "Unsupported
    start tag"), inside ``<a href="…`` (attribute never closed), or after a
    ``<pre>`` whose ``</pre>`` was in the discarded tail ("Unclosed start
    tag") — each of which rejects the WHOLE message, which is the outcome the
    truncation existed to prevent (alpha-engine-config-I9925, gotcha 3). So:

    1. cut at the same character budget as plain truncation;
    2. drop a trailing partial tag (a ``<`` with no ``>`` after it);
    3. re-close, innermost first, every tag still open at the cut, so the
       marker itself renders as plain text rather than inside a code block.

    The budget for step 3's closers is reserved up front from the worst case
    (the deepest nesting the body actually has), so the result never exceeds
    ``TELEGRAM_MESSAGE_MAX_CHARS``. Entities (``&lt;``) are never split: a cut
    inside ``&am`` renders those characters literally, which is ugly and
    accepted, not a rejection.
    """
    if len(text) <= limit:
        return text
    suffix = f"\n…(truncated, showing {limit} of {len(text)} chars)"
    keep = limit - len(suffix)
    # Reserve room for the closers of the deepest nesting in the whole body:
    # cheaper than iterating, and the over-reservation is at most a few tags.
    keep -= _max_open_tag_closer_length(text)
    keep = max(keep, 0)
    head = text[:keep]
    lt = head.rfind("<")
    if lt != -1 and head.find(">", lt) == -1:
        head = head[:lt]
    closers = "".join(f"</{tag}>" for tag in reversed(_open_tags(head)))
    return head + closers + suffix


def _open_tags(fragment: str) -> list[str]:
    """The stack of Telegram-HTML tags still open at the end of ``fragment``."""
    stack: list[str] = []
    i = 0
    while True:
        i = fragment.find("<", i)
        if i == -1:
            break
        j = fragment.find(">", i)
        if j == -1:
            break
        inner = fragment[i + 1 : j].strip()
        i = j + 1
        if not inner:
            continue
        closing = inner.startswith("/")
        name = inner.lstrip("/").split()[0].lower() if inner.lstrip("/").split() else ""
        if name not in _HTML_TAGS:
            continue
        if closing:
            if name in stack:
                # Pop to and including the matching opener; Telegram nests
                # strictly, so anything above it was already malformed.
                while stack and stack[-1] != name:
                    stack.pop()
                if stack:
                    stack.pop()
        else:
            stack.append(name)
    return stack


def _max_open_tag_closer_length(text: str) -> int:
    """Characters the closers would need at the deepest nesting in ``text``."""
    deepest = 0
    stack: list[str] = []
    i = 0
    while True:
        i = text.find("<", i)
        if i == -1:
            break
        j = text.find(">", i)
        if j == -1:
            break
        inner = text[i + 1 : j].strip()
        i = j + 1
        parts = inner.lstrip("/").split()
        name = parts[0].lower() if parts else ""
        if name not in _HTML_TAGS:
            continue
        if inner.startswith("/"):
            if name in stack:
                while stack and stack[-1] != name:
                    stack.pop()
                if stack:
                    stack.pop()
        else:
            stack.append(name)
            deepest = max(deepest, sum(len(f"</{t}>") for t in stack))
    return deepest


def _escape_markdown(text: str) -> str:
    """Escape Telegram Markdown v1 special characters.

    Escapes characters Telegram interprets as formatting markers
    (``_``, `````, ``[``, ``]``) to prevent 400 Bad Request parse errors.
    Preserves ``*`` for bold markers which callers control via message
    templates.

    **This SUBSTITUTED rather than escaped until 2026-08-13, and a substitution
    emits a fact that is false** (`alpha-engine-config-I7168`). ``_`` became
    ``-``, ``[`` became ``(``, and a backtick became an apostrophe — so every
    identifier in every fleet alert was rewritten on the way to the operator.

    Live instance: a box-health WARNING named an undeclared database as
    ``/home/ec2-user/flow-doctor/flow-doctor.db``. That path does not exist. The
    real file is ``flow_doctor.db``, and the box carries two OTHER files
    genuinely named ``flow-doctor.db`` under ``morning-signal/``, already
    declared, with different dispositions. So the alert did not merely look
    wrong — it named a real, different file than the one it had found. The
    detector's own output was correct throughout.

    A path, a unit name, an S3 key and an ArcticDB symbol are identifiers: the
    reader is expected to copy them into a command. Escaping preserves them;
    substitution silently hands over something else. ``\\_`` renders as a
    literal underscore under Markdown v1, so nothing about the original reason
    for this function is given up.

    The residual risk is a v1 parse error from an escape sequence Telegram
    dislikes, and it is already covered: :func:`send_message` retries once
    without ``parse_mode`` on exactly that 400, which sends the identical body
    as plain text. Formatting degrades; the identifier survives either way.

    **``*`` is knowingly left unescaped, and that is not sufficient on its
    own.** The premise — that callers control every asterisk — holds for a
    literal template and fails the moment arbitrary text is interpolated into
    one. Live instance (2026-08-01, `alpha-engine-config-I5995` arc): the
    Fleet-SF Watch receipt embeds a Step Functions failure cause, that cause
    embedded git's ``* branch main -> FETCH_HEAD`` line, and the resulting odd
    asterisk count left a bold entity open. Telegram returned
    ``can't parse entities`` at byte offset 355 — the unpaired ``*`` — and the
    receipt was dropped. Six such drops in 21 days across two dates, each one
    an alert the operator never saw.

    Escaping ``*`` here would fix that and break every intentional ``*bold*``
    in the fleet, so the residual is handled at the transport instead:
    :func:`send_message` retries once as plain text on this specific 400.
    Formatting is what degrades; delivery is not.
    """
    # Backslash FIRST, or an escape this function adds could be neutralised by
    # a backslash the caller's text already carried.
    return (
        text
        .replace("\\", "\\\\")
        .replace("_", "\\_")
        .replace("`", "\\`")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )


#: Callers already warned about omitting severity (one deprecation line each).
_SEVERITY_DEPRECATION_LOGGED: set[str] = set()


def _validate_severity(severity: str | None) -> None:
    """Fail loud on a severity outside the event contract."""
    if severity is not None and severity not in fleet_events.SEVERITIES:
        raise ValueError(
            "severity must be one of "
            f"{tuple(sorted(fleet_events.SEVERITIES))!r} or None, got {severity!r}"
        )


def _caller_name() -> str:
    """The first frame outside this transport module, as ``module.function``."""
    frame = inspect.currentframe()
    try:
        frame = frame.f_back if frame is not None else None
        while frame is not None and frame.f_globals.get("__name__") == __name__:
            frame = frame.f_back
        if frame is None:
            return "<unknown>"
        module = frame.f_globals.get("__name__", "<unknown>")
        return f"{module}.{frame.f_code.co_name}"
    finally:
        del frame


def _emit_severity(severity: str | None, disable_notification: bool) -> str:
    """Resolve severity for the intake event, keeping the one-release fallback."""
    if severity is not None:
        return severity
    derived = "info" if disable_notification else "warning"
    caller = _caller_name()
    if caller not in _SEVERITY_DEPRECATION_LOGGED:
        _SEVERITY_DEPRECATION_LOGGED.add(caller)
        logger.warning(
            "krepis.telegram send_message severity is deprecated when omitted "
            "(caller=%s); derived %r from disable_notification. Pass severity= "
            "explicitly; this fallback is removed after one release.",
            caller,
            derived,
        )
    return derived


def send_message(
    text: str,
    *,
    disable_notification: bool = False,
    severity: str | None = None,
    source: str | None = None,
    bot_token: str | None = None,
    chat_id: str | int | None = None,
    message_thread_id: int | None = None,
    parse_mode: str | None = PARSE_MODE,
    auto_fix: str | None = None,
    resolution: str | None = None,
    impact: str | None = None,
    action: str | None = None,
) -> bool:
    """Send a single Telegram message to the channel resolved from secrets.

    ``parse_mode`` (alpha-engine-config-I9925) selects how the body is
    interpreted, and with it how this function prepares the body:

    - ``"Markdown"`` (the default, unchanged for every existing caller): v1
      escaping via :func:`_escape_markdown`; ``*bold*`` is the caller's.
    - ``"HTML"``: **no escaping** — the caller owns the markup and has already
      run every interpolated string through :func:`escape_html`. Truncation
      respects tag boundaries (:func:`_truncate_html`).
    - ``None``: plain text. No escaping, and the payload carries **no**
      ``parse_mode`` key at all (Telegram rejects an explicit null).

    Any other value raises ``ValueError`` at the call site rather than being
    sent, rejected and silently downgraded on the retry path.

    Loads ``TELEGRAM_BOT_TOKEN`` + ``TELEGRAM_CHAT_ID`` via
    :func:`krepis.secrets.get_secret` (required=False) when ``bot_token`` /
    ``chat_id`` are not passed explicitly. Truncates ``text`` to
    ``TELEGRAM_MESSAGE_MAX_CHARS`` (config-I3301 — see
    :func:`_truncate_for_telegram`), applies Markdown v1 escaping, ``POST``s
    with a 5-second timeout. Returns ``True`` on HTTP 200, ``False`` on any
    other outcome (logged at WARNING). Never raises.

    Explicit ``bot_token`` / ``chat_id`` overrides allow flow-doctor (and other
    multi-bot consumers) to route through this transport without clobbering the
    process-global secret resolution path.

    :param text: The message body. Markdown v1 formatting (``*bold*``) is
        respected; other special characters are escaped automatically. Bodies
        over ``TELEGRAM_MESSAGE_MAX_CHARS`` are truncated (tail-trimmed) with
        a marker noting how much was cut, rather than failing the send
        outright.
    :param disable_notification: If ``True``, the message is delivered into
        the chat silently (no phone push). Use for informational/digest
        traffic that should be visible but not buzz.
    :param severity: The alert-event severity: ``"info"``, ``"warning"``,
        ``"error"`` or ``"critical"``. Omitting it keeps the old derived value
        for one release and logs a deprecation line naming the caller.
    :param source: Stable identifier for the sending component, carried on the
        alert event.
    :param bot_token: Optional explicit bot token (skips secret lookup).
    :param chat_id: Optional explicit chat id (skips secret lookup).
    :param message_thread_id: Optional forum-topic id for supergroup routing.
    :param parse_mode: ``"Markdown"`` (default), ``"HTML"`` or ``None`` for
        plain text — see above.
    :param auto_fix: Plain-text description of what is being fixed
        automatically, who owns it and when. Rendered as the message's
        ``Auto-fix:`` line. Every message carries that line: if ``text``
        already has one it is kept, otherwise this value (or
        :data:`DEFAULT_AUTO_FIX` when ``None``) is appended. The line is kept
        through truncation.
    :returns: ``True`` if the Telegram API returned HTTP 200, ``False``
        otherwise (missing secrets, network error, non-200 response). A 400
        caused by unparseable entities (Markdown or HTML) is retried once as
        plain text before ``False`` is returned — see the fallback comment in
        the body.
    :param resolution: Plain text naming the tracked issue or in-flight PR
        that will resolve the problem, with a one-line plan — or, when none
        exists, the options and a recommendation. Rendered as the
        ``Resolution:`` line under ``Auto-fix:``; kept when ``text`` already
        has one, else this value is appended when given (no default line).
        Kept through truncation.
    :param impact: Plain text: why the operator should care (what breaks, for
        whom, by when). Rendered as ``Impact:`` above ``Auto-fix:``.
    :param action: Plain text: what the operator must do, with the link or
        exact command — or ``None`` when nothing (renders ``You: nothing.``).

    Pass ``auto_fix=INFORMATIONAL`` for a report/recovery/digest: it then
    carries no footer at all (Brian, 2026-11-04).
    """
    _validate_parse_mode(parse_mode)
    _validate_severity(severity)
    token = bot_token or get_secret("TELEGRAM_BOT_TOKEN", required=False)
    resolved_chat = chat_id if chat_id is not None else get_secret("TELEGRAM_CHAT_ID", required=False)
    if not token or resolved_chat in (None, ""):
        logger.warning(
            "Telegram not configured — TELEGRAM_BOT_TOKEN=%s TELEGRAM_CHAT_ID=%s",
            "set" if token else "MISSING",
            "set" if resolved_chat not in (None, "") else "MISSING",
        )
        return False

    # ── Send gate for a direct send (krepis.alert_send) ──────────────────
    # A send inside alerts.publish was already decided there (its emission is
    # suppressed here). A direct send whose source has a registry row obeys
    # it: stored is recorded on the bus and not sent, silent loses the buzz.
    # No row, or an unreadable index, leaves the send exactly as before.
    row: alert_send.SendDecision | None = None
    if source and not fleet_events.emission_suppressed():
        row = alert_send.decide(source)
        if row.send == alert_send.SEND_STORED:
            fleet_events.emit_alert_event(
                origin="telegram.send_message",
                body=redact_secrets(text),
                severity_raw=_emit_severity(severity, disable_notification),
                source=source,
                dedup_key=None,
                channels={"sns": None, "telegram": None},
                disable_notification=disable_notification,
                send=row.send,
                send_rule=row.rule,
            )
            logger.info("telegram.send_message: not sent, source=%s send=stored", source)
            # Delivered to its declared surface (the bus record), as a
            # tracked-only publish reports ok: a caller's failure branch must
            # not fire for a finding its row says to store.
            return True
        if row.send == alert_send.SEND_SILENT:
            disable_notification = True

    # Escaping is per mode, and truncation runs BEFORE escaping (so the escape
    # sequences the transport adds are never what pushes a body over the
    # limit, and never what gets cut in half). HTML is the one mode where the
    # cut itself must respect structure — see `_truncate_html`.
    # ── Auto-fix line (observability-policy § Notification — auto-fix line)
    # Every message says what is being fixed automatically. The line is kept
    # OUT of the truncation budget and appended after the cut, so a long body
    # (journal excerpts, tracebacks) can never push it off the tail.
    # ── Resolution line (same section, Brian 2026-10-24) — kept with the
    # Auto-fix line in one footer that sits outside the truncation budget.
    # Alert text leaves the process, so it gets the log filter's redaction
    # too: an exception string naming a URL with ?apiKey= went to Telegram
    # verbatim on 2026-10-02 (nous-ergon-ops-I2002).
    # The footer arguments leave the process too, so they get the same rule.
    # Under HTML the markers `<REDACTED>` are not a Telegram tag: escape them,
    # or the send is refused and falls back to plain text with visible markup.
    text = redact_secrets(text)
    if parse_mode == PARSE_MODE_HTML:
        text = _REDACTION_MARKER_RE.sub(r"&lt;\1&gt;", text)
    auto_fix = redact_secrets(auto_fix) if auto_fix else auto_fix
    resolution = redact_secrets(resolution) if resolution else resolution
    impact = redact_secrets(impact) if impact else impact
    action = redact_secrets(action) if action else action
    combined = with_footer(
        text, impact=impact, auto_fix=auto_fix, resolution=resolution,
        action=action, parse_mode=parse_mode,
    )
    if len(combined) <= TELEGRAM_MESSAGE_MAX_CHARS:
        main_text = combined
        fix_line = None
    else:
        # Over the limit: every footer line — the caller's own or the one
        # rendered here — leaves the body and rides OUTSIDE the truncation
        # budget, in canonical order, so a long body can never cut it off.
        plan = _footer_plan(
            text, impact=impact, auto_fix=auto_fix, resolution=resolution,
            action=action, parse_mode=parse_mode,
        )
        main_text = text
        footer: list[str] = []
        for field in _FOOTER_FIELDS:
            rx = _footer_regex(field)
            if rx.search(main_text):
                main_text, line = _split_line(main_text, rx)
                if line:
                    footer.append(line)
            elif field in plan:
                footer.append(plan[field])
        fix_line = "\n".join(footer) if footer else None
    budget = TELEGRAM_MESSAGE_MAX_CHARS
    if fix_line is not None:
        budget = max(TELEGRAM_MESSAGE_MAX_CHARS - len(fix_line) - 2, 200)
    full_text = main_text if fix_line is None else f"{main_text}\n\n{fix_line}"

    if parse_mode == PARSE_MODE:
        body_text = _truncate_for_telegram(main_text, budget)
        if fix_line is not None:
            body_text = f"{body_text}\n\n{fix_line}"
        body_text = _escape_markdown(body_text)
    elif parse_mode == PARSE_MODE_HTML:
        body_text = _truncate_html(main_text, budget)
        if fix_line is not None:
            body_text = f"{body_text}\n\n{fix_line}"
    else:
        body_text = _truncate_for_telegram(main_text, budget)
        if fix_line is not None:
            body_text = f"{body_text}\n\n{fix_line}"

    # Key ORDER is preserved from before I9925 (chat_id, text, parse_mode,
    # disable_notification) so the default call is byte-identical on the
    # wire, not merely dict-equal; a reordered JSON body is a diff in every
    # transport log and fixture that compares serialised payloads.
    payload = {"chat_id": resolved_chat, "text": body_text}
    if parse_mode is not None:
        # Plain text is the ABSENCE of the key, not `parse_mode: null`.
        payload["parse_mode"] = parse_mode
    payload["disable_notification"] = disable_notification
    if message_thread_id is not None:
        payload["message_thread_id"] = message_thread_id

    def _post(body: dict[str, str | int | bool]) -> "tuple[bool, str | None]":
        """POST ``body``; return ``(delivered, description_on_failure)``.

        ``description`` is ``None`` when the request never produced a parseable
        Telegram error — a network exception or a non-JSON body — so a caller
        cannot mistake "no description" for "an empty description".
        """
        try:
            resp = requests.post(
                TELEGRAM_API_URL.format(token=token),
                json=body,
                timeout=TELEGRAM_TIMEOUT_SEC,
            )
        except requests.RequestException:
            logger.warning("Telegram send failed (request exception)", exc_info=True)
            return False, None
        if resp.status_code == 200:
            return True, None
        # Log only the parsed Telegram `description` field, never the raw
        # body: the request URL embeds the bot token, and a non-Telegram
        # error page (proxy 502, HTML 404) can echo the full URL — logging
        # raw resp.text would leak the token in clear text. Telegram's own
        # JSON error bodies never contain the token, so `description` is
        # safe and carries the operationally useful part.
        try:
            detail = str(json.loads(resp.text).get("description", ""))[:200]
        except Exception:
            detail = "<non-JSON body suppressed>"
        # Defense in depth: even a hostile/MITM JSON body that echoes the
        # request URL cannot leak the token into the log.
        #
        # Drop the whole description rather than splicing the secret out of it.
        # A surgical `detail.replace(token, ...)` reads as safer but puts the
        # credential on a live dataflow path from the secret into the log sink —
        # correct only for as long as nobody reorders these two lines, and
        # `py/clear-text-logging-sensitive-data` flags it for exactly that
        # reason. There is nothing to preserve anyway: a body echoing our bot
        # token is not a Telegram error body, so its content is not the
        # operationally useful field this branch exists to log.
        if token in detail:
            detail = "<description echoing the bot token suppressed> [REDACTED]"
        logger.warning("Telegram API returned %d: %s", resp.status_code, detail)
        return False, detail

    ok, description = _post(payload)

    # ── Plain-text fallback (alpha-engine-config-I5995 arc) ───────────────
    # A Markdown parse failure is the one 400 whose cause is the FORMATTING
    # rather than the message, the recipient or the bot — so it is the one
    # that a retry can fix rather than merely repeat.
    #
    # `_escape_markdown` neutralises every v1 delimiter except `*`, which it
    # must preserve for intentional bold. Any caller interpolating arbitrary
    # text — a Step Functions cause, a traceback, journalctl output — can
    # therefore emit an odd asterisk count and lose the whole message. That is
    # not a hypothetical: six Fleet-SF Watch dispatch receipts were dropped
    # this way over 21 days, and because the failure is a logged WARNING on a
    # best-effort path, nothing downstream noticed.
    #
    # Retrying WITHOUT `parse_mode` sends the identical body as plain text.
    # The operator loses bold; they do not lose the alert. Degrading the
    # presentation to preserve the delivery is the correct direction for an
    # alerting transport — the inverse, which is what shipped, silently
    # converts a formatting defect into a missed incident.
    #
    # The same retry covers HTML mode (I9925): an unbalanced or unsupported
    # tag in caller-owned markup is the HTML analogue of the unpaired `*`, and
    # Telegram names it with the same `can't parse entities` marker. A
    # plain-text body was never sent with `parse_mode`, so it has nothing to
    # retry — `parse_mode` is not in its payload and the branch is inert.
    if (
        not ok
        and description is not None
        and "parse_mode" in payload
        and _is_entity_parse_error(description)
    ):
        retry_payload = {k: v for k, v in payload.items() if k != "parse_mode"}
        ok, _ = _post(retry_payload)
        logger.warning(
            "Telegram %s parse failed; %s as plain text "
            "(under Markdown krepis._escape_markdown preserves '*', which "
            "arbitrary interpolated text can leave unpaired; under HTML the "
            "caller owns the tags)",
            parse_mode,
            "redelivered" if ok else "plain-text retry ALSO failed",
        )

    # ── Overseer intake event (side-channel; best-effort, never raises) ──
    # Direct sends (Lambdas, flow-doctor notifiers) get structured intake
    # coverage here; alerts.publish suppresses this hook and emits its own
    # richer event. The not-configured early return above deliberately does
    # NOT emit — no Telegram config means a non-production context.
    if not fleet_events.emission_suppressed():
        fleet_events.emit_alert_event(
            origin="telegram.send_message",
            body=full_text,
            severity_raw=_emit_severity(severity, disable_notification),
            source=source,
            dedup_key=None,
            channels={"sns": None, "telegram": ok},
            disable_notification=disable_notification,
            send=row.send if row else None,
            send_rule=row.rule if row else None,
        )

    return ok


def send_rollup(
    findings: list[str],
    *,
    header: str | None = None,
    disable_notification: bool = True,
    severity: str | None = None,
    source: str | None = None,
    auto_fix: str | None = None,
    resolution: str | None = None,
    impact: str | None = None,
    action: str | None = None,
) -> bool:
    """Send a bulleted rollup of N findings as a single message.

    Convenience wrapper for surveillance digest traffic — a list of findings
    becomes a single message with each finding rendered as a ``-``-prefixed
    bullet. Defaults to ``disable_notification=True`` (silent in-channel) so
    digests don't buzz the phone; pass ``False`` to override for high-severity
    rollups.

    Empty ``findings`` is a no-op that returns ``True`` without an API call —
    callers can pass output of a filter directly without an emptiness check.

    :param findings: List of finding strings (one per bullet).
    :param header: Optional bold header rendered above the bullets.
    :param disable_notification: Default ``True`` (silent). Pass ``False`` to
        push.
    :param severity: The alert-event severity; see :func:`send_message`.
    :param source: Stable identifier for the sending component; see
        :func:`send_message`.
    :param auto_fix: What is being fixed automatically; see
        :func:`send_message`. ``None`` lets the transport append its default.
    :param resolution: The tracked item that resolves the findings; see
        :func:`send_message`.
    :returns: ``True`` if no findings (no-op) or Telegram returned 200,
        ``False`` on send failure.
    """
    _validate_severity(severity)
    if not findings:
        return True

    lines: list[str] = []
    if header:
        lines.append(f"*{header}*")
    lines.extend(f"- {item}" for item in findings)
    text = "\n".join(lines)

    return send_message(
        text,
        disable_notification=disable_notification,
        severity=severity,
        source=source,
        auto_fix=auto_fix,
        resolution=resolution,
        impact=impact,
        action=action,
    )
