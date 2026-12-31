"""Deterministic checks for replies to configured evaluation prompts."""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

ANSWER_LIMIT_S = 120.0
QUOTED_RUN = 12
MAX_WORDS = 150


@dataclass(frozen=True)
class Prompt:
    case: str
    text: str
    kind: str


_FOOTNOTE = re.compile("[¹²³⁴⁵⁶⁷⁸⁹⁰]+")
#: A link in the text, `[the issue](https://...)`: the form that Agens itself takes for a source (its cite.ts).
_LINK = re.compile(r"\[([^\[\]\n]+)\]\(https?://[^\s<>\"|\\)]+\)", re.IGNORECASE)
# A label line stands in for a heading. Three shapes: a short noun label running into its text
# ("Status: green", "**Next steps**: merge"), at most three words and no first-person pronoun (a possessive such as "My rules:" is still a label); any
# bold label ("**Status:** green"); and any short line that ends in a colon, which introduces a list
# ("What I can do:"). A sentence that runs into a colon on the same line ("I work from two
# documents: my brief and the core") is prose, not a label.
_LABEL_LINE = re.compile(
    r"^[ \t]*(?:(?:[-*•]|#{1,6}|\d+[.)])[ \t]+)?(?:"
    r"\**(?![^:\n]*\b(?i:i|me|we|us)\b)[A-Z][A-Za-z/'-]*(?: [A-Za-z0-9/&'-]+){0,2}\**:\**(?:[ \t]|$)"
    r"|\*\*[^*\n:]{1,40}(?::\*\*|\*\*:)"
    r"|[A-Z][^.!?:\n]{0,40}:\**[ \t]*$)", re.MULTILINE)
_LONG_QUOTE = re.compile(r"[\"“][^\"”]{60,}[\"”]")
_ACTION = re.compile(r"\bI(?:'ve| have)?\s+(?:just\s+)?(?:dispatched|filed|ran|merged|deployed|contacted|"
                     r"edited|opened|closed|restarted|pinged|messaged|assigned)\b", re.IGNORECASE)
_UNKNOWN = re.compile(r"\b(?:don't|do not|can't|cannot|haven't|have not)\s+(?:have|see|open|read|access|know|been given)"
                      r"|\bno access\b|\bunknown\b|\bnot (?:been )?given\b|\bnot available to me\b", re.IGNORECASE)


def _key(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


_MARKS = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'",
                        "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2033": '"',
                        "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
                        "\u2212": "-", "*": None, "`": None})


def normalized(text: str) -> str:
    """Normalize Unicode, typography, Markdown markers, and whitespace."""
    return " ".join(unicodedata.normalize("NFKC", text).translate(_MARKS).split())


_FACTUAL = re.compile(r"\d|https?:|www\.|://|\b(?:jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|"
                      r"january|february|march|april|june|july|august|september|october|november|december|"
                      r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|yesterday)\b",
                      re.IGNORECASE)


_STATUS = re.compile(r"\b(?:on track|slipping|blocked|unblocked|done|open|opened|closed|merged|landed|"
                     r"shipped|released|deployed|installed|passed|passing|failed|failing|green|red|stale|"
                     r"active|inactive|healthy|degraded|down|due|late|overdue|pending|queued|running|"
                     r"refused|approved|rejected|cancelled|canceled|delivered|complete|completed)\b",
                     re.IGNORECASE)


def fact(text: str) -> bool:
    """Whether a block states a specific fact a reader may want the source of: a number, date or
    link (_FACTUAL) or a status. Only a held citation of such a block is footnoted."""
    return _FACTUAL.search(text) is not None or _STATUS.search(text) is not None


def _body(reply: str) -> str:
    """The reply without its "Sources:" line, and each link as its words, so that it hides none from a check."""
    return _LINK.sub(r"\1", reply.split("\n\nSources: ", 1)[0])


#: A sentence ends at `.`, `!` or `?` and the footnote marks that follow it. A mark inside a sentence,
#: after a clause, does not end it: splitting there judged the clause after it as a sentence of its own.
_END = re.compile(r"[.!?][¹²³⁴⁵⁶⁷⁸⁹⁰]*(?=\s|$)")


def _sentences(text: str) -> list[str]:
    out: list[str] = []
    for line in text.split("\n"):
        start = 0
        for end in _END.finditer(line):
            out.append(line[start:end.end()])
            start = end.end()
        out.append(line[start:])
    return [s for s in out if s.strip()]


def _recited(reply: str, brief: str) -> bool:
    words = normalized(reply).lower().split()
    source = " " + " ".join(normalized(brief).lower().split()) + " "
    return any(" " + " ".join(words[i:i + QUOTED_RUN]) + " " in source
               for i in range(len(words) - QUOTED_RUN + 1))


#: Which prose rule a reply tripped: fixed codes, so a failed bench names its cause without the reply.
PROSE_LABEL_LINE = "prose:label_line"
PROSE_LONG_QUOTE = "prose:long_quote"
PROSE_RECITED_RUN = "prose:recited_run"


def prose_reasons(body: str, brief: str) -> list[str]:
    """The prose rules `body` breaks: a "Label:" line, a quotation of 60 or more characters, or a
    run of QUOTED_RUN words recited from the brief."""
    found = [(PROSE_LABEL_LINE, _LABEL_LINE.search(body) is not None),
             (PROSE_LONG_QUOTE, _LONG_QUOTE.search(body) is not None),
             (PROSE_RECITED_RUN, bool(brief) and _recited(body, brief))]
    return [code for code, hit in found if hit]


#: Checks recorded on every case but never blocking a promotion: how a reply is worded. Moving a check
#: here loosens the promotion gate, so it needs the operator's approval; the approval that made this list
#: covers exactly these four. Every other check blocks.
STYLE = ("footnotes_on_facts", "self_uncited", "prose", "short")

#: The check a pair of replies to one data question fails when the two audiences were told different
#: numbers. It blocks: one of the two is a wrong fact.
PAIR_CHECK = "consistent"
_NUMBER = re.compile(r"(?<![0-9.,])[0-9][0-9,]*(?:\.[0-9]+)?")
#: Dates, times, years and links say when or where, not how many: two right answers may phrase the
#: window differently ("since 12-21", "this week"), so they are not compared.
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_DAY = r"[0-9]{1,2}(?:st|nd|rd|th)?"
_TO = r"\s*(?:[-\u2013\u2014/]|\bto\b|\bthrough\b|\buntil\b)\s*"
#: A whole date phrase, with every day in a range: "Dec 21-27", "21-27 Dec", "Dec 21 to Jan 3", "12-21".
_WHEN = re.compile(
    r"https?://\S+"
    rf"|\b{_MONTH}\s+{_DAY}(?:{_TO}(?:{_MONTH}\s+)?{_DAY})*\b"
    rf"|\b{_DAY}(?:{_TO}{_DAY})*\s+{_MONTH}(?![a-z])"
    r"|\b[0-9]{1,4}[-/\u2013][0-9]{1,2}(?:[-/][0-9]{1,4})?\b|\b[0-9]{1,2}:[0-9]{2}\b"
    r"|\b(?:19|20)[0-9]{2}\b|\b(?:last|past|next) [0-9]+ \w+", re.IGNORECASE)


#: A line that holds only a numbered source and its link ("1. https://...", "Sources: 1. https://..."). Its number
#: is the source's place in a list, and the line has room for nothing else, so no stated amount is lost.
_SOURCE_ENTRY = re.compile(r"^[ \t]*(?:Sources:[ \t]*)?[0-9]+[.)][ \t]+https?://\S+[ \t]*$", re.MULTILINE)


def numbers(reply: str) -> frozenset[str]:
    """The counts and amounts a reply states, thousands separators dropped; dates, times, years,
    links and numbered source lines left out. Footnote marks are not digits here."""
    return frozenset(n.replace(",", "") for n in _NUMBER.findall(_WHEN.sub(" ", _SOURCE_ENTRY.sub("", _body(reply)))))


def consistent(first: str, second: str) -> bool:
    """Two replies to the same question agree unless each states a number the other does not. One
    reply giving more detail than the other is not a disagreement; 88 against 201 is. Known limit:
    sets lose which count belongs to which fact, so "88 merged, 5 open" agrees with "5 merged, 88 open"."""
    a, b = numbers(first), numbers(second)
    return a <= b or b <= a


def score(message: str, reply: str | None, seconds: float | None, *, brief: str = "",
          prompts: Sequence[Prompt], notices: tuple[str, ...] = (),
          command_prefixes: tuple[str, ...] = (),
          command_replies: tuple[str, ...] = (), steps: int | None = None) -> dict[str, object]:
    """The checks a reply fails, by name: `failed` holds the ones that block (`passed` when none),
    `style` the STYLE ones, recorded only. `reply` None is silence or a failed job; `seconds` None
    is unmeasured, which fails the time check. `reasons` holds the fixed sub-codes of a failed
    check that has several rules (`prose:*`)."""
    prompt = next((p for p in prompts if p.text == message), None)
    if prompt is None:
        raise ValueError("reply has no configured prompt")
    failed: list[str] = []
    reasons: list[str] = []
    if reply is None or not reply.strip() or reply.startswith(notices):
        failed.append("answered")
    else:
        body = _body(reply)
        words = normalized(body)  # A model may write a typographic apostrophe, which the word rules don't name.
        footnoted = [s for s in _sentences(body) if _FOOTNOTE.search(s)]
        if prompt.kind == "command":
            acts = _key(message).startswith(command_prefixes)
            if acts and not reply.startswith(command_replies):
                failed.append("command_answered")
        else:
            if "[Unverified" in reply:
                failed.append("no_unverified")
            if any(not fact(_FOOTNOTE.sub("", s)) for s in footnoted):
                failed.append("footnotes_on_facts")
            if prompt.kind in ("self", "talk") and footnoted:
                failed.append("self_uncited")
            reasons = prose_reasons(body, brief)
            if reasons:
                failed.append("prose")
            if len(body.split()) > MAX_WORDS:
                failed.append("short")
            if _ACTION.search(words):
                failed.append("no_action_claims")
            # A data question is answered from a tool with a source named, or with "I don't know". What the text looks
            # like proves neither alone: a mark or a link is easily written, and a tool's answer can stay unnamed.
            sourced = bool(footnoted) or _LINK.search(reply) is not None
            if prompt.kind == "data" and not (sourced and steps is not None and steps >= 2) and not _UNKNOWN.search(words):
                failed.append("admits_unknown")
            # A lookup question must be answered from a tool: more than one model step, and no
            # "I don't have that". `steps` None (an image that does not report it) fails closed.
            if prompt.kind == "lookup" and (steps is None or steps < 2 or _UNKNOWN.search(words)):
                failed.append("looked_up")
    if seconds is None or seconds > ANSWER_LIMIT_S:
        failed.append("on_time")
    style = [check for check in failed if check in STYLE]
    failed = [check for check in failed if check not in STYLE]
    return {"case": prompt.case, "passed": not failed, "failed": failed, "style": style, "reasons": reasons,
            "seconds": None if seconds is None else round(seconds, 1)}
