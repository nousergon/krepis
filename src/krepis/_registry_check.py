"""Input boundary, comparison ledger and exit status shared by the registry checks.

* 0: every item the check owes was compared with something, and all agreed;
* 1: every item was compared and at least one finding was reported;
* 2: unmeasured. An input is not what its schema says, the check owes nothing,
  an owed item ended with no comparison, or the check itself stopped.

A check owes an item by naming it with :meth:`Ledger.owe` before looking at it.
Only :meth:`Ledger.expect`, which makes one comparison, settles it. An item the
check forgets, skips or loses to an exception therefore ends unexamined, and
status 2 wins over status 1. Findings are printed in every case.

No message carries input text: an input's parser may only name the place and
the rule, and an unexpected exception is reported by its type.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Hashable
from pathlib import Path
from typing import Literal, NoReturn, Optional, TypeVar, cast

import requests
import yaml
from pydantic import ValidationError
from yaml.nodes import MappingNode

from .http_retry import HttpRetryError, request_with_retry

_T = TypeVar("_T")
Format = Literal["yaml", "json"]


class InputError(ValueError):
    """An input could not be read or is not what its schema says."""

    def __init__(self, source: object, problem: str) -> None:
        super().__init__(f"{source}: {problem}")


def _describe(error: Exception) -> str:
    """Name what is wrong with an input, and where, without quoting it."""
    if isinstance(error, ValidationError):
        return "; ".join(
            f"{'.'.join(map(str, item['loc'])) or 'document'}: {item['msg']}"
            for item in error.errors(include_url=False, include_context=False, include_input=False)
        )
    if isinstance(error, yaml.MarkedYAMLError) and error.problem_mark is not None:
        mark = error.problem_mark
        return f"invalid YAML at line {mark.line + 1}, column {mark.column + 1}"
    if isinstance(error, json.JSONDecodeError):
        return f"invalid JSON at line {error.lineno}, column {error.colno}"
    if isinstance(error, OSError) and error.strerror:
        return error.strerror
    return type(error).__name__


class _UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node: MappingNode, deep: bool = False) -> dict[Hashable, object]:
        mapping = cast("dict[Hashable, object]", super().construct_mapping(node, deep))
        if len(mapping) != len(node.value):
            raise yaml.MarkedYAMLError(problem="duplicate key", problem_mark=node.start_mark)
        return mapping


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    mapping = dict(pairs)
    if len(mapping) != len(pairs):
        raise ValueError("duplicate key")
    return mapping


def _not_json(token: str) -> NoReturn:
    raise ValueError(token)


def parse(source: object, text: str, schema: Callable[[object], _T], format: Format = "yaml") -> _T:
    """Decode *text* and validate it, refusing repeated keys and non-JSON numbers."""
    try:
        value: object = (
            json.loads(text, object_pairs_hook=_unique_keys, parse_constant=_not_json)
            if format == "json"
            else yaml.load(text, Loader=_UniqueKeyLoader)
        )
        return schema(value)
    except InputError:
        raise
    except Exception as exc:
        raise InputError(source, _describe(exc)) from exc


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except Exception as exc:
        raise InputError(path, _describe(exc)) from exc


def load(path: Path, schema: Callable[[object], _T], format: Format = "yaml") -> _T:
    """Read, decode and validate one input file."""
    return parse(path, read_text(path), schema, format)


def fetch_text(url: str) -> str:
    """GET a public HTTPS document. A redirect is refused, never followed."""
    if not url.startswith("https://"):
        raise InputError(url, "only HTTPS sources are permitted")
    with requests.Session() as session:
        session.max_redirects = 0
        try:
            response = request_with_retry(url, session=session, timeout=30)
        except HttpRetryError as exc:
            raise InputError(url, type(exc.last_exc).__name__) from exc
        if response.status_code != 200:
            raise InputError(url, f"HTTP {response.status_code}")
        try:
            return response.content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise InputError(url, "not UTF-8 text") from exc


class Ledger:
    """What a check owes, and how each item ended."""

    def __init__(self, item: str) -> None:
        self.item = item
        self.findings: list[str] = []
        self.notes: list[str] = []
        self.unexamined: dict[str, str] = {}
        self._comparisons: dict[str, int] = {}
        self._waived: set[str] = set()

    def owe(self, name: str) -> None:
        """Declare an item before examining it."""
        if name in self._comparisons:
            raise InputError(self.item, f"{name!r} is given twice")
        self._comparisons[name] = 0

    def expect(self, name: str, agrees: bool, finding: str) -> bool:
        """Record one comparison made on an owed item, and its finding if it failed."""
        self._comparisons[name] += 1
        if not agrees:
            self.findings.append(finding)
        return agrees

    def leave(self, name: str, reason: str) -> None:
        """Record that an owed item could not be compared."""
        if name not in self._comparisons:
            raise KeyError(name)
        self.unexamined.setdefault(name, reason)

    def waive(self, name: str, reason: str) -> None:
        """Settle an owed item on an exception the input itself declares."""
        if name not in self._comparisons:
            raise KeyError(name)
        self._waived.add(name)
        self.notes.append(f"{name} waived: {reason}")

    def settle(self) -> None:
        for name, comparisons in self._comparisons.items():
            if not comparisons and name not in self._waived:
                self.leave(name, "nothing was compared")

    @property
    def comparisons(self) -> int:
        return sum(self._comparisons.values())

    @property
    def owed(self) -> int:
        return len(self._comparisons)


def _say(prefix: str, text: str, *, error: bool = False) -> None:
    print(f"{prefix}: {' '.join(text.split())}", file=sys.stderr if error else sys.stdout, flush=True)


def _report(ledger: Ledger, stopped: Optional[str]) -> int:
    for note in ledger.notes:
        _say("NOTE", note, error=True)
    for finding in ledger.findings:
        _say("FINDING", finding)
    for name, reason in ledger.unexamined.items():
        _say("UNEXAMINED", f"{name}: {reason}", error=True)
    if stopped is None and not ledger.comparisons:
        stopped = f"no {ledger.item} were compared"
    if stopped is not None or ledger.unexamined:
        _say("UNMEASURED", stopped or f"{len(ledger.unexamined)} of {ledger.owed} {ledger.item}", error=True)
        return 2
    verdict = f"{len(ledger.findings)} finding(s)" if ledger.findings else "OK"
    _say(verdict, f"{ledger.owed} {ledger.item}, {ledger.comparisons} comparisons")
    return 1 if ledger.findings else 0


def run_check(
    item: str, check: Callable[[Ledger], None], publish: Optional[Callable[[], None]] = None
) -> int:
    """Run one check and return its exit status; no CLI computes its own.

    *publish* writes a check's output file. It runs only on a pass.
    """
    ledger = Ledger(item)
    stopped: Optional[str] = None
    try:
        check(ledger)
        ledger.settle()
        if publish is not None and ledger.comparisons and not (ledger.findings or ledger.unexamined):
            publish()
    except Exception as exc:
        stopped = str(exc) if isinstance(exc, InputError) else f"{type(exc).__name__} stopped the check"
    try:
        return _report(ledger, stopped)
    except Exception:  # a report nobody could read is not a pass
        return 2
