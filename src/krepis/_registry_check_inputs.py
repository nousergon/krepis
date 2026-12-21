"""Input boundary and exit-status contract for the registry check CLIs.

Every CLI builds a :class:`CheckResult` and returns :func:`run_check`'s status:

* 0: every item the check was given was examined, with no findings;
* 1: every item was examined and at least one finding was reported;
* 2: unmeasurable. An input could not be read, parsed or validated, the check
  was given no items, or it examined fewer items than it was given.

An item is in scope only by a declared field value, such as
``status: deprecated``. A check never drops an in-scope item it could not
examine: it names the item in :attr:`CheckResult.unexamined`. An unmeasurable
run prints one ``Unmeasurable:`` line on stderr and no report.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from collections.abc import Callable, Collection, Hashable, Iterator
from http.client import HTTPException
from pathlib import Path
from typing import Annotated, Literal, NoReturn, Optional, TypeVar, cast

import yaml
from pydantic import BaseModel, ConfigDict, StringConstraints, TypeAdapter, ValidationError
from yaml.nodes import MappingNode

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
_T = TypeVar("_T")
EXIT_PASS = 0
EXIT_FINDINGS = 1
EXIT_UNMEASURABLE = 2


class InputError(ValueError):
    """An input could not be read, parsed or validated."""

    def __init__(self, source: object, error: object) -> None:
        if isinstance(error, ValidationError):
            message = "; ".join(
                f"{'.'.join(map(str, item['loc'])) or 'document'}: {item['msg']}"
                for item in error.errors(include_url=False, include_context=False, include_input=False)
            )
        else:
            message = str(error)
        super().__init__(" ".join(f"{source}: {message}".splitlines()))

    def report(self) -> int:
        print(f"Unmeasurable: {self}", file=sys.stderr)
        return EXIT_UNMEASURABLE


class RegistryLoader(yaml.SafeLoader):
    def construct_mapping(
        self, node: MappingNode, deep: bool = False
    ) -> dict[Hashable, object]:
        mapping = cast("dict[Hashable, object]", super().construct_mapping(node, deep))
        if len(mapping) != len(node.value):
            raise ValueError(f"duplicate mapping key near {node.start_mark}")
        return mapping


def read_source(source: object, read: Callable[[], _T]) -> _T:
    """Read from a file, resource or HTTP response."""
    try:
        return read()
    except (OSError, ValueError, HTTPException) as exc:
        raise InputError(source, exc) from exc


def read_file(path: Path) -> str:
    return read_source(path, lambda: path.read_text(encoding="utf-8"))



def _walk_error(error: OSError) -> None:
    raise InputError(error.filename or "source checkout", error) from error


def walk_files(root: Path, excluded: Collection[str] = ()) -> Iterator[Path]:
    """Enumerate a checkout without silently dropping directories on read errors."""
    for directory, dirs, files in os.walk(root, onerror=_walk_error):
        dirs[:] = sorted(set(dirs) - set(excluded))
        for name in sorted(files):
            yield Path(directory) / name


def _json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    mapping = dict(pairs)
    if len(mapping) != len(pairs):
        raise ValueError("duplicate JSON object key")
    return mapping


def _invalid_json_constant(token: str) -> NoReturn:
    raise ValueError(f"{token} is not a JSON value")

def read_input(
    source: object,
    read: Callable[[], str],
    validate: Callable[[object], _T],
    *,
    format: Literal["yaml", "json"] = "yaml",
) -> _T:
    """Read and validate a structured input with its source attached to errors."""
    text = read_source(source, read)
    try:
        value: object = (
            json.loads(text, object_pairs_hook=_json_object, parse_constant=_invalid_json_constant)
            if format == "json"
            else yaml.load(text, Loader=RegistryLoader)
        )
        return validate(value)
    except (ValueError, yaml.YAMLError, RecursionError) as exc:
        raise InputError(source, exc) from exc


def load_input(
    path: Path,
    validate: Callable[[object], _T],
    *,
    format: Literal["yaml", "json"] = "yaml",
) -> _T:
    return read_input(path, lambda: path.read_text(encoding="utf-8"), validate, format=format)


class ModelRow(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    id: Name
    group: Optional[str] = None
    group_role: Optional[str] = None
    excluded_from_group: Optional[str] = None
    excluded_from_group_reason: Optional[str] = None
    status: Optional[str] = None


class ModelRegistryInput(BaseModel):
    """Model registry envelope with fields the membership check consumes."""

    model_config = ConfigDict(extra="allow", strict=True)

    schema_version: int
    models: list[ModelRow]


class MembershipRegistryInput(ModelRegistryInput):
    model_groups: dict[Name, list[Name]]


def model_document(value: object) -> dict[str, object]:
    """Validate a mapping while preserving its original values and unset keys."""
    return TypeAdapter(dict[str, object]).validate_python(value, strict=True)


@dataclass(frozen=True)
class CheckResult:
    """What one check was given, what it examined and what it found."""

    source: object
    item: str
    given: int
    examined: int
    findings: int
    report: Callable[[], None]
    unexamined: tuple[str, ...] = ()


def verdict(result: CheckResult) -> int:
    """Map a check result to the shared exit status, printing its report if measured."""
    if result.given == 0:
        return InputError(result.source, f"no {result.item} to check").report()
    if result.unexamined or result.examined != result.given:
        missing = f"; not examined: {', '.join(result.unexamined)}" if result.unexamined else ""
        return InputError(
            result.source,
            f"examined {result.examined} of {result.given} {result.item}{missing}",
        ).report()
    result.report()
    return EXIT_FINDINGS if result.findings else EXIT_PASS


class Findings(Exception):
    """Raised, after printing them, by a check that stops at its first findings."""


def run_check(check: Callable[[], CheckResult]) -> int:
    """Run one check and return its exit status; no CLI computes its own.

    A check whose report runs further measurements may still raise
    :class:`InputError` or :class:`Findings` from the report.
    """
    try:
        return verdict(check())
    except InputError as exc:
        return exc.report()
    except Findings:
        return EXIT_FINDINGS
