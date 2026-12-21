"""Input boundary for registry checks.

Exit status 0 means measured and passed, 1 means measured and found drift,
and 2 means unmeasurable. Report an unmeasurable input on one stderr line.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable, Collection, Hashable, Iterator
from http.client import HTTPException
from pathlib import Path
from typing import Annotated, Literal, NoReturn, Optional, TypeVar, cast

import yaml
from pydantic import BaseModel, ConfigDict, StringConstraints, TypeAdapter, ValidationError
from yaml.nodes import MappingNode

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
_T = TypeVar("_T")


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
        return 2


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


def read_document(path: Path, *, content: bytes | None = None) -> dict[str, object]:
    if content is None:
        return load_input(path, model_document)
    return read_input(path, lambda: content.decode("utf-8"), model_document)
