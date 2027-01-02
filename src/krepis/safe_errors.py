"""What a program may say about a failure: types, places and field names, never text it was given.

An exception's message, a library's log line and a rejected config value can each quote a
secret, a resource name or a provider's reply. A mapping's own keys are input too.
"""
from __future__ import annotations

import json
import logging
import traceback
from collections.abc import Iterator
from pathlib import Path
from typing import cast

from pydantic import BaseModel, ValidationError

from krepis.llm_errors import http_status_of

_PACKAGE = Path(__file__).parent


def _type_name(error: BaseException) -> str:
    return type(error).__name__


def failure(error: BaseException) -> str:
    """The error's type and direct cause, our own innermost line, and its SQLSTATE or HTTP status."""
    text = " from ".join(_type_name(e) for e in (error, error.__cause__) if e is not None)
    frames = traceback.extract_tb(error.__traceback__)
    ours = [frame for frame in frames if _PACKAGE in Path(frame.filename).parents] or frames
    if ours:
        text += f" at {Path(ours[-1].filename).name}:{ours[-1].lineno}"
    if isinstance(state := cast(object, getattr(error, "sqlstate", None)), str):
        text += f", SQLSTATE {state}"
    # botocore keeps the parsed answer as nested mappings, not as a response object.
    answer = cast(object, getattr(error, "response", None))
    metadata = cast("dict[str, object]", answer).get("ResponseMetadata") if isinstance(answer, dict) else None
    aws_status = cast("dict[str, object]", metadata).get("HTTPStatusCode") if isinstance(metadata, dict) else None
    if status := http_status_of(error) or (aws_status if isinstance(aws_status, int) else None):
        text += f", HTTP {status}"
    return text


def _field_names(schema: object) -> Iterator[str]:
    """Every field name in a JSON schema, at any depth."""
    if isinstance(schema, dict):
        node = cast("dict[str, object]", schema)
        if isinstance(fields := node.get("properties"), dict):
            yield from cast("dict[str, object]", fields)
        for value in node.values():
            yield from _field_names(value)
    elif isinstance(schema, list):
        for value in cast("list[object]", schema):
            yield from _field_names(value)


def invalid_fields(error: ValidationError, model: type[BaseModel]) -> str:
    """Where *model* refused its input, and why, as ``field.path: error_type``. A name that the
    model does not declare, such as an unknown field or a mapping's key, is shown as ``<key>``. So is
    a number: pydantic reports a list position and a numeric key, such as an account id, alike."""
    names = set(_field_names(model.model_json_schema()))
    return "; ".join(
        (".".join(str(part) if part in names else "<key>" for part in item["loc"]) or "<root>")
        + f": {item['type']}"
        for item in error.errors(include_url=False, include_context=False, include_input=False))


class _LibraryLog(logging.Formatter):
    def __init__(self, own: str) -> None:
        super().__init__()
        self._own: str = own

    def format(self, record: logging.LogRecord) -> str:
        if record.name == self._own or record.name.startswith(f"{self._own}."):
            return record.getMessage()
        error = record.exc_info[1] if record.exc_info else None
        return json.dumps({"step": "library log", "outcome": record.levelname, "error": error and _type_name(error),
                           "at": f"{record.name}:{record.lineno}"}, sort_keys=True)


def start_logging(own: str) -> None:
    """For a process entry point. Records of the logger *own* are printed as they are. From any
    other one, only who logged, where, and the exception's type."""
    handler = logging.StreamHandler()
    handler.setFormatter(_LibraryLog(own))
    logging.basicConfig(level=logging.WARNING, handlers=[handler], force=True)
    logging.getLogger(own).setLevel(logging.INFO)
