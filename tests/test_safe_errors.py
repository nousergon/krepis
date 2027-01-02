"""No input, message or library text reaches what a program prints about a failure."""
from __future__ import annotations

import subprocess
import sys

import pytest
from botocore.exceptions import ClientError
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from krepis.safe_errors import failure, invalid_fields


class Inner(BaseModel):
    model_config = ConfigDict(extra="forbid")
    port: int
    environment: dict[str, int] = Field(default_factory=dict)

    @field_validator("port")
    @classmethod
    def _quotes_its_input(cls, value: int) -> int:
        if value == 13:
            raise ValueError(f"LEAKED {value}")
        return value


class Outer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    inner: list[Inner]


@pytest.mark.parametrize("inner, expected", [
    ({"port": "LEAKED"}, "inner.<key>.port: int_parsing"),
    ({"port": 13}, "inner.<key>.port: value_error"),
    ({"port": 1, "LEAKED": 2}, "inner.<key>.<key>: extra_forbidden"),
    ({"port": 1, "environment": {"LEAKED": "x"}}, "inner.<key>.environment.<key>: int_parsing"),
    ({"port": 1, "environment": {123456789012: 1}}, "inner.<key>.environment.<key>.<key>: string_type"),
    ({}, "inner.<key>.port: missing"),
])
def test_a_refused_config_is_described_without_its_values_or_unknown_keys(inner: dict[str, object], expected: str) -> None:
    with pytest.raises(ValidationError) as refused:
        Outer.model_validate({"inner": [inner]})
    assert invalid_fields(refused.value, Outer) == expected


def test_a_config_that_is_no_mapping_is_named_as_such() -> None:
    with pytest.raises(ValidationError) as refused:
        Outer.model_validate("LEAKED")
    assert invalid_fields(refused.value, Outer) == "<root>: model_type"


class DriverError(Exception):
    sqlstate = "28P01"


class HTTPError(Exception):
    status_code = 403


def test_a_failure_is_its_types_place_and_status() -> None:
    try:
        try:
            raise HTTPError("LEAKED")
        except HTTPError as cause:
            raise DriverError("LEAKED") from cause
    except DriverError as error:
        text = failure(error)
    assert text.startswith("DriverError from HTTPError at test_safe_errors.py:")
    assert text.endswith(", SQLSTATE 28P01")
    assert failure(HTTPError("LEAKED")) == "HTTPError, HTTP 403"
    refused = {"Error": {"Code": "LEAKED"}, "ResponseMetadata": {"HTTPStatusCode": 403}}
    assert failure(ClientError(refused, "LEAKED")) == "ClientError, HTTP 403"


def test_a_failure_below_our_code_names_our_own_line() -> None:
    try:
        invalid_fields("not an error", Outer)  # pyright: ignore[reportArgumentType]
    except AttributeError as error:
        assert " at safe_errors.py:" in failure(error)


def test_a_library_log_loses_its_text_and_traceback() -> None:
    program = """
import logging
from krepis.safe_errors import start_logging
start_logging("krepis.example")
logging.getLogger("krepis.example.part").info("ours")
logging.getLogger("library").warning("LEAKED %s", "LEAKED")
try:
    raise OSError("LEAKED")
except OSError:
    logging.getLogger("library").exception("LEAKED")
logging.getLogger("krepis.examples").info("LEAKED")
"""
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, check=True)
    assert "LEAKED" not in done.stdout + done.stderr
    ours, warned, failed = done.stderr.splitlines()
    assert ours == "ours"
    assert '"error": null' in warned
    assert '"error": "OSError"' in failed
