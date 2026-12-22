"""Find the Lambda functions that hold a model provider's credential themselves.

A function that holds one can call the provider without the router, its spend
cap or its log. Every published version counts, because an alias can run an old
one after the newest is clean.

The state read is ``lambda:ListFunctions``, all pages, in each configured
region. Only the names of environment variables are looked at. A credential
under another name, or one read from a secret store at run time, is not seen.

``--inputs`` is the operator's policy, a :class:`CustodyInputs` document. Exit
status follows :mod:`krepis._registry_check`: a failed page, a region with no
function, a repeated version, another account or an unreadable environment is 2.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Dict, List, Optional, Protocol, Set, Tuple, cast

import boto3  # pyright: ignore[reportMissingTypeStubs]
from pydantic import Field, model_validator

from ._registry_check import InputError, Ledger, load, run_check
from .model_registry import Name, SchemaVersion, Strict, Text, refused
from .safe_arguments import ArgumentParser
from .safe_errors import start_logging

_Variable = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_]*$")]
_Region = Annotated[str, Field(pattern=r"^[a-z]{2}(-[a-z]+)+-[0-9]$")]


class AllowedCredential(Strict):
    """One function in one region that may hold one credential, and why."""

    region: _Region
    function: Name
    variable: _Variable
    reason: Text


class CustodyInputs(Strict):
    schema_version: SchemaVersion
    account_id: Annotated[str, Field(pattern=r"^[0-9]{12}$")]
    regions: Annotated[List[_Region], Field(min_length=1)]
    #: Environment variable names that hold a provider credential.
    credential_names: Annotated[List[_Variable], Field(min_length=1)]
    allowed: List[AllowedCredential]

    @model_validator(mode="after")
    def _allowed_regions_are_read(self) -> CustodyInputs:
        if not {entry.region for entry in self.allowed} <= set(self.regions):
            raise refused("an allowed entry names a region that is not in regions")
        return self


class _Paginator(Protocol):
    def paginate(self, *, FunctionVersion: str) -> Iterable[Mapping[str, object]]: ...


class _Lambda(Protocol):
    def get_paginator(self, operation_name: str) -> _Paginator: ...


def _check_region(ledger: Ledger, region: str, inputs: CustodyInputs) -> Set[Tuple[str, str]]:
    """Compare every version of every function, and return the pairs that were found."""
    client = cast(_Lambda, boto3.client("lambda", region_name=region))  # pyright: ignore[reportUnknownMemberType]  # untyped SDK
    allowed = {(entry.function, entry.variable) for entry in inputs.allowed if entry.region == region}
    held: Dict[str, Dict[str, List[str]]] = {}
    listed: Set[Tuple[str, str]] = set()
    for page in client.get_paginator("list_functions").paginate(FunctionVersion="ALL"):
        for function in cast("List[Mapping[str, object]]", page["Functions"]):
            name, version = cast(str, function["FunctionName"]), cast(str, function["Version"])
            item = f"function {name} in {region}"
            if cast(str, function["FunctionArn"]).split(":")[4] != inputs.account_id:
                raise InputError("account_id", "these AWS credentials belong to another account")
            if (name, version) in listed:
                raise InputError(region, "a function version came back twice, so another may be missing")
            listed.add((name, version))
            if name not in held:
                ledger.owe(item)
                held[name] = {}
            environment = cast("Mapping[str, Mapping[str, object]]", function.get("Environment", {"Variables": {}}))
            if "Error" in environment or "Variables" not in environment:
                ledger.leave(item, "Lambda could not read the environment of one of its versions")
                continue
            for variable in set(environment["Variables"]).intersection(inputs.credential_names):
                held[name].setdefault(variable, []).append(version)
    if not held:
        raise InputError(region, "no function came back")
    for name, variables in held.items():
        stray = {variable: versions for variable, versions in variables.items() if (name, variable) not in allowed}
        _ = ledger.expect(f"function {name} in {region}", not stray, f"function {name} in {region} holds " + "; ".join(
            f"{variable} in {len(versions)} version(s), {'also' if '$LATEST' in versions else 'not'} in $LATEST"
            for variable, versions in sorted(stray.items())))
    return {(name, variable) for name, variables in held.items() for variable in variables}


def check(ledger: Ledger, inputs_path: Path) -> None:
    inputs = load(inputs_path, CustodyInputs)
    found: Set[Tuple[str, str, str]] = set()
    for region in inputs.regions:
        found |= {(region, *pair) for pair in _check_region(ledger, region, inputs)}
    if ledger.unexamined:
        return  # an entry may belong to what could not be read
    for number, entry in enumerate(inputs.allowed):
        item = f"allowed entry {number}, counted from 0"
        ledger.owe(item)
        _ = ledger.expect(item, (entry.region, entry.function, entry.variable) in found, f"{item}, matches nothing; delete it")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = ArgumentParser(description="Find Lambda functions that hold a model provider's credential.")
    _ = parser.add_argument("--inputs", type=Path, required=True)
    return run_check("functions and allowed entries", lambda ledger: check(ledger, cast(Path, parser.parse_args(argv).inputs)))


if __name__ == "__main__":
    start_logging("krepis.check_lambda_custody")
    raise SystemExit(main())
