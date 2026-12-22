"""The Lambda custody check against botocore's own client, paginator and response parser."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Optional

import boto3
import pytest
import yaml
from botocore.stub import Stubber

from krepis.check_lambda_custody import main

INPUTS = Path(__file__).parent / "fixtures" / "registry_checks" / "custody_inputs.yaml"
_VALUE = "value-that-must-not-appear"
_client = boto3.client


def function(name: str, *names: str, version: str = "$LATEST", account: str = "0" * 12, **fields: Any) -> dict[str, Any]:
    environment = {"Environment": {"Variables": dict.fromkeys(names, _VALUE)}} if names else {}
    arn = ":".join(["arn", "aws", "lambda", "us-east-1", account, "function", name, version])
    return {"FunctionName": name, "FunctionArn": arn, "Version": version, **environment, **fields}


GOOD = [[function("writer", "EXAMPLE_API_KEY", "LOG_LEVEL")], [function("reader"), function("quiet", "LOG_LEVEL")]]


def stub_lambda(monkeypatch: pytest.MonkeyPatch, pages: list[Any]) -> None:
    """Answer each listing with *pages*; one that is text is that API error."""

    def client(service: str, region_name: Optional[str] = None) -> Any:
        real = _client(service, region_name=region_name, aws_access_key_id="x", aws_secret_access_key="x")
        stubber = Stubber(real)
        for number, page in enumerate(pages):
            if isinstance(page, str):
                stubber.add_client_error("list_functions", page, _VALUE, 403)
                continue
            more = {"NextMarker": f"m{number + 1}"} if number + 1 < len(pages) else {}
            asked = {"Marker": f"m{number}"} if number else {}
            body = page if isinstance(page, dict) else {"Functions": page}
            stubber.add_response("list_functions", {**body, **more}, {"FunctionVersion": "ALL", **asked})
        stubber.activate()
        return real

    monkeypatch.setattr(boto3, "client", client)


ERROR = {"Environment": {"Error": {"ErrorCode": "AccessDeniedException", "Message": _VALUE}}}
#: Failure -> the pages, the exit status, and words the output must say.
CASES: dict[str, tuple[list[Any], int, str]] = {
    "nothing wrong": (GOOD, 0, "OK: 4 functions"),
    "a function on the last page holds a credential":
        ([*GOOD, [function("late", "OTHER_API_KEY")]], 1, "function late in us-east-1 holds OTHER_API_KEY in 1 version(s), also"),
    "an alias still runs an old version that holds one":
        ([*GOOD, [function("reader", "EXAMPLE_API_KEY", version="3")]], 1, "reader in us-east-1 holds EXAMPLE_API_KEY in 1 version(s), not"),
    "one allowed credential covers a second one":
        ([[function("writer", "EXAMPLE_API_KEY", "OTHER_API_KEY")]], 1, "writer in us-east-1 holds OTHER_API_KEY"),
    "an allowed entry outlives its use and hides the next one": ([[function("writer")]], 1, "allowed entry 0"),
    "a later page is refused": ([GOOD[0], "AccessDeniedException"], 2, "stopped the check"),
    "the first page is refused": (["AccessDeniedException"], 2, "stopped the check"),
    "a page has no function list": ([GOOD[0], {}], 2, "stopped the check"),
    "no function came back": ([[]], 2, "no function came back"),
    "an environment cannot be decrypted": ([*GOOD, [function("sealed", **ERROR)]], 2, "function sealed in us-east-1: Lambda could not"),
    "an old version's environment cannot be decrypted":
        ([*GOOD, [function("reader", version="3", **ERROR)]], 2, "function reader in us-east-1: Lambda could not"),
    "an allowed function that cannot be read looks unused": ([[function("writer", **ERROR)]], 2, "function writer in us-east-1"),
    "an environment comes back in part":
        ([*GOOD, [function("odd", Environment={"Variables": {}, **ERROR["Environment"]})]], 2, "function odd in us-east-1"),
    "an environment comes back without variables": ([*GOOD, [function("odd", Environment={})]], 2, "function odd in us-east-1"),
    "another account answers": ([[function("writer", "EXAMPLE_API_KEY", account="1" * 12)]], 2, "another account"),
}


@pytest.mark.parametrize(("pages", "status", "words"), CASES.values(), ids=CASES)
def test_each_failure_has_its_status_and_no_value_is_shown(
    pages: list[Any], status: int, words: str, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    stub_lambda(monkeypatch, copy.deepcopy(pages))
    result, shown = main(["--inputs", str(INPUTS)]), "".join(capfd.readouterr())
    assert (result, words in shown, _VALUE in shown) == (status, True, False), shown
    assert status != 2 or "matches nothing" not in shown


def test_a_second_region_without_a_function_is_not_a_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A region that lists nothing, as with a wrong name, hides behind one that lists some."""
    stub_lambda(monkeypatch, GOOD)
    answer = boto3.client
    stub_lambda(monkeypatch, [[]])
    empty = boto3.client
    monkeypatch.setattr(boto3, "client", lambda service, region_name: (answer if region_name == "us-east-1" else empty)(service, region_name))
    path = tmp_path / "inputs.yaml"
    _ = path.write_text(yaml.safe_dump({**yaml.safe_load(INPUTS.read_text()), "regions": ["us-east-1", "eu-west-1"]}))
    assert main(["--inputs", str(path)]) == 2
    assert "eu-west-1: no function came back" in capsys.readouterr().err
