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
    "a clean version comes back without its number":
        ([*GOOD, [{key: value for key, value in function("late").items() if key != "Version"}]], 2, "stopped the check"),
    "a page repeats a version, so another may be missing": ([*GOOD, GOOD[1]], 2, "a function version came back twice"),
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


#: Failure -> what the second region lists, its allowed functions, the exit status, and words the output must say.
REGIONS: dict[str, tuple[list[Any], list[str], int, str]] = {
    "nothing wrong": ([[function("other", "EXAMPLE_API_KEY")]], ["other"], 0, "OK:"),
    "a wrong region name lists nothing": ([[]], [], 2, "eu-west-1: no function came back"),
    "an entry covers a function of the same name elsewhere":
        ([[function("writer", "EXAMPLE_API_KEY")]], [], 1, "function writer in eu-west-1 holds EXAMPLE_API_KEY"),
    "an entry looks used because the other region uses it": ([[function("writer")]], ["writer"], 1, "allowed entry 1"),
}


@pytest.mark.parametrize(("pages", "allowed", "status", "words"), REGIONS.values(), ids=REGIONS)
def test_each_region_is_judged_by_its_own_entries(
    pages: list[Any], allowed: list[str], status: int, words: str,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    clients = {}
    for region, answer in (("us-east-1", GOOD), ("eu-west-1", pages)):
        stub_lambda(monkeypatch, answer)
        clients[region] = boto3.client
    monkeypatch.setattr(boto3, "client", lambda service, region_name: clients[region_name](service, region_name))
    policy = yaml.safe_load(INPUTS.read_text())
    policy["regions"].append("eu-west-1")
    policy["allowed"] += [{**policy["allowed"][0], "region": "eu-west-1", "function": name} for name in allowed]
    path = tmp_path / "inputs.yaml"
    _ = path.write_text(yaml.safe_dump(policy))
    result, shown = main(["--inputs", str(path)]), "".join(capsys.readouterr())
    assert (result, words in shown) == (status, True), shown


def test_an_entry_for_a_region_nobody_reads_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    policy = yaml.safe_load(INPUTS.read_text())
    policy["allowed"][0]["region"] = "eu-west-1"
    path = tmp_path / "inputs.yaml"
    _ = path.write_text(yaml.safe_dump(policy))
    assert main(["--inputs", str(path)]) == 2
    assert "not in regions" in capsys.readouterr().err
