from __future__ import annotations

import io
import json
import runpy
import sys
from dataclasses import replace
from pathlib import Path
from subprocess import run
from types import ModuleType
from urllib.error import HTTPError

import pytest
import yaml

from krepis import check_provider_balance as balance


@pytest.fixture
def provider() -> balance.ProviderBilling:
    return balance.ProviderBilling(
        provider_id="sample",
        billing_model="example",
        api_available=True,
        endpoint="https://example.invalid/credits",
        method="GET",
        auth="bearer",
        headroom_field="credits",
        reason=None,
        ssm_key="fixture_parameter",
        dashboard=None,
        typical_weekly_usd=4.0,
        headroom_floor_multiple=3.0,
        headroom_floor_usd_fallback=2.0,
    )


def test_low_balance_gate_distinguishes_unknown_degraded_and_exhausted(
    provider: balance.ProviderBilling,
) -> None:
    assert provider.headroom_floor_usd == 12.0
    fallback = replace(provider, headroom_floor_multiple=None)
    assert fallback.headroom_floor_usd == 2.0
    unknown = balance.classify(replace(provider, api_available=False), None, None)
    low = balance.classify(provider, 8.0, None)
    exhausted = balance.classify(provider, 0.0, None)
    error = balance.classify(provider, None, "sample failure")
    ok = balance.classify(provider, 13.0, None)
    no_floor = balance.classify(
        replace(fallback, headroom_floor_usd_fallback=None), 1.0, None
    )
    assert (ok.status, no_floor.status) == ("ok", "ok")
    assert balance.gate_exit_code([]) == 0
    assert balance.gate_exit_code([unknown]) == 0
    assert balance.gate_exit_code([error]) == 2
    assert balance.gate_exit_code([low]) == 1
    assert balance.gate_exit_code([low, exhausted]) == 1
    assert balance.evaluate([exhausted])[0] == "error"
    assert balance.evaluate([unknown])[0] == "attention"
    assert balance.evaluate([low])[0] == "attention"
    assert balance.evaluate([error])[0] == "attention"
    status, summary, findings = balance.evaluate([error, low, unknown])
    assert status == "attention"
    assert "declared unknown" in summary
    assert len(findings) == 3
    assert balance.evaluate([ok])[0] == "ok"
    with pytest.raises(ValueError, match="exactly one"):
        balance.classify(provider, None, None)


@pytest.mark.parametrize(
    ("expression", "error"),
    [
        ("amount[]", ValueError),
        ("missing", KeyError),
        ("credits[0][0]", ValueError),
        ("credits[9]", IndexError),
        ("credits", ValueError),
        ("credits[1]", ValueError),
        ("credits[2].missing", KeyError),
    ],
)
def test_bad_headroom_expression_never_returns_a_balance(
    expression: str,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        balance.extract_field({"credits": ["10", "invalid", 0]}, expression)


def test_supported_balance_api_formats_and_failure_classification(
    provider: balance.ProviderBilling,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert (
        balance.extract_field(
            {"data": [{"total": "10", "spend": 2}]}, "data[0].total - data[0].spend"
        )
        == 8.0
    )
    assert (
        balance.fetch_headroom(replace(provider, ssm_key=None), "example-region")[0]
        is None
    )
    for incomplete in (
        replace(provider, endpoint=None),
        replace(provider, headroom_field=None),
    ):
        assert (
            "endpoint and headroom_field"
            in balance.fetch_headroom(incomplete, "example-region")[1]
        )

    class SSM:
        def get_parameter(
            self, *, Name: str, WithDecryption: bool
        ) -> dict[str, dict[str, str]]:
            assert Name == "fixture_parameter"
            assert WithDecryption
            return {"Parameter": {"Value": " fake-token "}}

    def client(name: str, *, region_name: str) -> SSM:
        assert name == "ssm"
        assert region_name == "example-region"
        return SSM()

    def read(request: object, *, timeout: int) -> io.BytesIO:
        assert request.headers["Authorization"] == "Bearer fake-token"
        return io.BytesIO(b'{"credits": "15"}')

    monkeypatch.setattr(balance.urllib.request, "urlopen", read)
    monkeypatch.setattr(balance.boto3, "client", client)
    assert balance.fetch_headroom(provider, "example-region") == (15.0, None)
    assert (
        "call failed"
        in balance.fetch_headroom(
            replace(provider, endpoint="file:///tmp/example"), "example-region"
        )[1]
    )
    assert (
        "could not read"
        in balance.fetch_headroom(
            replace(provider, headroom_field="not-available"), "example-region"
        )[1]
    )

    class EmptySSM:
        def get_parameter(self, **kwargs: object) -> dict[str, dict[str, str]]:
            return {"Parameter": {"Value": " "}}

    monkeypatch.setattr(balance.boto3, "client", lambda *_args, **_kw: EmptySSM())
    assert "could not read provider credential" in balance.fetch_headroom(provider, "example-region")[1]

    def http_error(*_args: object, **_kwargs: object) -> None:
        raise HTTPError("", 402, "example failure", {}, None)

    monkeypatch.setattr(balance.boto3, "client", client)
    monkeypatch.setattr(balance.urllib.request, "urlopen", http_error)
    assert "HTTP 402" in balance.fetch_headroom(provider, "example-region")[1]
    monkeypatch.setattr(balance.boto3, "client", http_error)
    assert (
        "could not read provider credential"
        in balance.fetch_headroom(provider, "example-region")[1]
    )


def test_provider_cli_never_overwrites_a_destination_without_an_explicit_publisher(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "registry.yaml"
    output = tmp_path / "verdict.json"
    args = [
        "--registry",
        str(path),
        "--ssm-region",
        "example-region",
        "--json",
        str(output),
    ]
    assert balance.main(args) == 2
    path.write_text(
        yaml.safe_dump(
            {
                "provider_billing": {
                    "manual": {
                        "balance_api": {
                            "available": False,
                            "reason": "Synthetic unavailable API",
                        }
                    },
                    "sample": {"balance_api": {"available": True}},
                }
            }
        )
    )
    assert balance.main(args + ["--dry-run", "--provider", "missing"]) == 2
    monkeypatch.setattr(balance, "fetch_headroom", lambda *_args: (13.0, None))
    assert balance.main(args + ["--dry-run", "--provider", "sample"]) == 0
    assert json.loads(output.read_text())["status"] == "ok"

    module = ModuleType("synthetic_publisher")
    publications: list[dict[str, object]] = []
    module.emit = lambda **result: publications.append(result)
    module.invalid = "not callable"

    def unavailable(**result: object) -> None:
        raise OSError("fixture publisher unavailable")

    module.unavailable = unavailable
    monkeypatch.setitem(sys.modules, module.__name__, module)
    for spec in ("synthetic_publisher", "synthetic_publisher:invalid"):
        assert balance.main(args + ["--publisher", spec]) == 2
    assert balance.main(args[:-2] + ["--publisher", "synthetic_publisher:emit"]) == 0
    assert publications[0]["status"] == "attention"
    assert publications[0]["dry_run"] is False
    assert balance.main(args + ["--publisher", "synthetic_publisher:unavailable"]) == 2
    assert balance.main([*args[:-1], str(tmp_path), "--dry-run"]) == 2

    monkeypatch.setattr(
        sys, "argv", ["balance", *args, "--dry-run", "--provider", "manual"]
    )
    with pytest.raises(SystemExit, match="0"):
        runpy.run_path(balance.__file__, run_name="__main__")
    assert json.loads(output.read_text())["findings"][0]["key"] == "manual"


def test_provider_balance_output_matches_the_predecessor_cli_fixture() -> None:
    fixtures = Path(__file__).parent / "fixtures" / "registry_checks"
    expected = json.loads((fixtures / "provider_predecessor_output.json").read_text())
    result = run(
        [
            sys.executable, "-m", balance.__name__, "--registry", "provider_manual.yaml",
            "--ssm-region", "example-region", "--dry-run",
        ],
        cwd=fixtures, capture_output=True, check=False,
    )
    assert (result.returncode, result.stdout, result.stderr) == (
        expected["returncode"], expected["stdout"].encode(), expected["stderr"].encode(),
    )


def test_headroom_subtraction_cannot_produce_an_unbounded_balance() -> None:
    with pytest.raises(ValueError, match="finite balance"):
        balance.extract_field({"credits": 1e308, "adjustment": -1e308}, "credits - adjustment")
