from __future__ import annotations

import io
import json
import runpy
import sys
from pathlib import Path
from urllib.error import HTTPError

import pytest
import yaml

from krepis import litellm_group_canary as canary
from krepis._registry_check_inputs import InputError
from krepis.probe_llm_capabilities import ProbeError


def _registry(path: Path, groups: dict[str, list[str]]) -> Path:
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "models": [
                    {"id": "parked", "status": "unavailable", "model": "retired"},
                    {"id": "active", "status": "active", "model": "vendor/primary"},
                    {
                        "id": "native",
                        "status": "active",
                        "execution_transport": "native",
                    },
                ],
                "model_groups": groups,
            }
        )
    )
    return path


def test_canary_expects_first_live_api_primary_and_rejects_unservable_chains(
    tmp_path: Path,
) -> None:
    path = _registry(
        tmp_path / "registry.yaml",
        {"example": ["parked", "active"], "native": ["native"], "empty": []},
    )
    assert canary.load_expected_primaries(path) == ({"example": "vendor/primary"}, ("empty",))
    for member, message in [
        ("missing", "not in models"),
        ("parked", "no live members"),
    ]:
        with pytest.raises(InputError, match=message):
            canary.load_expected_primaries(_registry(path, {"example": [member]}))


@pytest.mark.parametrize(
    ("reply", "healthy"),
    [
        ({"model": "example"}, True),
        ({"model": "different-prefix/primary"}, True),
        ({"model": "fallback"}, False),
    ],
)
def test_chat_canary_detects_fallbacks_and_missing_model_echo(
    monkeypatch: pytest.MonkeyPatch,
    reply: dict[str, object],
    healthy: bool,
) -> None:
    monkeypatch.setattr(canary, "_post", lambda *_args: reply)
    got = canary.probe_group(
        "example",
        "vendor/primary",
        router_url="http://example.invalid",
        api_key="fixture",
        timeout=1,
    )
    assert got["healthy"] is healthy


@pytest.mark.parametrize(
    ("error", "reports"),
    [
        (HTTPError("", 503, "", {}, io.BytesIO(b"service unavailable")), "HTTP 503"),
    ],
)
def test_endpoint_transport_errors_produce_failed_verdicts(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    reports: str,
) -> None:
    def fail(*_args: object) -> None:
        raise error

    monkeypatch.setattr(canary, "_post", fail)
    args = {"router_url": "http://example.invalid", "api_key": "fixture", "timeout": 1}
    for result in (
        canary.probe_group("example", "primary", **args),
        canary.probe_group_anthropic("example", **args),
    ):
        assert not result["healthy"]
        assert reports in result["detail"]


@pytest.mark.parametrize(
    ("reply", "healthy"),
    [({"type": "message"}, True), ({"content": []}, True)],
)
def test_anthropic_probe_requires_a_messages_reply(
    monkeypatch: pytest.MonkeyPatch,
    reply: dict[str, object],
    healthy: bool,
) -> None:
    monkeypatch.setattr(canary, "_post", lambda *_args: reply)
    result = canary.probe_group_anthropic(
        "example", router_url="https://example.invalid", api_key="fixture", timeout=1
    )
    assert result["healthy"] is healthy


def test_anthropic_probe_labels_admission_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refused(*_args: object) -> None:
        raise HTTPError(
            "", 429, "", {}, io.BytesIO(b"No deployments available; cooldown_list=[]")
        )

    monkeypatch.setattr(canary, "_post", refused)
    result = canary.probe_group_anthropic(
        "example", router_url="https://example.invalid", api_key="fixture", timeout=1
    )
    assert "ADMITTED NO DEPLOYMENT" in result["detail"]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"data": [{"model_name": "example"}]}, 1),
        ([{"model_name": "example"}], 1),
    ],
)
def test_deployment_reader_accepts_both_router_response_shapes(
    monkeypatch: pytest.MonkeyPatch,
    body: object,
    expected: int,
) -> None:
    def read(request: object, *, timeout: int) -> io.BytesIO:
        assert request.full_url.endswith("/model/info")
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(canary.urllib.request, "urlopen", read)
    assert (
        len(canary.fetch_deployments("https://example.invalid/", "fixture", 1))
        == expected
    )
    with pytest.raises(ProbeError, match="scheme"):
        canary.fetch_deployments("file:///tmp/example", "fixture", 1)


def test_canary_fails_both_endpoint_and_admission_regressions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = _registry(tmp_path / "registry.yaml", {"example": ["active"]})
    args = [
        "--registry",
        str(path),
        "--router-url",
        "https://example.invalid",
        "--must-admit-input-tokens",
        "250",
    ]
    monkeypatch.setattr(canary, "resolve_api_key", lambda: "fixture")

    def post(url: str, *_args: object) -> dict[str, str]:
        if url.endswith("completions"):
            return {"model": "example"}
        raise HTTPError("", 400, "", {}, io.BytesIO(b"synthetic messages failure"))

    monkeypatch.setattr(canary, "_post", post)
    monkeypatch.setattr(
        canary,
        "fetch_deployments",
        lambda *_args: [
            {"model_name": "example", "litellm_params": {"tpm": 249}},
            {
                "model_name": "fallback",
                "litellm_params": {"tpm": 249, "model": "secondary"},
            },
            {"model_name": "unbounded"},
            {"model_name": "good", "litellm_params": {"tpm": 250}},
        ],
    )
    assert canary.main(args) == 1
    assert "FAIL" in capsys.readouterr().out
    assert canary.main(args + ["--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert len(report) == 2
    assert "/v1/messages FAILED" in report[0]["detail"]
    assert report[1]["endpoint"] == "(static)"
    assert report[0]["admission_floor_verified"] == 250

    monkeypatch.setattr(
        canary, "_post", lambda *_args: {"model": "example", "type": "message"}
    )
    monkeypatch.setattr(canary, "fetch_deployments", lambda *_args: [])
    assert canary.main(args) == 0
    assert canary.main(args + ["--json"]) == 0



def test_canary_requires_input_and_a_positive_token_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "registry.yaml"
    args = [
        "--registry",
        str(path),
        "--router-url",
        "https://example.invalid",
        "--must-admit-input-tokens",
    ]
    assert canary.main(args + ["1"]) == 2
    _registry(path, {})
    assert canary.main(args + ["1"]) == 2
    monkeypatch.setattr(sys, "argv", ["canary", *args, "0"])
    with pytest.raises(SystemExit, match="2"):
        runpy.run_path(canary.__file__, run_name="__main__")
    with pytest.raises(SystemExit, match="2"):
        canary.main(args + ["1", "--timeout", "0"])


def test_canary_reports_missing_primary_name_and_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _registry(tmp_path / "registry.yaml", {"sample": ["active"]})
    args = ["--registry", str(path), "--router-url", "https://example.invalid",
            "--must-admit-input-tokens", "100"]
    text = path.read_text()
    path.write_text(text.replace("  model: vendor/primary\n", ""))
    assert canary.main(args) == 2
    assert "needs a model name" in capsys.readouterr().err
    path.write_text(text)

    def no_key() -> str:
        raise RuntimeError("no fixture key")

    monkeypatch.setattr(canary, "resolve_api_key", no_key)
    assert canary.main(args) == 2
    assert "no fixture key" in capsys.readouterr().err
