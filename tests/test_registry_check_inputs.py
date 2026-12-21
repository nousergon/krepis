"""Every CLI rejects inputs it could not measure."""

from __future__ import annotations

from collections.abc import Callable
from io import BytesIO
from urllib import request
from pathlib import Path
from typing import Optional

import pytest
import yaml

from krepis import (
    check_installed_price_card_drift, check_model_group_membership_drift,
    check_tier_capability_contract, litellm_group_canary, reconcile_llm_model_registry,
    validate_llm_callsite_registry, validate_llm_model_registry,
)


def _membership(path: Path) -> int:
    return check_model_group_membership_drift.main(["--registry", str(path)])


def _reconciler(path: Path) -> int:
    fixtures = Path(__file__).parent / "fixtures" / "registry_cli"
    args = [
        "--registry", str(path), "--check",
        "--offline-litellm", str(fixtures / "litellm.json"),
        "--offline-openrouter", str(fixtures / "openrouter.json"),
    ]
    return _exit_status(reconcile_llm_model_registry.main, args)


def _exit_status(main: Callable[[list[str]], Optional[int]], argv: list[str]) -> int:
    try:
        return main(argv) or 0
    except SystemExit as exc:
        assert isinstance(exc.code, int)
        return exc.code




def _model_validator(path: Path) -> int:
    return _validator("model", ["--inputs", str(path)])


def _callsite_validator(path: Path) -> int:
    return _validator("callsite", ["--inputs", str(path)])


def _validator(kind: str, extra: list[str]) -> int:
    fixtures = Path(__file__).parent / "fixtures" / "registry_validators"
    registry = fixtures / "LLM_MODEL_REGISTRY.yaml"
    callsites = fixtures / "LLM_CALLSITE_REGISTRY.yaml"
    if kind == "model":
        args = ["--registry", str(registry), "--callsites", str(callsites),
                "--ports", str(fixtures / "ports.yaml")]
        return _exit_status(validate_llm_model_registry.main, [*args, *extra])
    args = ["--registry", str(callsites), "--model-registry", str(registry),
            "--necessity-baseline", str(fixtures / "baseline.yaml")]
    return _exit_status(validate_llm_callsite_registry.main, [*args, *extra])


@pytest.mark.parametrize(("mode", "source_bytes"), [("--presence", b"\xff"), ("--drift", b"broken ("), ("--drift", b"\xff")])
def test_validator_source_scan_fails_closed(
    mode: str,
    source_bytes: bytes,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixtures = Path(__file__).parent / "fixtures" / "registry_validators"
    policy = yaml.safe_load((fixtures / "inputs.yaml").read_text())
    policy["callsite"]["primary_repository"] = "example"
    policy["callsite"]["repository_roots"] = {"example": "."}
    (tmp_path / "task.py").touch()
    policy["callsite"]["delegated_registries"] = {}
    policy["callsite"]["grandfathered_ids"] = {}
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(yaml.safe_dump(policy))
    source = tmp_path / "broken.py"
    source.write_bytes(source_bytes)

    assert _validator("callsite", ["--inputs", str(policy_path), mode]) == 2
    diagnostic = capsys.readouterr().err.splitlines()
    assert len(diagnostic) == 1
    assert str(source) in diagnostic[0]


def test_model_inputs_require_distinct_groups(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fixtures = Path(__file__).parent / "fixtures" / "registry_validators"
    policy = yaml.safe_load((fixtures / "inputs.yaml").read_text())
    policy["model"]["disjoint_groups"] = ["same", "same"]
    path = tmp_path / "inputs.yaml"
    path.write_text(yaml.safe_dump(policy))
    assert _model_validator(path) == 2
    assert "disjoint_groups must name two different groups" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("schema_version", 2, "expected schema_version 1"),
        ("minimum_capability_depth", "2", "valid integer"),
    ],
)
def test_model_inputs_reject_invalid_version_and_type(
    key: str,
    value: object,
    message: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixtures = Path(__file__).parent / "fixtures" / "registry_validators"
    policy = yaml.safe_load((fixtures / "inputs.yaml").read_text())
    target = policy if key == "schema_version" else policy["model"]
    target[key] = value
    path = tmp_path / "inputs.yaml"
    path.write_text(yaml.safe_dump(policy))
    assert _model_validator(path) == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("kind", "option"),
    [("model", "--api-output"), ("callsite", "--write-necessity-baseline")],
)
def test_validator_cannot_write_to_an_output_directory(
    kind: str, option: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fixtures = Path(__file__).parent / "fixtures" / "registry_validators"
    args = ["--inputs", str(fixtures / "inputs.yaml"), option]
    if kind == "model":
        args.append(str(tmp_path))
    else:
        args.extend(["--necessity-baseline", str(tmp_path)])
    assert _validator(kind, args) == 2
    assert any(
        line.startswith(f"Unmeasurable: {tmp_path}: ")
        for line in capsys.readouterr().err.splitlines()
    )


def _price_cards(path: Path) -> int:
    return check_installed_price_card_drift.main(["--installed", str(path), "--latest", str(path)])


def _tier_contract(path: Path) -> int:
    fixtures = Path(__file__).parent / "fixtures" / "registry_validators"
    return check_tier_capability_contract.main([
        "--tiers-file", str(path), "--registry", str(fixtures / "LLM_MODEL_REGISTRY.yaml"),
    ])


def _canary_args(path: Path) -> list[str]:
    return [
        "--registry", str(path), "--router-url", "https://example.invalid",
        "--must-admit-input-tokens", "100",
    ]


def _canary(path: Path) -> int:
    return litellm_group_canary.main(_canary_args(path))


@pytest.mark.parametrize(
    ("endpoint", "body"),
    [
        ("/model/info", b"not JSON"),
        ("/model/info", b'{"error": "unexpected shape"}'),
        ("/model/info", b'{"data":[{"model_name":false}]}'),
        ("/v1/chat/completions", b"not JSON"),
        ("/v1/chat/completions", b'{"model":false}'),
        ("/v1/chat/completions", None),
        ("/v1/messages", b"not JSON"),
        ("/v1/messages", b"{}"),
        ("/v1/messages", None),
    ],
)
def test_unmeasurable_canary_http_input(
    endpoint: str,
    body: Optional[bytes],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "registry.yaml"
    path.write_text(
        "schema_version: 1\nmodels: [{id: sample, model: fixture, status: active}]\n"
        "model_groups: {sample: [sample]}\n"
    )
    responses = {
        "/model/info": b'[{"model_name":"sample"}]',
        "/v1/chat/completions": b'{"model":"sample"}',
        "/v1/messages": b'{"type":"message","content":[]}',
    }

    def fetch(req: request.Request, *, timeout: int) -> BytesIO:
        route = req.selector
        response = body if route == endpoint else responses[route]
        if response is None:
            raise OSError("fixture connection unavailable")
        return BytesIO(response)

    monkeypatch.setattr(request, "urlopen", fetch)
    monkeypatch.setattr(litellm_group_canary, "resolve_api_key", lambda: "fixture")
    assert _canary(path) == 2
    diagnostic = capsys.readouterr().err.splitlines()
    assert len(diagnostic) == 1
    assert diagnostic[0].startswith(f"Unmeasurable: https://example.invalid{endpoint}: ")


@pytest.mark.parametrize("body", [b"{:", b'{"info":{"version":false}}'])
def test_unmeasurable_release_metadata(
    body: bytes,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "prices.yaml"
    path.write_text("cards: []")
    monkeypatch.setattr(request, "urlopen", lambda *_args, **_kw: BytesIO(body))
    assert check_installed_price_card_drift.main(["--installed", str(path)]) == 2
    assert capsys.readouterr().err.startswith("Unmeasurable: https://pypi.org/")


@pytest.mark.parametrize(
    "run",
    [_membership, _reconciler, _model_validator, _callsite_validator,
     _price_cards, _tier_contract, _canary],
)
@pytest.mark.parametrize(
    "content",
    [
        pytest.param(None, id="missing"),
        pytest.param(b"unreadable", id="unreadable"),
        pytest.param("", id="empty"),
        pytest.param("null", id="null"),
        pytest.param("{}", id="empty-mapping"),
        pytest.param("[]", id="wrong-top-level"),
        pytest.param('{"schema_version": 1, "models": [{"id": []}], "model_groups": {}}', id="wrong-field"),
        pytest.param("{:", id="unparseable"),
        pytest.param("schema_version: 1\nschema_version: 2\nmodels: []", id="duplicate-key"),
    ],
)
def test_unmeasurable_input(
    run: Callable[[Path], int],
    content: Optional[str | bytes],
    input_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if isinstance(content, bytes):
        _deny_read(input_path, monkeypatch)
    elif content is not None:
        input_path.write_text(content, encoding="utf-8")
    assert run(input_path) == 2
    diagnostic = capsys.readouterr().err.splitlines()
    assert len(diagnostic) == 1
    assert diagnostic[0].startswith(f"Unmeasurable: {input_path}: ")


@pytest.mark.parametrize(
    ("catalogue", "body"),
    [
        ("litellm", b"not JSON"),
        ("litellm", b'{"fixture":{},"fixture":{}}'),
        ("litellm", b'{"fixture":{"input_cost_per_token":NaN}}'),
        ("litellm", b'{"fixture": {"max_input_tokens": "wrong"}}'),
        ("openrouter", b'{"error": "not a catalogue"}'),
        ("openrouter", b'{"data": [{"id": false}]}'),
    ],
)
def test_unmeasurable_catalogue_response(
    catalogue: str,
    body: bytes,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixtures = Path(__file__).parent / "fixtures" / "registry_cli"
    args = ["--registry", str(fixtures / "registry.yaml"), "--check"]
    other = "openrouter" if catalogue == "litellm" else "litellm"
    args.extend([f"--offline-{other}", str(fixtures / f"{other}.json")])

    class Response(BytesIO):
        status = 200

    urls: list[str] = []

    def fetch(url: str, *, timeout: int) -> Response:
        urls.append(url)
        return Response(body)

    monkeypatch.setattr(request, "urlopen", fetch)
    assert _exit_status(reconcile_llm_model_registry.main, args) == 2
    diagnostic = capsys.readouterr().err.splitlines()
    assert len(urls) == len(diagnostic) == 1
    assert diagnostic[0].startswith(f"Unmeasurable: {urls[0]}: ")


@pytest.fixture
def input_path(tmp_path: Path) -> Path:
    return tmp_path / "input.yaml"


def _deny_read(input_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    read_text = Path.read_text

    def read(path: Path, *args: str, **kwargs: str) -> str:
        if path == input_path:
            raise PermissionError("permission denied")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)


@pytest.mark.parametrize("row", [
    {"id": "sample", "execution_transport": "invalid"},
    {"id": "sample", "provider": "fixture"},
    {"id": "sample", "provider": "fixture", "model": "sample", "route": "invalid"},
])
def test_reconciler_requires_measurable_api_identity(
    row: dict[str, object], input_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    input_path.write_text(json.dumps({"schema_version": 1, "models": [row]}))
    assert _reconciler(input_path) == 2
    assert capsys.readouterr().err.startswith(f"Unmeasurable: {input_path}: ")
