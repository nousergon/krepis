"""Every CLI rejects inputs it could not measure."""

from __future__ import annotations

import json
from collections.abc import Callable
from io import BytesIO
from urllib import request
from pathlib import Path
from typing import NamedTuple, Optional

import pytest
import yaml

from krepis import (
    check_installed_price_card_drift, check_llm_custody_conformance,
    check_model_group_membership_drift, check_provider_balance, check_retired_callsites,
    check_tier_capability_contract, litellm_group_canary, reconcile_llm_model_registry,
    validate_llm_callsite_registry, validate_llm_model_registry,
)
from krepis._registry_check_inputs import CheckResult, verdict


_CLI_FIXTURES = Path(__file__).parent / "fixtures" / "registry_cli"


def _exit_status(main: Callable[[list[str]], Optional[int]], argv: list[str]) -> int:
    try:
        return main(argv) or 0
    except SystemExit as exc:
        assert isinstance(exc.code, int)
        return exc.code


class Cli(NamedTuple):
    """One CLI, run with ``path`` as its primary input, and its bad documents."""

    run: Callable[[Path], int]
    wrong_field: object
    no_items: object
    unexaminable: object


def _membership(path: Path) -> int:
    return check_model_group_membership_drift.main(["--registry", str(path)])


def _reconciler(path: Path) -> int:
    return reconcile_llm_model_registry.main([
        "--registry", str(path),
        "--offline-litellm", str(_CLI_FIXTURES / "litellm.json"),
        "--offline-openrouter", str(_CLI_FIXTURES / "openrouter.json"),
    ])


_VALIDATOR_FIXTURES = Path(__file__).parent / "fixtures" / "registry_validators"


def _model_validator(path: Path) -> int:
    fixtures = _VALIDATOR_FIXTURES
    return validate_llm_model_registry.main([
        "--registry", str(path), "--callsites", str(fixtures / "LLM_CALLSITE_REGISTRY.yaml"),
        "--ports", str(fixtures / "ports.yaml"), "--inputs", str(fixtures / "inputs.yaml"),
    ])


def _callsite_validator(path: Path) -> int:
    policy = yaml.safe_load((_VALIDATOR_FIXTURES / "inputs.yaml").read_text())
    policy["callsite"].update(primary_repository="example", repository_roots={"example": "."})
    inputs = path.parent / "inputs.yaml"
    inputs.write_text(yaml.safe_dump(policy))
    baseline = path.parent / "baseline.yaml"
    baseline.write_text(f"schema_version: 1\ngenerated_from: {path.name}\nunrecorded_ids: []\n")
    return validate_llm_callsite_registry.main([
        "--registry", str(path), "--model-registry", str(_VALIDATOR_FIXTURES / "LLM_MODEL_REGISTRY.yaml"),
        "--necessity-baseline", str(baseline), "--inputs", str(inputs), "--drift",
    ])


def _callsite_row(**changes: object) -> dict[str, object]:
    rows = yaml.safe_load((_VALIDATOR_FIXTURES / "LLM_CALLSITE_REGISTRY.yaml").read_text())
    return {**rows["callsites"][0], **changes}


def _api_row(model: str) -> dict[str, object]:
    return {"id": "sample", "provider": "example", "route": "direct", "model": model, "status": "active"}


def _price_cards(path: Path) -> int:
    return check_installed_price_card_drift.main(["--installed", str(path), "--latest", str(path)])


def _tier_contract(path: Path) -> int:
    return check_tier_capability_contract.main([
        "--tiers-file", str(path), "--tiers-key", "app.llm.tiers",
        "--registry", str(_VALIDATOR_FIXTURES / "LLM_MODEL_REGISTRY.yaml"),
    ])


def _canary_args(path: Path) -> list[str]:
    return [
        "--registry", str(path), "--router-url", "https://example.invalid",
        "--must-admit-input-tokens", "100",
    ]


def _canary(path: Path) -> int:
    return litellm_group_canary.main(_canary_args(path))


def _retired(path: Path) -> int:
    return check_retired_callsites.main([
        "--registry", str(path), "--repo-root", f"sample={path.parent}",
    ])


def _custody_args(path: Path) -> list[str]:
    return [
        "--registry", str(path), "--repo-dir", f"sample={path.parent}",
        "--provider-key", "SAMPLE_PROVIDER_KEY",
    ]


def _custody(path: Path) -> int:
    return check_llm_custody_conformance.main(_custody_args(path))


def _custody_registry(path: Path) -> int:
    # Every scanned repository is an item, so only exceptions can be absent.
    return check_llm_custody_conformance.main([*_custody_args(path), "--validate-registry"])


def _balance(path: Path) -> int:
    return check_provider_balance.main([
        "--registry", str(path), "--ssm-region", "example-region", "--dry-run",
    ])


# A CLI added here inherits every kind of unmeasurable input below.
CLIS = {
    "membership": Cli(
        _membership,
        wrong_field={"schema_version": 1, "models": [], "model_groups": {"sample": "wrong"}},
        no_items={"schema_version": 1, "models": [], "model_groups": {}},
        unexaminable={"schema_version": 1, "models": [{"group": "sample"}], "model_groups": {}},
    ),
    "reconcile": Cli(
        _reconciler,
        wrong_field={"schema_version": 1, "models": [{"id": False}]},
        no_items={"schema_version": 1, "models": [
            {"id": "native", "execution_transport": "native", "status": "active"},
            {**_api_row("synthetic"), "status": "deprecated"},
        ]},
        # The only upstream card this row resolves to is malformed.
        unexaminable={"schema_version": 1, "models": [_api_row("malformed")]},
    ),
    "model-validator": Cli(
        _model_validator,
        wrong_field={"schema_version": 1, "models": [{"id": False}], "model_groups": {}},
        no_items={"schema_version": 1, "models": [], "model_groups": {}},
        unexaminable={"schema_version": 1, "models": [{"id": "sample"}], "model_groups": {}},
    ),
    "callsite-validator": Cli(
        _callsite_validator,
        wrong_field={"schema_version": 1, "callsites": [{"id": False}]},
        no_items={"schema_version": 1, "callsites": []},
        # --drift cannot reach a repository the inputs give no checkout for.
        unexaminable={"schema_version": 1, "callsites": [_callsite_row(repo="elsewhere")]},
    ),
    "price-card": Cli(
        _price_cards,
        wrong_field={"cards": [{"model_name": False}]},
        no_items={"cards": []},
        unexaminable={"cards": [{"model_name": "sample"}]},
    ),
    "tier-contract": Cli(
        _tier_contract,
        wrong_field={"app": {"llm": {"tiers": {"sample": {"group": False}}}}},
        no_items={"app": {"llm": {"tiers": {}}}},
        # A tier that addresses no group has nothing to check against.
        unexaminable={"app": {"llm": {"tiers": {"sample": {"structured_outputs": True}}}}},
    ),
    "canary": Cli(
        _canary,
        wrong_field={"schema_version": 1, "models": [], "model_groups": {"sample": "wrong"}},
        no_items={"schema_version": 1, "models": [], "model_groups": {}},
        # A group with no members has no primary to probe.
        unexaminable={"schema_version": 1, "models": [], "model_groups": {"sample": []}},
    ),
    "retired": Cli(
        _retired,
        wrong_field={"callsites": [{"status": False}]},
        no_items={"callsites": [{"status": "active"}]},
        unexaminable={"callsites": [
            {"status": "retired", "id": "sample", "repo": "elsewhere", "function": "send_old_event"},
        ]},
    ),
    "custody": Cli(
        _custody_registry,
        wrong_field={"_custodial_exceptions": [{"repo": "sample", "path": 3, "classification": "exception"}]},
        no_items={"_custodial_exceptions": []},
        unexaminable={"_custodial_exceptions": [
            {"repo": "elsewhere", "path": "sample.py", "classification": "exception"},
        ]},
    ),
    "balance": Cli(
        _balance,
        wrong_field={"provider_billing": {"sample": {"balance_api": {"available": "true"}}}},
        # A declared-manual provider is out of scope: it has no balance to measure.
        no_items={"provider_billing": {"sample": {"balance_api": {"available": False, "reason": "manual"}}}},
        unexaminable={"provider_billing": {"sample": {"balance_api": {"available": True}}}},
    ),
}

KINDS: dict[str, Callable[[Cli], object]] = {
    "missing": lambda _: None,
    "unreadable": lambda _: PermissionError,
    "empty": lambda _: "",
    "null": lambda _: "null",
    "empty-mapping": lambda _: "{}",
    "wrong-top-level": lambda _: "[]",
    "unparseable": lambda _: "{:",
    "duplicate-key": lambda _: "schema_version: 1\nschema_version: 2\nmodels: []",
    "wrong-field": lambda cli: cli.wrong_field,
    "no-items": lambda cli: cli.no_items,
    "unexaminable-item": lambda cli: cli.unexaminable,
}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("cli", CLIS)
def test_every_cli_exits_2_on_input_it_did_not_fully_examine(
    cli: str,
    kind: str,
    input_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = KINDS[kind](CLIS[cli])
    if content is PermissionError:
        _deny_read(input_path, monkeypatch)
    elif isinstance(content, str):
        input_path.write_text(content, encoding="utf-8")
    elif content is not None:
        input_path.write_text(json.dumps(content), encoding="utf-8")
    assert CLIS[cli].run(input_path) == 2
    report = capsys.readouterr()
    assert len(report.err.splitlines()) == 1
    assert report.err.startswith("Unmeasurable: ")
    assert not report.out


@pytest.mark.parametrize(
    ("catalogue", "body"),
    [
        ("litellm", b"not JSON"),
        ("litellm", b'{"fixture":{},"fixture":{}}'),
        ("litellm", b'{"fixture":{"input_cost_per_token":NaN}}'),
        ("openrouter", b'{"error": "not a catalogue"}'),
        ("openrouter", b'{"data": []}'),
        ("litellm", None),
        ("openrouter", b'{"data": [{"id": false}]}'),
    ],
)
def test_unmeasurable_catalogue_response(
    catalogue: str,
    body: Optional[bytes],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixtures = Path(__file__).parent / "fixtures" / "registry_cli"
    args = ["--registry", str(fixtures / "registry.yaml")]
    other = "openrouter" if catalogue == "litellm" else "litellm"
    args.extend([f"--offline-{other}", str(fixtures / f"{other}.json")])

    class Response(BytesIO):
        status = 503 if body is None else 200

    urls: list[str] = []

    def fetch(url: str, *, timeout: int) -> Response:
        urls.append(url)
        return Response(body or b"")

    monkeypatch.setattr(request, "urlopen", fetch)
    assert _exit_status(reconcile_llm_model_registry.main, args) == 2
    diagnostic = capsys.readouterr().err.splitlines()
    assert len(urls) == len(diagnostic) == 1
    assert diagnostic[0].startswith(f"Unmeasurable: {urls[0]}: ")


def _validator(kind: str, extra: list[str]) -> int:
    fixtures = _VALIDATOR_FIXTURES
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
    assert _validator("model", ["--inputs", str(path)]) == 2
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
    assert _validator("model", ["--inputs", str(path)]) == 2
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


@pytest.mark.parametrize("validate_only", [False, True])
@pytest.mark.parametrize(("repo", "status"), [("sample", 1), ("missing-repo", 2)])
def test_custody_names_stale_and_unverifiable_exception_paths(
    validate_only: bool, repo: str, status: int, input_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_path.write_text(yaml.safe_dump({"_custodial_exceptions": [
        {"repo": repo, "path": "missing.py", "classification": "exception"},
    ]}))
    args = _custody_args(input_path) + (["--validate-registry"] if validate_only else [])
    assert check_llm_custody_conformance.main(args) == status
    report = capsys.readouterr()
    assert f"{repo}/missing.py" in (report.out if status == 1 else report.err)


@pytest.mark.parametrize("content", [
    "callsites: [null]",
    'callsites: [{status: retired, id: sample, repo: "", function: send_old_event}]',
    'callsites: [{status: retired, id: sample, repo: sample, function: null}]',
])
def test_retired_registry_rejects_rows_that_cannot_be_checked(
    content: str, input_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    input_path.write_text(content)
    assert _retired(input_path) == 2
    assert capsys.readouterr().err.startswith(f"Unmeasurable: {input_path}: ")


@pytest.mark.parametrize("run", [_retired, _custody])
def test_source_walk_rejects_unreadable_files_and_directories(
    run: Callable[[Path], int], input_path: Path,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    import os

    input_path.write_text(
        "callsites: [{status: retired, repo: sample, id: old, function: send_old_event}]"
    )
    malformed = input_path.parent / "source.py"
    malformed.write_bytes(b"\xff")
    assert run(input_path) == 2
    assert capsys.readouterr().err.startswith(f"Unmeasurable: {malformed}: ")

    def inaccessible(root: Path, *, onerror: Callable[[OSError], None]) -> None:
        onerror(PermissionError(13, "permission denied", root / "src"))

    monkeypatch.setattr(os, "walk", inaccessible)
    assert run(input_path) == 2
    assert capsys.readouterr().err.startswith(f"Unmeasurable: {input_path.parent / 'src'}: ")


@pytest.mark.parametrize("body", [
    b"not JSON", b"[]", b"{}", b'{"credits":false}', b'{"credits":"NaN"}',
])
def test_balance_rejects_unmeasurable_http_input(
    body: bytes, input_path: Path,
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path.write_text(yaml.safe_dump({"provider_billing": {"sample": {
        "ssm_key": "fixture_parameter",
        "balance_api": {
            "available": True, "endpoint": "https://example.invalid/credits",
            "headroom_field": "credits",
        },
    }}}))
    monkeypatch.setattr(check_provider_balance, "_ssm_param", lambda *_args: "fixture")
    monkeypatch.setattr(request, "urlopen", lambda *_args, **_kw: BytesIO(body))
    assert _balance(input_path) == 2
    diagnostic = capsys.readouterr().err.splitlines()
    assert len(diagnostic) == 1
    assert "not examined: sample (" in diagnostic[0]


def test_a_manual_provider_requires_an_explicit_unavailability_reason(
    input_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    input_path.write_text("provider_billing: {sample: {balance_api: {available: false}}}")
    assert _balance(input_path) == 2
    assert "false with no reason" in capsys.readouterr().err


@pytest.mark.parametrize("row", [
    {"id": "sample", "execution_transport": "invalid"},
    {"id": "sample", "provider": "fixture"},
    {"id": "sample", "provider": "fixture", "model": "sample", "route": "invalid"},
])
def test_reconciler_requires_measurable_api_identity(
    row: dict[str, object], input_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    input_path.write_text(json.dumps({"schema_version": 1, "models": [row]}))
    assert _reconciler(input_path) == 2
    assert capsys.readouterr().err.startswith(f"Unmeasurable: {input_path}: ")


def test_a_count_mismatch_without_names_is_unmeasurable_and_suppresses_the_report(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def report() -> None:
        raise AssertionError("an unmeasurable result must not print its report")

    assert verdict(CheckResult("source", "rows", 2, 3, 0, report)) == 2
    assert capsys.readouterr().err == "Unmeasurable: source: examined 3 of 2 rows\n"
