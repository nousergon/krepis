from __future__ import annotations

import json
import sys
from datetime import date, datetime
from pathlib import Path

import pytest
import yaml

from krepis import validate_llm_model_registry as v

from krepis.validate_llm_model_registry import (
    DisjointnessExemption,
    parse_disjointness_exemptions,
)


_GROUPS = ("example-review", "example-draft")
_VALID = {
    "provider": "sample",
    "model": "example-model",
    "ruled_by": "example-operator",
    "reason": "synthetic fixture",
    "groups": list(reversed(_GROUPS)),
    "ruled": date(2025, 1, 1),
    "expires": "2025-04-01",
}


def test_disjointness_exemption_is_limited_to_the_exact_model_and_expiry() -> None:
    errors: list[str] = []
    assert parse_disjointness_exemptions(
        {"group_disjointness_exemptions": [_VALID]}, _GROUPS, errors
    ) == [DisjointnessExemption("sample", "example-model", date(2025, 4, 1))]
    assert not errors
    assert parse_disjointness_exemptions({}, _GROUPS, errors) == []


@pytest.mark.parametrize(
    ("entries", "error"),
    [
        ({}, "must be a list"),
        ([3], "must be a mapping"),
        ([{**_VALID, "groups": 3}], "groups"),
        ([{**_VALID, "groups": ["example-review"]}], "groups"),
        ([{**_VALID, "expires": datetime(2025, 4, 1)}], "expires (YYYY-MM-DD)"),
        ([{**_VALID, "expires": "unparseable"}], "expires (YYYY-MM-DD)"),
        ([{**_VALID, "expires": "2024-01-01"}], "precedes"),
        (
            [{**_VALID, "ruled": 0, "reason": "  ", "model": None}],
            "model, reason, ruled",
        ),
    ],
)
def test_malformed_exemptions_never_waive_group_collisions(
    entries: object, error: str
) -> None:
    errors: list[str] = []
    assert (
        parse_disjointness_exemptions(
            {"group_disjointness_exemptions": entries}, _GROUPS, errors
        )
        == []
    )
    assert len(errors) == 1
    assert error in errors[0]


_FIXTURE = Path(__file__).parent / "fixtures" / "registry_validators"
_OMIT = object()


def _inputs(**changes: object) -> v.ModelInputs:
    raw = yaml.safe_load((_FIXTURE / "inputs.yaml").read_text())["model"]
    return v.ModelInputs.model_validate({**raw, **changes})


def _fixture_registry() -> dict[str, object]:
    return yaml.safe_load((_FIXTURE / "LLM_MODEL_REGISTRY.yaml").read_text())


def _validate(
    tmp_path: Path,
    doc: object,
    *,
    inputs: v.ModelInputs | None = None,
    callsites: Path | None = None,
    ports: Path | None = None,
) -> v.Registry:
    path = tmp_path / "registry.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return v.validate(
        path,
        inputs=inputs or _inputs(),
        callsites=callsites or _FIXTURE / "LLM_CALLSITE_REGISTRY.yaml",
        ports=ports or _FIXTURE / "ports.yaml",
    )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("cost_per_1m_input", -1, "greater than or equal to 0"),
        ("status", "unknown", "Input should be"),
        ("execution_transport", "unknown", "Input should be"),
        ("reachable_from", _OMIT, "missing reachable_from"),
        ("reachable_from", [], "reachable_from is empty"),
        ("reachable_from", ["somewhere"], "unknown execution context"),
        ("endpoints", _OMIT, "missing endpoints"),
        ("endpoints", {}, "endpoints is empty"),
        ("endpoints", {"made-up": "https://example.com"}, "unknown wire format"),
        ("endpoints", {"openai": ""}, "endpoints.openai is empty"),
        ("api_base", "https://example.org", "disagrees with endpoints.openai"),
        ("route", "egress_proxy", "route=egress_proxy requires api_base"),
        ("route", "egress_proxy", "route=egress_proxy requires upstream_host"),
        ("capabilities.prompt_caching", True, "cache_min_tokens is null"),
        ("capabilities.cache_ttl_seconds", _OMIT, "cache_ttl_seconds is absent"),
        ("cost_per_1m_cache_read", 32, "declares neither"),
        ("cost_per_1m_output", _OMIT, "cost_per_1m_output is missing"),
        ("max_output_tokens", _OMIT, "max_output_tokens is null"),
        ("params", {"max_tokens": 2000}, "exceeds the provider ceiling"),
        ("params", {"max_tokens": "dynamic"}, "standard"),
        ("thinking", _OMIT, "declares no `thinking`"),
        ("provider", "made-up", "requires api_key_env"),
        ("endpoints", {"openai": "http://localhost:32102"}, "example-instance"),
        ("endpoints", {"openai": "http://localhost:invalid"}, "invalid endpoints"),
        ("id", "second", "duplicate model id"),
    ],
)
def test_model_validation_prevents_unusable_route_declarations(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    field: str,
    value: object,
    message: str,
) -> None:
    doc = _fixture_registry()
    container = doc["models"][0]
    if "." in field:
        parent, field = field.split(".", 1)
        container = container[parent]
    if value is _OMIT:
        del container[field]
    else:
        container[field] = value

    if field == "params" and isinstance(value["max_tokens"], str):
        assert _validate(tmp_path, doc).model_groups == {
            "standard": ["first", "second"]
        }
        return

    with pytest.raises(SystemExit) as exc:
        _validate(tmp_path, doc)

    assert exc.value.code == 1
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("capabilities", "message"),
    [
        ({"prompt_caching": True, "automatic_prefix_caching": True}, "both true"),
        ({"automatic_prefix_caching": True}, "BARE null"),
        (
            {
                "automatic_prefix_caching": True,
                "cache_min_tokens_source": "unmeasured",
                "cache_min_tokens": 20,
            },
            "is non-null",
        ),
        (
            {"automatic_prefix_caching": True, "cache_min_tokens_source": "measured"},
            "must carry the value",
        ),
    ],
)
def test_model_cache_metadata_cannot_misprice_cache_usage(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    capabilities: dict[str, object],
    message: str,
) -> None:
    doc = _fixture_registry()
    doc["models"][0]["capabilities"].update(capabilities)

    with pytest.raises(SystemExit):
        _validate(tmp_path, doc)

    assert message in capsys.readouterr().err


def test_model_cli_exports_schema_without_deployment_inputs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    v.main(["--json-schema"])
    schema = json.loads(capsys.readouterr().out)
    assert {"models", "model_groups"} <= schema["properties"].keys()


def test_model_cli_rejects_implicit_deployment_inputs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        v.main([])
    assert exc.value.code == 2
    assert "--registry is required" in capsys.readouterr().err


def _native(**changes: object) -> dict[str, object]:
    return {
        "id": "native-one",
        "name": "Native fixture",
        "provider": "openai",
        "model": "fixture-model",
        "status": "active",
        "execution_transport": "native",
        "native": {
            "schema_version": 1,
            "adapter_id": "fixture-adapter",
            "processors": ["openai"],
            "execution_class": "content",
            "billing": "subscription",
            "qualification_ref": "fixture-proof",
            "deployment_ref": "fixture-deployment",
            "served_models": ["fixture-model"],
        },
        **changes,
    }


def _agent(**changes: object) -> dict[str, object]:
    return {
        "id": "agent-one",
        "name": "Agent fixture",
        "kind": "agent",
        "family": "openai",
        "provider": "openai",
        "status": "active",
        "billing": "subscription",
        "credential_type": "chatgpt_subscription_login",
        "runs_via": {"argv": ["agent", "exec", "-"], "prompt": "stdin"},
        **changes,
    }


def test_native_and_agent_namespaces_do_not_supply_api_redundancy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = _fixture_registry()
    doc["native_registry"] = {
        "schema_version": 1,
        "models": [_native()],
        "model_groups": {"native": ["native-one"]},
    }
    doc["agent_registry"] = {
        "schema_version": 1,
        "agents": [_agent()],
        "agent_groups": {"agents": ["agent-one"]},
        "plans": {"subscription": "native"},
    }

    validated = _validate(tmp_path, doc)

    assert validated.model_groups["native"] == ["native-one"]
    assert "agent-one" not in [row.id for row in validated.models]
    assert "1 active candidate(s)" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("native_registry", None, "must be a mapping when present"),
        ("agent_registry", None, "must be a mapping when present"),
        ("native_registry.schema_version", True, "must be integer 1"),
        ("native_registry.models.0.native.schema_version", True, "must be integer 1"),
        ("native_registry.models.0.native.processors", [], "invalid native metadata"),
        ("native_registry.models.0.id", "first", "namespace identities overlap"),
        ("native_registry.models.0.status", "deprecated", "contains deprecated model"),
        (
            "native_registry.model_groups",
            {"native": ["first"]},
            "requires unique members",
        ),
        (
            "native_registry.model_groups",
            {" ": ["native-one"]},
            "bounded nonblank identity",
        ),
        (
            "native_registry.model_groups",
            {"api-only": ["native-one"]},
            "API capability class",
        ),
        ("model_groups", {"standard": ["first", "native-one"]}, "mixes API and native"),
        ("agent_registry.agents.0.status", "pending", "has no active member"),
        ("agent_registry.agents.0.id", "native-one", "names also used"),
        ("agent_registry.agents.0.id", "bad id", "should match pattern"),
        ("agent_registry.plans", {"plan": "unknown"}, "names unknown target"),
    ],
)
def test_native_and_agent_validation_rejects_false_namespace_claims(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    field: str,
    value: object,
    message: str,
) -> None:
    doc = _fixture_registry()
    doc["native_registry"] = {
        "schema_version": 1,
        "models": [_native()],
        "model_groups": {"native": ["native-one"]},
    }
    doc["agent_registry"] = {
        "schema_version": 1,
        "agents": [_agent()],
        "agent_groups": {"agents": ["agent-one"]},
    }
    target = doc
    *keys, key = field.split(".")
    for name in keys:
        target = target[int(name)] if isinstance(target, list) else target[name]
    target[key] = value
    if field == "agent_registry.agents.0.id" and value == "native-one":
        doc["agent_registry"]["agent_groups"]["agents"] = [value]

    with pytest.raises(SystemExit):
        _validate(tmp_path, doc, inputs=_inputs(api_only_groups=["api-only"]))
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("settings", "message", "fails"),
    [
        ({"model_groups": {"standard": []}}, "is empty", True),
        ({"model_groups": {"standard": ["unknown"]}}, "references unknown model", True),
        ({"model_groups": {"standard": ["first"]}}, "spans only 1 provider", True),
        ({"models.0.status": "deprecated"}, "contains deprecated model", True),
        ({"models.0.status": "unavailable"}, "parked on unavailable", False),
        (
            {
                "models.0.reachable_from": ["laptop"],
                "models.1.reachable_from": ["laptop"],
            },
            "no directly-reachable entry",
            False,
        ),
        ({"models.1.reachable_from": ["laptop"]}, "spans only one provider", True),
        (
            {"models.1.group": "standard", "models.1.group_role": "primary"},
            "two disagreeing primaries",
            True,
        ),
        ({"models.1.chaos_probe": True}, "mixes chaos_probe entries", True),
    ],
)
def test_model_groups_report_unusable_fallbacks(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    settings: dict[str, object],
    message: str,
    fails: bool,
) -> None:
    doc = _fixture_registry()
    for field, replacement in settings.items():
        if field == "model_groups":
            doc[field] = replacement
        else:
            _, index, key = field.split(".")
            doc["models"][int(index)][key] = replacement
    callsites = tmp_path / "callsites.yaml"
    callsites.write_text("callsites: []\n")
    if fails:
        with pytest.raises(SystemExit):
            _validate(tmp_path, doc, callsites=callsites)
    else:
        _validate(tmp_path, doc, callsites=callsites)
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("expiry", [None, "2001-01-01", "2099-01-01"])
def test_only_current_disjointness_exceptions_waive_exact_collisions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], expiry: str | None
) -> None:
    doc = _fixture_registry()
    first, second = doc["models"]
    doc["models"].extend(
        [{**first, "id": "third"}, {**second, "id": "fourth", "model": "fixture-other"}]
    )
    doc["model_groups"] = {"review": ["first", "second"], "draft": ["third", "fourth"]}
    if expiry:
        doc["group_disjointness_exemptions"] = [
            {
                "provider": first["provider"],
                "model": first["model"],
                "ruled_by": "fixture",
                "reason": "Synthetic exception",
                "groups": ["review", "draft"],
                "ruled": "2000-01-01",
                "expires": expiry,
            }
        ]
    if expiry == "2099-01-01":
        _validate(tmp_path, doc)
        return

    with pytest.raises(SystemExit):
        _validate(tmp_path, doc)

    report = capsys.readouterr().err
    assert "resolve to the same (provider, model) pair" in report
    assert ("EXPIRED" in report) == bool(expiry)


def test_disjointness_names_come_from_consumer_policy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = _fixture_registry()
    doc["model_groups"]["standard"].append("unknown")
    doc["model_groups"]["alternative"] = ["first", "second", "missing"]
    with pytest.raises(SystemExit):
        _validate(
            tmp_path, doc, inputs=_inputs(disjoint_groups=["standard", "alternative"])
        )
    assert "appear in both 'standard' and 'alternative'" in capsys.readouterr().err


def test_model_alias_collision_across_different_providers_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = _fixture_registry()
    first, second = doc["models"]
    doc["models"].extend(
        [
            {**second, "id": "third", "model": "namespace/FIXTURE-FIRST"},
            {**first, "id": "fourth", "model": "fixture-other"},
        ]
    )
    doc["model_groups"] = {"review": ["first", "second"], "draft": ["third", "fourth"]}

    _validate(tmp_path, doc)

    assert "same upstream model name" in capsys.readouterr().err


def test_api_projection_preserves_trailing_namespace_prefix_bytes() -> None:
    source = b"# comment\nmodels: []\nnative_registry: {}\nagent_registry: {}\n"
    assert (
        v._project_api_registry(source, yaml.safe_load(source))
        == b"# comment\nmodels: []\n"
    )
    flow = b"{agent_registry: {}, models: [], native_registry: {}}\n"
    assert yaml.safe_load(v._project_api_registry(flow, yaml.safe_load(flow))) == {
        "models": []
    }
    assert v._project_api_registry(b"models: []\n", {"models": []}) == b"models: []\n"
    nontrailing = b"native_registry: {}\nmodels: []\nagent_registry: {}\n"
    quoted = b'models: []\n"native_registry": {}\n'
    assert yaml.safe_load(
        v._project_api_registry(nontrailing, yaml.safe_load(nontrailing))
    ) == {"models": []}
    assert yaml.safe_load(v._project_api_registry(quoted, yaml.safe_load(quoted))) == {
        "models": []
    }


def test_model_validator_cli_validates_before_publishing_api_projection(
    tmp_path: Path,
) -> None:
    output = tmp_path / "projection.yaml"
    source = _FIXTURE / "LLM_MODEL_REGISTRY.yaml"
    v.main(
        [
            "--registry",
            str(source),
            "--inputs",
            str(_FIXTURE / "inputs.yaml"),
            "--ports",
            str(_FIXTURE / "ports.yaml"),
            "--callsites",
            str(_FIXTURE / "LLM_CALLSITE_REGISTRY.yaml"),
            "--api-output",
            str(output),
        ]
    )
    assert output.read_bytes() == source.read_bytes()


def test_model_registry_rejects_duplicate_yaml_keys(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "registry.yaml"
    path.write_text("model_groups: {}\nmodel_groups: {}\n")
    with pytest.raises(SystemExit):
        v.validate(path, inputs=_inputs(), callsites=path, ports=path)
    assert "duplicate registry mapping key" in capsys.readouterr().err


def _proxy_row(model: dict[str, object], host: str) -> dict[str, object]:
    return {
        **model,
        "route": "egress_proxy",
        "upstream_host": host,
        "api_base": "http://localhost:32100",
        "endpoints": {"openai": "http://localhost:32100"},
    }


@pytest.mark.parametrize(
    ("hosts", "message"),
    [
        (["api.example.com", "optional.example.com"], "no viable fallback"),
        (["optional.example.com", "optional.example.com"], "ZERO servable entries"),
        (["missing.example.com", "api.example.com"], "member of a model group"),
    ],
)
def test_route_availability_checks_refuse_unservable_proxy_fallbacks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], hosts: list[str], message: str
) -> None:
    doc = _fixture_registry()
    doc["models"] = [_proxy_row(row, host) for row, host in zip(doc["models"], hosts)]
    doc["models"].append(
        _proxy_row({**doc["models"][0], "id": "ungrouped"}, "unused.example.com")
    )
    for row in doc["models"]:
        row["capabilities"]["tool_choice"] = False
    callsites = tmp_path / "callsites.yaml"
    callsites.write_text(
        "callsites: [{model_group: standard, requires_forced_tool_call: true}, {status: retired}]\n"
    )

    with pytest.raises(SystemExit):
        _validate(tmp_path, doc, callsites=callsites)

    report = capsys.readouterr().err
    assert message in report
    assert "ungrouped is status: active" in report
    assert "ZERO servable entries declaring capabilities.tool_choice" in report


def test_first_conditional_proxy_can_fall_back_to_an_unconditional_route(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = _fixture_registry()
    doc["models"][0] = _proxy_row(doc["models"][0], "optional.example.com")
    doc["models"][1]["capabilities"]["streaming"] = False
    with pytest.raises(SystemExit):
        _validate(tmp_path, doc)
    report = capsys.readouterr().err
    assert "DEPTH 1" in report
    assert "no viable fallback" not in report


def test_missing_capability_fails_when_another_group_can_serve_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = _fixture_registry()
    first, second = doc["models"]
    doc["models"].extend([{**first, "id": "third"}, {**second, "id": "fourth"}])
    doc["models"][0] = {
        **first,
        "capabilities": {**first["capabilities"], "streaming": False},
    }
    doc["models"][1] = {
        **second,
        "capabilities": {**second["capabilities"], "streaming": False},
    }
    doc["model_groups"]["alternative"] = ["third", "fourth"]

    with pytest.raises(SystemExit):
        _validate(tmp_path, doc)

    assert "resolves to NOTHING" in capsys.readouterr().err


def test_single_provider_capability_chain_warns_even_when_group_is_diverse(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = _fixture_registry()
    first, second = doc["models"]
    doc["models"].append({**first, "id": "third"})
    second["capabilities"]["streaming"] = False
    doc["model_groups"]["standard"].append("third")

    _validate(tmp_path, doc)

    assert "ONE provider" in capsys.readouterr().err


def test_new_routable_capability_cannot_skip_consumer_requirement_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delitem(v._CAPABILITY_FLAGS, "batches")
    monkeypatch.setattr(v, "EXEC_CONTEXTS", (*v.EXEC_CONTEXTS, "vpc-zone"))

    with pytest.raises(SystemExit):
        _validate(tmp_path, _fixture_registry())

    report = capsys.readouterr().err
    assert "no call-site flag for routable capability ['batches']" in report
    assert "'vpc-zone' names a network attachment" in report


def test_model_checks_published_cache_minimum_and_derived_credential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = _fixture_registry()
    doc["models"][0].update(
        provider="fixture-provider", api_key_env="FIXTURE_WRONG_KEY"
    )
    doc["models"][1]["capabilities"].update(
        automatic_prefix_caching=True,
        cache_min_tokens_source="measured",
        cache_min_tokens=10,
    )
    monkeypatch.setattr(
        v, "cache_minimum", lambda model: 20 if model == "fixture-first" else None
    )

    with pytest.raises(SystemExit):
        _validate(tmp_path, doc)

    report = capsys.readouterr().err
    assert "disagrees with krepis.cache_minimums=20" in report
    assert "disagrees with krepis.model_registry.api_key_env()" in report

    doc["models"][0]["capabilities"]["cache_min_tokens"] = 20
    doc["models"][0]["api_key_env"] = v.model_registry.api_key_env(
        {"route": "direct", "provider": "fixture-provider"}
    )
    _validate(tmp_path, doc)


def test_port_registry_rejects_an_active_service_without_its_port(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "ports.yaml"
    path.write_text("services: [{status: active}]")
    with pytest.raises(SystemExit):
        _validate(tmp_path, _fixture_registry(), ports=path)
    assert "an active service requires a port" in capsys.readouterr().err


def test_native_metadata_requires_registry_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "jsonschema.exceptions", None)
    doc = _fixture_registry()
    doc["native_registry"] = {
        "schema_version": 1,
        "models": [_native()],
        "model_groups": {"native": ["native-one"]},
    }
    with pytest.raises(SystemExit):
        _validate(tmp_path, doc)
    assert "native validation requires krepis[registry]" in capsys.readouterr().err


def test_model_cli_fails_for_missing_input_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        v.main(
            [
                "--registry",
                str(_FIXTURE / "LLM_MODEL_REGISTRY.yaml"),
                "--ports",
                str(_FIXTURE / "ports.yaml"),
                "--callsites",
                str(_FIXTURE / "LLM_CALLSITE_REGISTRY.yaml"),
                "--inputs",
                str(tmp_path / "absent.yaml"),
            ]
        )
    assert exc.value.code == 1
    assert "absent.yaml" in capsys.readouterr().err


def test_thinking_config_is_validated_by_the_runtime_parser(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = _fixture_registry()
    block = {
        "wire": "openai",
        "default": "medium",
        "levels": ["medium"],
        "params": {"medium": {"effort": "medium"}},
        "source": "https://example.com/docs",
    }
    doc["models"][0]["thinking"] = block
    _validate(tmp_path, doc)
    block["levels"] = ["medium", "medium"]
    with pytest.raises(SystemExit):
        _validate(tmp_path, doc)
    assert "reserved or repeated" in capsys.readouterr().err
