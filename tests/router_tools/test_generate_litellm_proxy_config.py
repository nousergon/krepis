"""Exercise the packaged router tooling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import get_args

import pytest
import yaml
from krepis.model_registry import LongPrompt, entry_transport

from krepis import generate_litellm_proxy_config as g

REGISTRY_PATH = Path(__file__).parent / "fixtures" / "registry.yaml"


def _model(**over):
    e = {
        "id": "alpha",
        "name": "Alpha",
        "provider": "deepseek",
        "route": "egress_proxy",
        "api_base": "http://egress.example.invalid",
        "upstream_host": "provider.example.invalid",
        "model": "alpha-1",
        "status": "active",
        "params": {"max_tokens": 8192},
    }
    e.update(over)
    return e


def _write(tmp_path, models, groups) -> Path:
    p = tmp_path / "reg.yaml"
    p.write_text(
        yaml.safe_dump(
            {"schema_version": 1, "models": models, "model_groups": groups},
            sort_keys=False,
        )
    )
    return p


def _names(cfg) -> set[str]:
    return {m["model_name"] for m in cfg["model_list"]}


def _chain(cfg, group) -> list[str]:
    for fb in cfg["router_settings"]["fallbacks"]:
        if group in fb:
            return fb[group]
    return []


def test_fallbacks_are_dual_keyed_on_group_and_qualified_primary(tmp_path):
    """Both the alias and its qualified primary must engage the fallback chain."""
    models = [_model(id="alpha"), _model(id="beta", provider="xai", model="beta-1")]
    cfg = g.generate(_write(tmp_path, models, {"low": ["alpha", "beta"]}))
    assert _chain(cfg, "low") == ["beta"]
    assert _chain(cfg, "low-alpha") == ["beta"]


def _case_route_openrouter_wins_over_provider_for_wire_format():
    e = {
        "provider": "anthropic",
        "route": "openrouter",
        "model": "anthropic/claude-opus-5",
    }
    assert g._litellm_model(e) == "openrouter/anthropic/claude-opus-5"


def test_route_openrouter_wins_over_provider_for_credential():
    e = {
        "provider": "anthropic",
        "route": "openrouter",
        "model": "anthropic/claude-opus-5",
    }
    assert g._api_key_env(e) == "os.environ/OPENROUTER_API_KEY"


def _case_direct_anthropic_still_uses_the_anthropic_wire_and_key():
    e = {"provider": "anthropic", "route": "direct", "model": "claude-opus-5"}
    assert g._litellm_model(e) == "anthropic/claude-opus-5"
    assert g._api_key_env(e) == "os.environ/ANTHROPIC_API_KEY"


def _case_egress_proxy_route_uses_openai_wire_and_placeholder():
    e = {"provider": "deepseek", "route": "egress_proxy", "model": "deepseek-v4-flash"}
    assert g._litellm_model(e) == "openai/deepseek-v4-flash"
    assert g._api_key_env(e) == "os.environ/EGRESS_PROXY_PLACEHOLDER"


def test_no_active_entry_requires_a_credential_the_shim_does_not_resolve():
    cfg = g.generate(REGISTRY_PATH)
    unresolved_by_shim = {
        "os.environ/ANTHROPIC_API_KEY",
        "os.environ/OPENROUTER_API_KEY",
    }
    offenders = [
        (m["model_name"], m["litellm_params"].get("api_key"))
        for m in cfg["model_list"]
        if m["litellm_params"].get("api_key") in unresolved_by_shim
    ]
    assert not offenders, (
        f"{offenders} require a credential the shim does not resolve "
        "(fixture egress proxy routes)"
    )


def test_deprecated_models_are_not_reachable(tmp_path):
    models = [
        _model(id="alpha"),
        _model(id="beta", provider="xai", model="beta-1"),
        _model(id="museum", provider="gemini", model="gone-1", status="deprecated"),
    ]
    cfg = g.generate(_write(tmp_path, models, {"low": ["alpha", "beta"]}))
    names = _names(cfg)
    assert "museum" not in names, "a deprecated model must not be callable by name"
    assert {"alpha", "beta", "low-alpha"} <= names
    assert cfg["router_settings"]["model_group_alias"]["low"] == "low-alpha"


def test_deprecated_model_inside_a_group_is_dropped_from_the_chain(tmp_path):
    """Runtime backstop for a registry that predates the validator."""
    models = [
        _model(id="alpha"),
        _model(id="beta", provider="xai", model="beta-1"),
        _model(id="museum", provider="gemini", model="gone-1", status="deprecated"),
    ]
    cfg = g.generate(_write(tmp_path, models, {"low": ["alpha", "beta", "museum"]}))
    assert "low-museum" not in _chain(cfg, "low")
    assert "museum" not in _names(cfg)


def test_deprecated_primary_does_not_become_the_group_alias(tmp_path):
    """A deprecated model first in a chain must not become the group's"""
    models = [
        _model(id="museum", provider="gemini", model="gone-1", status="deprecated"),
        _model(id="alpha"),
        _model(id="beta", provider="xai", model="beta-1"),
    ]
    cfg = g.generate(_write(tmp_path, models, {"low": ["museum", "alpha", "beta"]}))
    alias = cfg["router_settings"]["model_group_alias"].get("low")
    assert alias == "low-alpha", "group alias must target the first LIVE entry"
    low = [m for m in cfg["model_list"] if m["model_name"] == alias]
    assert low, "the alias target deployment must exist"
    assert "gone-1" not in low[0]["litellm_params"]["model"]


def test_unavailable_models_are_not_reachable(tmp_path):
    """An unfunded/unservable member must not be emitted as reachable depth."""
    models = [
        _model(id="alpha"),
        _model(id="beta", provider="xai", model="beta-1"),
        _model(
            id="broke",
            provider="openrouter",
            route="openrouter",
            model="broke-1",
            status="unavailable",
        ),
    ]
    cfg = g.generate(_write(tmp_path, models, {"low": ["alpha", "beta"]}))
    assert "broke" not in _names(cfg)


def test_unavailable_member_is_dropped_from_the_chain(tmp_path):
    models = [
        _model(id="alpha"),
        _model(id="beta", provider="xai", model="beta-1"),
        _model(
            id="broke",
            provider="openrouter",
            route="openrouter",
            model="broke-1",
            status="unavailable",
        ),
    ]
    cfg = g.generate(_write(tmp_path, models, {"low": ["alpha", "beta", "broke"]}))
    assert "low-broke" not in _chain(cfg, "low")
    assert "broke" not in _names(cfg)


def test_unavailable_primary_does_not_become_the_group_alias(tmp_path):
    """An unavailable primary cannot be exposed through a group alias."""
    models = [
        _model(
            id="broke",
            provider="openrouter",
            route="openrouter",
            model="broke-1",
            status="unavailable",
        ),
        _model(id="alpha"),
    ]
    cfg = g.generate(_write(tmp_path, models, {"low": ["broke", "alpha"]}))
    assert cfg["router_settings"]["model_group_alias"].get("low") == "low-alpha"


def test_live_registry_emits_no_unavailable_models():
    """Members marked unavailable stay unreachable"""
    cfg = g.generate(REGISTRY_PATH)
    doc = yaml.safe_load(REGISTRY_PATH.read_text())
    unavailable = {m["id"] for m in doc["models"] if m.get("status") == "unavailable"}
    assert unavailable, "expected at least the 2026-08-09 unavailable set"
    names = _names(cfg)
    for mid in unavailable:
        assert mid not in names
        for group in ("low", "med", "high", "ultra"):
            assert f"{group}-{mid}" not in _chain(cfg, group)


def test_egress_proxy_entry_carries_api_base_and_upstream_header(tmp_path):
    models = [_model(id="alpha"), _model(id="beta", provider="xai", model="beta-1")]
    cfg = g.generate(_write(tmp_path, models, {"low": ["alpha", "beta"]}))
    alpha = [m for m in cfg["model_list"] if m["model_name"] == "alpha"][0]
    p = alpha["litellm_params"]
    assert p["api_base"] == "http://egress.example.invalid"
    assert p["extra_headers"]["X-Upstream-Host"] == "provider.example.invalid"


def test_group_alias_and_fallback_chain_follow_registry_order(tmp_path):
    models = [
        _model(id="alpha"),
        _model(id="beta", provider="xai", model="beta-1"),
        _model(
            id="gamma",
            provider="openrouter",
            route="openrouter",
            model="vendor/gamma-1",
        ),
    ]
    cfg = g.generate(_write(tmp_path, models, {"med": ["alpha", "beta", "gamma"]}))
    assert _chain(cfg, "med") == ["beta", "gamma"]


def test_unknown_group_member_is_skipped_not_fatal(tmp_path):
    models = [_model(id="alpha"), _model(id="beta", provider="xai", model="beta-1")]
    cfg = g.generate(_write(tmp_path, models, {"low": ["alpha", "beta", "ghost"]}))
    assert "ghost" not in _names(cfg)


def test_live_registry_generates_a_config_with_no_deprecated_models():
    doc = yaml.safe_load(REGISTRY_PATH.read_text())
    deprecated = {m["id"] for m in doc["models"] if m.get("status") == "deprecated"}
    cfg = g.generate(REGISTRY_PATH)
    assert deprecated, "fixture guard: the live registry should have some"
    assert not (deprecated & _names(cfg)), (
        f"deprecated models reachable in generated config: {deprecated & _names(cfg)}"
    )


_CASES_LIVE_GROUP_ALIASES_HAVE_A_RESOLVABLE_PRIMARY = ["low", "med", "high", "ultra"]


def test_live_group_aliases_have_a_resolvable_primary(folded_case):
    for case_index, group in enumerate(
        _CASES_LIVE_GROUP_ALIASES_HAVE_A_RESOLVABLE_PRIMARY, start=1
    ):
        with folded_case(row=case_index):
            cfg = g.generate(REGISTRY_PATH)
            alias = cfg["router_settings"]["model_group_alias"].get(group)
            assert alias, f"group alias {group} missing"
            assert alias.startswith(f"{group}-"), "alias target must be qualified"
            entry = [m for m in cfg["model_list"] if m["model_name"] == alias]
            assert entry, f"alias target {alias} missing from model_list"
            assert entry[0]["litellm_params"].get("model")


def test_no_tpm_is_emitted_unless_the_registry_declares_one(tmp_path):
    cfg = g.generate(_write(tmp_path, [_model(id="alpha")], {"low": ["alpha"]}))
    for m in cfg["model_list"]:
        assert "tpm" not in m["litellm_params"], (
            f"{m['model_name']} carries an undeclared tpm — provider defaults "
            "are invented limits that silently cap usable context"
        )


def test_a_declared_tpm_below_the_floor_is_raised_to_it(tmp_path):
    models = [_model(id="alpha", tpm=25_000)]
    cfg = g.generate(_write(tmp_path, models, {"low": ["alpha"]}))
    for m in cfg["model_list"]:
        assert m["litellm_params"]["tpm"] == g._MIN_ADMISSIBLE_TPM


def test_a_declared_tpm_above_the_floor_is_honoured(tmp_path):
    models = [_model(id="alpha", tpm=5_000_000)]
    cfg = g.generate(_write(tmp_path, models, {"low": ["alpha"]}))
    for m in cfg["model_list"]:
        assert m["litellm_params"]["tpm"] == 5_000_000


def test_no_emitted_deployment_carries_an_unroutable_tpm():
    """The live-registry guard. This is the test that must stay red if anyone"""
    cfg = g.generate(REGISTRY_PATH)
    offenders = {
        m["model_name"]: m["litellm_params"]["tpm"]
        for m in cfg["model_list"]
        if m["litellm_params"].get("tpm") is not None
        and m["litellm_params"]["tpm"] < g._MIN_ADMISSIBLE_TPM
    }
    assert not offenders, (
        f"deployments unroutable for any prompt above their tpm: {offenders}"
    )


def test_rpm_is_still_emitted_from_provider_defaults(tmp_path, monkeypatch):
    """rpm models a real published limit and stays defaulted — only tpm,"""
    models = [
        _model(id="alpha", provider="deepseek"),
        _model(id="beta", provider="moonshot", model="beta-1"),
    ]
    rpm_path = tmp_path / "rpm.json"
    rpm_path.write_text(json.dumps({"deepseek": 125}))
    with monkeypatch.context() as patch:
        patch.setenv("LITELLM_PROVIDER_RPM_PATH", str(rpm_path))
        settings = tmp_path / "settings.json"
        settings.write_text(json.dumps({"default_rpm": 71}))
        patch.setenv("LITELLM_PROXY_SETTINGS_PATH", str(settings))
        cfg = g.generate(_write(tmp_path, models, {"low": ["alpha", "beta"]}))
    by_name = {m["model_name"]: m["litellm_params"] for m in cfg["model_list"]}
    assert by_name["alpha"]["rpm"] == 125
    assert by_name["beta"]["rpm"] == 71


def test_anthropic_messages_is_pinned_to_chat_completions():
    """Without this flag litellm bridges Anthropic /v1/messages to the OpenAI"""
    cfg = g.generate(REGISTRY_PATH)
    assert (
        cfg["litellm_settings"]["use_chat_completions_url_for_anthropic_messages"]
        is True
    )


_SOURCE = Path(g.__file__).parent
_CONFIG_PRODUCERS = (
    "generate_litellm_proxy_config.py",
)


def test_no_config_producer_parses_the_registry_itself():
    """A second parse is a second derivation, however thin it looks."""
    offenders = []
    for rel in _CONFIG_PRODUCERS:
        path = _SOURCE / rel
        source = path.read_text()
        if "safe_load" in source and "LLM_MODEL_REGISTRY" in source:
            offenders.append(rel)
        elif "safe_load" in source and "registry" in source.lower():
            offenders.append(rel)
    assert not offenders, (
        f"these files parse the registry themselves instead of importing "
        f"krepis.model_registry: {offenders}"
    )


def test_the_generator_imports_the_shared_derivation():
    """The positive half: absence of a parse could also mean absence of a producer."""
    source = (_SOURCE / "generate_litellm_proxy_config.py").read_text()
    assert "from krepis import model_registry" in source


def test_the_excluded_status_set_is_not_redefined_locally():
    """One definition of which statuses are dead, in krepis."""
    from krepis import model_registry as mr

    assert g._EXCLUDED_STATUSES is mr.EXCLUDED_STATUSES


def test_deriving_twice_from_one_registry_gives_the_same_config():
    """Same registry in, same config out."""
    first = g.generate(REGISTRY_PATH)
    second = g.generate(REGISTRY_PATH)
    for cfg in (first, second):
        cfg["general_settings"].pop("x_registry_provenance", None)
    assert first == second


def test_provenance_stamps_the_generator_as_well_as_the_registry():
    """The derived config is a function of the registry AND this code."""
    prov = g.generate(REGISTRY_PATH)["general_settings"]["x_registry_provenance"]
    assert prov["registry_sha256"]
    assert prov["generator_sha256"]


def test_database_url_is_a_reference_not_a_baked_value(tmp_path):
    """Same discipline as master_key: `os.environ/DATABASE_URL`, resolved by"""
    reg = _write(tmp_path, [_model()], {})
    cfg = g.generate(reg)
    assert cfg["general_settings"]["database_url"] == "os.environ/DATABASE_URL"


def test_database_url_sits_alongside_master_key_in_general_settings(tmp_path):
    """Both credentials the router resolves from its own process environment"""
    reg = _write(tmp_path, [_model()], {})
    cfg = g.generate(reg)
    gs = cfg["general_settings"]
    assert gs["master_key"] == "os.environ/LITELLM_MASTER_KEY"
    assert gs["database_url"] == "os.environ/DATABASE_URL"


def _ultra_shaped(tmp_path):
    models = [
        _model(id="alpha", capabilities={"tool_choice": True, "streaming": True}),
        _model(
            id="beta",
            provider="xai",
            model="beta-1",
            capabilities={"tool_choice": False, "streaming": True},
        ),
    ]
    return g.generate(_write(tmp_path, models, {"ultra": ["alpha", "beta"]}))


def test_group_primary_key_keeps_the_group_chain_not_a_capability_chain(tmp_path):
    cfg = _ultra_shaped(tmp_path)
    assert _chain(cfg, "ultra") == ["beta"]
    assert _chain(cfg, "ultra-alpha") == ["beta"], (
        "A single-member capability group must preserve the primary deployment's "
        "fallback chain."
    )


def test_capability_scoped_names_are_derived_from_the_declared_capabilities(tmp_path):
    cfg = _ultra_shaped(tmp_path)
    names = _names(cfg)
    assert "ultra-cap-streaming" in names
    assert "ultra-cap-tool_choice" in names
    assert "ultra-cap-streaming-tool_choice" in names
    assert _chain(cfg, "ultra-cap-streaming") == ["beta"]
    assert _chain(cfg, "ultra-cap-tool_choice") == []


def test_capability_group_name_is_the_sorted_capability_set():
    assert g.capability_group_name("ultra", ("streaming",)) == "ultra-cap-streaming"
    assert (
        g.capability_group_name("ultra", ("tool_choice", "streaming"))
        == "ultra-cap-streaming-tool_choice"
    )


def test_capability_group_name_matches_the_krepis_resolver():
    """Check the resolver and generator use the same wire names."""
    from krepis import router as krouter

    for group in ("low", "ultra"):
        for caps in g.capability_subsets():
            assert g.capability_group_name(
                group, caps
            ) == krouter.capability_group_name(group, caps)


def test_no_fallback_key_is_declared_twice():
    """A key declared twice is a chain that depends on iteration order."""
    cfg = g.generate(REGISTRY_PATH)
    seen: dict[str, int] = {}
    for fb in cfg["router_settings"]["fallbacks"]:
        for key in fb:
            seen[key] = seen.get(key, 0) + 1
    assert not [k for k, n in seen.items() if n > 1], seen


def test_every_addressable_name_exists_and_keeps_its_redundancy():
    """The registry->config->resolver boundary, against the LIVE registry."""
    from krepis import model_registry as mr

    registry = mr.load_registry(REGISTRY_PATH)
    names = _names(g.generate(REGISTRY_PATH))
    cfg = g.generate(REGISTRY_PATH)
    for group in registry.groups:
        live = registry.live_group_ids(group)
        if not live:
            continue
        assert group in cfg["router_settings"]["model_group_alias"]
        if len(live) > 1:
            assert _chain(cfg, group), (
                f"group {group} has {len(live)} live members and no chain"
            )
        by_cap = {
            cap: registry.live_group_ids(group, requires=(cap,))
            for cap in mr.ROUTABLE_CAPABILITIES
        }
        for caps in g.capability_subsets():
            capable = [m for m in live if all(m in by_cap[c] for c in caps)]
            if not capable:
                continue
            name = g.capability_group_name(group, caps)
            assert name in names, f"{name} is addressable but not emitted"
            if len(capable) > 1:
                assert _chain(cfg, name) == capable[1:], (
                    f"{name} must carry every remaining capable member"
                )


def _excluded_ids(registry_doc) -> set[str]:
    return {
        m["id"]
        for m in registry_doc.get("models") or []
        if isinstance(m, dict)
        and str(m.get("excluded_from_group_reason") or "").strip()
    }


def test_no_group_alias_or_chain_can_reach_an_excluded_row():
    doc = yaml.safe_load(REGISTRY_PATH.read_text())
    excluded = _excluded_ids(doc)
    assert excluded, "the guard would pass vacuously — no row declares an exclusion"
    cfg = g.generate(REGISTRY_PATH)
    aliases = cfg["router_settings"]["model_group_alias"]
    for group, qualified in aliases.items():
        primary = qualified[len(group) + 1 :]
        assert primary not in excluded, (
            f"group {group!r} resolves its PRIMARY to {primary!r}, which the "
            f"registry excludes from group membership"
        )
    for fb in cfg["router_settings"]["fallbacks"]:
        for key, chain in fb.items():
            for member in chain:
                bare = (
                    member.split("-", 1)[1]
                    if member.startswith(tuple(f"{gp}-" for gp in aliases))
                    else member
                )
                assert bare not in excluded and member not in excluded, (
                    f"chain {key!r} degrades onto {member!r}, which the "
                    f"registry excludes from group membership"
                )


def test_no_anthropic_entry_is_reachable_through_a_group(transport_contract_registry):
    """Anthropic API entries must stay out of the generic fallback groups."""
    doc = yaml.safe_load(transport_contract_registry.read_text())
    models = {m["id"]: m for m in doc["models"] if isinstance(m, dict)}
    reachable: set[str] = set()
    for members in (doc.get("model_groups") or {}).values():
        reachable.update(members or [])
    offenders = sorted(
        mid
        for mid in reachable
        if entry_transport(models.get(mid, {})) == "api"
        and (
            models.get(mid, {}).get("provider") == "anthropic"
            or str(models.get(mid, {}).get("model", "")).startswith("anthropic/")
        )
    )
    assert not offenders, f"model_groups reaches excluded Anthropic entries {offenders}"


def test_direct_entry_emits_its_declared_api_base(tmp_path):
    reg = _write(
        tmp_path,
        [
            _model(
                route="direct",
                api_base="http://unavailable.example.invalid",
                upstream_host=None,
            )
        ],
        {},
    )
    cfg = g.generate(reg)
    params = next(
        m["litellm_params"] for m in cfg["model_list"] if m["model_name"] == "alpha"
    )
    assert params["api_base"] == "http://unavailable.example.invalid"


def test_a_direct_entry(tmp_path, folded_case) -> None:
    cases = (
        (
            "never_carries_an_upstream_header",
            "http://unavailable.example.invalid",
            "provider.example.invalid",
            "extra_headers",
        ),
        ("with_no_api_base_emits_none", None, None, "api_base"),
    )
    case_root = tmp_path
    for row, (case, api_base, upstream_host, expected) in enumerate(cases, start=1):
        with folded_case(case=case):
            tmp_path = case_root / str(row)
            tmp_path.mkdir()
            reg = _write(
                tmp_path,
                [
                    _model(
                        route="direct", api_base=api_base, upstream_host=upstream_host
                    )
                ],
                {},
            )
            cfg = g.generate(reg)
            params = next(
                m["litellm_params"]
                for m in cfg["model_list"]
                if m["model_name"] == "alpha"
            )
            assert expected not in params


def test_probe_group_preserves_its_declared_endpoint():
    cfg = g.generate(REGISTRY_PATH)
    chaos = [m for m in cfg["model_list"] if "chaos" in m["model_name"]]
    assert chaos, "the chaos_probe seam emitted no deployments at all"
    for m in chaos:
        assert (
            m["litellm_params"].get("api_base") == "http://unavailable.example.invalid"
        ), m["model_name"]
        assert "extra_headers" not in m["litellm_params"], m["model_name"]


def test_a_row_with_a_price_card_emits_per_token_prices(tmp_path):
    reg = _write(
        tmp_path,
        [
            _model(
                cost_per_1m_input=1.25,
                cost_per_1m_output=2.50,
                cost_per_1m_cache_read=0.25,
            )
        ],
        {},
    )
    cfg = g.generate(reg)
    params = next(
        m["litellm_params"] for m in cfg["model_list"] if m["model_name"] == "alpha"
    )
    assert params["input_cost_per_token"] == pytest.approx(1.25 / 1_000_000)
    assert params["output_cost_per_token"] == pytest.approx(2.50 / 1_000_000)
    assert params["cache_read_input_token_cost"] == pytest.approx(0.25 / 1_000_000)


def test_a_row_with_no_price_card_emits_no_pricing_keys(tmp_path):
    reg = _write(tmp_path, [_model()], {})
    cfg = g.generate(reg)
    params = next(
        m["litellm_params"] for m in cfg["model_list"] if m["model_name"] == "alpha"
    )
    assert "input_cost_per_token" not in params
    assert "output_cost_per_token" not in params
    assert "cache_read_input_token_cost" not in params


def test_an_explicit_zero_card_emits_an_explicit_zero_price(tmp_path):
    reg = _write(
        tmp_path,
        [_model(cost_per_1m_input=0, cost_per_1m_output=0, cost_per_1m_cache_read=0)],
        {},
    )
    cfg = g.generate(reg)
    params = next(
        m["litellm_params"] for m in cfg["model_list"] if m["model_name"] == "alpha"
    )
    assert params["input_cost_per_token"] == 0.0
    assert params["output_cost_per_token"] == 0.0
    assert params["cache_read_input_token_cost"] == 0.0


def test_a_partial_card_emits_only_the_declared_fields(tmp_path):
    reg = _write(
        tmp_path,
        [_model(cost_per_1m_input=1.5, cost_per_1m_output=2.5)],
        {},
    )
    cfg = g.generate(reg)
    params = next(
        m["litellm_params"] for m in cfg["model_list"] if m["model_name"] == "alpha"
    )
    assert params["input_cost_per_token"] == pytest.approx(1.5 / 1_000_000)
    assert params["output_cost_per_token"] == pytest.approx(2.5 / 1_000_000)
    assert "cache_read_input_token_cost" not in params


def test_a_long_prompt_and_a_cache_write_are_not_priced_at_the_standard_rate(tmp_path):
    long_prompt = {"above_tokens": 272_000, "cost_per_1m_input": 4, "cost_per_1m_output": 15,
                   "cost_per_1m_cache_write": 5}
    row = _model(cost_per_1m_input=2, cost_per_1m_output=10, cost_per_1m_cache_write=2.5, long_prompt=long_prompt)
    cfg = g.generate(_write(tmp_path, [row], {}))
    params = next(m["litellm_params"] for m in cfg["model_list"] if m["model_name"] == "alpha")
    assert {k: round(v * 1_000_000, 9) for k, v in params.items() if "_cost" in k} == {
        "input_cost_per_token": 2, "input_cost_per_token_above_272k_tokens": 4,
        "output_cost_per_token": 10, "output_cost_per_token_above_272k_tokens": 15,
        "cache_creation_input_token_cost": 2.5, "cache_creation_input_token_cost_above_272k_tokens": 5}


@pytest.mark.parametrize("above", get_args(LongPrompt.model_fields["above_tokens"].annotation))
def test_litellm_charges_the_long_price_from_every_length_that_a_row_can_state(tmp_path, above):
    """litellm reads the length from the name of a setting, and ignores a length it does not know."""
    import litellm

    rates = {"cost_per_1m_input": 2, "cost_per_1m_output": 10, "cost_per_1m_cache_read": 1, "cost_per_1m_cache_write": 3}
    row = _model(**rates, long_prompt={"above_tokens": above, **{name: 5 * rate for name, rate in rates.items()}})
    [deployment] = g.generate(_write(tmp_path, [row], {}))["model_list"]
    [served] = litellm.Router([deployment]).get_model_list()

    def cost(prompt):
        usage = litellm.Usage(prompt_tokens=prompt, completion_tokens=1_000,
                              prompt_tokens_details={"cached_tokens": 20_000, "cache_creation_tokens": 10_000})
        return litellm.completion_cost(litellm.ModelResponse(usage=usage), model=served["litellm_params"]["model"],
                                       custom_pricing=True, router_model_id=served["model_info"]["id"])

    def dollars(prompt):
        return ((prompt - 30_000) * 2 + 1_000 * 10 + 20_000 * 1 + 10_000 * 3) / 1_000_000

    assert cost(above) == pytest.approx(dollars(above))
    assert cost(above + 50_000) == pytest.approx(5 * dollars(above + 50_000))


def test_no_live_model_list_entry_lacks_a_price_when_its_registry_row_has_one():
    from krepis import generate_litellm_proxy_config as gen
    from krepis import model_registry as mr

    registry = mr.load_registry(REGISTRY_PATH)
    live_models = registry.live_models
    cfg = gen.generate(REGISTRY_PATH)

    model_string_to_entry = {
        mr.litellm_model(entry): entry for entry in live_models.values()
    }
    checked = 0
    for m in cfg["model_list"]:
        entry = model_string_to_entry.get(m["litellm_params"].get("model"))
        if entry is None:
            continue
        params = m["litellm_params"]
        if entry.get("cost_per_1m_input") is not None:
            assert "input_cost_per_token" in params, m["model_name"]
            checked += 1
        if entry.get("cost_per_1m_output") is not None:
            assert "output_cost_per_token" in params, m["model_name"]
        if entry.get("cost_per_1m_cache_read") is not None:
            assert "cache_read_input_token_cost" in params, m["model_name"]
    assert checked > 0, (
        "no priced row found in the committed registry — test is vacuous"
    )


@pytest.fixture
def proxy_settings(tmp_path, monkeypatch):
    db_idle_seconds = 17
    settings = {
        "proxy_budget_rescheduler_min_time": db_idle_seconds + 8,
        "proxy_budget_rescheduler_max_time": db_idle_seconds + 15,
        "proxy_batch_write_at": 41,
        "deployment_timeout": 43,
        "request_timeout": 47,
        "cooldown_time": 53,
    }
    path = tmp_path / "proxy-settings.json"
    path.write_text(json.dumps(settings))
    monkeypatch.setenv("LITELLM_PROXY_SETTINGS_PATH", str(path))
    return settings


def test_router_batches_spend_without_disabling_spend_metrics(tmp_path, proxy_settings):
    cfg = g.generate(_write(tmp_path, [_model()], {"fast": ["alpha"]}))
    settings = cfg["general_settings"]
    assert settings["proxy_batch_write_at"] == proxy_settings["proxy_batch_write_at"]
    assert not settings.get("disable_spend_logs", False)
    assert not settings.get("disable_spend_updates", False)


def test_budget_rescheduler_interval_preserves_caller_settings(
    tmp_path, proxy_settings
):
    cfg = g.generate(_write(tmp_path, [_model()], {}))
    settings = cfg["general_settings"]
    low = "proxy_budget_rescheduler_min_time"
    high = "proxy_budget_rescheduler_max_time"
    assert settings[low] == proxy_settings[low]
    assert settings[high] == proxy_settings[high]
    assert settings[high] >= settings[low]


def test_router_uses_caller_timeouts_and_cooldown(tmp_path, proxy_settings):
    cfg = g.generate(_write(tmp_path, [_model()], {}))
    assert cfg["router_settings"]["cooldown_time"] == proxy_settings["cooldown_time"]
    assert (
        cfg["litellm_settings"]["request_timeout"] == proxy_settings["request_timeout"]
    )
    assert (
        cfg["model_list"][0]["litellm_params"]["timeout"]
        == proxy_settings["deployment_timeout"]
    )


def test_router_keeps_a_refused_key_from_cooling_the_deployment(tmp_path):
    cfg = g.generate(_write(tmp_path, [_model()], {}))
    settings = cfg["router_settings"]
    assert settings["allowed_fails_policy"]["AuthenticationErrorAllowedFails"] >= 1_000
    assert settings["allowed_fails_policy"]["NotFoundErrorAllowedFails"] == 0
    assert settings["allowed_fails"] == 0


def _router_outcomes(monkeypatch, cfg, status, calls=3, good_deployment=None):
    import asyncio
    import litellm

    by_id: dict[str, dict] = {}
    tried: list[str] = []
    router = None

    async def fake(*args, **kwargs):
        model = kwargs["model"]
        tried.append(model)
        metadata = kwargs.get("metadata") or {}
        model_info = kwargs.get("model_info") or metadata.get("model_info") or {}
        deployment = by_id[model_info["id"]]
        if good_deployment is not None and deployment["model_name"] == good_deployment:
            return {
                "id": "ok",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
            }
        if status == 401:
            exc = litellm.AuthenticationError(
                message="bad key", llm_provider="openai", model=model
            )
        elif status == 429:
            exc = litellm.RateLimitError(
                message="rate limit", llm_provider="openai", model=model
            )
        else:
            exc = litellm.InternalServerError(
                message="server error", llm_provider="openai", model=model
            )
        params = {
            **deployment["litellm_params"],
            "model_info": deployment["model_info"],
            "metadata": metadata,
        }
        router.deployment_callback_on_failure(
            kwargs={
                "exception": exc,
                "litellm_params": params,
                "model": model,
                "metadata": metadata,
            },
            completion_response=None,
            start_time=None,
            end_time=None,
        )
        raise exc

    monkeypatch.setattr(litellm, "acompletion", fake)

    async def drive():
        nonlocal router, by_id
        router = litellm.Router(model_list=cfg["model_list"], **cfg["router_settings"])
        by_id = {m["model_info"]["id"]: m for m in router.model_list}
        results = []
        for _ in range(calls):
            try:
                await router.acompletion(
                    model="low", messages=[{"role": "user", "content": "x"}]
                )
                results.append("ok")
            except Exception as exc:
                results.append(exc)
        return results

    return asyncio.run(drive()), tried


def _two_model_group(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "x")
    monkeypatch.setenv("XAI_API_KEY", "x")
    monkeypatch.setenv("EGRESS_PROXY_PLACEHOLDER", "x")
    models = [_model(), _model(id="beta", provider="xai", model="beta-1")]
    return g.generate(_write(tmp_path, models, {"low": ["alpha", "beta"]}))


def test_the_real_router_answers_every_call_with_the_refused_key_error(
    tmp_path, monkeypatch
):
    import litellm

    cfg = _two_model_group(tmp_path, monkeypatch)
    outcomes, _ = _router_outcomes(monkeypatch, cfg, 401, calls=3)
    assert all(isinstance(outcome, litellm.AuthenticationError) for outcome in outcomes)
    assert [outcome.status_code for outcome in outcomes] == [401, 401, 401]


def test_the_real_router_still_goes_on_to_the_next_model_after_a_refused_key(
    tmp_path, monkeypatch
):
    cfg = _two_model_group(tmp_path, monkeypatch)
    outcomes, tried = _router_outcomes(
        monkeypatch, cfg, 401, calls=2, good_deployment="beta"
    )
    assert outcomes == ["ok", "ok"]
    assert len(tried) == 4 and tried[0] != tried[1]
    assert tried[0] == tried[2] and tried[1] == tried[3]


def test_the_real_router_still_sets_aside_a_rate_limited_model(tmp_path, monkeypatch):
    import litellm

    cfg = _two_model_group(tmp_path, monkeypatch)
    outcomes, _ = _router_outcomes(monkeypatch, cfg, 429, calls=3)
    assert isinstance(outcomes[0], litellm.RateLimitError)
    assert all(
        isinstance(outcome, litellm.RouterRateLimitError)
        and "No deployments available" in str(outcome)
        for outcome in outcomes[1:]
    )


def test_the_real_router_still_sets_aside_a_server_error(tmp_path, monkeypatch):
    import litellm

    cfg = _two_model_group(tmp_path, monkeypatch)
    outcomes, _ = _router_outcomes(monkeypatch, cfg, 500, calls=2)
    assert isinstance(outcomes[0], litellm.InternalServerError)
    assert isinstance(outcomes[1], litellm.RouterRateLimitError)
    assert "No deployments available" in str(outcomes[1])


@pytest.mark.parametrize(
    ("settings", "error"),
    [
        ({"proxy_budget_rescheduler_min_time": 19}, "set together"),
        (
            {
                "proxy_budget_rescheduler_min_time": 19,
                "proxy_budget_rescheduler_max_time": 17,
            },
            "at least",
        ),
        ({"proxy_batch_write_at": True}, "positive integer"),
        ({"unknown_key": 19}, "supported key"),
    ],
    ids=["unpaired", "inverted", "non-integer", "unknown-key"],
)
def test_rejects_invalid_proxy_settings(tmp_path, monkeypatch, settings, error):
    path = tmp_path / "proxy-settings.json"
    path.write_text(json.dumps(settings))
    monkeypatch.setenv("LITELLM_PROXY_SETTINGS_PATH", str(path))
    with pytest.raises(ValueError, match=error):
        g.generate(_write(tmp_path, [_model()], {}))


def test_store_model_in_db_stays_off(tmp_path):
    """Not cosmetic, and not unrelated to the two settings above: with"""
    reg = _write(tmp_path, [_model()], {})
    assert g.generate(reg)["litellm_settings"]["store_model_in_db"] is False


_CASES_NATIVE_ENTRIES_NEVER_ENTER_API_PICKER = ["active", "unavailable", "deprecated"]


def test_native_entries_never_enter_api_picker(tmp_path, folded_case):
    def check_row(tmp_path, status):
        native = {"id": "native", "execution_transport": "native", "status": status}
        path = _write(
            tmp_path,
            [_model(), native],
            {"low": ["alpha", "native"], "native_only": ["native"]},
        )
        picker = g.generate_opencode_models(path)
        assert set(picker) == {"low", "alpha"}

    for case_index, status in enumerate(
        _CASES_NATIVE_ENTRIES_NEVER_ENTER_API_PICKER, start=1
    ):
        with folded_case(row=case_index):
            row_path = tmp_path / str(case_index)
            row_path.mkdir()
            check_row(row_path, status)


def test_native_rows_do_not_change_api_deployments_or_fallbacks(tmp_path):
    models = [_model(), _model(id="beta", provider="openrouter", route="openrouter")]
    before = g.generate(_write(tmp_path, models, {"low": ["alpha", "beta"]}))
    native = {"id": "native", "execution_transport": "native", "status": "active"}
    after = g.generate(
        _write(
            tmp_path,
            models + [native],
            {"low": ["native", "alpha", "beta"], "native_only": ["native"]},
        )
    )
    assert after["model_list"] == before["model_list"]
    assert after["router_settings"] == before["router_settings"]


_CASES_UNKNOWN_EXECUTION_TRANSPORT_FAILS_CLOSED = [
    g.generate,
    g.generate_opencode_models,
]


def test_unknown_execution_transport_fails_closed(tmp_path, folded_case):
    def check_row(tmp_path, generate):
        with pytest.raises(ValueError, match="transport"):
            generate(
                _write(
                    tmp_path, [_model(execution_transport="typo")], {"low": ["alpha"]}
                )
            )

    for case_index, generate in enumerate(
        _CASES_UNKNOWN_EXECUTION_TRANSPORT_FAILS_CLOSED, start=1
    ):
        with folded_case(row=case_index):
            row_path = tmp_path / str(case_index)
            row_path.mkdir()
            check_row(row_path, generate)


def test_route_openrouter_wins_over_provider_for_wire_format(folded_case) -> None:
    cases = (
        _case_route_openrouter_wins_over_provider_for_wire_format,
        _case_direct_anthropic_still_uses_the_anthropic_wire_and_key,
        _case_egress_proxy_route_uses_openai_wire_and_placeholder,
    )
    for run_case in cases:
        label = "test_" + run_case.__name__.removeprefix("_case_")
        with folded_case(case=label):
            run_case()


def test_a_short_database_outage_does_not_stop_every_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = _write(tmp_path, [_model()], {"low": ["alpha"]})
    settings_path = tmp_path / "proxy-settings.json"
    settings_path.write_text(json.dumps({}), encoding="utf-8")
    monkeypatch.setenv("LITELLM_PROXY_SETTINGS_PATH", str(settings_path))
    assert "user_api_key_cache_ttl" not in g.generate(registry)["general_settings"]

    settings_path.write_text(json.dumps({"user_api_key_cache_ttl": 3600}), encoding="utf-8")
    assert g.generate(registry)["general_settings"]["user_api_key_cache_ttl"] == 3600

    for bad in (0, -1, True, "3600"):
        settings_path.write_text(json.dumps({"user_api_key_cache_ttl": bad}), encoding="utf-8")
        with pytest.raises(ValueError, match="user_api_key_cache_ttl"):
            g.generate(registry)


@pytest.mark.parametrize("provider, capabilities, marked", [
    ("anthropic", {"prompt_caching": True}, True),
    ("anthropic", {}, False),
    ("deepseek", {"prompt_caching": True}, False),
])
def test_repeated_claude_input_is_not_paid_at_full_price(tmp_path, provider, capabilities, marked):
    cfg = g.generate(_write(tmp_path, [_model(provider=provider, capabilities=capabilities)], {"low": ["alpha"]}))
    points = [m["litellm_params"].get("cache_control_injection_points") for m in cfg["model_list"]]
    assert len(points) == 2
    expected = [{"location": "message", "index": -1}, {"location": "message", "role": "system"}] if marked else None
    assert points == [expected, expected]
