"""Exercise the packaged router tooling."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from krepis.model_registry import entry_transport

from krepis import generate_litellm_proxy_config as g

REGISTRY_PATH = Path(__file__).parent / "fixtures" / "registry.yaml"


def _model(**over):
    e = {
        "id": "alpha",
        "name": "Alpha",
        "provider": "deepseek",
        "route": "egress_proxy",
        "api_base": "http://127.0.0.1:19990",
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


def _case_fallbacks_are_dual_keyed_on_group_and_qualified_primary(tmp_path):
    """config-I6727 / krepis-PR118 shape: the chain must engage whether the"""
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


def _case_no_active_entry_requires_a_credential_the_shim_does_not_resolve():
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


def _case_deprecated_models_are_not_reachable(tmp_path):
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


def _case_deprecated_model_inside_a_group_is_dropped_from_the_chain(tmp_path):
    """Runtime backstop for a registry that predates the validator."""
    models = [
        _model(id="alpha"),
        _model(id="beta", provider="xai", model="beta-1"),
        _model(id="museum", provider="gemini", model="gone-1", status="deprecated"),
    ]
    cfg = g.generate(_write(tmp_path, models, {"low": ["alpha", "beta", "museum"]}))
    assert "low-museum" not in _chain(cfg, "low")
    assert "museum" not in _names(cfg)


def _case_deprecated_primary_does_not_become_the_group_alias(tmp_path):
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


def _case_unavailable_models_are_not_reachable(tmp_path):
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


def _case_unavailable_member_is_dropped_from_the_chain(tmp_path):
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


def _case_unavailable_primary_does_not_become_the_group_alias(tmp_path):
    """The I6371 failure shape: an unfunded primary lying to every consumer."""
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


def _case_live_registry_emits_no_unavailable_models():
    """The four members marked unavailable on 2026-08-09 stay unreachable"""
    cfg = g.generate(REGISTRY_PATH)
    doc = yaml.safe_load(REGISTRY_PATH.read_text())
    unavailable = {m["id"] for m in doc["models"] if m.get("status") == "unavailable"}
    assert unavailable, "expected at least the 2026-08-09 unavailable set"
    names = _names(cfg)
    for mid in unavailable:
        assert mid not in names
        for group in ("low", "med", "high", "ultra"):
            assert f"{group}-{mid}" not in _chain(cfg, group)


def _case_egress_proxy_entry_carries_api_base_and_upstream_header(tmp_path):
    models = [_model(id="alpha"), _model(id="beta", provider="xai", model="beta-1")]
    cfg = g.generate(_write(tmp_path, models, {"low": ["alpha", "beta"]}))
    alpha = [m for m in cfg["model_list"] if m["model_name"] == "alpha"][0]
    p = alpha["litellm_params"]
    assert p["api_base"] == "http://127.0.0.1:19990"
    assert p["extra_headers"]["X-Upstream-Host"] == "provider.example.invalid"


def _case_group_alias_and_fallback_chain_follow_registry_order(tmp_path):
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


def _case_unknown_group_member_is_skipped_not_fatal(tmp_path):
    models = [_model(id="alpha"), _model(id="beta", provider="xai", model="beta-1")]
    cfg = g.generate(_write(tmp_path, models, {"low": ["alpha", "beta", "ghost"]}))
    assert "ghost" not in _names(cfg)


def _case_live_registry_generates_a_config_with_no_deprecated_models():
    doc = yaml.safe_load(REGISTRY_PATH.read_text())
    deprecated = {m["id"] for m in doc["models"] if m.get("status") == "deprecated"}
    cfg = g.generate(REGISTRY_PATH)
    assert deprecated, "fixture guard: the live registry should have some"
    assert not (deprecated & _names(cfg)), (
        f"deprecated models reachable in generated config: {deprecated & _names(cfg)}"
    )


def _case_live_registry_generates_all_four_groups():
    cfg = g.generate(REGISTRY_PATH)
    aliases = cfg["router_settings"]["model_group_alias"]
    assert {"low", "med", "high", "ultra"} <= set(aliases)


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


def _case_no_tpm_is_emitted_unless_the_registry_declares_one(tmp_path):
    cfg = g.generate(_write(tmp_path, [_model(id="alpha")], {"low": ["alpha"]}))
    for m in cfg["model_list"]:
        assert "tpm" not in m["litellm_params"], (
            f"{m['model_name']} carries an undeclared tpm — provider defaults "
            "are invented limits that silently cap usable context"
        )


def _case_a_declared_tpm_below_the_floor_is_raised_to_it(tmp_path):
    models = [_model(id="alpha", tpm=25_000)]
    cfg = g.generate(_write(tmp_path, models, {"low": ["alpha"]}))
    for m in cfg["model_list"]:
        assert m["litellm_params"]["tpm"] == g._MIN_ADMISSIBLE_TPM


def _case_a_declared_tpm_above_the_floor_is_honoured(tmp_path):
    models = [_model(id="alpha", tpm=5_000_000)]
    cfg = g.generate(_write(tmp_path, models, {"low": ["alpha"]}))
    for m in cfg["model_list"]:
        assert m["litellm_params"]["tpm"] == 5_000_000


def _case_no_emitted_deployment_carries_an_unroutable_tpm():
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


def _case_rpm_is_still_emitted_from_provider_defaults(tmp_path):
    """rpm models a real published limit and stays defaulted — only tpm,"""
    models = [
        _model(id="alpha", provider="deepseek"),
        _model(id="beta", provider="moonshot", model="beta-1"),
    ]
    rpm_path = tmp_path / "rpm.json"
    rpm_path.write_text(json.dumps({"deepseek": 125}))
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("LITELLM_PROVIDER_RPM_PATH", str(rpm_path))
        cfg = g.generate(_write(tmp_path, models, {"low": ["alpha", "beta"]}))
    by_name = {m["model_name"]: m["litellm_params"] for m in cfg["model_list"]}
    assert by_name["alpha"]["rpm"] == 125
    assert by_name["beta"]["rpm"] == 50


def _case_anthropic_messages_is_pinned_to_chat_completions():
    """Without this flag litellm bridges Anthropic /v1/messages to the OpenAI"""
    cfg = g.generate(REGISTRY_PATH)
    assert (
        cfg["litellm_settings"]["use_chat_completions_url_for_anthropic_messages"]
        is True
    )


_SOURCE = Path(g.__file__).parent
_CONFIG_PRODUCERS = (
    "generate_litellm_proxy_config.py",
    "sync_opencode_provider.py",
    "reconcile_litellm_config.py",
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
        f"krepis.model_registry — model-router-policy R6/R6a: {offenders}"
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
    """Same registry in, same config out (R7)."""
    first = g.generate(REGISTRY_PATH)
    second = g.generate(REGISTRY_PATH)
    for cfg in (first, second):
        cfg["general_settings"].pop("x_registry_provenance", None)
    assert first == second


def test_provenance_stamps_the_generator_as_well_as_the_registry():
    """R8: the derived config is a function of the registry AND this code."""
    prov = g.generate(REGISTRY_PATH)["general_settings"]["x_registry_provenance"]
    assert prov["registry_sha256"]
    assert prov["generator_sha256"]


def _case_database_url_is_a_reference_not_a_baked_value(tmp_path):
    """Same discipline as master_key: `os.environ/DATABASE_URL`, resolved by"""
    reg = _write(tmp_path, [_model()], {})
    cfg = g.generate(reg)
    assert cfg["general_settings"]["database_url"] == "os.environ/DATABASE_URL"


def _case_database_url_sits_alongside_master_key_in_general_settings(tmp_path):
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


def _case_group_primary_key_keeps_the_group_chain_not_a_capability_chain(tmp_path):
    cfg = _ultra_shaped(tmp_path)
    assert _chain(cfg, "ultra") == ["beta"]
    assert _chain(cfg, "ultra-alpha") == ["beta"], (
        "the group's primary deployment name carried an EMPTY chain because a "
        "capability whose only capable member is that primary overwrote it — "
        "alpha-engine-config-I10399, measured as a hard 429 on the Director's "
        "weekly plan call"
    )


def _case_capability_scoped_names_are_derived_from_the_declared_capabilities(tmp_path):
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
    """Cross-implementation contract, self-arming."""
    import krepis
    from krepis import router as krouter

    if not hasattr(krouter, "capability_group_name"):
        pytest.skip(
            f"installed krepis {krepis.__version__} predates "
            "krepis.router.capability_group_name (alpha-engine-config-I10399); "
            "this check arms itself as soon as the pin is bumped"
        )
    for group in ("low", "ultra"):
        for caps in g.capability_subsets():
            assert g.capability_group_name(
                group, caps
            ) == krouter.capability_group_name(group, caps)


def _case_no_fallback_key_is_declared_twice():
    """A key declared twice is a chain that depends on iteration order."""
    cfg = g.generate(REGISTRY_PATH)
    seen: dict[str, int] = {}
    for fb in cfg["router_settings"]["fallbacks"]:
        for key in fb:
            seen[key] = seen.get(key, 0) + 1
    assert not [k for k, n in seen.items() if n > 1], seen


def _case_every_addressable_name_exists_and_keeps_its_redundancy():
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


def _case_no_group_alias_or_chain_can_reach_an_excluded_row():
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
    """The ruling stated directly, at the derivation layer. A by-name call is"""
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


def _case_direct_entry_emits_its_declared_api_base(tmp_path):
    reg = _write(
        tmp_path,
        [_model(route="direct", api_base="http://127.0.0.1:19993", upstream_host=None)],
        {},
    )
    cfg = g.generate(reg)
    params = next(
        m["litellm_params"] for m in cfg["model_list"] if m["model_name"] == "alpha"
    )
    assert params["api_base"] == "http://127.0.0.1:19993"


def test_a_direct_entry(tmp_path, folded_case) -> None:
    cases = (
        (
            "never_carries_an_upstream_header",
            "http://127.0.0.1:19993",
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


def _case_the_live_chaos_probe_group_dials_the_local_always_503_listener():
    cfg = g.generate(REGISTRY_PATH)
    chaos = [m for m in cfg["model_list"] if "chaos" in m["model_name"]]
    assert chaos, "the chaos_probe seam emitted no deployments at all"
    for m in chaos:
        assert m["litellm_params"].get("api_base") == "http://127.0.0.1:19993", m[
            "model_name"
        ]
        assert "extra_headers" not in m["litellm_params"], m["model_name"]


def _case_a_row_with_a_price_card_emits_per_token_prices(tmp_path):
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


def _case_a_row_with_no_price_card_emits_no_pricing_keys(tmp_path):
    reg = _write(tmp_path, [_model()], {})
    cfg = g.generate(reg)
    params = next(
        m["litellm_params"] for m in cfg["model_list"] if m["model_name"] == "alpha"
    )
    assert "input_cost_per_token" not in params
    assert "output_cost_per_token" not in params
    assert "cache_read_input_token_cost" not in params


def _case_an_explicit_zero_card_emits_an_explicit_zero_price(tmp_path):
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


def _case_a_partial_card_emits_only_the_declared_fields(tmp_path):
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


NEON_KEYSTORE_SUSPEND_TIMEOUT_SECONDS = 300
MIN_BUDGET_RESCHEDULER_SECONDS = 3600


def _case_budget_rescheduler_interval_is_declared(tmp_path):
    """Absent, litellm falls back to PROXY_BUDGET_RESCHEDULER_MIN_TIME=597"""
    reg = _write(tmp_path, [_model()], {})
    gs = g.generate(reg)["general_settings"]
    assert "proxy_budget_rescheduler_min_time" in gs
    assert "proxy_budget_rescheduler_max_time" in gs


def _case_router_batches_spend_without_disabling_spend_metrics(tmp_path):
    settings = g.generate(_write(tmp_path, [_model()], {"fast": ["alpha"]}))
    assert settings["general_settings"]["proxy_batch_write_at"] == 1800
    assert not settings["general_settings"].get("disable_spend_logs", False)
    assert not settings["general_settings"].get("disable_spend_updates", False)


def _case_budget_rescheduler_interval_clears_the_neon_suspend_timeout(tmp_path):
    """Strictly greater. At parity the poller wakes the endpoint at the instant"""
    reg = _write(tmp_path, [_model()], {})
    gs = g.generate(reg)["general_settings"]
    assert (
        gs["proxy_budget_rescheduler_min_time"] > NEON_KEYSTORE_SUSPEND_TIMEOUT_SECONDS
    )


def _case_budget_rescheduler_interval_holds_the_widened_floor(tmp_path):
    """Guards the regression of someone restoring litellm's stock 597/605"""
    reg = _write(tmp_path, [_model()], {})
    gs = g.generate(reg)["general_settings"]
    assert gs["proxy_budget_rescheduler_min_time"] >= MIN_BUDGET_RESCHEDULER_SECONDS


def _case_budget_rescheduler_max_is_not_below_min(tmp_path):
    """litellm computes its interval as min + rand(0, min(30, max - min)); a"""
    reg = _write(tmp_path, [_model()], {})
    gs = g.generate(reg)["general_settings"]
    assert (
        gs["proxy_budget_rescheduler_max_time"]
        >= gs["proxy_budget_rescheduler_min_time"]
    )


def _case_store_model_in_db_stays_off(tmp_path):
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


def _case_native_rows_do_not_change_api_deployments_or_fallbacks(tmp_path):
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


def test_fallbacks_are_dual_keyed_on_group_and_qualified_primary(
    folded_case, tmp_path_factory
) -> None:
    cases = (
        (
            "test_fallbacks_are_dual_keyed_on_group_and_qualified_primary",
            lambda: _case_fallbacks_are_dual_keyed_on_group_and_qualified_primary(
                tmp_path
            ),
        ),
        (
            "test_no_active_entry_requires_a_credential_the_shim_does_not_resolve",
            lambda: _case_no_active_entry_requires_a_credential_the_shim_does_not_resolve(),
        ),
        (
            "test_deprecated_models_are_not_reachable",
            lambda: _case_deprecated_models_are_not_reachable(tmp_path),
        ),
        (
            "test_deprecated_model_inside_a_group_is_dropped_from_the_chain",
            lambda: _case_deprecated_model_inside_a_group_is_dropped_from_the_chain(
                tmp_path
            ),
        ),
        (
            "test_deprecated_primary_does_not_become_the_group_alias",
            lambda: _case_deprecated_primary_does_not_become_the_group_alias(tmp_path),
        ),
        (
            "test_unavailable_models_are_not_reachable",
            lambda: _case_unavailable_models_are_not_reachable(tmp_path),
        ),
        (
            "test_unavailable_member_is_dropped_from_the_chain",
            lambda: _case_unavailable_member_is_dropped_from_the_chain(tmp_path),
        ),
        (
            "test_unavailable_primary_does_not_become_the_group_alias",
            lambda: _case_unavailable_primary_does_not_become_the_group_alias(tmp_path),
        ),
        (
            "test_live_registry_emits_no_unavailable_models",
            lambda: _case_live_registry_emits_no_unavailable_models(),
        ),
        (
            "test_egress_proxy_entry_carries_api_base_and_upstream_header",
            lambda: _case_egress_proxy_entry_carries_api_base_and_upstream_header(
                tmp_path
            ),
        ),
        (
            "test_group_alias_and_fallback_chain_follow_registry_order",
            lambda: _case_group_alias_and_fallback_chain_follow_registry_order(
                tmp_path
            ),
        ),
        (
            "test_unknown_group_member_is_skipped_not_fatal",
            lambda: _case_unknown_group_member_is_skipped_not_fatal(tmp_path),
        ),
        (
            "test_live_registry_generates_a_config_with_no_deprecated_models",
            lambda: _case_live_registry_generates_a_config_with_no_deprecated_models(),
        ),
        (
            "test_live_registry_generates_all_four_groups",
            lambda: _case_live_registry_generates_all_four_groups(),
        ),
        (
            "test_no_tpm_is_emitted_unless_the_registry_declares_one",
            lambda: _case_no_tpm_is_emitted_unless_the_registry_declares_one(tmp_path),
        ),
        (
            "test_a_declared_tpm_below_the_floor_is_raised_to_it",
            lambda: _case_a_declared_tpm_below_the_floor_is_raised_to_it(tmp_path),
        ),
        (
            "test_a_declared_tpm_above_the_floor_is_honoured",
            lambda: _case_a_declared_tpm_above_the_floor_is_honoured(tmp_path),
        ),
        (
            "test_no_emitted_deployment_carries_an_unroutable_tpm",
            lambda: _case_no_emitted_deployment_carries_an_unroutable_tpm(),
        ),
        (
            "test_rpm_is_still_emitted_from_provider_defaults",
            lambda: _case_rpm_is_still_emitted_from_provider_defaults(tmp_path),
        ),
        (
            "test_anthropic_messages_is_pinned_to_chat_completions",
            lambda: _case_anthropic_messages_is_pinned_to_chat_completions(),
        ),
        (
            "test_database_url_is_a_reference_not_a_baked_value",
            lambda: _case_database_url_is_a_reference_not_a_baked_value(tmp_path),
        ),
        (
            "test_database_url_sits_alongside_master_key_in_general_settings",
            lambda: _case_database_url_sits_alongside_master_key_in_general_settings(
                tmp_path
            ),
        ),
        (
            "test_group_primary_key_keeps_the_group_chain_not_a_capability_chain",
            lambda: _case_group_primary_key_keeps_the_group_chain_not_a_capability_chain(
                tmp_path
            ),
        ),
        (
            "test_capability_scoped_names_are_derived_from_the_declared_capabilities",
            lambda: _case_capability_scoped_names_are_derived_from_the_declared_capabilities(
                tmp_path
            ),
        ),
        (
            "test_no_fallback_key_is_declared_twice",
            lambda: _case_no_fallback_key_is_declared_twice(),
        ),
        (
            "test_every_addressable_name_exists_and_keeps_its_redundancy",
            lambda: _case_every_addressable_name_exists_and_keeps_its_redundancy(),
        ),
        (
            "test_no_group_alias_or_chain_can_reach_an_excluded_row",
            lambda: _case_no_group_alias_or_chain_can_reach_an_excluded_row(),
        ),
        (
            "test_direct_entry_emits_its_declared_api_base",
            lambda: _case_direct_entry_emits_its_declared_api_base(tmp_path),
        ),
        (
            "test_the_live_chaos_probe_group_dials_the_local_always_503_listener",
            lambda: _case_the_live_chaos_probe_group_dials_the_local_always_503_listener(),
        ),
        (
            "test_a_row_with_a_price_card_emits_per_token_prices",
            lambda: _case_a_row_with_a_price_card_emits_per_token_prices(tmp_path),
        ),
        (
            "test_a_row_with_no_price_card_emits_no_pricing_keys",
            lambda: _case_a_row_with_no_price_card_emits_no_pricing_keys(tmp_path),
        ),
        (
            "test_an_explicit_zero_card_emits_an_explicit_zero_price",
            lambda: _case_an_explicit_zero_card_emits_an_explicit_zero_price(tmp_path),
        ),
        (
            "test_a_partial_card_emits_only_the_declared_fields",
            lambda: _case_a_partial_card_emits_only_the_declared_fields(tmp_path),
        ),
        (
            "test_router_batches_spend_without_disabling_spend_metrics",
            lambda: _case_router_batches_spend_without_disabling_spend_metrics(
                tmp_path
            ),
        ),
        (
            "test_budget_rescheduler_interval_is_declared",
            lambda: _case_budget_rescheduler_interval_is_declared(tmp_path),
        ),
        (
            "test_budget_rescheduler_interval_clears_the_neon_suspend_timeout",
            lambda: _case_budget_rescheduler_interval_clears_the_neon_suspend_timeout(
                tmp_path
            ),
        ),
        (
            "test_budget_rescheduler_interval_holds_the_widened_floor",
            lambda: _case_budget_rescheduler_interval_holds_the_widened_floor(tmp_path),
        ),
        (
            "test_budget_rescheduler_max_is_not_below_min",
            lambda: _case_budget_rescheduler_max_is_not_below_min(tmp_path),
        ),
        (
            "test_store_model_in_db_stays_off",
            lambda: _case_store_model_in_db_stays_off(tmp_path),
        ),
        (
            "test_native_rows_do_not_change_api_deployments_or_fallbacks",
            lambda: _case_native_rows_do_not_change_api_deployments_or_fallbacks(
                tmp_path
            ),
        ),
    )
    for label, run_case in cases:
        with folded_case(case=label):
            tmp_path = tmp_path_factory.mktemp("scenario")
            run_case()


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
