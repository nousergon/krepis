"""Agent CLI rows resolve by id or group, apart from every API derivation."""

import copy
import json
import sys

import pytest
import yaml

from krepis import model_registry as mr
from krepis import router

AGENT_A = {
    "id": "agent-a",
    "name": "Agent A",
    "kind": "agent",
    "family": "family-a",
    "provider": "vendor-a",
    "status": "active",
    "billing": "subscription",
    "credential_type": "vendor_a_subscription_login",
    "invocation": {"argv": ["agent-a", "exec", "-"], "prompt": "stdin"},
}

BASE = {
    "models": [
        {"id": "api-one", "model": "api-fixture", "route": "direct",
         "provider": "fixture", "status": "active", "reachable_from": ["laptop"]},
    ],
    "model_groups": {"low": ["api-one"]},
    "agent_registry": {
        "schema_version": 1,
        "agent_groups": {"agents": ["agent-off", "agent-a", "agent-b"]},
        "agents": [
            AGENT_A,
            {**AGENT_A, "id": "agent-b", "name": "Agent B", "family": "family-b",
             "provider": "vendor-b", "credential_type": "vendor_b_subscription_login",
             "invocation": {"argv": ["agent-b", "-p"], "prompt": "stdin"}},
            {**AGENT_A, "id": "agent-off", "status": "unavailable"},
        ],
    },
}


def _write(tmp_path, monkeypatch, doc):
    path = tmp_path / "LLM_MODEL_REGISTRY.yaml"
    path.write_text(yaml.safe_dump(doc))
    monkeypatch.setenv("LLM_MODEL_REGISTRY_PATH", str(path))
    return path


def test_agent_id_resolves_to_invocation_and_credential_type(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch, BASE)
    got = router.resolve_agent_structured("agent-a")
    assert got == {
        "kind": "agent", "registry_id": "agent-a", "group": None, "name": "Agent A",
        "family": "family-a", "provider": "vendor-a", "billing": "subscription",
        "credential_type": "vendor_a_subscription_login",
        "argv": ["agent-a", "exec", "-"], "prompt": "stdin",
    }


def test_agent_group_skips_inactive_members_in_declared_order(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch, BASE)
    got = router.resolve_agent_structured("agents")
    assert (got["registry_id"], got["group"]) == ("agent-a", "agents")


def test_inactive_or_unknown_agent_refuses(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch, BASE)
    with pytest.raises(ValueError, match="R4"):
        router.resolve_agent_structured("agent-off")
    with pytest.raises(ValueError, match="not an agent id"):
        router.resolve_agent_structured("api-one")


def test_resolve_target_returns_agent_or_api(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch, BASE)
    assert router.resolve_target("agent-b")["kind"] == "agent"
    monkeypatch.setattr(router, "resolve_model_structured",
                        lambda name, **_: {"registry_id": name, "route": "litellm_proxy"})
    monkeypatch.setattr(router, "resolve_group_structured",
                        lambda name, **_: {"group": name, "route": "litellm_proxy"})
    assert router.resolve_target("api-one") == {
        "kind": "api", "registry_id": "api-one", "route": "litellm_proxy"}
    assert router.resolve_target("low") == {"kind": "api", "group": "low", "route": "litellm_proxy"}


def test_resolve_target_without_agent_section_is_api_only(tmp_path, monkeypatch):
    doc = copy.deepcopy(BASE)
    del doc["agent_registry"]
    _write(tmp_path, monkeypatch, doc)
    monkeypatch.setattr(router, "resolve_model_structured",
                        lambda name, **_: {"registry_id": name})
    assert router.resolve_target("api-one") == {"kind": "api", "registry_id": "api-one"}


def test_agents_never_enter_api_derivation(tmp_path, monkeypatch):
    path = _write(tmp_path, monkeypatch, BASE)
    registry = mr.load_registry(path)
    assert set(registry.models) == {"api-one"}
    assert set(registry.groups) == {"low"}


@pytest.mark.parametrize("mutate, match", [
    (lambda d: d["agent_registry"]["agents"][0].update(api_key="x"), "fields must be exactly"),
    (lambda d: d["agent_registry"]["agents"][0].update(kind="api"), "kind must be 'agent'"),
    (lambda d: d["agent_registry"]["agents"][0]["invocation"].update(argv=[]), "nonempty list"),
    (lambda d: d["agent_registry"]["agents"][0]["invocation"].update(prompt="file"), "prompt must be"),
    (lambda d: d["agent_registry"]["agents"].append({**AGENT_A, "id": "api-one"}), "also used by API"),
    (lambda d: d["agent_registry"]["agent_groups"].update(low=["agent-a"]), "also used by API"),
    (lambda d: d["agent_registry"]["agent_groups"].update(bad=["nope"]), "unique known agent ids"),
    (lambda d: d["agent_registry"].update(schema_version=True), "schema_version 1"),
    (lambda d: d["agent_registry"]["agents"].append(dict(AGENT_A)), "duplicate agent id"),
])
def test_malformed_agent_section_fails_closed(tmp_path, monkeypatch, mutate, match):
    doc = copy.deepcopy(BASE)
    mutate(doc)
    _write(tmp_path, monkeypatch, doc)
    with pytest.raises(ValueError, match=match):
        router.resolve_agent_structured("agent-a")


def test_cli_resolve_target_prints_agent_json(tmp_path, monkeypatch, capsys):
    _write(tmp_path, monkeypatch, BASE)
    monkeypatch.setattr(sys, "argv", ["krepis.router", "resolve-target", "agent-b"])
    router._cli()
    got = json.loads(capsys.readouterr().out)
    assert (got["kind"], got["registry_id"], got["argv"]) == ("agent", "agent-b", ["agent-b", "-p"])


def test_agent_answer_fields_are_exactly_the_allowlist(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch, BASE)
    got = router.resolve_agent_structured("agent-a")
    assert set(got) == {"kind", "registry_id", "group", "argv", "prompt",
                        *mr.AGENT_ANSWER_FIELDS}
    assert set(mr.AGENT_ANSWER_FIELDS) == mr.AGENT_FIELDS - {"id", "kind", "status", "invocation"}
