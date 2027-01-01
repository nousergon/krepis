"""Agent CLI rows resolve by id or group, apart from every API derivation."""

import copy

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
    "runs_via": {"argv": ["agent-a", "exec", "-"], "prompt": "stdin"},
}

BASE = {
    "models": [
        {"id": "api-one", "model": "api-fixture", "route": "direct",
         "provider": "fixture", "status": "active", "reachable_from": ["laptop"]},
    ],
    "model_groups": {"low": ["api-one"]},
    "agent_registry": {
        "schema_version": 1,
        "plans": {"plan-agent": "agent-a", "plan-api": "api-one", "agent-b": "agent-b"},
        "agent_groups": {"agents": ["agent-off", "agent-a", "agent-b"]},
        "agents": [
            AGENT_A,
            {**AGENT_A, "id": "agent-b", "name": "Agent B", "family": "family-b",
             "provider": "vendor-b", "credential_type": "vendor_b_subscription_login",
             "runs_via": {"argv": ["agent-b", "-p"], "prompt": "stdin"}},
            {**AGENT_A, "id": "agent-off", "status": "unavailable"},
        ],
    },
}


def _write(tmp_path, monkeypatch, doc):
    path = tmp_path / "LLM_MODEL_REGISTRY.yaml"
    path.write_text(yaml.safe_dump(doc))
    monkeypatch.setenv("LLM_MODEL_REGISTRY_PATH", str(path))
    return path


def test_agent_id_resolves_to_runs_via_and_credential_type(tmp_path, monkeypatch):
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


@pytest.mark.parametrize("status", ["unavailable", "pending", "deprecated"])
def test_inactive_or_unknown_agent_refuses(tmp_path, monkeypatch, status):
    doc = copy.deepcopy(BASE)
    doc["agent_registry"]["agents"][2]["status"] = status
    _write(tmp_path, monkeypatch, doc)
    with pytest.raises(ValueError, match="is not reachable"):
        router.resolve_agent_structured("agent-off")
    with pytest.raises(ValueError, match="not an agent id"):
        router.resolve_agent_structured("api-one")


def test_agents_never_enter_api_derivation(tmp_path, monkeypatch):
    path = _write(tmp_path, monkeypatch, BASE)
    registry = mr.load_registry(path)
    assert set(registry.models) == {"api-one"}
    assert set(registry.groups) == {"low"}


@pytest.mark.parametrize("mutate, match", [
    (lambda d: d["agent_registry"]["agents"][0].update(api_key="x"), "Extra inputs are not permitted"),
    (lambda d: d["agent_registry"]["agents"][0].update(kind="api"), "Input should be 'agent'"),
    (lambda d: d["agent_registry"]["agents"][0]["runs_via"].update(argv=[]), "at least 1 item"),
    (lambda d: d["agent_registry"]["agents"][0]["runs_via"].update(prompt="file"), "Input should be 'stdin' or 'arg'"),
    (lambda d: d["agent_registry"]["agents"].append({**AGENT_A, "id": "api-one"}), "also used by API"),
    (lambda d: d["agent_registry"]["agent_groups"].update(low=["agent-a"]), "also used by API"),
    (lambda d: d["agent_registry"]["agent_groups"].update(bad=["nope"]), "unique known agent ids"),
    (lambda d: d["agent_registry"].update(schema_version=True), "schema_version"),
    (lambda d: d["agent_registry"]["agents"].append(dict(AGENT_A)), "duplicate agent id"),
    (lambda d: d["agent_registry"]["plans"].update(p="nope"), "unknown target"),
    (lambda d: d["agent_registry"]["plans"].update(low="agent-a"), "already another registry name"),
    (lambda d: d["agent_registry"].update(plans=["x"]), "valid dictionary"),
])
def test_malformed_agent_section_fails_closed(tmp_path, monkeypatch, mutate, match):
    doc = copy.deepcopy(BASE)
    mutate(doc)
    _write(tmp_path, monkeypatch, doc)
    with pytest.raises(ValueError, match=match):
        router.resolve_agent_structured("agent-a")


def test_agent_answer_fields_are_exactly_the_allowlist(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch, BASE)
    got = router.resolve_agent_structured("agent-a")
    assert set(got) == {"kind", "registry_id", "group", "argv", "prompt",
                        *mr.AGENT_ANSWER_FIELDS}
    assert set(mr.AGENT_ANSWER_FIELDS) == set(mr.AgentEntry.model_fields) - {"id", "kind", "status", "runs_via"}


def test_arg_prompt_channel_resolves(tmp_path, monkeypatch):
    doc = copy.deepcopy(BASE)
    doc["agent_registry"]["agents"].append(
        {**AGENT_A, "id": "agent-arg", "runs_via": {"argv": ["agent-arg", "-p"], "prompt": "arg"}})
    _write(tmp_path, monkeypatch, doc)
    got = router.resolve_agent_structured("agent-arg")
    assert (got["argv"], got["prompt"]) == (["agent-arg", "-p"], "arg")


def test_a_rejected_agent_row_never_quotes_its_value(tmp_path, monkeypatch):
    doc = copy.deepcopy(BASE)
    doc["agent_registry"]["agents"][0]["api_key"] = "sk-secret"
    _write(tmp_path, monkeypatch, doc)
    with pytest.raises(ValueError) as exc:
        router.resolve_agent_structured("agent-a")
    assert "sk-secret" not in str(exc.value)
