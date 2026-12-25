"""Public resolve-target CLI contract for omitted and explicit thinking levels."""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from krepis import model_registry, router


@pytest.mark.parametrize("arguments,level,params", [
    ([], "medium", {"reasoning_effort": "medium"}),
    (["--thinking", "low"], "low", {"reasoning_effort": "low"}),
    (["--thinking", "default"], "high", {}),
])
def test_resolve_target_cli_distinguishes_omitted_level_from_provider_default(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    arguments: list[str], level: str, params: dict[str, str],
) -> None:
    row = {"id": "thinking-fixture",
           "provider": "gemini", "route": "egress_proxy", "status": "active",
           "reachable_from": ["ec2"], "model": "fixture",
           "upstream_host": "provider.example",
           "endpoints": {"openai": "http://127.0.0.1:8990"},
           "thinking": {"wire": "openai", "default": "high",
                        "levels": ["low", "medium", "high"],
                        "params": {name: {"reasoning_effort": name}
                                   for name in ("low", "medium", "high")},
                        "source": "https://provider.example/thinking"}}
    monkeypatch.setattr(router, "_find_registry", lambda: "fixture")
    def load_registry(path: str) -> SimpleNamespace:
        return SimpleNamespace(models={"thinking-fixture": row}, groups={}, doc={})

    def admitted() -> tuple[bool, str, list[str]]:
        return True, "https://router.example:8443", []

    monkeypatch.setattr(model_registry, "load_registry", load_registry)
    monkeypatch.setattr(router, "_litellm_edge_admission", admitted)
    monkeypatch.setattr(sys, "argv", ["krepis.router", "resolve-target",
                                     "thinking-fixture", "--exec-context", "ec2", "--wire", "openai",
                                     *arguments])
    router._cli()  # pyright: ignore[reportPrivateUsage] - exercise the actual module entry point
    answer = json.loads(capsys.readouterr().out)
    assert answer["thinking"] == {"level": level, "params": params}
