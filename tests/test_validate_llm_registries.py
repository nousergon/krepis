"""One bad fact at a time in a registry: each case names the failure it prevents."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.test_registry_checks import CLIS, documents, run

MODELS, SITES = (next(cli for cli in CLIS if cli.module == f"validate_llm_{name}_registry") for name in ("model", "callsite"))
PAST = date(2026, 1, 2)

#: Failure -> (option, path, value) changes, and words the finding must say.
MODEL_CASES: dict[str, tuple[list[tuple[str, list[Any], Any]], str]] = {
    "a proxied row with no upstream host cannot be served":
        ([("--registry", ["models", 0, "upstream_host"], None)], "needs api_base and upstream_host"),
    "two endpoints for one fact send readers to different places":
        ([("--registry", ["models", 0, "endpoints", "openai"], "http://127.0.0.1:32100/v1")], "state the same fact"),
    "both caching kinds at once sends markers to a provider that refuses them":
        ([("--registry", ["models", 0, "capabilities", "prompt_caching"], True)], "are exclusive"),
    "a marker below an unknown minimum caches nothing":
        ([("--registry", ["models", 1, "capabilities", "prompt_caching"], True)], "needs cache_min_tokens"),
    "an unexplained null minimum reads as measured":
        ([("--registry", ["models", 0, "capabilities", "cache_min_tokens_source"], None),
          ("--registry", ["models", 0, "capabilities", "cache_min_tokens"], None)], "declare cache_min_tokens_source"),
    "a primary that is not first is never the model used":
        ([("--registry", ["model_groups", "high"], ["beta", "alpha"])], "claim group_role primary"),
    "a chain on one provider fails with that provider":
        ([("--registry", ["models", 1, "provider"], "example-one"),
          ("--registry", ["models", 1, "api_key_env"], "OPENROUTER_API_KEY")], "spans only one provider"),
    "a chain on one provider from one host fails there":
        ([("--registry", ["models", 1, "reachable_from"], ["laptop", "ec2", "ci"])], "one provider from lambda"),
    "a chaos member in a live chain fails every fallback":
        ([("--registry", ["models", 0, "chaos_probe"], True)], "mixes chaos_probe"),
    "a chain whose only fallback is conditional has no fallback":
        ([("--registry", ["models", 1, "upstream_host"], "spare.example.com")], "every fallback depends"),
    "a group behind a conditional route may have no member at all":
        ([("--registry", ["models", 0, "upstream_host"], "spare.example.com"),
          ("--registry", ["models", 1, "status"], "unavailable")], "no member is servable"),
    "one capable member leaves a forced tool call with no fallback":
        ([("--registry", ["models", 1, "capabilities", "tool_choice"], False)], "requires tool_choice"),
    "a call site on an unknown group is refused at run time":
        ([("--callsites", ["callsites", 0, "model_group"], "hihg")], "unknown model group 'hihg'"),
    "a model grades its own output through a second row id":
        ([("--registry", ["group_disjointness_exemptions"], [])], "a model grades its own output"),
    "an exemption nobody needs hides the next collision":
        ([("--registry", ["models", 2, "model"], "gamma-model")], "no longer needed"),
    "a deprecated native member still gets content":
        ([("--registry", ["native_registry", "models", 0, "status"], "deprecated")], "lists deprecated"),
    "an agent group with nobody active starts nothing":
        ([("--registry", ["agent_registry", "agents", 0, "status"], "unavailable")], "no active member"),
}
SITE_CASES: dict[str, tuple[list[tuple[str, list[Any], Any]], str]] = {
    "a misspelled provider joins no cost row":
        ([("--registry", ["callsites", 0, "provider"], "exmaple")], "unknown provider"),
    "a misspelled group is refused at run time":
        ([("--registry", ["callsites", 0, "model_group"], "hihg")], "unknown model group"),
    "a pin on a removed model fails every call":
        ([("--registry", ["callsites", 0, "pinned_model"], "removed")], "is not in the model registry"),
    "an undeclared OpenRouter call skips the shared client":
        ([("--registry", ["callsites", 1, "openrouter_carveout"], None)], "openrouter_carveout belongs"),
    "a carve-out left on a moved row hides the next one":
        ([("--registry", ["callsites", 1, "provider"], "example-one")], "openrouter_carveout belongs"),
    "a Lambda row without a function name cannot be found":
        ([("--registry", ["callsites", 1, "dlp_coverage", "execution_host"], "lambda")], "must name what runs on"),
    "custody is claimed where no detector runs":
        ([("--registry", ["callsites", 0, "dlp_coverage", "execution_host"], "laptop")], "no custody detector"),
    "compelled coverage is claimed before it exists":
        ([("--registry", ["callsites", 0, "dlp_coverage", "tier"], "compelled")], "not enabled"),
    "a new active row has no reason to call a model":
        ([("--necessity-baseline", ["unrecorded_ids"], ["carved"])], "needs an inference_necessity record"),
    "a settled baseline entry lets the gap reopen":
        ([("--necessity-baseline", ["unrecorded_ids"], ["writer", "gone"])], "settled entries ['gone']"),
    **{f"a lapsed {'.'.join(path)} is never examined again":
        ([("--registry", ["callsites", row, *path], PAST)], f"{'.'.join(path)} lapsed")
       for row, path in [(0, ["unpin_trigger"]), (1, ["openrouter_carveout", "reexam"]),
                         (1, ["inference_necessity", "reexam"]), (1, ["dlp_coverage", "establish_by"]),
                         (1, ["dlp_coverage", "reexam"])]},
}


@pytest.mark.parametrize(
    ("cli", "changes", "words"),
    [(cli, *case) for cli, cases in ((MODELS, MODEL_CASES), (SITES, SITE_CASES)) for case in cases.values()],
    ids=[*MODEL_CASES, *SITE_CASES],
)
def test_a_wrong_fact_is_a_finding(
    cli: Any, changes: list[tuple[str, list[Any], Any]], words: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docs = documents(cli)
    for option, path, value in changes:
        node = docs[option]
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
    status = run(cli, docs, tmp_path)
    captured = capsys.readouterr()
    assert (status, words in captured.out) == (1, True), captured.out + captured.err


def test_the_api_registry_is_written_on_a_pass_without_native_or_agent_rows(tmp_path: Path) -> None:
    output = tmp_path / "api.yaml"
    docs = documents(MODELS)
    argv = [part for option, (name, _) in MODELS.inputs.items() for part in (option, str(tmp_path / name))]
    from krepis.validate_llm_model_registry import main

    assert run(MODELS, {**docs, "--ports": {"services": [{"status": "retired", "port": 32100}]}}, tmp_path) == 1
    assert main([*argv, "--api-output", str(output)]) == 1
    assert not output.exists()
    assert run(MODELS, docs, tmp_path) == 0
    assert main([*argv, "--api-output", str(output)]) == 0
    written = yaml.safe_load(output.read_text())
    assert set(docs["--registry"]) - set(written) == {"native_registry", "agent_registry"}
