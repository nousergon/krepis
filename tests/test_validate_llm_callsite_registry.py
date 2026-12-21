from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from krepis import validate_llm_callsite_registry as v
from krepis.validate_llm_callsite_registry import (
    check_necessity_ratchet,
    emitted_callsite_ids,
)


def test_necessity_ratchet_rejects_new_omissions_and_stale_baseline_ids() -> None:
    rows = [
        {"id": "new"},
        {"id": "grandfathered", "status": "active"},
        {"id": "documented", "status": "active", "inference_necessity": {}},
        {"id": "retired", "status": "retired"},
    ]
    errors = check_necessity_ratchet(rows, frozenset({"grandfathered", "vanished"}))
    assert [error.split()[3 if error.startswith("new") else 2] for error in errors] == [
        "new",
        "vanished",
    ]


def test_ast_audit_finds_literals_without_treating_dynamic_values_as_ids() -> None:
    source = '''"""call(callsite_id="only-an-example")"""
EXAMPLE_CALLSITE_ID = "assignment"
DECLARED_CALLSITE_ID: str
ANNOTATED_CALLSITE_ID: str = "annotation"
linked = attribute.CALLSITE_ID = "unrelated"
record = {"callsite_id": "dict", "other": "ignore", **dynamic}
def build(callsite_id="positional", unused=0, *, other=0):
    return call(callsite_id=resolve(), other=0)
async def scripted(*, other, callsite_id="keyword-default"):
    return call(callsite_id="keyword", **dynamic)
def required(*, callsite_id):
    pass
'''
    assert sorted(emitted_callsite_ids(source), key=lambda hit: hit[1]) == [
        ("assignment", 2),
        ("annotation", 4),
        ("dict", 6),
        ("positional", 7),
        ("keyword-default", 9),
        ("keyword", 10),
    ]


_FIXTURE = Path(__file__).parent / "fixtures" / "registry_validators"
_OMIT = object()


def _policy(**changes: object) -> v.CallsiteInputs:
    inputs = yaml.safe_load((_FIXTURE / "inputs.yaml").read_text())["callsite"]
    return v.CallsiteInputs.model_validate({**inputs, **changes})


def _row(**changes: object) -> dict[str, object]:
    row = yaml.safe_load((_FIXTURE / "LLM_CALLSITE_REGISTRY.yaml").read_text())[
        "callsites"
    ][0]
    return {**row, **changes}


def _validate_row(row: object, policy: v.CallsiteInputs | None = None) -> None:
    selected = policy or _policy()
    index = v._model_index(
        _FIXTURE / "LLM_MODEL_REGISTRY.yaml", selected.extra_providers
    )
    v._validate_entry(row, 0, set(), index, selected)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("id", _OMIT, "missing required keys"),
        ("id", "", "id must be a non-empty string"),
        ("id", "case_changed", "not lowercase kebab-case"),
        ("repo", "", "repo must be a non-empty string"),
        ("file", "", "file must be a non-empty string"),
        ("function", "", "function must be a non-empty string"),
        ("provider", [], "provider [] not in"),
        ("model", "", "model must be a non-empty string"),
        ("transport", "unknown-mode", "transport 'unknown-mode' not in"),
        ("model_group", "nonexistent", "model_group 'nonexistent' not in"),
        ("context_delivery", "", "context_delivery must be a mapping"),
        ("context_delivery", {}, "context_delivery missing required keys"),
        ("context_delivery.mechanism", "", "context_delivery.mechanism"),
        ("context_delivery.source", "", "context_delivery.source"),
        ("context_delivery.summary", "", "context_delivery.summary"),
        ("status", "moved", "status 'moved' not in"),
        ("status", "retired", "requires a non-empty retired_reason"),
        ("status", "pending", "requires a non-empty pending_reason"),
        ("pinned_model", "", "pinned_model must be a non-empty string"),
        ("pinned_model", "fixture-first", "requires a non-empty pin_reason"),
        ("pin_reason", "why", "present without pinned_model"),
        ("openrouter_carveout", {}, "openrouter_carveout present"),
        ("cache", _OMIT, "missing required 'cache'"),
        ("cache", [], "cache must be a mapping"),
        ("cache", {}, "cache missing required keys"),
        ("cache.bucket", False, "cache.bucket"),
        ("cache.floor_status", "unchecked", "cache.floor_status"),
        ("cache.ttl", "tomorrow", "cache.ttl"),
        ("cache.why", " ", "cache.why must be a non-empty string"),
        ("cache.bucket", 1, "floor_status may not be 'not_applicable'"),
        ("cache.hit_rate_floor", 0.5, "must carry hit_rate_floor: null"),
        ("cache.floor_status", "measured", "has no repeated prefix"),
        ("dlp_coverage", _OMIT, "missing required `dlp_coverage`"),
        ("dlp_coverage", [], "dlp_coverage must be a mapping"),
        ("dlp_coverage.mechanism", "missing", "dlp_coverage.mechanism must be"),
        (
            "dlp_coverage.execution_host",
            "missing",
            "dlp_coverage.execution_host must be",
        ),
        ("dlp_coverage.execution_host", "unknown", "establish_by"),
        ("dlp_coverage.proxy_port", 32100, "proxy_port is set"),
        ("dlp_coverage.mechanism", "none", "non-empty `exempt_reason`"),
        ("dlp_coverage.mechanism", "egress_proxy", "proxy_port is required"),
        ("dlp_coverage.execution_host", "lambda", "execution_target naming"),
        ("dlp_coverage.execution_target", 42, "execution_target must be a string"),
        ("dlp_coverage.tier", "unknown", "dlp_coverage.tier must be"),
        ("dlp_coverage.tier", "custodial", "verified only on"),
        ("dlp_coverage.tier", "compelled", "requires compelled_enabled"),
        ("inference_necessity", [], "inference_necessity must be a mapping"),
        ("inference_necessity.status", "?", "inference_necessity.status"),
        ("inference_necessity.status", "unresolved", "requires a tracking_issue"),
        ("inference_necessity.status", "justified", "status=justified is missing"),
        ("inference_necessity.reason", "", "requires a non-empty reason"),
        ("trace_capture", "unknown", "trace_capture 'unknown' not in"),
        ("trace_capture", "hash_only", "requires a non-empty trace_capture_reason"),
        ("trace_capture_reason", "stale", "full carries a trace_capture_reason"),
        ("transport", "langchain", "this row would declare a trace nothing emits"),
        ("grounded_output", "maybe", "grounded_output 'maybe' not in"),
        (
            "grounded_output",
            "not_factual",
            "requires a non-empty grounded_output_reason",
        ),
        (
            "grounded_output_reason",
            "stale",
            "required carries a grounded_output_reason",
        ),
        ("trace_capture", _OMIT, "grounded_output=required needs trace_capture"),
        ("notes", 42, "notes must be a string"),
    ],
    ids=lambda value: value if isinstance(value, str) and len(value) < 25 else None,
)
def test_callsite_schema_rejects_invalid_declarations(
    field: str, value: object, message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    row = _row()
    container = row
    if "." in field:
        parent, field = field.split(".", 1)
        container = row[parent]
    if value is _OMIT:
        del container[field]
    else:
        container[field] = value

    with pytest.raises(SystemExit) as exc:
        _validate_row(row)

    assert exc.value.code == 1
    assert message in capsys.readouterr().err


def test_callsite_validation_reports_missing_required_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "absent.yaml"
    with pytest.raises(SystemExit) as exc:
        v.main(
            [
                "--registry",
                str(_FIXTURE / "LLM_CALLSITE_REGISTRY.yaml"),
                "--model-registry",
                str(_FIXTURE / "LLM_MODEL_REGISTRY.yaml"),
                "--necessity-baseline",
                str(missing),
                "--inputs",
                str(_FIXTURE / "inputs.yaml"),
            ]
        )
    assert exc.value.code == 1
    assert f"could not read {missing}" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("block", "changes", "message"),
    [
        (
            "entry",
            {"status": "retired", "retired_reason": "Removed"},
            "requires retired_date",
        ),
        (
            "entry",
            {"pinned_model": "first", "pin_reason": "Reason"},
            "requires a non-empty unpin_trigger",
        ),
        (
            "entry",
            {
                "pinned_model": "first",
                "pin_reason": "Reason",
                "unpin_trigger": "2000-01-01",
            },
            "lapsed date",
        ),
        (
            "entry",
            {"trace_capture_reason": "A reason", "trace_capture": _OMIT},
            "without trace_capture",
        ),
        (
            "entry",
            {"grounded_output_reason": "A reason", "grounded_output": _OMIT},
            "without grounded_output",
        ),
        ("entry", {"provider": "openrouter"}, "requires an openrouter_carveout"),
        (
            "entry",
            {"provider": "openrouter", "openrouter_carveout": {}},
            "missing required keys",
        ),
        (
            "entry",
            {
                "provider": "openrouter",
                "openrouter_carveout": {
                    "reason": "",
                    "tracking_issue": "fixture",
                    "reexam": "2099-01-01",
                },
            },
            "reason must be",
        ),
        (
            "entry",
            {
                "provider": "openrouter",
                "openrouter_carveout": {
                    "reason": "Fixture",
                    "tracking_issue": "",
                    "reexam": "2099-01-01",
                },
            },
            "tracking_issue must be",
        ),
        (
            "entry",
            {
                "provider": "openrouter",
                "openrouter_carveout": {
                    "reason": "Fixture",
                    "tracking_issue": "fixture",
                    "reexam": "bad",
                },
            },
            "reexam must be",
        ),
        (
            "entry",
            {
                "provider": "openrouter",
                "openrouter_carveout": {
                    "reason": "Fixture",
                    "tracking_issue": "fixture",
                    "reexam": "2000-01-01",
                },
            },
            "and provider is still",
        ),
        (
            "cache",
            {"floor_status": "measured", "bucket": 1, "hit_rate_floor": None},
            "requires a hit_rate_floor",
        ),
        (
            "cache",
            {"floor_status": "measured", "bucket": 1, "hit_rate_floor": True},
            "requires a hit_rate_floor",
        ),
        (
            "cache",
            {"floor_status": "measured", "bucket": 1, "hit_rate_floor": 1.1},
            "requires a hit_rate_floor",
        ),
        (
            "cache",
            {"floor_status": "pending_measurement", "bucket": 1, "hit_rate_floor": 0.5},
            "must carry hit_rate_floor: null",
        ),
        (
            "dlp_coverage",
            {"execution_host": "unknown", "establish_by": "never"},
            "establish_by must be",
        ),
        (
            "dlp_coverage",
            {"execution_host": "unknown", "establish_by": "2000-01-01"},
            "execution_host is still",
        ),
        (
            "dlp_coverage",
            {"mechanism": "egress_proxy", "proxy_port": 32100},
            "upstream_host is required",
        ),
        (
            "dlp_coverage",
            {
                "mechanism": "egress_proxy",
                "proxy_port": 32100,
                "upstream_host": "example.com",
                "execution_host": "ci",
            },
            "execution_host must be",
        ),
        (
            "dlp_coverage",
            {
                "mechanism": "egress_proxy",
                "proxy_port": 32100,
                "upstream_host": "example.com",
                "execution_host": "gha",
            },
            "cannot reach a host-local proxy",
        ),
        (
            "dlp_coverage",
            {"mechanism": "none", "exempt_reason": "Reason"},
            "requires a `reexam` date",
        ),
        (
            "dlp_coverage",
            {"mechanism": "none", "exempt_reason": "Reason", "reexam": "no"},
            "reexam must be",
        ),
        (
            "dlp_coverage",
            {"mechanism": "none", "exempt_reason": "Reason", "reexam": "2000-01-01"},
            "this row still needs the exemption",
        ),
    ],
)
def test_policy_exceptions_expire_and_require_evidence(
    block: str,
    changes: dict[str, object],
    message: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    row = _row()
    data = row if block == "entry" else row[block]
    for key, value in changes.items():
        if value is _OMIT:
            del data[key]
        else:
            data[key] = value

    with pytest.raises(SystemExit):
        _validate_row(
            row,
            _policy(extra_providers=["openrouter"], openrouter_exempt_repositories=[]),
        )

    assert message in capsys.readouterr().err


def _necessity(**changes: object) -> dict[str, object]:
    fields = {name: "Synthetic evidence" for name in v.NECESSITY_JUSTIFIED_KEYS}
    return {
        **fields,
        "status": "justified",
        "alternatives_assessed": [
            {"approach": "Lookup", "inadequate_because": "Synthetic reason"}
        ],
        "reexam": "2099-01-01",
        **changes,
    }


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"evidence": ""}, "evidence must be a non-empty string"),
        ({"alternatives_assessed": []}, "must name at least one"),
        ({"alternatives_assessed": [{}]}, "needs non-empty"),
        ({"reexam": "soon"}, "reexam must be"),
        ({"reexam": "2000-01-01"}, "reexam lapsed"),
    ],
)
def test_justified_inference_requires_current_evidence(
    changes: dict[str, object], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        _validate_row(_row(inference_necessity=_necessity(**changes)))
    assert message in capsys.readouterr().err


def test_explicit_callsite_exceptions_with_current_evidence_are_valid() -> None:
    row = _row(
        provider="openrouter",
        openrouter_carveout={
            "reason": "Fixture",
            "tracking_issue": "fixture",
            "reexam": "2099-01-01",
        },
        pinned_model="first",
        pin_reason="Fixture",
        unpin_trigger="2099-01-01",
        trace_capture="hash_only",
        trace_capture_reason="Fixture",
        grounded_output="not_factual",
        grounded_output_reason="Fixture reason",
        notes="Fixture",
        inference_necessity=_necessity(),
    )
    row["cache"].update(bucket=1, floor_status="measured", hit_rate_floor=0.5)
    row["dlp_coverage"].update(
        execution_host="lambda", execution_target="example-resource", tier="custodial"
    )
    _validate_row(
        row, _policy(extra_providers=["openrouter"], openrouter_exempt_repositories=[])
    )


def test_documented_nonactive_rows_do_not_enter_the_necessity_baseline() -> None:
    pending = _row(status="pending", pending_reason="Awaiting fixture")
    retired = _row(
        status="retired", retired_reason="Removed", retired_date="2020-01-01"
    )
    for row in (pending, retired):
        _validate_row(row)
    assert sum(v.necessity_counts([pending, retired]).values()) == 0
    assert (
        sum(
            v.declaration_counts(
                [pending, retired], "trace_capture", v.ALLOWED_TRACE_CAPTURE
            ).values()
        )
        == 0
    )


@pytest.mark.parametrize("status,floor", [("measured", None), ("not_applicable", 0.5)])
def test_retired_calls_cannot_claim_a_measured_cache_floor(
    status: str, floor: float | None, capsys: pytest.CaptureFixture[str]
) -> None:
    row = _row(status="retired", retired_reason="Removed", retired_date="2020-01-01")
    row["cache"].update(floor_status=status, hit_rate_floor=floor)
    with pytest.raises(SystemExit):
        _validate_row(row)
    assert "status=retired" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"schema_version": True}, "malformed necessity baseline metadata"),
        ({"schema_version": 2}, "malformed necessity baseline metadata"),
        ({"generated_from": "other.yaml"}, "malformed necessity baseline metadata"),
        ({"unrecorded_ids": {}}, "unrecorded_ids must be a list"),
        ({"unrecorded_ids": [None]}, "unrecorded_ids must be a list"),
        ({"unrecorded_ids": ["a_bad_id"]}, "unrecorded_ids must be a list"),
        ({"unrecorded_ids": ["duplicate", "duplicate"]}, "duplicate unrecorded_ids"),
    ],
)
def test_necessity_baseline_rejects_invalid_allowances(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    changes: dict[str, object],
    message: str,
) -> None:
    path = tmp_path / "baseline.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "generated_from": "fixture.yaml",
                "unrecorded_ids": [],
                **changes,
            }
        )
    )
    with pytest.raises(SystemExit):
        v.load_necessity_baseline(path, Path("fixture.yaml"))
    assert message in capsys.readouterr().err


def test_callsite_audits_distinguish_delegated_registered_and_retired_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "active.py").write_text(
        'OpenAI(callsite_id="tracked")\nOpenAI(callsite_id="delegated")\n'
    )
    (tmp_path / "test_ignored.py").write_text('OpenAI(callsite_id="test-only")\n')
    (tmp_path / "unregistered.ts").write_text("new OpenAI()")
    (tmp_path / "invalid.py").write_text("invalid (")
    manifest = tmp_path / "delegated.yaml"
    manifest.write_text("callsites: {delegated: {}}")
    roots = {"example": tmp_path}
    rows = [
        _row(id="tracked", file="active.py"),
        _row(id="retired", file="retired.py", status="retired"),
        _row(id="external", repo="external", file="external.py"),
        _row(id="placeholder", repo="n/a", file="n/a"),
    ]

    v._run_drift_check(rows, roots)
    v._run_emitted_id_check(rows, roots, {"example": manifest}, {})
    v._run_presence_check(rows, roots)

    report = capsys.readouterr()
    assert "retired; retired.py removed" in report.out
    assert "1 skipped" in report.out
    assert "Emitted-id check passed" in report.out
    assert "presence miss: example/unregistered.ts" in report.out
    assert "could not parse example/invalid.py" in report.err


def test_callsite_audit_names_stale_allowances_and_spelling_drift(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "task.py").write_text(
        'OpenAI(callsite_id="synthetic_call")\nOpenAI(callsite_id="allowed")\nOpenAI(callsite_id="unknown")\nOpenAI(callsite_id="unmatched")\n'
    )
    manifest = tmp_path / "delegated.yaml"
    manifest.write_text("callsites: [{id: delegated}]")

    with pytest.raises(SystemExit):
        v._run_emitted_id_check(
            [_row()],
            {"example": tmp_path},
            {"example": manifest},
            {"example": {"stale": "Fixture", "allowed": "Fixture"}},
        )

    report = capsys.readouterr()
    assert "emitted-id grandfathered" in report.out
    assert "row is spelled 'synthetic-call'" in report.err
    assert "no longer emits 'stale'" in report.err


def test_drift_detects_a_missing_member_of_a_split_source_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "part.py").touch()
    with pytest.raises(SystemExit):
        v._run_drift_check([_row(file="part.py + missing.py")], {"example": tmp_path})
    assert "source file not found in missing.py" in capsys.readouterr().err


def test_source_audit_excludes_untracked_files_when_git_is_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "untracked.py").touch()
    monkeypatch.setattr(
        v.subprocess,
        "run",
        lambda *args, **kwargs: v.subprocess.CompletedProcess(
            args, 0, stdout="tracked file.py\0"
        ),
    )
    assert v._python_sources(tmp_path) == [Path("tracked file.py")]


def _cli_args(
    tmp_path: Path, *, rows: list[object] | None = None, **policy: object
) -> list[str]:
    path = tmp_path / "callsites.yaml"
    path.write_text(
        yaml.safe_dump(
            {"schema_version": 1, "callsites": [_row()] if rows is None else rows}
        )
    )
    baseline = tmp_path / "baseline.yaml"
    baseline.write_text(
        "schema_version: 1\ngenerated_from: callsites.yaml\nunrecorded_ids: []\n"
    )
    inputs = tmp_path / "inputs.yaml"
    doc = yaml.safe_load((_FIXTURE / "inputs.yaml").read_text())
    doc["callsite"].update(policy)
    inputs.write_text(yaml.safe_dump(doc))
    return [
        "--registry",
        str(path),
        "--model-registry",
        str(_FIXTURE / "LLM_MODEL_REGISTRY.yaml"),
        "--necessity-baseline",
        str(baseline),
        "--inputs",
        str(inputs),
    ]


def test_callsite_cli_bootstrap_and_audit_use_explicit_checkout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    row = _row()
    del row["inference_necessity"]
    other = _row(id="pending", status="pending", pending_reason="Fixture")
    (tmp_path / "task.py").write_text('OpenAI(callsite_id="synthetic-call")\n')
    (tmp_path / "delegated.yaml").write_text("callsites: []\n")
    args = _cli_args(
        tmp_path,
        rows=[row, other],
        primary_repository="example",
        repository_roots={"example": "."},
        delegated_registries={"example": "delegated.yaml"},
    )

    with pytest.raises(SystemExit):
        v.main(args)
    assert "new active row synthetic-call" in capsys.readouterr().err

    v.main([*args, "--write-necessity-baseline"])
    assert yaml.safe_load((tmp_path / "baseline.yaml").read_text())[
        "unrecorded_ids"
    ] == ["synthetic-call"]
    v.main([*args, "--drift", "--presence"])
    report = capsys.readouterr()
    assert "All 2 drift check(s) passed." in report.out
    assert "No unregistered LLM call sites detected." in report.out
    assert "same-repo (drift-checkable): 2" in report.out


@pytest.mark.parametrize(
    ("policy", "arguments", "message"),
    [
        ({}, ["--drift"], "must name the primary repository"),
        ({"repository_roots": {"example": "absent"}}, [], "is not a directory"),
        (
            {"delegated_registries": {"example": "absent.yaml"}},
            [],
            "requires an existing manifest",
        ),
        (
            {
                "repository_roots": {"example": "."},
                "delegated_registries": {"example": "absent.yaml"},
            },
            [],
            "requires an existing manifest",
        ),
    ],
)
def test_callsite_source_audits_fail_when_explicit_inputs_are_missing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    policy: dict[str, object],
    arguments: list[str],
    message: str,
) -> None:
    with pytest.raises(SystemExit):
        v.main([*_cli_args(tmp_path, **policy), *arguments])
    assert message in capsys.readouterr().err


def test_pinned_model_must_be_a_real_api_registry_identity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    row = _row(
        pinned_model="absent", pin_reason="Fixture", unpin_trigger="After migration"
    )
    with pytest.raises(SystemExit):
        v.main(_cli_args(tmp_path, rows=[row]))
    assert "pinned_model 'absent' is not in" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{}", "missing top-level 'schema_version'"),
        ("schema_version: 1\ncallsites: {}\n", "'callsites' must be a list"),
        ("schema_version: 1\ncallsites: [oops]\n", "is not a mapping"),
        ("schema_version: 1\ncallsites: []\n", ""),
    ],
)
def test_callsite_registry_rejects_invalid_document_shape(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], text: str, message: str
) -> None:
    args = _cli_args(tmp_path)
    (tmp_path / "callsites.yaml").write_text(text)
    if not message:
        v.main(args)
        return
    with pytest.raises(SystemExit):
        v.main(args)
    assert message in capsys.readouterr().err


def test_duplicate_callsite_id_is_rejected_before_audit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        v.main(_cli_args(tmp_path, rows=[_row(), _row()]))
    assert "duplicate id: 'synthetic-call'" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("manifest", "message"),
    [
        ("callsites: [false]", "row must be a mapping"),
        ("callsites: [{}]", "row needs an id"),
        ("callsites: missing", "must be a mapping or list"),
    ],
)
def test_delegated_manifest_cannot_silently_hide_invalid_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], manifest: str, message: str
) -> None:
    path = tmp_path / "delegated.yaml"
    path.write_text(manifest)
    with pytest.raises(SystemExit):
        v._delegated_ids(path)
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("doc", "message"),
    [
        ({"models": [], "model_groups": []}, "expected a models list"),
        (
            {"models": [], "model_groups": {}, "native_registry": []},
            "native_registry must be a mapping",
        ),
        (
            {"models": [], "model_groups": {}, "native_registry": {}},
            "native_registry.models must be a list",
        ),
        (
            {"models": [], "model_groups": {}, "native_registry": {"models": ["oops"]}},
            "native model must be a mapping",
        ),
    ],
)
def test_model_index_refuses_invalid_consumer_registries(
    tmp_path: Path, doc: object, message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(SystemExit):
        v._model_index(path, set())
    assert message in capsys.readouterr().err


def test_model_index_uses_native_providers_without_exposing_native_as_api(
    tmp_path: Path,
) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "models": [
                    {"id": "unnamed"},
                    {
                        "id": "legacy",
                        "provider": "legacy",
                        "execution_transport": "native",
                    },
                ],
                "model_groups": {"native": ["legacy"], "empty": []},
                "native_registry": {"models": [{"provider": "fixture-native"}, {}]},
            }
        )
    )

    index = v._model_index(path, set())

    assert index.identifiers == {"unnamed"}
    assert index.providers == {"litellm", "none", "legacy", "fixture-native"}
    assert index.groups == {"none"}


def test_current_proxy_exception_and_unresolved_inference_are_auditable() -> None:
    row = _row(
        trace_capture="off",
        trace_capture_reason="Fixture",
        inference_necessity={"status": "unresolved", "tracking_issue": "example-I1"},
    )
    del row["grounded_output"]
    row["dlp_coverage"].update(
        mechanism="egress_proxy",
        proxy_port=32100,
        upstream_host="example.com",
        execution_target="example-resource",
        exempt_reason="Fixture",
        reexam="2099-01-01",
    )
    _validate_row(row)
    row["dlp_coverage"] = {
        "mechanism": "none",
        "execution_host": "unknown",
        "establish_by": "2099-01-01",
        "tier": "voluntary",
        "exempt_reason": "Fixture",
        "reexam": "2099-01-01",
    }
    _validate_row(row)
    row.update(status="retired", retired_reason="Fixture", retired_date="2000-01-01")
    del row["dlp_coverage"]["reexam"]
    _validate_row(row)


def test_presence_audit_reports_unreadable_source_without_hiding_other_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unavailable_git(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("fixture git unavailable")

    monkeypatch.setattr(v.subprocess, "run", unavailable_git)
    (tmp_path / "unreadable.py").write_bytes(bytes([255]))
    (tmp_path / "unregistered.py").write_text("OpenAI()")
    (tmp_path / "test").mkdir()
    (tmp_path / "test" / "fixture.py").write_text('OpenAI(callsite_id="ignored")')

    v._run_presence_check([_row()], {"example": tmp_path})
    report = capsys.readouterr()
    assert "could not read" in report.err
    assert "unregistered.py" in report.out
    assert Path("test/fixture.py") not in v._python_sources(tmp_path)


def test_drift_check_does_not_claim_placeholder_rows_were_checked(
    capsys: pytest.CaptureFixture[str],
) -> None:
    v._run_drift_check([_row(file="n/a")], {})
    assert "(no entries to drift-check)" in capsys.readouterr().out
