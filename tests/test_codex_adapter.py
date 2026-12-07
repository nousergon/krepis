import importlib
import json
import hashlib
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from krepis.workload_admission import ContentCandidate, ContentRequest


def api():
    assert importlib.util.find_spec("krepis.codex_adapter") is not None
    return importlib.import_module("krepis.codex_adapter")


def setup(tmp_path, program=None, evidence=True, cancelled=lambda: False):
    m = api()
    for name in ("home", "credentials", "work"):
        (tmp_path / name).mkdir(mode=0o700)
    binary = tmp_path / "fixture"
    binary.write_text(program or "#!/bin/sh\ncat >/dev/null\nprintf '%s\n' '" + json.dumps({"type":"thread.started","thread_id":"thread-fixture"}) + "' '" + json.dumps({"type":"item.completed","item":{"type":"agent_message","text":"answer"}}) + "' '" + json.dumps({"type":"turn.completed","usage":{"input_tokens":1,"output_tokens":1}}) + "'\n")
    binary.chmod(0o700)
    spec = m.CodexSpec(binary=binary, home=tmp_path/"home", credential_home=tmp_path/"credentials", workdir=tmp_path/"work", model="requested-model", egress_url="http://127.0.0.1:8990/backend-api/codex", upstream_host="chatgpt.com", adapter_id="native", qualification_ref="qualified-1")
    def lookup(execution_id, thread_id, remaining):
        assert (execution_id, thread_id) == ("e" * 32, "thread-fixture")
        assert 0 < remaining <= 2
        return m.ServedEvidence(execution_id, thread_id, "native", "qualified-1", "observed-model", "receipt-1") if evidence else None
    adapter = m.CodexAdapter(spec, served_evidence=lookup, cancelled=cancelled)
    request = ContentRequest("req-1", "r1", "conversation", "private", "human", 5, 100, 2, execution_id="e" * 32)
    candidate = ContentCandidate("native", frozenset({"processor"}), "conversation", "content", "subscription", "qualified-1")
    return m, adapter, request, candidate


def test_native_response_requires_observed_model_evidence(tmp_path):
    _, adapter, request, candidate = setup(tmp_path)
    result = adapter(request, candidate, "hello")
    assert result.text == "answer"
    assert result.served_model == "observed-model"
    assert result.trace_id == "receipt-1"


def test_no_served_identity_is_not_reported_as_success(tmp_path):
    _, adapter, request, candidate = setup(tmp_path, evidence=False)
    with pytest.raises(ValueError, match="evidence"):
        adapter(request, candidate, "hello")


def test_launch_forces_subscription_and_disables_retries_and_material_tools(tmp_path):
    _, adapter, request, _ = setup(tmp_path)
    args = adapter.command(request)
    assert args[:2] == [str(adapter.spec.binary), "exec"]
    assert args[-1] == "-"
    assert "--ignore-user-config" in args and "--strict-config" in args
    assert 'forced_login_method="chatgpt"' in args
    assert "model_providers.controlled.request_max_retries=0" in args
    assert "model_providers.controlled.stream_max_retries=0" in args
    for feature in ("shell_tool", "apps", "plugins", "multi_agent", "view_image", "browser_use", "computer_use", "code_mode", "code_mode_host"):
        assert "features." + feature + "=false" in args
    assert not any("hello" in a for a in args)


def test_environment_does_not_inherit_operator_credentials(tmp_path, monkeypatch):
    _, adapter, request, candidate = setup(tmp_path, "#!/bin/sh\n[ -z \"$OPENAI_API_KEY\" ] && [ -z \"$AWS_SECRET_ACCESS_KEY\" ] || exit 99\nexit 3\n")
    monkeypatch.setenv("OPENAI_API_KEY", "sensitive-test-value")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "sensitive-test-value")
    with pytest.raises(RuntimeError, match="exit 3"):
        adapter(request, candidate, "hello")


@pytest.mark.parametrize("program", [
    "#!/bin/sh\nprintf 'not json\n'\n",
    '#!/bin/sh\nprintf \'%s\\n\' \'{"type":"turn.completed"}\'\n',
    '#!/bin/sh\nprintf \'%s\\n\' \'{"type":"item.completed","item":{"type":"command_execution"}}\'\n',
])
def test_malformed_or_effectful_output_is_refused(tmp_path, program):
    _, adapter, request, candidate = setup(tmp_path, program)
    with pytest.raises(ValueError):
        adapter(request, candidate, "hello")


def test_timeout_terminates_the_worker(tmp_path):
    from dataclasses import replace
    _, adapter, request, candidate = setup(tmp_path, "#!/bin/sh\nexec sleep 30\n")
    with pytest.raises(TimeoutError):
        adapter(replace(request, timeout_seconds=1), candidate, "hello")


def test_cancellation_before_start_creates_no_worker(tmp_path):
    marker = tmp_path / "effect"
    _, adapter, request, candidate = setup(tmp_path, f"#!/bin/sh\ntouch {marker}\n", cancelled=lambda: True)
    with pytest.raises(InterruptedError):
        adapter(request, candidate, "hello")
    assert not marker.exists()


def test_output_limit_stops_unbounded_native_output(tmp_path):
    _, adapter, request, candidate = setup(tmp_path, "#!/bin/sh\nexec yes oversized\n")
    with pytest.raises(ValueError, match="output"):
        adapter(request, candidate, "hello")


def test_cancellation_still_checked_after_worker_closes_output_pipes(tmp_path):
    marker = tmp_path / "started"
    program = f"#!/bin/sh\nexec >/dev/null 2>&1\ntouch {marker}\nexec sleep 30\n"
    _, adapter, request, candidate = setup(tmp_path, program, cancelled=marker.exists)
    with pytest.raises(InterruptedError):
        adapter(request, candidate, "hello")


@pytest.mark.parametrize("field,value", [("execution_id", "f" * 32), ("thread_id", "other"), ("qualification_ref", "old")])
def test_stale_or_cross_attempt_receipt_is_refused(tmp_path, field, value):
    from dataclasses import replace
    m, adapter, request, candidate = setup(tmp_path)
    receipt = m.ServedEvidence(request.execution_id, "thread-fixture", "native", "qualified-1", "observed", "receipt")
    adapter.served_evidence = lambda *args: replace(receipt, **{field: value})
    with pytest.raises(ValueError, match="evidence"):
        adapter(request, candidate, "hello")


def test_receipt_after_overall_deadline_is_not_success(tmp_path, monkeypatch):
    m, adapter, request, candidate = setup(tmp_path)
    def late(*args):
        monkeypatch.setattr(m.time, "monotonic", lambda: float("inf"))
        return m.ServedEvidence(request.execution_id, "thread-fixture", "native", "qualified-1", "observed", "receipt")
    adapter.served_evidence = late
    with pytest.raises(TimeoutError, match="evidence"):
        adapter(request, candidate, "hello")


def catalog_spec(adapter, tmp_path, data=None):
    raw = data if data is not None else b'{"models":[{"slug":"requested-model","tool_mode":"direct"}]}'
    path = tmp_path / "models.json"
    path.write_bytes(raw)
    return replace(adapter.spec, model_catalog=path,
                   model_catalog_sha256=hashlib.sha256(raw).hexdigest())


def test_catalog_is_verified_staged_privately_and_removed_after_launch(tmp_path):
    marker = tmp_path / "catalog-location"
    program = f'''#!{sys.executable}
import json, os, pathlib, sys
args = sys.argv
setting = next(a for a in args if a.startswith('model_catalog_json='))
path = pathlib.Path(json.loads(setting.split('=', 1)[1]))
assert path.parent == pathlib.Path.cwd()
assert path.stat().st_mode & 0o777 == 0o600
assert json.loads(path.read_text())['models'][0]['tool_mode'] == 'direct'
assert 'features.code_mode_only=false' in args
pathlib.Path({str(marker)!r}).write_text(str(path))
sys.stdin.read()
print('{{"type":"thread.started","thread_id":"thread-fixture"}}')
print('{{"type":"item.completed","item":{{"type":"agent_message","text":"answer"}}}}')
print('{{"type":"turn.completed"}}')
'''
    _, adapter, request, candidate = setup(tmp_path, program)
    adapter.spec = catalog_spec(adapter, tmp_path)
    assert adapter(request, candidate, "hello").text == "answer"
    staged = Path(marker.read_text())
    assert staged != adapter.spec.model_catalog
    assert not staged.exists()
    assert adapter.spec.model_catalog.exists()


@pytest.mark.parametrize("fault", ["changed", "missing", "symlink", "directory", "fifo", "oversized", "wrong-model", "code-mode", "duplicate", "invalid-json"])
def test_invalid_catalog_never_launches_worker(tmp_path, fault):
    marker = tmp_path / "launched"
    _, adapter, request, candidate = setup(tmp_path, f"#!/bin/sh\ntouch {marker}\n")
    adapter.spec = catalog_spec(adapter, tmp_path)
    path = adapter.spec.model_catalog
    if fault == "changed":
        path.write_text('{}')
    elif fault == "missing":
        path.unlink()
    elif fault == "symlink":
        target = tmp_path / "target"
        path.rename(target)
        path.symlink_to(target)
    elif fault in {"directory", "fifo"}:
        import os
        path.unlink()
        path.mkdir() if fault == "directory" else os.mkfifo(path)
    else:
        raw = {
            "oversized": b' ' * (1024 * 1024 + 1),
            "wrong-model": b'{"models":[{"slug":"other","tool_mode":"direct"}]}',
            "code-mode": b'{"models":[{"slug":"requested-model","tool_mode":"code_mode_only"}]}',
            "duplicate": b'{"models":[{"slug":"requested-model","tool_mode":"direct"},{"slug":"requested-model","tool_mode":"direct"}]}',
            "invalid-json": b'broken',
        }[fault]
        adapter.spec = catalog_spec(adapter, tmp_path, raw)
    with pytest.raises(ValueError, match="catalog"):
        adapter(request, candidate, "hello")
    assert not marker.exists()


@pytest.mark.parametrize("fields", [
    {"model_catalog": Path('/models.json')},
    {"model_catalog_sha256": "a" * 64},
    {"model_catalog": Path('relative'), "model_catalog_sha256": "a" * 64},
    {"model_catalog": Path('/models.json'), "model_catalog_sha256": "invalid"},
])
def test_catalog_path_requires_matching_digest_configuration(tmp_path, fields):
    _, adapter, _, _ = setup(tmp_path)
    with pytest.raises(ValueError, match="catalog"):
        replace(adapter.spec, **fields)


def test_a_failed_run_names_a_usage_limit_but_never_the_line(tmp_path):
    """A plan whose usage is exhausted exits non-zero; the error says so, without the text."""
    program = ("#!/bin/sh\ncat >/dev/null\n"
               "printf '%s\\n' '{\"type\":\"error\",\"message\":\"You'\"'\"'ve hit your usage limit. "
               "Try again at 11:51 AM. account=secret-value\"}'\nexit 1\n")
    _, adapter, request, candidate = setup(tmp_path, program)
    with pytest.raises(RuntimeError) as caught:
        adapter(request, candidate, "hello")
    assert str(caught.value) == "native execution failed: exit 1 (You've hit your usage limit)"
    assert "secret" not in str(caught.value)


def test_a_failed_run_names_the_deployments_own_marker_first(tmp_path):
    program = "#!/bin/sh\ncat >/dev/null\necho 'launcher_refused path=/private/x' >&2\nexit 1\n"
    m, adapter, request, candidate = setup(tmp_path, program)
    adapter.spec = replace(adapter.spec, diagnostic_markers=("launcher_refused",))
    with pytest.raises(RuntimeError) as caught:
        adapter(request, candidate, "hello")
    assert str(caught.value) == "native execution failed: exit 1 (launcher_refused)"


def test_a_failed_run_without_a_marker_names_only_its_exit(tmp_path):
    _, adapter, request, candidate = setup(tmp_path, "#!/bin/sh\ncat >/dev/null\necho 'token=abc' >&2\nexit 2\n")
    with pytest.raises(RuntimeError) as caught:
        adapter(request, candidate, "hello")
    assert str(caught.value) == "native execution failed: exit 2"


@pytest.mark.parametrize("markers", [("",), ("x" * 81,), ("line\nbreak",)])
def test_diagnostic_markers_are_bounded(tmp_path, markers):
    _, adapter, _, _ = setup(tmp_path)
    with pytest.raises(ValueError, match="diagnostic markers"):
        replace(adapter.spec, diagnostic_markers=markers)
