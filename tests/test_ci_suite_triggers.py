"""The full suites run once per change, and required checks still report.

Tests and the consumer suite are required on the default branch. A
workflow-level path filter would skip those jobs and leave the checks
pending, so a documentation-only pull request is classified inside the job
(scripts/ci_suite_should_run.sh) and the job still reports under the same name.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "ci_suite_should_run.sh"
TEST_WORKFLOW = REPO / ".github" / "workflows" / "test.yml"
SUITE_WORKFLOW = REPO / ".github" / "workflows" / "consumer-suite.yml"

_CANCEL = "cancel-in-progress: ${{ github.event_name == 'pull_request' }}"


def _on_block(text: str) -> str:
    match = re.search(r"(?m)^on:\n(.*?)(?=^[A-Za-z])", text, re.DOTALL)
    assert match is not None, "workflow has no on: block"
    return match.group(1)


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True
    ).strip()


def _init(repo: Path) -> None:
    repo.mkdir()
    subprocess.check_call(["git", "-C", str(repo), "init", "-q", "-b", "main"])
    subprocess.check_call(
        ["git", "-C", str(repo), "config", "user.email", "ci@example.com"]
    )
    subprocess.check_call(["git", "-C", str(repo), "config", "user.name", "ci"])
    (repo / "src").mkdir()
    (repo / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "README.md").write_text("# hi\n", encoding="utf-8")
    subprocess.check_call(["git", "-C", str(repo), "add", "-A"])
    subprocess.check_call(
        ["git", "-C", str(repo), "commit", "-q", "-m", "base"]
    )


def _commit(repo: Path) -> None:
    subprocess.check_call(["git", "-C", str(repo), "add", "-A"])
    subprocess.check_call(
        ["git", "-C", str(repo), "commit", "-q", "-m", "change"]
    )


def _decide(repo: Path, event: str, base: str) -> str:
    env = os.environ.copy()
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        env.pop(key, None)
    env["EVENT_NAME"] = event
    env["BASE_SHA"] = base
    return subprocess.check_output(
        ["bash", str(SCRIPT)], cwd=repo, env=env, text=True
    ).strip()


def test_full_suites_run_on_the_pull_request_and_nightly_not_on_push() -> None:
    """No merge queue, so the suite's one run per change is the PR push.

    schedule plus workflow_dispatch is the nightly full run on the default
    branch. push is not a trigger: release workflows do not wait on these.
    """
    for path in (TEST_WORKFLOW, SUITE_WORKFLOW):
        text = path.read_text(encoding="utf-8")
        block = _on_block(text)
        assert "pull_request:" in block
        assert "schedule:" in block
        assert 'cron: "30 3 * * *"' in block
        assert "workflow_dispatch:" in block
        assert "push:" not in block
        assert "merge_group:" not in block
        assert "paths-ignore:" not in text
        assert "\n    paths:" not in text
        assert _CANCEL in text
        assert "bash scripts/ci_suite_should_run.sh" in text

    tests = TEST_WORKFLOW.read_text(encoding="utf-8")
    assert 'name: pytest (py${{ matrix.python-version }})' in tests
    assert 'python-version: ["3.9", "3.10", "3.11", "3.12", "3.13"]' in tests
    assert (
        "python -m pytest -q --cov=krepis --cov-report=term-missing --cov-fail-under=90"
        in tests
    )
    suite = SUITE_WORKFLOW.read_text(encoding="utf-8")
    assert "name: consumer-suite (${{ matrix.consumer.name }})" in suite
    assert '"name": c["repo"].split("/", 1)[1]' in suite
    assert "name: consumer-suite plan" in suite


def test_docs_only_diff_skips_and_everything_else_runs(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init(repo)
    base = _git(repo, "rev-parse", "HEAD")

    (repo / "README.md").write_text("# hi\n\nmore\n", encoding="utf-8")
    _commit(repo)
    assert _decide(repo, "pull_request", base) == "false"

    (repo / "docs").mkdir()
    (repo / "docs" / "pic.png").write_bytes(b"\x89PNG")
    (repo / "CHANGELOG.md").write_text("log\n", encoding="utf-8")
    (repo / "LICENSE").write_text("mit\n", encoding="utf-8")
    (repo / "notes.markdown").write_text("n\n", encoding="utf-8")
    _commit(repo)
    assert _decide(repo, "pull_request", base) == "false"

    (repo / "src" / "app.py").write_text("x = 2\n", encoding="utf-8")
    _commit(repo)
    assert _decide(repo, "pull_request", base) == "true"

    # A documentation change on the nightly event still runs the suite.
    assert _decide(repo, "schedule", base) == "true"
    assert _decide(repo, "workflow_dispatch", base) == "true"

    # An empty diff is not a positive docs-only classification.
    head = _git(repo, "rev-parse", "HEAD")
    assert _decide(repo, "pull_request", head) == "true"
    assert _decide(repo, "pull_request", "") == "true"


def test_a_non_doc_path_is_not_skipped(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init(repo)
    base = _git(repo, "rev-parse", "HEAD")
    workflow = repo / ".github" / "workflows"
    workflow.mkdir(parents=True)
    (workflow / "test.yml").write_text("name: Tests\n", encoding="utf-8")
    (repo / "notes.txt").write_text("not documentation\n", encoding="utf-8")
    _commit(repo)
    assert _decide(repo, "pull_request", base) == "true"
