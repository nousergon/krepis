"""Exercise the packaged router tooling."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REAL_REGISTRY = Path(__file__).parent / "fixtures" / "registry.yaml"

CORRUPT_YAML = "model_groups:\n  low: [a]\n bad: indent: here\n"


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],  # noqa: S607 — git from PATH
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"git {' '.join(args)} failed: {result.stderr}"
    return result


def _init_repo(repo: Path) -> None:
    subprocess.run(
        ["git", "init", "-q", str(repo)],  # noqa: S607 — git from PATH
        check=True,
        timeout=30,
    )
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "test")


@pytest.fixture
def repo_with_dirty_registry(tmp_path: Path) -> Path:
    """A git repo whose committed registry is valid and whose worktree copy is not."""

    repo = tmp_path / "registry-repo"
    (repo / "fixtures").mkdir(parents=True)
    _init_repo(repo)

    registry = repo / "fixtures" / "LLM_MODEL_REGISTRY.yaml"
    shutil.copyfile(REAL_REGISTRY, registry)
    _git(repo, "add", "fixtures/LLM_MODEL_REGISTRY.yaml")
    _git(repo, "commit", "-q", "-m", "valid registry")

    registry.write_text(CORRUPT_YAML)
    return repo


def _run_generator(repo: Path, *args: str) -> subprocess.CompletedProcess:
    environ = dict(os.environ)
    environ["LLM_MODEL_REGISTRY_PATH"] = str(
        repo / "fixtures" / "LLM_MODEL_REGISTRY.yaml"
    )
    return subprocess.run(
        [sys.executable, "-m", "krepis.generate_litellm_proxy_config", *args],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(repo),
        env=environ,
    )


def test_default_generation_survives_an_invalid_uncommitted_edit(
    repo_with_dirty_registry,
):
    """THE regression. Pre-fix this exits 1 on a ScannerError."""
    result = _run_generator(repo_with_dirty_registry)
    assert result.returncode == 0, (
        "default generation must consume the committed blob and ignore the "
        f"dirty worktree bytes; got rc={result.returncode}\n{result.stderr[-2000:]}"
    )
    config = yaml.safe_load(result.stdout)
    assert config["model_list"], "generated an empty model_list"


def test_default_generation_warns_that_dirty_bytes_were_ignored(
    repo_with_dirty_registry,
):
    """Silence here would leave a human believing their edit was deployed."""
    result = _run_generator(repo_with_dirty_registry)
    assert "uncommitted changes" in result.stderr
    assert "--working-tree" in result.stderr


def test_working_tree_mode_still_exposes_the_invalid_edit(repo_with_dirty_registry):
    """Pre-commit validation is the reason the flag exists — it must still fail."""
    result = _run_generator(repo_with_dirty_registry, "--working-tree")
    assert result.returncode != 0, "--working-tree must not hide an invalid registry"


def test_provenance_names_the_canonical_path_and_the_committed_sha(
    repo_with_dirty_registry,
):
    """The stamp identifies both the canonical file and the consumed commit."""
    result = _run_generator(repo_with_dirty_registry)
    assert result.returncode == 0, result.stderr[-2000:]
    prov = yaml.safe_load(result.stdout)["general_settings"]["x_registry_provenance"]

    canonical = repo_with_dirty_registry / "fixtures" / "LLM_MODEL_REGISTRY.yaml"
    assert prov["registry_path"] == str(canonical), (
        "the stamp must name the real registry, not the temp file the bytes "
        "were materialised into"
    )
    assert prov["registry_source"] == "committed-head"

    head = _git(repo_with_dirty_registry, "rev-parse", "HEAD").stdout.strip()
    assert prov["git_sha"] == head

    committed = _git(
        repo_with_dirty_registry, "show", "HEAD:fixtures/LLM_MODEL_REGISTRY.yaml"
    ).stdout.encode()
    assert prov["registry_sha256"] == hashlib.sha256(committed).hexdigest()
    assert prov["registry_sha256"] != hashlib.sha256(canonical.read_bytes()).hexdigest()


def test_the_reconcile_command_refuses_a_registry_outside_git(tmp_path, monkeypatch):
    """Reading an installed file is a mode a host package asks for; the command keeps the committed default."""
    from krepis import reconcile_litellm_config

    registry = Path(__file__).with_name("fixtures") / "registry.yaml"
    installed = tmp_path / "LLM_MODEL_REGISTRY.yaml"
    installed.write_bytes(registry.read_bytes())
    monkeypatch.setenv("LLM_MODEL_REGISTRY_PATH", str(installed))
    monkeypatch.setenv("CONFIG_DIR", str(tmp_path / "out"))
    monkeypatch.setattr("sys.argv", ["reconcile"])
    assert reconcile_litellm_config.main() == 1
    assert not (tmp_path / "out" / reconcile_litellm_config.CONFIG_FILENAME).exists()
    assert reconcile_litellm_config.regenerate_config(installed=True)


def test_a_registry_without_models_is_refused(tmp_path, monkeypatch, capsys):
    from krepis import generate_litellm_proxy_config as gen

    registry = tmp_path / "LLM_MODEL_REGISTRY.yaml"
    registry.write_text("model_groups: {}\nmodels: []\n")
    monkeypatch.setenv("LLM_MODEL_REGISTRY_PATH", str(registry))
    monkeypatch.setattr("sys.argv", ["gen", "--working-tree", "--stdout"])
    with pytest.raises(SystemExit) as error:
        gen.main()
    assert error.value.code == 1
    assert "no router model" in capsys.readouterr().err


def _case_not_a_git_work_tree_raises_rather_than_falling_back(tmp_path: Path):
    """The silent fallback IS the defect — it must not exist."""

    from krepis import generate_litellm_proxy_config as gen

    loose = tmp_path / "LLM_MODEL_REGISTRY.yaml"
    loose.write_text("model_groups: {}\n")
    with pytest.raises(gen.RegistryNotCommittedError) as excinfo:
        gen.committed_registry_blob(loose)
    assert "--working-tree" in str(excinfo.value)


def _case_uncommitted_registry_raises_rather_than_falling_back(tmp_path: Path):
    """A registry that has never been committed has no production form."""

    from krepis import generate_litellm_proxy_config as gen

    repo = tmp_path / "repo"
    (repo / "fixtures").mkdir(parents=True)
    _init_repo(repo)
    (repo / "seed").write_text("x")
    _git(repo, "add", "seed")
    _git(repo, "commit", "-q", "-m", "seed")

    registry = repo / "fixtures" / "LLM_MODEL_REGISTRY.yaml"
    registry.write_text("model_groups: {}\n")
    with pytest.raises(gen.RegistryNotCommittedError) as excinfo:
        gen.committed_registry_blob(registry)
    assert "never been committed" in str(excinfo.value)


def test_not_a_git_work_tree_raises_rather_than_falling_back(
    folded_case, tmp_path_factory
) -> None:
    cases = (
        _case_not_a_git_work_tree_raises_rather_than_falling_back,
        _case_uncommitted_registry_raises_rather_than_falling_back,
    )
    for run_case in cases:
        label = "test_" + run_case.__name__.removeprefix("_case_")
        with folded_case(case=label):
            tmp_path = tmp_path_factory.mktemp("scenario")
            run_case(tmp_path)
