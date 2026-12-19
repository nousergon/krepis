"""Exercise the packaged router tooling."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from unittest import mock

import pytest
import yaml


from krepis import check_router_config_provenance as prov


def _config(
    registry_bytes: bytes | None,
    *,
    stamped: bool = True,
    generator_bytes: bytes | None = None,
    krepis_version: str | None = None,
    krepis_digest: str | None = None,
) -> dict:
    doc: dict = {"general_settings": {"master_key": "x"}, "model_list": []}
    if stamped:
        stamp = {
            "registry_path": "/r/LLM_MODEL_REGISTRY.yaml",
            "registry_sha256": hashlib.sha256(registry_bytes or b"").hexdigest(),
            "registry_bytes": len(registry_bytes or b""),
            "git_sha": "abc123",
        }
        if generator_bytes is not None:
            stamp["generator_sha256"] = hashlib.sha256(generator_bytes).hexdigest()
        if krepis_version is not None:
            stamp["krepis_version"] = krepis_version
        if krepis_digest is not None:
            stamp["krepis_model_registry_sha256"] = krepis_digest
        doc["general_settings"]["x_registry_provenance"] = stamp
    return doc


@pytest.fixture
def registry(tmp_path):
    p = tmp_path / "LLM_MODEL_REGISTRY.yaml"
    p.write_bytes(b"model_groups:\n  low: [a]\n")
    return p


class TestCompare:
    def test_matching_digest_is_not_stale(self, tmp_path, registry):
        cfg = tmp_path / "c.yaml"
        cfg.write_text(yaml.safe_dump(_config(registry.read_bytes())))
        assert prov.compare(cfg, registry)["stale"] is False

    def test_changed_registry_is_stale(self, tmp_path, registry):
        cfg = tmp_path / "c.yaml"
        cfg.write_text(yaml.safe_dump(_config(registry.read_bytes())))
        registry.write_bytes(b"model_groups:\n  low: [a, b]\n")  # registry moved on
        result = prov.compare(cfg, registry)
        assert result["stale"] is True
        assert result["config_registry_sha256"] != result["live_registry_sha256"]

    def test_a_whitespace_only_change_still_counts_as_stale(self, tmp_path, registry):
        """Content digest, not semantics — any edit means the router should"""
        cfg = tmp_path / "c.yaml"
        cfg.write_text(yaml.safe_dump(_config(registry.read_bytes())))
        registry.write_bytes(registry.read_bytes() + b"\n")
        assert prov.compare(cfg, registry)["stale"] is True

    def test_git_sha_is_surfaced_for_the_operator(self, tmp_path, registry):
        cfg = tmp_path / "c.yaml"
        cfg.write_text(yaml.safe_dump(_config(registry.read_bytes())))
        assert prov.compare(cfg, registry)["config_git_sha"] == "abc123"


class TestRefusesToGuess:
    """Every 'cannot determine' path must be distinguishable from 'fine'."""

    def test_unstamped_config_raises_rather_than_reporting_ok(self, tmp_path, registry):
        cfg = tmp_path / "c.yaml"
        cfg.write_text(yaml.safe_dump(_config(None, stamped=False)))
        with pytest.raises(prov.ProvenanceError, match="no x_registry_provenance"):
            prov.compare(cfg, registry)

    def test_missing_config_raises(self, tmp_path, registry):
        with pytest.raises(prov.ProvenanceError, match="config not found"):
            prov.compare(tmp_path / "nope.yaml", registry)

    def test_unparseable_config_raises(self, tmp_path, registry):
        cfg = tmp_path / "c.yaml"
        cfg.write_text("{ not: [valid")
        with pytest.raises(prov.ProvenanceError, match="not parseable"):
            prov.compare(cfg, registry)


class TestFindRunningConfig:
    """argv is authoritative; a /tmp glob is the inference we're replacing."""

    def _case_reads_config_path_from_process_argv(self):
        processes = [
            mock.Mock(info={"cmdline": ["/usr/bin/python3"]}),
            mock.Mock(
                info={
                    "cmdline": [
                        "/usr/bin/python3.11",
                        "/home/test/.local/bin/litellm",
                        "--config",
                        "/tmp/litellm_config.generated.6764.yaml",
                        "--port",
                        "8980",
                    ]
                }
            ),
        ]
        with mock.patch.object(prov, "_processes", return_value=processes):
            assert prov.find_running_config() == Path(
                "/tmp/litellm_config.generated.6764.yaml"
            )

    def _case_no_router_process_raises(self):
        processes = [
            mock.Mock(info={"cmdline": ["bash"]}),
            mock.Mock(info={"cmdline": ["sshd"]}),
        ]
        with mock.patch.object(prov, "_processes", return_value=processes):
            with pytest.raises(prov.ProvenanceError, match="no running"):
                prov.find_running_config()

    def _case_does_not_pick_newest_tmp_file(self, tmp_path):
        older = tmp_path / "litellm_config.generated.1724.yaml"
        older.write_text("model_list: []")
        (tmp_path / "litellm_config.generated.1725.yaml").write_text("model_list: []")
        process = mock.Mock(
            info={"cmdline": ["litellm", "--config", str(older), "--port", "8980"]}
        )
        with mock.patch.object(prov, "_processes", return_value=[process]):
            assert prov.find_running_config() == older

    def test_reads_config_path_from_process_argv(
        self, folded_case, tmp_path_factory
    ) -> None:
        cases = (
            (
                "test_reads_config_path_from_process_argv",
                lambda: self._case_reads_config_path_from_process_argv(),
            ),
            (
                "test_no_router_process_raises",
                lambda: self._case_no_router_process_raises(),
            ),
            (
                "test_does_not_pick_newest_tmp_file",
                lambda: self._case_does_not_pick_newest_tmp_file(tmp_path),
            ),
        )
        for label, run_case in cases:
            with folded_case(case=label):
                tmp_path = tmp_path_factory.mktemp("scenario")
                run_case()


class TestExitCodes:
    def _run(self, result_or_exc):
        argv = ["c", "--config", "/x.yaml"]
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(
                prov.model_registry,
                "find_registry",
                return_value=Path("/r.yaml"),
            ),
        ):
            if isinstance(result_or_exc, Exception):
                ctx = mock.patch.object(prov, "compare", side_effect=result_or_exc)
            else:
                ctx = mock.patch.object(prov, "compare", return_value=result_or_exc)
            with ctx, pytest.raises(SystemExit) as e:
                prov.main()
            return e.value.code

    @staticmethod
    def _result(**over):
        r = {
            "stale": False,
            "config": "c",
            "registry": "r",
            "generator": "g.py",
            "config_registry_sha256": "a" * 64,
            "live_registry_sha256": "a" * 64,
            "config_generator_sha256": "c" * 64,
            "live_generator_sha256": "c" * 64,
            "config_git_sha": "g",
            "registry_stale": False,
            "generator_stale": False,
            "generator_provenance_unknown": False,
            "config_krepis_version": "0.59.0",
            "live_krepis_version": "0.59.0",
            "config_krepis_model_registry_sha256": "e" * 64,
            "live_krepis_model_registry_sha256": "e" * 64,
            "krepis_stale": False,
            "krepis_provenance_unknown": False,
        }
        r.update(over)
        return r

    def test_fresh_exits_zero(self):
        assert self._run(self._result()) == 0

    def test_stale_exits_one(self):
        assert (
            self._run(
                self._result(
                    stale=True, registry_stale=True, live_registry_sha256="b" * 64
                )
            )
            == 1
        )

    def test_generator_drift_alone_exits_one(self):
        assert (
            self._run(
                self._result(
                    stale=True, generator_stale=True, live_generator_sha256="d" * 64
                )
            )
            == 1
        )

    def test_krepis_drift_alone_exits_one(self):
        """The dependency that derives the config moved and nothing else did —"""
        assert (
            self._run(
                self._result(
                    stale=True,
                    krepis_stale=True,
                    live_krepis_version="0.60.0",
                    live_krepis_model_registry_sha256="f" * 64,
                )
            )
            == 1
        )

    def test_cannot_determine_exits_two_not_one(self):
        """A broken check must never be read as 'stale' OR as 'fine'."""
        assert self._run(prov.ProvenanceError("no stamp")) == 2


@pytest.fixture
def generator(tmp_path):
    p = tmp_path / "generate_litellm_proxy_config.py"
    p.write_bytes(b"# derivation v1\n")
    return p


class TestGeneratorDrift:
    def _cfg(self, tmp_path, registry, generator):
        cfg = tmp_path / "c.yaml"
        cfg.write_text(
            yaml.safe_dump(
                _config(registry.read_bytes(), generator_bytes=generator.read_bytes())
            )
        )
        return cfg

    def test_both_inputs_unchanged_is_not_stale(self, tmp_path, registry, generator):
        r = prov.compare(self._cfg(tmp_path, registry, generator), registry, generator)
        assert r["stale"] is False
        assert r["generator_stale"] is False

    def test_a_generator_only_change_IS_stale(self, tmp_path, registry, generator):
        """THE regression. The registry is byte-identical; only the code that"""
        cfg = self._cfg(tmp_path, registry, generator)
        generator.write_bytes(b"# derivation v2\n")
        r = prov.compare(cfg, registry, generator)
        assert r["stale"] is True
        assert r["generator_stale"] is True
        assert r["registry_stale"] is False, "the registry did not move"

    def test_the_two_drifts_are_reported_separately(
        self, tmp_path, registry, generator
    ):
        """Same action, different review: a registry drift is a change someone"""
        cfg = self._cfg(tmp_path, registry, generator)
        registry.write_bytes(b"model_groups:\n  low: [a, b]\n")
        generator.write_bytes(b"# derivation v2\n")
        r = prov.compare(cfg, registry, generator)
        assert r["registry_stale"] is True
        assert r["generator_stale"] is True

    def test_an_unstamped_generator_is_UNKNOWN_not_fresh_and_not_stale(
        self, tmp_path, registry, generator
    ):
        """A config predating this check records no generator digest."""
        cfg = tmp_path / "c.yaml"
        cfg.write_text(yaml.safe_dump(_config(registry.read_bytes())))
        r = prov.compare(cfg, registry, generator)
        assert r["generator_provenance_unknown"] is True
        assert r["generator_stale"] is False
        assert r["stale"] is False

    def test_a_missing_generator_file_does_not_crash_the_check(
        self, tmp_path, registry, generator
    ):
        """The checker must still answer the registry question when run from"""
        cfg = self._cfg(tmp_path, registry, generator)
        r = prov.compare(cfg, registry, tmp_path / "absent.py")
        assert r["live_generator_sha256"] is None
        assert r["stale"] is False


class TestLiveStampCoversTheGenerator:
    def test_the_generator_stamps_its_own_digest(self, tmp_path):
        """End to end against the real generator: the config it produces must"""

        from krepis import generate_litellm_proxy_config as gen

        registry_path = Path(__file__).parent / "fixtures" / "registry.yaml"
        cfg = gen.generate(registry_path)
        stamp = cfg["general_settings"]["x_registry_provenance"]
        assert "generator_sha256" in stamp
        expected = hashlib.sha256(Path(gen.__file__).read_bytes()).hexdigest()
        assert stamp["generator_sha256"] == expected


class TestKrepisDrift:
    """Track the generator and registry derivation digests independently."""

    def _cfg(self, tmp_path, registry, generator, *, version, digest):
        cfg = tmp_path / "c.yaml"
        cfg.write_text(
            yaml.safe_dump(
                _config(
                    registry.read_bytes(),
                    generator_bytes=generator.read_bytes(),
                    krepis_version=version,
                    krepis_digest=digest,
                )
            )
        )
        return cfg

    def test_a_krepis_only_change_IS_stale(
        self, tmp_path, registry, generator, monkeypatch
    ):
        """THE regression this adds. Registry and generator are byte-identical;"""
        cfg = self._cfg(
            tmp_path, registry, generator, version="0.52.0", digest="a" * 64
        )
        monkeypatch.setattr(prov, "_live_krepis", lambda: ("0.59.0", "b" * 64))
        r = prov.compare(cfg, registry, generator)
        assert r["krepis_stale"] is True
        assert r["stale"] is True
        assert r["registry_stale"] is False
        assert r["generator_stale"] is False

    def test_an_unchanged_krepis_is_not_stale(
        self, tmp_path, registry, generator, monkeypatch
    ):
        cfg = self._cfg(
            tmp_path, registry, generator, version="0.59.0", digest="b" * 64
        )
        monkeypatch.setattr(prov, "_live_krepis", lambda: ("0.59.0", "b" * 64))
        r = prov.compare(cfg, registry, generator)
        assert r["krepis_stale"] is False
        assert r["stale"] is False

    def test_the_digest_wins_over_the_version(
        self, tmp_path, registry, generator, monkeypatch
    ):
        """An editable install or a hand-patched venv keeps the version string"""
        cfg = self._cfg(
            tmp_path, registry, generator, version="0.59.0", digest="a" * 64
        )
        monkeypatch.setattr(prov, "_live_krepis", lambda: ("0.59.0", "b" * 64))
        r = prov.compare(cfg, registry, generator)
        assert r["krepis_stale"] is True

    def test_a_stamp_without_krepis_provenance_is_UNKNOWN(
        self, tmp_path, registry, generator, monkeypatch
    ):
        """Same treatment generator_sha256 already gets on an older stamp:"""
        cfg = tmp_path / "c.yaml"
        cfg.write_text(
            yaml.safe_dump(
                _config(registry.read_bytes(), generator_bytes=generator.read_bytes())
            )
        )
        monkeypatch.setattr(prov, "_live_krepis", lambda: ("0.59.0", "b" * 64))
        r = prov.compare(cfg, registry, generator)
        assert r["krepis_provenance_unknown"] is True
        assert r["krepis_stale"] is False
        assert r["stale"] is False

    def test_krepis_not_importable_is_could_not_measure_not_a_finding(
        self, tmp_path, registry, generator, monkeypatch
    ):
        """A broken import must not report 'the router is serving an old"""
        cfg = self._cfg(
            tmp_path, registry, generator, version="0.52.0", digest="a" * 64
        )
        monkeypatch.setattr(prov, "_live_krepis", lambda: (None, None))
        r = prov.compare(cfg, registry, generator)
        assert r["krepis_stale"] is False
        assert r["stale"] is False

    def test_the_three_drifts_are_reported_separately(
        self, tmp_path, registry, generator, monkeypatch
    ):
        """Same action, three different reviews: a registry drift is a change"""
        cfg = self._cfg(
            tmp_path, registry, generator, version="0.52.0", digest="a" * 64
        )
        registry.write_bytes(b"model_groups:\n  low: [a, b]\n")
        generator.write_bytes(b"# derivation v2\n")
        monkeypatch.setattr(prov, "_live_krepis", lambda: ("0.59.0", "b" * 64))
        r = prov.compare(cfg, registry, generator)
        assert (r["registry_stale"], r["generator_stale"], r["krepis_stale"]) == (
            True,
            True,
            True,
        )


class TestLiveStampCoversKrepis:
    def test_the_generator_stamps_the_krepis_it_imported(self):
        """End to end against the real generator and the real krepis."""

        from krepis import generate_litellm_proxy_config as gen
        import krepis
        from krepis import model_registry

        registry_path = Path(__file__).parent / "fixtures" / "registry.yaml"
        stamp = gen.generate(registry_path)["general_settings"]["x_registry_provenance"]
        assert stamp["krepis_version"] == krepis.__version__
        assert (
            stamp["krepis_model_registry_sha256"]
            == hashlib.sha256(Path(model_registry.__file__).read_bytes()).hexdigest()
        )


class TestCommittedHeadStamps:
    """A committed-head stamp must be compared against the committed blob."""

    @staticmethod
    def _repo_with_registry(tmp_path: Path) -> Path:
        import subprocess

        repo = tmp_path / "repo"
        (repo / "fixtures").mkdir(parents=True)
        subprocess.run(["git", "init", "-q", str(repo)], check=True, timeout=30)  # noqa: S607 — git from PATH
        for key, value in (("user.email", "t@example.invalid"), ("user.name", "t")):
            subprocess.run(
                ["git", "-C", str(repo), "config", key, value],  # noqa: S607 — git from PATH
                check=True,
                timeout=30,
            )
        registry = repo / "fixtures" / "LLM_MODEL_REGISTRY.yaml"
        registry.write_bytes(b"model_groups:\n  low: [a]\n")
        subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, timeout=30)  # noqa: S607 — git from PATH
        subprocess.run(
            ["git", "-C", str(repo), "commit", "-q", "-m", "r"],  # noqa: S607 — git from PATH
            check=True,
            timeout=30,
        )
        return registry

    def test_dirty_working_tree_is_not_stale_under_a_committed_head_stamp(
        self, tmp_path
    ):
        """THE false-page regression."""
        registry = self._repo_with_registry(tmp_path)
        committed = registry.read_bytes()

        doc = _config(committed)
        doc["general_settings"]["x_registry_provenance"]["registry_source"] = (
            "committed-head"
        )
        cfg = tmp_path / "c.yaml"
        cfg.write_text(yaml.safe_dump(doc))

        registry.write_bytes(committed + b"\n# an uncommitted authoring edit\n")

        result = prov.compare(cfg, registry)
        assert not result["registry_stale"], (
            "a committed-head config must not read as stale merely because the "
            "working tree has uncommitted edits"
        )

    def test_a_committed_change_is_still_stale(self, tmp_path):
        """The check must not become blind in the process."""
        import subprocess

        registry = self._repo_with_registry(tmp_path)
        doc = _config(registry.read_bytes())
        doc["general_settings"]["x_registry_provenance"]["registry_source"] = (
            "committed-head"
        )
        cfg = tmp_path / "c.yaml"
        cfg.write_text(yaml.safe_dump(doc))

        registry.write_bytes(b"model_groups:\n  low: [a, b]\n")
        repo = registry.parent.parent
        subprocess.run(
            ["git", "-C", str(repo), "commit", "-qam", "change"],  # noqa: S607 — git from PATH
            check=True,
            timeout=30,
        )

        assert prov.compare(cfg, registry)["registry_stale"], (
            "a COMMITTED registry change must still be detected"
        )

    def test_a_stamp_without_registry_source_still_reads_the_working_tree(
        self, tmp_path, registry
    ):
        """Older stamps without an input mode describe working-tree bytes."""
        cfg = tmp_path / "c.yaml"
        cfg.write_text(yaml.safe_dump(_config(registry.read_bytes())))
        assert not prov.compare(cfg, registry)["registry_stale"]

        registry.write_bytes(b"model_groups:\n  low: [a, b]\n")
        assert prov.compare(cfg, registry)["registry_stale"]


def test_provider_rpm_file_change_marks_generated_config_stale(tmp_path, monkeypatch):
    from krepis import generate_litellm_proxy_config

    path = tmp_path / "rpm.json"
    path.write_text('{"deepseek": 125}')
    monkeypatch.setenv("LITELLM_PROVIDER_RPM_PATH", str(path))
    registry_path = Path(__file__).parent / "fixtures" / "registry.yaml"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(generate_litellm_proxy_config.generate(registry_path))
    )

    assert prov.compare(config_path, registry_path)["stale"] is False
    path.write_text('{"deepseek": 375}')
    result = prov.compare(config_path, registry_path)
    assert result["provider_rpm_stale"] is True
    assert result["stale"] is True


def test_proxy_settings_file_change_marks_generated_config_stale(tmp_path, monkeypatch):
    import json

    from krepis import generate_litellm_proxy_config as generator

    registry = Path(__file__).parent / "fixtures" / "registry.yaml"
    path = tmp_path / "proxy-settings.json"
    path.write_text(json.dumps({"proxy_batch_write_at": 23}))
    monkeypatch.setenv("LITELLM_PROXY_SETTINGS_PATH", str(path))
    config = tmp_path / "proxy.yaml"
    config.write_text(yaml.safe_dump(generator.generate(registry)))

    assert prov.compare(config, registry)["proxy_settings_stale"] is False
    path.write_text(json.dumps({"proxy_batch_write_at": 29}))
    result = prov.compare(config, registry)
    assert result["proxy_settings_stale"] is True
    assert result["stale"] is True
