"""The pinned image: each failure to pull or verify it is recorded unknown with its reason code and
never reaches the bench or the swap. Fakes return podman's and cosign's real exit codes and
stderr shapes; none of that text may reach a record."""
from __future__ import annotations

import fcntl
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from krepis.agent_slot import image, slot, swap
from krepis.agent_slot.settings import PLACEHOLDER_DIGEST
from tests import test_agent_slot as base

candidate = base.candidate
settings = base.settings
deployment = base.deployment
PIN = base.PIN
NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
PULL_STDERR = ("Error: initializing source docker://registry.example/agent@" + base.DIGEST
               + ": reading manifest " + base.DIGEST + " in registry.example/agent: manifest unknown")
IDENTITY_STDERR = ("Error: no matching signatures: none of the expected identities matched what was in the "
                   "certificate, got subjects [https://example.com/other/workflow.yml@refs/heads/main] with issuer "
                   "https://example.com/issuer\nerror during command execution: no matching signatures")
UNSIGNED_STDERR = "Error: no signatures found\nerror during command execution: no signatures found"
SUBJECT_STDERR = ("Error: no matching attestations: provided artifact digest does not match any digest in statement"
                  "\nerror during command execution: no matching attestations")


class Fake:
    """podman and cosign as the runner sees them; `fail` maps a subcommand to (exit, stderr)."""

    def __init__(self, cosign: str, fail: dict[str, tuple[int, str]] | None = None) -> None:
        self.cosign, self.fail, self.calls = cosign, fail or {}, []

    def __call__(self, argv, *, timeout):
        self.calls.append(argv)
        step = argv[1] if argv[0] == self.cosign else ("pull" if "pull" in argv else "run" if "run" in argv else argv[1])
        if step in self.fail:
            code, stderr = self.fail[step]
            return subprocess.CompletedProcess(argv, code, "", stderr)
        if argv[0] == self.cosign:
            return base.cosign_ok(argv)
        if step == "run":
            run_dir = Path(next(a for a in argv if a.endswith(":/slot:rw,U")).removeprefix("--volume=").split(":")[0])
            events = json.loads((run_dir / "events.json").read_text())
            (run_dir / "results.json").write_text(json.dumps([
                {"event_id": e["event_id"], "status": "delivered", "reply": "Hello there.", "seconds": 1.0}
                for e in events]))
        return subprocess.CompletedProcess(argv, 0, "", "")

    def steps(self) -> list[str]:
        return [argv[1] if argv[0] == self.cosign else "pull" if "pull" in argv else "run" for argv in self.calls]


def bench(tmp_path, settings, repo, run, release=base.RELEASE, lock=base.held, store=None):
    store = store or base.ObjectStore()
    record = slot.slot_run(agent=base.AGENT, s3=store, repo=repo, state_dir=tmp_path / "state", run=run,
                           settings=settings, now=NOW, cgroup="/test/containers", store_fn=lambda _: None,
                           release_fn=lambda: release, lock=lock)
    envelope = json.loads(store.objects["example", "checks/agent-slot-assistant/latest.json"])
    return record, envelope


def test_placeholder_digest_refused_without_pull(candidate, tmp_path, settings):
    run = Fake(settings.cosign)
    placeholder = image.Release(id="r", pin=PIN.model_copy(update={"digest": PLACEHOLDER_DIGEST}), role=base.ROLE)
    record, envelope = bench(tmp_path, settings, candidate[0], run, release=placeholder)
    assert record["verdict"] == "unknown" and record["reason"].startswith("image_unpinned:")
    assert run.calls == [] and envelope["status"] == "error"


def test_checkout_ahead_of_the_active_release_is_unknown_not_benched(candidate, tmp_path, settings):
    """A deploy moves the checkout before it activates, and leaves it there when activation fails:
    benching it would pair the undeployed config with the active release's pin and role."""
    run = Fake(settings.cosign)
    older = image.Release(id="0" * 40, pin=PIN, role=base.ROLE)
    record, _ = bench(tmp_path, settings, candidate[0], run, release=older)
    assert record["verdict"] == "unknown" and "source_not_released" in record["reason"]
    assert run.calls == []


def test_pull_manifest_unknown_is_unknown_not_fail(candidate, tmp_path, settings):
    run = Fake(settings.cosign, {"pull": (125, PULL_STDERR)})
    record, envelope = bench(tmp_path, settings, candidate[0], run)
    assert record["verdict"] == "unknown" and record["reason"] == "image_pull_failed: podman pull exited 125"
    assert run.steps() == ["pull"] and envelope["status"] == "error"
    assert "manifest unknown" not in json.dumps([record, envelope])


@pytest.mark.parametrize("version", [None, "v2.4.1", "v3.0.0", "v3.0.2-rc.1", "not json"])
def test_cosign_missing_is_verify_tool_missing(candidate, tmp_path, settings, version):
    def run(argv, *, timeout):
        if argv[0] == settings.cosign:
            if version is None:
                raise FileNotFoundError(2, "No such file or directory")
            stdout = version if version == "not json" else json.dumps({"gitVersion": version})
            return subprocess.CompletedProcess(argv, 0, stdout, "")
        return subprocess.CompletedProcess(argv, 0, "", "")

    record, envelope = bench(tmp_path, settings, candidate[0], run)
    assert record["verdict"] == "unknown" and record["reason"].startswith("verify_tool_missing:")
    assert envelope["status"] == "error" and not (tmp_path / "state/verified").exists()


def test_wrong_identity_records_image_signature_unverified_and_never_promotes(candidate, tmp_path, settings):
    run = Fake(settings.cosign, {"verify": (1, IDENTITY_STDERR)})
    record, envelope = bench(tmp_path, settings, candidate[0], run)
    assert record["reason"] == "image_signature_unverified: cosign verify exited 1"
    assert "signature" not in record and "run" not in run.steps()
    assert "identities" not in json.dumps([record, envelope]) and envelope["status"] == "error"
    # The swap reads this record as its gate: it is never a pass, so nothing is prepared.
    prepared = []

    class Runtime:
        def prepare(self, record, release):
            prepared.append(record)

        def activate(self, release):
            prepared.append(release)

        def health(self, since):
            return None

        def leads_running(self):
            return 0

    result = swap.promote(root=tmp_path / "rollout", gate=record, runtime=Runtime(), hold=tmp_path / "hold.json",
                          agent=base.AGENT, release=lambda: base.RELEASE, lead_wait_s=0)
    assert result["outcome"] == "refused" and prepared == []


def test_unsigned_digest_blocks_bench(candidate, tmp_path, settings):
    run = Fake(settings.cosign, {"verify": (1, UNSIGNED_STDERR)})
    record, _ = bench(tmp_path, settings, candidate[0], run)
    assert record["reason"].startswith("image_signature_unverified:")
    assert run.steps() == ["pull", "version", "verify"]


def test_provenance_subject_mismatch_refused(candidate, tmp_path, settings):
    run = Fake(settings.cosign, {"verify-attestation": (1, SUBJECT_STDERR)})
    record, _ = bench(tmp_path, settings, candidate[0], run)
    assert record["reason"] == "image_signature_unverified: cosign verify-attestation exited 1"
    attestation = run.calls[-1]
    assert attestation[1:4] == ["verify-attestation", "--type", "slsaprovenance1"]
    assert attestation[-1] == PIN.reference and "--certificate-github-workflow-repository" in attestation
    assert "run" not in run.steps() and not (tmp_path / "state/verified").exists()


def test_kill_during_verify_reverifies(tmp_path, settings):
    cache = tmp_path / "verified"

    def killed(argv, *, timeout):
        if argv[1] == "verify-attestation":
            raise KeyboardInterrupt  # SIGINT/SIGTERM after the signature check, before the cache write
        return base.cosign_ok(argv)

    with pytest.raises(KeyboardInterrupt):
        image.verify(killed, PIN, cosign=settings.cosign, cache=cache, runner_version="v1")
    assert not cache.exists()  # nothing was cached, so nothing is trusted
    run = Fake(settings.cosign)
    image.verify(run, PIN, cosign=settings.cosign, cache=cache, runner_version="v1")
    assert run.steps() == ["version", "verify", "verify-attestation"]


@pytest.mark.parametrize("cached", ['{"signature": "verif', "[]", "policy", "runner"])
def test_torn_or_stale_verified_cache_fails_closed(tmp_path, settings, cached):
    cache = tmp_path / "verified"
    image.verify(Fake(settings.cosign), PIN, cosign=settings.cosign, cache=cache, runner_version="v1")
    [entry] = cache.glob("*.json")
    pin, version = PIN, "v1"
    if cached == "policy":
        pin = PIN.model_copy(update={"verify": PIN.verify.model_copy(update={"source_repository": "example/other"})})
    elif cached == "runner":
        version = "v2"
    else:
        entry.write_text(cached)
    run = Fake(settings.cosign, {"verify": (1, UNSIGNED_STDERR)})
    with pytest.raises(image.ImageRefused) as refused:
        image.verify(run, pin, cosign=settings.cosign, cache=cache, runner_version=version)
    assert refused.value.code == image.SIGNATURE_UNVERIFIED


def test_bench_never_runs_while_a_deploy_holds_the_lock(candidate, tmp_path, settings):
    root = Path(settings.deploy_root)
    root.mkdir(exist_ok=True)  # holds the product checkout (candidate)
    run = Fake(settings.cosign)
    with (root / ".deploy.lock").open("a") as deploy:
        fcntl.flock(deploy, fcntl.LOCK_EX | fcntl.LOCK_NB)  # nousergon_lib.host_release's side
        record, _ = bench(tmp_path, settings, candidate[0], run,
                          lock=lambda: image.shared_deploy_lock(root, wait=0))
    assert record["verdict"] == "unknown" and "held its lock" in record["reason"]
    assert "run" not in run.steps()


def test_a_running_bench_keeps_a_deploy_from_taking_the_lock(tmp_path):
    with image.shared_deploy_lock(tmp_path, wait=0) as held, image.shared_deploy_lock(tmp_path, wait=0) as also:
        assert held and also  # a slot and a swap share it
        with (tmp_path / ".deploy.lock").open("a") as deploy, pytest.raises(BlockingIOError):
            fcntl.flock(deploy, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_retention_keeps_current_previous_and_pinned_images(settings):
    kept = {"sha256:" + c * 64 for c in "abc"}
    stored = [*sorted(kept), "sha256:" + "d" * 64, "<none>"]
    removed = []

    def run(argv, *, timeout):
        if argv[1] == "images":
            return subprocess.CompletedProcess(argv, 0, "\n".join(stored), "")
        removed.append(argv[-1])
        return subprocess.CompletedProcess(argv, 0, "", "")

    failed = image.retain(run, podman=settings.podman, ref=PIN.ref, keep=frozenset(kept))
    assert removed == [f"{PIN.ref}@sha256:{'d' * 64}"] and failed == 1


def test_image_lost_after_pass_re_pulls_and_re_benches_then_swap_promotes(candidate, tmp_path, settings):
    """A storage reset after a pass: the remembered pass must not stand, or the slot keeps
    publishing ok while the swap (Pull=never) refuses forever."""
    stored: set[str] = set()

    class Store(Fake):
        def __call__(self, argv, *, timeout):
            if argv[1:3] == ["image", "exists"]:
                self.calls.append(argv)
                return subprocess.CompletedProcess(argv, 0 if argv[3] in stored else 1, "", "")
            if "pull" in argv:
                stored.add(argv[-1])
            return super().__call__(argv, timeout=timeout)

    def steps(run):
        return ["exists" if argv[1:3] == ["image", "exists"] else step for argv, step in zip(run.calls, run.steps())]

    first = Store(settings.cosign)
    record, _ = bench(tmp_path, settings, candidate[0], first)
    assert record["verdict"] == "pass" and PIN.reference in stored
    stored.clear()  # container storage reset
    second = Store(settings.cosign)
    record, envelope = bench(tmp_path, settings, candidate[0], second)
    assert steps(second) == ["exists", "pull", "run"]  # verification cached per digest; image fetched again
    assert record["verdict"] == "pass" and not record.get("unchanged") and envelope["status"] == "ok"
    assert image.present(second, podman=settings.podman, reference=PIN.reference)
    prepared = []

    class Runtime:
        def prepare(self, gate, release):
            prepared.append(gate["image"])

        def activate(self, release):
            pass

        def health(self, since):
            return None

        def leads_running(self):
            return 0

    result = swap.promote(root=tmp_path / "rollout", gate=record, runtime=Runtime(), hold=tmp_path / "hold.json",
                          agent=base.AGENT, release=lambda: base.RELEASE, lead_wait_s=0, sleep=lambda _: None,
                          clock=iter(range(0, 10_000, 1000)).__next__)
    assert result["outcome"] == "kept" and prepared == [PIN.reference]


@pytest.mark.parametrize("error", [OSError(5, "I/O error"), subprocess.TimeoutExpired(["podman"], 120)])
def test_retention_failure_is_counted_never_raised(settings, error):
    def run(argv, *, timeout):
        if argv[1] == "images":
            return subprocess.CompletedProcess(argv, 0, "sha256:" + "d" * 64, "")
        raise error

    assert image.retain(run, podman=settings.podman, ref=PIN.ref, keep=frozenset()) == 1


def test_a_release_config_that_is_not_yaml_is_config_release_unreadable(tmp_path):
    release = tmp_path / "releases" / "release-id" / "agent"
    release.mkdir(parents=True)
    config = release / "config.yaml"
    config.write_text("a: [", encoding="utf-8")
    (release / base.AGENT).mkdir()
    (release / base.AGENT / image.ROLE_BRIEF).write_bytes(base.ROLE)

    with pytest.raises(image.ImageRefused) as refused:
        image.read_release(config, base.AGENT)

    assert refused.value.code == "config_release_unreadable"
    assert str(refused.value) == "config_release_unreadable: ParserError"


def test_unreadable_release_is_a_reason_code_without_its_text(candidate, tmp_path, settings):
    def unreadable():
        return image.read_release(tmp_path / "missing" / "config.yaml", base.AGENT)

    store = base.ObjectStore()
    record = slot.slot_run(agent=base.AGENT, s3=store, repo=candidate[0], state_dir=tmp_path / "state",
                           run=Fake(settings.cosign), settings=settings, now=NOW, cgroup="/test/containers",
                           store_fn=lambda _: None, release_fn=unreadable, lock=base.held)
    assert record["reason"] == "config_release_unreadable: FileNotFoundError"
    assert "missing" not in json.dumps(record)


@pytest.mark.parametrize("ref", ["registry.example/agent:1.0", "registry.example/Agent", "registry.example/agent@x"])
def test_image_ref_with_a_tag_is_refused_so_only_the_digest_selects(ref):
    with pytest.raises(ValueError):
        PIN.model_validate({**PIN.model_dump(), "ref": ref})


def test_each_agent_reads_its_own_role_brief_from_the_release(tmp_path, settings, deployment):
    """Two agents in one release: each gets `<agent>/CONTEXT.md`, never the other's brief."""
    release = tmp_path / "releases" / "release-id" / "agents"
    release.mkdir(parents=True)
    config = release / "config.yaml"
    config.write_text(json.dumps(base.config_document(settings, deployment)), encoding="utf-8")
    for agent in ("gen", "neo"):
        (release / agent).mkdir()
        (release / agent / image.ROLE_BRIEF).write_bytes(f"I am {agent}.".encode())
    roles = {agent: image.read_release(config, agent).role for agent in ("gen", "neo")}
    assert roles == {"gen": b"I am gen.", "neo": b"I am neo."}
