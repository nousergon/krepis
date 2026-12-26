from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone

import pytest

from krepis.agent_slot import context, live, render, secret_files, wiki
from krepis.agent_slot.settings import Settings, WikiSettings
from krepis.unit_memory import Memory

AGENT = "assistant"
HOST = "github.com ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl"
WIKI = WikiSettings(remote="git@github.com:example/wiki.git", key="/example/wiki-deploy-key", known_hosts=[HOST],
                    secrets={"ROUTER_KEY": "/example/router-key"})


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(secret_files, "LEAD_ROOT", str(tmp_path / "lead-credentials"))
    settings = Settings(layout=context.Layout(agents_dir="images"), bucket="example", check_prefix="checks",
                        region="test-region", podman="podman", cosign="/usr/bin/cosign",
                        deploy_root=str(tmp_path / "deploy"), config_folder="images/assistant",
                        state_root=str(tmp_path / "state"), slot_secrets=str(tmp_path / "credentials"), slot_cadence=5,
                        metrics_dsn_parameter="/example/postgres-dsn", mount="/usr/bin/mount", umount="/usr/bin/umount")
    deployment = live.LiveSettings(
        unit="assistant.service", bundle_unit=str(tmp_path / "assistant.service"),
        quadlet_path=str(tmp_path / "assistant.container"), generator=str(tmp_path / "generator"),
        state="/var/lib/agent/state.db", root=str(tmp_path / "assistant"), credential_dir=str(tmp_path / "credentials"),
        python="/usr/bin/python3", image_uid=1000, account="assistant", container_name="assistant",
        config_target="/etc/agent/config.json", description="Example assistant",
        committed_hold="images/assistant/hold.json", installed_hold=str(tmp_path / "hold.json"), cadence=20,
        health_fresh_seconds=60, wiki=WIKI)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"wiki": {"repo_path": "/var/lib/agent/wiki", "inbox_path": "/var/lib/agent/notes"}}))
    mounts = tmp_path / "mounts"
    mounts.write_text("none / ext4 rw 0 0\n")
    return settings, deployment, config, mounts


def runner(config, mounts, codes=None, finished=None):
    """A podman stand-in: the live container's mounts, then each step's exit code; it records what each step saw."""
    binds = json.dumps([{"Destination": "/var/lib/agent", "Source": "/srv/state", "RW": True},
                        {"Destination": "/etc/agent/config.json", "Source": str(config), "RW": False},
                        {"Destination": "/etc/agent/role", "Source": "/srv/role", "RW": False},
                        {"Destination": secret_files.MOUNT, "Source": "/run/live-credentials", "RW": False}])
    calls, seen = [], {}
    line = {"event": "wiki_consolidate_finished", "status": "merged", "commits": 1, "pending_notes": 0,
            "oldest_pending_seconds": 0, **(finished or {})}

    def command(argv, *, timeout):
        calls.append(argv)
        if "inspect" in argv:
            return subprocess.CompletedProcess(argv, 0, f'"sha256:abc"\t["node", "cli.js"]\t{binds}\n', "")
        if argv[1] == "rm":
            return subprocess.CompletedProcess(argv, 0, "", "")
        name = next(part for part in argv if part.startswith("--name=")).removeprefix(f"--name=agent-wiki-{AGENT}-")
        directory = secret_files.LEAD_ROOT + f"/{AGENT}/wiki-{name}"
        seen[name] = sorted(os.listdir(directory))
        code = (codes or {}).get(name, 0)
        return subprocess.CompletedProcess(argv, code, json.dumps(line) + "\n" if name == "consolidate" else "", "")
    return calls, seen, command


def go(setup, command):
    settings, deployment, _, mounts = setup
    published = []

    class Store:
        def put_object(self, **kwargs):
            published.append(json.loads(kwargs["Body"]))

    def mount(directory):
        mounts.write_text(mounts.read_text() + f"{secret_files.MEMORY_FS} {directory} {secret_files.MEMORY_FS} rw 0 0\n")

    def release(directory):
        mounts.write_text("".join(line + "\n" for line in mounts.read_text().splitlines()
                                  if line.split()[1] != str(directory)))

    status, line = wiki.run(settings=settings, agent=AGENT, deployment=deployment, command=command,
                            resolve=lambda name: f"value-of-{name}", mount=mount, release=release, s3=Store(),
                            build=lambda **kwargs: {"status": kwargs["status"]},
                            now=datetime(2026, 12, 27, 9, 23, tzinfo=timezone.utc), mounts=str(mounts),
                            identity=lambda _: (os.getuid(), os.getgid()))
    return status, line, published


def runs(calls):
    return [argv for argv in calls if argv[1] == "run"]


def test_the_deploy_key_reaches_only_the_git_steps_never_the_step_that_calls_the_model(setup):
    """The model step gets the router key alone; the key and pinned host keys go only to the two git steps."""
    _, _, config, mounts = setup
    calls, seen, command = runner(config, mounts)
    status, line, published = go(setup, command)
    assert (status, line["outcome"], published) == (0, "ok", [{"status": "ok"}])
    assert seen == {"sync": ["KNOWN_HOSTS", "WIKI_DEPLOY_KEY"], "consolidate": ["ROUTER_KEY"],
                    "push": ["KNOWN_HOSTS", "WIKI_DEPLOY_KEY"]}
    sync, merge, push = runs(calls)
    assert sync[sync.index("sha256:abc") + 3:] == ["sync", "/var/lib/agent/wiki.git", WIKI.remote]
    assert merge[-6:] == ["wiki", "consolidate", "--config", "/etc/agent/config.json", "--run-id",
                          "2026-12-27T09:23:00Z"]
    # Only the git steps know how to use a key, and trust no host key but the pinned ones.
    assert not any(part.startswith("--env=GIT_SSH_COMMAND") for part in merge)
    assert any("StrictHostKeyChecking=yes" in part for part in sync)
    # Every live mount but the live credentials, with its own write flag.
    for argv in (sync, merge, push):
        assert "--volume=/srv/state:/var/lib/agent:rw" in argv and "--volume=/srv/role:/etc/agent/role:ro" in argv
        assert not any(part.startswith("--volume=/run/live-credentials") for part in argv)
    assert not os.path.exists(secret_files.LEAD_ROOT + f"/{AGENT}/wiki-sync")


def test_a_remote_that_moved_apart_from_the_mirror_is_refused_before_any_model_call(setup):
    _, _, config, mounts = setup
    calls, _, command = runner(config, mounts, codes={"sync": wiki.DIVERGED})
    status, line, published = go(setup, command)
    assert (status, line["reason"], published, len(runs(calls))) == (1, "wiki_mirror_diverged", [], 1)


def test_a_failed_consolidation_still_pushes_what_the_mirror_already_holds(setup):
    """Last night's commit that its push missed goes out, and the failure still pages with Agens's own line."""
    _, _, config, mounts = setup
    calls, _, command = runner(config, mounts, codes={"consolidate": 1}, finished={"status": "failed"})
    status, line, _ = go(setup, command)
    assert (status, line["reason"], line["agens"]["status"]) == (1, "wiki_consolidate_failed", "failed")
    assert len(runs(calls)) == 3


def test_notes_waiting_past_the_limit_turn_the_record_to_attention(setup):
    _, _, config, mounts = setup
    _, _, command = runner(config, mounts, finished={"oldest_pending_seconds": WIKI.stale_after_s + 1})
    status, line, published = go(setup, command)
    assert (status, line["status"], published) == (0, "attention", [{"status": "attention"}])


@pytest.mark.parametrize("paths", [
    {"repo_path": "/elsewhere/wiki", "inbox_path": "/var/lib/agent/notes"},
    {"repo_path": "/var/lib/agent/wiki.git", "inbox_path": "/var/lib/agent/notes"},
    {"repo_path": "/var/lib/agent/../wiki", "inbox_path": "/var/lib/agent/notes"},
    {"repo_path": "/var/lib/agent/wiki"},
])
def test_a_working_copy_or_inbox_outside_the_state_folder_or_in_the_mirror_is_refused(paths):
    with pytest.raises(wiki.Refused, match="wiki_paths_refused"):
        wiki.wiki_paths({"wiki": paths}, "/var/lib/agent")


def test_the_night_s_unit_runs_on_its_timer_and_cleans_up_after_a_killed_run():
    units = dict(render.wiki_units(9, agent=AGENT, python="/usr/bin/python3", config="--config /etc/x.yaml",
                                   path="PATH=/usr/bin", failure_page="/usr/bin/page", registry="/etc/r",
                                   limits=Memory(high="96M", max="128M")))
    service, timer = units[f"agent-wiki-{AGENT}.service"], units[f"agent-wiki-{AGENT}.timer"]
    assert f"-m krepis.agent_slot.wiki --config /etc/x.yaml --agent {AGENT} --cleanup" in service
    assert f"/usr/bin/page wiki --config /etc/x.yaml --agent {AGENT}" in service
    assert f"TimeoutStartSec={wiki.UNIT_LIMIT_S}" in service and "OnCalendar=*-*-* 09:23:00 UTC" in timer
