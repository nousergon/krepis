from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone

import pytest

from krepis.agent_slot import context, lead, live, render, secret_files, wiki
from krepis.agent_slot.settings import OwnPageSettings, Settings, WikiSettings
from krepis.unit_memory import Memory

AGENT = "assistant"
HOST = "github.com ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl"
WIKI = WikiSettings(remote="git@github.com:example/wiki.git", key_repo="/srv/wiki-key-host",
                    key="/example/wiki-deploy-key", known_hosts=[HOST], secrets={"ROUTER_KEY": "/example/router-key"})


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
        health_fresh_seconds=60, wiki=WIKI.model_copy(update={"key_repo": str(tmp_path / "wiki-key")}))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"wiki": {"repo_path": "/var/lib/agent/wiki", "inbox_path": "/var/lib/agent/notes"}}))
    mounts = tmp_path / "mounts"
    mounts.write_text("none / ext4 rw 0 0\n")
    return settings, deployment, config, mounts


def runner(config, mounts, codes=None, finished=None, errors=None, pushed="", shown=""):
    """A podman stand-in: the live container's mounts, then each step's exit code; it records what each step saw."""
    binds = json.dumps([{"Destination": "/var/lib/agent", "Source": "/srv/state", "RW": True},
                        {"Destination": "/etc/agent/config.json", "Source": str(config), "RW": False},
                        {"Destination": "/etc/agent/role", "Source": "/srv/role", "RW": False},
                        {"Destination": secret_files.MOUNT, "Source": "/run/live-credentials", "RW": False}])
    calls, seen = [], {}
    line = {"event": "wiki_consolidate_finished", "status": "merged", "commits": 1, "pending_notes": 0,
            "oldest_pending_seconds": 0, **(finished or {})}
    line = {key: value for key, value in line.items() if value is not ...}  # ... drops a field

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
        out = {"consolidate": json.dumps(line) + "\n",
               "publish": json.dumps({"event": "reports_publish_finished", "published": 2}) + "\n",
               "push": pushed, "snapshot": shown}.get(name, "")
        return subprocess.CompletedProcess(argv, code, out, (errors or {}).get(name, ""))
    return calls, seen, command


def go(setup, command, hour=9, snapshot=False):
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
                            now=datetime(2026, 12, 27, hour, 23, tzinfo=timezone.utc), mounts=str(mounts),
                            identity=lambda _: (os.getuid(), os.getgid()), snapshot=snapshot)
    return status, line, published


def runs(calls):
    return [argv for argv in calls if argv[1] == "run"]


def test_the_deploy_key_reaches_only_the_git_steps_never_the_step_that_calls_the_model(setup):
    """The model step gets the router key alone; the key and pinned host keys go only to the two git steps."""
    _, _, config, mounts = setup
    calls, seen, command = runner(config, mounts)
    status, line, published = go(setup, command)
    assert (status, line["outcome"], published) == (0, "ok", [{"status": "ok"}])
    assert seen == {"sync": ["KNOWN_HOSTS", "WIKI_DEPLOY_KEY"], "refresh": [], "consolidate": ["ROUTER_KEY"],
                    "push": ["KNOWN_HOSTS", "WIKI_DEPLOY_KEY"]}
    sync, _, merge, push = runs(calls)
    assert sync[sync.index("sha256:abc") + 3:] == ["sync", wiki.KEY_REPO_MOUNT, WIKI.remote]
    assert merge[-6:] == ["wiki", "consolidate", "--config", "/etc/agent/config.json", "--run-id",
                          "2026-12-27T09:23:00Z"]
    # Only the git steps know how to use a key, and trust no host key but the pinned ones.
    assert not any(part.startswith("--env=GIT_SSH_COMMAND") for part in merge)
    assert any("StrictHostKeyChecking=yes" in part for part in sync)
    # Every live mount but the live credentials, with its own write flag.
    volumes = [[part.split(":", 1)[1] for part in argv if part.startswith("--volume=")] for argv in (sync, merge, push)]
    # The key steps see the key repository and, to push, the mirror read-only: never the state folder or the role.
    assert volumes[0] == [f"{wiki.KEY_REPO_MOUNT}:rw", f"{lead.LEAD_MOUNT}:ro"]
    assert volumes[2] == [f"{wiki.KEY_REPO_MOUNT}:rw", "/var/lib/agent/wiki.git:ro", f"{lead.LEAD_MOUNT}:ro"]
    # The model step sees every live mount but the live credentials, and the key repository read-only.
    assert "/var/lib/agent:rw" in volumes[1] and "/etc/agent/role:ro" in volumes[1]
    assert f"{wiki.KEY_REPO_MOUNT}:ro" in volumes[1] and not any("live-credentials" in part for part in merge)
    assert not os.path.exists(secret_files.LEAD_ROOT + f"/{AGENT}/wiki-sync")


def test_a_remote_that_moved_apart_from_the_mirror_is_refused_before_any_model_call(setup):
    _, _, config, mounts = setup
    calls, _, command = runner(config, mounts, codes={"sync": wiki.DIVERGED})
    status, line, published = go(setup, command)
    assert (status, line["reason"], published, len(runs(calls))) == (1, "wiki_mirror_diverged", [], 1)


@pytest.mark.parametrize("step", ["sync", "push"])
def test_a_failed_git_step_names_git_s_own_error_in_the_journal_but_never_in_the_envelope(setup, step):
    """A git step that exits 128 says why (a refused key, a missing branch) without a rerun by hand."""
    _, _, config, mounts = setup
    said = "git@github.com: Permission denied (publickey).\nfatal: Could not read from remote repository.\n"
    _, _, command = runner(config, mounts, codes={step: 128}, errors={step: said})
    status, line, published = go(setup, command)
    assert (status, line["reason"], line["exit_code"]) == (1, f"wiki_{step}_failed", 128)
    assert line["git_error"] == ("git@github.com: Permission denied (publickey). | "
                                 "fatal: Could not read from remote repository.")
    assert all("Permission" not in json.dumps(envelope) for envelope in published)


def test_a_failed_consolidation_still_pushes_what_the_mirror_already_holds(setup):
    """Last night's commit that its push missed goes out, and the failure still pages with Agens's own line."""
    _, _, config, mounts = setup
    calls, _, command = runner(config, mounts, codes={"consolidate": 1}, finished={"status": "failed"})
    status, line, _ = go(setup, command)
    assert (status, line["reason"], line["agens"]["status"]) == (1, "wiki_consolidate_failed", "failed")
    assert len(runs(calls)) == 4


def test_notes_waiting_past_the_limit_turn_the_record_to_attention_and_page(setup):
    _, _, config, mounts = setup
    _, _, command = runner(config, mounts, finished={"oldest_pending_seconds": WIKI.stale_after_s + 1})
    status, line, published = go(setup, command)
    # The record says attention, and the run fails so the stop hook pages: a backlog waits for a person.
    assert (status, line["reason"], published) == (1, "wiki_notes_stale", [{"status": "attention"}])


@pytest.mark.parametrize("paths", [
    {"repo_path": "/elsewhere/wiki", "inbox_path": "/var/lib/agent/notes"},
    {"repo_path": "/var/lib/agent/wiki.git", "inbox_path": "/var/lib/agent/notes"},
    {"repo_path": "/var/lib/agent/../wiki", "inbox_path": "/var/lib/agent/notes"},
    {"repo_path": "/var/lib/agent/wiki"},
])
def test_a_working_copy_or_inbox_outside_the_state_folder_or_in_the_mirror_is_refused(paths):
    with pytest.raises(wiki.Refused, match="wiki_paths_refused"):
        wiki.wiki_paths({"wiki": paths}, "/var/lib/agent")


def test_reports_publish_every_hour_with_no_credentials(setup):
    """Reports linked in Slack must resolve within the hour; the publish step never holds the router or deploy key."""
    _, _, config, mounts = setup
    config.write_text(json.dumps({"wiki": {"repo_path": "/var/lib/agent/wiki", "inbox_path": "/var/lib/agent/notes"},
                                  "reports": {"outbox_path": "/var/lib/agent/reports-outbox"}}))
    calls, seen, command = runner(config, mounts)
    status, line, published = go(setup, command, hour=10)
    assert (status, line["mode"], line["published"], published) == (0, "hourly", 2, [])
    assert seen == {"sync": ["KNOWN_HOSTS", "WIKI_DEPLOY_KEY"], "refresh": [], "publish": [],
                    "push": ["KNOWN_HOSTS", "WIKI_DEPLOY_KEY"]}
    assert runs(calls)[2][-6:-2] == ["wiki", "publish-reports", "--config", "/etc/agent/config.json"]
    # In the consolidation hour both run, publish first; a failed publish still lets the push carry what is ready.
    calls, seen, command = runner(config, mounts, codes={"publish": 1})
    status, line, _ = go(setup, command)
    assert (status, line["reason"], list(seen)) == (
        1, "wiki_publish_failed", ["sync", "refresh", "publish", "consolidate", "push"])


@pytest.fixture
def paged(setup):
    """An agent that keeps a page of its own."""
    settings, deployment, config, mounts = setup
    config.write_text(json.dumps({"wiki": {"repo_path": "/var/lib/agent/wiki", "inbox_path": "/var/lib/agent/notes",
                                           "secret_scan_config": "/etc/agent/role/rules.toml"},
                                  "bash": {"workdir": "/var/lib/agent/work"}}))
    own = deployment.wiki.model_copy(update={"own_page": OwnPageSettings(stale_after_days=8)})
    return settings, deployment.model_copy(update={"wiki": own}), config, mounts


def test_an_own_page_is_published_without_a_credential_and_a_refused_one_pages_by_its_own_name(paged):
    calls, seen, command = runner(*paged[2:], codes={"page": 1})
    status, line, _ = go(paged, command, hour=10)
    assert (status, line["reason"], seen["page"]) == (1, "wiki_page_refused", [])
    page = next(argv for argv in runs(calls) if "publish-expert" in argv)
    assert page[page.index(wiki.SEND) + 2] == f"/var/lib/agent/work/{wiki.PAGE}"


@pytest.mark.parametrize("step", ["refresh", "page"])
def test_a_step_that_hangs_still_lets_the_push_send_what_an_earlier_run_left_behind(paged, step):
    calls, _, inner = runner(*paged[2:])

    def command(argv, *, timeout):
        done = inner(argv, timeout=timeout)
        if f"--name=agent-wiki-{AGENT}-{step}" in argv:
            raise subprocess.TimeoutExpired(argv, timeout)
        return done
    status, line, _ = go(paged, command, hour=10)
    assert (status, line["reason"], line["exit_code"]) == (
        1, {"refresh": "wiki_refresh_failed", "page": "wiki_page_refused"}[step], 124)
    assert wiki.PUSH in runs(calls)[-1]


@pytest.mark.parametrize(("pushed", "fresh"), [
    ("", False), ("2026-12-19\n", True), ("2026-12-18\n", False), ("2027-06-01\n", False), ("2026-12-28\n", True)])
def test_an_own_page_not_refreshed_in_time_turns_the_night_s_record_to_attention(paged, pushed, fresh):
    """A job that runs well but leaves no page would otherwise read as healthy for ever."""
    _, _, command = runner(*paged[2:], pushed=pushed)
    status, line, stored = go(paged, command)
    assert (status, line.get("reason"), stored) == (
        int(not fresh), None if fresh else "wiki_page_stale", [{"status": "ok" if fresh else "attention"}])


def test_an_own_page_is_published_until_the_wiki_has_it_and_never_over_a_person_s_edit(tmp_path):
    """Real git: published again every hour, an old file would undo a person's edit of the page."""
    page, repo, own = tmp_path / "index.md", tmp_path / "wiki", "experts/gen/index.md"

    def git(*argv):
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=x", "-c", "user.email=x@example.com", *argv], check=True)

    def send(text, script="exit 7"):
        page.write_text(text)
        return subprocess.run(["sh", "-c", wiki.SEND, "page", str(page), str(repo / ".git"), own, "sh", "-c", script,
                               "agens"], check=False).returncode

    (repo / own).parent.mkdir(parents=True)
    git("init", "-q", "-b", "main")
    git("commit", "-q", "--allow-empty", "-m", "one")
    assert subprocess.run(["sh", "-c", wiki.SEND, "page", str(page), str(repo / ".git"), own, "false"],
                          check=False).returncode == 0  # no page waits
    first = "# Gen\nLast checked: 2026-12-29\n"
    assert [send(first), send(first), send("")] == [7, 7, 7]  # refused, or lost before the push, it is tried again
    (repo / own).write_text(first + "A person's edit\n")
    git("add", ".")
    git("commit", "-qm", "two")
    assert send(first) == 0
    assert send("# Gen\nNo date\n") == 7  # Agens refuses it, so the run fails
    # Agens gets the text that was compared, whatever the agent writes meanwhile.
    assert send("# Gen\nLast checked: 2027-01-01\n", f'printf old > {page}; grep -q 2027-01-01 "$2"') == 0


@pytest.fixture
def show(tmp_path):
    """The snapshot step's script on a real key repository, with a scanner that refuses the word SECRET."""
    tools, work, key = tmp_path / "tools", tmp_path / "work", tmp_path / "wiki-key" / "wiki.git"
    tools.mkdir()
    (tools / "gitleaks").write_text('#!/bin/sh\nfor last; do :; done\n! grep -rq SECRET "$last" || exit 4\n')
    (tools / "gitleaks").chmod(0o755)
    subprocess.run(["git", "init", "-q", "-b", "main", str(work)], check=True)

    def shown(pages):
        for path, text in pages.items():
            (work / path).parent.mkdir(parents=True, exist_ok=True)
            (work / path).write_text(text)
        for argv in (["add", "."], ["-c", "user.name=person", "-c", "user.email=x@example.com", "commit", "-qm", "x"],
                     ["push", "-q", str(key), "main"]):
            if argv[0] == "push" and not key.exists():
                argv = ["clone", "-q", "--bare", str(work), str(key)]
            subprocess.run(["git", *([] if argv[0] == "clone" else ["-C", str(work)]), *argv], check=True)
        done = subprocess.run(["sh", "-c", wiki.SHOW, "snapshot", str(key.parent), "rules.toml"], check=False,
                              capture_output=True, text=True,
                              env={**os.environ, "PATH": f"{tools}:{os.environ['PATH']}"})
        return done.returncode, done.stdout, subprocess.run(
            ["git", "-C", str(work), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    return shown


def test_snapshot_reads_hand_merged_page_and_keeps_every_page_whole(setup, show):
    """A page that a person merged shows within the hour, and text between two rules is not taken for front matter."""
    code, shown, commit = show({
        "index.md": '---\nname: index\ndescription: "Read: first"\nupdated: 2026-12-28\n---\nPages\n',
        "rules.md": "---\nJust text\n---\nMore\n", "experts/gen/index.md": "# Gen\n",
        "experts/gen/deep/no.md": "no", "notes.txt": "no", ".gitattributes": "rules.md export-ignore\n"})
    calls, seen, command = runner(*setup[2:], shown=shown)
    status, line, stored = go(setup, command, hour=10, snapshot=True)
    assert (code, status, line["snapshot"]) == (0, 0, {"outcome": "ok", "commit": commit, "pages": 3})
    assert (seen["snapshot"], stored[0]["schema"], stored[0]["commit"]) == ([], 1, commit)
    assert stored[0]["generated_at"] == "2026-12-27T10:23:00+00:00"
    assert stored[0]["pages"] == [
        {"path": "experts/gen/index.md", "name": "experts/gen/index.md", "description": "", "updated": "",
         "body": "# Gen\n"},
        {"path": "index.md", "name": "index", "description": "Read: first", "updated": "2026-12-28", "body": "Pages\n"},
        {"path": "rules.md", "name": "rules.md", "description": "", "updated": "",
         "body": "---\nJust text\n---\nMore\n"}]
    assert not any("snapshot" in argv for argv in runs(calls)[:-1])


@pytest.mark.parametrize(("head", "kept"), [
    ("", False), ("{}\n", False), ("# a comment\n", False), ("name: a\n", False), ("Text\n", True), ("- a\n", True),
    ("a: b: c\n", True), ("[]\n", True), ("false\n", True), ("0\n", True), ("''\n", True)])
def test_front_matter_never_shows_in_the_body_and_text_is_never_taken_for_it(head, kept):
    text = f"---\n{head}---\nBody\n"
    assert wiki.wiki_page("a.md", text)["body"] == (text if kept else "Body\n")


def test_a_front_matter_value_is_shown_as_written():
    page = wiki.wiki_page("a.md", "---\nname: 0\ndescription: false\nupdated: 2026-13-45\n---\nBody\n")
    assert page == {"path": "a.md", "name": "0", "description": "false", "updated": "2026-13-45", "body": "Body\n"}


def test_snapshot_scan_refuses_secret_and_keeps_the_stored_copy(setup, show):
    """A page can't exempt itself: the wiki's own ignore file is removed before the scan."""
    code, shown, _ = show({"index.md": "SECRET", ".gitleaksignore": "index.md"})
    assert (code, wiki.SCAN_REFUSED) == (4, 4)
    _, _, command = runner(*setup[2:], codes={"snapshot": code}, shown=shown)
    status, line, stored = go(setup, command, hour=10, snapshot=True)
    assert (status, line["reason"], stored) == (1, "wiki_snapshot_refused", [])


def test_an_unreadable_snapshot_fails_the_run_and_never_hides_an_earlier_failure(setup):
    _, _, command = runner(*setup[2:], shown="cut off")
    assert go(setup, command, hour=10, snapshot=True)[1]["reason"] == "wiki_snapshot_failed"
    _, _, command = runner(*setup[2:], codes={"consolidate": 1}, shown="cut off")
    _, line, _ = go(setup, command, snapshot=True)
    assert (line["reason"], line["snapshot"]["outcome"]) == ("wiki_consolidate_failed", "wiki_snapshot_failed")


def test_the_night_s_unit_runs_on_its_timer_and_cleans_up_after_a_killed_run():
    units = dict(render.wiki_units(53, agent=AGENT, python="/usr/bin/python3", config="--config /etc/x.yaml",
                                   path="PATH=/usr/bin", failure_page="/usr/bin/page", registry="/etc/r",
                                   limits=Memory(high="96M", max="128M")))
    service, timer = units[f"agent-wiki-{AGENT}.service"], units[f"agent-wiki-{AGENT}.timer"]
    assert f"-m krepis.agent_slot.wiki --config /etc/x.yaml --agent {AGENT} --cleanup" in service
    assert f"/usr/bin/page wiki --config /etc/x.yaml --agent {AGENT}" in service
    assert f"TimeoutStartSec={wiki.UNIT_LIMIT_S}" in service and "OnCalendar=*-*-* *:53:00 UTC" in timer


def test_a_key_repository_inside_a_live_mount_is_refused(setup):
    settings, deployment, config, mounts = setup
    inside = deployment.model_copy(update={"wiki": WIKI.model_copy(update={"key_repo": "/srv/state/key"})})
    calls, _, command = runner(config, mounts)
    status, line, _ = go((settings, inside, config, mounts), command)
    assert (status, line["reason"], runs(calls)) == (1, "wiki_key_repo_refused", [])


def test_the_scripts_carry_a_night_s_commit_to_the_remote_and_never_run_the_mirror_s_hooks(tmp_path):
    """Real git: an unfinished first clone is redone, the model side's commit reaches the remote, a hook planted
    in the model-writable mirror never runs in a key step, another agent's push is merged with, and only a
    conflicting edit is refused."""
    def git(*args):
        return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()

    def sh(script, *args):
        return subprocess.run(["sh", "-c", script, "step", *args], capture_output=True, text=True,
                              env={**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_COUNT": "1",
                                   "GIT_CONFIG_KEY_0": "core.hooksPath", "GIT_CONFIG_VALUE_0": "/dev/null"}, check=False).returncode

    who = ["-c", "user.name=a", "-c", "user.email=a@example.com"]
    remote, seed, key, state = tmp_path / "remote.git", tmp_path / "seed", tmp_path / "key", tmp_path / "state"
    git("init", "-q", "--bare", "-b", "main", str(remote))
    git("clone", "-q", str(remote), str(seed))
    (seed / "index.md").write_text("one\n")
    git("-C", str(seed), "add", ".")
    git("-C", str(seed), *who, "commit", "-qm", "one")
    git("-C", str(seed), "push", "-q", "origin", "main")
    (key / "wiki.git").mkdir(parents=True)  # a first clone that never finished
    state.mkdir()
    mirror, work = state / "wiki.git", state / "wiki"
    assert sh(wiki.SYNC, str(key), str(remote)) == 0
    assert sh(wiki.MERGE, str(key), str(mirror), str(work), "true") == 0
    git("-C", str(work), *who, "commit", "-q", "--allow-empty", "-m", "two")
    git("-C", str(work), "push", "-q", "origin", "main")
    marker = tmp_path / "hook-ran"
    for hook in ("pre-push", "reference-transaction", "post-update"):
        (mirror / "hooks" / hook).write_text(f"#!/bin/sh\ntouch {marker}\n")
        (mirror / "hooks" / hook).chmod(0o755)
    assert sh(wiki.PUSH, str(key), str(mirror), str(remote), "experts/gen/index.md") == 0
    assert git("--git-dir", str(remote), "log", "--format=%s", "main").split() == ["two", "one"]
    assert not marker.exists()
    # Another agent pushes to the same wiki between this agent's sync and push: the push merges the two and goes out,
    # and the mirror follows the merged history at the next run, with no person.
    git("-C", str(seed), "pull", "-q")
    (seed / "other.md").write_text("other agent\n")
    git("-C", str(seed), "add", ".")
    git("-C", str(seed), *who, "commit", "-qm", "other")
    git("-C", str(seed), "push", "-q", "origin", "main")
    (work / "mine.md").write_text("mine\n")
    git("-C", str(work), "add", ".")
    git("-C", str(work), *who, "commit", "-qm", "mine")
    git("-C", str(work), "push", "-q", "origin", "main")
    assert sh(wiki.PUSH, str(key), str(mirror), str(remote), "experts/gen/index.md") == 0
    assert set(git("--git-dir", str(remote), "log", "--format=%s", "main").splitlines()) == {
        "Merge the wiki's main", "mine", "other", "two", "one"}
    assert sh(wiki.SYNC, str(key), str(remote)) == 0
    assert sh(wiki.MERGE, str(key), str(mirror), str(work), "true") == 0
    assert git("--git-dir", str(mirror), "rev-parse", "main") == git("--git-dir", str(remote), "rev-parse", "main")
    # The push says how old the agent's own page in the wiki is.
    git("-C", str(seed), "pull", "-q")
    (seed / "experts" / "gen").mkdir(parents=True)
    (seed / "experts" / "gen" / "index.md").write_text("# Gen\nLast checked: 2026-12-29\n")
    git("-C", str(seed), "add", ".")
    git("-C", str(seed), *who, "commit", "-qm", "page")
    git("-C", str(seed), "push", "-q", "origin", "main")
    done = subprocess.run(["sh", "-c", wiki.PUSH, "push", str(key), str(mirror), str(remote), "experts/gen/index.md"],
                          check=True, capture_output=True, text=True)
    assert done.stdout == "2026-12-29\n"
    # Edits on nearby lines, and the same item added once nested and once top level: both edits are kept, and a rerun
    # with the same tips changes nothing (a patch replay would drop one or fail the next run).
    git("-C", str(seed), "pull", "-q")
    (seed / "list.md").write_text("a\nb\nc\nd\n")
    git("-C", str(seed), "add", ".")
    git("-C", str(seed), *who, "commit", "-qm", "list")
    git("-C", str(seed), "push", "-q", "origin", "main")
    assert sh(wiki.SYNC, str(key), str(remote)) == 0
    assert sh(wiki.MERGE, str(key), str(mirror), str(work), "true") == 0
    git("-C", str(work), "fetch", "-q")
    git("-C", str(work), "reset", "-q", "--hard", "origin/main")
    (seed / "list.md").write_text("a\n- x\nb\nc\nd\n")
    git("-C", str(seed), *who, "commit", "-qam", "theirs near")
    git("-C", str(seed), "push", "-q", "origin", "main")
    (work / "list.md").write_text("a\nb\nc\n  - x\nd\n")
    git("-C", str(work), *who, "commit", "-qam", "ours near")
    git("-C", str(work), "push", "-q", "origin", "main")
    assert sh(wiki.PUSH, str(key), str(mirror), str(remote), "experts/gen/index.md") == 0
    assert git("--git-dir", str(remote), "show", "main:list.md") == "a\n- x\nb\nc\n  - x\nd"
    tip = git("--git-dir", str(remote), "rev-parse", "main")
    assert sh(wiki.PUSH, str(key), str(mirror), str(remote), "experts/gen/index.md") == 0
    assert git("--git-dir", str(remote), "rev-parse", "main") == tip
    assert sh(wiki.SYNC, str(key), str(remote)) == 0
    assert sh(wiki.MERGE, str(key), str(mirror), str(work), "true") == 0
    # Two agents editing the same lines is the one case a person settles.
    git("-C", str(seed), "pull", "-q")
    (seed / "index.md").write_text("theirs\n")
    git("-C", str(seed), *who, "commit", "-qam", "theirs")
    git("-C", str(seed), "push", "-q", "origin", "main")
    git("-C", str(work), "fetch", "-q")
    git("-C", str(work), "reset", "-q", "--hard", "origin/main")
    (work / "index.md").write_text("ours\n")
    git("-C", str(work), *who, "commit", "-qam", "ours")
    git("-C", str(work), "push", "-q", "origin", "main")
    assert sh(wiki.PUSH, str(key), str(mirror), str(remote), "experts/gen/index.md") == wiki.DIVERGED


@pytest.mark.parametrize("finished", [{"oldest_pending_seconds": "soon"}, {"oldest_pending_seconds": ...}])
def test_an_unreadable_consolidation_result_fails_instead_of_reading_as_healthy(setup, finished):
    _, _, config, mounts = setup
    _, _, command = runner(config, mounts, finished=finished)
    status, line, published = go(setup, command)
    assert (status, line["reason"], published) == (1, "wiki_result_unread", [])


def test_a_key_repository_reached_through_a_symlink_into_a_live_mount_is_refused(setup, tmp_path):
    settings, deployment, config, mounts = setup
    os.symlink("/srv/state", tmp_path / "detour")
    inside = deployment.model_copy(update={"wiki": WIKI.model_copy(update={"key_repo": str(tmp_path / "detour/key")})})
    calls, _, command = runner(config, mounts)
    status, line, _ = go((settings, inside, config, mounts), command)
    assert (status, line["reason"], runs(calls)) == (1, "wiki_key_repo_refused", [])
