"""Consolidate an agent's wiki notes once a night (live `wiki`), with the push key never beside the model.

The rendered `agent-wiki-<agent>.service` runs this on its timer. Agens's `wiki consolidate` calls the model, then
scans, commits and pushes. Its clone's upstream is a bare mirror in the agent's state directory, not the wiki's
remote, so that command needs no key. One run makes three short-lived containers from the live image, in order:

1. `sync`, git only, with the deploy key: the first run clones the mirror. Every run fetches the remote's main and
   moves the mirror's main to it, unless the mirror holds commits the remote does not. Those are last night's,
   pushed in step 3. A remote that moved apart from the mirror is refused (`wiki_mirror_diverged`).
2. `consolidate`, with no key and only the credentials `wiki.secrets` names (the router key): the first run clones
   the working copy from the mirror, then runs `agens wiki consolidate`, which pushes to the mirror.
3. `push`, git only, with the deploy key: pushes the mirror's main to the remote with a normal push. It runs after
   step 1 succeeds, whatever step 2 did, so a commit a failed push left in the mirror goes out the next night.

Steps 1 and 3 run git and nothing that calls a model. Step 2 never mounts the key. The credentials sit on a per-run
ramfs, written before and removed after each step whatever the outcome; the unit's stop hook removes them after a
killed run. SSH trusts only the host keys in `wiki.known_hosts`.

Success publishes the run's record: `ok`, or `attention` when Agens reports notes pending longer than
`wiki.stale_after_s`. A failure prints one structured line with a fixed reason and exits non-zero, and the unit's
`failure_page` stop hook pages. Standards considered: a GitHub App token over HTTPS (the wiki's main takes direct
pushes only from a deploy key) and Agens holding the key itself (the model step would run beside it)."""
from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from datetime import datetime, timezone
from functools import partial
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, cast

from krepis.safe_arguments import ArgumentParser

from . import lead, network, secret_files
from .job import agens_line

if TYPE_CHECKING:
    from . import slot
    from .image import Runner
    from .publish_agens_health import BuildEnvelope
    from .settings import LiveSettings, Settings

#: The bare mirror, relative to the agent's state directory.
MIRROR = "wiki.git"
#: The deploy key and known hosts file names on the step's ramfs.
KEY, KNOWN_HOSTS = "WIKI_DEPLOY_KEY", "KNOWN_HOSTS"
STEPS = ("sync", "consolidate", "push")
#: A git step talks to one remote; consolidation makes one model call per inbox.
GIT_TIMEOUT_S = 5 * 60
CONSOLIDATE_TIMEOUT_S = 30 * 60
UNIT_LIMIT_S = 2 * GIT_TIMEOUT_S + CONSOLIDATE_TIMEOUT_S + 4 * 60

# Each script takes its paths and remote as positional arguments, never spliced into the text.
SYNC = """set -eu
mirror=$1 remote=$2
[ -d "$mirror" ] || git clone --quiet --bare --single-branch --branch main "$remote" "$mirror"
git --git-dir="$mirror" fetch --quiet "$remote" +refs/heads/main:refs/remotes/origin/main
if git --git-dir="$mirror" merge-base --is-ancestor main origin/main; then
  git --git-dir="$mirror" update-ref refs/heads/main refs/remotes/origin/main
elif ! git --git-dir="$mirror" merge-base --is-ancestor origin/main main; then
  exit 3
fi"""
PUSH = """set -eu
git --git-dir="$1" push --quiet "$2" main:main"""
CLONE = """set -eu
[ -d "$2" ] || git clone --quiet --branch main "$1" "$2"
shift 2
exec "$@\""""
DIVERGED = 3


def check_id(agent: str) -> str:
    return f"agent-wiki-{agent}"


def unit(agent: str) -> str:
    return f"agent-wiki-{agent}"


def label(agent: str) -> str:
    return f"Agent {agent}: wiki consolidation"


def credential_dir(agent: str, step: str) -> Path:
    if step not in STEPS:
        raise ValueError("wiki step refused")
    return Path(secret_files.LEAD_ROOT) / agent / f"wiki-{step}"


def container(agent: str, step: str) -> str:
    if step not in STEPS:
        raise ValueError("wiki step refused")
    return f"agent-wiki-{agent}-{step}"


class Refused(Exception):
    def __init__(self, code: str, **detail: object) -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail


def ssh_command(mount: str) -> str:
    """Only the deploy key, only the pinned host keys: an unknown host key fails the step, it is never learned."""
    return " ".join(["ssh", "-i", f"{mount}/{KEY}", "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=yes",
                     "-o", f"UserKnownHostsFile={mount}/{KNOWN_HOSTS}", "-o", "BatchMode=yes"])


def wiki_paths(config: dict[str, object], state_dir: str) -> tuple[str, str]:
    """The working copy and inbox folder from the agent's Agens config, each inside the state directory, which is
    the only folder the step containers mount."""
    wiki = config.get("wiki")
    if not isinstance(wiki, dict):
        raise Refused("wiki_not_configured")
    entry = cast(dict[str, object], wiki)
    state = PurePosixPath(state_dir)
    paths: list[str] = []
    for key in ("repo_path", "inbox_path"):
        value = entry.get(key)
        path = PurePosixPath(value) if isinstance(value, str) else None
        if path is None or not path.is_absolute() or ".." in path.parts or state not in path.parents \
                or path == state / MIRROR or state / MIRROR in path.parents:
            raise Refused("wiki_paths_refused", key=key)
        paths.append(str(path))
    return paths[0], paths[1]


def run(*, settings: Settings, agent: str, deployment: LiveSettings, command: Runner,
        resolve: Callable[[str], str], mount: Callable[[Path], None], release: Callable[[Path], None],
        s3: slot.ObjectStore, build: BuildEnvelope, now: datetime, mounts: str = "/proc/self/mounts",
        identity: Callable[[str], tuple[int, int]] | None = None) -> tuple[int, dict[str, object]]:
    """One night's run: its exit status and the structured line `main` prints."""
    wiki = deployment.wiki
    event: dict[str, object] = {"event": "agent_wiki", "agent": agent, "check_id": check_id(agent)}

    def failed(reason: str, **detail: object) -> tuple[int, dict[str, object]]:
        return 1, {**event, "outcome": "error", "reason": reason, **detail}

    if wiki is None:
        return failed("wiki_not_configured")
    live = lead.live_container(settings, deployment, command)
    if live is None:
        return failed("container_not_running")
    image, entrypoint, mounts_seen = live
    state_dir = str(Path(deployment.state).parent)
    sources = {destination: source for destination, (source, _) in mounts_seen.items()}
    # Every mount of the live container (config, role and prompt files, state) but its credentials: Agens reads
    # its pinned prompt and scan rules where the live container does.
    volumes = [f"--volume={source}:{destination}:{'rw' if writable else 'ro'}"
               for destination, (source, writable) in sorted(mounts_seen.items())
               if destination != secret_files.MOUNT]
    try:
        config = cast(object, json.loads(Path(sources[deployment.config_target]).read_text(encoding="utf-8")))
        repo_path, _ = wiki_paths(cast(dict[str, object], config) if isinstance(config, dict) else {}, state_dir)
    except Refused as refused:
        return failed(refused.code, **refused.detail)
    except (OSError, ValueError):
        return failed("wiki_not_configured")
    uid, gid = (identity or lead.account)(deployment.account)
    mirror = f"{state_dir}/{MIRROR}"
    run_id = now.strftime("%Y-%m-%dT%H:%M:%SZ")

    def step(name: str, secrets: dict[str, str], argv_tail: list[str], timeout: int,
             env: dict[str, str] | None = None, files: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        directory, box = credential_dir(agent, name), container(agent, name)
        if not lead.remove_container(command, settings.podman, box):
            raise Refused("stale_container", step=name)
        try:
            secret_files.write(directory, secrets, resolve, uid=uid, gid=gid, mounts=mounts, mount=mount,
                               files=files)
        except secret_files.Refused as error:
            left = secret_files.remove(directory, mounts=mounts, release=release)
            raise Refused("credentials_unavailable", step=name, detail="; ".join([str(error), *left])[:200]) from None
        try:
            argv = [settings.podman, "run", "--rm", f"--name={box}", f"--timeout={timeout}", "--pull=never",
                    f"--network={network.BRIDGE}", "--read-only", "--cap-drop=all",
                    "--security-opt=no-new-privileges",
                    f"--userns=auto:uidmapping={deployment.image_uid}:{uid}:1,gidmapping={deployment.image_uid}:{gid}:1",
                    *volumes, f"--volume={directory}:{lead.LEAD_MOUNT}:ro",
                    *(f"--env={k}={v}" for k, v in secret_files.file_bindings(list(secrets), lead.LEAD_MOUNT).items()),
                    *(f"--env={k}={v}" for k, v in sorted((env or {}).items())),
                    *argv_tail[:1], image, *argv_tail[1:]]
            try:
                return command(argv, timeout=timeout)
            except subprocess.TimeoutExpired:
                raise Refused("wiki_step_timeout", step=name) from None
        finally:
            cleanup = [] if lead.remove_container(command, settings.podman, box) else ["the container was not removed"]
            cleanup += secret_files.remove(directory, mounts=mounts, release=release)
            if cleanup:
                raise Refused("credential_cleanup_failed", step=name, detail="; ".join(cleanup)[:200])

    git_env = {"GIT_SSH_COMMAND": ssh_command(lead.LEAD_MOUNT), "HOME": "/tmp"}
    key = {KEY: wiki.key}
    hosts = {KNOWN_HOSTS: "".join(f"{line}\n" for line in wiki.known_hosts)}
    shell = ["--entrypoint=/bin/sh", "-c"]
    try:
        synced = step("sync", key, [*shell, SYNC, "sync", mirror, wiki.remote], GIT_TIMEOUT_S, git_env, hosts)
        if synced.returncode == DIVERGED:
            return failed("wiki_mirror_diverged")
        if synced.returncode != 0:
            return failed("wiki_sync_failed", exit_code=synced.returncode)
        merged = step("consolidate", wiki.secrets,
                      [*shell, CLONE, "consolidate", mirror, repo_path, *entrypoint, "wiki", "consolidate",
                       "--config", deployment.config_target, "--run-id", run_id], CONSOLIDATE_TIMEOUT_S,
                      {"HOME": "/tmp"})
        pushed = step("push", key, [*shell, PUSH, "push", mirror, wiki.remote], GIT_TIMEOUT_S, git_env, hosts)
    except Refused as refused:
        return failed(refused.code, **refused.detail)
    finished = agens_line(merged.stdout)
    if merged.returncode != 0:
        return failed("wiki_consolidate_failed", exit_code=merged.returncode, agens=finished)
    if pushed.returncode != 0:
        return failed("wiki_push_failed", exit_code=pushed.returncode)
    pending = finished.get("oldest_pending_seconds") if finished is not None else None
    age = pending if type(pending) is int else 0
    status = "attention" if age > wiki.stale_after_s else "ok"
    from .publish_agens_health import publish_envelope

    try:
        envelope = build(check_id=check_id(agent), label=label(agent), status=status,
                         summary=f"{label(agent)}: {'notes waiting past the limit' if status != 'ok' else 'done'}",
                         cadence_minutes=24 * 60,
                         findings=[{"key": "oldest_pending_seconds", "detail": str(age)}], now=now)
        publish_envelope(s3, settings, check_id(agent), envelope)
    except Exception as error:  # noqa: BLE001 - reported by reason code, never with its text
        return failed("publish_failed", error_type=type(error).__name__)
    return 0, {**event, "outcome": "ok", "status": status, "oldest_pending_seconds": age,
               "commits": finished.get("commits") if finished is not None else None}


def main(argv: list[str] | None = None, *, s3: slot.ObjectStore | None = None) -> int:
    from . import context as ctx
    from . import slot
    from .publish_agens_health import load_builder
    from .settings import Settings

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--agent", required=True)
    parser.add_argument("--cleanup", action="store_true",
                        help="the unit's stop hook: remove every step's container and credential ramfs")
    args = parser.parse_args(argv)
    settings, agents = Settings.load(args.config)
    if not ctx.AGENT.fullmatch(args.agent):
        parser.refuse("an agent name is required")
    if args.cleanup:
        failed: list[str] = []
        for name in STEPS:
            if not lead.remove_container(slot.run_command, settings.podman, container(args.agent, name)):
                failed.append(f"the {name} container was not removed")
            failed += secret_files.remove(credential_dir(args.agent, name),
                                          release=partial(secret_files.unmount, binary=settings.umount))
        print(json.dumps({"event": "agent_wiki_cleanup", "agent": args.agent,
                          "outcome": "failed" if failed else "ok", "reasons": failed}, sort_keys=True))
        return 1 if failed else 0
    deployment = agents.get(args.agent)
    if deployment is None or deployment.wiki is None:
        parser.refuse("a live agent with a wiki is required")
    status, line = run(settings=settings, agent=args.agent, deployment=deployment, command=slot.run_command,
                       resolve=partial(secret_files.ssm_secret, region=settings.region),
                       mount=partial(secret_files.mount_ramfs, binary=settings.mount),
                       release=partial(secret_files.unmount, binary=settings.umount),
                       s3=s3 or slot.s3_client(settings.region), build=load_builder(), now=datetime.now(timezone.utc))
    print(json.dumps(line, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
