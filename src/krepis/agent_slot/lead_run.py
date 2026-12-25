"""Start and finish an agent's API lead runs: the host half of `agens lead run`.

An API lead (a track whose `runner` is `api` in the agent's Agens config) works one item with the agent's own model,
inside the live container's sandbox, which holds no GitHub write credential. Its start leaves `start-<fire>.json`
in the agent's state folder under RUNS; after each successful `lead check`, `dispatch` claims every start file once
(an atomic rename) and starts `agent-lead-<agent>@run-<fire>`. That unit (`finish`) proves the live container
isolated first, then runs `agens lead run` in it and takes back the run's `<fire>.json` result and `<fire>.bundle`.
It checks them against the agent's own listed tracks, so a run can name no other repository and no branch but
`deepseek/lead-<track number>/<item>`, then has the operator's bot push the bundle and open the pull request.
The bot's alias answers only push and open for lead branches, so nothing here can merge."""
from __future__ import annotations

import base64
import json
import os
import re
import stat
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

from . import network

if TYPE_CHECKING:
    from .image import Runner
    from .settings import LeadBot

#: The run folder under the agent's state directory; the agent's `leads.run.out_path` must name it.
RUNS = "lead-runs"
#: The folder under the agent's state directory in which each run's sandbox gets its own folder.
WORK = "lead-work"
#: A fire id, as Agens writes it.
FIRE = re.compile(r"[0-9a-f]{16}")
#: The largest bundle the bot accepts.
MAX_BUNDLE = 4 << 20
MAX_RESULT = 128 << 10
#: Agens ends a run by `leads.run.timeout_s`, at most an hour; this is the backstop past it.
RUN_LIMIT_S = 3600 + 5 * 60
#: Run by `node` in the live container: the AWS variables and files it can see. Each must be absent.
AWS_PROBE = (
    "const fs=require('fs'),os=require('os');"
    "const env=Object.keys(process.env).filter(k=>k.startsWith('AWS_'));"
    "const files=[os.homedir()+'/.aws','/root/.aws','/etc/aws'].filter(p=>{try{fs.statSync(p);return true}"
    "catch{return false}});console.log(JSON.stringify({env,files}))"
)

Ask = Callable[[dict[str, object]], dict[str, object]]


class Refused(Exception):
    """A run step that failed, with its fixed reason code."""

    def __init__(self, code: str, **detail: object) -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail


def unit(agent: str, fire: str) -> str:
    return f"agent-lead-{agent}@run-{fire}.service"


def dispatch(folder: Path, agent: str, command: Runner) -> tuple[list[str], list[str]]:
    """Claim each start file once and start its run unit: the fires started, and why any was not."""
    started: list[str] = []
    failed: list[str] = []
    for path in sorted(folder.glob("start-*.json")) if folder.is_dir() else ():
        fire = path.name.removeprefix("start-").removesuffix(".json")
        if FIRE.fullmatch(fire) is None:
            failed.append("start_name_refused")
            continue
        try:
            # A second dispatcher finds the file gone: the rename is the claim.
            os.rename(path, folder / f"claimed-{fire}.json")
        except OSError:
            continue
        try:
            done = command(["systemctl", "start", "--no-block", unit(agent, fire)], timeout=60).returncode == 0
        except (OSError, subprocess.SubprocessError):
            done = False
        (started if done else failed).append(fire if done else f"run_unit_unstarted: {fire}")
    return started, failed


def _read(path: Path, limit: int) -> bytes:
    """A regular file of at most `limit` bytes, never through a link the run left in its place."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        raise Refused("lead_result_missing", file=path.name) from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise Refused("lead_result_refused", file=path.name)
        with os.fdopen(fd, "rb", closefd=False) as handle:
            return handle.read(limit + 1)
    finally:
        os.close(fd)


def isolated(command: Runner, *, podman: str, container: str, config: str) -> dict[str, object]:
    """Refuse unless the live container reaches no host address and no metadata service, and sees no AWS credential."""
    found = network.probe(command, podman=podman, container=container, config=config)
    if found.failed or found.degraded:
        raise Refused("isolation_unproven", failed=list(found.failed), degraded=list(found.degraded))
    try:
        seen = command([podman, "exec", container, "node", "-e", AWS_PROBE], timeout=network.EXEC_TIMEOUT_S)
        row = cast(dict[str, list[str]], json.loads(seen.stdout))
        env, files = list(row["env"]), list(row["files"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        raise Refused("isolation_unproven", degraded=["aws_probe_failed"]) from None
    if seen.returncode != 0:
        raise Refused("isolation_unproven", degraded=["aws_probe_failed"])
    if env or files:
        raise Refused("aws_credentials_visible", env=env, files=files)
    return {"probed": found.details.get("probed"), "aws_visible": 0}


def checked(result: dict[str, object], *, fire: str, claimed_track: str, tracks: list[dict[str, object]],
            owner: str) -> tuple[str, str, int]:
    """The repository name, branch and item a result may push, checked against the agent's listed API tracks."""
    track = result.get("track")
    item = result.get("item")
    if result.get("fire") != fire or track != claimed_track or type(item) is not int or item < 1 \
            or not isinstance(result.get("title"), str) or not isinstance(result.get("body"), str):
        raise Refused("lead_result_refused")
    listed = next((t for t in tracks if t.get("runner") == "api" and f"{t.get('repo')}#{t.get('number')}" == track),
                  None)
    if listed is None:
        raise Refused("track_not_listed")
    full, number = str(listed["repo"]), cast(int, listed["number"])
    repo_owner, _, repo = full.partition("/")
    if repo_owner != owner or not repo:
        raise Refused("lead_repo_refused")
    branch = f"deepseek/lead-{number}/{item}"
    if result.get("branch") != branch:
        raise Refused("lead_branch_refused")
    return repo, branch, item


def bundle_heads(command: Runner, path: Path) -> list[str]:
    """The refs a bundle carries (`git bundle list-heads`, which reads the file alone, in no repository)."""
    try:
        listed = command([network.tool("git"), "bundle", "list-heads", str(path)], timeout=60)
    except (OSError, subprocess.SubprocessError):
        raise Refused("lead_bundle_refused") from None
    if listed.returncode != 0:
        raise Refused("lead_bundle_refused")
    return [line.split()[1] for line in listed.stdout.splitlines() if len(line.split()) == 2]


def finish(*, agent: str, fire: str, command: Runner, podman: str, container: str, entrypoint: list[str],
           config_target: str, config_source: Path, folder: Path, bot: LeadBot | None, ask: Ask) -> dict[str, object]:
    """One API lead run, from its claimed start to its opened pull request: the outcome's fields. Raises Refused."""
    if bot is None:
        raise Refused("lead_bot_not_configured")
    try:
        claimed = cast(dict[str, object], json.loads(_read(folder / f"claimed-{fire}.json", MAX_RESULT)))
        agens = cast(dict[str, object], json.loads(config_source.read_text(encoding="utf-8")))
        leads = cast(dict[str, object], agens.get("leads") or {})
        tracks = cast(list[dict[str, object]], leads.get("tracks") or [])
        out_path = cast(dict[str, object], leads.get("run") or {}).get("out_path")
    except (Refused, OSError, ValueError, AttributeError):
        raise Refused("run_not_started") from None
    if not isinstance(out_path, str) or Path(out_path).name != RUNS:
        raise Refused("lead_out_path_refused")
    track = str(claimed.get("track"))
    proof = isolated(command, podman=podman, container=container, config=config_target)
    try:
        ran = command([podman, "exec", container, *entrypoint, "lead", "run", "--fire", fire,
                       "--config", config_target], timeout=RUN_LIMIT_S)
    except subprocess.TimeoutExpired:
        raise Refused("lead_timeout", **proof) from None
    if ran.returncode != 0:
        raise Refused("lead_failed", exit_code=ran.returncode, **proof)
    result = cast(dict[str, object], json.loads(_read(folder / f"{fire}.json", MAX_RESULT)))
    repo, branch, item = checked(result, fire=fire, claimed_track=track, tracks=tracks, owner=bot.owner)
    bundle = folder / f"{fire}.bundle"
    data = _read(bundle, MAX_BUNDLE)
    if bundle_heads(command, bundle) != [f"refs/heads/{branch}"]:
        raise Refused("lead_bundle_refused")
    pushed = ask({"action": "push", "repo": repo, "head": branch, "bundle": base64.b64encode(data).decode()})
    if pushed.get("outcome") != "ok":
        raise Refused("bot_push_failed", bot=pushed.get("reason"), **proof)
    body = f"{result['body']}\n\nCloses #{item}\n\nTrack lead run `{fire}` on {track}."
    opened = ask({"action": "open", "repo": repo, "head": branch, "title": str(result["title"]), "body": body})
    if opened.get("outcome") != "ok":
        raise Refused("bot_open_failed", bot=opened.get("reason"), **proof)
    for name in (f"{fire}.bundle", f"{fire}.json"):
        (folder / name).unlink(missing_ok=True)
    os.rename(folder / f"claimed-{fire}.json", folder / f"done-{fire}.json")
    return {"track": track, "repo": repo, "branch": branch, "item": item, "pull": opened.get("pull"),
            "url": opened.get("url"), **proof}


def bot_ask(bot: LeadBot, region: str, agent: str) -> Ask:
    """Calls to the operator's bot as its role: one invoke per request, never repeated by itself."""
    def ask(request: dict[str, object]) -> dict[str, object]:
        from nousergon_lib.agent_pr_lambda import ask as invoke

        return invoke(bot.function, region, bot.role, f"agent-lead-{agent}", request)
    return ask
