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
import contextlib
import json
import os
import re
import stat
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

from . import network, swap
from .job import agens_line, agens_warnings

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
#: Before the run: the container inspect, the network probe and the AWS probe, each under its own timeout.
SETUP_S = 60 + network.PROBE_BUDGET_S + network.EXEC_TIMEOUT_S
#: One bot call: the bot client's answer timeout, plus its two STS calls, each under boto's default 60 s
#: connect and read timeouts and its legacy retry mode's five attempts.
BOT_CALL_S = 330 + 2 * 5 * (60 + 60)
#: The longest a run unit can take, so its unit timeout never stops it between a push and its pull request.
UNIT_LIMIT_S = SETUP_S + RUN_LIMIT_S + 2 * BOT_CALL_S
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


def opened(folder: Path) -> int | None:
    """The run folder as a directory descriptor, never through a link the container left in its place: every later
    read, rename and removal is relative to it. None when there is no folder yet."""
    try:
        return os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return None
    except OSError:
        raise Refused("runs_folder_refused") from None


def dispatch(folder: Path, agent: str, command: Runner, *, swap_root: Path) -> tuple[list[str], list[str]]:
    """Claim each start file once and start its run unit: the fires started, and why any was not. Nothing is claimed
    while a swap of the agent's live container holds `swap.leads_lock` under `swap_root`, or its transaction is pending:
    its start files wait for the next check, so no run starts in a container about to restart."""
    with swap.leads_lock(swap_root, shared=True) as held:
        if not held:
            return [], []
        # A swap killed during its health watch leaves its transaction pending until `recover` rolls it back, which
        # restarts the container: no run starts before that. An unreadable pointer is the same unknown.
        try:
            pending = swap.read_pointer(swap_root).get("pending")
        except swap.Refused:
            pending = True
        if pending:
            return [], []
        return _dispatch(folder, agent, command)


def _dispatch(folder: Path, agent: str, command: Runner) -> tuple[list[str], list[str]]:
    started: list[str] = []
    failed: list[str] = []
    try:
        fd = opened(folder)
    except Refused as refused:
        return started, [refused.code]
    if fd is None:
        return started, failed
    try:
        names = sorted(name for name in os.listdir(fd) if name.startswith("start-") and name.endswith(".json"))
        for name in names:
            fire = name.removeprefix("start-").removesuffix(".json")
            if FIRE.fullmatch(fire) is None:
                failed.append("start_name_refused")
                continue
            try:
                # A second dispatcher finds the file gone: the rename is the claim.
                os.rename(name, f"claimed-{fire}.json", src_dir_fd=fd, dst_dir_fd=fd)
            except FileNotFoundError:
                continue
            except OSError:
                # Anything else (a directory planted at the claim's name, a read-only folder) would skip the
                # start on every check without a word: it fails the check instead.
                failed.append(f"start_claim_failed: {fire}")
                continue
            _start(command, agent, fire, started, failed)
    finally:
        os.close(fd)
    return started, failed


def _start(command: Runner, agent: str, fire: str, started: list[str], failed: list[str]) -> None:
    try:
        done = command(["systemctl", "start", "--no-block", unit(agent, fire)], timeout=60).returncode == 0
    except (OSError, subprocess.SubprocessError):
        done = False
    (started if done else failed).append(fire if done else f"run_unit_unstarted: {fire}")


#: How long an ended run stays in the agent's leads record.
LEDGER_KEEP_S = 7 * 24 * 3600
#: The largest run file the leads record reads: start, claimed and outcome files are one short JSON line.
LEDGER_FILE = 4 << 10
STEP = re.compile(r"(start|claimed|done|outcome)-([0-9a-f]{16})\.json")


def _stamp(seconds: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(seconds))


def ledger(folder: Path, agent: str, now: float) -> list[dict[str, object]]:
    """One row per lead run, from the run folder's own files, in the shape of the issue ledger's rows: waiting (a start
    file not yet claimed), working (claimed, no outcome), review (a pull request opened) or stopped (a host step
    refused, or a claim older than the run unit's limit, which systemd stops). The run picks its item only at its end,
    so `item` is null until then. Ended runs stay LEDGER_KEEP_S. Raises Refused when the folder cannot be read."""
    fd = opened(folder)
    if fd is None:
        return []
    files: dict[str, dict[str, tuple[os.stat_result, dict[str, object]]]] = {}
    try:
        for name in os.listdir(fd):
            match = STEP.fullmatch(name)
            if match is None:
                continue
            try:
                info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                body: object = json.loads(_read(fd, name, LEDGER_FILE))
            except (Refused, OSError, ValueError):
                body, info = None, None
            if info is None or not isinstance(body, dict):
                raise Refused("lead_ledger_unreadable", file=name)
            files.setdefault(match.group(2), {})[match.group(1)] = (info, cast(dict[str, object], body))
    except OSError:
        raise Refused("lead_ledger_unreadable") from None
    finally:
        os.close(fd)
    rows: list[dict[str, object]] = []
    for fire, steps in sorted(files.items()):
        first = steps.get("start") or steps.get("claimed") or steps.get("done")
        outcome = steps.get("outcome")
        taken = first[0].st_mtime if first else None
        track = first[1].get("track") if first else (outcome[1].get("track") if outcome else None)
        row: dict[str, object] = {"table": "lead_run", "fire": fire, "item": None,
                                  "track": track if isinstance(track, str) else None, "who": agent,
                                  "taken": _stamp(taken) if taken is not None else None, "ended": None, "pull": None,
                                  "reason": None, "run": None, "runs": None}
        if first is not None:
            for key in ("run", "runs"):
                value = first[1].get(key)
                row[key] = value if type(value) is int else None
        claim = steps.get("claimed") or steps.get("done")
        if outcome is not None:
            ended = outcome[0].st_mtime
            if now - ended > LEDGER_KEEP_S:
                continue
            body = outcome[1]
            item, url = body.get("item"), body.get("url")
            opened_pull = body.get("outcome") == "opened"
            reason = body.get("reason")
            row.update(step="review" if opened_pull else "stopped", since=_stamp(ended), ended=_stamp(ended),
                       pull=url if opened_pull and isinstance(url, str) else None,
                       reason=None if opened_pull else (reason if isinstance(reason, str) else "outcome_unknown"))
            if type(item) is int and isinstance(row["track"], str):
                row["item"] = f"{str(row['track']).partition('#')[0]}#{item}"
        elif claim is not None:
            # A rename keeps the start file's mtime; its ctime is when the host claimed it.
            claimed = claim[0].st_ctime
            if now - claimed > UNIT_LIMIT_S:
                lost = claimed + UNIT_LIMIT_S
                if now - lost > LEDGER_KEEP_S:
                    continue
                row.update(step="stopped", since=_stamp(lost), ended=_stamp(lost), reason="run_unit_lost")
            else:
                row.update(step="working", since=_stamp(claimed))
        elif "start" in steps:
            row.update(step="waiting", since=_stamp(steps["start"][0].st_mtime))
        else:
            continue
        rows.append(row)
    return rows


def _read(folder: int, name: str, limit: int) -> bytes:
    """A regular file in the run folder of at most `limit` bytes, never through a link the run left in its place."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
    except OSError:
        raise Refused("lead_result_missing", file=name) from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise Refused("lead_result_refused", file=name)
        with os.fdopen(fd, "rb", closefd=False) as handle:
            data = handle.read(limit + 1)
    finally:
        os.close(fd)
    # Checked on what was read, not on the size before it: the run can still be writing the file.
    if len(data) > limit:
        raise Refused("lead_result_refused", file=name)
    return data


def _object(folder: int, name: str, code: str) -> dict[str, object]:
    """A JSON object file in the run folder, or the fixed refusal `code`."""
    try:
        row = cast(object, json.loads(_read(folder, name, MAX_RESULT)))
    except ValueError:
        raise Refused(code, file=name) from None
    if not isinstance(row, dict):
        raise Refused(code, file=name)
    return cast(dict[str, object], row)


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


def bundle_refs(data: bytes) -> list[str]:
    """The refs in a bundle's header (git's bundle format v2 or v3), read from the exact bytes that are pushed, so
    nothing can change the file between the check and the push. A header git would not read carries no refs."""
    end = data.find(b"\n\n")
    lines = data[:end].split(b"\n") if end > 0 else []
    if not lines or lines[0] not in (b"# v2 git bundle", b"# v3 git bundle"):
        raise Refused("lead_bundle_refused")
    refs: list[str] = []
    for line in lines[1:]:
        if line.startswith(b"@") and lines[0] == b"# v3 git bundle" and not refs:
            continue  # a v3 capability
        if line.startswith(b"-"):
            continue  # a prerequisite commit, which the receiving repository already has
        oid, _, ref = line.partition(b" ")
        if re.fullmatch(rb"[0-9a-f]{40}|[0-9a-f]{64}", oid) is None or not ref:
            raise Refused("lead_bundle_refused")
        refs.append(ref.decode("utf-8", "replace"))
    return refs


def finish(*, agent: str, fire: str, command: Runner, podman: str, container: str, entrypoint: list[str],
           config_target: str, config_source: Path, folder: Path, runs_target: str, bot: LeadBot | None,
           ask: Ask) -> dict[str, object]:
    """One API lead run, from its claimed start to its opened pull request: the outcome's fields. Raises Refused.
    `folder` is the run folder on the host and `runs_target` the same folder in the container."""
    if bot is None:
        raise Refused("lead_bot_not_configured")
    fd = opened(folder)
    if fd is None:
        raise Refused("run_not_started")
    try:
        try:
            done = _finish(agent=agent, fire=fire, command=command, podman=podman, container=container,
                           entrypoint=entrypoint, config_target=config_target, config_source=config_source, folder=fd,
                           runs_target=runs_target, bot=bot, ask=ask)
        except Refused as refused:
            _outcome(fd, fire, {"outcome": "failed", "reason": refused.code})
            raise
        _outcome(fd, fire, {"outcome": "opened", "pull": done.get("pull"), "url": done.get("url"),
                            "item": done.get("item"), "track": done.get("track")})
        return done
    finally:
        os.close(fd)


def _outcome(folder: int, fire: str, outcome: dict[str, object]) -> None:
    """Hands the run's end back to Agens: `outcome-<fire>.json`, which its `lead check` reads to settle the fire (a
    pull request opened, or the host step that refused) and `agens act` posts on the track's card. Written whole
    through a rename, and readable by the container's user; a fire name outside the pattern gets none."""
    if FIRE.fullmatch(fire) is None:
        return
    temporary = f".outcome-{fire}.tmp"
    with contextlib.suppress(FileNotFoundError):
        os.unlink(temporary, dir_fd=folder)
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=folder)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"fire": fire, **outcome}) + "\n")
    os.rename(temporary, f"outcome-{fire}.json", src_dir_fd=folder, dst_dir_fd=folder)


def _finish(*, agent: str, fire: str, command: Runner, podman: str, container: str, entrypoint: list[str],
            config_target: str, config_source: Path, folder: int, runs_target: str, bot: LeadBot,
            ask: Ask) -> dict[str, object]:
    try:
        claimed = _object(folder, f"claimed-{fire}.json", "run_not_started")
        agens = cast(dict[str, object], json.loads(config_source.read_text(encoding="utf-8")))
        leads = cast(dict[str, object], agens.get("leads") or {})
        tracks = cast(list[dict[str, object]], leads.get("tracks") or [])
        out_path = cast(dict[str, object], leads.get("run") or {}).get("out_path")
    except (Refused, OSError, ValueError, AttributeError):
        raise Refused("run_not_started") from None
    if out_path != runs_target:
        raise Refused("lead_out_path_refused")
    track = str(claimed.get("track"))
    proof = isolated(command, podman=podman, container=container, config=config_target)
    try:
        ran = command([podman, "exec", container, *entrypoint, "lead", "run", "--fire", fire,
                       "--config", config_target], timeout=RUN_LIMIT_S)
    except subprocess.TimeoutExpired:
        raise Refused("lead_timeout", **proof) from None
    if ran.returncode != 0:
        # Agens's last line carries its fixed code (lead_bundle_failed for a run that stopped without a change).
        raise Refused("lead_failed", exit_code=ran.returncode, agens=agens_line(ran.stdout),
                      agens_warnings=agens_warnings(ran.stdout), **proof)
    result = _object(folder, f"{fire}.json", "lead_result_refused")
    repo, branch, item = checked(result, fire=fire, claimed_track=track, tracks=tracks, owner=bot.owner)
    data = _read(folder, f"{fire}.bundle", MAX_BUNDLE)
    if bundle_refs(data) != [f"refs/heads/{branch}"]:
        raise Refused("lead_bundle_refused")
    _asked(ask, "push", {"repo": repo, "head": branch, "bundle": base64.b64encode(data).decode()}, proof)
    body = f"{result['body']}\n\nCloses #{item}\n\nTrack lead run `{fire}` on {track}."
    pull = _asked(ask, "open", {"repo": repo, "head": branch, "title": str(result["title"]), "body": body}, proof)
    for name in (f"{fire}.bundle", f"{fire}.json"):
        with contextlib.suppress(FileNotFoundError):
            os.unlink(name, dir_fd=folder)
    os.rename(f"claimed-{fire}.json", f"done-{fire}.json", src_dir_fd=folder, dst_dir_fd=folder)
    return {"track": track, "repo": repo, "branch": branch, "item": item, "pull": pull.get("pull"),
            "url": pull.get("url"), **proof}


def _asked(ask: Ask, action: str, request: dict[str, object], proof: dict[str, object]) -> dict[str, object]:
    """One bot call; a transport failure or a refusal is a fixed reason, never an uncaught exception."""
    try:
        answer = ask({"action": action, **request})
    except Exception as error:  # noqa: BLE001 - STS, Lambda and transport errors are all one failure class here
        raise Refused(f"bot_{action}_unanswered", error=type(error).__name__, **proof) from None
    if answer.get("outcome") != "ok":
        raise Refused(f"bot_{action}_failed", bot=answer.get("reason"), **proof)
    return answer


def bot_ask(bot: LeadBot, region: str, agent: str) -> Ask:
    """Calls to the operator's bot as its role: one invoke per request, never repeated by itself."""
    def ask(request: dict[str, object]) -> dict[str, object]:
        from nousergon_lib.agent_pr_lambda import ask as invoke

        return invoke(bot.function, region, bot.role, f"agent-lead-{agent}", request)
    return ask
