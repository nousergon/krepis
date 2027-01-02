"""Start and finish an agent's API lead runs: the host half of `agens lead run`.

An API lead (a track whose `runner` is `api` in the agent's Agens config) works one item with the agent's own model,
inside the live container's sandbox, which holds no GitHub write credential. Its start leaves `start-<fire>.json`
in the agent's state folder under RUNS; after each successful `lead check`, `dispatch` claims every start file once
(an atomic rename) and starts `agent-lead-<agent>@run-<fire>`. That unit (`finish`) proves the live container
isolated first, then runs `agens lead run` in it and takes back the run's `<fire>.json` result and its plan of issue
changes. It checks the plan against the agent's own listed tracks, so a run can name only the track's allowed
repositories and known actions, then records each action or sends it through the operator's bot in order.
An approved `write-<proposal>.json` is claimed by the same dispatcher, but already contains its one-action plan.
An approved `unit-<proposal>.json` starts a listed host service directly."""
from __future__ import annotations

import contextlib
import gzip
import io
import json
import os
import re
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, cast

from krepis.strict_config import json_document

from . import agent_folder, network, swap
from .job import agens_line, agens_warnings
from .settings import SERVICE_NAME

if TYPE_CHECKING:
    from .image import Runner
    from .settings import LeadBot, S3Prefix
    from .slot import ObjectStore

#: The run folder under the agent's state directory; the agent's `leads.run.out_path` must name it.
RUNS = "lead-runs"
#: The folder under the agent's state directory in which each run's sandbox gets its own folder.
WORK = "lead-work"
#: A fire id, as Agens writes it.
FIRE = re.compile(r"[0-9a-f]{16}")
#: An approval's proposal id, disjoint from fire ids.
PROPOSAL = re.compile(r"[0-9a-f]{32}")
#: How long to watch an approved service settle after systemd accepts its start.
UNIT_WAIT_S = 20
#: The most issue actions one lead run may plan.
MAX_ACTIONS = 20
MAX_RESULT = 128 << 10
MAX_TRACE = 16 << 20
MAX_TRACE_EXPANDED = 64 << 20
TRACE_UPLOAD_ERROR = "trace_upload_error"
#: Agens ends a run by `leads.run.timeout_s`, at most an hour; this is the backstop past it.
RUN_LIMIT_S = 3600 + 5 * 60
#: Each `podman exec` of the isolation probes before a run. The health unit's 30 s bound fits its start timeout; a run
#: has an hour ahead of it, and on 12-27 two runs that started together on a busy two-core server both hit 30 s
#: (network_probe_timeout) while the same probe passed in the health unit minutes before and after. The bound only
#: ends a hung exec, so it is wide.
EXEC_TIMEOUT_S = 180
#: Before the run: the container inspect, the network probe and the AWS probe, each under its own timeout.
SETUP_S = 60 + network.PROBE_BUDGET_S - network.EXEC_TIMEOUT_S + 2 * EXEC_TIMEOUT_S
#: One bot call: the bot client's answer timeout, plus its two STS calls, each under boto's default 60 s
#: connect and read timeouts and its legacy retry mode's five attempts.
BOT_CALL_S = 330 + 2 * 5 * (60 + 60)
#: GitHub can refuse a burst of writes with 403 or 429. Wait before asking again.
RETRY_WAITS_S = (60, 120)
#: Budget one bot call and both retry waits per action in the run unit timeout.
UNIT_LIMIT_S = SETUP_S + RUN_LIMIT_S + MAX_ACTIONS * (BOT_CALL_S + sum(RETRY_WAITS_S))
#: Run by `node` in the live container: the AWS variables and files it can see. Each must be absent.
AWS_PROBE = (
    "const fs=require('fs'),os=require('os');"
    "const env=Object.keys(process.env).filter(k=>k.startsWith('AWS_'));"
    "const files=[os.homedir()+'/.aws','/root/.aws','/etc/aws'].filter(p=>{try{fs.statSync(p);return true}"
    "catch{return false}});console.log(JSON.stringify({env,files}))"
)

Ask = Callable[[dict[str, object]], dict[str, object]]
#: Each action of a lead's plan, as Agens writes it (`kind` or `action`: agens src/lead-run.ts), and the agent-pr
#: bot's command that applies it (nousergon_lib.agent_pr_lambda Issue*). Agens owns the plan's shape; this maps it.
ACTIONS = {"create_issue": "issue-create", "edit_issue": "issue-edit", "comment": "issue-comment",
           "blocked_by": "issue-blocked-by"}
#: The fields each bot command takes besides `action` and `repo`.
FIELDS = {"issue-create": ("title", "body", "labels"), "issue-edit": ("number", "body", "labels_add", "labels_remove"),
          "issue-comment": ("number", "body"), "issue-blocked-by": ("number", "by")}
_ITEM = re.compile(r"#(\d+)\b")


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
        return agent_folder.open_folder(folder)
    except FileNotFoundError:
        return None
    except OSError:
        raise Refused("runs_folder_refused") from None


def dispatch(folder: Path, agent: str, command: Runner, *, swap_root: Path,
             units: Sequence[str] = ()) -> tuple[list[str], list[str]]:
    """Claim each start or approval once: the ids started, and why any was not. Nothing is claimed
    while a swap of the agent's live container holds `swap.leads_lock` under `swap_root`, or its transaction is pending:
    its start files wait for the next check, so no run starts in a container about to restart."""
    with swap.in_progress(swap_root) as swapping:
        if swapping is not False:
            return [], []
        return _dispatch(folder, agent, command, units)


def _dispatch(folder: Path, agent: str, command: Runner, units: Sequence[str] = ()) -> tuple[list[str], list[str]]:
    started: list[str] = []
    failed: list[str] = []
    try:
        fd = opened(folder)
    except Refused as refused:
        return started, [refused.code]
    if fd is None:
        return started, failed
    try:
        names = sorted(name for name in os.listdir(fd) if name.startswith(("start-", "write-", "unit-"))
                       and name.endswith(".json"))
        for name in names:
            kind, _, fire = name.removesuffix(".json").partition("-")
            if (FIRE if kind == "start" else PROPOSAL).fullmatch(fire) is None:
                failed.append(f"{kind}_name_refused")
                continue
            try:
                # A second dispatcher finds the file gone: the rename is the claim.
                os.rename(name, f"claimed-{fire}.json", src_dir_fd=fd, dst_dir_fd=fd)
            except FileNotFoundError:
                continue
            except OSError:
                # Anything else (a directory planted at the claim's name, a read-only folder) would skip the
                # start on every check without a word: it fails the check instead.
                failed.append(f"{kind}_claim_failed: {fire}")
                continue
            if kind == "unit":
                _approved_unit(fd, agent, fire, command, units, started, failed)
            else:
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


def _approved_unit(folder: int, agent: str, proposal: str, command: Runner, units: Sequence[str],
                   started: list[str], failed: list[str]) -> None:
    service = None
    outcome: dict[str, object]
    try:
        claim = _object(folder, f"claimed-{proposal}.json", "unit_unread")
        target = claim.get("unit")
        if claim.get("proposal") != proposal or not isinstance(target, str):
            raise Refused("unit_unread")
        if not re.fullmatch(SERVICE_NAME, target) or target not in units:
            raise Refused("unit_not_allowed")
        service = target
        state = _start_service(command, service)
        outcome = {"outcome": "done", "state": state}
        started.append(proposal)
    except Refused as refused:
        reason = refused.code if refused.code in ("unit_not_allowed", "unit_failed") else "unit_unread"
        outcome = {"outcome": "failed", "reason": reason}
        failed.append(f"{reason}: {proposal}")
    try:
        _outcome(folder, proposal, outcome)
    except OSError:
        failed.append(f"lead_outcome_write_failed: {proposal}")
    print(json.dumps({"event": "agent_unit_start", "agent": agent, "proposal": proposal, "unit": service, **outcome}))


def _start_service(command: Runner, service: str) -> str:
    try:
        if command(["systemctl", "start", "--no-block", "--", service], timeout=UNIT_WAIT_S).returncode:
            raise Refused("unit_failed")
        deadline = time.monotonic() + UNIT_WAIT_S
        remaining = float(UNIT_WAIT_S)
        while remaining > 0:
            # A queued start can still show the previous invocation's state and result.
            shown = command(["systemctl", "show", "--property=ActiveState,Result,Job", "--", service],
                            timeout=remaining)
            if shown.returncode:
                raise Refused("unit_unread")
            lines = shown.stdout.splitlines()
            fields = dict(line.split("=", 1) for line in lines)
            state, result = fields.get("ActiveState"), fields.get("Result")
            job = fields.get("Job", "0")
            if len(fields) != len(lines) or not state or not result or not re.fullmatch(r"[0-9]+", job):
                raise Refused("unit_unread")
            if state in ("active", "reloading"):
                return "running"
            if state in ("inactive", "failed"):
                if job == "0":
                    if state == "failed" or result != "success":
                        raise Refused("unit_failed")
                    return "finished"
            elif state not in ("activating", "deactivating"):
                raise Refused("unit_unread")
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(1, remaining))
                remaining = deadline - time.monotonic()
        return "running"
    except (OSError, subprocess.SubprocessError, ValueError):
        raise Refused("unit_unread") from None


#: How long an ended run stays in the agent's leads record.
LEDGER_KEEP_S = 7 * 24 * 3600
#: Start, claimed and done files are one short JSON line.
LEDGER_FILE = 4 << 10
#: Outcomes also hold the plan. Allow for JSON escaping of UTF-8, action statuses and bounded bot reasons and findings.
MAX_REASON = 256
MAX_TITLE = 256
MAX_FOUND = 10
MAX_FINDING = 100
MAX_QUESTION = 300
#: The lead's own words on what its run changed. The brief asks for 500 characters at most.
MAX_SAID = 500
#: Why Agens put a lead run on hold to try again by itself.
WAITING_REASONS = ("model_limit", "model_credit", "model_down")
MAX_OUTCOME = 4 * MAX_RESULT + MAX_ACTIONS * (12 * (MAX_REASON + MAX_FOUND * MAX_FINDING) + 128)
STEP = re.compile(rf"(start|claimed|done|outcome)-({FIRE.pattern})\.json")


def _stamp(seconds: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(seconds))


def _plain_repo(repo: object) -> bool:
    return isinstance(repo, str) and repo not in (".", "..") and re.fullmatch(r"[A-Za-z0-9_.-]+", repo) is not None


def _planned_repo(actions: list[dict[str, object]], item: object) -> str | None:
    """The last checked action on the issue the lead named."""
    if type(item) is not int or item <= 0:
        return None
    return next((str(action["repo"]) for action in reversed(actions) if action.get("number") == item), None)


def _planned(track: object, actions: object) -> list[str]:
    """Bot requests carry the short repository name. All targets share the track's owner."""
    if actions == []:
        return []
    if not isinstance(track, str) or "/" not in track or not isinstance(actions, list):
        raise Refused("lead_ledger_unreadable")
    owner = track.partition("/")[0]
    items: list[str] = []
    for raw in cast(list[object], actions):
        if not isinstance(raw, dict):
            raise Refused("lead_ledger_unreadable")
        action = cast(dict[str, object], raw)
        repo, number = action.get("repo"), action.get("number")
        if action.get("action") == "issue-create" and number is None:
            continue
        if not _plain_repo(repo) or type(number) is not int or number <= 0:
            raise Refused("lead_ledger_unreadable")
        items.append(f"{owner}/{repo}#{number}")
    return list(dict.fromkeys(items))


def _found(value: object) -> list[str] | None:
    if not isinstance(value, list) or not all(isinstance(line, str) for line in cast(list[object], value)):
        return None
    return [line[:MAX_FINDING] for line in cast(list[str], value)[:MAX_FOUND]]


def _refused(actions: list[dict[str, object]]) -> list[dict[str, object]]:
    refused: list[dict[str, object]] = []
    for action in actions:
        if action.get("outcome") != "refused":
            continue
        name, repo = action.get("action"), action.get("repo")
        if not isinstance(name, str) or name not in FIELDS or not _plain_repo(repo):
            raise Refused("lead_ledger_unreadable")
        if name == "issue-create" and action.get("number") is not None:
            raise Refused("lead_ledger_unreadable")
        title, reason = action.get("title"), action.get("bot_reason")
        refused.append({"action": name, "repo": repo, "number": action.get("number"),
                        "title": title[:MAX_TITLE] if isinstance(title, str) else None,
                        "reason": reason[:MAX_REASON] if isinstance(reason, str) else None,
                        "found": _found(action.get("bot_found")) or []})
        if len(refused) == MAX_ACTIONS:
            break
    return refused


def ledger(folder: Path, agent: str, now: float) -> list[dict[str, object]]:
    """One row per lead run, from the run folder's own files, in the shape of the issue ledger's rows: waiting (a start
    file not yet claimed, or a run that ended waiting for its model), working (claimed, no outcome), review (the run
    ended well: a pull request opened, or its plan recorded or applied) or stopped (a host step refused, or a claim
    older than the run unit's limit, which systemd stops). The run picks its item only at its end, so `item` is null
    until then. Ended runs stay LEDGER_KEEP_S. Raises Refused when the folder cannot be read."""
    fd = opened(folder)
    if fd is None:
        return []
    files: dict[str, dict[str, tuple[os.stat_result, dict[str, object]]]] = {}
    expired: set[str] = set()
    try:
        for name in os.listdir(fd):
            match = STEP.fullmatch(name)
            if match is None:
                continue
            try:
                info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                limit = MAX_OUTCOME if match.group(1) == "outcome" else LEDGER_FILE
                body: object = json.loads(_read(fd, name, limit))
            except (Refused, OSError, ValueError):
                body, info = None, None
            if info is None or not isinstance(body, dict):
                raise Refused("lead_ledger_unreadable", file=name)
            fields = cast(dict[str, object], body)
            if match.group(1) == "outcome":
                if now - info.st_mtime > LEDGER_KEEP_S:
                    expired.add(match.group(2))
                    continue
                actions = cast(list[dict[str, object]], fields.pop("actions", []))
                fields["planned"] = _planned(fields.get("track"), actions)
                fields["refused"] = _refused(actions)
                if not _plain_repo(fields.get("repo")):
                    fields["planned_repo"] = _planned_repo(actions, fields.get("item"))
            files.setdefault(match.group(2), {})[match.group(1)] = (info, fields)
    except OSError:
        raise Refused("lead_ledger_unreadable") from None
    finally:
        os.close(fd)
    rows: list[dict[str, object]] = []
    for fire in sorted(files.keys() - expired):
        steps = files[fire]
        first = steps.get("start") or steps.get("claimed") or steps.get("done")
        outcome = steps.get("outcome")
        taken = first[0].st_mtime if first else None
        track = first[1].get("track") if first else (outcome[1].get("track") if outcome else None)
        row: dict[str, object] = {"table": "lead_run", "fire": fire, "item": None,
                                  "track": track if isinstance(track, str) else None, "who": agent,
                                  "taken": _stamp(taken) if taken is not None else None, "ended": None, "pull": None,
                                  "reason": None, "run": None, "runs": None,
                                  "planned": [], "refused": [], "said": None, "needs_person": [], "model": None, "trace_id": None}
        if first is not None:
            for key in ("run", "runs"):
                value = first[1].get(key)
                row[key] = value if type(value) is int else None
        claim = steps.get("claimed") or steps.get("done")
        if outcome is not None:
            ended = outcome[0].st_mtime
            body = outcome[1]
            item, url = body.get("item"), body.get("url")
            result_outcome = body.get("outcome")
            ended_well = result_outcome in ("opened", "planned", "applied")
            waiting = result_outcome == "waiting"
            reason = body.get("reason")
            model = body.get("model")
            if model is not None and not isinstance(model, str):
                raise Refused("lead_ledger_unreadable")
            trace_id = body.get("trace_id")
            said = body.get("said")
            if said is not None and not isinstance(said, str):
                raise Refused("lead_ledger_unreadable")
            if waiting and (not isinstance(reason, str) or reason not in WAITING_REASONS):
                raise Refused("lead_ledger_unreadable")
            row.update(step="review" if ended_well else "waiting" if waiting else "stopped",
                       since=_stamp(ended), ended=_stamp(ended),
                       planned=body["planned"], refused=body["refused"], said=said, model=model,
                       pull=url if ended_well and isinstance(url, str) else None,
                       trace_id=trace_id if isinstance(trace_id, str) else None,
                       reason=None if ended_well else (reason if isinstance(reason, str) else "outcome_unknown"))
            repo = body.get("repo")
            needs = body.get("needs_person", [])
            question_item = None
            if type(item) is int and item > 0 and isinstance(track, str) and "/" in track:
                item_repo = repo if _plain_repo(repo) else body["planned_repo"]
                if item_repo is not None:
                    row["item"] = f"{track.partition('/')[0]}/{item_repo}#{item}"
                # Older questions were checked against the track even when the plan targeted another repo.
                question_item = row["item"] if _plain_repo(repo) else f"{track.partition('#')[0]}#{item}"
            if needs != []:
                match needs:
                    case [{"item": str(target), "question": str(question)}] if target == question_item and question:
                        row["needs_person"] = [{"item": target, "question": question[:MAX_QUESTION]}]
                    case _:
                        raise Refused("lead_ledger_unreadable")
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
        return agent_folder.read(folder, name, limit)
    except OSError:
        raise Refused("lead_result_missing", file=name) from None
    except ValueError:
        raise Refused("lead_result_refused", file=name) from None


def _object(folder: int, name: str, code: str) -> dict[str, object]:
    """A JSON object file in the run folder, or the fixed refusal `code`."""
    try:
        row = json_document(_read(folder, name, MAX_RESULT).decode())
    except (ValueError, RecursionError):
        raise Refused(code, file=name) from None
    if not isinstance(row, dict):
        raise Refused(code, file=name)
    return cast(dict[str, object], row)


def isolated(command: Runner, *, podman: str, container: str, config: str) -> dict[str, object]:
    """Refuse unless the live container reaches no host address and no metadata service, and sees no AWS credential."""
    found = network.probe(command, podman=podman, container=container, config=config,
                          exec_timeout=EXEC_TIMEOUT_S)
    if found.failed or found.degraded:
        raise Refused("isolation_unproven", failed=list(found.failed), degraded=list(found.degraded))
    try:
        seen = command([podman, "exec", container, "node", "-e", AWS_PROBE], timeout=EXEC_TIMEOUT_S)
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
            owner: str) -> tuple[str, int | None, list[dict[str, object]]]:
    """The repository name, item and bot requests a result may record or send, checked against the agent's listed API
    tracks. The item is the one the stop line names (`#N`), else the last action's issue, as Agens reads it."""
    track = result.get("track")
    raw_plan = result.get("actions")
    plan = cast(list[object], raw_plan) if isinstance(raw_plan, list) else None
    stopped = result.get("stopped")
    if result.get("fire") != fire or track != claimed_track or plan is None or len(plan) > MAX_ACTIONS \
            or not isinstance(stopped, str):
        raise Refused("lead_result_refused")
    listed = next((t for t in tracks if t.get("runner") == "api" and f"{t.get('repo')}#{t.get('number')}" == track),
                  None)
    if listed is None:
        raise Refused("track_not_listed")
    full = listed["repo"]
    repo = _repo_name(full, owner)
    extra = listed.get("repos", [])
    if not isinstance(extra, list):
        raise Refused("lead_repo_refused")
    allowed = {str(full): repo, repo: repo}
    for entry in cast(list[object], extra):
        allowed[str(entry)] = _repo_name(entry, owner)
    target = result.get("repo")
    if target not in (None, full, repo):
        # A result without bot requests can name an issue in another listed repository.
        if plan:
            raise Refused("lead_repo_refused")
        repo = _target(target, allowed | {name: name for name in allowed.values()})
    requests = [_request(raw, repo, allowed, claimed_track) for raw in plan]
    named = _ITEM.search(stopped)
    numbers = [r["number"] for r in requests if type(r.get("number")) is int]
    item = int(named.group(1)) if named else (cast(int, numbers[-1]) if numbers else None)
    return repo, item, requests


def _repo_name(full: object, owner: str) -> str:
    """Check the bot owner and the repository URL component before dropping the owner."""
    if not isinstance(full, str):
        raise Refused("lead_repo_refused")
    repo_owner, _, repo = full.partition("/")
    if repo_owner != owner or not _plain_repo(repo):
        raise Refused("lead_repo_refused")
    return repo


def _target(value: object, allowed: dict[str, str]) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise Refused("lead_repo_refused")
    return allowed[value]


def _parent_under_owner(value: object, owner: str | None) -> bool:
    """An issue reference `owner/name#N` whose owner is the bot's own."""
    if owner is None or not isinstance(value, str):
        return False
    full, hash_sign, number = value.partition("#")
    if hash_sign != "#" or re.fullmatch(r"[1-9][0-9]*", number) is None:
        return False
    try:
        _repo_name(full, owner)
    except Refused:
        return False
    return True


def _request(raw: object, default: str, allowed: dict[str, str], track: str | None = None,
             owner: str | None = None) -> dict[str, object]:
    if not isinstance(raw, dict):
        raise Refused("lead_result_refused")
    action = cast(dict[str, object], raw)
    name = action.get("kind", action.get("action"))
    command = ACTIONS.get(name) if isinstance(name, str) else None
    if command is None:
        raise Refused("lead_result_refused")
    target = action.get("repo")
    repo = default if target is None else _target(target, allowed)
    request = {"action": command, "repo": repo, **{field: action[field] for field in FIELDS[command] if field in action}}
    if track is not None and command == "issue-blocked-by" and "by_repo" in action:
        by_repo = _target(action["by_repo"], allowed)
        if by_repo != repo:
            request["by_repo"] = by_repo
    if command in ("issue-create", "issue-edit"):
        if "parent" in action:
            parent = action["parent"]
            if track is not None:
                if parent != track:
                    raise Refused("lead_result_refused")
            elif not _parent_under_owner(parent, owner):
                raise Refused("lead_result_refused")
        if "milestone" in action:
            milestone = action["milestone"]
            if not isinstance(milestone, str) or (command == "issue-create" and not milestone.strip()):
                raise Refused("lead_result_refused")
        request.update({key: action[key] for key in ("parent", "milestone") if key in action})
        if track is not None and command == "issue-create":
            request["parent"] = track  # a planned issue belongs to its track, whether the lead says so or not
    if command in ("issue-edit", "issue-comment", "issue-blocked-by"):
        number = action.get("number")
        if type(number) is not int or number <= 0:
            raise Refused("lead_result_refused")
    if command == "issue-edit":
        request.update({key: action[key] for key in ("state", "reason") if key in action})
    return request


def _trace_ids(line: object) -> list[object]:
    """The `traceId` of every span in one line of OpenTelemetry's JSON, as Agens writes it (agens src/trace.ts).
    Empty if the line has no span or a part of another type."""
    scopes = cast(dict[str, object], line).get("scopeSpans") if isinstance(line, dict) else None
    if not isinstance(scopes, list):
        return []
    ids: list[object] = []
    for scope in cast(list[object], scopes):
        spans = cast(dict[str, object], scope).get("spans") if isinstance(scope, dict) else None
        if not isinstance(spans, list):
            return []
        for span in cast(list[object], spans):
            if not isinstance(span, dict):
                return []
            ids.append(cast(dict[str, object], span).get("traceId"))
    return ids


def upload_trace(folder: int, fire: str, s3: ObjectStore, traces: S3Prefix | None, date: str
                 ) -> tuple[str | None, str | None]:
    """Put the exact bytes read from the sandbox once. Return the id of a sound trace, kept or not, and only a safe
    finding on failure. Without a destination it only reads the id."""
    found: str | None = None
    try:
        data = agent_folder.read(folder, f"trace-{fire}.jsonl.gz", MAX_TRACE)
        trace_id: str | None = None
        size = 0
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
            # Read through the gzip trailer, bounding both a single line and the whole expansion.
            while line := stream.readline(MAX_TRACE + 1):
                size += len(line)
                if len(line) > MAX_TRACE or size > MAX_TRACE_EXPANDED:
                    return None, "trace_too_large"
                ids = _trace_ids(json_document(line.decode()))
                if not ids:
                    return None, "invalid_span"
                for current in ids:
                    # W3C Trace Context: a nonzero 16-byte id, never an arbitrary S3 key component.
                    if not isinstance(current, str) or not re.fullmatch(r"[0-9a-f]{32}", current) or current == "0" * 32:
                        return None, "invalid_trace_id"
                    if trace_id is not None and current != trace_id:
                        return None, "mixed_trace_ids"
                    trace_id = current
        if trace_id is None:
            return None, "empty_trace"
        found = trace_id
        if traces is None:
            return found, None
        key = f"{traces.key_prefix}/date={date}/{trace_id}.jsonl.gz"
        try:
            _ = s3.put_object(Bucket=traces.bucket, Key=key, Body=data, ContentType="application/gzip", IfNoneMatch="*")
        except Exception as error:
            from .backup_state import EXISTS_CODES, error_code

            if error_code(error) not in EXISTS_CODES:
                raise
            # A retry after a lost response is safe only if the existing object is this exact trace.
            body = cast(BinaryIO, s3.get_object(Bucket=traces.bucket, Key=key)["Body"])
            with contextlib.closing(body):
                if body.read(len(data) + 1) != data:
                    return found, "trace_conflict"
    except Exception as error:  # noqa: BLE001 - neither a bad trace nor an S3 failure changes the run
        return found, type(error).__name__
    return found, None


def finish(*, agent: str, fire: str, command: Runner, podman: str, container: str, entrypoint: list[str],
           config_target: str, config_source: Path, folder: Path, runs_target: str, bot: LeadBot | None,
           ask: Ask, apply: str = "record", trace: Callable[[int], str | None] | None = None) -> dict[str, object]:
    """Finish a claimed lead run or approved write. Return the unit's result fields or raise Refused.
    `folder` is the run folder on the host and `runs_target` the same folder in the container."""
    write = PROPOSAL.fullmatch(fire) is not None
    if bot is None and not write:
        raise Refused("lead_bot_not_configured")
    fd = opened(folder)
    if fd is None:
        raise Refused("run_not_started")
    try:
        if not write and apply not in ("record", "apply"):
            raise Refused("lead_apply_refused")
        # Keep plan contents and questions in the outcome file, out of the caller's journal line.
        outcome: dict[str, object] = {}
        try:
            done = _finish(agent=agent, fire=fire, command=command, podman=podman, container=container,
                           entrypoint=entrypoint, config_target=config_target, config_source=config_source, folder=fd,
                           runs_target=runs_target, bot=bot, ask=ask, apply=apply, trace=trace, outcome=outcome)
        except Refused as refused:
            if write:
                raise
            outcome.update(outcome="failed", reason=refused.code)
            if "actions" not in outcome:
                refused.detail.update(fire=fire, planned=0, applied=0, refused=0, run_id=fire)
            _outcome(fd, fire, outcome)
            raise
        if not write:
            if outcome.get("outcome") != "waiting":
                outcome["outcome"] = "planned" if apply == "record" else "applied"
            _outcome(fd, fire, outcome)
        return done
    finally:
        os.close(fd)


def _waiting(stdout: str, fire: str) -> str | None:
    """The fixed reason a run put itself on hold to try again, or None when its last line does not say so."""
    line = agens_line(stdout)
    if line is None or line.get("event") != "lead_run_settled" or line.get("fire") != fire \
            or line.get("outcome") != "waiting":
        return None
    error = line.get("error")
    return error if isinstance(error, str) and error in WAITING_REASONS else None


def _outcome(folder: int, fire: str, outcome: dict[str, object]) -> None:
    """Hand the end back to Agens, whole through a rename and readable by the container's user."""
    if FIRE.fullmatch(fire) is not None:
        key = "fire"
    elif PROPOSAL.fullmatch(fire) is not None:
        key = "proposal"
    else:
        return
    agent_folder.write(folder, f"outcome-{fire}.json", (json.dumps({key: fire, **outcome}) + "\n").encode())


def _finish(*, agent: str, fire: str, command: Runner, podman: str, container: str, entrypoint: list[str],
            config_target: str, config_source: Path, folder: int, runs_target: str, bot: LeadBot | None,
            ask: Ask, apply: str, trace: Callable[[int], str | None] | None,
            outcome: dict[str, object]) -> dict[str, object]:
    if PROPOSAL.fullmatch(fire) is not None:
        return _finish_write(folder, agent, fire, bot, ask, apply)
    assert bot is not None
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
    finally:
        if trace is not None:
            outcome["trace_id"] = trace(folder)
    if ran.returncode != 0:
        # Agens's last line carries its fixed code (a run that stopped without a change is still a failed run).
        raise Refused("lead_failed", exit_code=ran.returncode, agens=agens_line(ran.stdout),
                      agens_warnings=agens_warnings(ran.stdout), **proof)
    waiting = _waiting(ran.stdout, fire)
    if waiting is not None:
        outcome.update(outcome="waiting", reason=waiting)
        return {"fire": fire, "track": track, "planned": 0, "applied": 0, "refused": 0, "run_id": fire, **proof}
    result = _object(folder, f"{fire}.json", "lead_result_refused")
    repo, item, actions = checked(result, fire=fire, claimed_track=track, tracks=tracks, owner=bot.owner)
    records, failure, _ = _apply(actions, ask, apply)
    decision = re.fullmatch(r"needs_decision #[0-9]+:[ \t]*(\S.*)", str(result["stopped"]).strip())
    item_repo = repo if decision else _planned_repo(records, item) or repo
    outcome.update(actions=records, repo=item_repo, item=item, track=track, said=str(result["stopped"])[:MAX_SAID])
    served = result.get("served")
    if isinstance(served, str):
        outcome["model"] = served
    if decision and item:
        outcome["needs_person"] = [{"item": f"{bot.owner}/{repo}#{item}", "question": decision[1][:MAX_QUESTION]}]
    refused = [r for r in records if r["outcome"] == "refused"]
    done = {"fire": fire, "track": track, "repo": repo, "item": item,
            "planned": len(actions), "applied": sum(r["outcome"] == "applied" for r in records),
            "refused": len(refused), "run_id": fire, **proof}
    if refused:
        done["bot_reason"] = _bot_token(refused[0].get("bot_reason"))
    if failure is not None and (not done["applied"] or any(r["outcome"] == "unanswered" for r in records)):
        failure.detail.update(done)
        raise failure
    with contextlib.suppress(FileNotFoundError):
        os.unlink(f"{fire}.json", dir_fd=folder)
    os.rename(f"claimed-{fire}.json", f"done-{fire}.json", src_dir_fd=folder, dst_dir_fd=folder)
    return done


def _apply(actions: list[dict[str, object]], ask: Ask, apply: str, *, sleep: Callable[[float], None] | None = None
           ) -> tuple[list[dict[str, object]], Refused | None, dict[str, object]]:
    """Apply the plan in order; return its records, failure, and last reply (for single-action writes)."""
    records = [{**action, "outcome": "planned"} for action in actions]
    failure: Refused | None = None
    answer: dict[str, object] = {}
    if apply == "apply":
        for action, record in zip(actions, records, strict=True):
            name = str(action["action"]).replace("-", "_")
            retries = 0
            while True:
                try:
                    reply = cast(object, ask(action))
                    answer = cast(dict[str, object], reply) if isinstance(reply, dict) else {}
                except Exception as error:  # noqa: BLE001 - STS, Lambda and transport errors all leave the write unknown
                    # The bot may have acted before the connection broke. Leave the rest of the plan unsent.
                    record["outcome"] = "unanswered"
                    return records, Refused(f"bot_{name}_unanswered", error=type(error).__name__), {}
                status, reason = answer.get("outcome"), answer.get("reason")
                failed = status == "failed" and "failed_step" not in answer
                if not failed or reason not in ("github_http_403", "github_http_429") or retries == len(RETRY_WAITS_S):
                    break
                (sleep or time.sleep)(RETRY_WAITS_S[retries])
                retries += 1
                record["tries"] = retries + 1
            if status == "ok":
                record["outcome"] = "applied"
                number = answer.get("number")
                if action["action"] == "issue-create" and type(number) is int and number > 0:
                    record["number"] = number
            elif status == "refused" or (
                failed and isinstance(reason, str) and re.fullmatch(r"github_http_4[0-9]{2}", reason)
            ):
                record["outcome"] = "refused"
                if isinstance(reason, str):
                    record["bot_reason"] = reason[:MAX_REASON]
                found = _found(answer.get("found"))
                if found is not None:
                    record["bot_found"] = found
                if failure is None:
                    failure = Refused(f"bot_{name}_refused")
            else:
                record["outcome"] = "unanswered"
                failure = Refused(f"bot_{name}_unanswered")
                break
    return records, failure, answer


def _finish_write(folder: int, agent: str, proposal: str, bot: LeadBot | None, ask: Ask,
                  apply: str) -> dict[str, object]:
    from nousergon_lib.agent_pr import GITHUB

    line: dict[str, object] = {"agent": agent, "proposal": proposal, "repo": None, "bot_reason": None, "run_id": None}
    refused: dict[str, object] = {"outcome": "failed", "reason": "write_refused"}
    try:
        claimed = _object(folder, f"claimed-{proposal}.json", "write_refused")
        full = claimed.get("repo")
        if not isinstance(full, str) or claimed.get("proposal") != proposal:
            raise Refused("write_refused")
        if bot is None:
            raise Refused("write_refused")
        repo = _repo_name(full, bot.owner)
        line["repo"] = full
        if apply != "apply":
            raise Refused("write_refused")
        request = _request(claimed.get("action"), repo, {full: repo, repo: repo}, owner=bot.owner)
        body, attribution = request.get("body"), claimed.get("attribution")
        if body is not None and not isinstance(body, str):
            raise Refused("write_refused")
        if "attribution" in claimed and not isinstance(attribution, str):
            raise Refused("write_refused")
        if isinstance(body, str) and isinstance(attribution, str):
            request["body"] = f"{attribution}\n\n{body}"
        line["fields"] = sorted(key for key in request if key not in ("action", "repo"))
    except Refused:
        outcome: dict[str, object] = refused
    else:
        _, failure, answer = _apply([request], ask, apply)
        status, number = answer.get("outcome"), answer.get("number")
        line["run_id"] = _bot_token(answer.get("run_id"))
        # Lambda FunctionError replies have no run id and may carry raw exception text instead of a reason code.
        if status in ("ok", "refused") or line["run_id"] is not None:
            line["bot_reason"] = _bot_token(answer.get("reason"))
        if status == "ok" and type(number) is int and number > 0:
            outcome = {"outcome": "done", "url": f"{GITHUB}/{full}/issues/{number}"}
        elif status == "refused":
            outcome = refused
        else:
            # The bot may have written. Leave the claim alone and let Agens report the missing outcome.
            line["write_outcome"] = "unknown"
            if failure is not None and "error" in failure.detail:
                line["error_type"] = failure.detail["error"]
            raise Refused("write_unconfirmed", **line)
    line["write_outcome"] = outcome["outcome"]
    try:
        _outcome(folder, proposal, outcome)
    except OSError as error:
        raise Refused("lead_outcome_write_failed", **line, error_type=type(error).__name__) from None
    if outcome is refused:
        raise Refused("write_refused", **line)
    return line


def _bot_token(value: object) -> str | None:
    if isinstance(value, str) and len(value) <= MAX_REASON and re.fullmatch(r"[A-Za-z0-9_.:-]+", value):
        return value
    return None


def bot_ask(bot: LeadBot, region: str, agent: str) -> Ask:
    """Calls to the operator's bot as its role: one invoke per request, never repeated by itself."""
    def ask(request: dict[str, object]) -> dict[str, object]:
        from nousergon_lib.agent_pr_lambda import ask as invoke

        return invoke(bot.function, region, bot.role, f"agent-lead-{agent}", request)
    return ask
