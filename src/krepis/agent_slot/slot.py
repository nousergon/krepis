"""Bench the pinned, signed agent image with the inputs at an exact commit."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Protocol, cast

from krepis.plan_meter import PLAN_MODEL
from krepis.safe_arguments import ArgumentParser
from krepis.strict_config import json_document

from . import agent_folder
from . import context as ctx
from . import lead_run
from . import image as signed
from . import metrics, network, reply_check, secret_files, traces
from .image import Runner
from .reply_check import Prompt
from .settings import S3Prefix, Settings

RETRY_S = 60 * 60
PROC_CGROUP = Path("/proc/self/cgroup")


def own_cgroup(text: str) -> str:
    """This process's cgroup v2 path from /proc/self/cgroup ("0::/system.slice/x.service")."""
    for line in text.splitlines():
        if line.startswith("0::/") and len(line) > 4:
            return line[3:]
    raise ValueError("no cgroup v2 path for this process")


def enter_leaf(base: str, root: Path = Path("/sys/fs/cgroup")) -> str:
    """Move this runner into `<unit>/runner` and return `<unit>/containers` for the containers.
    systemd.resource-control(5) on Delegate=: a delegated unit keeps its own processes in a
    leaf, so controllers can be enabled for the subtree the containers live in."""
    leaf = root / base.lstrip("/") / "runner"
    leaf.mkdir(exist_ok=True)
    (leaf / "cgroup.procs").write_text(str(os.getpid()))
    return base.rstrip("/") + "/containers"


def podman(*args: str, cgroup: str, binary: str) -> list[str]:
    return [binary, "--cgroup-manager=cgroupfs", *args, f"--cgroup-parent={cgroup}"]


RUN_TIMEOUT_S = 20 * 60
SCRIPT_DEADLINE_S = 900
#: Paths inside the container.
SLOT_MOUNT = "/slot"
ROLE_DIR = "/etc/agent/role"
#: How long a bench waits for a running host deploy before its run is unknown.
LOCK_WAIT_S = 15 * 60
VERDICTS = ("pass", "fail", "unknown")


# ---------------------------------------------------------------------------
# The agent's slot manifest (agents/<name>/agent.yaml `slot`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Slot:
    """What the slot needs beyond the image: read from agents/<name>/agent.yaml at the SHA."""

    env: dict[str, str]  # the live unit's model-route environment, names only, no secrets
    secrets: dict[str, str] = field(default_factory=dict)  # target environment variable -> SSM parameter
    prompts: tuple[Prompt, ...] | None = None
    live_secrets: dict[str, str] = field(default_factory=dict)  # live unit only (agent.yaml `live.secrets`)
    proc_unmask: tuple[str, ...] = ()  # agent.yaml `slot.proc_unmask`, for the bench and the live unit alike
    jobs: dict[str, ctx.LiveJob] = field(default_factory=dict)  # by job name (agent.yaml `live.jobs`)
    traces: S3Prefix | None = None  # where the host stores what the agent's model calls leave (agent.yaml `live.traces`)


def manifest_prompts(raw: object) -> tuple[Prompt, ...]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("slot.prompts must be a non-empty list")
    prompts: list[Prompt] = []
    for item in cast(list[object], raw):
        row = ctx.mapping(item, "slot.prompts entry")
        text = ctx.text
        case, message, kind = (text(row, key, "slot.prompts entry") for key in ("case", "text", "kind"))
        if not re.fullmatch(r"[a-z0-9_-]+", case) or kind not in {"talk", "self", "data", "lookup", "command", "other"}:
            raise ValueError("invalid slot prompt case or kind")
        prompts.append(Prompt(case, message, kind))
    if len({p.case for p in prompts}) != len(prompts) or len({p.text for p in prompts}) != len(prompts):
        raise ValueError("slot prompts must have unique case names and text")
    return tuple(prompts)


#: The /proc paths Podman masks or mounts read-only by default (containers/common pkg/config). A nested
#: sandbox (bubblewrap in the agent's image) mounts a fresh procfs, which the kernel refuses while any
#: of them is covered. Host kernel state stays unwritable: the container's user namespace and its dropped
#: capabilities refuse those writes. Sysctls scoped to the container's own namespaces (`/proc/sys/net`)
#: become writable by a root user in the container, for that namespace only. /sys stays masked.
PROC_UNMASKABLE = frozenset({
    "/proc/acpi", "/proc/kcore", "/proc/keys", "/proc/latency_stats", "/proc/timer_list", "/proc/timer_stats",
    "/proc/sched_debug", "/proc/scsi", "/proc/interrupts", "/proc/asound", "/proc/bus", "/proc/fs", "/proc/irq",
    "/proc/sys", "/proc/sysrq-trigger"})


def manifest_proc_unmask(raw: object, where: str) -> tuple[str, ...]:
    items = cast(list[object], raw) if isinstance(raw, list) else None
    if items is None or not all(isinstance(path, str) and path in PROC_UNMASKABLE for path in items) \
            or len(set(cast(list[str], items))) != len(items):
        raise ValueError(f"{where}: slot.proc_unmask must list distinct paths from Podman's default /proc masks")
    return tuple(cast(list[str], raw))


def manifest_secrets(raw: object, where: str, taken: Mapping[str, object]) -> dict[str, str]:
    secrets = ctx.mapping(raw, where)
    if any(not secret_files.TARGET.fullmatch(target) or target in taken
           or not isinstance(parameter, str) or not re.fullmatch(r"/(?:[\w.-]+/)*[\w.-]+", parameter, re.ASCII)
           for target, parameter in secrets.items()):
        raise ValueError(f"{where}: invalid secret target or SSM parameter")
    return cast(dict[str, str], secrets)


def slot_manifest(repo: Path, commit: str, agent: str, layout: ctx.Layout,
                  defaults: ctx.Defaults | None = None) -> Slot:
    where = layout.manifest(agent)
    _, doc = ctx.manifest_document(repo, commit, agent, layout, defaults)
    row = ctx.mapping(doc.get("slot"), f"{where}: slot")
    env = ctx.mapping(row.get("env") or {}, f"{where}: slot.env")
    if not all(isinstance(v, str) for v in env.values()):
        raise ValueError(f"{where}: slot.env values must be strings")
    secrets = manifest_secrets(row.get("secrets", {}), f"{where}: slot.secrets", env)
    live = ctx.mapping(doc.get("live") or {}, f"{where}: live")
    live_secrets = manifest_secrets(live.get("secrets", {}), f"{where}: live.secrets", {**env, **secrets})
    traced = traces.destination(doc)
    if traced is not None and defaults is None:
        # Such a deployment doesn't read the manifest, so nothing would start the hourly unit.
        raise ValueError(f"{where}: live.traces needs the agents' folder inside the host product")
    return Slot(env=cast(dict[str, str], env), secrets=secrets, live_secrets=live_secrets,
                proc_unmask=manifest_proc_unmask(row.get("proc_unmask", []), where),
                prompts=manifest_prompts(row["prompts"]) if "prompts" in row else None,
                jobs=ctx.live_jobs(doc), traces=traced)


# ---------------------------------------------------------------------------
# Pure decisions
# ---------------------------------------------------------------------------


def runner_version() -> str:
    """Bind the verdict and verification caches to the installed verifier and grader."""
    package = Path(__file__).resolve().parent
    files = {name: hashlib.sha256((package / name).read_bytes()).hexdigest()
             for name in ("slot.py", "context.py", "image.py", "reply_check.py", "secret_files.py", "settings.py")}
    identity = {"basis": "installed-runner-v2", "files": files}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def reusable(last: dict[str, object] | None, inputs: str, now: float, *, runner_version: str) -> bool:
    """Same inputs and runner: pass and fail stand, unknown stands for RETRY_S."""
    if not last or last.get("inputs_sha256") != inputs or last.get("runner_version") != runner_version:
        return False
    verdict = last.get("verdict")
    if verdict in ("pass", "fail"):
        return True
    at = last.get("at")
    return verdict == "unknown" and isinstance(at, (int, float)) and now - at < RETRY_S


def pin_role(committed: dict[str, object], role_dir: Path, *, traced: S3Prefix | None = None) -> dict[str, object]:
    """The committed config pointed at the staged role files by path and hash: the brief, the
    policies when staged, and each scheduled job's prompt. The config's `jobs` must name exactly the
    staged prompts (agent.yaml `live.jobs`), so no job runs an unpinned prompt."""
    def pinned(name: str) -> tuple[str, str]:
        return f"{ROLE_DIR}/{name}", hashlib.sha256((role_dir / name).read_bytes()).hexdigest()

    config = dict(committed)
    config["context_path"], config["context_sha256"] = pinned("CONTEXT.md")
    if (role_dir / "pinned-policies.md").is_file():
        config["policy_context_path"], config["policy_context_sha256"] = pinned("pinned-policies.md")
    jobs = ctx.mapping(config.get("jobs") or {}, "config jobs")
    staged = sorted(path.stem for path in (role_dir / "jobs").glob("*.md"))
    if sorted(jobs) != staged:
        raise ValueError("config jobs must match agent.yaml live.jobs")
    if jobs:
        config["jobs"] = {name: {**ctx.mapping(row, "config job"),
                                 **dict(zip(("prompt_path", "prompt_sha256"), pinned(f"jobs/{name}.md"), strict=True))}
                          for name, row in jobs.items()}
    config = pin_traces(config, traced)
    config = pin_leads(config, (role_dir / ctx.LEAD_BRIEF).is_file() and pinned(ctx.LEAD_BRIEF) or None)
    staged = (role_dir / ctx.WIKI_PROMPT).is_file() and (role_dir / ctx.WIKI_SCAN_RULES).is_file()
    config = pin_wiki(config, (pinned(ctx.WIKI_PROMPT), pinned(ctx.WIKI_SCAN_RULES)[0]) if staged else None)
    return pin_reports(config, pinned(ctx.REPORT_RULES) if (role_dir / ctx.REPORT_RULES).is_file() else None)


#: The wiki working copy and the notes inbox, under the state directory (`krepis.agent_slot.wiki` mounts only that).
WIKI_REPO = "wiki"
WIKI_INBOX = "wiki-inbox"


def pin_wiki(config: dict[str, object], files: tuple[tuple[str, str], str] | None) -> dict[str, object]:
    """The wiki (`wiki`) gets the staged consolidation prompt by path and hash, the staged scan rules, and its working
    copy and inbox under the state directory: the committed config names none of them, so none can drift, and the
    bench, whose state directory is its own, never sees the live notes."""
    if "wiki" not in config:
        if files is not None:
            raise ValueError("agent.yaml live.wiki needs config wiki")
        return config
    wiki = ctx.mapping(config["wiki"], "config wiki")
    if files is None or {"repo_path", "inbox_path", "prompt_path", "prompt_sha256", "secret_scan_config"} & set(wiki):
        raise ValueError("config wiki takes its prompt and scan rules from agent.yaml live.wiki, and its folders from "
                         "state_path")
    (prompt_path, prompt_sha256), rules = files
    state = Path(str(config["state_path"])).parent
    return {**config, "wiki": {**wiki, "repo_path": f"{state}/{WIKI_REPO}", "inbox_path": f"{state}/{WIKI_INBOX}",
                               "prompt_path": prompt_path, "prompt_sha256": prompt_sha256,
                               "secret_scan_config": rules}}


#: Saved reports wait here, under the state directory, until the wiki job publishes them.
REPORTS_OUTBOX = "reports-outbox"


def report_settings(config: dict[str, object]) -> dict[str, object] | None:
    """An explicit null switches off shared report settings."""
    reports = config.get("reports")
    return None if reports is None else ctx.mapping(reports, "config reports")


def pin_reports(config: dict[str, object], rules: tuple[str, str] | None) -> dict[str, object]:
    """Reports (`reports`) get the staged rules by path and hash and their outbox under the state directory, which the
    wiki job mounts: the committed config names none of them. It keeps the link base and word limit."""
    reports = report_settings(config)
    if reports is None:
        if rules is not None:
            raise ValueError("agent.yaml live.reports needs config reports")
        return config
    if rules is None or {"rules_path", "rules_sha256", "outbox_path"} & set(reports):
        raise ValueError("config reports takes its rules from agent.yaml live.reports, and its outbox from state_path")
    state = Path(str(config["state_path"])).parent
    return {**config, "reports": {**reports, "rules_path": rules[0], "rules_sha256": rules[1],
                                  "outbox_path": f"{state}/{REPORTS_OUTBOX}"}}


def pin_traces(config: dict[str, object], traced: S3Prefix | None) -> dict[str, object]:
    """An agent with agent.yaml `live.traces` writes its traces under the state directory, where the host takes them
    (`traces.store`). The committed config never names the folder, so the bench's and the live agent's stay apart."""
    if "traces_path" in config:
        raise ValueError("config takes its traces_path from agent.yaml live.traces and state_path")
    if traced is None:
        return config
    return {**config, "traces_path": f"{Path(ctx.text(config, 'state_path', 'config')).parent}/{traces.place(traced)}"}


def pin_leads(config: dict[str, object], brief: tuple[str, str] | None) -> dict[str, object]:
    """API track leads (`leads.run`) get the staged brief by path and hash, the folder under the state directory that
    the host reads (`lead_run.RUNS`) and the one each run's sandbox writes (`lead_run.WORK`): the committed config names
    none of them, so none can drift, and both folders lie outside the teammate's sandbox folder."""
    leads = ctx.mapping(config.get("leads") or {}, "config leads")
    if "run" not in leads:
        if brief is not None:
            raise ValueError("agent.yaml live.lead_brief needs config leads.run")
        return config
    run = ctx.mapping(leads["run"], "config leads.run")
    if brief is None or {"brief_path", "brief_sha256", "out_path", "workdir"} & set(run):
        raise ValueError("config leads.run takes its brief from agent.yaml live.lead_brief, and its folders from state_path")
    state = Path(str(config["state_path"])).parent
    return {**config, "leads": {**leads, "run": {**run, "brief_path": brief[0], "brief_sha256": brief[1],
                                                 "out_path": f"{state}/{lead_run.RUNS}", "workdir": f"{state}/{lead_run.WORK}"}}}


def slot_config(committed: dict[str, object], role_dir: Path, *, traced: S3Prefix | None = None) -> dict[str, object]:
    """Enable the committed config for the bench with fresh state and pinned role files. The bash
    tool's workdir moves into the run directory too: the bench's root filesystem is read-only, and
    a bench must not see the live agent's files."""
    config = pin_role({**committed, "state_path": f"{SLOT_MOUNT}/state/state.db"}, role_dir, traced=traced)
    config = {**config, "enabled": True}
    if "bash" in config:
        config["bash"] = {**ctx.mapping(config["bash"], "config bash"), "workdir": f"{SLOT_MOUNT}/work"}
    return config


def script_events(inputs: str, prompts: Sequence[object]) -> list[dict[str, str]]:
    """Every bench prompt as a DM, and the model prompts again as a channel
    mention: the two ways a message reaches the agent. Ids are unique per SHA."""
    events: list[dict[str, str]] = []
    for prompt in prompts:
        case, text, kind = (str(getattr(prompt, a)) for a in ("case", "text", "kind"))
        events.append({"event_id": f"slot-{inputs[:12]}-dm-{case}", "kind": "dm", "text": text})
        if kind != "command":  # a command answers locally; one audience proves it
            events.append({"event_id": f"slot-{inputs[:12]}-ch-{case}", "kind": "mention", "text": text})
    return events


Score = Callable[..., dict[str, object]]


def grade(events: Sequence[dict[str, str]], results: Sequence[dict[str, object]], *, brief: str,
          score: Score, compared: frozenset[str] = frozenset()) -> list[dict[str, object]]:
    """One graded case per scripted event, by the installed reply check. A missing result is
    a failed case (`answered`), never skipped. For each case named in `compared` (the data
    questions), the DM and mention replies must state the same numbers, or both fail `consistent`."""
    by_id = {str(r.get("event_id")): r for r in results}
    cases: list[dict[str, object]] = []
    replies: list[str | None] = []
    for event in events:
        result = by_id.get(event["event_id"], {})
        delivered = result.get("status") == "delivered"
        reply = result.get("reply") if delivered else None
        seconds = result.get("seconds") if delivered else None
        steps = result.get("steps")
        scored = score(event["text"], reply if isinstance(reply, str) else None,
                       float(seconds) if isinstance(seconds, (int, float)) else None, brief=brief,
                       steps=steps if isinstance(steps, int) and not isinstance(steps, bool) else None)
        cases.append({"event_id": event["event_id"], "audience": event["kind"],
                      "case": scored["case"], "passed": scored["passed"], "failed": scored["failed"],
                      "style": scored.get("style") or [], "reasons": scored.get("reasons") or [],
                      "seconds": scored["seconds"], "status": result.get("status") or "missing",
                      "served": result.get("served"), "error": result.get("error")})
        replies.append(reply if isinstance(reply, str) else None)
    _compare(cases, replies, compared)
    for event, case, reply in zip(events, cases, replies, strict=True):
        if not case["passed"] or case["style"]:
            # The reply goes to the journal only, never into the record: bench prompts are fixed, so
            # it holds no person's conversation, but the S3 and Postgres records carry no reply text.
            print(json.dumps({"event": "agent_slot_case_failed" if not case["passed"] else "agent_slot_case_style",
                              "event_id": event["event_id"],
                              "audience": event["kind"], "case": case["case"], "failed": case["failed"],
                              "style": case["style"], "reasons": case["reasons"], "status": case["status"],
                              # A case that passed with a wording miss logs its codes only: the reply stays out.
                              "excerpt": reply[:EXCERPT_CHARS] if reply is not None and not case["passed"]
                              else None},
                             sort_keys=True))
    return cases


def _compare(cases: list[dict[str, object]], replies: Sequence[str | None], compared: frozenset[str]) -> None:
    """Fail both audiences of a data question whose two replies state different numbers. A pair
    with a missing reply already failed `answered`; there is nothing to compare."""
    seen: dict[str, int] = {}
    for i, case in enumerate(cases):
        name = str(case["case"])
        if name not in compared:
            continue
        j = seen.setdefault(name, i)
        first, second = replies[j], replies[i]
        if j == i or first is None or second is None or reply_check.consistent(first, second):
            continue
        for k in (j, i):
            cases[k]["failed"] = [*cast(list[str], cases[k]["failed"]), reply_check.PAIR_CHECK]
            cases[k]["passed"] = False


#: How much of a failed reply the slot's log line shows.
EXCERPT_CHARS = 300


# A model that couldn't be asked (no way to it, at its limit, out of credit, down) says nothing about the candidate itself.
ROUTER_UNAVAILABLE = frozenset({"router_request_failed", "model_limit", "model_credit", "model_down"})


def style_misses(cases: Sequence[dict[str, object]]) -> int:
    return sum(len(cast(list[str], c.get("style") or [])) for c in cases)


#: Style misses rising over this many benches in a row (each higher than the one before) turns the
#: slot's check to attention: wording is drifting even though no bench is refused for it.
STYLE_RISE_RUNS = 3


def style_rising(trend: Sequence[int]) -> bool:
    recent = list(trend)[-(STYLE_RISE_RUNS + 1):]
    return len(recent) == STYLE_RISE_RUNS + 1 and all(a < b for a, b in zip(recent, recent[1:], strict=False))  # each with the next: the last has none


def rerun_failed(cases: list[dict[str, object]], events: Sequence[dict[str, str]],
                 bench: Callable[[str, list[dict[str, str]]], list[dict[str, object]]]) -> list[dict[str, object]]:
    """Each failed case benched once more, both its audiences, under fresh event ids. A case that passes the second
    time passes, marked `flaky` with its first failure kept; one that fails twice fails. Model replies vary, so one
    miss of a judged case is noise until it repeats (the bounded retry of pytest-rerunfailures, counted, not hidden)."""
    failed = {str(c["case"]) for c in cases if not c["passed"] and c.get("error") not in ROUTER_UNAVAILABLE}
    again = [event for event, case in zip(events, cases, strict=True) if str(case["case"]) in failed]
    if not again:
        return cases
    second = bench("rerun", [{**event, "event_id": f"{event['event_id']}-again"} for event in again])
    passed = {name for name in failed if all(c["passed"] for c in second if str(c["case"]) == name)}
    # Every row of a rerun case takes its own rerun's reading under its own id, with its first result kept beside it:
    # a second failure is what the verdict names, a recovery is counted as flaky, and a row the router could not serve
    # the second time makes the verdict unknown (retried after RETRY_S), never hidden and never copied to another row.
    retried = {str(c["event_id"]).removesuffix("-again"): c for c in second}
    return [{**retried[str(case["event_id"])], "event_id": case["event_id"], "retried": True,
             "first_failed": case["failed"], "flaky": str(case["case"]) in passed and not case["passed"]}
            if str(case["case"]) in failed else case for case in cases]


def verdict_of(cases: Sequence[dict[str, object]]) -> tuple[str, str]:
    if not cases:
        return "unknown", "no case was graded"
    bad = [c for c in cases if not c["passed"]]
    if not bad:
        misses = style_misses(cases)
        flaky = sum(1 for c in cases if c.get("flaky"))
        return "pass", f"{len(cases)}/{len(cases)} cases passed the reply check" + (
            f" ({misses} style {'miss' if misses == 1 else 'misses'} recorded)" if misses else "") + (
            f" ({flaky} only on a second try)" if flaky else "")
    unserved = [c for c in bad if c.get("error") in ROUTER_UNAVAILABLE]
    if unserved:
        return "unknown", f"router could not serve {len(unserved)}/{len(cases)} cases ({unserved[0]['error']})"
    named = "; ".join(f"{c['audience']}:{c['case']} {','.join(cast(list[str], c['failed']))}"
                      + (" (also on a second try)" if c.get("retried") else "") for c in bad[:6])
    return "fail", f"{len(cases) - len(bad)}/{len(cases)} passed; failed: {named}"[:400]


# ---------------------------------------------------------------------------
# Podman
# ---------------------------------------------------------------------------


def run_command(argv: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)


class StepFailed(Exception):
    """A harness or run step that failed: the verdict is unknown, never fail."""


@contextmanager
def slot_secrets(agent: str, secrets: dict[str, str], resolve: Callable[[str], str],
                 cleanup: list[str], settings: Settings) -> Generator[Path | None, None, None]:
    """The run's credential directory; any incomplete cleanup is appended to `cleanup` (reported
    on the run's record), never raised, so it cannot replace the run's outcome."""
    if not secrets:
        yield None
        return
    directory = Path(settings.slot_secrets) / agent / "secrets"
    mount = partial(secret_files.mount_ramfs, binary=settings.mount)
    release = partial(secret_files.unmount, binary=settings.umount)
    try:
        secret_files.write(directory, secrets, resolve, mount=mount)
    except secret_files.Refused as refused:
        cleanup += secret_files.remove(directory, release=release)
        raise StepFailed(str(refused)) from None
    try:
        yield directory
    finally:
        cleanup += secret_files.remove(directory, release=release)


#: Per-line budget in a step failure's reason; the whole reason is cut at 400 (the record's).
LINE_CHARS = 110


def error_lines(proc: subprocess.CompletedProcess[str]) -> str:
    """A failed process's own words, cut to fit a record: the first error lines even when teardown adds
    diagnostic noise, and the last."""
    lines = [line.strip()[:LINE_CHARS] for line in (proc.stderr or proc.stdout or "").splitlines() if line.strip()]
    kept = lines if len(lines) <= 3 else [*lines[:2], "...", lines[-1]]
    return " | ".join(kept)


def _ok(proc: subprocess.CompletedProcess[str], what: str) -> str:
    if proc.returncode != 0:
        raise StepFailed(f"{what} exited {proc.returncode}: {error_lines(proc)}"[:400])
    return proc.stdout.strip()


def run_argv(image: str, slot: Slot, run_dir: Path, *, agent: str, cgroup: str,
             settings: Settings, secrets: Path | None = None) -> list[str]:
    """Run the isolated container below the caller's delegated service cgroup."""
    argv = [*podman("run", cgroup=cgroup, binary=settings.podman), "--rm", f"--name=agent-slot-{agent}", "--pull=never",
            "--read-only", "--read-only-tmpfs=true", "--cap-drop=all",
            "--security-opt=no-new-privileges", "--userns=auto", f"--network={network.BRIDGE}",
            f"--volume={run_dir}:{SLOT_MOUNT}:rw,U", f"--volume={run_dir / 'role'}:{ROLE_DIR}:ro,U"]
    if slot.proc_unmask:
        argv.append(f"--security-opt=unmask={':'.join(slot.proc_unmask)}")
    argv += [f"--env={k}={v}" for k, v in sorted(slot.env.items())]
    if secrets is not None:
        # Credentials are ramfs files read through NAME_FILE, never values in the OCI config.
        argv += [f"--volume={secrets}:{secret_files.MOUNT}:ro,U"]
        argv += [f"--env={k}={v}" for k, v in secret_files.file_bindings(list(slot.secrets)).items()]
    return argv + [image, "script", "--config", f"{SLOT_MOUNT}/config.json",
                   "--events", f"{SLOT_MOUNT}/events.json", "--outbox", f"{SLOT_MOUNT}/outbox.jsonl",
                   "--results", f"{SLOT_MOUNT}/results.json",
                   "--deadline-seconds", str(SCRIPT_DEADLINE_S)]


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------


def _json_file(path: Path) -> dict[str, object] | None:
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return cast(dict[str, object], value) if isinstance(value, dict) else None


def prepare_run_dir(run_dir: Path, *, config: dict[str, object], events: list[dict[str, str]]) -> None:
    """Everything the container reads, copied into one directory it owns (`:U`), so a
    user-namespaced container never needs the live agent's private files' permissions."""
    (run_dir / "state").mkdir(parents=True)
    if "traces_path" in config:
        (run_dir / PurePosixPath(cast(str, config["traces_path"])).relative_to(SLOT_MOUNT)).mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(config, sort_keys=True))
    (run_dir / "events.json").write_text(json.dumps(events, sort_keys=True))


def plan_sign_in(committed: dict[str, object], state: Path) -> str | None:
    """Give the bench a snapshot it cannot refresh. Only the provider authenticates the JWT."""
    try:
        model = ctx.router_model(committed)
    except ValueError:
        return None
    if not model.endswith(PLAN_MODEL):
        return None
    try:
        live = Path(ctx.text(committed, "state_path", "config")).parent
        folder = agent_folder.open_folder(live, "codex")
        try:
            raw = agent_folder.read(folder, "auth.json", 1024 * 1024)
        finally:
            os.close(folder)
        auth = ctx.mapping(json_document(raw.decode()), "auth")
        mode = auth.get("auth_mode")
        if mode != "chatgpt":
            return "unreadable"
        source = ctx.mapping(auth.get("tokens"), "tokens")
        tokens = {key: ctx.text(source, key, "tokens") for key in ("access_token", "id_token", "account_id")}
        token = re.fullmatch(r"[\w-]+\.([\w-]+={0,2})\.[\w-]+", tokens["access_token"], re.ASCII)
        if not token:
            return "unreadable"
        payload = token[1]
        claims = base64.b64decode(payload + "=" * (-len(payload) % 4), altchars=b"-_", validate=True)
        exp = ctx.mapping(json_document(claims.decode()), "payload").get("exp")
        if isinstance(exp, bool) or not isinstance(exp, (int, float)) or not math.isfinite(exp):
            return "unreadable"
    except FileNotFoundError:
        return "missing"
    except (OSError, ValueError, RecursionError, OverflowError):
        return "unreadable"

    now = datetime.now(timezone.utc)
    if exp <= now.timestamp() + 30 * 60:
        return "expires"
    directory = state / "codex"
    directory.mkdir(mode=0o700)
    fd = os.open(directory / "auth.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as output:
        json.dump({"auth_mode": mode, "tokens": {**tokens, "refresh_token": ""},
                   "last_refresh": now.isoformat(), "OPENAI_API_KEY": None}, output)
    return "copied"


Lock = Callable[[], AbstractContextManager[bool]]


def execute(*, agent: str, sha: str, repo: Path, run: Runner, work: Path, cgroup: str,
            settings: Settings, release: signed.Release, lock: Lock, verified: Path, s3: ObjectStore,
            resolve_secret: Callable[[str], str] | None = None) -> dict[str, object]:
    """Pull and verify the pinned image, bench it with the role mounted, grade it. Raises
    ImageRefused or StepFailed for an unknown."""
    started = time.monotonic()
    defaults = ctx.shared_defaults(settings.layout, settings.config_folder, directory=release.directory,
                                   source=(repo, release.id))
    slot = slot_manifest(repo, sha, agent, settings.layout, defaults)
    if slot.prompts is None:
        raise ValueError("slot.prompts are required")
    prompts = slot.prompts
    score = partial(reply_check.score, prompts=prompts, notices=tuple(settings.notices),
                    command_prefixes=tuple(settings.command_prefixes),
                    command_replies=tuple(settings.command_replies))
    pin = release.pin
    staged = ctx.stage(repo, sha, agent, work / "ctx", settings.layout, role=release.role, digest=pin.digest,
                       defaults=defaults, units=release.units)
    signed.pull(run, pin, podman=settings.podman)
    signature = signed.verify(run, pin, cosign=settings.cosign, cache=verified, runner_version=runner_version())
    build_s = round(time.monotonic() - started, 1)
    role_dir = work / "ctx" / "role"
    role = (role_dir / "CONTEXT.md").read_bytes()
    committed = ctx.config_document((work / "ctx" / "config.json").read_bytes())
    config = slot_config(committed, role_dir, traced=slot.traces)
    events = script_events(staged["agent_inputs_sha256"], prompts)
    resolve = resolve_secret or partial(secret_files.ssm_secret, region=settings.region)
    cleanup: list[str] = []
    compared = frozenset(p.case for p in prompts if p.kind in ("data", "lookup"))

    def bench(name: str, scripted: list[dict[str, str]]) -> list[dict[str, object]]:
        run_dir = work / name
        prepare_run_dir(run_dir, config=config, events=scripted)
        _ = shutil.copytree(role_dir, run_dir / "role")
        try:
            with lock() as held:
                if not held:
                    raise StepFailed(f"a host deploy held its lock for {LOCK_WAIT_S} s")
                with slot_secrets(agent, slot.secrets, resolve, cleanup, settings) as secrets:
                    argv = run_argv(pin.reference, slot, run_dir, agent=agent, cgroup=cgroup, secrets=secrets,
                                    settings=settings)
                    outcome = plan_sign_in(committed, run_dir / "state")
                    if outcome:
                        print(json.dumps({"event": "agent_slot_plan_sign_in", "agent": agent, "outcome": outcome}))
                    proc = run(argv, timeout=RUN_TIMEOUT_S)
        finally:
            # Also after a failed bench: its traces show what went wrong, and the folder goes with this run.
            if slot.traces is not None:
                traces.after_bench(agent, run_dir, s3, slot.traces)
        if proc.returncode != 0 and outcome == "copied":
            # The script's diagnostics may include credentials from its sign-in.
            raise StepFailed(f"podman run script exited {proc.returncode}")
        results_doc: object = None
        try:
            results_doc = json.loads((run_dir / "results.json").read_text())
        except (OSError, ValueError):
            pass
        if proc.returncode != 0 or not isinstance(results_doc, list):
            _ok(proc if proc.returncode != 0 else subprocess.CompletedProcess(proc.args, 1, "", "no results"),
                "podman run script")
        return grade(scripted, cast(list[dict[str, object]], results_doc),
                     brief=role.decode(errors="replace"), score=score, compared=compared)

    started = time.monotonic()
    cases = bench("run", events)
    if verdict_of(cases)[0] == "fail":
        cases = rerun_failed(cases, events, bench)
    run_s = round(time.monotonic() - started, 1)
    verdict, reason = verdict_of(cases)
    return {"inputs_sha256": staged["agent_inputs_sha256"], "image": pin.reference,
            "image_digest": pin.digest, "signature": signature["signature"], "verdict": verdict,
            "reason": reason, "cases": cases, "build_s": build_s, "run_s": run_s,
            "flaky": sum(1 for c in cases if c.get("flaky")),
            **({"cleanup_error": "; ".join(cleanup)[:400]} if cleanup else {})}


# ---------------------------------------------------------------------------
# Publish
# ---------------------------------------------------------------------------


class ObjectStore(Protocol):
    def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]: ...

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str,
                   IfNoneMatch: str = ...) -> object: ...


class InputStore(ObjectStore, Protocol):
    def list_objects_v2(self, **kwargs: str) -> Mapping[str, object]: ...


def s3_client(region: str) -> InputStore:  # pragma: no cover - live
    import boto3  # pyright: ignore[reportMissingTypeStubs]
    return cast(InputStore, boto3.client("s3", region_name=region))  # pyright: ignore[reportUnknownMemberType]


def check_id(agent: str) -> str:
    return f"agent-slot-{agent}"


def label(agent: str) -> str:
    return f"Staging slot: {agent}'s image at the latest main commit"


IMAGE_REASONS = frozenset({signed.UNPINNED, signed.PULL_FAILED, signed.SIGNATURE_UNVERIFIED, signed.TOOL_MISSING,
                           signed.RELEASE_UNREADABLE})


def envelope(record: dict[str, object], cadence_minutes: int) -> dict[str, object]:
    """The fleet check envelope: ok on a pass, error on a fail or on an image that cannot be
    benched (its reason code), attention on any other unknown."""
    agent = str(record["agent"])
    status = {"pass": "ok", "fail": "error"}.get(str(record["verdict"]), "attention")
    if str(record.get("reason") or "").split(":", 1)[0] in IMAGE_REASONS:
        status = "error"
    if (record.get("store_error") or record.get("cleanup_error")) and status == "ok":
        status = "attention"
    if style_rising(cast(list[int], record.get("style_trend") or [])) and status == "ok":
        status = "attention"
    sha = str(record.get("ops_sha") or "")
    summary = (f"{agent} image at main {sha[:12] or '(none)'}: {record['verdict']}"
               + (" (reused)" if record.get("reused") else "") + f" — {record['reason']}")[:500]
    findings: list[dict[str, object]] = [{"key": k, "detail": str(record[k])} for k in
                                         ("ops_sha", "config_release", "image_digest", "signature", "inputs_sha256",
                                          "runner_version", "reason", "store_error", "cleanup_error") if record.get(k)]
    if style_rising(cast(list[int], record.get("style_trend") or [])):
        findings.append({"key": "style_rising", "detail": f"style misses rose {STYLE_RISE_RUNS} benches in a row: "
                         + ",".join(str(n) for n in cast(list[int], record["style_trend"])[-(STYLE_RISE_RUNS + 1):])})
    for c in cast(list[dict[str, object]], record.get("cases") or []):
        detail = "passed" if c["passed"] else "failed: " + ",".join(cast(list[str], c["failed"]))
        if c.get("style"):
            detail += "; style: " + ",".join(cast(list[str], c["style"]))
        findings.append({"key": f"case:{c['audience']}:{c['case']}", "detail": detail})
    return {"schema_version": 1, "check_id": check_id(agent),
            "label": label(agent),
            "ran_at": record["ran_at"], "status": status, "summary": summary,
            "cadence_minutes": cadence_minutes, "deep_link": None, "findings": findings}


def publish(s3: ObjectStore, record: dict[str, object], settings: Settings) -> None:
    agent = str(record["agent"])
    prefix = settings.check_path(check_id(agent))
    keys: list[tuple[str, dict[str, object]]] = [(f"{prefix}/latest.json", envelope(record, settings.slot_cadence))]
    if record.get("ops_sha"):
        keys.append((f"{prefix}/runs/{record['ops_sha']}.json", record))
    keys.append((f"{prefix}/record.json", record))
    for key, body in keys:
        s3.put_object(Bucket=settings.bucket, Key=key, Body=json.dumps(body, indent=1, sort_keys=True).encode(),
                      ContentType="application/json")


def slot_run(*, agent: str, s3: ObjectStore, repo: Path, state_dir: Path, run: Runner, settings: Settings, now: datetime, cgroup: str,
             store_fn: Callable[[dict[str, object]], str | None], release_fn: Callable[[], signed.Release], lock: Lock,
             execute_fn: Callable[..., dict[str, object]] = execute) -> dict[str, object]:
    ran_at = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    record: dict[str, object] = {"schema_version": 1, "agent": agent, "ran_at": ran_at,
                                 "run_id": f"{agent}/{now.strftime('%Y%m%dT%H%M%SZ')}", "reused": False,
                                 "runner_version": None}
    state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    last_path = state_dir / "last.json"
    last = _json_file(last_path)
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--verify", f"{settings.ref}^{{commit}}"],
            text=True, timeout=30).strip()
    except (OSError, subprocess.SubprocessError) as error:
        sha, why = None, f"{settings.ref} unreadable: {type(error).__name__}"
    else:
        why = ""
    executed = False
    #: When this run only carried a verdict forward, the time that verdict was reached. A
    #: carried verdict keeps it: restamping it would let every new main commit restart an
    #: `unknown`'s RETRY_S, so with main moving more often than hourly it would never retry.
    reached_at: object = None
    if sha is None:
        record.update(verdict="unknown", reason=why)
    else:
        record["ops_sha"] = sha
        try:
            version = runner_version()
            record["runner_version"] = version
            release = release_fn()  # the pin and the role, read once for the whole run
            record.update(config_release=release.id, image=release.pin.reference, image_digest=release.pin.digest)
            signed.require_pinned(release.pin)
            ctx.require_release(repo, sha, settings.config_folder, release.id)
            defaults = ctx.shared_defaults(settings.layout, settings.config_folder, directory=release.directory,
                                           source=(repo, release.id))
            with tempfile.TemporaryDirectory(prefix=f"agent-slot-{agent}-", dir=state_dir) as tmp:
                work = Path(tmp)
                inputs = ctx.stage(repo, sha, agent, work / "probe", settings.layout, role=release.role,
                                   digest=release.pin.digest, defaults=defaults,
                                   units=release.units)["agent_inputs_sha256"]
                record["inputs_sha256"] = inputs
                # A pass stands only while its exact image is still local: the live unit cannot pull.
                if reusable(last, inputs, now.timestamp(), runner_version=version) and (
                        last is not None and (last.get("verdict") != "pass" or signed.present(
                            run, podman=settings.podman, reference=release.pin.reference))):
                    assert last is not None
                    record.update({k: last.get(k) for k in ("inputs_sha256", "image", "image_digest", "signature",
                                                             "verdict", "reason", "cases", "build_s", "run_s", "flaky")})
                    record.update(reused=last.get("ops_sha") != sha,
                                  reused_from=last.get("reused_from") or last.get("ops_sha"))
                    reached_at = last.get("at")
                else:
                    executed = True
                    record.update(execute_fn(agent=agent, sha=sha, repo=repo, run=run, work=work, s3=s3,
                                             cgroup=cgroup, settings=settings, release=release, lock=lock,
                                             verified=state_dir / "verified"))
        except signed.ImageRefused as error:
            record.update(verdict="unknown", reason=str(error)[:400])
        except (StepFailed, ValueError, OSError, subprocess.SubprocessError) as error:
            record.update(verdict="unknown", reason=f"{type(error).__name__}: {error}"[:400])
    previous = cast(list[int], (last or {}).get("style_trend") or [])
    record["style_trend"] = ((previous + [style_misses(cast(list[dict[str, object]], record.get("cases") or []))])
                             if executed and record.get("cases") else previous)[-(STYLE_RISE_RUNS + 1):]
    same = not executed and last is not None and all(record.get(k) == last.get(k)
                              for k in ("ops_sha", "config_release", "inputs_sha256", "runner_version", "verdict",
                                        "reason"))
    if same:
        # Nothing changed since the last run: no model call was made, no row is written. The
        # envelope alone is republished, so the console's staleness stays a true liveness signal.
        record = {**cast(dict[str, object], last), "ran_at": ran_at, "unchanged": True}
        s3.put_object(Bucket=settings.bucket, Key=f"{settings.check_path(check_id(agent))}/latest.json",
                      Body=json.dumps(envelope(record, settings.slot_cadence), indent=1, sort_keys=True).encode(),
                      ContentType="application/json")
        return record
    error = store_fn(record)
    if error:
        record["store_error"] = f"metrics not queued: {error}"
    publish(s3, record, settings)
    remembered = {k: record.get(k) for k in ("agent", "ops_sha", "config_release", "inputs_sha256", "runner_version",
                                            "image", "image_digest", "signature", "verdict", "reason", "cases",
                                            "run_id", "reused", "reused_from", "build_s", "run_s", "style_trend",
                                            "flaky")}
    remembered["at"] = reached_at if isinstance(reached_at, (int, float)) else now.timestamp()
    tmp_path = last_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(remembered, sort_keys=True))
    os.replace(tmp_path, last_path)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run",))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--agent", required=True)
    args = parser.parse_args(argv)
    if not ctx.AGENT.fullmatch(args.agent):
        parser.refuse("agent name refused")
    settings, _ = Settings.load(args.config)
    repo = Path(settings.repo)
    state_dir = Path(settings.state_root) / args.agent
    connect = partial(metrics.connect_store, settings.metrics_dsn_parameter, region=settings.region)
    store = partial(metrics.store, connect=connect)
    outbox = Path(settings.state_root) / "metrics-outbox"
    try:
        metrics.flush_metrics(outbox, window_at=metrics.metrics_write_window, store_row=store)
    except (OSError, ValueError, RuntimeError) as exc:
        print(json.dumps({"event": "agent_slot_metrics", "status": "error", "reason": type(exc).__name__}))
    record = slot_run(agent=args.agent, s3=s3_client(settings.region), repo=repo,
                      state_dir=state_dir, run=run_command, settings=settings, now=datetime.now(timezone.utc),
                      cgroup=enter_leaf(own_cgroup(PROC_CGROUP.read_text())), execute_fn=execute,
                      store_fn=partial(metrics.queue_metrics, outbox=outbox),
                      release_fn=partial(signed.read_release, args.config, args.agent),
                      lock=partial(signed.shared_deploy_lock, Path(settings.deploy_root), wait=LOCK_WAIT_S))
    print(json.dumps({k: record.get(k) for k in ("agent", "ops_sha", "verdict", "reason", "reused",
                                                 "image_digest", "unchanged", "store_error")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
