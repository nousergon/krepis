"""Bench the pinned, signed agent image with the inputs at an exact commit."""
from __future__ import annotations

import hashlib
import json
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
from pathlib import Path
from typing import Protocol, cast

from krepis.safe_arguments import ArgumentParser
from krepis.strict_config import json_document

from . import context as ctx
from . import lead_run
from . import image as signed
from . import metrics, network, reply_check, secret_files
from .image import Runner
from .reply_check import Prompt
from .settings import Settings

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

    config: str  # the agent's committed runtime config, a path in this repository
    env: dict[str, str]  # the live unit's model-route environment, names only, no secrets
    secrets: dict[str, str] = field(default_factory=dict)  # target environment variable -> SSM parameter
    prompts: tuple[Prompt, ...] | None = None
    live_secrets: dict[str, str] = field(default_factory=dict)  # live unit only (agent.yaml `live.secrets`)
    proc_unmask: tuple[str, ...] = ()  # agent.yaml `slot.proc_unmask`, for the bench and the live unit alike
    jobs: dict[str, str] = field(default_factory=dict)  # job name -> systemd calendar (agent.yaml `live.jobs`)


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


def _secrets(raw: object, where: str, taken: Mapping[str, object]) -> dict[str, str]:
    secrets = ctx.mapping(raw, where)
    if any(not secret_files.TARGET.fullmatch(target) or target in taken
           or not isinstance(parameter, str) or not re.fullmatch(r"/(?:[\w.-]+/)*[\w.-]+", parameter, re.ASCII)
           for target, parameter in secrets.items()):
        raise ValueError(f"{where}: invalid secret target or SSM parameter")
    return cast(dict[str, str], secrets)


def slot_manifest(repo: Path, commit: str, agent: str, layout: ctx.Layout) -> Slot:
    where = layout.manifest(agent)
    _, doc = ctx.manifest_document(repo, commit, agent, layout)
    row = ctx.mapping(doc.get("slot"), f"{where}: slot")
    env = ctx.mapping(row.get("env") or {}, f"{where}: slot.env")
    if not all(isinstance(v, str) for v in env.values()):
        raise ValueError(f"{where}: slot.env values must be strings")
    secrets = _secrets(row.get("secrets", {}), f"{where}: slot.secrets", env)
    live = ctx.mapping(doc.get("live") or {}, f"{where}: live")
    live_secrets = _secrets(live.get("secrets", {}), f"{where}: live.secrets", {**env, **secrets})
    text = ctx.text
    return Slot(config=text(row, "config", "slot"),
                env=cast(dict[str, str], env), secrets=secrets, live_secrets=live_secrets,
                proc_unmask=manifest_proc_unmask(row.get("proc_unmask", []), where),
                prompts=manifest_prompts(row["prompts"]) if "prompts" in row else None,
                jobs={name: calendar for name, (_, calendar) in ctx.live_jobs(doc).items()})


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


def pin_role(committed: dict[str, object], role_dir: Path) -> dict[str, object]:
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


def pin_reports(config: dict[str, object], rules: tuple[str, str] | None) -> dict[str, object]:
    """Reports (`reports`) get the staged rules by path and hash and their outbox under the state directory, which the
    wiki job mounts: the committed config names none of them. It keeps the link base and word limit."""
    if "reports" not in config:
        if rules is not None:
            raise ValueError("agent.yaml live.reports needs config reports")
        return config
    reports = ctx.mapping(config["reports"], "config reports")
    if rules is None or {"rules_path", "rules_sha256", "outbox_path"} & set(reports):
        raise ValueError("config reports takes its rules from agent.yaml live.reports, and its outbox from state_path")
    state = Path(str(config["state_path"])).parent
    return {**config, "reports": {**reports, "rules_path": rules[0], "rules_sha256": rules[1],
                                  "outbox_path": f"{state}/{REPORTS_OUTBOX}"}}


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


def slot_config(committed: dict[str, object], role_dir: Path) -> dict[str, object]:
    """Enable the committed config for the bench with fresh state and pinned role files. The bash
    tool's workdir moves into the run directory too: the bench's root filesystem is read-only, and
    a bench must not see the live agent's files."""
    config = pin_role({**committed, "state_path": f"{SLOT_MOUNT}/state/state.db"}, role_dir)
    config = {**config, "enabled": True}
    if "bash" in config:
        config["bash"] = {**ctx.mapping(config["bash"], "config bash"), "workdir": f"{SLOT_MOUNT}/work"}
    return config


def script_events(sha: str, prompts: Sequence[object]) -> list[dict[str, str]]:
    """Every bench prompt as a DM, and the model prompts again as a channel
    mention: the two ways a message reaches the agent. Ids are unique per SHA."""
    events: list[dict[str, str]] = []
    for prompt in prompts:
        case, text, kind = (str(getattr(prompt, a)) for a in ("case", "text", "kind"))
        events.append({"event_id": f"slot-{sha[:12]}-dm-{case}", "kind": "dm", "text": text})
        if kind != "command":  # a command answers locally; one audience proves it
            events.append({"event_id": f"slot-{sha[:12]}-ch-{case}", "kind": "mention", "text": text})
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
    for event, case, reply in zip(events, cases, replies):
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


# Transport failures carry no verdict about the candidate itself.
ROUTER_UNAVAILABLE = frozenset({"router_request_failed"})


def style_misses(cases: Sequence[dict[str, object]]) -> int:
    return sum(len(cast(list[str], c.get("style") or [])) for c in cases)


#: Style misses rising over this many benches in a row (each higher than the one before) turns the
#: slot's check to attention: wording is drifting even though no bench is refused for it.
STYLE_RISE_RUNS = 3


def style_rising(trend: Sequence[int]) -> bool:
    recent = list(trend)[-(STYLE_RISE_RUNS + 1):]
    return len(recent) == STYLE_RISE_RUNS + 1 and all(a < b for a, b in zip(recent, recent[1:]))


def verdict_of(cases: Sequence[dict[str, object]]) -> tuple[str, str]:
    if not cases:
        return "unknown", "no case was graded"
    bad = [c for c in cases if not c["passed"]]
    if not bad:
        misses = style_misses(cases)
        return "pass", f"{len(cases)}/{len(cases)} cases passed the reply check" + (
            f" ({misses} style {'miss' if misses == 1 else 'misses'} recorded)" if misses else "")
    unserved = [c for c in bad if c.get("error") in ROUTER_UNAVAILABLE]
    if unserved:
        return "unknown", f"router could not serve {len(unserved)}/{len(cases)} cases ({unserved[0]['error']})"
    named = "; ".join(f"{c['audience']}:{c['case']} {','.join(cast(list[str], c['failed']))}" for c in bad[:6])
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


def _ok(proc: subprocess.CompletedProcess[str], what: str) -> str:
    """Keep the first error lines even when teardown adds diagnostic noise."""
    if proc.returncode != 0:
        lines = [line.strip()[:LINE_CHARS] for line in (proc.stderr or proc.stdout or "").splitlines()
                 if line.strip()]
        kept = lines if len(lines) <= 3 else [*lines[:2], "...", lines[-1]]
        raise StepFailed(f"{what} exited {proc.returncode}: {' | '.join(kept)}"[:400])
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
    (run_dir / "config.json").write_text(json.dumps(config, sort_keys=True))
    (run_dir / "events.json").write_text(json.dumps(events, sort_keys=True))


Lock = Callable[[], AbstractContextManager[bool]]


def execute(*, agent: str, sha: str, repo: Path, run: Runner, work: Path, cgroup: str,
            settings: Settings, release: signed.Release, lock: Lock, verified: Path,
            resolve_secret: Callable[[str], str] | None = None) -> dict[str, object]:
    """Pull and verify the pinned image, bench it with the role mounted, grade it. Raises
    ImageRefused or StepFailed for an unknown."""
    started = time.monotonic()
    slot = slot_manifest(repo, sha, agent, settings.layout)
    if slot.prompts is None:
        raise ValueError("slot.prompts are required")
    prompts = slot.prompts
    score = partial(reply_check.score, prompts=prompts, notices=tuple(settings.notices),
                    command_prefixes=tuple(settings.command_prefixes),
                    command_replies=tuple(settings.command_replies))
    pin = release.pin
    staged = ctx.stage(repo, sha, agent, work / "ctx", settings.layout, role=release.role, digest=pin.digest)
    signed.pull(run, pin, podman=settings.podman)
    signature = signed.verify(run, pin, cosign=settings.cosign, cache=verified, runner_version=runner_version())
    build_s = round(time.monotonic() - started, 1)
    role_dir = work / "ctx" / "role"
    role = (role_dir / "CONTEXT.md").read_bytes()
    committed = ctx.mapping(json_document(ctx.show(repo, sha, slot.config).decode()), slot.config)
    config = slot_config(committed, role_dir)
    events = script_events(sha, prompts)
    run_dir = work / "run"
    prepare_run_dir(run_dir, config=config, events=events)
    _ = shutil.copytree(role_dir, run_dir / "role")
    started = time.monotonic()
    cleanup: list[str] = []
    resolve = resolve_secret or partial(secret_files.ssm_secret, region=settings.region)
    with lock() as held:
        if not held:
            raise StepFailed(f"a host deploy held its lock for {LOCK_WAIT_S} s")
        with slot_secrets(agent, slot.secrets, resolve, cleanup, settings) as secrets:
            argv = run_argv(pin.reference, slot, run_dir, agent=agent, cgroup=cgroup, secrets=secrets,
                            settings=settings)
            proc = run(argv, timeout=RUN_TIMEOUT_S)
    run_s = round(time.monotonic() - started, 1)
    results_doc: object = None
    try:
        results_doc = json.loads((run_dir / "results.json").read_text())
    except (OSError, ValueError):
        pass
    if proc.returncode != 0 or not isinstance(results_doc, list):
        _ok(proc if proc.returncode != 0 else subprocess.CompletedProcess(proc.args, 1, "", "no results"),
            "podman run script")
    cases = grade(events, cast(list[dict[str, object]], results_doc),
                  brief=role.decode(errors="replace"), score=score,
                  compared=frozenset(p.case for p in prompts if p.kind in ("data", "lookup")))
    verdict, reason = verdict_of(cases)
    return {"inputs_sha256": staged["agent_inputs_sha256"], "image": pin.reference,
            "image_digest": pin.digest, "signature": signature["signature"], "verdict": verdict,
            "reason": reason, "cases": cases, "build_s": build_s, "run_s": run_s,
            **({"cleanup_error": "; ".join(cleanup)[:400]} if cleanup else {})}


# ---------------------------------------------------------------------------
# Publish
# ---------------------------------------------------------------------------


class ObjectStore(Protocol):
    def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]: ...

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str) -> object: ...


def s3_client(region: str) -> ObjectStore:  # pragma: no cover - live
    import boto3  # pyright: ignore[reportMissingTypeStubs]
    return cast(ObjectStore, boto3.client("s3", region_name=region))  # pyright: ignore[reportUnknownMemberType]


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
            with tempfile.TemporaryDirectory(prefix=f"agent-slot-{agent}-", dir=state_dir) as tmp:
                work = Path(tmp)
                inputs = ctx.stage(repo, sha, agent, work / "probe", settings.layout, role=release.role,
                                   digest=release.pin.digest)["agent_inputs_sha256"]
                record["inputs_sha256"] = inputs
                # A pass stands only while its exact image is still local: the live unit cannot pull.
                if reusable(last, inputs, now.timestamp(), runner_version=version) and (
                        last is not None and (last.get("verdict") != "pass" or signed.present(
                            run, podman=settings.podman, reference=release.pin.reference))):
                    assert last is not None
                    record.update({k: last.get(k) for k in ("inputs_sha256", "image", "image_digest", "signature",
                                                             "verdict", "reason", "cases", "build_s", "run_s")})
                    record.update(reused=last.get("ops_sha") != sha,
                                  reused_from=last.get("reused_from") or last.get("ops_sha"))
                    reached_at = last.get("at")
                else:
                    executed = True
                    record.update(execute_fn(agent=agent, sha=sha, repo=repo, run=run, work=work,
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
                                            "run_id", "reused", "reused_from", "build_s", "run_s", "style_trend")}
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
