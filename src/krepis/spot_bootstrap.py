"""Render the remote bootstrap script for an EC2 spot workload.

The script has a fixed procedure (environment, watchdog, interpreter) and a
tail that is data: which repositories to clone and which staged config files to
copy. :class:`SpotBootstrapSpec` holds that data.

This module only renders. `krepis.ssm_dispatcher` sends the script, so the
output is a pure function of the spec and can be tested without AWS.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, TypeVar, cast

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

__all__ = [
    "BOOTSTRAP_SIGNATURES",
    "MIN_CATEGORIES",
    "Clone",
    "ConfigCopy",
    "EgressProxy",
    "InlineBootstrap",
    "PrivilegeDrop",
    "RunLog",
    "SpotBootstrapSpec",
    "SsmSecret",
    "load_workloads",
    "render_bootstrap",
    "render_install_deps",
    "render_self_starting_user_data",
    "scan_for_inline_bootstraps",
]

#: Interpreter the workloads' ``requirements.txt`` files are resolved against.
#: The AMI's system python3 is not a substitute: its wheels differ.
PYTHON = "python3.12"

#: Seconds ``systemctl enable --now`` may take. A misdeclared unit blocks
#: forever, and without a limit it would use up the whole SSM budget silently.
SYSTEMCTL_ENABLE_TIMEOUT_SEC = 60


@dataclass(frozen=True)
class ConfigCopy:
    """One ``aws s3 cp`` from the staging prefix onto the spot.

    ``dest`` is an absolute path on the instance. It must be a path that the
    workload's own config resolver searches, otherwise the workload fails with
    `FileNotFoundError` at start, after a successful bootstrap. This module
    cannot check that; assert it in the consumer's tests.
    """

    source_name: str
    dest: str
    #: Directory to create first. Defaults to ``dest``'s parent.
    mkdir: str | None = None
    #: ``chown -R ec2-user:ec2-user`` this path after the copy. Needed when root
    #: creates the tree during bootstrap and ec2-user reads it.
    chown: str | None = None
    #: Shell condition gating this copy, e.g. ``"${STAGED_CONFIG}"``. Rendered
    #: as ``if [ <when> = "1" ]``; a skipped copy is announced in the output.
    #: The value must reach the spot through :attr:`SpotBootstrapSpec.exports`.
    when: str | None = None

    def parent(self) -> str:
        if self.mkdir:
            return self.mkdir
        return self.dest.rsplit("/", 1)[0] or "/"


@dataclass(frozen=True)
class Clone:
    """One additional repository checkout on the spot.

    For a workload that imports modules of a sibling repository.
    """

    repo_url: str
    checkout: str
    branch: str | None = None
    #: Exact commit to run (40 hex). See :attr:`SpotBootstrapSpec.pin_sha`.
    pin_sha: str | None = None


@dataclass(frozen=True)
class RunLog:
    """Capture this run's whole output and keep it after the box is gone.

    An SSM command invocation is not a run log: its output is truncated and it
    expires. The rendered script therefore:

    1. waits for ``tee`` to drain before it checks the file size, because
       ``tee`` behind a process substitution is a background writer and the
       file can still look empty when a trap runs;
    2. logs the outcome of every final upload; a failed upload is not fatal;
    3. uploads periodically as well as at exit, so a box killed mid-run leaves
       a log at most ``ship_interval_seconds`` old.
    """

    local_path: str
    s3_uri: str
    #: Seconds between background pushes to the SAME key.
    ship_interval_seconds: int = 60
    #: Tenths of a second the flush waits for ``tee`` to drain before giving up.
    flush_wait_deciseconds: int = 20
    #: Compress only the final push (from the TERM/INT trap or the EXIT trap's
    #: ``finish()``) to ``<s3_uri>.gz``, and delete the plain key once that
    #: lands. Periodic pushes stay plain, so a box that dies before a trap runs
    #: leaves only the plain object, and no ``.gz``.
    gzip: bool = False


@dataclass(frozen=True)
class SsmSecret:
    """One SSM parameter fetched on the box, by the instance profile.

    ``via_file`` puts the value in the 0600 env file that the privilege-drop
    child sources and unlinks. Use it for every credential: a value passed
    through ``runuser -- env`` is visible in the child's argv.
    """

    env_var: str
    parameter: str
    #: Abort the bootstrap when the value is absent. Otherwise it only warns.
    required: bool = False
    via_file: bool = False


@dataclass(frozen=True)
class EgressProxy:
    """A local content-scanning LLM proxy, staged and health-checked per run.

    Port and staging directory are per workload: two workloads on one host
    that share them would read each other's upstream.

    A missing scanner binary or an unhealthy proxy aborts the bootstrap, so a
    workload never reaches its upstream unscanned.
    """

    port: int
    stage_dir: str
    #: Directory on the box holding the proxy's own files, staged by the clone
    #: or a config copy. The consumer owns the proxy implementation.
    source_dir: str
    upstream_host: str
    #: Environment variable the proxy reads its upstream credential from.
    api_key_env: str
    #: SSM parameter holding that credential.
    api_key_parameter: str
    upstream_prefix: str = ""
    files: "tuple[str, ...]" = ("llm_egress_proxy.py",)
    health_path: str = "/__proxy_health__"
    log_path: "str | None" = None
    #: Variables set to ``http://127.0.0.1:<port>`` once the proxy is healthy.
    base_url_envs: "tuple[str, ...]" = ("ANTHROPIC_BASE_URL",)
    #: Binaries that must be present before the proxy may start. Absent ⇒ abort.
    required_binaries: "tuple[str, ...]" = ()
    health_attempts: int = 10
    extra_args: "tuple[str, ...]" = ()


@dataclass(frozen=True)
class PrivilegeDrop:
    """Run the workload as a non-root user with an EXPLICIT env allow-list.

    ``runuser -- /usr/bin/env NAME=VALUE …`` passes only what is named. Anything
    left out reaches the workload unset, which most scripts do not report, so
    test ``env`` against what the workload reads.

    ``env`` values are rendered as double-quoted shell words, so
    ``"${GH_TOKEN:-}"``-style expansion works. A value carrying ``"``, a
    backtick or ``$(`` is rejected: command substitution inside the
    privilege-drop line would run as root, before the drop.
    """

    user: str
    #: argv of the workload, run as ``user``.
    command: "tuple[str, ...]"
    #: ``NAME -> shell word``, rendered in the given order.
    env: "tuple[tuple[str, str], ...]" = ()
    #: Names staged into the 0600 env file the child sources then unlinks.
    #: Their values must already be in this shell (usually from an
    #: :class:`SsmSecret` with ``via_file=True``).
    secret_env_vars: "tuple[str, ...]" = ()
    #: Paths handed to ``user`` (``chown -R``) before the drop, because root
    #: cloned them and the workload writes them.
    chown: "tuple[str, ...]" = ()
    #: Prefix for the mktemp template of the secret env file.
    secret_file_prefix: str = "spot-secret-env"


_ENV_VALUE_FORBIDDEN = re.compile(r'["`]|\$\(')


@dataclass(frozen=True)
class SpotBootstrapSpec:
    """Everything that differs between one spot workload and another."""

    repo_url: str = ""
    checkout: str = ""
    #: Shell variable references are expanded on the spot, so anything they
    #: name must reach it through ``exports``.
    config_copies: tuple[ConfigCopy, ...] = ()
    #: Extra ``KEY=value`` pairs exported before the script body.
    exports: dict[str, str] = field(default_factory=dict)
    branch: str = "main"
    region: str = "us-east-1"
    #: Exact commit (40 hex) the primary checkout must run, or None for the
    #: branch tip. The launcher resolves the SHA once per execution, so that a
    #: retry or a second box runs the same code. The bootstrap asserts ``HEAD``
    #: equals it, also on an already-present checkout, and exits non-zero
    #: otherwise; it never falls back to the branch tip.
    pin_sha: str | None = None
    #: Repos cloned in ADDITION to the primary one, in order.
    extra_clones: tuple[Clone, ...] = ()
    #: Hard runtime cap. Arms a transient ``systemd-run --on-active`` timer
    #: that powers the instance off after this many seconds, whatever the
    #: workload is doing.
    #:
    #: This does not replace the ``ec2-spot-watchdog`` unit. The unit covers a
    #: dead SSM agent, the timer covers a hung workload.
    max_runtime_seconds: int | None = None

    # ── Optional capabilities ────────────────────────────────────────────────
    #
    # Every field below defaults to off and renders nothing, so a spec that does
    # not use them renders byte-identically (tests/golden/pre_extension_bootstrap.sh).

    #: Prefix for every systemd unit this spec renders. Two workloads on one
    #: host need different prefixes.
    unit_prefix: str = "ec2-spot"

    #: Dead-man timer, armed before anything can fail and cancelled by the exit
    #: trap. It covers a bootstrap that dies before ``max_runtime_seconds`` is
    #: armed, and must be larger than that cap.
    deadman_seconds: "int | None" = None

    #: Extra command a terminating timer runs before powering the box off, with
    #: ``KILL_REASON`` exported.
    record_before_kill: "str | None" = None

    run_log: "RunLog | None" = None

    #: SSM parameters fetched on the box. Order is preserved.
    secrets: "tuple[SsmSecret, ...]" = ()

    egress_proxy: "EgressProxy | None" = None

    privilege_drop: "PrivilegeDrop | None" = None

    #: Delay before the EXIT trap powers the box off. An immediate shutdown
    #: races the SSM agent's final status callback, and SSM then reports a
    #: successful command as failed. The shutdown is scheduled out of band
    #: because the agent only reports after the script exits; a sleep in the
    #: script would not help.
    shutdown_delay_seconds: "int | None" = None

    #: Extra command the EXIT trap runs after the log upload and before the
    #: shutdown is scheduled. ``rc`` is in scope.
    finish_hook: "str | None" = None

    #: Extra shell that runs as root after the clone, config copies, secrets and
    #: egress proxy, and immediately before the privilege drop. Rendered
    #: verbatim under ``set -eo pipefail``, so a failing hook aborts the
    #: bootstrap. For root-side setup such as a venv for the dropped user.
    pre_exec_hook: "str | None" = None

    #: ``False`` when the dispatcher places the checkout. The bootstrap then
    #: asserts that it is a git checkout instead of cloning.
    clone: bool = True

    def __post_init__(self) -> None:
        if not self.checkout:
            raise ValueError("checkout is required (the workload's path on the spot)")
        pins = [("pin_sha", self.pin_sha)] + [
            (f"extra_clones[{c.checkout}].pin_sha", c.pin_sha) for c in self.extra_clones
        ]
        for label, value in pins:
            if value is None:
                continue
            if not _SHA40.fullmatch(value):
                raise ValueError(
                    f"{label} must be a full 40-hex commit SHA, got {value!r} — a "
                    "branch name or abbreviated SHA would be re-resolved on the box, "
                    "which is the drift a pin exists to prevent"
                )
            if not self.clone:
                raise ValueError(
                    f"{label} is set but clone=False: the dispatcher placed the "
                    "checkout, so this bootstrap would silently ignore the pin"
                )
        if self.clone and not self.repo_url:
            raise ValueError(
                "repo_url is required when clone is True; pass clone=False for a "
                "workload whose checkout is placed by its dispatcher"
            )
        if (
            self.deadman_seconds is not None
            and self.max_runtime_seconds is not None
            and self.deadman_seconds <= self.max_runtime_seconds
        ):
            raise ValueError(
                f"deadman_seconds ({self.deadman_seconds}) must sit ABOVE "
                f"max_runtime_seconds ({self.max_runtime_seconds}) — a failsafe "
                "at or below the real cap truncates legitimate runs and reports "
                "them as dead-man kills"
            )
        if self.privilege_drop is not None:
            for name, value in self.privilege_drop.env:
                if _ENV_VALUE_FORBIDDEN.search(value):
                    raise ValueError(
                        f"privilege-drop env {name}={value!r} contains a quote or "
                        "command substitution — that would execute as ROOT, before "
                        "the drop"
                    )
            if not self.privilege_drop.command:
                raise ValueError("privilege_drop.command is empty — nothing would run")


_SHA40 = re.compile(r"[0-9a-f]{40}")


def _quote(value: str) -> str:
    return shlex.quote(value)


def _watchdog_block() -> str:
    """systemd watchdog — self-terminate if the SSM agent stops.

    ``Type=simple``, never ``oneshot``: ``ExecStart`` is an endless loop, and
    ``systemctl start`` on a ``oneshot`` unit blocks until it exits.
    """
    return f"""
if ! systemctl is-enabled ec2-spot-watchdog 2>/dev/null; then
  cat > /etc/systemd/system/ec2-spot-watchdog.service <<'UNIT'
[Unit]
Description=EC2 Spot Watchdog — self-terminate on SSM agent stoppage
After=amazon-ssm-agent.service
Requires=amazon-ssm-agent.service

[Service]
Type=simple
ExecStart=/usr/local/bin/ec2-spot-watchdog.sh
Restart=always
RestartSec=30

[Install]
WantedBy=multi-user.target
UNIT
  cat > /usr/local/bin/ec2-spot-watchdog.sh <<'WDSH'
#!/usr/bin/env bash
set -euo pipefail
while true; do
  if ! systemctl is-active amazon-ssm-agent >/dev/null 2>&1; then
    sleep 60
    if ! systemctl is-active amazon-ssm-agent >/dev/null 2>&1; then
      shutdown -h now
    fi
  fi
  sleep 60
done
WDSH
  chmod +x /usr/local/bin/ec2-spot-watchdog.sh
  timeout {SYSTEMCTL_ENABLE_TIMEOUT_SEC} systemctl enable --now ec2-spot-watchdog || {{
    echo "ERROR: enabling ec2-spot-watchdog did not return within {SYSTEMCTL_ENABLE_TIMEOUT_SEC}s — the unit is misdeclared (an endless ExecStart under Type=oneshot blocks systemctl start forever)" >&2
    exit 1
  }}
fi
""".strip()


def _interpreter_block() -> str:
    """Install the interpreter, then assert it. The stock AMI does not ship it."""
    return f"""
dnf install -y -q {PYTHON} {PYTHON}-pip {PYTHON}-devel git gcc 2>/dev/null || \\
    dnf install -y -q python3 python3-pip python3-devel git gcc
command -v {PYTHON} >/dev/null || {{ echo "ERROR: {PYTHON} not found after dnf install" >&2; exit 1; }}
echo "Using: $({PYTHON} --version)"
""".strip()


def _hard_timeout_block(spec: SpotBootstrapSpec) -> str:
    """Power the box off after ``max_runtime_seconds``, whatever is running.

    A transient timer needs no unit file and dies with the instance. Failing to
    arm it is fatal: an uncapped spot whose workload hangs runs up cost until
    someone notices.
    """
    seconds = int(spec.max_runtime_seconds or 0)
    return _terminating_timer(
        spec,
        unit=f"{spec.unit_prefix}-hard-timeout",
        seconds=seconds,
        description=f"spot hard runtime cap ({seconds}s)",
        reason="budget_exhausted",
        on_failure=(
            f'  echo "ERROR: could not arm the {seconds}s hard-timeout timer — '
            'refusing to start an uncapped spot workload" >&2\n'
            "  exit 1"
        ),
    )


def _pin_block(checkout: str, sha: str) -> str:
    """Check ``checkout`` out at exactly ``sha`` and assert it landed there.

    Runs outside the clone's idempotency guard, so that a checkout left on a
    reused box is moved to the pin too.
    """
    q = _quote(checkout)
    s = _quote(sha)
    return (
        f"if ! git -C {q} cat-file -e {s}^{{commit}} 2>/dev/null; then\n"
        f"  git -C {q} fetch -q --depth 1 origin {s}\n"
        f"fi\n"
        f"git -C {q} -c advice.detachedHead=false checkout -q --detach {s}\n"
        f'if [ "$(git -C {q} rev-parse HEAD)" != {s} ]; then\n'
        f'  echo "ERROR: {checkout} is not at pinned commit {sha}" >&2\n'
        f"  exit 1\n"
        f"fi\n"
        f'echo "spot-bootstrap: {checkout} pinned at {sha}"'
    )


def _one_clone(
    repo_url: str, checkout: str, branch: str, pin_sha: "str | None" = None
) -> str:
    q = _quote(checkout)
    block = (
        f"if [ ! -d {q}/.git ]; then\n"
        f"  rm -rf {q}\n"
        f"  git clone --depth 1 --branch {_quote(branch)} {_quote(repo_url)} {q}\n"
        f"fi"
    )
    if pin_sha:
        block += "\n" + _pin_block(checkout, pin_sha)
    return block


def _clone_block(spec: SpotBootstrapSpec) -> str:
    """Clone the workload repo and any siblings, idempotently.

    URL and branch are literals, not variables from the spot's environment.
    """
    if not spec.clone:
        # Assert rather than trust: a dispatcher that half-failed can leave a
        # directory that exists and is not a checkout.
        q = _quote(spec.checkout)
        return (
            f"if [ ! -d {q}/.git ]; then\n"
            f'  echo "ERROR: {spec.checkout} is not a git checkout — this workload '
            'runs in no-clone mode, so its dispatcher was supposed to place one" >&2\n'
            "  exit 1\n"
            "fi"
        )
    blocks = [_one_clone(spec.repo_url, spec.checkout, spec.branch, spec.pin_sha)]
    for clone in spec.extra_clones:
        blocks.append(
            _one_clone(
                clone.repo_url,
                clone.checkout,
                clone.branch or spec.branch,
                clone.pin_sha,
            )
        )
    return "\n".join(blocks)


def _one_config_copy(copy: ConfigCopy, region: str) -> "list[str]":
    lines = [f"mkdir -p {_quote(copy.parent())}"]
    lines.append(
        f'aws s3 cp "${{S3_STAGING}}/{copy.source_name}" {_quote(copy.dest)} '
        f"--region {_quote(region)} --quiet"
    )
    if copy.chown:
        lines.append(f"chown -R ec2-user:ec2-user {_quote(copy.chown)}")
    return lines


def _config_block(spec: SpotBootstrapSpec) -> str:
    if not spec.config_copies:
        return ""
    lines: list[str] = []
    for copy in spec.config_copies:
        body = _one_config_copy(copy, spec.region)
        if copy.when is None:
            lines.extend(body)
            continue
        lines.append(f'if [ "{copy.when}" = "1" ]; then')
        lines.extend(f"  {line}" for line in body)
        lines.append("else")
        lines.append(
            f'  echo "SKIPPED: {copy.source_name} not staged '
            f'(condition {copy.when} was not 1) — {copy.dest} will not exist"'
        )
        lines.append("fi")
    return "\n".join(lines)


# ── Optional blocks ──────────────────────────────────────────────────────────


def _record_kill_path(spec: SpotBootstrapSpec) -> str:
    return f"/usr/local/sbin/{spec.unit_prefix}-record-kill"


def _wants_kill_record(spec: SpotBootstrapSpec) -> bool:
    """Whether a terminating timer has anything to record before it kills the box.

    A run log is enough: it gets the stamp that tells a kill from a clean exit.
    """
    return spec.run_log is not None or spec.record_before_kill is not None


def _record_kill_block(spec: SpotBootstrapSpec) -> str:
    """Write the script every terminating timer runs before powering off.

    Without the recorded reason, a watchdog kill and a spot reclaim look the
    same in the logs.

    The script never powers the box off itself. The timer's own command does
    that afterwards, so a broken recorder cannot strand a box.
    """
    log = spec.run_log
    lines = [
        "#!/bin/sh",
        "# Written by krepis.spot_bootstrap. Runs BEFORE a terminating timer",
        "# powers the box off. Records; never shuts down (its caller does).",
        "set +e",
        'KILL_REASON="${1:-unknown}"',
        "export KILL_REASON",
        f'logger -t {spec.unit_prefix}-kill "terminating timer fired: '
        'reason=${KILL_REASON}"',
    ]
    if log is not None:
        stamp = (
            f'printf "[{spec.unit_prefix}] TERMINATED BY TIMER reason=%s at %s\\n" '
            '"$KILL_REASON" "$(date -u +%FT%TZ)" >> '
            f"{_quote(log.local_path)}"
        )
        lines += [
            "# Stamp the run log, then push it. A box about to power off has no",
            "# later chance, and the stamp is the only thing that tells a reader",
            "# the log ends because the box was killed rather than because the",
            "# workload finished.",
            stamp,
            "sync 2>/dev/null",
            f"aws s3 cp {_quote(log.local_path)} {_quote(log.s3_uri)} "
            f"--region {_quote(spec.region)} >/dev/null 2>&1",
        ]
    if spec.record_before_kill:
        lines += ["# Workload-supplied record (spec.record_before_kill).", spec.record_before_kill]
    lines.append("exit 0")
    body = "\n".join(lines)
    path = _record_kill_path(spec)
    return (
        f"cat > {_quote(path)} <<'RECORDKILL'\n{body}\nRECORDKILL\n"
        f"chmod +x {_quote(path)}"
    )


def _terminating_timer(
    spec: SpotBootstrapSpec,
    *,
    unit: str,
    seconds: int,
    description: str,
    reason: str,
    on_failure: str,
) -> str:
    """One ``systemd-run`` timer that powers the box off after ``seconds``.

    The shutdown runs whether or not the recorder succeeds. ``on_failure`` is
    the shell that runs when the timer cannot be armed.
    """
    if _wants_kill_record(spec):
        rec = _record_kill_path(spec)
        command = (
            f"/bin/sh -c '{rec} {shlex.quote(reason)} >/dev/null 2>&1; "
            "/sbin/shutdown -h now'"
        )
    else:
        command = "/sbin/shutdown -h now"
    return (
        f"systemd-run --on-active={int(seconds)} --unit={unit} \\\n"
        f"    --description={_quote(description)} {command} || {{\n"
        f"{on_failure}\n"
        "}"
    )


def _deadman_block(spec: SpotBootstrapSpec) -> str:
    seconds = int(spec.deadman_seconds or 0)
    unit = f"{spec.unit_prefix}-deadman"
    timer = _terminating_timer(
        spec,
        unit=unit,
        seconds=seconds,
        description=f"{spec.unit_prefix} dead-man self-terminate "
        "(fires only if the real cap never arms)",
        reason="deadman",
        on_failure=(
            f'  echo "WARN: [{spec.unit_prefix}] dead-man could not be armed — a '
            'crash before the runtime cap arms would leave this box running" >&2'
        ),
    )
    return (
        "# Tier one of two. Armed before anything below can fail, and above the\n"
        "# runtime cap so it never truncates a legitimate run. WARN rather than\n"
        "# fatal: a failsafe that refuses to start the run it protects has\n"
        "# turned a partial guarantee into an outage.\n" + timer
    )


def _plain_ship_body(log: RunLog, region: str) -> str:
    return f"""\
  if _err="$(aws s3 cp {_quote(log.local_path)} {_quote(log.s3_uri)} --region {_quote(region)} 2>&1 >/dev/null)"; then
    echo "run log shipped -> {log.s3_uri} ($(wc -c < {_quote(log.local_path)} 2>/dev/null || echo '?') bytes)"
  else
    # Loud, never fatal: the failure being fixed here is silence, not the
    # fail-open. The box must still wind down and report.
    echo "WARN: run-log ship FAILED -> {log.s3_uri}: $_err"
  fi"""


def _gzip_ship_body(log: RunLog, region: str) -> str:
    gz_local = f"{log.local_path}.gz"
    gz_uri = f"{log.s3_uri}.gz"
    plain_fallback = _plain_ship_body(log, region)
    return f"""\
  # Only the FINAL push is compressed — the periodic loop keeps shipping
  # plain, so a box that dies before this trap runs still leaves a readable
  # (uncompressed) object, at most ship_interval_seconds stale.
  if gzip -c {_quote(log.local_path)} > {_quote(gz_local)} 2>/dev/null; then
    if _err="$(aws s3 cp {_quote(gz_local)} {_quote(gz_uri)} --region {_quote(region)} 2>&1 >/dev/null)"; then
      echo "run log shipped -> {gz_uri} ($(wc -c < {_quote(gz_local)} 2>/dev/null || echo '?') bytes gzipped, $(wc -c < {_quote(log.local_path)} 2>/dev/null || echo '?') raw)"
      # The plain key is superseded now that the gzipped final copy landed —
      # remove it so a reader does not find two objects for one run, one of
      # them stale. Best-effort: a failed delete leaves an extra object, never
      # a missing one.
      aws s3 rm {_quote(log.s3_uri)} --region {_quote(region)} >/dev/null 2>&1 || true
    else
      echo "WARN: run-log ship FAILED -> {gz_uri}: $_err"
    fi
  else
    # gzip itself failed (e.g. disk full mid-compress) — ship the plain log
    # rather than shipping nothing. A degraded-but-present final object beats
    # an honestly-reported absence of one.
    echo "WARN: gzip of run log failed — shipping plain instead"
{plain_fallback}
  fi"""


def _run_log_block(spec: SpotBootstrapSpec) -> str:
    log = spec.run_log
    assert log is not None
    region = spec.region
    ship_body = _gzip_ship_body(log, region) if log.gzip else _plain_ship_body(log, region)
    return f"""
# Every line of this bootstrap AND its child is captured here and shipped to
# S3, so the record survives a spot reclaim, a watchdog kill or a crash.
mkdir -p {_quote(log.local_path.rsplit("/", 1)[0] or "/")}
exec > >(tee -a {_quote(log.local_path)}) 2>&1

_flush_run_log() {{
  # `tee` behind a process substitution is a BACKGROUND writer holding bytes in
  # a pipe. At trap time it has not flushed, so a size check reads FALSE on a
  # file that is non-empty milliseconds later — which is how the previous guard
  # skipped every upload while reporting nothing.
  sync 2>/dev/null || true
  _waited=0
  while [ "$_waited" -lt {int(log.flush_wait_deciseconds)} ] && [ ! -s {_quote(log.local_path)} ]; do
    sleep 0.1
    _waited=$((_waited + 1))
  done
  sync 2>/dev/null || true
}}

_ship_run_log() {{
  _flush_run_log
  if [ ! -s {_quote(log.local_path)} ]; then
    # Genuinely empty AFTER flushing is worth saying out loud: it means the run
    # produced no output at all, which is never normal.
    echo "WARN: run-log ship skipped — {log.local_path} still empty after flush"
    return 0
  fi
{ship_body}
}}

# Periodic, not exit-only. An exit-time-only write cannot survive the failure
# mode it exists for; a box killed at any point leaves a log at most
# {int(log.ship_interval_seconds)}s stale instead of nothing at all.
_run_log_shipper_loop() {{
  while true; do
    sleep {int(log.ship_interval_seconds)}
    [ -s {_quote(log.local_path)} ] || continue
    aws s3 cp {_quote(log.local_path)} {_quote(log.s3_uri)} --region {_quote(spec.region)} >/dev/null 2>&1 || true
  done
}}
_run_log_shipper_loop &
_RUN_LOG_SHIPPER_PID=$!

_stop_run_log_shipper() {{
  [ -n "${{_RUN_LOG_SHIPPER_PID:-}}" ] && kill "${{_RUN_LOG_SHIPPER_PID}}" 2>/dev/null || true
}}

trap '_stop_run_log_shipper; _ship_run_log' TERM INT
""".strip()


def _finish_block(spec: SpotBootstrapSpec) -> str:
    """The EXIT trap: stop the shipper, ship, record, schedule shutdown, exit."""
    lines = ["finish() {", "  rc=$?"]
    if spec.deadman_seconds is not None:
        lines.append(
            f"  systemctl stop {spec.unit_prefix}-deadman.timer >/dev/null 2>&1 || true"
        )
    if spec.run_log is not None:
        lines += [
            "  # Stop the periodic shipper FIRST so it cannot race this final copy.",
            "  _stop_run_log_shipper",
            "  _ship_run_log",
        ]
    if spec.finish_hook:
        lines += ["  # spec.finish_hook — the workload's own run record.", f"  {spec.finish_hook}"]
    delay = int(spec.shutdown_delay_seconds or 0)
    lines += [
        f'  echo "exit rc=$rc — shutdown scheduled {delay}s from now; this script '
        'exits immediately so the SSM agent can report the real status first"',
        f"  systemd-run --on-active={delay} --unit={spec.unit_prefix}-delayed-shutdown \\",
        f"      --description={_quote(spec.unit_prefix + ' delayed self-terminate (post-SSM-report)')} "
        "/sbin/shutdown -h now >/dev/null 2>&1 || {",
        '    echo "WARN: delayed-shutdown scheduling failed — shutting down now" >&2',
        "    shutdown -h now >/dev/null 2>&1 || true",
        "  }",
        '  exit "$rc"',
        "}",
        "trap finish EXIT",
    ]
    return "\n".join(lines)


def _secrets_block(spec: SpotBootstrapSpec) -> str:
    lines = [
        "# Fetched by the instance profile — never passed in, never in argv.",
        "get_secret() { aws ssm get-parameter --name \"$1\" --with-decryption \\",
        f"  --query 'Parameter.Value' --output text --region {_quote(spec.region)} 2>/dev/null; }}",
    ]
    for secret in spec.secrets:
        # `|| true` on the fetch only: under `set -e` a failed substitution
        # aborts here, before the check below can name the missing parameter.
        lines.append(
            f'{secret.env_var}="$(get_secret {_quote(secret.parameter)})" || true'
        )
        if secret.required:
            lines += [
                f'if [ -z "${{{secret.env_var}:-}}" ]; then',
                f'  echo "ERROR: {secret.env_var} missing from SSM ({secret.parameter}) — '
                'refusing to run without it" >&2',
                "  exit 1",
                "fi",
            ]
        else:
            lines += [
                f'if [ -z "${{{secret.env_var}:-}}" ]; then',
                f'  echo "WARN: {secret.env_var} absent from SSM ({secret.parameter}) — '
                'the workload will see it unset"',
                "fi",
            ]
        if not secret.via_file:
            lines.append(f"export {secret.env_var}")
    return "\n".join(lines)


def _egress_proxy_block(spec: SpotBootstrapSpec) -> str:
    proxy = spec.egress_proxy
    assert proxy is not None
    url = f"http://127.0.0.1:{int(proxy.port)}"
    log_path = proxy.log_path or f"/var/log/{spec.unit_prefix}-egress-proxy.log"
    lines: list[str] = [
        "# Per-workload port and staging dir — co-tenants on one host collide",
        "# otherwise, and a collision reads as one workload using another's",
        "# upstream. Fail-closed on both edges: no scanner and no healthy proxy",
        "# each abort the run, because reaching the upstream ungated is the",
        "# outcome this proxy exists to prevent.",
    ]
    for binary in proxy.required_binaries:
        lines += [
            f"if ! command -v {binary} >/dev/null 2>&1; then",
            f'  echo "ERROR: {binary} unavailable — refusing to run ungated '
            '(fail-closed)" >&2',
            "  exit 1",
            "fi",
        ]
    lines.append(f"mkdir -p {_quote(proxy.stage_dir)}")
    for name in proxy.files:
        lines.append(
            f"cp {_quote(proxy.source_dir.rstrip('/') + '/' + name)} "
            f"{_quote(proxy.stage_dir.rstrip('/') + '/' + name)}"
        )
    entry = proxy.stage_dir.rstrip("/") + "/" + proxy.files[0]
    lines += [
        f'_proxy_key="$(get_secret {_quote(proxy.api_key_parameter)})" || true',
        'if [ -z "$_proxy_key" ]; then',
        f'  echo "ERROR: {proxy.api_key_parameter} missing from SSM — the egress '
        'proxy cannot start" >&2',
        "  exit 1",
        "fi",
        f'echo "launching egress proxy on 127.0.0.1:{int(proxy.port)} -> {proxy.upstream_host}"',
        f'{proxy.api_key_env}="$_proxy_key" nohup {PYTHON} {_quote(entry)} \\',
        f"    --port {int(proxy.port)} --upstream-host {_quote(proxy.upstream_host)} \\",
        f"    --api-key-env {_quote(proxy.api_key_env)}"
        + (f" --upstream-prefix {_quote(proxy.upstream_prefix)}" if proxy.upstream_prefix else "")
        + ("".join(f" {_quote(a)}" for a in proxy.extra_args))
        + " \\",
        f"    > {_quote(log_path)} 2>&1 &",
        "_proxy_pid=$!",
        "unset _proxy_key",
        "_proxy_healthy=false",
        f"for _ in $(seq 1 {int(proxy.health_attempts)}); do",
        f'  if curl -fsS "{url}{proxy.health_path}" >/dev/null 2>&1; then',
        "    _proxy_healthy=true",
        "    break",
        "  fi",
        "  sleep 1",
        "done",
        'if [ "$_proxy_healthy" != "true" ]; then',
        f'  echo "ERROR: egress proxy failed its health check on {url}{proxy.health_path} '
        '— refusing to run ungated" >&2',
        '  kill "$_proxy_pid" 2>/dev/null || true',
        "  exit 1",
        "fi",
        f'echo "egress proxy healthy (pid=$_proxy_pid) — tail {log_path} on failure"',
    ]
    for name in proxy.base_url_envs:
        lines.append(f'export {name}="{url}"')
    return "\n".join(lines)


def _pre_exec_block(spec: SpotBootstrapSpec) -> str:
    assert spec.pre_exec_hook
    return "\n".join(
        [
            "# spec.pre_exec_hook — the workload's root-side setup. Runs as ROOT,",
            "# after clone/config/secrets and before the privilege drop.",
            spec.pre_exec_hook,
        ]
    )


def _privilege_drop_block(spec: SpotBootstrapSpec) -> str:
    drop = spec.privilege_drop
    assert drop is not None
    lines: list[str] = []
    for path in drop.chown:
        lines.append(
            f"chown -R {_quote(drop.user + ':' + drop.user)} {_quote(path)} 2>/dev/null || \\"
        )
        lines.append(f'  echo "WARN: chown {path} -> {drop.user} failed"')
    if drop.secret_env_vars:
        lines += [
            "# Secrets reach the child through a 0600 file it sources and unlinks,",
            "# NOT through argv — `runuser -- env NAME=VALUE` is world-readable in",
            "# /proc for the life of the process (alpha-engine-config-I4949/I4956).",
            "umask 077",
            f'_secret_env_file="$(mktemp /tmp/{drop.secret_file_prefix}-XXXXXXXX)"',
            'chmod 600 "$_secret_env_file"',
        ]
        for name in drop.secret_env_vars:
            lines += [
                f'if [ -n "${{{name}:-}}" ]; then',
                f"  printf '%s=%s\\n' {_quote(name)} \"$(printf %q \"${{{name}}}\")\" "
                '>> "$_secret_env_file"',
                "fi",
            ]
        lines += [
            f'chown {_quote(drop.user)} "$_secret_env_file" 2>/dev/null || true',
            "# Drop them from THIS shell now that they are staged.",
            "unset " + " ".join(drop.secret_env_vars),
        ]
    lines += [
        "# `runuser -- env` passes ONLY what is named here. Anything omitted",
        "# reaches the workload UNSET, and a script reading an unset variable",
        "# mostly degrades quietly rather than failing — which is why this",
        "# allow-list is spec data asserted in tests, not an ad-hoc line.",
        f"runuser -u {_quote(drop.user)} -- /usr/bin/env \\",
    ]
    for name, value in drop.env:
        lines.append(f'    {name}="{value}" \\')
    if drop.secret_env_vars:
        lines += [
            '    SECRET_ENV_FILE="$_secret_env_file" \\',
            "    bash -c 'set -a; . \"$SECRET_ENV_FILE\"; set +a; rm -f \"$SECRET_ENV_FILE\"; "
            "unset SECRET_ENV_FILE; exec \"$0\" \"$@\"' \\",
        ]
    lines.append("    " + " ".join(_quote(part) for part in drop.command))
    # Reached only on success: under `set -e` a non-zero workload aborts above
    # and the EXIT trap ends the box with that code.
    lines.append("_workload_rc=$?")
    lines.append('exit "$_workload_rc"')
    return "\n".join(lines)


def render_bootstrap(spec: SpotBootstrapSpec) -> str:
    """The complete remote bootstrap script.

    A pure function of ``spec``: no AWS calls, no clock, no environment reads.
    """
    exports = " ".join(
        f"{key}={_quote(value)}" for key, value in sorted(spec.exports.items())
    )
    preamble = (
        "set -eo pipefail\n"
        f"export HOME=/home/ec2-user XDG_CACHE_HOME=/tmp "
        f"AWS_REGION={spec.region} AWS_DEFAULT_REGION={spec.region}"
    )
    if exports:
        preamble += f"\nexport {exports}"

    blocks = [preamble]
    # The recorder is written before any timer is armed, because every timer
    # calls it.
    if _wants_kill_record(spec):
        blocks.append(_record_kill_block(spec))
    if spec.deadman_seconds is not None:
        blocks.append(_deadman_block(spec))
    if spec.run_log is not None:
        blocks.append(_run_log_block(spec))
    blocks.append(_watchdog_block())
    if spec.max_runtime_seconds is not None:
        blocks.append(_hard_timeout_block(spec))
    if spec.shutdown_delay_seconds is not None:
        blocks.append(_finish_block(spec))
    blocks += [_interpreter_block(), _clone_block(spec)]
    config = _config_block(spec)
    if config:
        blocks.append(config)
    if spec.secrets or spec.egress_proxy is not None:
        blocks.append(_secrets_block(spec))
    if spec.egress_proxy is not None:
        blocks.append(_egress_proxy_block(spec))
    if spec.pre_exec_hook:
        blocks.append(_pre_exec_block(spec))
    if spec.privilege_drop is not None:
        blocks.append(_privilege_drop_block(spec))
    return "\n\n".join(blocks) + "\n"


def render_install_deps(spec: SpotBootstrapSpec) -> str:
    """``pip install -r requirements.txt`` in the checkout.

    Separate from the bootstrap so that each step has its own SSM budget.

    There is no fallback to the system python: its wheels resolve differently.
    The end of the install log is printed when the install fails. An extra that pip
    drops with only a warning is fatal here, because otherwise it surfaces
    later as an ``ImportError`` in another process.
    """
    return f"""set -eo pipefail
export HOME=/home/ec2-user XDG_CACHE_HOME=/tmp AWS_REGION={spec.region} AWS_DEFAULT_REGION={spec.region}
cd {_quote(spec.checkout)}
_pip_log=/tmp/pip-install-deps.log
if ! {PYTHON} -m pip install --no-warn-script-location -r requirements.txt > "$_pip_log" 2>&1; then
  echo "ERROR: pip install -r requirements.txt failed" >&2
  tail -80 "$_pip_log" >&2
  exit 1
fi
grep -E "^Successfully installed" "$_pip_log" || true
# A dropped extra is a BROKEN ENVIRONMENT, not a note. pip reports it as a
# WARNING on a SUCCESSFUL exit, so nothing downstream fails until an import
# does — in another process, minutes later, with the install log long gone.
# That is how config#6963 reached production: the training smoke died on
# `ModuleNotFoundError: No module named 'flow_doctor'` out of
# krepis.logging.setup_logging, from an install pip had called a success.
# AL2023 ships pip 23.2.1, which predates PEP 685 extras normalisation
# (measured boundary: 23.2.1 drops, 23.3.2 honours), so a stock-AMI bootstrap
# sits on the broken side by default and cannot rely on the resolver to be
# strict. Fail here, where the log is still in hand and the cause is one line.
if grep -E "^WARNING: .*does not provide the extra" "$_pip_log" >&2; then
  echo "ERROR: pip dropped a requested extra (above) — the environment is incomplete." >&2
  echo "       Extras must be HYPHENATED; pip <23.3 does not normalise '_' to '-'." >&2
  exit 1
fi
# Non-fatal on purpose: an inconsistent environment is reported, not raised.
# (a) The failure mode left unraised is a pre-existing AMI-baked conflict
# unrelated to this checkout, which would otherwise fail every lane on every
# run. (b) It is recorded on stdout of this SSM step, captured with the rest
# of the deps output. A resolution defect in requirements.txt still surfaces
# here in full, one step before the import that would have failed on it.
{PYTHON} -m pip check || echo "WARNING: pip check reports an inconsistent environment (above)"
"""


# ── Self-starting boxes ──────────────────────────────────────────────────────
#
# A script sent over SSM needs two steps, launch and send, and a dispatcher
# that dies between them leaves a box without a job. A self-starting box gets
# its job in the launch: user-data installs it as a systemd unit and starts it
# at first boot. ``krepis.ec2_spot.launch_self_starting`` makes that launch
# safe to replay.

#: Directory the job script is written to on the box.
SELF_START_DIR = "/usr/local/lib/krepis-self-start"

#: A unit name that is safe unquoted in a path, a unit file and a shell word.
_SELF_START_UNIT = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")

_JOB_EOF = "KREPIS_SELF_START_JOB_EOF"
_UNIT_EOF = "KREPIS_SELF_START_UNIT_EOF"

#: Schema of the launch record a self-starting box writes at boot.
LAUNCH_RECORD_SCHEMA = "krepis_self_start_launch.v1"

#: Keys the box fills in itself; a caller's static record may not claim them.
_LAUNCH_RECORD_RESERVED = frozenset(
    {"schema", "unit", "timeout_seconds", "instance_id", "booted_at", "deadline_at"}
)

_S3_URI = re.compile(r"^s3://[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]/[A-Za-z0-9._/-]+$")


def _launch_record_block(
    uri: str,
    record: "dict[str, object]",
    *,
    unit: str,
    timeout_seconds: int,
    region: str,
) -> str:
    """Shell that writes the launch record, best-effort, before the job starts.

    Instance id, boot time and deadline are filled in on the box. Nothing
    clock-dependent is rendered, so the user-data is a pure function of its
    inputs and a replayed RunInstances matches its ClientToken.

    A failed write is printed to the console and does not stop the job.
    """
    if not _S3_URI.match(uri):
        raise ValueError(f"launch_record_uri {uri!r} is not a plain s3:// object URI")
    clash = sorted(_LAUNCH_RECORD_RESERVED & set(record))
    if clash:
        raise ValueError(f"launch_record may not set box-filled keys: {clash}")
    static = dict(record)
    static.update(
        schema=LAUNCH_RECORD_SCHEMA, unit=unit, timeout_seconds=int(timeout_seconds)
    )
    # printf interprets backslash escapes and %-directives in its FORMAT, and
    # json.dumps emits backslashes (unicode and quote escapes); both are doubled so the
    # static JSON reaches the object byte for byte.
    head = json.dumps(static, sort_keys=True)[:-1].replace("\\", "\\\\").replace("%", "%%")
    fmt = head + ', "instance_id": "%s", "booted_at": "%s", "deadline_at": "%s"}\\n'
    imds = "http://169.254.169.254/latest"
    return (
        f"_krepis_tok=$(curl -sf -m 5 -X PUT {imds}/api/token "
        "-H 'X-aws-ec2-metadata-token-ttl-seconds: 60' || true)\n"
        f"_krepis_iid=$(curl -sf -m 5 -H \"X-aws-ec2-metadata-token: ${{_krepis_tok}}\" "
        f"{imds}/meta-data/instance-id || echo unknown)\n"
        "_krepis_now=$(date -u +%s)\n"
        f"printf {_quote(fmt)} \"$_krepis_iid\" "
        '"$(date -u -d "@$_krepis_now" +%Y-%m-%dT%H:%M:%SZ)" '
        f'"$(date -u -d "@$((_krepis_now + {int(timeout_seconds)}))" +%Y-%m-%dT%H:%M:%SZ)" \\\n'
        f"  | timeout 60 aws s3 cp - {_quote(uri)} --region {_quote(region)} --quiet "
        "--content-type application/json \\\n"
        f"  || echo \"krepis self-start: launch record NOT written to {uri}\" >&2\n"
    )


def render_self_starting_user_data(
    job_script: str,
    *,
    unit: str,
    description: str,
    timeout_seconds: int,
    stop_grace_seconds: int = 120,
    launch_record_uri: "str | None" = None,
    launch_record: "dict[str, object] | None" = None,
    region: str = "us-east-1",
) -> str:
    """EC2 user-data that runs ``job_script`` as a oneshot systemd unit at boot.

    What the box does, in order, once, at first boot (cloud-init runs a
    user-data script once per instance):

    1. writes ``job_script`` VERBATIM to ``SELF_START_DIR/<unit>.sh`` (a quoted
       heredoc: nothing in it is expanded at render time or by cloud-init);
    2. writes ``/etc/systemd/system/<unit>.service``;
    3. ``systemctl start --no-block``. A blocking start of a oneshot waits for
       the job and would hold cloud-init until it ends.

    The unit:

    * ``Type=oneshot`` with ``TimeoutStartSec=timeout_seconds``, the job's hard
      cap. ``RuntimeMaxSec`` has no effect on a oneshot.
    * default ``KillMode=control-group``, so the cap's SIGTERM reaches the
      workload's children, and an EXIT trap in the job gets
      ``stop_grace_seconds`` before SIGKILL.
    * ``ExecStopPost=/sbin/shutdown -h now``: the box powers off however the
      job ends. Launch with ``InstanceInitiatedShutdownBehavior=terminate`` to
      end the billing.
    * not enabled, so a reboot does not re-run a half-finished job.

    If anything in the user-data itself fails before the job starts, the ERR
    trap powers the box off rather than leaving it idle.

    With ``launch_record_uri``, the box writes one JSON object there before the
    job starts: the caller's static ``launch_record`` fields plus ``schema``
    (:data:`LAUNCH_RECORD_SCHEMA`), ``unit``, ``timeout_seconds``,
    ``instance_id``, ``booted_at`` and ``deadline_at`` (``booted_at +
    timeout_seconds``), all UTC. Key it like the workload's completion marker,
    so that a reconciler can pair "launched" with "completed". The write is
    best-effort, and a box that never boots writes nothing.

    Nothing secret may be in ``job_script``: user-data is readable by anyone
    holding ``ec2:DescribeInstanceAttribute``. Pass references (SSM parameter
    names, S3 keys) and let the job resolve them on the box.

    Raises ``ValueError`` on an unsafe unit name, a multi-line description, a
    job script containing the heredoc terminator, a non-positive timeout, or a
    rendering over EC2's 16 KB user-data limit — in which case the user-data
    should fetch the job script (git checkout or S3) rather than inline it.
    """
    from krepis.ec2_spot import USER_DATA_MAX_BYTES

    if not _SELF_START_UNIT.match(unit):
        raise ValueError(
            f"unit {unit!r} must match {_SELF_START_UNIT.pattern} "
            "(lowercase, digits, hyphens)"
        )
    if not description.strip() or "\n" in description or "\r" in description:
        raise ValueError("description must be a single non-empty line")
    if not job_script.strip():
        raise ValueError("job_script is empty — the box would boot and do nothing")
    if any(line.strip() in (_JOB_EOF, _UNIT_EOF) for line in job_script.splitlines()):
        raise ValueError(
            f"job_script contains a heredoc terminator line ({_JOB_EOF} / {_UNIT_EOF})"
        )
    if int(timeout_seconds) <= 0:
        raise ValueError("timeout_seconds must be positive — an uncapped job is not allowed")
    if int(stop_grace_seconds) <= 0:
        raise ValueError("stop_grace_seconds must be positive")
    if launch_record is not None and launch_record_uri is None:
        raise ValueError("launch_record given without launch_record_uri")
    record_block = (
        _launch_record_block(
            launch_record_uri,
            dict(launch_record or {}),
            unit=unit,
            timeout_seconds=int(timeout_seconds),
            region=region,
        )
        if launch_record_uri is not None
        else ""
    )

    script_path = f"{SELF_START_DIR}/{unit}.sh"
    # systemd expands %-specifiers in Description=; a literal % must be doubled.
    unit_description = description.strip().replace("%", "%%")
    body = job_script if job_script.endswith("\n") else job_script + "\n"
    rendered = (
        "#!/bin/bash\n"
        "# Rendered by krepis.spot_bootstrap.render_self_starting_user_data\n"
        "# (alpha-engine-config-I11597). Runs once, at first boot.\n"
        "set -euo pipefail\n"
        f"trap 'echo \"krepis self-start: user-data failed before {unit} started "
        f"- powering off\" >&2; /sbin/shutdown -h now' ERR\n"
        f"install -d -m 0700 {SELF_START_DIR}\n"
        f"cat > {script_path} <<'{_JOB_EOF}'\n"
        f"{body}"
        f"{_JOB_EOF}\n"
        f"chmod 0700 {script_path}\n"
        f"cat > /etc/systemd/system/{unit}.service <<'{_UNIT_EOF}'\n"
        "[Unit]\n"
        f"Description={unit_description}\n"
        "After=network-online.target\n"
        "Wants=network-online.target\n"
        "\n"
        "[Service]\n"
        "Type=oneshot\n"
        f"ExecStart=/bin/bash {script_path}\n"
        f"TimeoutStartSec={int(timeout_seconds)}\n"
        f"TimeoutStopSec={int(stop_grace_seconds)}\n"
        "KillMode=control-group\n"
        "ExecStopPost=/sbin/shutdown -h now\n"
        "StandardOutput=journal+console\n"
        "StandardError=journal+console\n"
        f"{_UNIT_EOF}\n"
        f"{record_block}"
        "systemctl daemon-reload\n"
        f"systemctl start --no-block {unit}.service\n"
        f"echo \"krepis self-start: {unit} started\"\n"
    )
    size = len(rendered.encode("utf-8"))
    if size > USER_DATA_MAX_BYTES:
        raise ValueError(
            f"rendered user-data is {size} bytes; EC2 accepts at most "
            f"{USER_DATA_MAX_BYTES}. Have the job script fetch its body from the "
            "box's git checkout or S3 instead of inlining it."
        )
    return rendered


# ── Inline bootstrap detection ───────────────────────────────────────────────
#
# Keyed on what a bootstrap does, not on one marker: a copy that lacks the
# marker is the one worth finding. A file must match two different categories.
# Patterns that describe one act share a category, so that a script that only
# arms a shutdown timer is not reported.

#: ``name -> (category, pattern)``.
BOOTSTRAP_SIGNATURES = {
    "systemd-unit": ("supervision", re.compile(r"^\s*ExecStart\s*=", re.M)),
    "systemd-transient-timer": (
        "supervision", re.compile(r"\bsystemd-run\b[^\n]*--on-active")
    ),
    "self-terminate": ("supervision", re.compile(r"\bshutdown\s+-h\s+now\b")),
    "interpreter-install": (
        "interpreter",
        re.compile(r"\b(?:dnf|yum|apt-get)\s+install\b[^\n]*\bpython3"),
    ),
    "repo-clone": (
        "checkout", re.compile(r"\bgit\s+clone\b[^\n]*/home/ec2-user/")
    ),
    "ssm-remote-dispatch": (
        "dispatch",
        re.compile(r"\bkrepis\.ssm_dispatcher\b|\baws\s+ssm\s+send-command\b"),
    ),
}

#: A call of this module's renderer. Matches the invocation, not a mention: a
#: comment that names the module is no proof that the file uses it.
_DELEGATES = re.compile(r"-m\s+krepis\.spot_bootstrap\b")

#: Minimum distinct signature CATEGORIES before a file is called a bootstrap.
MIN_CATEGORIES = 2


def _strip_comments(text: str) -> str:
    """Drop whole-line shell comments, so they can neither trip nor clear a file."""
    return "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )


def _mask_delegate_invocations(code: str) -> str:
    """Blank statements that call the renderer; the rest of the file stays.

    A call usually spans several lines, so the unit is the logical line: a run
    of lines joined by a trailing ``\\``. Blanking only the call keeps a file
    that uses the renderer and also carries an inline bootstrap detectable.
    """
    lines = code.split("\n")
    n = len(lines)
    masked = list(lines)
    i = 0
    while i < n:
        group_end = i
        while lines[group_end].rstrip().endswith("\\") and group_end + 1 < n:
            group_end += 1
        group = range(i, group_end + 1)
        joined = "\n".join(lines[idx] for idx in group)
        if _DELEGATES.search(joined):
            for idx in group:
                masked[idx] = ""
        i = group_end + 1
    return "\n".join(masked)


@dataclass(frozen=True)
class InlineBootstrap:
    """One file that bootstraps a spot without going through this module."""

    path: Path
    signatures: "tuple[str, ...]"

    def __str__(self) -> str:
        return f"{self.path}: {', '.join(self.signatures)}"


def scan_for_inline_bootstraps(
    root: "Path | str",
    *,
    subdirs: "tuple[str, ...]" = ("infrastructure", "scripts", "bin"),
    suffixes: "tuple[str, ...]" = (".sh", ".bash"),
) -> "list[InlineBootstrap]":
    """Every shell file under ``root`` that bootstraps a spot inline.

    Returns the findings and never raises for them; the caller decides what is
    allowed. A file that cannot be read is reported with the signature
    ``unreadable``.
    """
    root = Path(root)
    findings: list[InlineBootstrap] = []
    for subdir in subdirs:
        base = root / subdir
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix not in suffixes:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                # A file that cannot be read cannot be cleared.
                findings.append(InlineBootstrap(path=path, signatures=("unreadable",)))
                continue
            code = _mask_delegate_invocations(_strip_comments(text))
            hits = tuple(
                name for name, (_, pat) in sorted(BOOTSTRAP_SIGNATURES.items())
                if pat.search(code)
            )
            categories = {BOOTSTRAP_SIGNATURES[name][0] for name in hits}
            if len(categories) >= MIN_CATEGORIES:
                findings.append(InlineBootstrap(path=path, signatures=hits))
    return findings


# ── Workload tables ──────────────────────────────────────────────────────────
#
# This module holds the procedure and knows no workload names; the consumer
# holds the table.

_NESTED = {
    "config_copies": ConfigCopy,
    "extra_clones": Clone,
    "secrets": SsmSecret,
    "run_log": RunLog,
    "egress_proxy": EgressProxy,
    "privilege_drop": PrivilegeDrop,
}
_TUPLE_FIELDS = {"config_copies", "extra_clones", "secrets"}
_Built = TypeVar("_Built", bound="DataclassInstance")


def _build(cls: type[_Built], value: object) -> _Built:
    if not isinstance(value, dict):
        raise ValueError(f"{cls.__name__} expects a mapping, got {type(value).__name__}")
    mapping = cast("dict[str, object]", value)
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(mapping) - known)
    if unknown:
        # A misspelled key must not silently drop a guarantee.
        raise ValueError(
            f"{cls.__name__}: unknown key(s) {unknown} — known keys are "
            f"{sorted(known)}"
        )
    return cls(**{key: _coerce(cls, key, raw) for key, raw in mapping.items()})


def _coerce(cls: type, key: str, raw: object) -> object:
    nested = _NESTED.get(key) if cls is SpotBootstrapSpec else None
    if nested is None:
        if key in ("files", "base_url_envs", "required_binaries", "extra_args", "command", "chown", "secret_env_vars"):
            return tuple(cast("Iterable[object]", raw))
        if key == "env":
            # A mapping preserves insertion order in the file; a list of pairs
            # is accepted too, for a table that wants a duplicate-free diff.
            if isinstance(raw, dict):
                return tuple(cast("dict[str, str]", raw).items())
            pairs = cast("Iterable[tuple[object, object]]", raw)
            return tuple((str(k), str(v)) for k, v in pairs)
        return raw
    if key in _TUPLE_FIELDS:
        return tuple(_build(nested, item) for item in cast("Iterable[object]", raw))
    return _build(nested, raw)


def spec_from_mapping(mapping: "dict[str, object]") -> SpotBootstrapSpec:
    """One :class:`SpotBootstrapSpec` from a plain mapping (JSON/YAML row).

    Raises ``ValueError`` on an unknown key or an invalid value.
    """
    return _build(SpotBootstrapSpec, mapping)


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_workloads(source: "Path | str") -> "dict[str, SpotBootstrapSpec]":
    """Every workload declared in a JSON or YAML table, by name.

    Shape::

        defaults:
          region: us-east-1
          deadman_seconds: 28800
        workloads:
          ci-watch:
                    checkout: /home/ec2-user/my-repo
            clone: false
            max_runtime_seconds: 19200

    ``defaults`` is merged under each row, recursively for nested mappings, so
    a row can override any of it. Raises ``ValueError`` naming the workload
    whose row is invalid.
    """
    path = Path(source)
    text = path.read_text(encoding="utf-8")
    if path.suffix in (".yaml", ".yml"):
        import yaml  # noqa: PLC0415 — optional at import time, required here

        doc = yaml.safe_load(text)
    else:
        doc = json.loads(text)
    if not isinstance(doc, dict) or "workloads" not in doc:
        raise ValueError(f"{path}: expected a mapping with a 'workloads' key")
    defaults = doc.get("defaults") or {}
    out: dict[str, SpotBootstrapSpec] = {}
    for name, row in doc["workloads"].items():
        try:
            out[name] = spec_from_mapping(_merge(defaults, row or {}))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"workload {name!r}: {exc}") from exc
    return out


def _spec_from_args(args: argparse.Namespace) -> SpotBootstrapSpec:
    copies: list[ConfigCopy] = []
    for raw in args.config_copy or []:
        # source:dest[:chown]
        parts = raw.split(":")
        if len(parts) not in (2, 3):
            raise SystemExit(
                f"--config-copy expects source:dest[:chown], got {raw!r}"
            )
        copies.append(
            ConfigCopy(
                source_name=parts[0],
                dest=parts[1],
                chown=parts[2] if len(parts) == 3 else None,
            )
        )
    for raw in getattr(args, "config_copy_if", None) or []:
        # condition:source:dest[:chown]
        parts = raw.split(":")
        if len(parts) not in (3, 4):
            raise SystemExit(
                f"--config-copy-if expects condition:source:dest[:chown], got {raw!r}"
            )
        copies.append(
            ConfigCopy(
                when=parts[0],
                source_name=parts[1],
                dest=parts[2],
                chown=parts[3] if len(parts) == 4 else None,
            )
        )
    clones: list[Clone] = []
    for raw in getattr(args, "extra_clone", None) or []:
        # checkout=url[@branch] — keyed on the checkout because a URL contains
        # colons and a path does not contain '='.
        if "=" not in raw:
            raise SystemExit(
                f"--extra-clone expects checkout=url[@branch], got {raw!r}"
            )
        checkout, url = raw.split("=", 1)
        branch = None
        if "@" in url and not url.rstrip("/").endswith("@"):
            head, _, tail = url.rpartition("@")
            # Only a trailing @ref, never the '@' of a scp-style git remote,
            # which appears before the first '/'.
            if head and "/" in head:
                url, branch = head, tail
        clones.append(Clone(repo_url=url, checkout=checkout, branch=branch))
    pins: dict[str, str] = {}
    for raw in getattr(args, "pin_sha", None) or []:
        if "=" not in raw:
            raise SystemExit(f"--pin-sha expects CHECKOUT=SHA, got {raw!r}")
        checkout, sha = raw.split("=", 1)
        if not _SHA40.fullmatch(sha):
            raise SystemExit(f"--pin-sha expects a full 40-hex SHA, got {raw!r}")
        pins[checkout] = sha
    known = {args.checkout} | {c.checkout for c in clones}
    unknown = sorted(set(pins) - known)
    if unknown:
        raise SystemExit(
            f"--pin-sha names checkout(s) {unknown} that are neither --checkout "
            f"nor an --extra-clone (known: {sorted(known)})"
        )
    clones = [
        Clone(repo_url=c.repo_url, checkout=c.checkout, branch=c.branch,
              pin_sha=pins.get(c.checkout))
        for c in clones
    ]
    exports: dict[str, str] = {}
    for raw in args.export or []:
        if "=" not in raw:
            raise SystemExit(f"--export expects KEY=value, got {raw!r}")
        key, value = raw.split("=", 1)
        exports[key] = value
    return SpotBootstrapSpec(
        repo_url=args.repo_url,
        checkout=args.checkout,
        config_copies=tuple(copies),
        exports=exports,
        branch=args.branch,
        region=args.region,
        pin_sha=pins.get(args.checkout),
        extra_clones=tuple(clones),
        max_runtime_seconds=getattr(args, "max_runtime_seconds", None),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m krepis.spot_bootstrap",
        description=(
            "Render the remote bootstrap script for an EC2 spot workload — "
            "watchdog, interpreter, clone, staged config. The institutional "
            "replacement for the Bash heredoc copied into every spot "
            "launcher repo, which diverged and cost three hand-carried "
            "fixes in two days (alpha-engine-config-I6922)."
        ),
    )
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    for name, help_text in (
        ("render", "Emit the bootstrap script on stdout."),
        ("render-deps", "Emit the dependency-install script on stdout."),
    ):
        p = subparsers.add_parser(name, help=help_text)
        p.add_argument(
            "--spec-file",
            help=(
                "JSON/YAML table of workloads. With --workload, every other "
                "flag is ignored: the row IS the spec."
            ),
        )
        p.add_argument(
            "--workload",
            help="Name of the row in --spec-file to render.",
        )
        p.add_argument("--repo-url", default="")
        p.add_argument("--checkout", default="", help="Absolute clone path on the spot.")
        p.add_argument("--branch", default="main")
        p.add_argument("--region", default="us-east-1")
        p.add_argument(
            "--config-copy",
            action="append",
            metavar="SOURCE:DEST[:CHOWN]",
            help=(
                "Copy SOURCE from $S3_STAGING to absolute DEST. Repeatable. "
                "DEST must be a path the workload's config resolver searches."
            ),
        )
        p.add_argument(
            "--config-copy-if",
            action="append",
            metavar="CONDITION:SOURCE:DEST[:CHOWN]",
            help=(
                "As --config-copy, but only when CONDITION evaluates to 1 on "
                "the spot. The skip is announced, never silent. Repeatable."
            ),
        )
        p.add_argument(
            "--extra-clone",
            action="append",
            metavar="CHECKOUT=URL[@BRANCH]",
            help=(
                "Clone a sibling repo in addition to the primary one, for a "
                "workload that imports another repo's modules. Repeatable."
            ),
        )
        p.add_argument(
            "--pin-sha",
            action="append",
            metavar="CHECKOUT=SHA",
            help=(
                "Check CHECKOUT (the primary or an --extra-clone) out at this "
                "full 40-hex commit and assert HEAD equals it, instead of "
                "running the branch tip. Resolve the SHA once per execution in "
                "the launcher. Repeatable."
            ),
        )
        p.add_argument(
            "--max-runtime-seconds",
            type=int,
            default=None,
            help=(
                "Arm a hard runtime cap that powers the instance off after N "
                "seconds. Rendered alongside the SSM-liveness watchdog, never "
                "instead of it."
            ),
        )
        p.add_argument(
            "--export",
            action="append",
            metavar="KEY=VALUE",
            help="Extra environment export. Repeatable.",
        )
        p.add_argument(
            "--json",
            action="store_true",
            help="Emit {\"script\": ...} instead of the bare script.",
        )

    scan = subparsers.add_parser(
        "scan",
        help="Report shell files under a repo that bootstrap a spot inline.",
    )
    scan.add_argument("root", help="Repository root to scan.")

    listing = subparsers.add_parser(
        "workloads",
        help="List the workloads declared in a spec file.",
    )
    listing.add_argument("spec_file", help="JSON/YAML workload table.")

    args = parser.parse_args(argv)

    if args.cmd == "workloads":
        for name in sorted(load_workloads(args.spec_file)):
            print(name)
        return 0

    if args.cmd == "scan":
        findings = scan_for_inline_bootstraps(args.root)
        for finding in findings:
            print(finding)
        # The exit code is the verdict, for CI.
        return 1 if findings else 0

    if args.spec_file or args.workload:
        if not (args.spec_file and args.workload):
            raise SystemExit("--spec-file and --workload are used together")
        table = load_workloads(args.spec_file)
        if args.workload not in table:
            raise SystemExit(
                f"unknown workload {args.workload!r} — declared: "
                + ", ".join(sorted(table))
            )
        spec = table[args.workload]
    else:
        spec = _spec_from_args(args)
    script = render_bootstrap(spec) if args.cmd == "render" else render_install_deps(spec)
    # CodeQL taints `script` because the spec has a field called `secrets`.
    # `SsmSecret` carries only a parameter path and an env-var name; the script
    # fetches the value on the box. `test_a_secret_value_can_never_reach_the_rendered_script`
    # keeps that true. See krepis-PR113.
    if args.json:
        print(json.dumps({"script": script}))  # codeql[py/clear-text-logging-sensitive-data]
    else:
        sys.stdout.write(script)  # codeql[py/clear-text-logging-sensitive-data]
    return 0


if __name__ == "__main__":
    sys.exit(main())
