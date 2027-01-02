"""Render the agent-slot systemd units to a directory."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from krepis.unit_memory import Memory

from . import job, lead, lead_run, network, questions, slot, traces, wiki

if TYPE_CHECKING:
    from .deployment import Deployment
    from .settings import InputSettings, LiveSettings, StateBackupSettings


class RenderRefused(ValueError):
    """A renderer refusal containing only fixed text, never configuration values."""


def duration(seconds: int) -> str:
    if seconds % 3600 == 0:
        return f"{seconds // 3600}h"
    if seconds % 60 == 0:
        return f"{seconds // 60}m"
    return f"{seconds}s"


def memory(limits: Memory) -> str:
    return "\n".join(limits.settings())


def state_directory(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    base = PurePosixPath("/var/lib")
    if path == base or not path.is_relative_to(base) or ".." in path.parts:
        raise RenderRefused("systemd state directories must be below /var/lib")
    return path.relative_to(base)


#: The health publisher's own work (heartbeat, S3, metrics); its unit adds the network probe's budget.
HEALTH_PUBLISH_S = 90


def render(deployment: Deployment, directory: Path) -> None:
    # The shared host CLI imports RenderRefused without the agent-slot-host extra.
    from nousergon_lib.host_release import BUSY, Deployer

    unit = deployment.systemd
    calendar = f"*-*-* *:{unit.timer_offset_minutes:02d}/{deployment.slot.slot_cadence}:00 UTC"
    release = deployment.deploy  # nousergon_lib.host_deploy reads the same section
    staged_config = None
    if directory.name == "systemd" and directory.parent.name.endswith(".new"):
        from .deployment import release_defaults

        staged_config = directory.parent / "config" / release.source.config.name
        _ = release_defaults(staged_config, deployment)
    home = f"HOME={release.home}"
    path = "PATH=" + ":".join(unit.path)
    slot_state = state_directory(deployment.slot.state_root)
    # One swap template for every agent: each agent's root is `<one folder>/<agent>` (Deployment checks it).
    swap_state = state_directory(str(PurePosixPath(next(iter(deployment.live.values())).root).parent)) / "%i"
    # Every unit runs the active release's own interpreter and configuration copy.
    current = PurePosixPath(release.root) / "current"
    interpreter = current / "venv/bin/python"
    config_file = current / "config" / release.source.config.name
    python = f"{interpreter} -I"
    config = f"--config {config_file}"
    slot = f"{python} -m krepis.agent_slot.slot"
    promote = f"{python} -m krepis.agent_slot.promote"
    # Pages a failed run with the operator's registry text (UNIT_FAILURE_ALERT_REGISTRY).
    failure_page = f"{python} -m krepis.agent_slot.failure_page"
    allow = "".join(f" --allow-tcp-port {port}" for port in unit.guard_allow_tcp_ports)
    # Loaded before any agent container starts; the agent units bind to it (network.GUARD_UNIT).
    guard_service = f"""[Unit]
Description=Deny agent containers on the Podman bridge the host's own addresses and the instance metadata service
Wants=network-online.target
# A restart of the host firewall can flush every table: reload this one after it.
After=network-online.target nftables.service
PartOf=nftables.service
ReloadPropagatedFrom=nftables.service

[Service]
Type=oneshot
RemainAfterExit=yes
RuntimeDirectory={network.GUARD_DIRECTORY}
ExecStartPre={python} -m krepis.agent_slot.network render --podman {deployment.slot.podman} --output {network.GUARD_FILE}{allow}
ExecStart=nft -f {network.GUARD_FILE}
ExecStartPost={python} -m krepis.agent_slot.network check
ExecReload=nft -f {network.GUARD_FILE}
ExecReload={python} -m krepis.agent_slot.network check
ExecStop=nft delete table inet {network.GUARD_TABLE}
{memory(unit.health_memory)}
StandardOutput=journal
StandardError=journal
"""
    slot_service = f"""[Unit]
OnSuccess=agent-swap@%i.service
Description=Staging slot: agent %i's image at the latest main commit
Wants=network-online.target
After=network-online.target {network.GUARD_UNIT}
BindsTo={network.GUARD_UNIT}

[Service]
Type=oneshot
# One agent after the other: two at once met the model provider's limit for a minute. --no-fork leaves this unit one process.
ExecStart=/usr/bin/flock --no-fork {deployment.slot.state_root}/bench.lock {slot} run --agent %i {config}
Environment={home}
Environment=UNIT_FAILURE_ALERT_REGISTRY={unit.failure_registry}
Environment={path}
StateDirectory={slot_state}
StateDirectoryMode=0700
PrivateTmp=yes
Nice=10
IOSchedulingClass=idle
Delegate=yes
{memory(unit.slot_memory)}
TasksMax=256
TimeoutStartSec=50min
ExecStopPost=-{failure_page} slot {config} --agent %i
StandardOutput=journal
StandardError=journal
"""
    slot_timer = f"""[Unit]
X-RouterWriteWindow=hourly-utc
Description=Staging slot for agent %i, every {deployment.slot.slot_cadence} minutes
X-DeadManStaleness={duration(unit.slot_dead_man_minutes * 60)}

[Timer]
Unit=agent-slot@%i.service
OnCalendar={calendar}
AccuracySec=30s

[Install]
WantedBy=timers.target
"""
    swap_service = f"""[Unit]
Description=Promote agent %i only to its slot-passed image and recover failed health
After=network-online.target agent-slot@%i.service
Wants=network-online.target

[Service]
Type=oneshot
ExecStart={promote} run --agent %i {config}
ExecStopPost={promote} recover --agent %i {config}
Environment={home}
Environment={path}
StateDirectory={swap_state}
StateDirectoryMode=0700
{memory(unit.swap_memory)}
TasksMax=256
TimeoutStartSec=35min
TimeoutStopSec=3min
Restart=on-failure
RestartSec=30
RestartPreventExitStatus=2
StandardOutput=journal
StandardError=journal
"""
    swap_timer = f"""[Unit]
Description=Promote agent %i and recover failed health every {deployment.slot.slot_cadence} minutes

[Timer]
Unit=agent-swap@%i.service
OnCalendar={calendar}
AccuracySec=30s

[Install]
WantedBy=timers.target
"""
    deploy_base = f"{release.product}-deploy"
    deploy_service = f"""[Unit]
Description=Reconcile {release.product} with its configuration repository and pinned host release
Wants=network-online.target
After=network-online.target

[Service]
Type=oneshot
ExecStart={python} -m nousergon_lib.host_deploy --config {config_file} deploy
SuccessExitStatus={BUSY}
Environment=HOME=/var/cache/{deploy_base}
Environment={path}
CacheDirectory={deploy_base}
TimeoutStartSec=2h
NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=strict
ProtectHome=yes
ProtectKernelModules=yes
LockPersonality=yes
RestrictRealtime=yes
ReadWritePaths={release.root} {Deployer.units_dir}
{memory(unit.deploy_memory)}
StandardOutput=journal
StandardError=journal
"""
    deploy_timer = f"""[Unit]
Description=Reconcile {release.product} every five minutes

[Timer]
OnBootSec=2min
OnUnitInactiveSec=5min
RandomizedDelaySec=30
Unit={deploy_base}.service

[Install]
WantedBy=timers.target
"""
    units = [
        (network.GUARD_UNIT, guard_service),
        (f"{deploy_base}.service", deploy_service),
        (f"{deploy_base}.timer", deploy_timer),
        ("agent-slot@.service", slot_service),
        ("agent-slot@.timer", slot_timer),
        ("agent-swap@.service", swap_service),
        ("agent-swap@.timer", swap_timer),
    ]
    # host_release accepts only unit files in systemd/. The drop-ins sit alongside it.
    sysusers = directory.parent / "sysusers.d"
    tmpfiles = directory.parent / "tmpfiles.d"
    for folder in (directory, sysusers, tmpfiles):
        folder.mkdir(parents=True, exist_ok=True)
    for name, agent in sorted(deployment.live.items()):
        state = PurePosixPath(agent.state).parent
        if len(state.parts) < 3 or state == PurePosixPath("/var/lib") or ".." in state.parts:
            raise RenderRefused("an agent needs its own state folder")
        account = agent.account
        traced = traces.timer(name) in release.enable
        uid = agent.uid if agent.uid is not None else "-"
        _ = (sysusers / f"agent-{name}.conf").write_text(f"u {account} {uid}\n", encoding="utf-8")
        _ = (tmpfiles / f"agent-{name}.conf").write_text(
            f"d {state} 0700 {account} {account} -\n"
            f"d {agent.root} 0700 root root -\n"
            f"d {deployment.slot.state_root}/{name} 0700 root root -\n"
            + (f"d {state / traces.FOLDER} 0700 {account} {account} -\n" if traced else ""), encoding="utf-8")

        units += agent_units(name, agent, python=python, config=config, path=path, calendar=calendar,
                             cadence=deployment.slot.slot_cadence, failure_page=failure_page,
                             registry=unit.failure_registry, limits=unit.health_memory,
                             evaluate=questions.timer(name) in release.enable, traced=traced,
                             watch_reports=f"{wiki.unit(name)}.path" in release.enable)
    for name, body in units:
        _ = (directory / name).write_text(body, encoding="utf-8")

    # host_deploy reads enable again from the staged release after the render command exits.
    if staged_config is not None:
        deployment.write_staged_enable(staged_config)


def agent_units(name: str, agent: LiveSettings, *, python: str, config: str, path: str, calendar: str, cadence: int,
                failure_page: str, registry: str, limits: Memory, evaluate: bool, traced: bool,
                watch_reports: bool) -> list[tuple[str, str]]:
    """One live agent's own units: its health publisher and timer, its job template and, when set, its track leads
    and its daily state backup. The slot, swap, guard and deploy units are shared by every agent."""
    health = agent.health_publish
    assert health is not None  # Deployment validates every live agent.
    publish = f"{python} -m krepis.agent_slot.publish_agens_health {config} --agent {name}"
    health_base = f"{name}-health"
    health_service_name = f"{health_base}.service"
    health_service = f"""[Unit]
Description=Publish {health.label}
Wants=network-online.target
After=network-online.target

[Service]
Type=oneshot
ExecStart={publish}
Environment=UNIT_FAILURE_ALERT_REGISTRY={registry}
ExecStopPost=-{failure_page} health {config} --agent {name}
TimeoutStartSec={HEALTH_PUBLISH_S + network.PROBE_BUDGET_S}
{memory(limits)}
StandardOutput=journal
StandardError=journal
"""
    health_timer = f"""[Unit]
X-RouterWriteWindow=hourly-utc
Description=Republish {health.label} every {cadence} minutes
X-DeadManStaleness={duration(health.stale_after_s)}

[Timer]
OnCalendar={calendar}
AccuracySec=30s
Unit={health_service_name}

[Install]
WantedBy=timers.target
"""
    # Started by the live release's own timers (agent.yaml `live.jobs`, installed on activation).
    job_service = f"""[Unit]
Description=Agent {name}: scheduled job %i in the live container
After={agent.unit}

[Service]
Type=oneshot
ExecStart={python} -m krepis.agent_slot.job {config} --agent {name} --job %i
Environment=UNIT_FAILURE_ALERT_REGISTRY={registry}
Environment={path}
ExecStopPost=-{failure_page} job {config} --agent {name} --job %i
TimeoutStartSec={job.EXEC_TIMEOUT_S + 2 * 60}
{memory(limits)}
StandardOutput=journal
StandardError=journal
"""
    units = [(health_service_name, health_service), (f"{health_base}.timer", health_timer),
             (f"agent-job-{name}@.service", job_service)]
    if evaluate:
        service = f"""[Unit]
Description={questions.label(name)}
After={agent.unit}

[Service]
Type=oneshot
ExecStart={python} -m krepis.agent_slot.questions {config} --agent {name}
Environment={path}
ExecStopPost=-{failure_page} questions {config} --agent {name}
TimeoutStartSec={job.EXEC_TIMEOUT_S + 2 * 60}
{memory(limits)}
"""
        timer = f"""[Unit]
Description={questions.label(name)}

[Timer]
OnCalendar=hourly
Persistent=true

[Install]
WantedBy=timers.target
"""
        units += [(f"{questions.check_id(name)}.service", service), (questions.timer(name), timer)]
    if traced:
        units += traces_units(agent=name, python=python, config=config, failure_page=failure_page, registry=registry,
                              limits=limits)
    if agent.leads is not None:
        units += lead_units(agent.leads.check_minutes, agent=name, python=python, config=config, path=path,
                            failure_page=failure_page, registry=registry, limits=limits)
    if agent.state_backup is not None:
        units += state_backup_units(agent.state_backup, agent=name, python=python, config=config,
                                    failure_page=failure_page, registry=registry, limits=limits)
    if agent.wiki is not None:
        units += wiki_units(agent.wiki.minute, agent=name, python=python, config=config, path=path,
                            outbox=PurePosixPath(agent.state).parent / slot.REPORTS_OUTBOX if watch_reports else None,
                            failure_page=failure_page, registry=registry, limits=limits)
    if agent.inputs is not None:
        units += input_units(agent.inputs, agent=name, python=python, config=config, failure_page=failure_page,
                             registry=registry, limits=limits)
    return units


def traces_units(*, agent: str, python: str, config: str, failure_page: str, registry: str,
                 limits: Memory) -> list[tuple[str, str]]:
    """`agent-traces-<agent>.service` and its hourly timer (`krepis.agent_slot.traces`)."""
    base = traces.check_id(agent)
    service = f"""[Unit]
Description={traces.label(agent)}
Wants=network-online.target
After=network-online.target

[Service]
Type=oneshot
ExecStart={python} -m krepis.agent_slot.traces {config} --agent {agent}
Environment=UNIT_FAILURE_ALERT_REGISTRY={registry}
ExecStopPost=-{failure_page} traces {config} --agent {agent}
TimeoutStartSec={traces.LIMIT_S}
{memory(limits)}
StandardOutput=journal
StandardError=journal
"""
    timer = f"""[Unit]
Description={traces.label(agent)}, every hour
X-DeadManStaleness={duration(3 * traces.CADENCE_MINUTES * 60)}

[Timer]
OnCalendar=hourly
Persistent=true
RandomizedDelaySec=5min
Unit={base}.service

[Install]
WantedBy=timers.target
"""
    return [(f"{base}.service", service), (traces.timer(agent), timer)]


def input_units(inputs: InputSettings, *, agent: str, python: str, config: str, failure_page: str, registry: str,
                limits: Memory) -> list[tuple[str, str]]:
    """`{agent}-inputs.service` and its timer (`fetch_inputs`): the records the agent reads, copied in by the host."""
    base = f"{agent}-inputs"
    service = f"""[Unit]
Description=Copy in the records {agent} reads ({inputs.label})
Wants=network-online.target
After=network-online.target

[Service]
Type=oneshot
ExecStart={python} -m krepis.agent_slot.fetch_inputs {config} --agent {agent}
Environment=UNIT_FAILURE_ALERT_REGISTRY={registry}
ExecStopPost=-{failure_page} inputs {config} --agent {agent}
TimeoutStartSec=5min
{memory(limits)}
StandardOutput=journal
StandardError=journal
"""
    timer = f"""[Unit]
Description=Copy in the records {agent} reads every {inputs.every_minutes} minutes
X-DeadManStaleness={duration(3 * inputs.every_minutes * 60)}

[Timer]
OnCalendar=*:0/{inputs.every_minutes}
Persistent=true
AccuracySec=30s
Unit={base}.service

[Install]
WantedBy=timers.target
"""
    return [(f"{base}.service", service), (f"{base}.timer", timer)]


def lead_units(check_minutes: int, *, agent: str, python: str, config: str, path: str, failure_page: str,
               registry: str, limits: Memory) -> list[tuple[str, str]]:
    """`agent-lead-<agent>@check` on its timer, and `@fire-<track>` started by hand: each runs `agens lead` in its own
    container with the lead's credentials (`krepis.agent_slot.lead`), and pages through `failure_page` on failure.
    Its stop hook removes the instance's credential ramfs, so a killed run leaves none behind."""
    service = f"""[Unit]
Description=Agent {agent}: track lead %i
CollectMode=inactive-or-failed
Wants=network-online.target
After=network-online.target {network.GUARD_UNIT}
BindsTo={network.GUARD_UNIT}

[Service]
Type=oneshot
ExecStart={python} -m krepis.agent_slot.lead {config} --agent {agent} --op %i
Environment=UNIT_FAILURE_ALERT_REGISTRY={registry}
Environment={path}
ExecStopPost=-{python} -m krepis.agent_slot.lead {config} --agent {agent} --op %i --cleanup
ExecStopPost=-{failure_page} lead {config} --agent {agent} --op %i
TimeoutStartSec={max(lead.RUN_TIMEOUT_S, lead_run.UNIT_LIMIT_S) + 2 * 60}
{memory(limits)}
StandardOutput=journal
StandardError=journal
"""
    timer = f"""[Unit]
Description=Check agent {agent}'s track leads every {check_minutes} minutes
X-DeadManStaleness={duration(3 * check_minutes * 60)}

[Timer]
OnCalendar=*:0/{check_minutes}
AccuracySec=30s
Unit=agent-lead-{agent}@check.service

[Install]
WantedBy=timers.target
"""
    return [(f"agent-lead-{agent}@.service", service), (lead.check_timer(agent), timer)]


def wiki_units(minute: int, *, agent: str, python: str, config: str, path: str, failure_page: str,
               registry: str, limits: Memory, outbox: PurePosixPath | None = None) -> list[tuple[str, str]]:
    """`agent-wiki-<agent>.service` every hour (`krepis.agent_slot.wiki`): reports and its page hourly, consolidation in `wiki.hour_utc`,
    in containers of its own, the deploy key only in the git steps. Its stop hook removes every step's container and credential ramfs after a killed run."""
    base = wiki.unit(agent)
    service = f"""[Unit]
Description=Agent {agent}: wiki consolidation
Wants=network-online.target
After=network-online.target {network.GUARD_UNIT}
BindsTo={network.GUARD_UNIT}

[Service]
Type=oneshot
ExecStart={python} -m krepis.agent_slot.wiki {config} --agent {agent}
Environment=UNIT_FAILURE_ALERT_REGISTRY={registry}
Environment={path}
ExecStopPost=-{python} -m krepis.agent_slot.wiki {config} --agent {agent} --cleanup
ExecStopPost=-{failure_page} wiki {config} --agent {agent}
TimeoutStartSec={wiki.UNIT_LIMIT_S}
{memory(limits)}
StandardOutput=journal
StandardError=journal
"""
    timer = f"""[Unit]
Description=Publish agent {agent}'s reports and page hourly and consolidate its wiki notes nightly
X-DeadManStaleness={duration(2 * 24 * 3600)}

[Timer]
OnCalendar=*-*-* *:{minute:02d}:00 UTC
Persistent=true
AccuracySec=1min
Unit={base}.service

[Install]
WantedBy=timers.target
"""
    units = [(f"{base}.service", service), (f"{base}.timer", timer)]
    if outbox is not None:
        # A failed push leaves a match. Bound immediate retries and keep the hourly timer.
        watch = f"""[Unit]
Description=Publish agent {agent}'s saved reports

[Path]
PathExistsGlob={outbox}/*.md
Unit={base}.service
TriggerLimitIntervalSec=10min
TriggerLimitBurst=3

[Install]
WantedBy=paths.target
"""
        units.append((f"{base}.path", watch))
    return units


#: The daily backup's fixed off-peak start, after the overnight batch and before the US day.
STATE_BACKUP_CALENDAR = "*-*-* 04:17:00 UTC"


def state_backup_units(backup: StateBackupSettings, *, agent: str, python: str, config: str, failure_page: str,
                       registry: str, limits: Memory) -> list[tuple[str, str]]:
    """`{agent}-state-backup.service` and its daily timer (`backup_state`)."""
    base = f"{agent}-state-backup"
    service = f"""[Unit]
Description=Back up {backup.label}
Wants=network-online.target
After=network-online.target

[Service]
Type=oneshot
ExecStart={python} -m krepis.agent_slot.backup_state {config} --agent {agent}
Environment=UNIT_FAILURE_ALERT_REGISTRY={registry}
ExecStopPost=-{failure_page} state-backup {config} --agent {agent}
PrivateTmp=yes
UMask=0077
Nice=10
IOSchedulingClass=idle
TimeoutStartSec=30min
{memory(limits)}
StandardOutput=journal
StandardError=journal
"""
    timer = f"""[Unit]
Description=Back up {backup.label} daily
X-DeadManStaleness={duration(backup.stale_after_s)}

[Timer]
OnCalendar={STATE_BACKUP_CALENDAR}
Persistent=true
AccuracySec=1min
Unit={base}.service

[Install]
WantedBy=timers.target
"""
    return [(f"{base}.service", service), (f"{base}.timer", timer)]
