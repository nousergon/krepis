"""Render the router host's systemd units to a directory."""
from __future__ import annotations

from pathlib import Path

from krepis.agent_slot.render import duration

from .settings import Deployment

PROXY_UNIT = "litellm-proxy.service"
RECONCILE_UNIT = "litellm-config-reconcile"
#: What reconcile wants the proxy restarted for, written to its unit's RuntimeDirectory, which systemd empties after each run.
RESTART_REQUEST = "restart"


def _restart_metric(deployment: Deployment) -> str:
    metric = deployment.systemd.restart_metric
    if metric is None:
        return ""
    dimensions = ",".join(["Result=${SERVICE_RESULT}", *(f"{k}={v}" for k, v in metric.dimensions.items())])
    # `-`: a failed emit must never fail the stop transaction.
    return (
        f"ExecStopPost=-{metric.aws} cloudwatch put-metric-data --namespace {metric.namespace}"
        f" --metric-name {metric.name} --value 1 --unit Count --dimensions {dimensions}"
        f" --region {deployment.router.region}\n"
    )


def render(deployment: Deployment, directory: Path) -> None:
    router, unit = deployment.router, deployment.systemd
    command = f"{router.python} -I -m krepis.router_host"
    config = f"--config {unit.config_path}"
    proxy = f"""[Unit]
Description=LiteLLM model router proxy (port {router.listen.port})
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec={unit.start_limit_interval_s}
StartLimitBurst={unit.start_limit_burst}

[Service]
Type=simple
User={router.user}
ExecStart={command} serve {config}
ExecStartPost={command} ready {config}
Restart=always
RestartSec={unit.restart_s}
TimeoutStartSec={unit.timeout_start_s}
TimeoutStopSec={unit.timeout_stop_s}
{_restart_metric(deployment)}
[Install]
WantedBy=multi-user.target
"""
    # The checks run as the router's user; `+` runs only the restart itself with privileges. Not ExecCondition:
    # it reads exit codes 1 to 254 as "nothing to do", and a Python crash exits 1.
    reconcile = f"""[Unit]
Description=LiteLLM config reconcile: regenerate and restart on input change
After={PROXY_UNIT}
Wants={PROXY_UNIT}

[Service]
Type=oneshot
ExecStart={command} reconcile {config}
ExecStart=+/bin/sh -c 'test ! -e "$RUNTIME_DIRECTORY/{RESTART_REQUEST}" || exec systemctl restart {PROXY_UNIT}'
ExecStart={command} confirm {config}
RuntimeDirectory={RECONCILE_UNIT}
User={router.user}
Group={router.user}
PrivateTmp=true
ProtectSystem=strict
ReadWritePaths={router.config_dir}
TimeoutStartSec={unit.reconcile_run_s}
"""
    timer = f"""[Unit]
Description=Reconcile LiteLLM config every {unit.reconcile_minutes} minutes
X-DeadManStaleness={duration(unit.reconcile_dead_man_minutes * 60)}

[Timer]
OnCalendar=*:0/{unit.reconcile_minutes}
Persistent=true
RandomizedDelaySec=30

[Install]
WantedBy=timers.target
"""
    directory.mkdir(parents=True, exist_ok=True)
    for name, body in (
        (PROXY_UNIT, proxy),
        (f"{RECONCILE_UNIT}.service", reconcile),
        (f"{RECONCILE_UNIT}.timer", timer),
    ):
        _ = (directory / name).write_text(body, encoding="utf-8")
