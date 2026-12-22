"""Render the router host's systemd unit to a directory."""
from __future__ import annotations

from pathlib import Path

from .settings import Deployment

PROXY_UNIT = "litellm-proxy.service"
#: systemd creates it empty for each start and removes it at each stop.
RUNTIME = "litellm-proxy"
#: litellm limits its own database migrations: four attempts of at most 10 minutes and 10 minutes of
#: waiting for its lock. At its limit it stops one safely and tries again; systemd would kill it halfway.
TIMEOUT_START = "90min"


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
    command = f"{router.venv}/bin/python -I -m krepis.router_host"
    config = f"--config {unit.config_path}"
    # No start limit: after an outage of the secret store the router comes back without anyone acting.
    # A crash loop still shows, because the deployer reports a worker that does not stay up.
    proxy = f"""[Unit]
Description=LiteLLM model router proxy (port {router.listen.port})
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=0

[Service]
Type=simple
User={router.user}
RuntimeDirectory={RUNTIME}
RuntimeDirectoryMode=0700
ExecStart={command} serve {config}
ExecStartPost={command} ready {config}
Restart=always
RestartSec={unit.restart_s}
TimeoutStartSec={TIMEOUT_START}
TimeoutStopSec={unit.timeout_stop_s}
{_restart_metric(deployment)}
[Install]
WantedBy=multi-user.target
"""
    directory.mkdir(parents=True, exist_ok=True)
    _ = (directory / PROXY_UNIT).write_text(proxy, encoding="utf-8")
