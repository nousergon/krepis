"""The units of the scheduled host jobs, rendered from one configuration file per product."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from krepis.edge_secrets import ROUTER_WAIT
from krepis.host_jobs import main

UNITS = Path(__file__).with_name("fixtures") / "host_jobs_units"
GATEWAY = "https://example.net:8443"
Doc = dict[str, Any]
JOBS = {
    "llm_usage": {"llm-usage-daily"},
    "router_calls": {"router-calls"},
    "router_probes": {"funded-depth", "model-probe", "spend-export", "declared-routes", "plan-usage"},
    "edge_secrets": {"edge-secrets"},
}


def memory(high: int) -> dict[str, str]:
    return {"high": f"{high}M", "max": f"{high + 5}M"}


def document() -> Doc:
    return {
        "deploy": {"product": "example", "root": "/srv/example", "source": {"config": "example/config.yaml"},
                   "enable": ["not read here"], "deploy_unit": {},
                   "health": {"commands": [["/usr/bin/systemctl", "start", "krepis-edge-secrets.service"]]}},
        "systemd": {
            "path": ["/usr/local/bin", "/usr/bin", "/bin"],
            "jobs": {
                "llm-usage-daily": {"user": "metrics", "on_calendar": "*-*-* 01:15:00 Europe/Paris", "memory": memory(10)},
                "router-calls": {"user": "metrics", "on_calendar": "*-*-* *:05:00 UTC", "memory": memory(15)},
                "funded-depth": {"user": "probe", "on_calendar": "*-*-* 11:30:00 UTC", "memory": memory(20)},
                "model-probe": {"user": "probe", "on_calendar": "*-*-* 12:00:00 UTC", "memory": memory(30)},
                "spend-export": {"user": "export", "on_calendar": "*-*-* 06:20:00 UTC", "memory": memory(40)},
                "declared-routes": {"user": "probe", "on_calendar": "Mon *-*-* 07:00:00 UTC", "memory": memory(50)},
                "plan-usage": {"user": "probe", "on_calendar": "hourly", "memory": memory(25)},
                "edge-secrets": {"user": "root", "on_calendar": "daily", "memory": memory(60)},
            },
            "lanes": {"cli-one": {"user": "lane-one", "memory": memory(70), "writable": ["/var/lib/lane-one"]},
                      "native-one": {"user": "lane-two", "memory": memory(80), "groups": ["native-clients"]}},
        },
        "llm_usage": {
            "region": "example-region-1",
            "daily": {"dsn_parameter": "/example/dsn", "table": "x.day", "router_calls_table": "x.call",
                      "timezone": "UTC", "retention_days": 30, "export": {"bucket": "example", "key": "table.json"}},
        },
        "router_calls": {"region": "example-region-1", "source_dsn_parameter": "/example/router", "dsn_parameter": "/example/dsn",
                         "table": "x.call"},
        "router_probes": {
            "region": "us-east-1", "exec_context": "ec2", "registry_path": "/srv/example/current/config/models.yaml",
            "router_url": GATEWAY, "router_credential_secret": "PROBE",
            "metrics_dsn_parameter": "/example/dsn", "results_bucket": "example", "funded_depth_prefix": "depth",
            "spend_export_prefix": "spend", "router_calls_table": "x.call", "state_dir": "/var/lib/router-probes", "request_timeout_s": 60,
            "cli_lanes": {"cli-one": ["--json"]},
            "native_lane": {"agent_id": "native-one", "client_root": "/srv/native", "client": "client:Client",
                            "socket": "/run/native.sock"},
        },
        "edge_secrets": {
            "region": "example-region-1", "consumers": [{"name": "alpha", "parameter": "/example/alpha"}],
            "upstream_parameter": "/example/up", "directory": "/etc/nginx/edge",
            "status_url": "http://127.0.0.1:81/generation", "test_command": ["nginx", "-t"],
            "reload_command": ["systemctl", "reload-or-restart", "nginx"],
        },
    }


def changed(value: object, *where: str) -> Doc:
    """The document with one value replaced, or removed when *value* is None."""
    doc = document()
    target = doc
    for key in where[:-1]:
        target = target[key]
    if value is None:
        del target[where[-1]]
    else:
        target[where[-1]] = value
    return doc


def only(section: str) -> Doc:
    """The file of a folder that holds one package."""
    doc = document()
    for other in JOBS.keys() - {section}:
        del doc[other]
        for job in JOBS[other]:
            del doc["systemd"]["jobs"][job]
    if section != "router_probes":
        del doc["systemd"]["lanes"]
    return doc


def write(tmp_path: Path, doc: Doc) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


def render(tmp_path: Path, doc: Doc) -> dict[str, str]:
    units = tmp_path / "units"
    assert main(["deploy", "--config", str(write(tmp_path, doc)), "--render", str(units)]) == 0
    return {path.name: path.read_text() for path in units.iterdir()}


def test_model_versions_can_run_daily_without_router_probes(tmp_path: Path) -> None:
    doc = only("router_calls")
    del doc["router_calls"]
    doc["model_versions"] = {"gateway": "/etc/example.yaml"}
    doc["systemd"]["jobs"] = {"model-versions": {"user": "probe", "on_calendar": "daily", "memory": memory(30)}}
    units = render(tmp_path, doc)
    assert "OnCalendar=daily" in units["krepis-model-versions.timer"]
    service = units["krepis-model-versions.service"]
    assert "-m krepis.model_versions --config" in service and "SuccessExitStatus=3" in service


@pytest.mark.parametrize("plan_usage", [True, False], ids=["with-plan-usage", "without-plan-usage"])
def test_a_changed_unit_is_seen_in_review(tmp_path: Path, plan_usage: bool) -> None:
    """A wrong user, limit, order or missing timer that nobody looked at."""
    expected = {path.name: path.read_text() for path in UNITS.iterdir()}
    expected["krepis-edge-secrets.service"] = expected["krepis-edge-secrets.service"].replace(
        "TimeoutStartSec=420\n", f"TimeoutStartSec={420 + ROUTER_WAIT}\n")
    doc = document()
    if not plan_usage:
        del doc["systemd"]["jobs"]["plan-usage"]
        del expected["krepis-plan-usage.service"]
        del expected["krepis-plan-usage.timer"]
    assert render(tmp_path, doc) == expected


def gateway_check() -> Doc:
    doc = only("router_calls")
    del doc["router_calls"]
    doc["model_check"] = {"region": "example-region-1", "address": GATEWAY, "key_parameter": "/example/check"}
    doc["systemd"]["jobs"] = {"model-check": {"user": "probe", "on_calendar": "hourly", "memory": memory(30)}}
    return doc


def test_the_gateway_check_runs_hourly_without_the_old_probes(tmp_path: Path) -> None:
    doc = gateway_check()
    units = render(tmp_path, doc)
    assert units.keys() == {"krepis-model-check.service", "krepis-model-check.timer"}
    assert " -m krepis.model_check --config " in units["krepis-model-check.service"]
    assert "OnCalendar=hourly" in units["krepis-model-check.timer"]
    del doc["systemd"]["jobs"]["model-check"]
    with pytest.raises(SystemExit):
        render(tmp_path, doc)


def gateway_with_export() -> Doc:
    doc = gateway_check()
    probes = only("router_probes")
    doc["router_probes"] = probes["router_probes"]
    doc["systemd"]["jobs"]["spend-export"] = probes["systemd"]["jobs"]["spend-export"]
    return doc


def test_the_spend_export_outlives_the_old_probes(tmp_path: Path) -> None:
    units = render(tmp_path, gateway_with_export())
    assert units.keys() == {f"krepis-{job}.{kind}" for job in ("model-check", "spend-export")
                            for kind in ("service", "timer")}


@pytest.mark.parametrize("job", sorted(JOBS["router_probes"] - {"spend-export"}))
def test_both_kinds_of_check_would_ask_the_same_models(tmp_path: Path, job: str) -> None:
    doc = gateway_with_export()
    doc["systemd"]["jobs"][job] = document()["systemd"]["jobs"][job]
    with pytest.raises(SystemExit):
        render(tmp_path, doc)


def test_the_gateway_check_refuses_old_probe_lanes(tmp_path: Path) -> None:
    doc = gateway_with_export()
    doc["systemd"]["lanes"] = document()["systemd"]["lanes"]
    with pytest.raises(SystemExit):
        render(tmp_path, doc)


def test_the_unit_outlives_the_wait_for_the_router(tmp_path: Path) -> None:
    """systemd killing a healthy run that waited for the router to restart."""
    unit = render(tmp_path, document())["krepis-edge-secrets.service"]
    limit = next(int(line.split("=", 1)[1]) for line in unit.splitlines() if line.startswith("TimeoutStartSec="))
    assert limit >= 420 + ROUTER_WAIT


@pytest.mark.parametrize("section", JOBS)
def test_a_folder_with_one_package_gets_only_its_own_jobs(tmp_path: Path, section: str) -> None:
    """A second product rendering, and so taking over, the units of the first."""
    names = render(tmp_path, only(section)).keys()
    steps = {name for name in names if name.startswith("krepis-model-probe-")}
    assert names - steps == {f"krepis-{job}.{kind}" for job in JOBS[section] for kind in ("service", "timer")}
    assert bool(steps) == (section == "router_probes")


INJECTED = "x\nExecStartPre=+/bin/LEAKED"


@pytest.mark.parametrize("doc, where", [
    (changed(INJECTED, "deploy", "product"), "deploy.product"),
    (changed(f"/srv/{INJECTED}", "deploy", "root"), "deploy.root"),
    (changed(f"a/{INJECTED}", "deploy", "source", "config"), "deploy.source.config"),
    (changed([f"/bin:{INJECTED}"], "systemd", "path"), "systemd.path"),
    (changed(["/bin/%LEAKED"], "systemd", "path"), "systemd.path"),
    (changed(INJECTED, "systemd", "jobs", "edge-secrets", "user"), "user"),
    (changed(f"daily {INJECTED}", "systemd", "jobs", "edge-secrets", "on_calendar"), "on_calendar"),
    (changed([f"b {INJECTED}"], "systemd", "lanes", "cli-one", "groups"), "groups"),
    (changed(["/LEAKED /etc"], "systemd", "lanes", "cli-one", "writable"), "writable"),
    (changed(f"/var/lib/{INJECTED}", "router_probes", "state_dir"), "state_directory"),
    (changed("/var/lib/LEAKED/../../etc", "router_probes", "state_dir"), "state_directory"),
    (changed("/tmp/LEAKED", "router_probes", "state_dir"), "state_directory"),
    (changed({INJECTED: ["--json"]}, "router_probes", "cli_lanes"), "string_pattern_mismatch"),
    (changed("LEAKED", "systemd", "user"), "extra_forbidden"),
    (changed(None, "systemd", "jobs", "edge-secrets", "memory"), "jobs.<key>.memory: missing"),
    (changed(None, "systemd", "lanes", "cli-one", "memory"), "lanes.<key>.memory: missing"),
    (changed(None, "systemd", "jobs", "edge-secrets", "memory", "high"), "memory.high: missing"),
    (changed("infinity", "systemd", "jobs", "edge-secrets", "memory", "max"), "memory.max"),
    (changed({"high": "2G", "max": "2047M"}, "systemd", "jobs", "edge-secrets", "memory"), "high_above_max"),
    (changed(None, "systemd", "jobs", "spend-export"), "jobs_differ_from_sections"),
    (changed(None, "systemd", "jobs", "declared-routes"), "jobs_differ_from_sections"),
    (changed(None, "edge_secrets"), "jobs_differ_from_sections"),
    (changed(None, "systemd", "lanes", "native-one"), "lanes_differ_from_probes"),
    (changed(None, "deploy", "deploy_unit"), "deploy.deploy_unit"),
    (changed([["/usr/bin/true"]], "deploy", "health", "commands"), "edge_not_started_at_deploy"),
    (changed([["/usr/bin/systemctl", "--no-block", "start", "krepis-edge-secrets.service"]], "deploy", "health", "commands"),
     "edge_not_started_at_deploy"),
])
def test_a_value_that_could_change_a_unit_or_lose_a_job_is_refused_and_not_repeated(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], doc: Doc, where: str) -> None:
    with pytest.raises(SystemExit) as refused:
        main(["config", "check", "--config", str(write(tmp_path, doc))])
    error = capsys.readouterr().err
    assert refused.value.code == 2 and where in error and "LEAKED" not in error


def lane_registry(path: Path, *live: str, retired: str = "retired-one") -> Path:
    native = [{"id": lane, "status": "active", "execution_transport": "native"} for lane in live]
    native.append({"id": retired, "status": "deprecated", "execution_transport": "native"})
    path.write_text(yaml.safe_dump({"models": [{"id": "alpha", "status": "active"}], "model_groups": {"low": ["alpha"]},
                                    "native_registry": {"models": native, "model_groups": {"all": [*live, retired]}}}))
    return path


@pytest.mark.parametrize("live, message", [
    (("cli-one", "native-one", "new-one"), "neither a lane nor skipped: new-one"),
    (("cli-one",), "1 of the lanes and skipped lanes are no live target"),  # its id is not the registry's: not named
    ((), "the registry could not be examined"),
])
def test_a_lane_that_only_one_file_knows_is_refused_before_it_is_deployed(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], live: tuple[str, ...], message: str) -> None:
    """A subscription that no probe asks, or a lane whose result is always missing: a check that is red on every run."""
    config, registry = write(tmp_path, document()), tmp_path / "models.yaml"
    argv = ["config", "check", "--config", str(config), "--registry", str(registry)]
    assert main([*argv[:-1], str(lane_registry(registry, "cli-one", "native-one"))]) == 0
    if live:
        _ = lane_registry(registry, *live)
    else:
        registry.write_text("models: [{id: LEAKED")
    with pytest.raises(SystemExit) as refused:
        main(argv)
    error = capsys.readouterr().err
    assert refused.value.code == 2 and message in error
    assert not any(text in error for text in ("LEAKED", "native-one", "retired-one"))


def test_plan_usage_without_probe_settings_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    doc = only("llm_usage")
    doc["systemd"]["jobs"]["plan-usage"] = document()["systemd"]["jobs"]["plan-usage"]
    with pytest.raises(SystemExit) as refused:
        main(["config", "check", "--config", str(write(tmp_path, doc))])
    assert refused.value.code == 2 and "jobs_differ_from_sections" in capsys.readouterr().err


@pytest.mark.parametrize("doc", [only("llm_usage"), gateway_with_export()])
def test_a_registry_given_to_a_folder_without_probes_is_refused(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], doc: Doc) -> None:
    """A check that passes because it compared nothing."""
    config, registry = write(tmp_path, doc), lane_registry(tmp_path / "models.yaml")
    with pytest.raises(SystemExit):
        main(["config", "check", "--config", str(config), "--registry", str(registry)])
    assert "no lanes to compare" in capsys.readouterr().err


def test_a_job_scheduled_twice_is_refused(tmp_path: Path) -> None:
    """The first of two schedules for one job silently lost."""
    path = write(tmp_path, document())
    path.write_text(path.read_text().replace("    spend-export:", "    spend-export: {user: a, on_calendar: daily}\n    spend-export:"))
    with pytest.raises(SystemExit):
        main(["config", "check", "--config", str(path)])


def test_a_mistyped_command_line_is_refused_and_not_repeated(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as refused:
        main(["config", "check", "--config", "x", "sk-LEAKED"])
    assert refused.value.code == 2 and "LEAKED" not in capsys.readouterr().err


def test_every_rendered_command_is_one_its_program_takes(tmp_path: Path) -> None:
    """A package renaming a command that a unit still calls, seen only as a failed unit on the host."""
    commands = [line.split(" -m ")[1].split() for text in render(tmp_path, document()).values()
                for line in text.splitlines() if line.startswith("ExecStart=")]
    assert commands
    for argv in commands:  # the configuration does not exist here: refused after the command line, not at it
        done = subprocess.run([sys.executable, "-m", *argv], capture_output=True, text=True, check=False)
        assert done.returncode == 2 and "usage:" not in done.stderr, argv


@pytest.mark.skipif(not shutil.which("systemd-analyze"), reason="needs systemd")
def test_systemd_accepts_every_unit_without_a_warning(tmp_path: Path) -> None:
    """A misspelt setting or schedule, which systemd skips with only a log line."""
    root = tmp_path / "root"
    python = root / "current/venv/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(shutil.which("true") or "/bin/true")
    units = render(tmp_path, changed(str(root), "deploy", "root"))
    done = subprocess.run(["systemd-analyze", "verify", *(str(tmp_path / "units" / name) for name in units)],
                          capture_output=True, text=True, check=False, env={**os.environ, "SYSTEMD_LOG_LEVEL": "warning"})
    ours = [line for line in done.stderr.splitlines() if "krepis-" in line]
    assert (done.returncode, ours) == (0, []), done.stderr
