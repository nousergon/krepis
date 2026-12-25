"""The bridge guard: its nftables table, its start check and the health probe, with fake commands."""
from __future__ import annotations

import hashlib
import json
import socket
import subprocess
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import pytest

from krepis.agent_slot import live, network, publish_agens_health
from krepis.agent_slot.settings import Settings
from krepis.host_units import METADATA_SERVICE
from tests import test_agent_slot

settings = test_agent_slot.settings
deployment = test_agent_slot.deployment
candidate = test_agent_slot.candidate

Run = Callable[..., "subprocess.CompletedProcess[str]"]

INSPECT = json.dumps([{"name": "podman", "network_interface": "podman0",
                       "subnets": [{"subnet": "10.88.0.0/16", "gateway": "10.88.0.1"}]}])
#: Host addresses a test process can bind: Linux routes all of 127.0.0.0/8 to loopback.
ADDRESSES = json.dumps([
    {"ifname": "lo", "flags": ["LOOPBACK", "UP"],
     "addr_info": [{"family": "inet", "local": "127.0.0.1"}, {"family": "inet6", "local": "::1"}]},
    {"ifname": "eth0", "flags": ["UP"],
     "addr_info": [{"family": "inet", "local": "127.0.0.5"}, {"family": "inet6", "local": "fe80::1"}]},
])


def table(drops: int, packets: int = 3) -> str:
    rules = [{"rule": {"expr": [{"match": {}}, {"accept": None}]}}]
    rules += [{"rule": {"expr": [{"match": {}}, {"counter": {"packets": packets, "bytes": 1}}, {"drop": None}]}}
              for _ in range(drops)]
    return json.dumps({"nftables": [{"metainfo": {}}, {"table": {}}, {"chain": {}}, *rules]})


def fake(*, guard: subprocess.CompletedProcess[str] | None = None,
         exec_: Callable[[list[str]], subprocess.CompletedProcess[str]] | None = None) -> tuple[Run, list[list[str]]]:
    calls: list[list[str]] = []

    def run(argv: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        if "nft" in Path(argv[0]).name:
            return guard or subprocess.CompletedProcess(argv, 0, table(network.GUARD_DROPS), "")
        if Path(argv[0]).name == "ip":
            return subprocess.CompletedProcess(argv, 0, ADDRESSES, "")
        if argv[1:3] == ["network", "inspect"]:
            return subprocess.CompletedProcess(argv, 0, INSPECT, "")
        assert argv[1] == "exec", argv
        if exec_ is not None:
            return exec_(argv)
        return subprocess.CompletedProcess(argv, 0, json.dumps({"reached": [], "router": {"status": 401}}), "")

    return run, calls


@pytest.fixture(autouse=True)
def tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(network.shutil, "which", lambda name, path=None: f"/usr/sbin/{name}")


def test_ruleset_drops_broadcast_multicast_host_addresses_and_metadata_entering_from_the_bridge() -> None:
    assert network.ruleset("podman0") == (
        "table inet agent_guard\n"
        "delete table inet agent_guard\n"
        "table inet agent_guard {\n"
        "\tchain prerouting {\n"
        "\t\ttype filter hook prerouting priority -150; policy accept;\n"
        '\t\tiifname "podman0" ct state established,related accept\n'
        '\t\tiifname "podman0" fib daddr type { broadcast, multicast } counter drop\n'
        '\t\tiifname "podman0" fib daddr type local counter drop\n'
        '\t\tiifname "podman0" ip daddr 169.254.169.254 counter drop\n'
        '\t\tiifname "podman0" ip6 daddr fd00:ec2::254 counter drop\n'
        "\t}\n"
        "}\n")
    # One home for the metadata addresses: the probe-lane units deny the same ones.
    assert [str(address) for address in network.METADATA] == METADATA_SERVICE.split()


def test_allowed_router_port_is_accepted_after_broadcast_and_before_the_host_address_drop() -> None:
    rules = network.ruleset("podman0", allow_tcp_ports=[8080, 8080]).splitlines()
    allow = rules.index('\t\tiifname "podman0" fib daddr type local tcp dport 8080 accept')
    # The allowed port never opens a broadcast or multicast destination.
    assert rules.index('\t\tiifname "podman0" fib daddr type { broadcast, multicast } counter drop') < allow
    assert allow < rules.index('\t\tiifname "podman0" fib daddr type local counter drop')
    assert sum("dport" in rule for rule in rules) == 1


@pytest.mark.parametrize(("interface", "ports"), [('podman0" accept #', ()), ("", ()), ("podman0", (0,)),
                                                  ("podman0", (65536,))])
def test_ruleset_refuses_an_interface_or_port_that_is_not_one(interface: str, ports: tuple[int, ...]) -> None:
    with pytest.raises(network.Refused, match=network.BRIDGE_UNREADABLE):
        network.ruleset(interface, allow_tcp_ports=ports)


@pytest.mark.parametrize("document", ["[]", "{}", "not json", json.dumps([{"network_interface": "podman0",
                                                                          "subnets": []}])])
def test_bridge_without_an_interface_and_gateway_is_refused(document: str) -> None:
    with pytest.raises(network.Refused, match=network.BRIDGE_UNREADABLE):
        network.bridge(document)


def test_bridge_reads_the_interface_and_gateway_podman_reports() -> None:
    found = network.bridge(INSPECT)
    assert found.interface == "podman0" and [str(g) for g in found.gateways] == ["10.88.0.1"]


def test_guard_check_refuses_a_missing_table() -> None:
    run, _ = fake(guard=subprocess.CompletedProcess([], 1, "", "No such file or directory"))
    with pytest.raises(network.Refused, match=network.GUARD_MISSING):
        network.check(run)


@pytest.mark.parametrize("document", [table(network.GUARD_DROPS - 1), table(network.GUARD_DROPS + 1), "{}",
                                      json.dumps({"nftables": [{"rule": {"expr": [{"counter": {}}, {"drop": None}]}}]})])
def test_guard_check_refuses_a_table_whose_drop_rules_were_removed(document: str) -> None:
    run, _ = fake(guard=subprocess.CompletedProcess([], 0, document, ""))
    with pytest.raises(network.Refused, match=network.GUARD_INCOMPLETE):
        network.check(run)


def test_guard_check_counts_the_packets_every_drop_rule_dropped() -> None:
    run, _ = fake(guard=subprocess.CompletedProcess([], 0, table(network.GUARD_DROPS, packets=4), ""))
    assert network.check(run) == 4 * network.GUARD_DROPS


def test_probe_listens_on_every_host_address_and_tries_loopback_gateway_and_metadata() -> None:
    seen: dict[str, object] = {}

    def exec_(argv: list[str]) -> subprocess.CompletedProcess[str]:
        request = json.loads(argv[-1])
        seen.update(request)
        # Each canary is listening while the probe runs: an open path would connect.
        for host, port in request["targets"]:
            if port != network.METADATA_PORT:
                socket.create_connection((host, port), timeout=1).close()
        return subprocess.CompletedProcess(argv, 0, json.dumps({"reached": [], "router": {"status": 401}}), "")

    run, calls = fake(exec_=exec_)
    listed = network.canary_addresses
    with pytest.MonkeyPatch.context() as patch:
        # 10.88.0.1 is not on a test machine, so listen on a loopback address in its place; and a
        # test machine may have no IPv6, so leave ::1 to test_canary_addresses_put_loopback_first.
        patch.setattr(network, "canary_addresses", lambda hosts, gateways: [
            address if address != "10.88.0.1" else "127.0.0.6" for address in listed(hosts, gateways)
            if address != "::1"])
        result = run_probe(run)
    targets = [host for host, _ in seen["targets"]]  # type: ignore[union-attr]
    assert targets == ["127.0.0.1", "127.0.0.2", "127.0.0.6", "127.0.0.5", "169.254.169.254"]
    assert seen["config"] == "/etc/agent/config.json"
    assert [argv[:4] for argv in calls if argv[1:2] == ["exec"]] == [["podman", "exec", "agent", "node"]]
    assert result == network.Isolation(details={"guard_drops": 3 * network.GUARD_DROPS, "probed": 5,
                                                "router_status": 401})


def run_probe(run: Run) -> network.Isolation:
    return network.probe(run, podman="podman", container="agent", config="/etc/agent/config.json")


def test_canary_addresses_put_loopback_first_and_skip_link_local() -> None:
    hosts = network.host_addresses(ADDRESSES)
    gateways = network.bridge(INSPECT).gateways
    assert network.canary_addresses(hosts, gateways) == ["127.0.0.1", "127.0.0.2", "10.88.0.1", "127.0.0.5", "::1"]


def test_metadata_over_ipv6_is_tried_only_when_the_host_has_global_ipv6() -> None:
    hosts = network.host_addresses(ADDRESSES)
    assert network.metadata_targets(hosts) == [("169.254.169.254", 80)]
    with_v6 = hosts | {network.ip_address("2600:1f18::5")}
    assert network.metadata_targets(with_v6) == [("169.254.169.254", 80), ("fd00:ec2::254", 80)]


def isolated_run(reached: list[str], router: dict[str, object], **kwargs: object) -> network.Isolation:
    run, _ = fake(exec_=lambda argv: subprocess.CompletedProcess(
        argv, 0, json.dumps({"reached": reached, "router": router}), ""), **kwargs)  # type: ignore[arg-type]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(network, "canaries", fake_canaries)
        return run_probe(run)


class fake_canaries:  # stands in for the context manager function, under its name
    def __init__(self, addresses: list[str]) -> None:
        self.targets = [(address, 1) for address in addresses]

    def __enter__(self) -> list[tuple[str, int]]:
        return self.targets

    def __exit__(self, *_: object) -> None:
        return None


def test_a_reached_host_address_fails_isolation_by_name() -> None:
    result = isolated_run(["127.0.0.5", "169.254.169.254"], {"status": 401})
    assert result.failed == (f"{network.ISOLATION_BREACHED}: 127.0.0.5",
                             f"{network.ISOLATION_BREACHED}: 169.254.169.254")
    assert result.degraded == ()


def test_a_missing_guard_fails_even_when_nothing_was_reached() -> None:
    result = isolated_run([], {"status": 200}, guard=subprocess.CompletedProcess([], 1, "", ""))
    assert result.failed == (network.GUARD_MISSING,)


@pytest.mark.parametrize(("router", "reason"), [({"error": "ENOTFOUND"}, "ENOTFOUND"), ({"status": 503}, "503"),
                                                ({"status": "401"}, "None")])
def test_a_router_that_does_not_answer_degrades_with_its_cause(router: dict[str, object], reason: str) -> None:
    result = isolated_run([], router)
    assert result.failed == () and result.degraded == (f"{network.ROUTER_UNREACHABLE}: {reason}",)


@pytest.mark.parametrize("output", ["", "[]", json.dumps({"reached": "127.0.0.1", "router": {}}),
                                    json.dumps({"reached": [], "router": None})])
def test_unreadable_probe_output_is_unverified_never_isolated(output: str) -> None:
    run, _ = fake(exec_=lambda argv: subprocess.CompletedProcess(argv, 0, output, ""))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(network, "canaries", fake_canaries)
        assert run_probe(run).degraded == (network.PROBE_FAILED,)


def test_a_container_that_cannot_run_the_probe_is_unverified() -> None:
    run, _ = fake(exec_=lambda argv: subprocess.CompletedProcess(argv, 125, "", "no such container"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(network, "canaries", fake_canaries)
        assert run_probe(run).degraded == (network.PROBE_FAILED,)


def test_a_canary_that_cannot_listen_is_unverified() -> None:
    run, _ = fake()
    with pytest.MonkeyPatch.context() as patch:
        # 10.88.0.1 is not an address of a test machine, so binding it fails.
        patch.setattr(network, "read_host_addresses", lambda _run: frozenset())
        assert run_probe(run).degraded == (network.CANARY_UNAVAILABLE,)


def test_missing_tool_is_refused_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(network.shutil, "which", lambda name, path=None: None)
    with pytest.raises(network.Refused, match=network.TOOL_MISSING):
        network.check(fake()[0])


@pytest.mark.parametrize("document", ["{}", "[{\"addr_info\": [{\"family\": \"inet\"}]}]"])
def test_unreadable_host_addresses_are_refused(document: str) -> None:
    with pytest.raises(network.Refused, match=network.ADDRESSES_UNREADABLE):
        network.host_addresses(document)


def test_breached_isolation_fails_the_health_record_and_its_unit(tmp_path: Path) -> None:
    now = datetime(2025, 1, 2, tzinfo=timezone.utc)
    heartbeat = tmp_path / "heartbeat.json"
    heartbeat.write_text(json.dumps({"updated": now.timestamp(), "connected": True, "inference_available": True}))
    breached = network.Isolation(failed=(network.GUARD_MISSING,))
    record = publish_agens_health.health_record(heartbeat, lambda: now, 60, 300, "agent", isolation=breached)
    assert record["breached"] is True and record["down"] is False
    assert record["state"] == "degraded" and record["state_reason"] == network.GUARD_MISSING
    unverified = network.Isolation(degraded=(network.PROBE_FAILED,), details={"probed": 3})
    record = publish_agens_health.health_record(heartbeat, lambda: now, 60, 300, "agent", isolation=unverified)
    assert record["breached"] is False and record["agent"]["network"] == {"probed": 3}  # type: ignore[index]
    assert record["state_reason"] == network.PROBE_FAILED


@pytest.mark.parametrize(("breached", "status"), [(True, "error"), (False, "attention")])
def test_breach_publishes_an_error_envelope(tmp_path: Path, settings: Settings, breached: bool,
                                           status: str) -> None:
    sent: list[dict[str, object]] = []
    s3 = test_agent_slot.ObjectStore()
    health = publish_agens_health.HealthPublishSettings(
        check_id="sample_check", label="Sample", cadence_minutes=5, stale_after_s=300, record_key="a/health.json",
        details_key="a", metrics_outbox=str(tmp_path / "outbox"), run_id_prefix="a:", run_key="a", run_name="A",
        run_source="a")
    record = {"state": "degraded", "state_reason": "x", "down": False, "breached": breached,
              "observed_at": "2025-01-02T00:00:00Z"}
    publish_agens_health.publish(record, now=datetime(2025, 1, 2, tzinfo=timezone.utc), settings=settings,
                                 health=health, s3=s3, build=lambda **fields: {"status": fields["status"]},
                                 write_window=lambda _at: None, write_health=sent.append)
    envelope = json.loads(s3.objects[settings.bucket, settings.check_path("sample_check/latest.json")])
    assert envelope["status"] == status


def test_cli_renders_checks_and_probes_with_the_same_code(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    run, _ = fake()
    output = tmp_path / "guard.nft"
    assert network.main(["render", "--podman", "podman", "--output", str(output), "--allow-tcp-port", "8080"],
                        run=run) == 0
    assert output.read_text() == network.ruleset("podman0", allow_tcp_ports=[8080])
    assert network.main(["check"], run=run) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == {
        "event": "agent_network", "command": "check", "outcome": "loaded", "guard_drops": 3 * network.GUARD_DROPS}
    monkeypatch.setattr(network, "canaries", fake_canaries)
    probe = ["probe", "--podman", "podman", "--container", "agent", "--config", "/etc/agent/config.json"]
    assert network.main(probe, run=run) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "isolated"
    breached, _ = fake(guard=subprocess.CompletedProcess([], 1, "", ""))
    assert network.main(probe, run=breached) == 1
    assert json.loads(capsys.readouterr().out)["failed"] == [network.GUARD_MISSING]
    assert network.main(["check"], run=breached) == 1
    assert json.loads(capsys.readouterr().err)["reason"] == network.GUARD_MISSING


def test_a_new_live_unit_template_is_a_new_release(candidate: tuple[Path, str], tmp_path: Path, settings: Settings,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """A krepis release that changes the live unit re-benches and promotes with no input changed."""
    from krepis.agent_slot import context

    repo, sha = candidate

    def release_id(folder: str) -> str:
        return context.stage(repo, sha, test_agent_slot.AGENT, tmp_path / folder, settings.layout,
                             role=test_agent_slot.ROLE, digest=test_agent_slot.DIGEST)["agent_inputs_sha256"]

    current = release_id("current")
    monkeypatch.setattr(context, "LIVE_UNIT_TEMPLATE", "next")
    assert release_id("next") != current


#: The live unit's text, by template identity. A change to `live.quadlet` fails here until
#: `context.LIVE_UNIT_TEMPLATE` is bumped, so a changed unit always reaches the live agent.
LIVE_UNIT_SHA256 = {"bridge-guard-1": "9a82f7682010df3d3820b1cbdb1742a391c19fe610ea2a455f480724e86b68c0"}


def test_live_unit_text_is_pinned_to_its_template_identity(deployment: live.LiveSettings) -> None:
    from krepis.agent_slot import context

    fixed = deployment.model_copy(update={
        "bundle_unit": "/srv/example/assistant.service", "quadlet_path": "/srv/example/assistant.container",
        "generator": "/srv/example/generator", "state": "/srv/example/state/state.db",
        "root": "/srv/example/rollouts", "credential_dir": "/srv/example/credentials",
        "installed_hold": "/srv/example/hold.json"})
    unit = live.quadlet(test_agent_slot.PIN.reference, uid=34, gid=51, memory_max=1, tasks_max=1,
                        config=Path("/srv/example/config.json"), role=Path("/srv/example/role"),
                        deployment=fixed, umount="/usr/bin/umount", image_spec=Path("/srv/example/image.json"),
                        refs=Path("/srv/example/refs.json"), targets=["API_KEY"])
    assert hashlib.sha256(unit.encode()).hexdigest() == LIVE_UNIT_SHA256[context.LIVE_UNIT_TEMPLATE]


def test_every_probe_command_ends_within_the_health_units_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    timeouts: list[float] = []
    run, _ = fake()

    def timed(argv: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
        timeouts.append(timeout)
        return run(argv, timeout=timeout)

    monkeypatch.setattr(network, "canaries", fake_canaries)
    run_probe(timed)
    assert len(timeouts) == 4 and sum(timeouts) <= network.PROBE_BUDGET_S


@pytest.mark.parametrize(("error", "code"), [
    (subprocess.TimeoutExpired(["podman"], 1), network.PROBE_TIMEOUT),
    (subprocess.CalledProcessError(1, ["podman"]), network.PROBE_FAILED),
    (PermissionError(13, "denied"), network.PROBE_FAILED),
    (UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid"), network.PROBE_FAILED),
])
def test_a_probe_command_that_cannot_finish_is_a_fixed_degraded_code(error: Exception, code: str) -> None:
    run, _ = fake()

    def broken(argv: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
        if argv[1:2] == ["exec"]:
            raise error
        return run(argv, timeout=timeout)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(network, "canaries", fake_canaries)
        result = run_probe(broken)
    assert result.failed == () and result.degraded == (code,)


def test_a_guard_check_that_times_out_is_degraded_and_a_missing_guard_still_fails() -> None:
    run, _ = fake(guard=subprocess.CompletedProcess([], 1, "", ""))

    def slow_nft(argv: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
        if Path(argv[0]).name == "nft":
            raise subprocess.TimeoutExpired(argv, timeout)
        return run(argv, timeout=timeout)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(network, "canaries", fake_canaries)
        slow = run_probe(slow_nft)
        assert (slow.failed, slow.degraded) == ((), (network.PROBE_TIMEOUT,))
        assert slow.details["router_status"] == 401  # the rest of the probe still ran
        assert run_probe(run).failed == (network.GUARD_MISSING,)


def test_health_publishes_when_every_probe_command_times_out(
        tmp_path: Path, settings: Settings, deployment: live.LiveSettings, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real runner raises TimeoutExpired; the publisher still writes both records."""
    doc = test_agent_slot.config_document(settings, deployment, agent="worker")
    Path(deployment.quadlet_path).write_text("[Container]\n")  # installed: a never-installed agent is not probed
    heartbeat = tmp_path / "heartbeat.json"
    now = datetime(2025, 1, 2, tzinfo=timezone.utc)
    heartbeat.write_text(json.dumps({"updated": now.timestamp(), "connected": True, "inference_available": True}))
    doc["live"]["worker"].update(health_path=str(heartbeat), health_fresh_seconds=60)
    doc["live"]["worker"]["health_publish"].update(metrics_outbox=str(tmp_path / "outbox"))
    config = tmp_path / "config.json"
    config.write_text(json.dumps(doc))
    s3 = test_agent_slot.ObjectStore()

    def hung(argv: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
        # What subprocess.run raises, through slot.run_command, when a command outlives its timeout.
        return subprocess.run(["sleep", "5"], capture_output=True, text=True, timeout=0.01, check=False)

    class Now(datetime):
        @classmethod
        def now(cls, tz: object = None) -> datetime:  # type: ignore[override]
            return now

    monkeypatch.setattr(publish_agens_health, "datetime", Now)
    monkeypatch.setattr(publish_agens_health.slot, "run_command", hung)
    monkeypatch.setattr(publish_agens_health.slot, "s3_client", lambda _region: s3)
    monkeypatch.setattr(publish_agens_health.metrics, "flush_metrics", lambda *_a, **_k: None)
    monkeypatch.setattr(publish_agens_health, "import_module", lambda _name: type(
        "Lib", (), {"build": staticmethod(lambda **fields: {"status": fields["status"], "summary": fields["summary"]})}))
    health = doc["live"]["worker"]["health_publish"]
    assert publish_agens_health.main(["--config", str(config), "--agent", "worker"]) == 0
    envelope = json.loads(s3.objects[settings.bucket, settings.check_path(f"{health['check_id']}/latest.json")])
    assert envelope == {"status": "attention", "summary": network.PROBE_TIMEOUT}
    record = json.loads(s3.objects[settings.bucket, settings.check_path(health["record_key"])])
    assert record["state_reason"] == network.PROBE_TIMEOUT and record["breached"] is False
