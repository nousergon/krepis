"""Run agent containers on Podman's default bridge network and deny them the host's own addresses
and the instance metadata service, with a host firewall table on the bridge.

This is the pattern Docker documents for blocking the metadata service from containers (a rule in
its `DOCKER-USER` chain) and ECS applies on its bridge: the filter sits on the host, keyed on the
bridge interface, so the units' own hooks and runners keep the host's network and nothing has to
enumerate addresses. The table is this module's own (`inet agent_guard`); it never touches the
tables of netavark or anyone else, and never flushes the ruleset.

Commands, for the guard unit, the health publisher and a box probe, so all of them run this code:

- `render`: write the nftables file the guard unit loads.
- `check`: refuse when the guard table is missing or lacks a drop rule.
- `probe`: from inside a running container, every host address, loopback and the metadata
  service must be refused, and the agent's model router must answer."""
from __future__ import annotations

import json
import re
import shutil
import socket
import subprocess
import sys
from collections.abc import Generator, Iterable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from ipaddress import IPv4Address, IPv6Address, ip_address
from pathlib import Path
from typing import Union, cast

from krepis.host_units import METADATA_SERVICE
from krepis.safe_arguments import ArgumentParser

from . import swap
from .image import Runner

Address = Union[IPv4Address, IPv6Address]

#: Podman's default bridge network: Quadlet `Network=` and `podman run --network=`.
BRIDGE = "podman"
#: The oneshot unit that loads the table. The agent units bind to it, so they stop without it.
GUARD_UNIT = "agent-netguard.service"
GUARD_TABLE = "agent_guard"
#: The guard unit's RuntimeDirectory= and the file its ExecStart= loads.
GUARD_DIRECTORY = "agent-netguard"
GUARD_FILE = f"/run/{GUARD_DIRECTORY}/guard.nft"
METADATA: tuple[Address, ...] = tuple(ip_address(address) for address in METADATA_SERVICE.split())
#: Broadcast and multicast; every unicast address of the host; then each metadata address.
GUARD_DROPS = 2 + len(METADATA)
#: Where `ip` and `nft` live on a systemd host, whatever PATH the calling unit sets.
SYSTEM_PATH = "/usr/sbin:/usr/bin:/sbin:/bin"
#: Linux interface names: at most 15 bytes (IFNAMSIZ), written into the ruleset quoted.
INTERFACE = re.compile(r"[A-Za-z0-9_.-]{1,15}")
#: The metadata service always listens here.
METADATA_PORT = 80
#: Tried inside the container, where loopback is the container's own: they reach nothing there.
LOOPBACK_CANARIES = ("127.0.0.1", "127.0.0.2")
PROBE_TIMEOUT_MS = 2000
ROUTER_TIMEOUT_MS = 10000
#: Each command's bound, in seconds. A probe that hangs ends within PROBE_BUDGET_S, so the health unit,
#: whose start timeout adds this budget, publishes its result instead of being killed.
NFT_TIMEOUT_S = 10
IP_TIMEOUT_S = 10
INSPECT_TIMEOUT_S = 20
EXEC_TIMEOUT_S = 30
PROBE_BUDGET_S = NFT_TIMEOUT_S + IP_TIMEOUT_S + INSPECT_TIMEOUT_S + EXEC_TIMEOUT_S
#: Run by `node` inside the container. Prints the targets it connected to and what the router's
#: model list answered: an HTTP status (401 without a key still proves the route), or an error code.
PROBE = (
    "const net=require('net'),fs=require('fs');const a=JSON.parse(process.argv[1]);"
    "const c=([h,p])=>new Promise(r=>{const s=net.connect({host:h,port:p});"
    f"const d=(ok)=>{{s.destroy();r(ok?h:null)}};s.setTimeout({PROBE_TIMEOUT_MS},()=>d(false));"
    "s.on('connect',()=>d(true));s.on('error',()=>d(false))});"
    "const m=async()=>{try{const b=JSON.parse(fs.readFileSync(a.config,'utf8')).router.base_url"
    ".replace(/\\/+$/,'');"
    f"const r=await fetch(b+'/models',{{signal:AbortSignal.timeout({ROUTER_TIMEOUT_MS})}});"
    "return{status:r.status}}catch(e){return{error:String((e.cause&&e.cause.code)||e.name)}}};"
    "Promise.all([Promise.all(a.targets.map(c)),m()])"
    ".then(([x,y])=>console.log(JSON.stringify({reached:x.filter(Boolean),router:y})))"
)

ADDRESSES_UNREADABLE = "host_addresses_unreadable"
BRIDGE_UNREADABLE = "bridge_unreadable"
TOOL_MISSING = "network_tool_missing"
GUARD_MISSING = "network_guard_missing"
GUARD_INCOMPLETE = "network_guard_incomplete"
ISOLATION_BREACHED = "network_isolation_breached"
CANARY_UNAVAILABLE = "network_canary_unavailable"
PROBE_FAILED = "network_probe_failed"
PROBE_TIMEOUT = "network_probe_timeout"
#: The guard itself is not loaded whole: these page. Any other refusal only says the probe could not tell.
GUARD_FAILURES = frozenset({GUARD_MISSING, GUARD_INCOMPLETE, TOOL_MISSING})
ROUTER_UNREACHABLE = "router_unreachable"


class Refused(swap.Refused):
    """A refusal whose text is a fixed reason code."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def tool(name: str) -> str:
    found = shutil.which(name, path=SYSTEM_PATH)
    if found is None:
        raise Refused(TOOL_MISSING)
    return found


@dataclass(frozen=True)
class Bridge:
    interface: str
    gateways: tuple[Address, ...]


def bridge(document: str) -> Bridge:
    """The interface and gateways `podman network inspect` gives for the bridge network."""
    try:
        [network] = cast(list[dict[str, object]], json.loads(document))
        interface = str(network["network_interface"])
        gateways = tuple(ip_address(str(subnet["gateway"]))
                         for subnet in cast(list[dict[str, object]], network["subnets"]))
    except (ValueError, TypeError, KeyError, AttributeError):
        raise Refused(BRIDGE_UNREADABLE) from None
    if not INTERFACE.fullmatch(interface) or not gateways:
        raise Refused(BRIDGE_UNREADABLE)
    return Bridge(interface, gateways)


def step(run: Runner, argv: list[str], *, timeout: float, refused: str) -> str:
    """One command's output, or a fixed reason code: `refused` when it exits non-zero, and
    PROBE_TIMEOUT or PROBE_FAILED when it cannot be run to the end at all (its timeout, an
    OSError, undecodable output). Every command here goes through it, so none can escape a caller."""
    try:
        proc = run(argv, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise Refused(PROBE_TIMEOUT) from None
    except (subprocess.SubprocessError, OSError, ValueError):
        raise Refused(PROBE_FAILED) from None
    if proc.returncode:
        raise Refused(refused)
    return proc.stdout


def read_bridge(run: Runner, *, podman: str) -> Bridge:
    return bridge(step(run, [podman, "network", "inspect", BRIDGE], timeout=INSPECT_TIMEOUT_S,
                       refused=BRIDGE_UNREADABLE))


def ruleset(interface: str, *, allow_tcp_ports: Iterable[int] = ()) -> str:
    """The guard table, replaced whole: declaring then deleting it first makes the load atomic and
    repeatable. Its base chain runs before DNAT (priority -150) on packets that enter from the
    bridge. It drops broadcast and multicast destinations first, then `fib daddr type local`: every
    unicast address the host holds, now or later, the bridge gateway included. An allowed port is
    the one exception to that local drop, never to the first: a service of the host that the agent
    must reach by a name that resolves to one of the host's addresses."""
    ports = sorted(set(allow_tcp_ports))
    if not INTERFACE.fullmatch(interface) or any(not 0 < port < 65536 for port in ports):
        raise Refused(BRIDGE_UNREADABLE)
    entering = f'iifname "{interface}"'
    rules = [f"{entering} ct state established,related accept",
             f"{entering} fib daddr type {{ broadcast, multicast }} counter drop"]
    rules += [f"{entering} fib daddr type local tcp dport {port} accept" for port in ports]
    rules.append(f"{entering} fib daddr type local counter drop")
    rules += [f"{entering} {'ip' if address.version == 4 else 'ip6'} daddr {address} counter drop"
              for address in METADATA]
    body = "".join(f"\t\t{rule}\n" for rule in rules)
    return (f"table inet {GUARD_TABLE}\n"
            f"delete table inet {GUARD_TABLE}\n"
            f"table inet {GUARD_TABLE} {{\n"
            "\tchain prerouting {\n"
            "\t\ttype filter hook prerouting priority -150; policy accept;\n"
            f"{body}"
            "\t}\n"
            "}\n")


def guard_drops(document: str) -> int:
    """Packets the guard dropped, from `nft --json list table`. Refused unless every drop rule is there."""
    try:
        items = cast(list[dict[str, object]], cast(dict[str, object], json.loads(document))["nftables"])
        rules = [cast(list[dict[str, object]], cast(dict[str, object], item["rule"])["expr"])
                 for item in items if "rule" in item]
        drops = [expr for expr in rules if any("drop" in step for step in expr)]
        packets = sum(int(cast(int, cast(dict[str, object], step["counter"])["packets"]))
                      for expr in drops for step in expr if "counter" in step)
    except (ValueError, TypeError, KeyError, AttributeError):
        raise Refused(GUARD_INCOMPLETE) from None
    if len(drops) != GUARD_DROPS:
        raise Refused(GUARD_INCOMPLETE)
    return packets


def check(run: Runner) -> int:
    """The guard's dropped packets; refused when the table is not loaded whole."""
    return guard_drops(step(run, [tool("nft"), "--json", "list", "table", "inet", GUARD_TABLE],
                            timeout=NFT_TIMEOUT_S, refused=GUARD_MISSING))


def host_addresses(document: str) -> frozenset[Address]:
    """Every address `ip -json address show` lists, loopback included."""
    try:
        links: object = json.loads(document)
        if not isinstance(links, list):
            raise TypeError("not a list of links")
        found = {ip_address(str(entry["local"]))
                 for link in cast(list[dict[str, object]], links)
                 for entry in cast(list[dict[str, object]], link.get("addr_info") or [])
                 if entry.get("family") in ("inet", "inet6")}
    except (ValueError, TypeError, KeyError, AttributeError):
        raise Refused(ADDRESSES_UNREADABLE) from None
    return frozenset(found)


def read_host_addresses(run: Runner) -> frozenset[Address]:
    return host_addresses(step(run, [tool("ip"), "-json", "address", "show"], timeout=IP_TIMEOUT_S,
                               refused=ADDRESSES_UNREADABLE))


def canary_addresses(hosts: Iterable[Address], gateways: Iterable[Address]) -> list[str]:
    """Where the probe listens: the loopback canaries, then every host address and gateway. A
    link-local IPv6 address needs an interface named to be reached and is not tried; the guard's
    `fib daddr type local` covers it all the same."""
    found = {address for address in (*hosts, *gateways) if not address.is_link_local}
    ordered = sorted(found, key=lambda address: (address.version, int(address)))
    return list(dict.fromkeys([*LOOPBACK_CANARIES, *(str(address) for address in ordered)]))


def metadata_targets(hosts: Iterable[Address]) -> list[tuple[str, int]]:
    """The metadata service over IPv4, and over IPv6 when the host has a global IPv6 address."""
    ipv6 = any(address.version == 6 and address.is_global for address in hosts)
    return [(str(address), METADATA_PORT) for address in METADATA if address.version == 4 or ipv6]


@contextmanager
def canaries(addresses: Iterable[str]) -> Generator[list[tuple[str, int]], None, None]:
    """A listening socket on each address, on a port the kernel picks: a connection that the guard
    does not drop completes against it."""
    with ExitStack() as stack:
        targets: list[tuple[str, int]] = []
        for address in addresses:
            family = socket.AF_INET6 if ":" in address else socket.AF_INET
            listener = stack.enter_context(socket.socket(family, socket.SOCK_STREAM))
            listener.bind((address, 0))
            listener.listen(8)
            targets.append((address, cast(tuple[str, int], listener.getsockname())[1]))
        yield targets


@dataclass(frozen=True)
class Isolation:
    """`failed` pages: the guard is gone or something it denies was reached. `degraded`: the probe
    could not tell, or the agent's router did not answer."""

    failed: tuple[str, ...] = ()
    degraded: tuple[str, ...] = ()
    details: dict[str, object] = field(default_factory=dict[str, object])


def outcome(document: str) -> tuple[list[str], dict[str, object]]:
    """The probe's output: the targets it reached, and the router's answer."""
    try:
        row: object = json.loads(document)
    except ValueError:
        raise Refused(PROBE_FAILED) from None
    reached = cast(dict[str, object], row).get("reached") if isinstance(row, dict) else None
    router = cast(dict[str, object], row).get("router") if isinstance(row, dict) else None
    if not isinstance(reached, list) or not isinstance(router, dict):
        raise Refused(PROBE_FAILED)
    return [str(target) for target in cast(list[object], reached)], cast(dict[str, object], router)


def probe(run: Runner, *, podman: str, container: str, config: str) -> Isolation:
    """Check the guard table, then try each target from inside the running container. `podman exec`
    runs in the container's network namespace, so its packets enter from the bridge. `config` is
    the agent's config inside the container; its `router.base_url` names the router.

    It never raises: a step that fails is a fixed reason code, so the health record is always
    published. A guard that is not loaded whole is `failed`; any other step is `degraded`."""
    failed: list[str] = []
    degraded: list[str] = []
    details: dict[str, object] = {}
    try:
        details["guard_drops"] = check(run)
    except Refused as refused:
        (failed if refused.code in GUARD_FAILURES else degraded).append(refused.code)
    try:
        hosts = read_host_addresses(run)
        gateways = read_bridge(run, podman=podman).gateways
        with canaries(canary_addresses(hosts, gateways)) as targets:
            targets += metadata_targets(hosts)
            details["probed"] = len(targets)
            output = step(run, [podman, "exec", container, "node", "-e", PROBE,
                                json.dumps({"targets": targets, "config": config})],
                          timeout=EXEC_TIMEOUT_S, refused=PROBE_FAILED)
        reached, router = outcome(output)
    except Refused as refused:
        return Isolation(tuple(failed), tuple(dict.fromkeys([*degraded, refused.code])), details)
    except OSError:  # a canary that cannot listen; `step` turns a command's OSError into a code
        return Isolation(tuple(failed), tuple(dict.fromkeys([*degraded, CANARY_UNAVAILABLE])), details)
    failed += [f"{ISOLATION_BREACHED}: {target}" for target in reached]
    status = router.get("status")
    answered = status if type(status) is int else None
    details["router_status"] = answered
    if answered is None or answered >= 500:
        degraded.append(f"{ROUTER_UNREACHABLE}: {answered if answered is not None else router.get('error')}")
    return Isolation(tuple(failed), tuple(degraded), details)


def main(argv: list[str] | None = None, run: Runner | None = None) -> int:
    """`render`, `check` and `probe`. Each prints one JSON line, and exits 1 with a reason code when
    it refuses, so a unit that runs it fails."""
    from .slot import run_command  # slot imports this module

    parser = ArgumentParser(prog="network", description=main.__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    render = commands.add_parser("render")
    _ = render.add_argument("--podman", required=True)
    _ = render.add_argument("--output", required=True, type=Path)
    _ = render.add_argument("--allow-tcp-port", type=int, action="append", default=[])
    _ = commands.add_parser("check")
    trial = commands.add_parser("probe")
    _ = trial.add_argument("--podman", required=True)
    _ = trial.add_argument("--container", required=True)
    _ = trial.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    runner = run or run_command
    event: dict[str, object] = {"event": "agent_network", "command": args.command}
    try:
        if args.command == "render":
            text = ruleset(read_bridge(runner, podman=args.podman).interface,
                           allow_tcp_ports=cast(list[int], args.allow_tcp_port))
            _ = cast(Path, args.output).write_text(text, encoding="utf-8")
            event.update(outcome="rendered")
        elif args.command == "check":
            event.update(outcome="loaded", guard_drops=check(runner))
        else:
            result = probe(runner, podman=args.podman, container=args.container, config=args.config)
            bad = bool(result.failed or result.degraded)
            event.update(result.details, outcome="error" if bad else "isolated",
                         failed=list(result.failed), degraded=list(result.degraded))
            print(json.dumps(event))
            return int(bad)
    except Refused as refused:
        print(json.dumps({**event, "outcome": "error", "reason": refused.code}), file=sys.stderr)
        return 1
    print(json.dumps(event))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
