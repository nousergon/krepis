#!/usr/bin/env python3
"""Refuse every shape of a deployment identifier in the host deploy packages.

The shared Gitleaks scan (.github/workflows/gitleaks.yml) refuses real AWS ids and private references in any file."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

PATTERNS = {
    "AWS account identifier": r"(?<![\d\w])\d{12}(?![\d\w])",
    "AWS resource name": r"\barn:aws[a-z-]*:",
    "EC2 instance identifier": r"\bi-[0-9a-f]{8,17}\b",
    "object store URI": r"\bs3://[a-z0-9][a-z0-9.-]+",
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "access key identifier": r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    "Slack identifier": r"\b[CDGTUW][A-Z0-9]{8,13}\b",
    "deployment hostname": r"https?://(?!(?:example\.(?:com|net|org)|127\.0\.0\.1)(?:[/:]|$))[a-z0-9-]+(?:\.[a-z0-9-]+)+",
    "deployment checkout or software path": r"/(?:home|opt)/[A-Za-z0-9_.-]+",
}


def scan(pathspec: tuple[str, ...], patterns: dict[str, str]) -> set[tuple[str, int, str]]:
    listed = subprocess.check_output(["git", "ls-files", "-z", "--", *pathspec]).decode().split("\0")
    return {
        (name, number, kind)
        for name in listed if name
        for number, line in enumerate(Path(name).read_text(encoding="utf-8", errors="replace").splitlines(), start=1)
        for kind, expression in patterns.items() if re.search(expression, line)
    }


def main() -> int:
    findings = scan((
        "src/krepis/agent_slot", "tests/test_agent_slot*.py",
        "src/krepis/host_cli.py", "src/krepis/router_host", "tests/test_router_host*.py",
        "tests/fixtures/router_host_units",
        "src/krepis/host_jobs.py", "src/krepis/host_units.py", "src/krepis/unit_memory.py",
        "tests/test_host_jobs*.py", "tests/fixtures/host_jobs_units",
        "src/krepis/router_probes", "tests/test_router_probes.py",
    ), PATTERNS)
    for name, number, kind in sorted(findings):
        print(f"{name}:{number}: {kind}")
    print(f"Publication check: {len(findings)} finding(s)")
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())
