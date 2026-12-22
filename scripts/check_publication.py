#!/usr/bin/env python3
"""Refuse deployment identifiers in the host deploy packages and their tests."""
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


def main() -> int:
    tracked = subprocess.check_output([
        "git", "ls-files", "-z", "--", "src/krepis/agent_slot", "tests/test_agent_slot*.py",
        "src/krepis/host_cli.py", "src/krepis/router_host", "tests/test_router_host*.py",
        "tests/fixtures/router_host_units",
        "src/krepis/host_jobs.py", "src/krepis/host_units.py", "src/krepis/unit_memory.py",
        "tests/test_host_jobs*.py", "tests/fixtures/host_jobs_units",
        "src/krepis/router_probes", "tests/test_router_probes.py",
    ])
    findings = 0
    for name in tracked.decode().split("\0"):
        if not name:
            continue
        source = Path(name).read_text(encoding="utf-8")
        for kind, expression in PATTERNS.items():
            for number, line in enumerate(source.splitlines(), start=1):
                if re.search(expression, line):
                    print(f"{name}:{number}: {kind}")
                    findings += 1
    print(f"Host deploy publication check: {findings} finding(s)")
    return int(findings > 0)


if __name__ == "__main__":
    raise SystemExit(main())
