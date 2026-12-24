#!/usr/bin/env python3
"""Refuse deployment identifiers: real AWS ids in any file, every shape in the host deploy packages.

And a reference to an issue that a reader of this repository can't open."""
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

# Any file. AWS's example account, a repeated digit and i-0123456789abcdef* are the ids to write in a test.
REAL_IDS = {
    "AWS account identifier": r"(?<![\w.-])(?!(\d)\1{11}|123456789012)\d{12}(?![\w.-])",
    "EC2 instance identifier": r"\bi-(?!0123456789abcdef)[0-9a-f]{17}\b",
}

# Other repositories compare their copy of these files byte for byte: a changed comment here turns them red.
COPIED_ELSEWHERE = (":!src/krepis/dlp_config/gitleaks-custom.toml",)
# router.py joins with the next change, which rewords its second half.
PRIVATE_ISSUE = {"private issue number": r"(?:\bI|\b(?:ops|aec|config)#)\d{3,5}\b"}


def scan(pathspec: tuple[str, ...], patterns: dict[str, str]) -> set[tuple[str, int, str]]:
    listed = subprocess.check_output(["git", "ls-files", "-z", "--", *pathspec]).decode().split("\0")
    return {
        (name, number, kind)
        for name in listed if name
        for number, line in enumerate(Path(name).read_text(encoding="utf-8", errors="replace").splitlines(), start=1)
        for kind, expression in patterns.items() if re.search(expression, line)
    }


def main() -> int:
    findings = scan((".", ":!*.lock"), REAL_IDS) | scan(
        ("src", "tests", "pyproject.toml", "README.md", *COPIED_ELSEWHERE,
         ":!src/krepis/router.py"), PRIVATE_ISSUE) | scan((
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
