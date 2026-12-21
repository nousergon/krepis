"""Compare an installed krepis price card with the latest public release."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import cast

import yaml

ISSUE_TITLE = "krepis price card drift: installed card differs from latest release"
Card = dict[str, object]
Key = tuple[str, str]


def load_cards(text: str) -> dict[Key, Card]:
    data: object = yaml.safe_load(text)
    raw = (
        cast("dict[str, object]", data).get("cards") if isinstance(data, dict) else None
    )
    out: dict[Key, Card] = {}
    for c in cast("list[object]", raw) if isinstance(raw, list) else []:
        if isinstance(c, dict) and "model_name" in c:
            card = cast("Card", c)
            out[(str(card["model_name"]), str(card.get("effective_from", "")))] = card
    return out


def diff_cards(installed: dict[Key, Card], latest: dict[Key, Card]) -> list[str]:
    lines: list[str] = []
    for key in sorted(set(installed) | set(latest)):
        label = f"{key[0]} (from {key[1]})"
        if key not in installed:
            lines.append(f"MISSING {label}: in latest release, not installed")
        elif key not in latest:
            lines.append(f"EXTRA {label}: installed, not in latest release")
        else:
            a, b = installed[key], latest[key]
            for field in sorted(set(a) | set(b)):
                if a.get(field) != b.get(field):
                    lines.append(
                        f"CHANGED {label} {field}: installed {a.get(field)} vs latest {b.get(field)}"
                    )
    return lines


def _fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "price-card-drift"})  # noqa: S310
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
        return resp.read().decode("utf-8")


def read_installed() -> tuple[str, str]:
    import importlib.metadata as md
    import importlib.resources as res

    text = (
        res.files("krepis").joinpath("model_pricing.yaml").read_text(encoding="utf-8")
    )
    return text, md.version("krepis")


def read_latest() -> tuple[str, str]:
    release = cast(
        "dict[str, dict[str, str]]",
        json.loads(_fetch("https://pypi.org/pypi/krepis/json")),
    )
    version = release["info"]["version"]
    url = f"https://raw.githubusercontent.com/nousergon/krepis/v{version}/src/krepis/model_pricing.yaml"
    return _fetch(url), version


def file_issue(client: str, repo: str, body: str) -> None:
    """Create the one issue; skip if an open one with this title exists."""
    gh = shutil.which(client)
    if gh is None:
        raise SystemExit(
            f"issue client {client!r} is unavailable; cannot file the drift issue"
        )
    found = subprocess.run(  # noqa: S603
        [
            gh,
            "issue",
            "list",
            "--repo",
            repo,
            "--state",
            "open",
            "--search",
            f'"{ISSUE_TITLE}" in:title',
            "--json",
            "number",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    if json.loads(found.stdout or "[]"):
        print("open drift issue already exists; not filing another")
        return
    subprocess.run(
        [gh, "issue", "create", "--repo", repo, "--title", ISSUE_TITLE, "--body", body],  # noqa: S603
        check=True,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument(
        "--installed", default=None, help="path to installed model_pricing.yaml"
    )
    ap.add_argument(
        "--latest", default=None, help="path to latest-release model_pricing.yaml"
    )
    ap.add_argument(
        "--file-issue", action="store_true", help="file one issue on drift (via gh)"
    )
    ap.add_argument("--issue-repo", help="owner/repo for drift issues")
    ap.add_argument("--issue-client", help="caller-provided GitHub CLI executable")
    args = ap.parse_args(argv)
    if args.file_issue and not (args.issue_repo and args.issue_client):
        ap.error("--file-issue requires --issue-repo and --issue-client")
    try:
        inst_text, inst_v = (
            (Path(cast(str, args.installed)).read_text(encoding="utf-8"), "file")
            if args.installed
            else read_installed()
        )
        lat_text, lat_v = (
            (Path(cast(str, args.latest)).read_text(encoding="utf-8"), "file")
            if args.latest
            else read_latest()
        )
    except Exception as exc:  # noqa: BLE001 - any unreadable input is exit 2, never a false "no drift"
        print(f"price-card drift: inputs unreadable ({exc})", file=sys.stderr)
        return 2
    lines = diff_cards(load_cards(inst_text), load_cards(lat_text))
    if not lines:
        print(f"price-card drift: none (installed {inst_v}, latest {lat_v})")
        return 0
    body = f"Installed krepis {inst_v} vs latest release {lat_v}:\n\n" + "\n".join(
        f"- {x}" for x in lines
    )
    print(body)
    if args.file_issue:
        file_issue(cast(str, args.issue_client), cast(str, args.issue_repo), body)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
