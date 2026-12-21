"""Compare an installed krepis price card with the latest public release."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import cast

from pydantic import BaseModel, TypeAdapter

from krepis._registry_check_inputs import InputError, Name, load_input, model_document, read_input, read_source
from krepis.cost import PriceTableLoadError, validate_price_table

ISSUE_TITLE = "krepis price card drift: installed card differs from latest release"
Card = dict[str, object]
Key = tuple[str, str]


def _validate_cards(document: object) -> dict[Key, Card]:
    try:
        table = validate_price_table(document)
    except PriceTableLoadError as exc:
        raise ValueError(str(exc)) from exc
    # Keep the source scalar spelling for predecessor-compatible diagnostics.
    rows = cast("list[Card]", model_document(document)["cards"])
    return {
        (card.model_name, str(card.effective_from)): row
        for card, row in zip(table.cards, rows)
    }


def load_cards(text: str, *, source: str = "model_pricing.yaml") -> dict[Key, Card]:
    return read_input(source, lambda: text, _validate_cards)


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


class _ReleaseInfo(BaseModel):
    version: Name


class _PyPIRelease(BaseModel):
    info: _ReleaseInfo


def read_latest() -> tuple[str, str]:
    pypi = "https://pypi.org/pypi/krepis/json"
    release = read_input(pypi, lambda: _fetch(pypi), _PyPIRelease.model_validate, format="json")
    version = release.info.version
    url = f"https://raw.githubusercontent.com/nousergon/krepis/v{version}/src/krepis/model_pricing.yaml"
    return read_source(url, lambda: _fetch(url)), version


def file_issue(client: str, repo: str, body: str) -> None:
    """Create the one issue; skip if an open one with this title exists."""
    gh = shutil.which(client)
    if gh is None:
        raise InputError(client, "issue client is unavailable; cannot file the drift issue")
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
    issues = read_input(
        "issue list", lambda: found.stdout, TypeAdapter(list[dict[str, object]]).validate_python,
        format="json",
    )
    if issues:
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
        if args.installed:
            inst_cards = load_input(Path(cast(str, args.installed)), _validate_cards)
            inst_v = "file"
        else:
            inst_text, inst_v = read_source("installed model_pricing.yaml", read_installed)
            inst_cards = load_cards(inst_text, source="installed model_pricing.yaml")
        if args.latest:
            lat_cards = load_input(Path(cast(str, args.latest)), _validate_cards)
            lat_v = "file"
        else:
            lat_text, lat_v = read_latest()
            lat_cards = load_cards(lat_text, source=f"release {lat_v} model_pricing.yaml")
    except InputError as exc:
        return exc.report()
    lines = diff_cards(inst_cards, lat_cards)
    if not lines:
        print(f"price-card drift: none (installed {inst_v}, latest {lat_v})")
        return 0
    body = f"Installed krepis {inst_v} vs latest release {lat_v}:\n\n" + "\n".join(
        f"- {x}" for x in lines
    )
    print(body)
    if args.file_issue:
        try:
            file_issue(cast(str, args.issue_client), cast(str, args.issue_repo), body)
        except InputError as exc:
            return exc.report()
        except (OSError, subprocess.SubprocessError) as exc:
            return InputError("issue client", exc).report()
    return 1


if __name__ == "__main__":
    sys.exit(main())
