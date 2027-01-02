"""Brings the model gateway's keys and subscription standings from AWS into files in memory. A timer runs it; agentgateway reads a file again when it changes.

Each key that fails keeps its old file and stops no other one, and the run ends with 1. For Claude no key is stored: Anthropic trades
AWS's signed proof of this host's role for a token (OAuth's grant for signed tokens, RFC 7523).

With `--check FOLDER` the same settings file tells a deploy whether what the timer brings there is current.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import Annotated, cast

import requests
from pydantic import Field, StringConstraints, ValidationError

from krepis import gateway_plans
from krepis.agent_slot.secret_files import ssm_secret
from krepis.agent_slot.settings import StrictModel
from krepis.edge_keys import key_of
from krepis.host_identity import proof
from krepis.plan_meter import NEW_WEEK
from krepis.safe_arguments import ArgumentParser
from krepis.safe_errors import failure
from krepis.strict_config import json_document, yaml_document


class SignIn(StrictModel):
    address: Annotated[str, StringConstraints(pattern=r"^https://[a-z0-9.-]+/[a-z0-9/]+$")] = Field(description="Where the proof is traded.")
    audience: str
    ids: dict[str, str] = Field(description="What Anthropic's console shows for the rule that trusts this host's role. No secrets.")


class Settings(StrictModel):
    region: str
    keys: dict[Annotated[str, StringConstraints(pattern=r"^[a-z]+$")], str | SignIn] = Field(
        description="File name to the SSM parameter that it gets, or to the sign-in whose token it gets.")
    callers: dict[Annotated[str, StringConstraints(pattern=r"^[A-Z]+$")], str] = Field(
        description="Variable to the SSM parameter of a caller's token. The file `callers.env` gets the hash of its key.")
    plans: dict[str, gateway_plans.Plan] = Field(default_factory=dict)
    fresh_minutes: int = Field(default=8, gt=0, description="The age past which `--check` calls a file in the folder stale.")


def token(sign_in: SignIn) -> str:
    """Anthropic lets it live twice as long as the proof."""
    grant = {"grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer", "assertion": proof(sign_in.audience), **sign_in.ids}
    answer = requests.post(sign_in.address, json=grant, timeout=20, allow_redirects=False)
    answer.raise_for_status()
    return cast("dict[str, str]", answer.json())["access_token"]


def callers(settings: Settings) -> str:
    tokens = {name: ssm_secret(parameter, region=settings.region).strip() for name, parameter in settings.callers.items()}
    if not all(tokens.values()):
        raise ValueError("an empty token")
    # The key that the edge sends for it.
    return "".join(f"{name}=sha256:{hashlib.sha256(key_of(token).encode()).hexdigest()}\n" for name, token in tokens.items())


def bring(settings: Settings, folder: Path) -> int:
    def key(source: str | SignIn) -> str:
        return ssm_secret(source, region=settings.region) if isinstance(source, str) else token(source)

    files = {name: partial(key, source) for name, source in settings.keys.items()} | {"callers.env": partial(callers, settings)}
    failed = 0
    for name, read in files.items():
        try:
            if not (text := read().strip()):
                raise ValueError("an empty key")
            gateway_plans.replace(folder / name, text)
        except Exception as error:  # noqa: BLE001  # its words can hold a key
            failed = told(name, error)
    return failed


def told(name: str, error: Exception) -> int:
    print(json.dumps({"step": "gateway_key", "name": name, "outcome": "failed", "why": failure(error)}), flush=True)
    return 1


def read_settings(path: Path) -> tuple[Settings, Exception | None]:
    """The settings, and what is wrong with the plans: a bad plan setting must not stop the keys either."""
    document = yaml_document(path.read_text())
    try:
        return Settings.model_validate(document), None
    except ValidationError as error:
        if not isinstance(document, dict) or "plans" not in document:
            raise
        return Settings.model_validate(cast("dict[str, object]", document) | {"plans": {}}), error


def check(settings: Settings, folder: Path, now: datetime) -> list[str]:
    """What in the folder is missing or too old, by its name alone. It opens no file that holds a key."""
    problems = list[str]()
    oldest = (now - timedelta(minutes=settings.fresh_minutes)).timestamp()
    for name in (*settings.keys, "callers.env"):
        try:
            file = (folder / name).stat()
        except OSError as error:
            problems.append(f"{name}: {type(error).__name__}")
            continue
        if not stat.S_ISREG(file.st_mode):
            problems.append(f"{name}: not a file")
        elif not file.st_size:
            problems.append(f"{name}: empty")
        elif file.st_mtime < oldest:
            problems.append(f"{name}: older than {settings.fresh_minutes} minutes")
    try:
        plans = json_document((folder / "plans.json").read_text())
    except (OSError, ValueError) as error:
        return [*problems, f"plans.json: {type(error).__name__}"]
    if not isinstance(plans, dict):
        return [*problems, "plans.json: not an object"]
    for name in settings.plans:
        plan = cast("dict[str, object]", plans).get(name)
        until = cast("dict[str, object]", plan).get("until") if isinstance(plan, dict) else None
        if type(until) is not int:
            problems.append(f"plan {name}: no time until which it holds")
        elif until + NEW_WEEK.total_seconds() <= now.timestamp():
            problems.append(f"plan {name}: out of date")
    return problems


def told_check(path: Path, folder: Path) -> int:
    try:
        settings, bad_plans = read_settings(path)
        problems = check(settings, folder, datetime.now(timezone.utc))
        if bad_plans:
            problems.append(f"plans in the settings: {failure(bad_plans)}")
    except Exception as error:  # noqa: BLE001
        problems = [f"settings: {failure(error)}"]
    print(json.dumps({"step": "gateway_keys_check", "outcome": "failed" if problems else "ok", "problems": problems}), flush=True)
    return 1 if problems else 0


def main(*argv: str) -> int:
    parser = ArgumentParser(description=__doc__)
    _ = parser.add_argument("settings", type=Path)
    _ = parser.add_argument("--check", type=Path, metavar="FOLDER", help="only tell whether the files in it are current")
    args = parser.parse_args(argv)
    path, checked = cast(Path, args.settings), cast("Path | None", args.check)
    if checked is not None:
        return told_check(path, checked)
    try:
        settings, bad_plans = read_settings(path)
        failed = told("plans", bad_plans) if bad_plans else 0
        folder = Path(os.environ["RUNTIME_DIRECTORY"])
    except Exception as error:  # noqa: BLE001
        return told("settings", error)

    failed |= bring(settings, folder)
    try:
        with gateway_plans.locked(folder):
            try:
                text, errors = gateway_plans.report(settings.plans, settings.region, told)
                failed |= errors
            except Exception as error:  # noqa: BLE001 - withdraw the old report on a broken state file
                text, failed = "{}", told("plans", error)
            gateway_plans.replace(folder / "plans.json", text, public=True)
    except Exception as error:  # noqa: BLE001
        return told("plans", error)
    return failed


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
