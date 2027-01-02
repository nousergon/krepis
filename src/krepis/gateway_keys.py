"""Brings the model gateway's keys and subscription standings from AWS into files in memory. A timer runs it; agentgateway reads a file again when it changes.

Each key that fails keeps its old file and stops no other one, and the run ends with 1. For Claude no key is stored: Anthropic trades
AWS's signed proof of this host's role for a token (OAuth's grant for signed tokens, RFC 7523).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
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
from krepis.safe_errors import failure
from krepis.strict_config import yaml_document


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


def main(path: str) -> int:
    failed = 0
    try:
        document = yaml_document(Path(path).read_text())
        try:
            settings = Settings.model_validate(document)
        except ValidationError as error:
            # A bad plan setting must not stop the keys either.
            if not isinstance(document, dict) or "plans" not in document:
                raise
            settings = Settings.model_validate(cast("dict[str, object]", document) | {"plans": {}})
            failed = told("plans", error)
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
    sys.exit(main(sys.argv[1]))
