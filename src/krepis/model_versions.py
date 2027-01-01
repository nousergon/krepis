"""Compare the gateway's running models with OpenRouter's public list once a day.

The model_versions section names the gateway file and, under skip, the versions to
ignore by gateway model name. A finding lasts until the version runs or is skipped.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, NamedTuple, cast

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter

from krepis.agent_slot.settings import StrictModel
from krepis.check_record import report
from krepis.host_cli import section
from krepis.llm_config import PROVIDER_REGISTRY
from krepis.router_probes._common import CADENCE_MINUTES, Account, Unmeasured, cause
from krepis.safe_arguments import ArgumentParser
from krepis.safe_errors import start_logging
from krepis.strict_config import json_document, yaml_document

#: The short name of the finding, by which a reader of the check raises one alert.
NEWER = "newer_model_version"
Name = Annotated[str, StringConstraints(pattern=r"^[\w./:-]+$")]
# OpenRouter chooses the punctuation in its ids independently of gateway names.
PublicId = Annotated[str, StringConstraints(pattern=r"^[^\s\p{C}]+$")]


class Settings(StrictModel):
    gateway: Path
    skip: dict[Name, list[Name]] = Field(default_factory=dict)


class _Model(BaseModel):
    name: str
    params: dict[str, object] = Field(default_factory=dict)


def running_models(settings: Settings) -> dict[str, str]:
    document = cast("Mapping[str, object]", yaml_document(settings.gateway.read_text(encoding="utf-8")))
    llm = cast("Mapping[str, object]", document["llm"])
    rows = TypeAdapter(list[_Model]).validate_python(llm["models"])
    models: dict[str, str] = {}
    name = TypeAdapter(Name)
    for row in rows:
        if "model" not in row.params and row.name in ("claude-*", "*"):
            continue
        if row.name in models:
            raise Unmeasured("the gateway repeats a model name")
        models[name.validate_python(row.name)] = name.validate_python(row.params["model"])
    if not models or settings.skip.keys() - models.keys():
        raise Unmeasured("no gateway models or an unknown model under skip")
    return models


class _Rates(BaseModel):
    """US dollars for one token."""

    model_config = ConfigDict(hide_input_in_errors=True, allow_inf_nan=False)
    prompt: float = Field(ge=0)
    completion: float = Field(ge=0)


class Offer(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    id: PublicId
    created: int = Field(strict=True, gt=0)
    pricing: _Rates

    @property
    def terms(self) -> str:
        came_out = datetime.fromtimestamp(self.created, timezone.utc)
        rates = " in and $".join(f"{rate * 1e6:.4g}" for rate in (self.pricing.prompt, self.pricing.completion))
        return f"{self.id} ({came_out:%Y-%m-%d}, ${rates} out per million tokens)"


class Newer(NamedTuple):
    offer: Offer
    running: Offer


def fetch_offers() -> list[dict[str, object]]:
    from krepis.http_retry import request_with_retry

    response = request_with_retry(f"{PROVIDER_REGISTRY['openrouter'].base_url}/models", timeout=30, label="public model list")
    if response.status_code != 200:
        raise Unmeasured(f"the public model list answered HTTP {response.status_code}")
    document = cast("Mapping[str, object]", json_document(response.text))
    return TypeAdapter(list[dict[str, object]]).validate_python(document["data"])


def _matches(version: str, offered: str) -> bool:
    """A provider can omit the namespace and spell a dotted version with dashes."""
    public = offered if "/" in version else offered.rsplit("/", 1)[-1]
    return version in (public, re.sub(r"(?<=\d)\.(?=\d)", "-", public))


def _family(key: str) -> tuple[str, ...]:
    provider, _, model = key.rpartition("/")
    return provider, *re.split(r"\d+(?:\.\d+)*", model, maxsplit=1)


def newer_version(version: str, listed: dict[str, Mapping[str, object]], skip: list[str]) -> Newer | None:
    """Keep the provider, family and variant fixed and compare release dates."""
    matches = [key for key in listed if _matches(version, key)]
    if len(matches) != 1:
        raise Unmeasured("the public model list has no unique match for the running version")
    current, = matches
    family = _family(current)
    offers = {key: Offer.model_validate(row) for key, row in listed.items() if _family(key) == family}
    running = offers[current]
    news = [offer for offer in offers.values() if offer.created > running.created
            and not any(_matches(entry, offer.id) for entry in skip)]
    return Newer(max(news, key=lambda offer: offer.created), running) if news else None


def account_versions(account: Account, settings: Settings) -> None:
    models = running_models(settings)
    listed: dict[str, Mapping[str, object]] | str
    try:
        rows = fetch_offers()
        name_type = TypeAdapter(PublicId)
        listed = {name_type.validate_python(row["id"]): row for row in rows}
        if len(listed) != len(rows):
            raise Unmeasured("the public model list repeats a version")
    except Exception as exc:  # noqa: BLE001 - unmeasured, with its cause on the check
        listed = cause(exc)
    for name, version in models.items():
        account.owe(name)
        try:
            if isinstance(listed, str):
                raise Unmeasured(listed)
            newer = newer_version(version, listed, settings.skip.get(name, []))
            if newer is None:
                account.ok(name)
            else:
                account.find(name, f"runs {newer.running.terms}; new: {newer.offer.terms}", cause=NEWER)
        except Exception as exc:  # noqa: BLE001 - one model's fault does not hide the others
            account.unmeasured(name, cause(exc), cause="model_list")


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    _ = parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    logger = logging.getLogger("krepis.model_versions")
    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    account = Account(logger, run_id)
    try:
        settings = Settings.model_validate(section(cast(Path, args.config), "model_versions"))
        account_versions(account, settings)
    except Exception as exc:  # noqa: BLE001 - report unreadable settings on the check
        account = Account.refused(logger, run_id, exc)
    error = account.summary if account.status == "error" else None
    published = report("model_versions", "Model versions", error, account.summary, CADENCE_MINUTES, findings=account.findings())
    logger.info("%s: %s", run_id, account.summary)
    return account.code if published else 2


if __name__ == "__main__":
    start_logging("krepis.model_versions")
    raise SystemExit(main())
