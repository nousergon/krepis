"""Does a provider offer a newer version of a model than the one its keyword runs?

A caller names a model by its keyword. The registry's ``keywords`` section says which version that is, and which
versions it ran before. The daily model probe compares each keyword with OpenRouter's public model list, which needs no
key, covers every provider and is the one that says when a model came out. A newer version is a finding until the
registry runs it or names it under ``skip``. A model that is switched off is left out. Nothing here changes a version.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import NamedTuple, cast

from pydantic import BaseModel, ConfigDict, Field

from krepis.llm_config import PROVIDER_REGISTRY
from krepis.model_registry import Keyword, Registry

from ._common import Account, Unmeasured, cause

#: The short name of the finding, by which a reader of the check raises one alert.
NEWER = "newer_model_version"


class _Rates(BaseModel):
    """US dollars for one token."""

    model_config = ConfigDict(hide_input_in_errors=True)
    prompt: float = Field(ge=0)
    completion: float = Field(ge=0)


class Offer(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    id: str
    created: int
    pricing: _Rates

    @property
    def terms(self) -> str:
        came_out = datetime.fromtimestamp(self.created, timezone.utc)
        rates = " in and $".join(f"{rate * 1e6:.4g}" for rate in (self.pricing.prompt, self.pricing.completion))
        return f"{self.id} ({came_out:%Y-%m-%d}, ${rates} out per million tokens)"


class Newer(NamedTuple):
    offer: Offer
    running: Offer


def fetch_offers() -> list[Mapping[str, object]]:
    from krepis.http_retry import request_with_retry

    response = request_with_retry(f"{PROVIDER_REGISTRY['openrouter'].base_url}/models", timeout=30, label="public model list")
    if response.status_code != 200:
        raise Unmeasured(f"the public model list answered HTTP {response.status_code}")
    return cast("list[Mapping[str, object]]", response.json()["data"])


def newer_version(keyword: Keyword, listed: list[Mapping[str, object]]) -> Newer | None:
    """The newest version on offer, if it came out after the running one and the registry does not know it."""
    offers = {offer.id: offer for offer in map(Offer.model_validate, (
        row for row in listed if re.fullmatch(keyword.offers, str(row.get("id")))))}
    running = offers.get(keyword.versions[0].offered_as)
    if running is None:
        raise Unmeasured("the public model list no longer has the version that runs")
    known = {entry.offered_as for entry in (*keyword.versions, *keyword.skip)}
    news = [offer for offer in offers.values() if offer.id not in known and offer.created > running.created]
    return Newer(max(news, key=lambda offer: offer.created), running) if news else None


def account_versions(account: Account, registry: Registry, fetch: Callable[[], list[Mapping[str, object]]]) -> None:
    keywords = {name: Keyword.model_validate(entry)
                for name, entry in cast("Mapping[str, object]", registry.doc.get("keywords") or {}).items()
                if name not in registry.switched_off}
    if not keywords:
        return
    listed: list[Mapping[str, object]] | str
    try:
        listed = fetch()
    except Exception as exc:  # noqa: BLE001 - unmeasured, with its cause on the check
        listed = cause(exc)
    for name, keyword in keywords.items():
        item = f"{name} (version)"
        account.owe(item)
        try:
            if isinstance(listed, str):
                raise Unmeasured(listed)
            newer = newer_version(keyword, listed)
        except Exception as exc:  # noqa: BLE001 - one keyword's fault does not hide the others
            account.unmeasured(item, cause(exc), cause="model_list")
            continue
        if newer is None:
            account.ok(item)
        else:
            account.find(item, f"runs {newer.running.terms}; new: {newer.offer.terms}. In the model list, make it the first "
                               + "line of the keyword's versions, or name it under skip with the reason", cause=NEWER)
