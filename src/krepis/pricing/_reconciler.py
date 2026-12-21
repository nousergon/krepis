"""
Generic upstream-price reconciler — fetch, normalise, compare.

**Why this exists.** Prices and context limits are *provider facts*, not our
facts. Hand-maintaining them guarantees drift. The two surfaces that consume
these facts — the alpha-engine-config registry and ``krepis.model_pricing.yaml``
— should derive from the same upstream-normalisation-and-comparison core so a
bugfix to the normaliser reaches both consumers at once.

This module implements the **fetch** (HTTP from litellm / OpenRouter),
**normalise** (per-token → per-1M, field-name canonicalisation), and **compare**
(field-by-field with tolerance bands) layers.  It knows nothing about the
registry schema (``pricing_overrides``, ``model_groups``, line-level YAML
editing) or about ``krepis.cost``'s ``PriceTable`` / ``PriceCard`` types —
those are the schema layers each consumer owns.

**Sources:**

- ``litellm`` price database — ``model_prices_and_context_window.json`` from the
  LiteLLM project. Authoritative for ``direct`` and ``egress_proxy`` routes.
- OpenRouter ``/api/v1/models`` — authoritative for ``openrouter`` routes.

**Canonical field names** (the dict keys ``normalize_litellm`` and
``normalize_openrouter`` produce):

    =====================  ====================================================
    Key                    Meaning
    =====================  ====================================================
    input_per_1m           USD per 1,000,000 input tokens
    output_per_1m          USD per 1,000,000 output tokens
    cache_read_per_1m      USD per 1,000,000 cached-read tokens
    max_context_tokens     Maximum input context length
    max_output_tokens      Maximum output (completion) token count
    =====================  ====================================================

Each consumer maps these to its own schema (registry: ``cost_per_1m_input``,
``cost_per_1m_output``, …; ``krepis.cost.PriceCard``: ``input_per_1m``,
``output_per_1m``, …).

**Tolerance bands:**

- LIMITS compare exactly (integers from upstream).
- PRICES get a 2% band because some upstreams are denomintated in non-USD
  currencies and OpenRouter converts at a periodically-refreshed FX rate.
  Without the band, a 0.35% FX swing on ``glm-5.2`` makes CI permanently
  flappy.  The band sits far above FX noise and far below every real error
  class (past errors: 4×, 10×, 40×).
"""

from __future__ import annotations

import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Optional, SupportsFloat, SupportsIndex, Union, cast

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from krepis._registry_check_inputs import InputError, Name, load_input, read_input
from krepis.model_registry import LITELLM_CACHE_READ_PRICE_FIELDS, LITELLM_PRICE_FIELDS

Document = Mapping[str, object]
Catalogue = Mapping[str, Document]
_FloatInput = Union[str, SupportsFloat, SupportsIndex]

_LITELLM_URL = (
    "https://raw.githubusercontent.com/BerriAI/litellm/main/"
    "model_prices_and_context_window.json"
)
_OPENROUTER_URL = "https://openrouter.ai/api/v1/models"
_HTTP_TIMEOUT = 30

# Tolerance for comparison, by field class.
_REL_TOL = 1e-9                # exact comparison (limits)
_PRICE_REL_TOL = 0.02          # 2% band (FX-denominated upstream prices)

# Canonical price-field names (what the normalisers produce).
_PRICE_FIELDS = (
    "input_per_1m",
    "output_per_1m",
    "cache_read_per_1m",
)
_LIMIT_FIELDS = (
    "max_context_tokens",
    "max_output_tokens",
)
_RECONCILED_FIELDS = _PRICE_FIELDS + _LIMIT_FIELDS

# Provider → litellm key prefixes to try, in order.
LITELLM_PREFIXES = {
    "deepseek": ("deepseek/", ""),
    "xai": ("xai/", ""),
    "moonshot": ("moonshot/", ""),
    "zhipu": ("zhipu/", ""),
    "anthropic": ("anthropic/", ""),
    "gemini": ("gemini/", ""),
}


# ── Errors ──────────────────────────────────────────────────────────────────


class ReconcileError(RuntimeError):
    """Fatal problem loading a source."""


class UnknownOpenRouterModel(ReconcileError):
    """A model slug is absent from OpenRouter's catalogue."""


# ── upstream loaders ────────────────────────────────────────────────────────


_LITELLM_PRICE_KEYS = (
    *(upstream for _, _, upstream in LITELLM_PRICE_FIELDS),
    "input_cost_per_token_cache_hit",
)
_LITELLM_PRICES = TypeAdapter(
    dict[str, Annotated[Optional[float], Field(strict=True, allow_inf_nan=False)]]
)


class _LiteLLMCard(BaseModel):
    """The non-price fields of a LiteLLM card; prices follow ``LITELLM_PRICE_FIELDS``."""

    model_config = ConfigDict(extra="allow", strict=True)

    max_input_tokens: Optional[int] = None
    max_output_tokens: Optional[int] = None
    supports_prompt_caching: Optional[bool] = None
    supports_function_calling: Optional[bool] = None
    supports_response_schema: Optional[bool] = None

    @model_validator(mode="before")
    @classmethod
    def validate_prices(cls, card: object) -> object:
        if not isinstance(card, dict):
            return card
        prices = cast(Document, card)
        _LITELLM_PRICES.validate_python(
            {key: prices[key] for key in _LITELLM_PRICE_KEYS if key in prices}
        )
        return prices


class _OpenRouterPricing(BaseModel):
    model_config = ConfigDict(extra="allow", allow_inf_nan=False)

    prompt: Optional[float] = None
    completion: Optional[float] = None
    input_cache_read: Optional[float] = None


class _OpenRouterProvider(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    max_completion_tokens: Optional[int] = None


class _OpenRouterModel(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    id: Name
    pricing: Optional[_OpenRouterPricing] = None
    top_provider: Optional[_OpenRouterProvider] = None
    context_length: Optional[int] = None


class _OpenRouterListing(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    id: Name


class _OpenRouterCatalogue(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    data: Annotated[list[_OpenRouterListing], Field(min_length=1)]


# A catalogue is validated as a whole for shape; each card is validated when a
# registry row looks it up, so an unused malformed card (LiteLLM ships a
# ``sample_spec`` documentation entry) never blocks the check.
_LITELLM_CATALOGUE = TypeAdapter(
    Annotated[dict[Name, dict[str, object]], Field(min_length=1)]
)


def _card(catalogue: str, key: str, card: Document, schema: type[BaseModel]) -> Document:
    """Validate the one upstream card a registry row resolves to."""
    try:
        return schema.model_validate(card).model_dump(exclude_unset=True)
    except ValidationError as exc:
        raise InputError(f"{catalogue} card {key!r}", exc) from exc


def _fetch_text(url: str) -> str:
    if not url.startswith("https://"):
        raise ValueError("only HTTPS sources are permitted")
    with urllib.request.urlopen(url, timeout=_HTTP_TIMEOUT) as response:  # noqa: S310
        if response.status != 200:
            raise OSError(f"HTTP {response.status}")
        return response.read().decode("utf-8")


def load_litellm_prices(offline: Optional[str] = None) -> Catalogue:
    """Return the validated LiteLLM price database keyed by model name."""
    if offline:
        return load_input(Path(offline), _LITELLM_CATALOGUE.validate_python, format="json")
    return read_input(
        _LITELLM_URL, lambda: _fetch_text(_LITELLM_URL),
        _LITELLM_CATALOGUE.validate_python, format="json",
    )


def load_openrouter_models(offline: Optional[str] = None) -> Catalogue:
    """Return the validated OpenRouter model catalogue keyed by slug."""
    if offline:
        catalogue = load_input(Path(offline), _OpenRouterCatalogue.model_validate, format="json")
    else:
        catalogue = read_input(
            _OPENROUTER_URL, lambda: _fetch_text(_OPENROUTER_URL),
            _OpenRouterCatalogue.model_validate, format="json",
        )
    return {
        model.id: cast(Document, model.model_dump(exclude_unset=True))
        for model in catalogue.data
    }


# ── normalisation helpers ───────────────────────────────────────────────────


def per_1m(per_token: object) -> Optional[float]:
    """Convert an upstream per-token price to per-1M-tokens."""
    if per_token in (None, ""):
        return None
    try:
        return round(float(cast(_FloatInput, per_token)) * 1_000_000, 10)
    except (TypeError, ValueError):
        return None


def normalise_litellm(card: Document) -> dict[str, object]:
    """Normalise a litellm price card into canonical field names."""
    prices = {
        canonical: per_1m(card.get(upstream))
        for _, canonical, upstream in LITELLM_PRICE_FIELDS
    }
    _, cache_canonical, cache_upstream = LITELLM_CACHE_READ_PRICE_FIELDS
    if card.get(cache_upstream) is None:
        prices[cache_canonical] = per_1m(card.get("input_cost_per_token_cache_hit"))
    return {
        **prices,
        "max_context_tokens": card.get("max_input_tokens"),
        "max_output_tokens": card.get("max_output_tokens"),
    }


def normalise_openrouter(model: Document) -> dict[str, object]:
    """Normalise an OpenRouter catalogue entry into canonical field names."""
    pricing = cast(Document, model.get("pricing") or {})
    top = cast(Document, model.get("top_provider") or {})
    return {
        "input_per_1m": per_1m(pricing.get("prompt")),
        "output_per_1m": per_1m(pricing.get("completion")),
        "cache_read_per_1m": per_1m(pricing.get("input_cache_read")),
        "max_context_tokens": model.get("context_length"),
        "max_output_tokens": top.get("max_completion_tokens"),
    }


# ── comparison ──────────────────────────────────────────────────────────────


def values_agree(
    ours: object, theirs: object, *, price_field: bool = False,
    price_relative_tolerance: float = _PRICE_REL_TOL,
) -> bool:
    """True when *ours* matches *theirs* within the tolerance for the field type.

    Prices get a band (FX-denominated upstreams drift); limits are exact.
    """
    if ours is None or theirs is None:
        return ours is None and theirs is None
    try:
        a, b = float(cast(_FloatInput, ours)), float(cast(_FloatInput, theirs))
    except (TypeError, ValueError):
        return ours == theirs
    if a == b:
        return True
    tol = price_relative_tolerance if price_field else _REL_TOL
    scale = max(abs(a), abs(b))
    return abs(a - b) <= tol * scale


def upstream_for(
    provider: str,
    model: str,
    route: str,
    litellm_db: Catalogue,
    openrouter_db: Catalogue,
) -> tuple[Optional[str], Optional[str], Optional[dict[str, object]]]:
    """Resolve ``(provider, model, route)`` against the route-appropriate source.

    Returns ``(source_name, matched_key, canonical_fields)``; all three are
    ``None`` when the model appears in no upstream source (legitimately possible
    — those stay hand-maintained).

    Raises :exc:`UnknownOpenRouterModel` when an ``openrouter``-route model is
    absent from OpenRouter's catalogue — not merely unpriced, but dead.
    """
    if route == "openrouter":
        hit = openrouter_db.get(model)
        if hit is not None:
            return "openrouter", model, normalise_openrouter(
                _card("OpenRouter", model, hit, _OpenRouterModel)
            )
        raise UnknownOpenRouterModel(
            f"model {model!r} is not in OpenRouter's catalogue — "
            "this entry can never be served. Check the slug against "
            "https://openrouter.ai/api/v1/models."
        )

    # direct / egress_proxy → what the provider charges us directly.
    for prefix in LITELLM_PREFIXES.get(provider, ("",)):
        key = f"{prefix}{model}"
        card = litellm_db.get(key)
        if card is not None:
            return "litellm", key, normalise_litellm(
                _card("LiteLLM", key, card, _LiteLLMCard)
            )
    return None, None, None


# ── pricing-file comparison (for krepis CI) ─────────────────────────────────


def check_card_against_upstream(
    model_name: str,
    *,
    provider: str,
    route: str,
    upstream_model: str,
    card_fields: Document,
    litellm_db: Catalogue,
    openrouter_db: Catalogue,
) -> list[dict[str, object]]:
    """Compare one rate card's prices against upstream.

    *card_fields* is a dict of price/limit values using canonical field names
    (``input_per_1m``, ``output_per_1m``, …). Returns a list of drift dicts
    (one per disagreeing field), or an empty list when the card agrees with
    upstream.

    Each drift dict has ``model_name``, ``field``, ``ours``, ``theirs``,
    ``source``, and ``key``.

    The card is matched against upstream using ``(provider, upstream_model,
    route)`` — *provider* and *route* are how the card is catalogued in the
    registry; for krepis-packaged cards (no registry entry), the caller
    supplies the metadata it would have carried in the registry.
    """
    try:
        source, key, upstream = upstream_for(
            provider, upstream_model, route, litellm_db, openrouter_db,
        )
    except UnknownOpenRouterModel:
        return [{
            "model_name": model_name,
            "field": "_upstream",
            "ours": "model_pricing.yaml entry",
            "theirs": "NOT IN OPENROUTER CATALOGUE",
            "source": "openrouter",
            "key": upstream_model,
        }]
    if upstream is None:
        return []  # hand-maintained, no upstream to compare against

    drifts: list[dict[str, object]] = []
    for field in _PRICE_FIELDS + _LIMIT_FIELDS:
        ours = card_fields.get(field)
        theirs = upstream.get(field)
        if values_agree(ours, theirs, price_field=field in _PRICE_FIELDS):
            continue
        if theirs is None:
            continue  # upstream doesn't publish this field
        drifts.append({
            "model_name": model_name,
            "field": field,
            "ours": ours,
            "theirs": theirs,
            "source": source,
            "key": key,
        })
    return drifts
