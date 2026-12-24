"""Price LLM calls: token counts × rate card → USD.

Tokens are the record and dollars are derived. A captured call stores its token
counts, and its cost can be recomputed from any rate card at any time, so
``ModelMetadata.cost_usd`` is a convenience that :func:`recompute_cost` may
overwrite.

Every card has an ``effective_from`` date, and a lookup takes the latest card on
or before the date of the call. A model or tool without an active card raises
:exc:`PriceCardLookupError`; the price functions never return a silent zero.

Start with :func:`record_llm_call`, which turns any supported response into a
priced record. :func:`load_default_pricing` and :func:`load_default_tool_fees`
load the tables shipped with this package; :func:`load_pricing` and
:func:`load_tool_fees` read your own YAML.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date, datetime, timezone
from importlib import resources
from pathlib import Path
from typing import Protocol, TypeGuard

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from krepis.llm_trace import usage_unreported
from krepis.model_metadata import ModelMetadata

# The API returns the dated snapshot (``claude-haiku-4-5-20251001``) even when the
# caller asked for the alias. Cards are keyed on the alias.
_DATED_SNAPSHOT_SUFFIX_RE = re.compile(r"-\d{8}$")

# OpenRouter slugs can carry a routing variant (``:floor``, ``:online``, ``:free``).
# It changes the routing and not the model, so cards are keyed on the bare slug.
_VARIANT_SUFFIX_RE = re.compile(r":[A-Za-z0-9_-]+$")


def _strip_dated_snapshot_suffix(model_name: str) -> str:
    return _DATED_SNAPSHOT_SUFFIX_RE.sub("", model_name)


def _strip_variant_suffix(model_name: str) -> str:
    return _VARIANT_SUFFIX_RE.sub("", model_name)


def _is_dict(value: object) -> TypeGuard[dict[object, object]]:
    """Narrow an untyped dictionary (raw YAML, a provider's JSON block)."""
    return isinstance(value, dict)


def _is_list(value: object) -> TypeGuard[list[object]]:
    """Narrow an untyped list (raw YAML, a provider's JSON array)."""
    return isinstance(value, list)


def _to_int(value: object) -> int:
    """Convert a provider- or YAML-supplied count, exactly as ``int`` does.

    ``int`` is the conversion these parsers have always applied, and it is also
    the validator: it accepts ``__index__``/``__trunc__`` inputs and raises
    ``TypeError``/``ValueError`` on everything else. Restating that in the
    annotation would change which values are accepted, so the value stays
    ``object``.
    """
    return int(value)  # pyright: ignore[reportArgumentType] -- int is the conversion and the validator; it accepts __index__/__trunc__ and raises on everything else


def _to_float(value: object) -> float:
    """Convert a provider-supplied amount, exactly as ``float`` does."""
    return float(value)  # pyright: ignore[reportArgumentType] -- float is the conversion and the validator; it accepts str/__float__ and raises on everything else


# ── Price card ────────────────────────────────────────────────────────────


class PriceCard(BaseModel):
    """The rates of one model from one date, in USD per 1,000,000 tokens.

    ``cache_create_per_1m`` is the rate for cache writes with the default 5-minute
    TTL. The rates are stored and not derived from the input rate, because the
    multipliers differ between providers.

    A card applies from ``effective_from`` until the day before the model's next
    card.
    """

    model_config = ConfigDict(extra="forbid")

    model_name: str
    effective_from: date
    input_per_1m: float = Field(ge=0.0)
    output_per_1m: float = Field(ge=0.0)
    cache_read_per_1m: float = Field(ge=0.0)
    cache_create_per_1m: float = Field(ge=0.0)
    # Rate for cache writes with the 1-hour TTL. ``None``: priced at the 5-minute rate.
    cache_create_1h_per_1m: float | None = Field(default=None, ge=0.0)


# ── Errors ────────────────────────────────────────────────────────────────


class PriceCardLookupError(LookupError):
    """No card or tool fee is active for a (name, date) query.

    A caller that wants a best-effort price can catch it.
    """


class PriceTableLoadError(RuntimeError):
    """A pricing table is malformed.

    A top-level key is missing, or the rows of one model or tool are not in
    ascending ``effective_from`` order or share a date.
    """


# ── Price table ───────────────────────────────────────────────────────────


class PriceTable(BaseModel):
    """Price cards with lookup by effective date.

    The cards of one model must be in ascending ``effective_from`` order without
    a duplicate date.
    """

    model_config = ConfigDict(extra="forbid")

    cards: list[PriceCard]

    @model_validator(mode="after")
    def _validate_card_ordering(self) -> "PriceTable":
        seen_dates: dict[str, list[date]] = {}
        for card in self.cards:
            seen_dates.setdefault(card.model_name, []).append(card.effective_from)
        for model_name, dates in seen_dates.items():
            if len(set(dates)) != len(dates):
                raise PriceTableLoadError(
                    f"PriceTable: duplicate effective_from date for model "
                    f"{model_name!r}: {dates}"
                )
            if dates != sorted(dates):
                raise PriceTableLoadError(
                    f"PriceTable: cards for model {model_name!r} are not "
                    f"sorted ascending by effective_from: {dates}"
                )
        return self

    def get(self, model_name: str, at: datetime | date) -> PriceCard:
        """Return the card of ``model_name`` that is active on the date of ``at``.

        A ``datetime`` is reduced to its date without a time-zone conversion. When
        the name has no card, the lookup retries without a trailing ``-YYYYMMDD``
        snapshot suffix and then without a trailing ``:variant`` suffix.

        Raises :exc:`PriceCardLookupError` if no form matches.
        """
        query_date = at.date() if isinstance(at, datetime) else at

        def _candidates_for(name: str) -> list[PriceCard]:
            return [
                c for c in self.cards
                if c.model_name == name and c.effective_from <= query_date
            ]

        candidates = _candidates_for(model_name)
        if not candidates:
            alias = _strip_dated_snapshot_suffix(model_name)
            if alias != model_name:
                candidates = _candidates_for(alias)
        if not candidates:
            bare = _strip_variant_suffix(model_name)
            if bare != model_name:
                candidates = _candidates_for(bare)
        if not candidates:
            raise PriceCardLookupError(
                f"No price card for model {model_name!r} active on {query_date}"
            )
        return max(candidates, key=lambda c: c.effective_from)


# ── Tool fee table ────────────────────────────────────────────────────────


class ToolFee(BaseModel):
    """The flat fee of one server-side tool from one date, per 1,000 requests.

    Such a fee does not depend on the model that called the tool.
    """

    model_config = ConfigDict(extra="forbid")

    tool_name: str
    effective_from: date
    per_1k_requests_usd: float = Field(ge=0.0)


class ToolFeeTable(BaseModel):
    """Tool fees with lookup by effective date; same rules as :class:`PriceTable`."""

    model_config = ConfigDict(extra="forbid")

    fees: list[ToolFee]

    @model_validator(mode="after")
    def _validate_fee_ordering(self) -> "ToolFeeTable":
        seen_dates: dict[str, list[date]] = {}
        for fee in self.fees:
            seen_dates.setdefault(fee.tool_name, []).append(fee.effective_from)
        for tool_name, dates in seen_dates.items():
            if len(set(dates)) != len(dates):
                raise PriceTableLoadError(
                    f"ToolFeeTable: duplicate effective_from date for tool "
                    f"{tool_name!r}: {dates}"
                )
            if dates != sorted(dates):
                raise PriceTableLoadError(
                    f"ToolFeeTable: fees for tool {tool_name!r} are not "
                    f"sorted ascending by effective_from: {dates}"
                )
        return self

    def get(self, tool_name: str, at: datetime | date) -> ToolFee:
        """Return the fee of ``tool_name`` that is active on the date of ``at``.

        Raises :exc:`PriceCardLookupError` if there is none.
        """
        query_date = at.date() if isinstance(at, datetime) else at
        candidates = [
            f for f in self.fees
            if f.tool_name == tool_name and f.effective_from <= query_date
        ]
        if not candidates:
            raise PriceCardLookupError(
                f"No tool fee for tool {tool_name!r} active on {query_date}"
            )
        return max(candidates, key=lambda f: f.effective_from)


# ── YAML loader ───────────────────────────────────────────────────────────


_DEFAULT_PRICING_RESOURCE = "model_pricing.yaml"


def load_default_pricing() -> PriceTable:
    """Load the price table shipped with this package.

    Use :func:`load_pricing` for a rate card that you maintain yourself.

    Raises :exc:`PriceTableLoadError` if the packaged file is malformed.
    """
    with resources.files("krepis").joinpath(
        _DEFAULT_PRICING_RESOURCE
    ).open() as fh:
        raw: object = yaml.safe_load(fh)

    if not _is_dict(raw) or "cards" not in raw:
        raise PriceTableLoadError(
            f"Packaged {_DEFAULT_PRICING_RESOURCE}: expected top-level "
            f"mapping with 'cards' key; got {type(raw).__name__}"
        )
    if not _is_list(raw["cards"]):
        raise PriceTableLoadError(
            f"Packaged {_DEFAULT_PRICING_RESOURCE}: 'cards' must be a "
            f"list; got {type(raw['cards']).__name__}"
        )

    cards = [PriceCard.model_validate(entry) for entry in raw["cards"]]
    return PriceTable(cards=cards)


def load_default_tool_fees() -> ToolFeeTable:
    """Load the tool-fee table shipped with this package.

    Raises :exc:`PriceTableLoadError` if the packaged file is malformed.
    """
    with resources.files("krepis").joinpath(
        _DEFAULT_PRICING_RESOURCE
    ).open() as fh:
        raw: object = yaml.safe_load(fh)

    if not _is_dict(raw) or "tool_fees" not in raw:
        raise PriceTableLoadError(
            f"Packaged {_DEFAULT_PRICING_RESOURCE}: expected top-level "
            f"mapping with 'tool_fees' key; got {type(raw).__name__}"
        )
    if not _is_list(raw["tool_fees"]):
        raise PriceTableLoadError(
            f"Packaged {_DEFAULT_PRICING_RESOURCE}: 'tool_fees' must be a "
            f"list; got {type(raw['tool_fees']).__name__}"
        )

    fees = [ToolFee.model_validate(entry) for entry in raw["tool_fees"]]
    return ToolFeeTable(fees=fees)


def load_tool_fees(path: Path | str) -> ToolFeeTable:
    """Load the ``tool_fees`` section of a pricing YAML.

    Expected shape::

        tool_fees:
          - tool_name: web_search
            effective_from: 2026-01-01
            per_1k_requests_usd: 10.00
          - tool_name: web_fetch
            effective_from: 2026-01-01
            per_1k_requests_usd: 0.00

    Raises :exc:`FileNotFoundError` if the file is missing and
    :exc:`PriceTableLoadError` if the section is missing or malformed.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"pricing YAML not found at {path}")

    with path.open() as fh:
        raw: object = yaml.safe_load(fh)

    if not _is_dict(raw) or "tool_fees" not in raw:
        raise PriceTableLoadError(
            f"{path}: expected top-level mapping with 'tool_fees' key; "
            f"got {type(raw).__name__}"
        )
    if not _is_list(raw["tool_fees"]):
        raise PriceTableLoadError(
            f"{path}: 'tool_fees' must be a list; got "
            f"{type(raw['tool_fees']).__name__}"
        )

    fees = [ToolFee.model_validate(entry) for entry in raw["tool_fees"]]
    return ToolFeeTable(fees=fees)


def load_pricing(path: Path | str) -> PriceTable:
    """Load the ``cards`` section of a pricing YAML.

    Expected shape::

        cards:
          - model_name: claude-haiku-4-5
            effective_from: 2026-01-01
            input_per_1m: 1.00
            output_per_1m: 5.00
            cache_read_per_1m: 0.10
            cache_create_per_1m: 1.25

    Raises :exc:`FileNotFoundError` if the file is missing,
    :exc:`PriceTableLoadError` if the section is missing or its cards are not in
    order, and ``pydantic.ValidationError`` if a card has a wrong or unknown field.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"model_pricing.yaml not found at {path}")

    with path.open() as fh:
        raw: object = yaml.safe_load(fh)

    if not _is_dict(raw) or "cards" not in raw:
        raise PriceTableLoadError(
            f"{path}: expected top-level mapping with 'cards' key; "
            f"got {type(raw).__name__}"
        )
    if not _is_list(raw["cards"]):
        raise PriceTableLoadError(
            f"{path}: 'cards' must be a list; got {type(raw['cards']).__name__}"
        )

    cards = [PriceCard.model_validate(entry) for entry in raw["cards"]]
    return PriceTable(cards=cards)


# ── Cost math ─────────────────────────────────────────────────────────────


_TOKENS_PER_PRICE_UNIT = 1_000_000


_REQUESTS_PER_FEE_UNIT = 1_000


def compute_cost(
    *,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int,
    cache_create_tokens: int,
    card: PriceCard,
    cache_create_1h_tokens: int = 0,
    tool_requests: dict[str, int] | None = None,
    tool_fees: dict[str, ToolFee] | None = None,
) -> float:
    """Return the USD cost of the given token and tool-request counts.

    ``cache_create_tokens`` holds only the 5-minute cache writes; the 1-hour
    ones go into ``cache_create_1h_tokens`` and fall back to the 5-minute rate
    when the card has no 1-hour rate.

    Raises :exc:`PriceCardLookupError` when a tool has a non-zero count and no
    entry in ``tool_fees``.
    """
    cache_create_1h_rate = (
        card.cache_create_1h_per_1m
        if card.cache_create_1h_per_1m is not None
        else card.cache_create_per_1m
    )
    cost = (
        input_tokens * card.input_per_1m
        + output_tokens * card.output_per_1m
        + cache_read_tokens * card.cache_read_per_1m
        + cache_create_tokens * card.cache_create_per_1m
        + cache_create_1h_tokens * cache_create_1h_rate
    ) / _TOKENS_PER_PRICE_UNIT

    if tool_requests:
        for tool_name, count in tool_requests.items():
            if count <= 0:
                continue
            if tool_fees is None or tool_name not in tool_fees:
                raise PriceCardLookupError(
                    f"{count} {tool_name} requests recorded but no matching "
                    f"ToolFee provided to compute_cost. Pass tool_fees={{...}}."
                )
            cost += (
                count * tool_fees[tool_name].per_1k_requests_usd
                / _REQUESTS_PER_FEE_UNIT
            )
    return cost


def _tool_request_counts(metadata: ModelMetadata) -> dict[str, int]:
    """Return the non-zero server-tool request counts, keyed by tool-fee name.

    A name carries its provider (``openrouter:web_search``) because providers
    charge different fees for the same tool. Anthropic's names have no prefix.
    """
    prefix = "" if metadata.provider == "anthropic" else f"{metadata.provider}:"
    return {
        name: count
        for name, count in (
            (f"{prefix}web_search", metadata.web_search_requests),
            (f"{prefix}web_fetch", metadata.web_fetch_requests),
        )
        if count > 0
    }


def recompute_cost(
    metadata: ModelMetadata,
    table: PriceTable,
    *,
    tool_fee_table: ToolFeeTable | None = None,
    at: datetime | date | None = None,
    overwrite: bool = True,
) -> float:
    """Return the USD cost of ``metadata`` and store it in ``metadata.cost_usd``.

    ``at`` selects the cards and defaults to now; pass the capture time to price
    an old call. ``overwrite=False`` leaves ``metadata`` unchanged.

    Raises :exc:`PriceCardLookupError` if the model has no active card, or if
    server-tool requests are recorded without a matching fee in
    ``tool_fee_table``.
    """
    when = at if at is not None else datetime.now(timezone.utc)
    card = table.get(metadata.model_name, when)

    tool_requests = _tool_request_counts(metadata)
    tool_fees: dict[str, ToolFee] | None = None
    if tool_requests:
        if tool_fee_table is None:
            raise PriceCardLookupError(
                f"ModelMetadata has non-zero server-tool requests "
                f"({tool_requests}) but no tool_fee_table was passed to "
                f"recompute_cost. Pass tool_fee_table=... or zero the "
                f"request counts."
            )
        tool_fees = {
            name: tool_fee_table.get(name, when) for name in tool_requests
        }

    cost = compute_cost(
        input_tokens=metadata.input_tokens,
        output_tokens=metadata.output_tokens,
        cache_read_tokens=metadata.cache_read_tokens,
        cache_create_tokens=metadata.cache_create_tokens,
        cache_create_1h_tokens=metadata.cache_create_1h_tokens,
        card=card,
        tool_requests=tool_requests or None,
        tool_fees=tool_fees,
    )
    if overwrite:
        metadata.cost_usd = cost
    return cost


# ── Anthropic SDK adapter ─────────────────────────────────────────────────


class _AnthropicServerToolUsageLike(Protocol):
    """Structural type for ``anthropic.types.ServerToolUsage``."""

    web_search_requests: int
    web_fetch_requests: int


class _AnthropicCacheCreationLike(Protocol):
    """Structural type for ``anthropic.types.CacheCreation``.

    ``Usage.cache_creation_input_tokens`` is the sum of these two.
    """

    ephemeral_5m_input_tokens: int
    ephemeral_1h_input_tokens: int


class _AnthropicUsageLike(Protocol):
    """Structural type for ``anthropic.types.Usage``."""

    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int | None
    cache_creation_input_tokens: int | None
    cache_creation: _AnthropicCacheCreationLike | None
    server_tool_use: _AnthropicServerToolUsageLike | None


class _AnthropicMessageLike(Protocol):
    """Structural type for an Anthropic SDK ``Message`` object."""

    model: str
    usage: _AnthropicUsageLike


def metadata_from_anthropic_message(
    msg: _AnthropicMessageLike,
    *,
    model_name: str | None = None,
) -> ModelMetadata:
    """Map an Anthropic ``Message.usage`` onto a :class:`ModelMetadata`.

    ``model_name`` replaces ``msg.model``, for a model that your price table
    lists under another name. ``cost_usd`` stays 0.0 until
    :func:`recompute_cost` fills it.

    Cache writes are split by TTL: the 1-hour part goes to
    ``cache_create_1h_tokens`` and the rest to ``cache_create_tokens``. Without
    the SDK's per-TTL breakdown, all of them count as 5-minute writes.
    """
    u = msg.usage
    stu = getattr(u, "server_tool_use", None)

    cache_create_total = getattr(u, "cache_creation_input_tokens", None) or 0
    cache_creation = getattr(u, "cache_creation", None)
    cache_create_1h = (
        getattr(cache_creation, "ephemeral_1h_input_tokens", 0) or 0
    ) if cache_creation is not None else 0
    # The total can be absent while the breakdown is present.
    cache_create_5m = max(cache_create_total - cache_create_1h, 0)

    return ModelMetadata(
        model_name=model_name if model_name is not None else msg.model,
        input_tokens=u.input_tokens,
        output_tokens=u.output_tokens,
        cache_read_tokens=getattr(u, "cache_read_input_tokens", None) or 0,
        cache_create_tokens=cache_create_5m,
        cache_create_1h_tokens=cache_create_1h,
        web_search_requests=(getattr(stu, "web_search_requests", 0) or 0)
            if stu is not None else 0,
        web_fetch_requests=(getattr(stu, "web_fetch_requests", 0) or 0)
            if stu is not None else 0,
    )


# ── Priced records ────────────────────────────────────────────────────────


def record_anthropic_call(
    msg: _AnthropicMessageLike,
    *,
    model_name: str | None = None,
    pricing: PriceTable | None = None,
    tool_fees: ToolFeeTable | None = None,
    at: datetime | date | None = None,
    extra_fields: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Return a flat, priced, JSON-ready record of one Anthropic ``Message``.

    Does no I/O; the caller writes the record. :func:`record_llm_call` does the
    same for every provider.

    ``pricing`` and ``tool_fees`` default to the packaged tables, and ``at`` (the
    date that selects the cards) to now. ``extra_fields`` are merged in last and
    win over the standard fields.

    Raises :exc:`PriceCardLookupError` if the model, or a server tool that was
    used, has no active price.
    """
    metadata = metadata_from_anthropic_message(msg, model_name=model_name)
    table = pricing if pricing is not None else load_default_pricing()
    fees = tool_fees if tool_fees is not None else load_default_tool_fees()
    recompute_cost(metadata, table, tool_fee_table=fees, at=at)

    record: dict[str, object] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "model": metadata.model_name,
        "input_tokens": metadata.input_tokens,
        "output_tokens": metadata.output_tokens,
        "cache_read_tokens": metadata.cache_read_tokens,
        "cache_create_tokens": metadata.cache_create_tokens,
        "cache_create_1h_tokens": metadata.cache_create_1h_tokens,
        "prompt_cache_miss_tokens": metadata.prompt_cache_miss_tokens,
        "reasoning_tokens": metadata.reasoning_tokens,
        "budget_escalations": metadata.budget_escalations,
        "attempts": metadata.attempts,
        "reasoning_tokens_max_attempt": metadata.reasoning_tokens_max_attempt,
        "addressed_registry_id": metadata.addressed_registry_id,
        "web_search_requests": metadata.web_search_requests,
        "web_fetch_requests": metadata.web_fetch_requests,
        "cost_usd": metadata.cost_usd,
    }
    if extra_fields:
        record.update(extra_fields)
    return _apply_contract_columns(record)


# ── OpenAI-compatible SDK adapter ─────────────────────────────────────────


class _OpenAIPromptTokensDetailsLike(Protocol):
    """Structural type for ``openai.types.PromptTokensDetails``."""

    cached_tokens: int | None


class _OpenAIUsageLike(Protocol):
    """Structural type for an OpenAI SDK ``CompletionUsage``.

    OpenRouter can add ``cost`` and ``web_search_requests``.
    """

    prompt_tokens: int
    completion_tokens: int
    prompt_tokens_details: _OpenAIPromptTokensDetailsLike | None


class _OpenAICompletionLike(Protocol):
    """Structural type for an OpenAI SDK ``ChatCompletion`` object."""

    model: str
    usage: _OpenAIUsageLike | None


def metadata_from_claude_code_result(
    result: Mapping[str, object],
    *,
    model_name: str,
    provider: str,
    trust_reported_cost: bool = False,
) -> ModelMetadata:
    """Map a ``claude -p --output-format json`` result onto a :class:`ModelMetadata`.

    ``model_name`` and ``provider`` are what the CLI was routed to. The CLI is a
    harness that can talk to any provider, and its result does not say which one
    served the run.

    ``modelUsage`` is summed when it is present, because one run can use several
    models and the top-level ``usage`` can then cover only the main one.

    The CLI computes ``total_cost_usd`` from Anthropic's list prices, so the
    figure is wrong for another provider's model and notional on a subscription.
    Set ``trust_reported_cost=True`` only for Anthropic on a pay-per-token key.
    """
    raw_usage = result.get("usage")
    usage: Mapping[object, object] = raw_usage if _is_dict(raw_usage) else {}

    per_model = result.get("modelUsage")
    if _is_dict(per_model) and per_model:
        totals: dict[object, int] = {}
        for entry in per_model.values():
            if not _is_dict(entry):
                continue
            for field in (
                "input_tokens",
                "output_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
            ):
                totals[field] = totals.get(field, 0) + _to_int(
                    entry.get(field) or 0
                )
        if totals:
            usage = totals

    reported_cost = result.get("total_cost_usd") if trust_reported_cost else None

    return ModelMetadata(
        model_name=model_name,
        provider=provider,
        input_tokens=_to_int(usage.get("input_tokens") or 0),
        output_tokens=_to_int(usage.get("output_tokens") or 0),
        cache_read_tokens=_to_int(usage.get("cache_read_input_tokens") or 0),
        cache_create_tokens=_to_int(usage.get("cache_creation_input_tokens") or 0),
        # prompt_cache_miss_tokens stays 0 ("not reported"): the CLI does not
        # give a miss count.
        provider_reported_cost_usd=(
            _to_float(reported_cost) if reported_cost is not None else None
        ),
    )


def metadata_from_openai_completion(
    resp: _OpenAICompletionLike,
    *,
    model_name: str | None = None,
    provider: str = "openai",
) -> ModelMetadata:
    """Map an OpenAI-compatible ``ChatCompletion.usage`` onto a :class:`ModelMetadata`.

    This wire format has no cache-write count. OpenRouter's ``usage.cost`` is the
    amount billed and becomes ``provider_reported_cost_usd``.
    """
    u = getattr(resp, "usage", None)
    details = getattr(u, "prompt_tokens_details", None) if u is not None else None
    # A proxied provider can deliver ``completion_tokens_details`` as a dict.
    completion_details: object = (
        getattr(u, "completion_tokens_details", None) if u is not None else None
    )
    reported_cost = getattr(u, "cost", None) if u is not None else None
    return ModelMetadata(
        model_name=model_name if model_name is not None else resp.model,
        provider=provider,
        input_tokens=_to_int(getattr(u, "prompt_tokens", 0) or 0) if u else 0,
        output_tokens=_to_int(getattr(u, "completion_tokens", 0) or 0)
        if u else 0,
        # A provider reports cache reads as ``prompt_tokens_details.cached_tokens``
        # or as ``prompt_cache_hit_tokens`` (DeepSeek), never both. Keep this in
        # step with ``krepis.llm._usage_from_openai``.
        cache_read_tokens=(
            (_to_int(getattr(details, "cached_tokens", 0) or 0)
             if details is not None else 0)
            + (_to_int(getattr(u, "prompt_cache_hit_tokens", 0) or 0)
               if u else 0)
        ),
        prompt_cache_miss_tokens=_to_int(
            getattr(u, "prompt_cache_miss_tokens", 0) or 0
        ) if u else 0,
        # A part of ``output_tokens``, never an addition to it: do not price it
        # separately.
        reasoning_tokens=(
            _to_int(completion_details.get("reasoning_tokens", 0) or 0)
            if _is_dict(completion_details)
            else _to_int(getattr(completion_details, "reasoning_tokens", 0) or 0)
            if completion_details is not None
            else 0
        ),
        web_search_requests=_to_int(getattr(u, "web_search_requests", 0) or 0)
        if u else 0,
        provider_reported_cost_usd=_to_float(reported_cost)
        if reported_cost is not None else None,
    )


# ── Records for any provider ──────────────────────────────────────────────


class _LLMUsageLike(Protocol):
    """Structural type for the usage block of :class:`krepis.llm.LLMResult`."""

    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_create_tokens: int
    cache_create_1h_tokens: int
    prompt_cache_miss_tokens: int
    web_search_requests: int
    web_fetch_requests: int
    provider_cost_usd: float | None


class _LLMResultLike(Protocol):
    """Structural type for a :class:`krepis.llm.LLMResult`, read by attribute."""

    model: str
    provider: str
    usage: _LLMUsageLike


def _metadata_from_llm_result(
    result: _LLMResultLike, *, model_name: str | None
) -> ModelMetadata:
    """Map a :class:`krepis.llm.LLMResult` onto a :class:`ModelMetadata`.

    Reads attributes only, so that this module does not import :mod:`krepis.llm`.
    """
    u = result.usage
    return ModelMetadata(
        model_name=model_name if model_name is not None else result.model,
        provider=result.provider,
        input_tokens=u.input_tokens,
        output_tokens=u.output_tokens,
        cache_read_tokens=u.cache_read_tokens,
        cache_create_tokens=u.cache_create_tokens,
        cache_create_1h_tokens=u.cache_create_1h_tokens,
        prompt_cache_miss_tokens=u.prompt_cache_miss_tokens,
        reasoning_tokens=getattr(u, "reasoning_tokens", 0) or 0,
        budget_escalations=getattr(u, "budget_escalations", 0) or 0,
        attempts=getattr(u, "attempts", 0) or 0,
        reasoning_tokens_max_attempt=getattr(u, "reasoning_tokens_max_attempt", 0)
        or 0,
        addressed_registry_id=getattr(result, "registry_id", None),
        web_search_requests=u.web_search_requests,
        web_fetch_requests=u.web_fetch_requests,
        provider_reported_cost_usd=u.provider_cost_usd,
    )


#: Schema version of every cost record. Bump it when a column is removed or
#: changes its meaning, not when one is added. A row without the column has the
#: same shape as version 1.
COST_RECORD_SCHEMA_VERSION = 1


def _apply_contract_columns(record: "dict[str, object]") -> "dict[str, object]":
    """Add ``schema_version``, ``model_name`` and ``agent_id`` in place.

    The last two are aliases of ``model`` and ``callsite_id``, which readers of
    older rows still use. ``run_id`` is not set here: only the sink
    (:mod:`krepis.cost_sink`) knows it.
    """
    record.setdefault("schema_version", COST_RECORD_SCHEMA_VERSION)
    if record.get("model") and "model_name" not in record:
        record["model_name"] = record["model"]
    if record.get("callsite_id") and "agent_id" not in record:
        record["agent_id"] = record["callsite_id"]
    return record


def record_llm_call(
    result_or_msg: object,
    *,
    provider: str | None = None,
    model_name: str | None = None,
    pricing: PriceTable | None = None,
    tool_fees: ToolFeeTable | None = None,
    at: datetime | date | None = None,
    extra_fields: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Return a flat, priced, JSON-ready record of one LLM response.

    Accepts a :class:`krepis.llm.LLMResult` (preferred), an OpenAI-compatible
    ``ChatCompletion`` or an Anthropic ``Message``. Pass ``provider="openrouter"``
    with an OpenRouter ``ChatCompletion``, so that tool fees use its rates.

    ``cost_source`` in the record says where ``cost_usd`` comes from:

    - ``provider_reported``: the amount that the provider billed.
    - ``price_card``: computed from the active price table.
    - ``unpriced``: no active card or tool fee; ``cost_usd`` is ``None``.
    - ``usage_unreported``: the response has no complete usage; ``cost_usd`` is
      ``None`` and the record carries ``usage_unknown: True``.

    A missing price does not raise here, so the token counts are never lost.
    """
    if hasattr(result_or_msg, "provider") and hasattr(result_or_msg, "usage") and (
        hasattr(getattr(result_or_msg, "usage"), "provider_cost_usd")
    ):
        # The three tests above are the contract that _metadata_from_llm_result
        # reads; ModelMetadata then validates every value it is given.
        metadata = _metadata_from_llm_result(result_or_msg, model_name=model_name)  # pyright: ignore[reportArgumentType] -- dynamic adapter dispatch: the three hasattr tests above establish the shape, and ModelMetadata validates the values
    elif hasattr(result_or_msg, "choices"):
        metadata = metadata_from_openai_completion(result_or_msg, model_name=model_name, provider=provider if provider is not None else "openai")  # pyright: ignore[reportArgumentType] -- dynamic adapter dispatch: hasattr(choices) selects the OpenAI shape, and ModelMetadata validates the values
    else:
        metadata = metadata_from_anthropic_message(result_or_msg, model_name=model_name)  # pyright: ignore[reportArgumentType] -- dynamic adapter dispatch: the else branch is the Anthropic Message shape, and ModelMetadata validates the values
    if provider is not None:
        metadata.provider = provider

    # Unknown usage is never 0. This comes first because a cost reported from the
    # same incomplete usage is no better than a computed one. The figure is kept
    # in ``metadata.cost_usd``, which ``recompute_cost`` also fills in place.
    if usage_unreported(getattr(result_or_msg, "usage", None)):
        metadata.cost_usd = None
        cost_source = "usage_unreported"
    elif metadata.provider_reported_cost_usd is not None:
        metadata.cost_usd = metadata.provider_reported_cost_usd
        cost_source = "provider_reported"
    else:
        table = pricing if pricing is not None else load_default_pricing()
        fees = tool_fees if tool_fees is not None else load_default_tool_fees()
        try:
            recompute_cost(metadata, table, tool_fee_table=fees, at=at)
            cost_source = "price_card"
        except PriceCardLookupError:
            # Keep the row: its token counts do not depend on a price.
            metadata.cost_usd = None
            cost_source = "unpriced"

    record: dict[str, object] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "provider": metadata.provider,
        "model": metadata.model_name,
        "input_tokens": metadata.input_tokens,
        "output_tokens": metadata.output_tokens,
        "cache_read_tokens": metadata.cache_read_tokens,
        "cache_create_tokens": metadata.cache_create_tokens,
        "cache_create_1h_tokens": metadata.cache_create_1h_tokens,
        "prompt_cache_miss_tokens": metadata.prompt_cache_miss_tokens,
        "reasoning_tokens": metadata.reasoning_tokens,
        "budget_escalations": metadata.budget_escalations,
        "attempts": metadata.attempts,
        "reasoning_tokens_max_attempt": metadata.reasoning_tokens_max_attempt,
        "addressed_registry_id": metadata.addressed_registry_id,
        "web_search_requests": metadata.web_search_requests,
        "web_fetch_requests": metadata.web_fetch_requests,
        "cost_usd": metadata.cost_usd,
        "cost_source": cost_source,
    }
    if cost_source == "usage_unreported":
        # Lets a reader count these calls; a null cost alone has other causes.
        record["usage_unknown"] = True
    if extra_fields:
        record.update(extra_fields)
    return _apply_contract_columns(record)


# ── Price-card coverage of a model registry ───────────────────────────────
#
# One home for the rule "every live primary has a price card", so that every
# caller applies the same one. ``registry`` is any object with ``.groups``,
# ``.live_group_ids()`` and ``.models``; this module does not import
# ``krepis.model_registry``, which would close an import cycle.


class LivePrimary(BaseModel):
    """The primary model of one live registry group."""

    model_config = ConfigDict(extra="forbid")

    group: str
    model_id: str
    api_model_name: str

    def __str__(self) -> str:  # pragma: no cover - formatting only
        return (
            f"group={self.group!r} primary={self.model_id!r} "
            f"(api model_name={self.api_model_name!r})"
        )


class _RegistryLike(Protocol):
    """The parts of ``krepis.model_registry`` that these functions read."""

    @property
    def groups(self) -> Mapping[str, object]: ...

    @property
    def models(self) -> Mapping[str, Mapping[str, object]]: ...

    def live_group_ids(self, group: str) -> list[str]: ...


def _api_model_name(entry: Mapping[str, object], primary_id: str) -> str:
    """Return the entry's ``model`` when it is a non-empty string, else the id."""
    declared = entry.get("model")
    return declared if isinstance(declared, str) and declared else primary_id


def live_group_primaries(registry: _RegistryLike) -> "list[LivePrimary]":
    """Return the primary of every live group, without chaos-probe groups.

    A ``chaos_probe: true`` entry is a fault-injection target that never bills.
    """
    out: "list[LivePrimary]" = []
    for group in sorted(registry.groups):
        live = registry.live_group_ids(group)
        if not live:
            continue
        primary_id = live[0]
        entry = registry.models[primary_id]
        if entry.get("chaos_probe") is True:
            continue
        out.append(
            LivePrimary(
                group=group,
                model_id=primary_id,
                api_model_name=_api_model_name(entry, primary_id),
            )
        )
    return out


def unpriced_live_primaries(
    registry: _RegistryLike,
    pricing: "PriceTable | None" = None,
    when: "datetime | None" = None,
) -> "list[LivePrimary]":
    """Return the live group primaries that have no active :class:`PriceCard`.

    Check this before a model is promoted. At run time a missing card only marks
    the record ``cost_source: "unpriced"``, and nothing fails.
    """
    table = load_default_pricing() if pricing is None else pricing
    at = datetime.now(timezone.utc) if when is None else when
    missing: "list[LivePrimary]" = []
    for primary in live_group_primaries(registry):
        try:
            table.get(primary.api_model_name, at)
        except PriceCardLookupError:
            missing.append(primary)
    return missing
