"""Model, token counts and cost of one LLM call."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ModelMetadata(BaseModel):
    """Model, token counts, cost and run context of one LLM call.

    The token counts are the record. ``cost_usd`` is derived from them, so
    recompute it with :func:`krepis.cost.recompute_cost` when rates change and do
    not treat it as the source for analysis.

    A count of 0 can mean "not reported by this provider".
    """

    model_config = ConfigDict(extra="forbid")

    model_name: str
    model_version: str | None = None
    # Also selects the tool fee: another provider's web search is priced as
    # "<provider>:web_search".
    provider: str = "anthropic"
    # What the provider says it billed, or None. Preferred over the price card,
    # because a router's actual rate can be below the listed one.
    provider_reported_cost_usd: float | None = None
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cache_read_tokens: int = Field(default=0, ge=0)
    # The part of cache_read_tokens already counted in input_tokens.
    cached_in_input_tokens: int = Field(default=0, ge=0)
    # Cache writes with the 5-minute TTL and with the 1-hour TTL. They have
    # different prices; neither includes the other.
    cache_create_tokens: int = Field(default=0, ge=0)
    cache_create_1h_tokens: int = Field(default=0, ge=0)
    # Input tokens that missed the cache, where the provider reports them:
    # hit rate = cache_read / (cache_read + cache_miss). On Anthropic,
    # ``input_tokens`` is already the uncached part. A sum of zero means that the
    # rate is unknown, not 100%.
    prompt_cache_miss_tokens: int = Field(default=0, ge=0)
    # The part of ``output_tokens`` spent on reasoning. Do not add the two.
    reasoning_tokens: int = Field(default=0, ge=0)
    # How often this call was repeated with twice the ``max_tokens``, because the
    # budget ran out before any content.
    budget_escalations: int = Field(default=0, ge=0)
    # Transport calls behind this row; the counters are sums over all of them.
    attempts: int = Field(default=0, ge=0)
    # The largest reasoning count of one attempt. ``max_tokens`` limits one
    # attempt, so compare it with this value and not with the sum.
    reasoning_tokens_max_attempt: int = Field(default=0, ge=0)
    # Registry entry that the call addressed, or None for a spec that did not come
    # from the registry. Several entries can share one ``model_name`` and differ
    # only in their parameters.
    addressed_registry_id: str | None = None
    # Server-tool requests, billed per request through :class:`krepis.cost.ToolFee`.
    web_search_requests: int = Field(default=0, ge=0)
    web_fetch_requests: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    run_type: Literal["weekly_research", "morning", "EOD"] | None = None
    node_name: str | None = None
    sector_team_id: str | None = None
    prompt_id: str | None = None
    prompt_version: str | None = None
