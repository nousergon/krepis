"""
Unit tests for ``krepis.cost``.

Locks down the price-table contract: per-model effective-date lookup,
ordering invariants, malformed-YAML hard-fail, pure cost math correctness,
and the ``recompute_cost`` overwrite-vs-readonly modes.
"""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from krepis.cost import (
    PriceCard,
    PriceCardLookupError,
    PriceTable,
    PriceTableLoadError,
    ToolFee,
    ToolFeeTable,
    compute_cost,
    load_default_pricing,
    load_default_tool_fees,
    load_pricing,
    load_tool_fees,
    metadata_from_anthropic_message,
    metadata_from_claude_code_result,
    metadata_from_openai_completion,
    record_anthropic_call,
    record_llm_call,
    recompute_cost,
)
from krepis.model_metadata import ModelMetadata


# ── PriceCard ─────────────────────────────────────────────────────────────


class TestPriceCard:
    def test_minimal(self):
        c = PriceCard(
            model_name="claude-haiku-4-5",
            effective_from=date(2026, 1, 1),
            input_per_1m=1.0,
            output_per_1m=5.0,
            cache_read_per_1m=0.1,
            cache_create_per_1m=1.25,
        )
        assert c.input_per_1m == 1.0

    def test_negative_price_rejected(self):
        with pytest.raises(ValueError):
            PriceCard(
                model_name="x",
                effective_from=date(2026, 1, 1),
                input_per_1m=-1.0,
                output_per_1m=0.0,
                cache_read_per_1m=0.0,
                cache_create_per_1m=0.0,
            )

    def test_extra_field_rejected(self):
        with pytest.raises(ValueError):
            PriceCard(
                model_name="x",
                effective_from=date(2026, 1, 1),
                input_per_1m=1.0,
                output_per_1m=1.0,
                cache_read_per_1m=0.0,
                cache_create_per_1m=0.0,
                undocumented="oops",
            )


# ── PriceTable ordering invariants ────────────────────────────────────────


def _card(model_name: str, year: int, month: int, day: int, *, in_p: float = 1.0) -> PriceCard:
    return PriceCard(
        model_name=model_name,
        effective_from=date(year, month, day),
        input_per_1m=in_p,
        output_per_1m=in_p * 5,
        cache_read_per_1m=in_p * 0.1,
        cache_create_per_1m=in_p * 1.25,
    )


class TestPriceTableValidation:
    def test_single_card_ok(self):
        t = PriceTable(cards=[_card("haiku", 2026, 1, 1)])
        assert len(t.cards) == 1

    def test_multiple_models_independent(self):
        t = PriceTable(cards=[
            _card("haiku", 2026, 1, 1),
            _card("sonnet", 2026, 1, 1),
        ])
        assert len(t.cards) == 2

    def test_two_cards_one_model_ascending_ok(self):
        t = PriceTable(cards=[
            _card("haiku", 2026, 1, 1, in_p=1.0),
            _card("haiku", 2026, 6, 1, in_p=0.5),
        ])
        assert len(t.cards) == 2

    def test_unsorted_rejected(self):
        with pytest.raises(PriceTableLoadError, match="not.*sorted"):
            PriceTable(cards=[
                _card("haiku", 2026, 6, 1),
                _card("haiku", 2026, 1, 1),
            ])

    def test_duplicate_effective_from_rejected(self):
        with pytest.raises(PriceTableLoadError, match="duplicate effective_from"):
            PriceTable(cards=[
                _card("haiku", 2026, 1, 1, in_p=1.0),
                _card("haiku", 2026, 1, 1, in_p=2.0),
            ])


# ── PriceTable.get ────────────────────────────────────────────────────────


class TestPriceTableLookup:
    def setup_method(self):
        self.table = PriceTable(cards=[
            _card("haiku", 2026, 1, 1, in_p=1.0),
            _card("haiku", 2026, 6, 1, in_p=0.5),
            _card("sonnet", 2026, 1, 1, in_p=3.0),
        ])

    def test_returns_active_card_for_query_date(self):
        c = self.table.get("haiku", date(2026, 3, 15))
        assert c.input_per_1m == 1.0  # still on January card

    def test_returns_later_card_after_effective_date(self):
        c = self.table.get("haiku", date(2026, 6, 1))
        assert c.input_per_1m == 0.5  # June card is now active

        c = self.table.get("haiku", date(2026, 8, 1))
        assert c.input_per_1m == 0.5

    def test_accepts_datetime(self):
        c = self.table.get(
            "haiku", datetime(2026, 3, 15, 12, 0, tzinfo=timezone.utc),
        )
        assert c.input_per_1m == 1.0

    def test_unknown_model_hard_fails(self):
        with pytest.raises(PriceCardLookupError, match="opus"):
            self.table.get("opus", date(2026, 3, 15))

    def test_query_before_first_effective_date_hard_fails(self):
        with pytest.raises(PriceCardLookupError):
            self.table.get("haiku", date(2025, 12, 31))


class TestPriceTableLookupDatedSnapshotSuffix:
    """Anthropic SDK returns ``Message.model`` in the dated snapshot form
    (e.g. ``claude-haiku-4-5-20251001``) even when the caller requested
    the alias; the YAML is keyed on the alias. Lookup must accept both.
    """

    def setup_method(self):
        self.table = PriceTable(cards=[
            _card("claude-haiku-4-5", 2026, 1, 1, in_p=1.0),
            _card("claude-sonnet-4-6", 2026, 1, 1, in_p=3.0),
        ])

    def test_dated_suffix_falls_back_to_alias(self):
        c = self.table.get("claude-haiku-4-5-20251001", date(2026, 5, 28))
        assert c.input_per_1m == 1.0

    def test_alias_lookup_unchanged(self):
        c = self.table.get("claude-haiku-4-5", date(2026, 5, 28))
        assert c.input_per_1m == 1.0

    def test_exact_dated_match_wins_over_alias_fallback(self):
        # If someone adds a dated card explicitly, it takes precedence.
        table = PriceTable(cards=[
            _card("claude-haiku-4-5", 2026, 1, 1, in_p=1.0),
            _card("claude-haiku-4-5-20251001", 2026, 1, 1, in_p=9.99),
        ])
        c = table.get("claude-haiku-4-5-20251001", date(2026, 5, 28))
        assert c.input_per_1m == 9.99

    def test_unknown_alias_with_dated_suffix_still_hard_fails(self):
        with pytest.raises(
            PriceCardLookupError, match="claude-foo-9-9-20251001"
        ):
            self.table.get("claude-foo-9-9-20251001", date(2026, 5, 28))

    def test_non_dated_suffix_is_not_stripped(self):
        # Bare 8-digit substring without leading dash → no normalization.
        with pytest.raises(PriceCardLookupError):
            self.table.get("claude-haiku-4-5.20251001", date(2026, 5, 28))


# ── compute_cost ──────────────────────────────────────────────────────────


class TestComputeCost:
    def test_pure_input_only(self):
        card = _card("haiku", 2026, 1, 1, in_p=2.0)
        # 1M input tokens × $2/M = $2.00 exactly.
        cost = compute_cost(
            input_tokens=1_000_000,
            output_tokens=0,
            cache_read_tokens=0,
            cache_create_tokens=0,
            card=card,
        )
        assert cost == pytest.approx(2.0)

    def test_combined_token_classes(self):
        card = PriceCard(
            model_name="haiku",
            effective_from=date(2026, 1, 1),
            input_per_1m=1.0,
            output_per_1m=5.0,
            cache_read_per_1m=0.1,
            cache_create_per_1m=1.25,
        )
        # input 4000 × 1.0 / 1M = 0.004
        # output 1200 × 5.0 / 1M = 0.006
        # cache_read 2000 × 0.1 / 1M = 0.0002
        # cache_create 500 × 1.25 / 1M = 0.000625
        # total = 0.010825
        cost = compute_cost(
            input_tokens=4000,
            output_tokens=1200,
            cache_read_tokens=2000,
            cache_create_tokens=500,
            card=card,
        )
        assert cost == pytest.approx(0.010825)

    def test_zero_tokens_is_zero_cost(self):
        card = _card("haiku", 2026, 1, 1, in_p=10.0)
        cost = compute_cost(
            input_tokens=0,
            output_tokens=0,
            cache_read_tokens=0,
            cache_create_tokens=0,
            card=card,
        )
        assert cost == 0.0


# ── recompute_cost ────────────────────────────────────────────────────────


class TestRecomputeCost:
    def setup_method(self):
        self.table = PriceTable(cards=[
            _card("haiku", 2026, 1, 1, in_p=1.0),
            _card("haiku", 2026, 6, 1, in_p=0.5),
        ])

    def test_overwrites_cost_usd_by_default(self):
        m = ModelMetadata(
            model_name="haiku",
            input_tokens=1_000_000,
            output_tokens=0,
            cost_usd=0.0,
        )
        cost = recompute_cost(m, self.table, at=date(2026, 3, 15))
        assert cost == pytest.approx(1.0)
        assert m.cost_usd == pytest.approx(1.0)

    def test_readonly_does_not_mutate(self):
        m = ModelMetadata(
            model_name="haiku",
            input_tokens=1_000_000,
            cost_usd=99.99,
        )
        cost = recompute_cost(
            m, self.table, at=date(2026, 3, 15), overwrite=False,
        )
        assert cost == pytest.approx(1.0)
        assert m.cost_usd == 99.99  # unchanged

    def test_uses_historical_card_for_historical_at(self):
        # Same call repriced against January vs June rates returns
        # different cost — proves effective-date routing works.
        m = ModelMetadata(model_name="haiku", input_tokens=1_000_000)
        jan_cost = recompute_cost(
            m, self.table, at=date(2026, 3, 15), overwrite=False,
        )
        jun_cost = recompute_cost(
            m, self.table, at=date(2026, 8, 1), overwrite=False,
        )
        assert jan_cost == pytest.approx(1.0)
        assert jun_cost == pytest.approx(0.5)

    def test_unknown_model_hard_fails(self):
        m = ModelMetadata(model_name="opus", input_tokens=1000)
        with pytest.raises(PriceCardLookupError):
            recompute_cost(m, self.table, at=date(2026, 3, 15))

    def test_default_at_uses_now(self):
        # No `at=` means now(UTC), so which card resolves depends on the day of
        # the run. Only check that SOME valid card is picked without raising.
        m = ModelMetadata(model_name="haiku", input_tokens=1000)
        cost = recompute_cost(m, self.table)
        assert cost > 0


# ── load_pricing ──────────────────────────────────────────────────────────


class TestLoadPricing:
    def test_loads_valid_yaml(self, tmp_path):
        yaml_path = tmp_path / "model_pricing.yaml"
        yaml_path.write_text(
            "cards:\n"
            "  - model_name: claude-haiku-4-5\n"
            "    effective_from: 2026-01-01\n"
            "    input_per_1m: 1.0\n"
            "    output_per_1m: 5.0\n"
            "    cache_read_per_1m: 0.1\n"
            "    cache_create_per_1m: 1.25\n"
        )
        table = load_pricing(yaml_path)
        assert len(table.cards) == 1
        assert table.cards[0].model_name == "claude-haiku-4-5"

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_pricing(tmp_path / "no_such_file.yaml")

    def test_missing_cards_key_rejected(self, tmp_path):
        yaml_path = tmp_path / "bad.yaml"
        yaml_path.write_text("not_cards: []\n")
        with pytest.raises(PriceTableLoadError, match="cards"):
            load_pricing(yaml_path)

    def test_top_level_list_rejected(self, tmp_path):
        yaml_path = tmp_path / "bad.yaml"
        yaml_path.write_text("- model_name: x\n")
        with pytest.raises(PriceTableLoadError):
            load_pricing(yaml_path)

    def test_extra_card_field_rejected(self, tmp_path):
        yaml_path = tmp_path / "bad.yaml"
        yaml_path.write_text(
            "cards:\n"
            "  - model_name: claude-haiku-4-5\n"
            "    effective_from: 2026-01-01\n"
            "    input_per_1m: 1.0\n"
            "    output_per_1m: 5.0\n"
            "    cache_read_per_1m: 0.1\n"
            "    cache_create_per_1m: 1.25\n"
            "    undocumented: 999\n"
        )
        with pytest.raises(ValueError):
            load_pricing(yaml_path)

    def test_unsorted_cards_rejected(self, tmp_path):
        yaml_path = tmp_path / "bad.yaml"
        yaml_path.write_text(
            "cards:\n"
            "  - model_name: haiku\n"
            "    effective_from: 2026-06-01\n"
            "    input_per_1m: 0.5\n"
            "    output_per_1m: 2.5\n"
            "    cache_read_per_1m: 0.05\n"
            "    cache_create_per_1m: 0.625\n"
            "  - model_name: haiku\n"
            "    effective_from: 2026-01-01\n"
            "    input_per_1m: 1.0\n"
            "    output_per_1m: 5.0\n"
            "    cache_read_per_1m: 0.1\n"
            "    cache_create_per_1m: 1.25\n"
        )
        with pytest.raises(PriceTableLoadError, match="not.*sorted"):
            load_pricing(yaml_path)


# ── load_default_pricing (packaged YAML) ──────────────────────────────────


class TestLoadDefaultPricing:
    def test_returns_pricetable_with_known_models(self):
        table = load_default_pricing()
        # Packaged file ships cards for the three current frontier models.
        # The exact rates may evolve; we only assert the models are present
        # so this test doesn't break on every price update.
        names = {c.model_name for c in table.cards}
        assert "claude-haiku-4-5" in names
        assert "claude-sonnet-4-6" in names
        assert "claude-opus-4-7" in names

    def test_default_card_lookup_works(self):
        table = load_default_pricing()
        card = table.get("claude-sonnet-4-6", date(2026, 5, 25))
        # Sonnet 4.x input rate is $3/M; locked here as a smoke check
        # that the packaged YAML actually parsed.
        assert card.input_per_1m == pytest.approx(3.0)

    def test_sonnet_5_5_card_carries_its_half_rate_cache_read(self):
        """Sonnet 5.5 cache reads are 0.05x input, not the usual 0.10x."""
        card = load_default_pricing().get("claude-sonnet-5-5", date(2026, 11, 30))
        assert (card.input_per_1m, card.output_per_1m) == (pytest.approx(2.0), pytest.approx(10.0))
        assert card.cache_read_per_1m == pytest.approx(0.10)
        assert card.cache_create_per_1m == pytest.approx(2.50)
        assert card.cache_create_1h_per_1m == pytest.approx(4.00)


class TestDeepSeekDirectCardHistory:
    """Direct DeepSeek cards: a rate change appends a dated card (never edits)."""

    def test_pro_rate_change_appended_with_history_kept(self):
        table = load_default_pricing()
        before = table.get("deepseek-v4-pro", date(2026, 8, 15))
        after = table.get("deepseek-v4-pro", date(2026, 8, 16))
        assert before.effective_from < after.effective_from == date(2026, 8, 16)
        assert after.cache_read_per_1m > before.cache_read_per_1m
        assert after.input_per_1m > before.input_per_1m

    def test_flash_rate_change_appended_with_history_kept(self):
        table = load_default_pricing()
        before = table.get("deepseek-v4-flash", date(2026, 9, 9))
        after = table.get("deepseek-v4-flash", date(2026, 9, 10))
        assert before.effective_from < after.effective_from == date(2026, 9, 10)
        assert after.input_per_1m > before.input_per_1m

    def test_flash_legacy_and_current_names_price_identically(self):
        table = load_default_pricing()
        at = date(2026, 11, 14)
        legacy = table.get("deepseek-v4-flash", at)
        current = table.get("deepseek-flash", at)
        assert legacy.model_dump(exclude={"model_name"}) == current.model_dump(exclude={"model_name"})

    @pytest.mark.parametrize("model", ["deepseek-v4-pro", "deepseek-v4-flash", "deepseek-flash"])
    def test_cache_read_below_input_and_create_equals_input(self, model: str):
        card = load_default_pricing().get(model, date(2026, 11, 14))
        assert 0 < card.cache_read_per_1m < card.input_per_1m
        assert card.cache_create_per_1m == card.input_per_1m


# ── metadata_from_anthropic_message (SDK adapter) ─────────────────────────


class _FakeServerToolUsage:
    """Duck-typed stand-in for ``anthropic.types.ServerToolUsage``."""

    def __init__(self, *, web_search_requests: int = 0, web_fetch_requests: int = 0):
        self.web_search_requests = web_search_requests
        self.web_fetch_requests = web_fetch_requests


class _FakeCacheCreation:
    """Duck-typed stand-in for ``anthropic.types.CacheCreation``."""

    def __init__(
        self,
        *,
        ephemeral_5m_input_tokens: int = 0,
        ephemeral_1h_input_tokens: int = 0,
    ):
        self.ephemeral_5m_input_tokens = ephemeral_5m_input_tokens
        self.ephemeral_1h_input_tokens = ephemeral_1h_input_tokens


class _FakeUsage:
    """Duck-typed stand-in for ``anthropic.types.Usage``."""

    def __init__(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        cache_read_input_tokens: int | None = None,
        cache_creation_input_tokens: int | None = None,
        cache_creation: _FakeCacheCreation | None = None,
        server_tool_use: _FakeServerToolUsage | None = None,
    ):
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.cache_read_input_tokens = cache_read_input_tokens
        self.cache_creation_input_tokens = cache_creation_input_tokens
        self.cache_creation = cache_creation
        self.server_tool_use = server_tool_use


class _FakeMessage:
    """Duck-typed stand-in for ``anthropic.types.Message``."""

    def __init__(self, *, model: str, usage: _FakeUsage):
        self.model = model
        self.usage = usage


class TestMetadataFromAnthropicMessage:
    def test_basic_no_cache(self):
        msg = _FakeMessage(
            model="claude-sonnet-4-6",
            usage=_FakeUsage(input_tokens=850, output_tokens=2700),
        )
        m = metadata_from_anthropic_message(msg)
        assert m.model_name == "claude-sonnet-4-6"
        assert m.input_tokens == 850
        assert m.output_tokens == 2700
        assert m.cache_read_tokens == 0
        assert m.cache_create_tokens == 0
        assert m.cost_usd == 0.0  # caller fills via recompute_cost

    def test_with_cache_fields_populated(self):
        msg = _FakeMessage(
            model="claude-haiku-4-5",
            usage=_FakeUsage(
                input_tokens=100,
                output_tokens=200,
                cache_read_input_tokens=1500,
                cache_creation_input_tokens=2000,
            ),
        )
        m = metadata_from_anthropic_message(msg)
        assert m.cache_read_tokens == 1500
        assert m.cache_create_tokens == 2000

    def test_none_cache_fields_zero_default(self):
        # Anthropic SDK returns None on these when caching wasn't used —
        # adapter must zero-default, not propagate None into ModelMetadata
        # (which would fail ge=0 validation).
        msg = _FakeMessage(
            model="claude-haiku-4-5",
            usage=_FakeUsage(
                input_tokens=10,
                output_tokens=20,
                cache_read_input_tokens=None,
                cache_creation_input_tokens=None,
            ),
        )
        m = metadata_from_anthropic_message(msg)
        assert m.cache_read_tokens == 0
        assert m.cache_create_tokens == 0

    def test_model_name_override(self):
        msg = _FakeMessage(
            model="claude-sonnet-4-6-20260101",
            usage=_FakeUsage(input_tokens=1, output_tokens=1),
        )
        m = metadata_from_anthropic_message(msg, model_name="claude-sonnet-4-6")
        assert m.model_name == "claude-sonnet-4-6"

    def test_integrates_with_recompute_cost(self):
        # End-to-end: SDK message → ModelMetadata → recompute against
        # the packaged default rate card.
        msg = _FakeMessage(
            model="claude-sonnet-4-6",
            usage=_FakeUsage(input_tokens=1_000_000, output_tokens=0),
        )
        m = metadata_from_anthropic_message(msg)
        cost = recompute_cost(m, load_default_pricing(), at=date(2026, 5, 25))
        # 1M Sonnet input tokens @ $3/M = $3.00.
        assert cost == pytest.approx(3.0)
        assert m.cost_usd == pytest.approx(3.0)

    def test_captures_server_tool_use_when_present(self):
        msg = _FakeMessage(
            model="claude-sonnet-4-6",
            usage=_FakeUsage(
                input_tokens=100,
                output_tokens=200,
                server_tool_use=_FakeServerToolUsage(
                    web_search_requests=10, web_fetch_requests=3,
                ),
            ),
        )
        m = metadata_from_anthropic_message(msg)
        assert m.web_search_requests == 10
        assert m.web_fetch_requests == 3

    def test_server_tool_use_absent_zero_default(self):
        # Most messages have no server-tool use; SDK leaves the field None.
        msg = _FakeMessage(
            model="claude-sonnet-4-6",
            usage=_FakeUsage(input_tokens=100, output_tokens=200),
        )
        m = metadata_from_anthropic_message(msg)
        assert m.web_search_requests == 0
        assert m.web_fetch_requests == 0


# ── ToolFee ───────────────────────────────────────────────────────────────


def _fee(tool_name: str, year: int, month: int, day: int, *, rate: float = 10.0) -> ToolFee:
    return ToolFee(
        tool_name=tool_name,
        effective_from=date(year, month, day),
        per_1k_requests_usd=rate,
    )


class TestToolFee:
    def test_minimal(self):
        f = _fee("web_search", 2026, 1, 1, rate=10.0)
        assert f.per_1k_requests_usd == 10.0

    def test_negative_rate_rejected(self):
        with pytest.raises(ValueError):
            ToolFee(
                tool_name="web_search",
                effective_from=date(2026, 1, 1),
                per_1k_requests_usd=-1.0,
            )

    def test_extra_field_rejected(self):
        with pytest.raises(ValueError):
            ToolFee(
                tool_name="x",
                effective_from=date(2026, 1, 1),
                per_1k_requests_usd=1.0,
                undocumented="oops",
            )


class TestToolFeeTableValidation:
    def test_unsorted_rejected(self):
        with pytest.raises(PriceTableLoadError, match="not.*sorted"):
            ToolFeeTable(fees=[
                _fee("web_search", 2026, 6, 1),
                _fee("web_search", 2026, 1, 1),
            ])

    def test_duplicate_effective_from_rejected(self):
        with pytest.raises(PriceTableLoadError, match="duplicate effective_from"):
            ToolFeeTable(fees=[
                _fee("web_search", 2026, 1, 1, rate=10.0),
                _fee("web_search", 2026, 1, 1, rate=12.0),
            ])

    def test_multiple_tools_independent(self):
        t = ToolFeeTable(fees=[
            _fee("web_search", 2026, 1, 1, rate=10.0),
            _fee("web_fetch", 2026, 1, 1, rate=0.0),
        ])
        assert len(t.fees) == 2


class TestToolFeeTableLookup:
    def setup_method(self):
        self.table = ToolFeeTable(fees=[
            _fee("web_search", 2026, 1, 1, rate=10.0),
            _fee("web_search", 2026, 6, 1, rate=8.0),
            _fee("web_fetch", 2026, 1, 1, rate=0.0),
        ])

    def test_returns_active_fee_for_query_date(self):
        f = self.table.get("web_search", date(2026, 3, 15))
        assert f.per_1k_requests_usd == 10.0

    def test_returns_later_fee_after_effective(self):
        f = self.table.get("web_search", date(2026, 7, 1))
        assert f.per_1k_requests_usd == 8.0

    def test_unknown_tool_hard_fails(self):
        with pytest.raises(PriceCardLookupError, match="code_execution"):
            self.table.get("code_execution", date(2026, 3, 15))


# ── load_default_tool_fees ────────────────────────────────────────────────


class TestLoadDefaultToolFees:
    def test_returns_table_with_known_tools(self):
        table = load_default_tool_fees()
        names = {f.tool_name for f in table.fees}
        assert "web_search" in names
        assert "web_fetch" in names

    def test_web_search_lookup_returns_published_rate(self):
        table = load_default_tool_fees()
        fee = table.get("web_search", date(2026, 5, 25))
        # Published Anthropic rate is $10/1k web_search requests.
        assert fee.per_1k_requests_usd == pytest.approx(10.0)


# ── load_tool_fees (external path) ────────────────────────────────────────


class TestLoadToolFees:
    def test_loads_valid_yaml(self, tmp_path):
        yaml_path = tmp_path / "pricing.yaml"
        yaml_path.write_text(
            "tool_fees:\n"
            "  - tool_name: web_search\n"
            "    effective_from: 2026-01-01\n"
            "    per_1k_requests_usd: 10.0\n"
        )
        t = load_tool_fees(yaml_path)
        assert len(t.fees) == 1

    def test_missing_tool_fees_key_rejected(self, tmp_path):
        yaml_path = tmp_path / "bad.yaml"
        yaml_path.write_text("cards: []\n")  # has cards but not tool_fees
        with pytest.raises(PriceTableLoadError, match="tool_fees"):
            load_tool_fees(yaml_path)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_tool_fees(tmp_path / "nope.yaml")


# ── compute_cost + tool fees ──────────────────────────────────────────────


class TestComputeCostWithToolFees:
    def test_tokens_plus_tool_requests(self):
        card = _card("sonnet", 2026, 1, 1, in_p=3.0)
        web_search_fee = _fee("web_search", 2026, 1, 1, rate=10.0)
        # 1M input × $3/M = $3.00; 100 web_search × $10/1k = $1.00.
        cost = compute_cost(
            input_tokens=1_000_000,
            output_tokens=0,
            cache_read_tokens=0,
            cache_create_tokens=0,
            card=card,
            tool_requests={"web_search": 100},
            tool_fees={"web_search": web_search_fee},
        )
        assert cost == pytest.approx(4.0)

    def test_zero_tool_requests_no_fee_required(self):
        # Zero count short-circuits; tool_fees not required.
        card = _card("sonnet", 2026, 1, 1, in_p=3.0)
        cost = compute_cost(
            input_tokens=1_000_000,
            output_tokens=0,
            cache_read_tokens=0,
            cache_create_tokens=0,
            card=card,
            tool_requests={"web_search": 0},
            tool_fees=None,
        )
        assert cost == pytest.approx(3.0)

    def test_nonzero_count_without_fee_hard_fails(self):
        card = _card("sonnet", 2026, 1, 1, in_p=3.0)
        with pytest.raises(PriceCardLookupError, match="web_search"):
            compute_cost(
                input_tokens=0,
                output_tokens=0,
                cache_read_tokens=0,
                cache_create_tokens=0,
                card=card,
                tool_requests={"web_search": 5},
                tool_fees=None,
            )


# ── recompute_cost + tool fees ────────────────────────────────────────────


class TestRecomputeCostWithToolFees:
    def setup_method(self):
        self.price_table = PriceTable(cards=[
            _card("sonnet", 2026, 1, 1, in_p=3.0),
        ])
        self.tool_fees = ToolFeeTable(fees=[
            _fee("web_search", 2026, 1, 1, rate=10.0),
            _fee("web_fetch", 2026, 1, 1, rate=0.0),
        ])

    def test_with_web_search_requests(self):
        m = ModelMetadata(
            model_name="sonnet",
            input_tokens=1_000_000,
            web_search_requests=50,
        )
        # 1M input × $3/M = $3.00; 50 × $10/1k = $0.50.
        cost = recompute_cost(
            m, self.price_table,
            tool_fee_table=self.tool_fees,
            at=date(2026, 5, 25),
        )
        assert cost == pytest.approx(3.5)
        assert m.cost_usd == pytest.approx(3.5)

    def test_web_fetch_priced_at_zero_still_works(self):
        # web_fetch is currently free; non-zero count + zero rate = zero fee.
        m = ModelMetadata(
            model_name="sonnet",
            input_tokens=0,
            web_fetch_requests=100,
        )
        cost = recompute_cost(
            m, self.price_table,
            tool_fee_table=self.tool_fees,
            at=date(2026, 5, 25),
        )
        assert cost == pytest.approx(0.0)

    def test_missing_tool_fee_table_hard_fails(self):
        # Non-zero tool requests + no tool_fee_table → loud failure.
        m = ModelMetadata(
            model_name="sonnet",
            input_tokens=0,
            web_search_requests=5,
        )
        with pytest.raises(PriceCardLookupError, match="server-tool"):
            recompute_cost(m, self.price_table, at=date(2026, 5, 25))

    def test_zero_tool_requests_skips_tool_fee_lookup(self):
        # Pure-LLM call (no server-tool use) doesn't need tool_fee_table.
        m = ModelMetadata(
            model_name="sonnet",
            input_tokens=1_000_000,
        )
        cost = recompute_cost(m, self.price_table, at=date(2026, 5, 25))
        assert cost == pytest.approx(3.0)

    def test_full_e2e_anthropic_message_with_web_search(self):
        # End-to-end: Anthropic SDK message → ModelMetadata → recompute
        # against packaged defaults. Locks the seam any raw-SDK consumer
        # that uses web_search will exercise.
        msg = _FakeMessage(
            model="claude-sonnet-4-6",
            usage=_FakeUsage(
                input_tokens=1_000_000,
                output_tokens=0,
                server_tool_use=_FakeServerToolUsage(web_search_requests=10),
            ),
        )
        m = metadata_from_anthropic_message(msg)
        cost = recompute_cost(
            m,
            load_default_pricing(),
            tool_fee_table=load_default_tool_fees(),
            at=date(2026, 5, 25),
        )
        # 1M Sonnet input @ $3/M + 10 web_search @ $10/1k = $3.10.
        assert cost == pytest.approx(3.10)


# ── record_anthropic_call ────────────────────────────────────────────────────


class TestRecordAnthropicCall:
    """The capture primitive that raw-SDK call sites use."""

    def test_returns_priced_jsonl_ready_record(self):
        msg = _FakeMessage(
            model="claude-haiku-4-5",
            usage=_FakeUsage(input_tokens=1000, output_tokens=200),
        )
        record = record_anthropic_call(msg)
        # Token cost: (1000 * 1.0 + 200 * 5.0) / 1M = 0.002
        assert record["cost_usd"] == pytest.approx(0.002, abs=1e-6)
        assert record["model"] == "claude-haiku-4-5"
        assert record["input_tokens"] == 1000
        assert record["output_tokens"] == 200
        assert record["cache_read_tokens"] == 0
        assert record["cache_create_tokens"] == 0
        assert record["web_search_requests"] == 0
        assert record["web_fetch_requests"] == 0
        # Timestamp is ISO-8601 round-trippable.
        from datetime import datetime
        datetime.fromisoformat(record["ts"])

    def test_includes_tool_fee_pricing(self):
        msg = _FakeMessage(
            model="claude-haiku-4-5",
            usage=_FakeUsage(
                input_tokens=1000, output_tokens=200,
                server_tool_use=_FakeServerToolUsage(web_search_requests=50),
            ),
        )
        record = record_anthropic_call(msg)
        # Tokens 0.002 + 50 × $10/1k = 0.5 → 0.502
        assert record["cost_usd"] == pytest.approx(0.502, abs=1e-6)
        assert record["web_search_requests"] == 50

    def test_extra_fields_merged(self):
        msg = _FakeMessage(
            model="claude-haiku-4-5",
            usage=_FakeUsage(input_tokens=10, output_tokens=5),
        )
        record = record_anthropic_call(msg, extra_fields={
            "run_id": "2026-05-25",
            "agent_id": "data:news_event_extraction",
            "fingerprint": "abc123",
        })
        assert record["run_id"] == "2026-05-25"
        assert record["agent_id"] == "data:news_event_extraction"
        assert record["fingerprint"] == "abc123"
        # Standard fields preserved alongside extras.
        assert record["model"] == "claude-haiku-4-5"

    def test_extra_fields_can_override_standard_fields(self):
        """Caller-owned keys take precedence — the consumer is the
        authority on what a record should look like in its sink."""
        msg = _FakeMessage(
            model="claude-haiku-4-5",
            usage=_FakeUsage(input_tokens=10, output_tokens=5),
        )
        custom_ts = "2026-05-25T17:30:00+00:00"
        record = record_anthropic_call(msg, extra_fields={"ts": custom_ts})
        assert record["ts"] == custom_ts

    def test_model_name_override_propagates(self):
        msg = _FakeMessage(
            model="claude-haiku-4-5-20251001",
            usage=_FakeUsage(input_tokens=10, output_tokens=5),
        )
        record = record_anthropic_call(msg, model_name="claude-haiku-4-5")
        assert record["model"] == "claude-haiku-4-5"

    def test_uses_default_pricing_when_none_passed(self):
        """Caller without operator-managed pricing gets packaged defaults."""
        msg = _FakeMessage(
            model="claude-sonnet-4-6",
            usage=_FakeUsage(input_tokens=1_000_000, output_tokens=0),
        )
        record = record_anthropic_call(msg)
        # 1M Sonnet input @ $3/M = $3.00 against packaged default rate card.
        assert record["cost_usd"] == pytest.approx(3.0)

    def test_explicit_pricing_table_used(self):
        """Operator-managed pricing wins over defaults when passed."""
        custom_table = PriceTable(cards=[PriceCard(
            model_name="claude-sonnet-4-6",
            effective_from=date(2026, 1, 1),
            input_per_1m=99.0,
            output_per_1m=99.0,
            cache_read_per_1m=99.0,
            cache_create_per_1m=99.0,
        )])
        msg = _FakeMessage(
            model="claude-sonnet-4-6",
            usage=_FakeUsage(input_tokens=1_000_000, output_tokens=0),
        )
        record = record_anthropic_call(msg, pricing=custom_table)
        assert record["cost_usd"] == pytest.approx(99.0)

    def test_at_kwarg_threads_to_recompute(self):
        """Historical recompute path: caller passes capture timestamp."""
        msg = _FakeMessage(
            model="claude-haiku-4-5",
            usage=_FakeUsage(input_tokens=1000, output_tokens=0),
        )
        record = record_anthropic_call(msg, at=date(2026, 5, 25))
        # The packaged default cards cover today, so no PriceCardLookupError.
        assert record["cost_usd"] > 0



# ── 1-hour cache-write rate ──────────────────────────────────────────────────


class TestPriceCardOneHourCacheWrite:
    def test_one_hour_rate_optional_defaults_none(self):
        c = PriceCard(
            model_name="claude-haiku-4-5",
            effective_from=date(2026, 1, 1),
            input_per_1m=1.0,
            output_per_1m=5.0,
            cache_read_per_1m=0.1,
            cache_create_per_1m=1.25,
        )
        assert c.cache_create_1h_per_1m is None

    def test_one_hour_rate_accepted(self):
        c = PriceCard(
            model_name="claude-haiku-4-5",
            effective_from=date(2026, 1, 1),
            input_per_1m=1.0,
            output_per_1m=5.0,
            cache_read_per_1m=0.1,
            cache_create_per_1m=1.25,
            cache_create_1h_per_1m=2.0,
        )
        assert c.cache_create_1h_per_1m == 2.0

    def test_negative_one_hour_rate_rejected(self):
        with pytest.raises(ValueError):
            PriceCard(
                model_name="x",
                effective_from=date(2026, 1, 1),
                input_per_1m=1.0,
                output_per_1m=1.0,
                cache_read_per_1m=0.0,
                cache_create_per_1m=0.0,
                cache_create_1h_per_1m=-1.0,
            )


class TestComputeCostOneHourCacheWrite:
    def _card_with_1h(self) -> PriceCard:
        return PriceCard(
            model_name="claude-haiku-4-5",
            effective_from=date(2026, 1, 1),
            input_per_1m=1.0,
            output_per_1m=5.0,
            cache_read_per_1m=0.1,
            cache_create_per_1m=1.25,
            cache_create_1h_per_1m=2.0,
        )

    def test_one_hour_slice_priced_at_one_hour_rate(self):
        # 1M 1h-cache-write tokens × $2.0/M = $2.00 (vs $1.25 at the 5-min
        # rate) — proves the slice is priced distinctly.
        cost = compute_cost(
            input_tokens=0,
            output_tokens=0,
            cache_read_tokens=0,
            cache_create_tokens=0,
            cache_create_1h_tokens=1_000_000,
            card=self._card_with_1h(),
        )
        assert cost == pytest.approx(2.0)

    def test_both_slices_summed_independently(self):
        # 5m: 1M × 1.25 = 1.25 ; 1h: 1M × 2.0 = 2.0 → 3.25
        cost = compute_cost(
            input_tokens=0,
            output_tokens=0,
            cache_read_tokens=0,
            cache_create_tokens=1_000_000,
            cache_create_1h_tokens=1_000_000,
            card=self._card_with_1h(),
        )
        assert cost == pytest.approx(3.25)

    def test_one_hour_falls_back_to_five_min_rate_when_unset(self):
        # Card authored before the 1h rate existed: 1h tokens priced at the
        # 5-min rate (1.25), preserving the pre-existing behavior.
        card = PriceCard(
            model_name="claude-haiku-4-5",
            effective_from=date(2026, 1, 1),
            input_per_1m=1.0,
            output_per_1m=5.0,
            cache_read_per_1m=0.1,
            cache_create_per_1m=1.25,
        )
        cost = compute_cost(
            input_tokens=0,
            output_tokens=0,
            cache_read_tokens=0,
            cache_create_tokens=0,
            cache_create_1h_tokens=1_000_000,
            card=card,
        )
        assert cost == pytest.approx(1.25)

    def test_default_one_hour_tokens_zero_no_change(self):
        # Omitting cache_create_1h_tokens is identical to the old signature.
        card = self._card_with_1h()
        cost = compute_cost(
            input_tokens=1_000_000,
            output_tokens=0,
            cache_read_tokens=0,
            cache_create_tokens=0,
            card=card,
        )
        assert cost == pytest.approx(1.0)


class TestMetadataFromAnthropicMessageTTLSplit:
    def test_splits_cache_creation_by_ttl(self):
        # Total cache-write = 1000; 1h slice = 300; 5m slice = 700.
        msg = _FakeMessage(
            model="claude-haiku-4-5",
            usage=_FakeUsage(
                input_tokens=10,
                output_tokens=20,
                cache_creation_input_tokens=1000,
                cache_creation=_FakeCacheCreation(
                    ephemeral_5m_input_tokens=700,
                    ephemeral_1h_input_tokens=300,
                ),
            ),
        )
        m = metadata_from_anthropic_message(msg)
        assert m.cache_create_tokens == 700
        assert m.cache_create_1h_tokens == 300

    def test_no_cache_creation_object_all_in_five_min(self):
        # Older SDK / no 1h caching: scalar total only, no breakdown object.
        msg = _FakeMessage(
            model="claude-haiku-4-5",
            usage=_FakeUsage(
                input_tokens=10,
                output_tokens=20,
                cache_creation_input_tokens=2000,
            ),
        )
        m = metadata_from_anthropic_message(msg)
        assert m.cache_create_tokens == 2000
        assert m.cache_create_1h_tokens == 0

    def test_only_one_hour_writes(self):
        msg = _FakeMessage(
            model="claude-haiku-4-5",
            usage=_FakeUsage(
                input_tokens=10,
                output_tokens=20,
                cache_creation_input_tokens=500,
                cache_creation=_FakeCacheCreation(
                    ephemeral_5m_input_tokens=0,
                    ephemeral_1h_input_tokens=500,
                ),
            ),
        )
        m = metadata_from_anthropic_message(msg)
        assert m.cache_create_tokens == 0
        assert m.cache_create_1h_tokens == 500

    def test_end_to_end_ttl_split_priced_against_packaged_default(self):
        # SDK message with mixed-TTL cache writes → ModelMetadata →
        # recompute against the packaged default card (haiku: 5m=1.25,
        # 1h=2.0). 1M 5m + 1M 1h = 1.25 + 2.0 = 3.25.
        msg = _FakeMessage(
            model="claude-haiku-4-5",
            usage=_FakeUsage(
                input_tokens=0,
                output_tokens=0,
                cache_creation_input_tokens=2_000_000,
                cache_creation=_FakeCacheCreation(
                    ephemeral_5m_input_tokens=1_000_000,
                    ephemeral_1h_input_tokens=1_000_000,
                ),
            ),
        )
        m = metadata_from_anthropic_message(msg)
        cost = recompute_cost(m, load_default_pricing(), at=date(2026, 5, 25))
        assert cost == pytest.approx(3.25)


class TestLoadDefaultPricingOneHourRate:
    def test_packaged_cards_carry_one_hour_rate(self):
        table = load_default_pricing()
        for name in ("claude-haiku-4-5", "claude-sonnet-4-6", "claude-opus-4-7"):
            card = table.get(name, date(2026, 5, 25))
            assert card.cache_create_1h_per_1m is not None
            # 1-hour rate is 2.0× input per Anthropic prompt-caching pricing.
            assert card.cache_create_1h_per_1m == pytest.approx(
                card.input_per_1m * 2.0
            )


class TestRecordAnthropicCallOneHourField:
    def test_record_includes_one_hour_token_count(self):
        msg = _FakeMessage(
            model="claude-haiku-4-5",
            usage=_FakeUsage(
                input_tokens=10,
                output_tokens=5,
                cache_creation_input_tokens=400,
                cache_creation=_FakeCacheCreation(
                    ephemeral_5m_input_tokens=100,
                    ephemeral_1h_input_tokens=300,
                ),
            ),
        )
        record = record_anthropic_call(msg)
        assert record["cache_create_tokens"] == 100
        assert record["cache_create_1h_tokens"] == 300


# ── cache-miss telemetry ─────────────────────────────────────────────────────


class _Details:
    def __init__(self, cached=0):
        self.cached_tokens = cached


class _Usage:
    def __init__(self, **kw):
        self.prompt_tokens = kw.pop("prompt_tokens", 0)
        self.completion_tokens = kw.pop("completion_tokens", 0)
        for k, val in kw.items():
            setattr(self, k, val)


class _Completion:
    def __init__(self, usage, model="deepseek-v4-flash"):
        self.model = model
        self.usage = usage
        self.choices = []


def test_openai_metadata_reads_deepseek_native_cache_fields():
    """DeepSeek reports hit/miss at the usage top level, not inside
    prompt_tokens_details. Dropping the miss half makes the hit rate
    unmeasurable on exactly the providers carrying the most traffic."""
    md = metadata_from_openai_completion(
        _Completion(_Usage(prompt_tokens=1000, completion_tokens=50,
                           prompt_cache_hit_tokens=900,
                           prompt_cache_miss_tokens=100)),
        provider="deepseek",
    )
    assert md.cache_read_tokens == 900
    assert md.prompt_cache_miss_tokens == 100


def test_a_cached_count_sent_twice_is_read_once():
    md = metadata_from_openai_completion(_Completion(_Usage(
        prompt_tokens=100_000, prompt_tokens_details=_Details(92_000),
        prompt_cache_hit_tokens=92_000,
    )))
    assert md.cache_read_tokens == md.cached_in_input_tokens == 92_000


@pytest.mark.parametrize(("nested", "hit", "expected"), [
    (70, 80, 70),
    ("70", "80", 70),
    (0, 80, 80),
    (None, None, 0),
    (120, None, 100),
    (None, 120, 100),
])
def test_openai_cache_prefers_positive_details_and_never_exceeds_prompt(nested, hit, expected):
    md = metadata_from_openai_completion(_Completion(_Usage(
        prompt_tokens=100, prompt_tokens_details=_Details(nested),
        prompt_cache_hit_tokens=hit,
    )))
    assert md.cache_read_tokens == md.cached_in_input_tokens == expected


@pytest.mark.parametrize("hit", [-1, "invalid-count", "", [], False, 1.5])
def test_malformed_cache_hit_is_rejected_without_echoing_the_value(hit):
    with pytest.raises(ValueError, match="^(Invalid|Negative) OpenAI prompt token count$"):
        metadata_from_openai_completion(_Completion(_Usage(
            prompt_tokens=100, prompt_cache_hit_tokens=hit,
        )))


def test_openai_metadata_reads_standard_cached_tokens():
    md = metadata_from_openai_completion(
        _Completion(_Usage(prompt_tokens=1000, completion_tokens=50,
                           prompt_tokens_details=_Details(cached=700))),
        provider="openrouter",
    )
    assert md.cache_read_tokens == 700
    assert md.prompt_cache_miss_tokens == 0


def test_openai_metadata_reads_standard_cached_tokens_from_a_raw_dict():
    """A proxied provider can deliver this field as raw decoded JSON, and
    `getattr` on a dict silently returns the default, so it would read 0."""
    md = metadata_from_openai_completion(
        _Completion(_Usage(prompt_tokens=1000, completion_tokens=50,
                           prompt_tokens_details={"cached_tokens": 700})),
        provider="openrouter",
    )
    assert md.input_tokens == 1000
    assert md.cache_read_tokens == 700
    assert md.prompt_cache_miss_tokens == 0


def test_openai_metadata_without_cache_fields_is_zero_not_error():
    md = metadata_from_openai_completion(
        _Completion(_Usage(prompt_tokens=10, completion_tokens=5)),
        provider="openrouter",
    )
    assert md.cache_read_tokens == 0
    assert md.prompt_cache_miss_tokens == 0


def test_record_llm_call_persists_cache_miss():
    """The field has to survive all the way into the persisted record —
    it was normalized into LLMUsage and then dropped at the ModelMetadata
    boundary, so the metric could never be computed downstream."""
    rec = record_llm_call(
        _Completion(_Usage(prompt_tokens=1000, completion_tokens=50,
                           prompt_cache_hit_tokens=900,
                           prompt_cache_miss_tokens=100,
                           cost=0.001)),
        provider="deepseek",
        model_name="deepseek-v4-flash",
    )
    assert rec["cache_read_tokens"] == 900
    assert rec["prompt_cache_miss_tokens"] == 100
    # The hit rate is computable
    # from the persisted record alone.
    denom = rec["cache_read_tokens"] + rec["prompt_cache_miss_tokens"]
    assert denom and rec["cache_read_tokens"] / denom == 0.9


class _CompletionDetails:
    def __init__(self, reasoning_tokens=0):
        self.reasoning_tokens = reasoning_tokens


def test_openai_metadata_reads_the_reasoning_share():
    """The quantity a reasoning model's `max_tokens` must clear. It is recorded on
    SUCCESSFUL calls too, so that a budget can be set from measurements instead of
    after an outage.
    """
    md = metadata_from_openai_completion(
        _Completion(_Usage(prompt_tokens=17, completion_tokens=111,
                           completion_tokens_details=_CompletionDetails(108))),
        provider="openrouter",
    )
    assert md.reasoning_tokens == 108
    assert md.output_tokens == 111, (
        "reasoning is a SUBSET of output tokens, never an addition — pricing "
        "that summed the two would double-bill every reasoning call"
    )


def test_openai_metadata_reads_the_reasoning_share_from_a_raw_dict():
    """A proxied provider can deliver this field as raw decoded JSON, and
    `getattr` on a dict silently returns the default, so it would read 0."""
    md = metadata_from_openai_completion(
        _Completion(_Usage(prompt_tokens=17, completion_tokens=111,
                           completion_tokens_details={"reasoning_tokens": 108})),
        provider="openrouter",
    )
    assert md.reasoning_tokens == 108


def test_openai_metadata_without_reasoning_details_is_zero_not_error():
    md = metadata_from_openai_completion(
        _Completion(_Usage(prompt_tokens=10, completion_tokens=5)),
        provider="openrouter",
    )
    assert md.reasoning_tokens == 0


def test_the_addressed_registry_entry_reaches_the_persisted_record():
    """The record names the registry entry that was addressed: several entries can
    share one upstream model name.
    """
    from krepis.llm import LLMResult, LLMUsage

    result = LLMResult(
        text="hi",
        model="deepseek-v4-flash",
        provider="openrouter",
        registry_id="deepseek-v4-flash-max",
        usage=LLMUsage(input_tokens=10, output_tokens=5, provider_cost_usd=0.001),
        raw_request={},
    )
    rec = record_llm_call(result)
    assert rec["model"] == "deepseek-v4-flash", "the provider's own name"
    assert rec["addressed_registry_id"] == "deepseek-v4-flash-max", "the entry addressed"
    assert rec["model"] != rec["addressed_registry_id"], (
        "the whole point is that these differ"
    )


def test_record_llm_call_persists_the_reasoning_share():
    """In-memory normalization is not measurement. The field has to reach the
    persisted record, or a budget floor still cannot be derived from it —
    which is how the sibling cache-miss field failed before it was wired."""
    rec = record_llm_call(
        _Completion(_Usage(prompt_tokens=17, completion_tokens=111,
                           completion_tokens_details=_CompletionDetails(108),
                           cost=0.001)),
        provider="openrouter",
        model_name="glm-5.2",
    )
    assert rec["reasoning_tokens"] == 108
    assert rec["output_tokens"] == 111
    assert rec["reasoning_tokens"] <= rec["output_tokens"]


# ── claude -p result normalization (harness transport) ───────────────────


def _cc(result, **kw):
    kw.setdefault("model_name", "deepseek-v4-flash")
    kw.setdefault("provider", "deepseek")
    return metadata_from_claude_code_result(result, **kw)


def test_claude_code_result_reads_the_cache_fields():
    """The whole point: these arrive on every `claude -p` run and were being
    discarded, while the same dict's total_cost_usd was read."""
    md = _cc({
        "num_turns": 7,
        "total_cost_usd": 1.23,
        "usage": {
            "input_tokens": 500,
            "output_tokens": 200,
            "cache_creation_input_tokens": 1000,
            "cache_read_input_tokens": 48000,
        },
    })
    assert md.cache_read_tokens == 48000
    assert md.cache_create_tokens == 1000
    assert md.input_tokens == 500


def test_model_and_provider_are_required_not_defaulted():
    """`claude -p` is a harness, not a provider. Defaulting either would bake
    a Selection-plane fact into a Transport-plane adapter and mislabel every
    non-Anthropic run in the cost stream."""
    with pytest.raises(TypeError):
        metadata_from_claude_code_result({}, provider="deepseek")
    with pytest.raises(TypeError):
        metadata_from_claude_code_result({}, model_name="deepseek-v4-flash")


def test_the_served_model_is_recorded_not_the_harness():
    md = _cc({"usage": {}}, model_name="glm-5.2", provider="openrouter")
    assert md.model_name == "glm-5.2"
    assert md.provider == "openrouter"


def test_reported_cost_is_distrusted_by_default():
    """The CLI prices from Anthropic's table. Routed to DeepSeek that figure
    prices another provider's tokens at Anthropic rates; on a Max plan it is
    notional rather than money. Either way, summing it fabricates spend."""
    md = _cc({"total_cost_usd": 4.20, "usage": {}})
    assert md.provider_reported_cost_usd is None


def test_reported_cost_kept_only_on_explicit_opt_in():
    md = _cc({"total_cost_usd": 4.20, "usage": {}},
             model_name="claude-opus-5", provider="anthropic",
             trust_reported_cost=True)
    assert md.provider_reported_cost_usd == 4.20


def test_model_usage_is_summed_when_present():
    """A headless run that delegates to a subagent bills across models; the
    top-level usage can then describe only the primary."""
    md = _cc({
        "usage": {"input_tokens": 1, "cache_read_input_tokens": 1},
        "modelUsage": {
            "deepseek-v4-pro": {"input_tokens": 100, "output_tokens": 50,
                                "cache_read_input_tokens": 900,
                                "cache_creation_input_tokens": 10},
            "deepseek-v4-flash": {"input_tokens": 20, "output_tokens": 5,
                                  "cache_read_input_tokens": 100,
                                  "cache_creation_input_tokens": 0},
        },
    })
    assert md.cache_read_tokens == 1000
    assert md.input_tokens == 120
    assert md.output_tokens == 55
    assert md.cache_create_tokens == 10


def test_missing_usage_is_zeros_not_a_crash():
    md = _cc({"num_turns": 1})
    assert md.input_tokens == 0 and md.cache_read_tokens == 0
