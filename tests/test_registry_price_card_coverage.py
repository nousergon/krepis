"""Class fix for alpha-engine-config-I11100: a served model with no price
card silently drops its whole cost record (``cost.py``'s ``record_llm_call``
now degrades that to ``cost_source: "unpriced"`` instead — see
``TestRecordLlmCall.test_unknown_model_no_price_card_degrades_to_unpriced``
in ``test_cost_llm.py`` for that half). This file is the OTHER half: the rule
that catches the promotion itself, i.e. a model becoming a live registry
group's primary with no matching :class:`~krepis.cost.PriceCard`.

The publisher (``krepis.publish_llm_model_registry``) is the caller that
enforces it in production: it refuses a registry whose first model of a live
group has no card. This file pins the rule the publisher reads, on made-up
registries only, so it runs without any checkout outside this repository.
"""

from __future__ import annotations

import pytest

from krepis.cost import (
    PriceCardLookupError,
    live_group_primaries,
    load_default_pricing,
    unpriced_live_primaries,
)


# ── Tests of the RULE itself (alpha-engine-config-I11112) ─────────────────────
#
# They run everywhere: they pin `unpriced_live_primaries`' behaviour against a
# made-up registry, so a regression in the shared rule reddens krepis CI without
# any private checkout. A rule enforced only where it happens to be runnable is
# the exact defect I11112 was filed over — preflight assertions rendering as a
# green `OK` because their environment could not reach them.


class _FakeRegistry:
    """Structural stand-in for ``krepis.model_registry.Registry`` — only the
    three attributes ``live_group_primaries`` actually reads."""

    def __init__(self, groups: "dict[str, list[str]]", models: dict):
        self.groups = groups
        self.models = models

    def live_group_ids(self, group: str) -> "list[str]":
        return list(self.groups.get(group, []))


def test_unpriced_live_primary_is_reported():
    """NEGATIVE CONTROL for the whole mechanism: a group whose primary has no
    price card must come back in the list. This is I11100's shape reproduced
    without any private registry.
    """
    registry = _FakeRegistry(
        groups={"ultra": ["deliberately-unpriced-model-xyz"]},
        models={"deliberately-unpriced-model-xyz": {"model": "deliberately-unpriced-model-xyz"}},
    )
    missing = unpriced_live_primaries(registry, load_default_pricing())
    assert [m.model_id for m in missing] == ["deliberately-unpriced-model-xyz"]


def test_priced_live_primary_is_not_reported():
    """The positive half — otherwise the test above passes for a function
    that returns every primary unconditionally."""
    pricing = load_default_pricing()
    priced = pricing.cards[0].model_name
    registry = _FakeRegistry(
        groups={"ultra": ["some-id"]},
        models={"some-id": {"model": priced}},
    )
    assert unpriced_live_primaries(registry, pricing) == []


def test_chaos_probe_primary_is_excluded():
    """A deliberately-unservable fault-injection entry never bills, so it can
    never generate a record to price (alpha-engine-config-I10126)."""
    registry = _FakeRegistry(
        groups={"chaos": ["broken-on-purpose"]},
        models={"broken-on-purpose": {"model": "broken-on-purpose", "chaos_probe": True}},
    )
    assert live_group_primaries(registry) == []
    assert unpriced_live_primaries(registry, load_default_pricing()) == []


def test_empty_group_contributes_no_primary():
    """A group with no live member has no primary to price — and must not
    raise an IndexError reaching for one."""
    registry = _FakeRegistry(groups={"retired": []}, models={})
    assert live_group_primaries(registry) == []


def test_price_card_lookup_error_is_the_only_swallowed_exception():
    """The rule converts a MISSING CARD into a finding; any other failure of
    the price table is a defect and must propagate. A table that raises
    something else would otherwise render as full coverage."""
    class _ExplodingTable:
        def get(self, name, when):
            raise RuntimeError("price table is corrupt")

    registry = _FakeRegistry(
        groups={"ultra": ["some-id"]}, models={"some-id": {"model": "anything"}},
    )
    with pytest.raises(RuntimeError, match="price table is corrupt"):
        unpriced_live_primaries(registry, _ExplodingTable())

    assert PriceCardLookupError is not None  # the caught type, named explicitly
