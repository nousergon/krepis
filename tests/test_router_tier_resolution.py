"""Complexity tier → registry model group is ONE mapping, in krepis.

Two properties: the map names GROUPS and never models, and an unknown tier
REFUSES instead of defaulting.
"""

from __future__ import annotations

import pytest

from krepis import router


class TestTierGroupMap:
    def test_tiers_are_the_complexity_label_vocabulary(self):
        assert router.COMPLEXITY_TIERS == ("low", "mid", "high")
        assert set(router.TIER_GROUPS) == set(router.COMPLEXITY_TIERS)

    def test_map_names_registry_groups_never_models(self):
        """Principle 8: never a model ID, a base URL, or a provider name.

        The tables this replaced held `deepseek-v4-flash` / `deepseek-v4-pro`
        — a vendor's model slugs at the call site. A group name carries no
        vendor, so the guard is that no value looks like one.
        """
        for tier, group in router.TIER_GROUPS.items():
            assert group in ("low", "med", "high", "ultra"), (tier, group)
            assert "/" not in group and "-" not in group, (tier, group)
            for vendor in ("deepseek", "anthropic", "claude", "openai",
                           "glm", "grok", "qwen", "gpt"):
                assert vendor not in group.lower(), (tier, group)

    def test_group_for_tier_resolves_each_tier(self):
        assert router.group_for_tier("low") == "low"
        assert router.group_for_tier("mid") == "med"
        assert router.group_for_tier("high") == "high"

    def test_unknown_tier_refuses_rather_than_defaulting_to_mid(self):
        """Every table this replaced defaulted an unrecognised tier to `mid`.

        A silent default bills the wrong tier and looks healthy. R20: fail
        closed.
        """
        with pytest.raises(ValueError) as exc:
            router.group_for_tier("medium")
        assert "medium" in str(exc.value)
        assert "low" in str(exc.value) and "high" in str(exc.value)

    @pytest.mark.parametrize("bad", ["", None, "ultra", "MID", "high+mid"])
    def test_no_tier_silently_becomes_a_group(self, bad):
        with pytest.raises((ValueError, TypeError)):
            router.group_for_tier(bad)


class TestTierResolutionDelegates:
    def test_resolve_tier_spec_delegates_to_resolve_group_spec(self, monkeypatch):
        seen = {}

        def fake(group, **kwargs):
            seen.update(group=group, **kwargs)
            return ("spec", "route")

        monkeypatch.setattr(router, "resolve_group_spec", fake)
        assert router.resolve_tier_spec("high", exec_context="lambda") == ("spec", "route")
        assert seen["group"] == "high"
        assert seen["exec_context"] == "lambda"
