"""The map from complexity tier to registry model group names groups, never models."""

from __future__ import annotations

from krepis import router


def test_map_names_registry_groups_never_models():
    """A group name carries no vendor, so no value may look like a model, a provider or an address."""
    assert set(router.TIER_GROUPS) == {"low", "mid", "high"}
    for tier, group in router.TIER_GROUPS.items():
        assert group in ("low", "med", "high", "ultra"), (tier, group)
