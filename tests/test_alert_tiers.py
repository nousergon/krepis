"""Delivery-tier resolution.

These are CONTRACT tests, not value tests: none of them assert that a named
fleet class carries a named tier (that is the registry's job and it changes on
merge). They assert the ROUTING RULES — which are what regressed for a year
while every "severity tiering fix" left SNS byte-identical at every severity.
"""

from __future__ import annotations

import json

import pytest

from krepis import alert_tiers

_PLACEHOLDER_ACCOUNT = "0" * 12


def _topic_arn(name: str) -> str:
    """A topic ARN in the shape alerts parses, from a placeholder account."""
    return f"arn:aws:sns:eu-west-1:{_PLACEHOLDER_ACCOUNT}:{name}"


def _registry(tmp_path, monkeypatch, entries, *, schema_version=1, muted_topics=None):
    doc = {
        "schema_version": schema_version,
        "generated_at": "2026-09-09T00:00:00+00:00",
        "source_digest": "sha256:test",
        "colliding_sources": [],
        "entries": entries,
        "muted_topics": muted_topics if muted_topics is not None else {},
    }
    path = tmp_path / "alert_tier_registry.json"
    path.write_text(json.dumps(doc))
    monkeypatch.setenv(alert_tiers.REGISTRY_PATH_ENV, str(path))
    alert_tiers.reset_cache()
    return path


@pytest.fixture(autouse=True)
def _clean_cache():
    alert_tiers.reset_cache()
    yield
    alert_tiers.reset_cache()


def test_exact_source_resolves_its_declared_tier(tmp_path, monkeypatch):
    _registry(tmp_path, monkeypatch, [
        {"class": "hygiene_thing", "source": "scan-unlisted-state",
         "tier": "tracked-only", "severities": ["warning"]},
    ])
    d = alert_tiers.resolve_tier("scan-unlisted-state", "critical")
    # The severity is CRITICAL and the tier is still tracked-only: severity
    # has stopped deciding delivery. This assertion is the whole epic.
    assert d.tier == alert_tiers.TIER_TRACKED_ONLY
    assert d.alert_class == "hygiene_thing"
    assert d.registry_drift is False
    assert d.registry_unreadable is False


def test_unknown_source_pages_and_is_marked_as_drift(tmp_path, monkeypatch):
    _registry(tmp_path, monkeypatch, [
        {"class": "known", "source": "a", "tier": "tracked-only",
         "severities": ["info"]},
    ])
    d = alert_tiers.resolve_tier("a-source-nobody-declared", "info")
    assert d.tier == alert_tiers.TIER_PAGE
    assert d.registry_drift is True
    # A readable registry with a missing row is drift, NOT an unreadable one.
    assert d.registry_unreadable is False


def test_missing_source_pages(tmp_path, monkeypatch):
    _registry(tmp_path, monkeypatch, [])
    for empty in (None, ""):
        d = alert_tiers.resolve_tier(empty, "info")
        assert d.tier == alert_tiers.TIER_PAGE
        assert d.registry_drift is True
        assert d.registry_unreadable is False


def test_unreadable_registry_fails_upward_to_page(tmp_path, monkeypatch):
    monkeypatch.setenv(alert_tiers.REGISTRY_PATH_ENV, str(tmp_path / "nope.json"))
    alert_tiers.reset_cache()
    d = alert_tiers.resolve_tier("anything", "info")
    assert d.tier == alert_tiers.TIER_PAGE
    assert d.registry_drift is True
    assert d.registry_unreadable is True


def test_unknown_schema_version_is_refused_rather_than_guessed(tmp_path, monkeypatch):
    _registry(tmp_path, monkeypatch, [
        {"class": "x", "source": "s", "tier": "tracked-only",
         "severities": ["info"]},
    ], schema_version=99)
    d = alert_tiers.resolve_tier("s", "info")
    assert d.tier == alert_tiers.TIER_PAGE
    assert d.registry_drift is True
    assert d.registry_unreadable is True


def test_dynamic_row_resolves_from_severity(tmp_path, monkeypatch):
    _registry(tmp_path, monkeypatch, [
        {"class": "varies", "source": "sweep", "tier": "dynamic",
         "severities": ["dynamic"]},
    ])
    assert alert_tiers.resolve_tier("sweep", "critical").tier == alert_tiers.TIER_PAGE
    assert alert_tiers.resolve_tier("sweep", "error").tier == alert_tiers.TIER_TRACKED_ONLY
    assert alert_tiers.resolve_tier("sweep", "warning").tier == alert_tiers.TIER_TRACKED_ONLY
    # An unrecognised severity on a dynamic row is not a licence to go quiet.
    assert alert_tiers.resolve_tier("sweep", "banana").tier == alert_tiers.TIER_PAGE


def test_wildcard_row_matches_by_prefix_and_exact_wins(tmp_path, monkeypatch):
    _registry(tmp_path, monkeypatch, [
        {"class": "broad", "source": "example-repo:*", "tier": "tracked-only",
         "severities": ["warning"]},
        {"class": "specific", "source": "example-repo:cut_promotion",
         "tier": "page", "severities": ["error"]},
    ])
    assert alert_tiers.resolve_tier("example-repo:anything", "info").alert_class == "broad"
    assert alert_tiers.resolve_tier(
        "example-repo:cut_promotion", "info"
    ).alert_class == "specific"


def test_longest_wildcard_wins_over_a_broader_one(tmp_path, monkeypatch):
    _registry(tmp_path, monkeypatch, [
        {"class": "broad", "source": "r:*", "tier": "page",
         "severities": ["error"]},
        {"class": "narrow", "source": "r:sub:*", "tier": "tracked-only",
         "severities": ["warning"]},
    ])
    assert alert_tiers.resolve_tier("r:sub:thing", "info").alert_class == "narrow"


def test_colliding_rows_take_the_strictest_tier(tmp_path, monkeypatch):
    # One source may knowingly be shared by two classes; a resolver that
    # picked arbitrarily could silence a real page.
    _registry(tmp_path, monkeypatch, [
        {"class": "quiet", "source": "shared-source", "tier": "tracked-only",
         "severities": ["warning"]},
        {"class": "loud", "source": "shared-source", "tier": "page",
         "severities": ["error"]},
    ])
    d = alert_tiers.resolve_tier("shared-source", "error")
    assert d.tier == alert_tiers.TIER_PAGE
    assert "strictest" in d.reason


def test_unknown_tier_string_in_the_registry_pages(tmp_path, monkeypatch):
    _registry(tmp_path, monkeypatch, [
        {"class": "typo", "source": "s", "tier": "traked-only",
         "severities": ["info"]},
    ])
    assert alert_tiers.resolve_tier("s", "info").tier == alert_tiers.TIER_PAGE


def test_page_after_consecutive_is_carried_through(tmp_path, monkeypatch):
    _registry(tmp_path, monkeypatch, [
        {"class": "hourly", "source": "box-health", "tier": "page",
         "severities": ["critical"], "page_after_consecutive": 2},
    ])
    assert alert_tiers.resolve_tier("box-health", "critical").page_after_consecutive == 2


def test_muted_sibling_topic_name_reads_the_declared_registry_map(tmp_path, monkeypatch):
    """A declared map, not a name convention.

    The consumer (`krepis.alert_tiers.muted_sibling_topic_name`) must resolve
    strictly from the published `muted_topics` block: a topic present and
    mapped to a name resolves that name; a topic mapped to `null` (declared,
    no sibling yet) and a topic absent entirely both resolve `None` — the
    same "keep the caller's topic, warn loudly" outcome either way.
    """
    _registry(tmp_path, monkeypatch, [], muted_topics={
        "topic-a": "topic-a-quiet",
        "topic-b": "topic-b-quiet",
        "topic-c": None,
    })
    assert alert_tiers.muted_sibling_topic_name("topic-a") == "topic-a-quiet"
    assert alert_tiers.muted_sibling_topic_name("topic-b") == "topic-b-quiet"
    # Declared with no sibling yet (a topic a CloudWatch alarm publishes to
    # directly does not pass through this chokepoint).
    assert alert_tiers.muted_sibling_topic_name("topic-c") is None
    # Not in the map at all.
    assert alert_tiers.muted_sibling_topic_name("some-other-topic") is None
    assert alert_tiers.muted_sibling_topic_name(None) is None
    assert alert_tiers.muted_sibling_topic_name("") is None


def test_muted_sibling_topic_name_is_none_without_a_readable_registry(tmp_path, monkeypatch):
    monkeypatch.setenv(alert_tiers.REGISTRY_PATH_ENV, str(tmp_path / "nope.json"))
    alert_tiers.reset_cache()
    assert alert_tiers.muted_sibling_topic_name("topic-a") is None


def test_muted_topic_arn_rewrites_from_the_declared_registry_map(tmp_path, monkeypatch):
    from krepis import alerts

    _registry(tmp_path, monkeypatch, [], muted_topics={
        "topic-a": "topic-a-quiet",
        "topic-b": "topic-b-quiet",
        "topic-c": None,
    })
    # Closing clause of the routing guarantee: a tracked-only emission passing
    # `sns_topic_arn` for a declared topic must land on its declared
    # zero-subscriber sibling, never on the topic the caller named.
    assert alerts._muted_topic_arn(_topic_arn("topic-a")) == _topic_arn("topic-a-quiet")
    assert alerts._muted_topic_arn(_topic_arn("topic-b")) == _topic_arn("topic-b-quiet")
    # Declared with no sibling and an undeclared topic both keep the caller's
    # own topic rather than dropping the durable record.
    assert alerts._muted_topic_arn(_topic_arn("topic-c")) is None
    assert alerts._muted_topic_arn(_topic_arn("some-other-topic")) is None
    assert alerts._muted_topic_arn(None) is None


def test_muted_topic_arn_keeps_the_callers_topic_without_a_readable_registry(tmp_path, monkeypatch):
    """Registry drift must never silently drop the durable SNS record."""
    from krepis import alerts

    monkeypatch.setenv(alert_tiers.REGISTRY_PATH_ENV, str(tmp_path / "nope.json"))
    alert_tiers.reset_cache()
    assert alerts._muted_topic_arn(_topic_arn("topic-a")) is None


def test_episode_override_can_retier_one_episode_of_a_class(tmp_path, monkeypatch):
    """A class that is legitimately two conditions sharing one source.

    A daily reconciler emits both a routine scheduled vendor substitution and
    a genuinely bad provisional print; a page is either a live failure or a
    deliberate fault-injection replay. The MECHANISM ships now; no registry
    row declares an override until each case is ruled.
    """
    _registry(tmp_path, monkeypatch, [
        {"class": "recon", "source": "eod-recon", "tier": "page",
         "severities": ["warning"],
         "episode_overrides": [
             {"when": {"close_source": "substitution"}, "tier": "tracked-only"},
         ]},
    ])
    assert alert_tiers.resolve_tier("eod-recon", "warning").tier == alert_tiers.TIER_PAGE
    held = alert_tiers.resolve_tier(
        "eod-recon", "warning", {"close_source": "substitution"},
    )
    assert held.tier == alert_tiers.TIER_TRACKED_ONLY
    assert "episode override" in held.reason
    # A partial attribute match must NOT retier — an override is an exact
    # claim about an episode, not a fuzzy one.
    assert alert_tiers.resolve_tier(
        "eod-recon", "warning", {"close_source": "other-vendor"},
    ).tier == alert_tiers.TIER_PAGE
