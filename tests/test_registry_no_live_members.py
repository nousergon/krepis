"""An empty capability-scoped group answer is not a warning; an empty group is.

At each start the model router asks every group for every capability, and the
config generator leaves out whatever does not exist. That is the normal answer,
but it used to be logged at WARNING — seven warnings at every start, the same
seven every time, which is exactly the noise that hides the one warning that
matters. So :meth:`Registry.live_group_ids` now warns only when a group has no
live member at all, and stays silent (DEBUG) when the emptiness is only the
absence of a capability nobody has.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from krepis.model_registry import Registry


def _registry() -> Registry:
    """Two groups: one whose members lack ``web_search`` but which has a live member,
    and one whose members are all ``deprecated``."""
    doc = {
        "models": [
            {
                "id": "alpha",
                "status": "active",
                "capabilities": {"tool_choice": False, "web_search": False},
            },
            {
                "id": "beta",
                "status": "active",
                "capabilities": {"tool_choice": False, "web_search": False},
            },
            {
                "id": "gamma",
                "status": "deprecated",
                "capabilities": {"tool_choice": False, "web_search": False},
            },
            {
                "id": "delta",
                "status": "deprecated",
                "capabilities": {"tool_choice": False, "web_search": False},
            },
        ],
        "model_groups": {
            "capabilityless": ["alpha", "beta"],
            "dead": ["gamma", "delta"],
        },
    }
    return Registry(Path("LLM_MODEL_REGISTRY.yaml"), doc)


def _warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.levelno == logging.WARNING]


def test_a_group_without_a_capability_is_no_warning_and_one_without_members_is(
    caplog: pytest.LogCaptureFixture,
) -> None:
    registry = _registry()

    with caplog.at_level(logging.DEBUG, logger="krepis.model_registry"):
        assert registry.live_group_ids("capabilityless", requires=("web_search",)) == []
    assert _warnings(caplog) == []

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="krepis.model_registry"):
        assert registry.live_group_ids("dead") == []
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "dead" in warnings[0].getMessage()
