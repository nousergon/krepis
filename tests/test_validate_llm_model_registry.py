from __future__ import annotations

from datetime import date, datetime

import pytest

from krepis.validate_llm_model_registry import (
    DisjointnessExemption,
    parse_disjointness_exemptions,
)


_GROUPS = ("example-review", "example-draft")
_VALID = {
    "provider": "sample",
    "model": "example-model",
    "ruled_by": "example-operator",
    "reason": "synthetic fixture",
    "groups": list(reversed(_GROUPS)),
    "ruled": date(2025, 1, 1),
    "expires": "2025-04-01",
}


def test_disjointness_exemption_is_limited_to_the_exact_model_and_expiry() -> None:
    errors: list[str] = []
    assert parse_disjointness_exemptions(
        {"group_disjointness_exemptions": [_VALID]}, _GROUPS, errors
    ) == [DisjointnessExemption("sample", "example-model", date(2025, 4, 1))]
    assert not errors
    assert parse_disjointness_exemptions({}, _GROUPS, errors) == []


@pytest.mark.parametrize(
    ("entries", "error"),
    [
        ({}, "must be a list"),
        ([3], "must be a mapping"),
        ([{**_VALID, "groups": 3}], "groups"),
        ([{**_VALID, "groups": ["example-review"]}], "groups"),
        ([{**_VALID, "expires": datetime(2025, 4, 1)}], "expires (YYYY-MM-DD)"),
        ([{**_VALID, "expires": "unparseable"}], "expires (YYYY-MM-DD)"),
        ([{**_VALID, "expires": "2024-01-01"}], "precedes"),
        (
            [{**_VALID, "ruled": 0, "reason": "  ", "model": None}],
            "model, reason, ruled",
        ),
    ],
)
def test_malformed_exemptions_never_waive_group_collisions(
    entries: object, error: str
) -> None:
    errors: list[str] = []
    assert (
        parse_disjointness_exemptions(
            {"group_disjointness_exemptions": entries}, _GROUPS, errors
        )
        == []
    )
    assert len(errors) == 1
    assert error in errors[0]
