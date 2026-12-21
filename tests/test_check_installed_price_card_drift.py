from __future__ import annotations

from pathlib import Path

import pytest

from krepis import check_installed_price_card_drift as drift
from tests.test_registry_checks import FIXTURES

_LATEST = (FIXTURES / "price_latest.yaml").read_text(encoding="utf-8")


@pytest.mark.parametrize(("release", "prices", "status"), [
    ('{"info": {"version": "1.2.3"}}', _LATEST, 0),
    ('{"info": {"version": "../../other"}}', _LATEST, 2),
    ('{"message": "Not Found"}', _LATEST, 2),
    ('{"info": {"version": "1.2.3"}}', "404: Not Found", 2),
    ('{"info": {"version": "1.2.3"}}', _LATEST.replace("7.0", "8.0"), 1),
], ids=["same", "version leaves the tag path", "no release", "tag has no price file", "a fee changed"])
def test_the_latest_release_is_the_one_pypi_names(
    monkeypatch: pytest.MonkeyPatch, release: str, prices: str, status: int
) -> None:
    pages = {drift._RELEASE_URL: release, drift._TAG_URL.format(version="1.2.3"): prices}
    monkeypatch.setattr(drift, "fetch_text", pages.__getitem__)
    assert drift.main(["--installed", str(FIXTURES / "price_installed.yaml")]) == status


def test_a_number_or_date_written_differently_is_the_same_price(tmp_path: Path) -> None:
    other = tmp_path / "latest.yaml"
    other.write_text(_LATEST.replace("2026-01-01", '"2026-01-01"').replace("2.0", "2"), encoding="utf-8")
    assert drift.main(["--installed", str(FIXTURES / "price_installed.yaml"), "--latest", str(other)]) == 0
