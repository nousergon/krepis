from __future__ import annotations

from pathlib import Path
from typing import Optional

import pytest

from krepis import check_installed_price_card_drift as drift
from krepis._registry_check import InputError
from tests.test_registry_checks import FIXTURES

_LATEST = (FIXTURES / "price_latest.yaml").read_text(encoding="utf-8")


_TAG = drift._TAG_URL.format(version="1.2.3")


@pytest.mark.parametrize(("release", "prices", "asked", "status"), [
    ('{"info": {"version": "1.2.3"}}', _LATEST, [_TAG], 0),
    ('{"info": {"version": "../../other"}}', _LATEST, [], 2),
    ('{"message": "Not Found"}', _LATEST, [], 2),
    (None, _LATEST, [], 2),
    ('{"info": {"version": "1.2.3"}}', None, [_TAG], 2),
    ('{"info": {"version": "1.2.3"}}', _LATEST.replace("7.0", "8.0"), [_TAG], 1),
], ids=["same", "version leaves the tag path", "no version", "no release", "tag has no price file", "a fee changed"])
def test_the_latest_release_is_the_one_pypi_names(
    monkeypatch: pytest.MonkeyPatch, release: Optional[str], prices: Optional[str], asked: list[str], status: int
) -> None:
    pages = {drift._RELEASE_URL: release, _TAG: prices}
    requested: list[str] = []

    def fetch(url: str) -> str:
        requested.append(url)
        page = pages.get(url)
        if page is None:
            raise InputError(url, "HTTP 404")
        return page

    monkeypatch.setattr(drift, "fetch_text", fetch)
    assert drift.main(["--installed", str(FIXTURES / "price_installed.yaml")]) == status
    assert requested == [drift._RELEASE_URL, *asked]


def test_a_number_or_date_written_differently_is_the_same_price(tmp_path: Path) -> None:
    other = tmp_path / "latest.yaml"
    other.write_text(_LATEST.replace("2026-01-01", '"2026-01-01"').replace("2.0", "2"), encoding="utf-8")
    assert drift.main(["--installed", str(FIXTURES / "price_installed.yaml"), "--latest", str(other)]) == 0
