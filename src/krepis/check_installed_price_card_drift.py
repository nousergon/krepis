"""Compare the installed package's prices with the latest release's.

A host whose krepis lags records every call at an old rate. Each model card
and tool fee, by name and effective date, is an owed item, and every field of
it is compared as :mod:`krepis.cost` parses it, so quoting and number format
never count as a change.

``--installed`` and ``--latest`` replace the packaged file and the file at the
newest PyPI release's tag. A release that adds a field this version cannot
parse is exit 2, not a pass. Exit status follows :mod:`krepis._registry_check`.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from datetime import date
from importlib import resources
from pathlib import Path
from typing import Annotated, List, Optional, Tuple, Union, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ._registry_check import Ledger, fetch_text, parse, read_text, run_check
from .cost import PriceCard, PriceTable, ToolFee, ToolFeeTable
from .model_registry import Strict
from .safe_errors import start_logging

PRICES = "model_pricing.yaml"
_RELEASE_URL = "https://pypi.org/pypi/krepis/json"
_TAG_URL = "https://raw.githubusercontent.com/nousergon/krepis/v{version}/src/krepis/" + PRICES

_Rate = Union[PriceCard, ToolFee]


class PricingDocument(Strict):
    """The whole of a ``model_pricing.yaml``."""

    cards: Annotated[List[PriceCard], Field(min_length=1)]
    tool_fees: Annotated[List[ToolFee], Field(min_length=1)]

    @model_validator(mode="after")
    def _is_an_ordered_table(self) -> PricingDocument:
        _ = PriceTable(cards=self.cards), ToolFeeTable(fees=self.tool_fees)
        return self

    def rates(self) -> Mapping[Tuple[str, str, date], _Rate]:
        return {
            **{("model", card.model_name, card.effective_from): card for card in self.cards},
            **{("tool", fee.tool_name, fee.effective_from): fee for fee in self.tool_fees},
        }


class _Info(BaseModel):
    model_config = ConfigDict(strict=True)
    version: Annotated[str, Field(pattern=r"^[0-9]+(\.[0-9]+)+$")]


class _Release(BaseModel):
    """The one part of PyPI's answer this check reads."""

    model_config = ConfigDict(strict=True)
    info: _Info


def _installed(path: Optional[Path]) -> PricingDocument:
    text = read_text(path) if path else resources.files("krepis").joinpath(PRICES).read_text(encoding="utf-8")
    return parse(path or "the installed prices", text, PricingDocument)


def _latest(path: Optional[Path]) -> PricingDocument:
    if path:
        return parse(path, read_text(path), PricingDocument)
    release = parse(_RELEASE_URL, fetch_text(_RELEASE_URL), _Release, "json")
    url = _TAG_URL.format(version=release.info.version)
    return parse(url, fetch_text(url), PricingDocument)


def check(ledger: Ledger, installed_path: Optional[Path], latest_path: Optional[Path]) -> None:
    installed, latest = _installed(installed_path).rates(), _latest(latest_path).rates()
    for key in sorted({*installed, *latest}):
        item = f"{key[0]} {key[1]} from {key[2]}"
        ledger.owe(item)
        ours, theirs = installed.get(key), latest.get(key)
        if ours is None or theirs is None:
            _ = ledger.expect(item, False, f"{item}: only the {'latest release' if ours is None else 'installed package'} has it")
            continue
        for field in type(ours).model_fields:
            mine, released = cast(object, getattr(ours, field)), cast(object, getattr(theirs, field))
            _ = ledger.expect(item, mine == released, f"{item}: {field} is {mine}, the latest release has {released}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compare installed prices with the latest release.")
    parser.add_argument("--installed", type=Path)
    parser.add_argument("--latest", type=Path)
    args = parser.parse_args(argv)
    return run_check(
        "prices",
        lambda ledger: check(ledger, cast("Optional[Path]", args.installed), cast("Optional[Path]", args.latest)),
    )


if __name__ == "__main__":
    start_logging("krepis.check_installed_price_card_drift")
    raise SystemExit(main())
