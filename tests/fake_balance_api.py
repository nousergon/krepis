"""Fake credential store and balance endpoints for provider-balance parity."""

from __future__ import annotations

import io
import json
from collections.abc import Callable

BALANCES: dict[str, object] = {
    "https://balance.example/alpha": {"data": {"credits": 50}},
    "https://balance.example/beta": {"total": 120, "used": 40},
}


class _SSM:
    def get_parameter(self, *, Name: str, WithDecryption: bool) -> dict[str, dict[str, str]]:  # noqa: N803
        return {"Parameter": {"Value": "fixture"}}


def install(setattr_: Callable[[object, str, object], None]) -> None:
    """Point boto3's SSM client and urllib at the fakes above."""
    import urllib.request

    import boto3

    setattr_(boto3, "client", lambda *_args, **_kwargs: _SSM())
    setattr_(
        urllib.request, "urlopen",
        lambda request, **_kwargs: io.BytesIO(json.dumps(BALANCES[request.full_url]).encode()),
    )
