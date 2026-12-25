"""The shortest prompt prefix that each model can cache.

Below its model's minimum, a ``cache_control`` marker caches nothing, gives no error and
uses one of the four markers of a request. Never infer a minimum from a similar model: a
newer or larger one can have a higher or lower value.

    verdict = clears_cache_minimum("claude-haiku-4-5", prefix_tokens)
    if verdict is True:
        block["cache_control"] = {"type": "ephemeral"}
    elif verdict is None:
        ...  # unknown model: decide explicitly
"""
from __future__ import annotations

from functools import lru_cache
from importlib import resources
from typing import cast

import yaml

# Read through importlib.resources, so that it also works in a zipped install.
_MINIMUMS_RESOURCE = "cache_minimums.yaml"


class CacheMinimumLookupError(LookupError):
    """The model has no published minimum."""


@lru_cache(maxsize=1)
def _load() -> dict[str, int]:
    with resources.files("krepis").joinpath(_MINIMUMS_RESOURCE).open(
        "r", encoding="utf-8"
    ) as fh:
        # The packaged YAML has a string-keyed top-level mapping.
        raw = cast("dict[str, object]", yaml.safe_load(fh))
    minimums: object = (raw or {}).get("minimums") or {}
    if not isinstance(minimums, dict) or not minimums:
        raise ValueError(
            f"krepis/{_MINIMUMS_RESOURCE} carries no 'minimums' mapping — refusing to "
            "return an empty table, which would silently read as 'no model "
            "has a minimum' and disable every below-threshold guard"
        )
    return {str(k): int(v) for k, v in cast("dict[object, int]", minimums).items()}


def known_models() -> tuple[str, ...]:
    """Return every model id with a published minimum, longest first.

    :func:`cache_minimum` relies on the order for its prefix match.
    """
    return tuple(sorted(_load(), key=len, reverse=True))


def cache_minimum(model: str | None) -> int | None:
    """Return the minimum number of tokens for ``model``, or ``None``.

    Tries the exact id, then the longest known prefix, so that a dated snapshot
    finds its family. ``None`` means "not published" and never zero.
    """
    if not model:
        return None
    table = _load()
    exact = table.get(model)
    if exact is not None:
        return exact
    for known in known_models():
        if model.startswith(known):
            return table[known]
    return None


def require_cache_minimum(model: str | None) -> int:
    """Like :func:`cache_minimum`, but raise :exc:`CacheMinimumLookupError` for ``None``."""
    value = cache_minimum(model)
    if value is None:
        raise CacheMinimumLookupError(
            f"no published cache minimum for model {model!r}. If this is an "
            "automatic-prefix provider it needs no client marker at all; if "
            "it is a new explicit-breakpoint model, add it to "
            "krepis/cache_minimums.yaml with a doc link."
        )
    return value


def clears_cache_minimum(model: str | None, prefix_tokens: int) -> bool | None:
    """Return whether a prefix of ``prefix_tokens`` is long enough to cache.

    ``None`` for a model without a published minimum: either guess would fail
    without a visible error.
    """
    minimum = cache_minimum(model)
    if minimum is None:
        return None
    return prefix_tokens >= minimum
