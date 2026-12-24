"""Fetch one secret from the SSM parameter store, with the environment as fallback.

    from krepis.secrets import get_secret

    api_key = get_secret("ANTHROPIC_API_KEY")                # raises if absent
    opt_key = get_secret("DEBUG_TRACE_KEY", required=False)  # None if absent

Order: the per-process cache, SSM under :data:`SSM_PREFIX`, ``os.environ``,
``default``. ``ALPHA_ENGINE_SECRETS_SOURCE`` changes it: ``env`` never asks SSM, and
``ssm`` never reads the environment.

When SSM itself cannot be used (no boto3, no credentials, no network), the process
stops asking it, so that local work does not wait for repeated timeouts. A missing or
denied parameter does not do that: a role with few permissions is denied most
parameters, and the others must still resolve.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Final, Mapping, Protocol, cast

logger = logging.getLogger(__name__)

SSM_PREFIX: Final[str] = "/alpha-engine/"

#: Error codes that say something about one parameter and not about SSM.
_PER_PARAMETER_MISS_CODES: Final[frozenset[str]] = frozenset(
    {"ParameterNotFound", "AccessDeniedException", "ParameterVersionNotFound"}
)
SOURCE_TOGGLE_ENV: Final[str] = "ALPHA_ENGINE_SECRETS_SOURCE"

_cache: dict[str, str] = {}
_cache_lock = threading.Lock()
_ssm_unavailable = False


class _SSMClient(Protocol):
    """The one method this module calls on the untyped SSM client."""

    def get_parameter(
        self, *, Name: str, WithDecryption: bool
    ) -> Mapping[str, Mapping[str, str]]: ...


class SecretNotFoundError(LookupError):
    """Raised when a required secret is missing from both SSM and the environment."""


def get_secret(
    name: str,
    *,
    required: bool = True,
    default: str | None = None,
) -> str | None:
    """Return the secret ``name``.

    :param name: Name without the prefix, for example ``"POLYGON_API_KEY"``.
    :param required: Raise when the secret is absent and there is no ``default``.
    :param default: Returned when the secret is absent, also with ``required``.
    :raises SecretNotFoundError: The secret is required and absent.
    :raises ValueError: ``name`` is empty or contains a slash.
    """
    if not name:
        raise ValueError("secret name must be non-empty")
    if "/" in name:
        raise ValueError(
            f"secret name must not contain '/': got {name!r} "
            f"(the SSM_PREFIX is added automatically)"
        )

    with _cache_lock:
        cached = _cache.get(name)
    if cached is not None:
        return cached

    source = os.environ.get(SOURCE_TOGGLE_ENV, "auto").lower()
    if source not in ("auto", "env", "ssm"):
        logger.warning(
            "unknown %s=%r — falling back to 'auto'", SOURCE_TOGGLE_ENV, source
        )
        source = "auto"

    value: str | None = None

    if source in ("auto", "ssm"):
        value = _fetch_from_ssm(name)

    if value is None and source in ("auto", "env"):
        value = os.environ.get(name)

    if value is None:
        if default is not None:
            return default
        if required:
            raise SecretNotFoundError(
                f"secret {name!r} not found in cache, SSM ({SSM_PREFIX}{name}), "
                f"or environment (source={source!r})"
            )
        return None

    with _cache_lock:
        _cache[name] = value
    return value


def clear_cache() -> None:
    """Clear the cache and let the next lookup ask SSM again. For tests."""
    global _ssm_unavailable
    with _cache_lock:
        _cache.clear()
        _ssm_unavailable = False


def _fetch_from_ssm(name: str) -> str | None:
    """Read one parameter; ``None`` if it is absent or SSM cannot be used."""
    global _ssm_unavailable
    if _ssm_unavailable:
        return None

    try:
        import boto3  # pyright: ignore[reportMissingTypeStubs]  # boto3 ships no stubs
        from botocore.exceptions import BotoCoreError, ClientError  # pyright: ignore[reportMissingTypeStubs]  # ditto
    except ImportError:
        logger.debug("boto3 not installed — skipping SSM for %s", name)
        _ssm_unavailable = True
        return None

    from krepis.aws_region import resolve_region

    region = resolve_region()
    try:
        client = cast("_SSMClient", boto3.client("ssm", region_name=region))  # pyright: ignore[reportUnknownMemberType]  # untyped SDK
        resp = client.get_parameter(
            Name=f"{SSM_PREFIX}{name}",
            WithDecryption=True,
        )
        return resp["Parameter"]["Value"]
    except ClientError as e:
        response = cast("Mapping[str, Mapping[str, str]]", e.response)
        code = response.get("Error", {}).get("Code", "")
        if code in _PER_PARAMETER_MISS_CODES:
            # Do not stop asking SSM: the other secrets can still resolve.
            logger.debug("SSM miss for %s (%s)", name, code)
            return None
        logger.warning(
            "SSM read for %s failed (%s) — latching unavailable for this process",
            name,
            code or "unknown",
        )
        _ssm_unavailable = True
        return None
    except BotoCoreError as e:
        logger.warning(
            "SSM read for %s failed (%s) — latching unavailable for this process",
            name,
            type(e).__name__,
        )
        _ssm_unavailable = True
        return None
