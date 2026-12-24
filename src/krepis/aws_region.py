"""The AWS region for every boto3 client in krepis.

A bare ``boto3.client("cloudwatch")`` raises ``NoRegionError`` where neither the
environment nor a profile names a region, for example in a command run through SSM.
S3 mostly works without one, which hides the problem. Pass
``region_name=resolve_region()`` instead.
"""

from __future__ import annotations

import logging
import os
from typing import Final, Protocol, cast

logger = logging.getLogger(__name__)

#: Used when nothing else names a region.
DEFAULT_REGION: Final[str] = "us-east-1"

#: Short, so that a machine outside EC2 does not wait.
_IMDS_TIMEOUT_SECONDS: Final[float] = 1.0


class _RegionSession(Protocol):
    def get_config_variable(self, logical_name: str) -> str | None: ...


class _SessionModule(Protocol):
    def get_session(self) -> _RegionSession: ...


class _RegionFetcher(Protocol):
    def retrieve_region(self) -> str | None: ...


class _RegionFetcherFactory(Protocol):
    def __call__(self, *, timeout: float, num_attempts: int) -> _RegionFetcher: ...


def _from_botocore_session() -> str | None:
    try:
        import botocore.session  # pyright: ignore[reportMissingTypeStubs]  # botocore ships no stubs
    except ImportError:  # pragma: no cover - botocore ships with boto3
        return None
    try:
        # Botocore is untyped; describe only the region lookup surface we use.
        session_module = cast(_SessionModule, botocore.session)
        return session_module.get_session().get_config_variable("region")
    except Exception:  # noqa: BLE001 - config resolution is best-effort
        logger.debug("aws_region: botocore session region lookup failed", exc_info=True)
        return None


def _from_imds() -> str | None:
    try:
        from botocore.utils import InstanceMetadataRegionFetcher  # pyright: ignore[reportMissingTypeStubs]  # botocore ships no stubs
    except ImportError:  # pragma: no cover - botocore ships with boto3
        return None
    try:
        # The untyped constructor accepts a fractional timeout at runtime.
        fetcher_factory = cast(_RegionFetcherFactory, InstanceMetadataRegionFetcher)
        region = fetcher_factory(
            timeout=_IMDS_TIMEOUT_SECONDS, num_attempts=1
        ).retrieve_region()
        return region or None
    except Exception:  # noqa: BLE001 - IMDS unreachable off-EC2 is routine
        logger.debug("aws_region: IMDS region lookup failed", exc_info=True)
        return None


def resolve_region() -> str:
    """Return a region. Never empty, never raises.

    Order: ``AWS_REGION``, ``AWS_DEFAULT_REGION``, the botocore session's
    configuration, the EC2 instance metadata service, :data:`DEFAULT_REGION`.
    """
    env_region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    if env_region:
        return env_region

    session_region = _from_botocore_session()
    if session_region:
        return session_region

    imds_region = _from_imds()
    if imds_region:
        return imds_region

    return DEFAULT_REGION
