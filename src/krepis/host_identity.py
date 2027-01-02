"""The proof of this host's AWS role, which a provider trades for a sign-in, so that no key is stored."""
from __future__ import annotations

from typing import Protocol, cast


class _Sts(Protocol):
    def get_web_identity_token(self, *, Audience: list[str], SigningAlgorithm: str, DurationSeconds: int) -> dict[str, str]: ...


def _sts() -> _Sts:
    import boto3  # pyright: ignore[reportMissingTypeStubs]
    from botocore.config import Config  # pyright: ignore[reportMissingTypeStubs]

    # A new session each time: one that found no credentials would go on without them.
    return cast(_Sts, boto3.Session().client("sts", config=Config(connect_timeout=5, read_timeout=5)))  # pyright: ignore[reportUnknownMemberType]


def proof(audience: str) -> str:
    """AWS's signed statement of this host's role, made out to *audience*."""
    # A proof may not outlive the credentials of the role, and a host gets new ones five minutes before the old ones end.
    return _sts().get_web_identity_token(Audience=[audience], SigningAlgorithm="RS256", DurationSeconds=300)["WebIdentityToken"]
