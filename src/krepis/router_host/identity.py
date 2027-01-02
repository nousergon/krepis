"""The proof of this host's AWS role, for litellm.

litellm signs in to Anthropic with a proof of identity in place of a key: it trades the proof for a sign-in, keeps that, and
renews it when a call needs it. It asks Google, Azure and GitHub for their proofs, and not AWS. `proof` does that. litellm
calls it inside each exchange, so nothing here keeps a proof or a sign-in.
"""
from __future__ import annotations

from krepis import host_identity
from krepis.safe_errors import failure

from .serve import log
from .settings import AWS_PROOF


def proof(reference: str) -> str | None:
    """What litellm's own reader gives, and for `oidc/aws/<audience>` AWS's signed statement of this host's role."""
    if not reference.startswith(AWS_PROOF):
        from litellm.secret_managers.main import get_secret_str  # pyright: ignore[reportMissingTypeStubs]

        return get_secret_str(reference)
    try:
        return host_identity.proof(reference.removeprefix(AWS_PROOF))
    except Exception as error:
        log("prove_identity", "aws", "failed", reason=failure(error))  # litellm says only that it could not read one
        raise


def install() -> None:
    """litellm's engine takes a reader, but litellm makes the one that its calls use at its import. If a later litellm has
    another name for it, each call is refused with `Unsupported OIDC provider`, and the hourly probe of the models says so."""
    from litellm.llms.base_llm.auth.token_exchange import default_token_exchange_engine

    setattr(default_token_exchange_engine, "_assertion_reader", proof)
