"""Is this process part of a pipeline rehearsal, and where do its records go?

A rehearsal is a full run of a scheduled pipeline, started by hand to prove that it
works. It must not write the records of the scheduled run.

A process is a rehearsal when its execution name starts with
:data:`REHEARSAL_PREFIX`. Without one, ``RUN_TOKEN`` (set by
:mod:`krepis.ssm_log_capture`) decides first: a token that names a rehearsal keeps
its name, and only then does ``AE_PIPELINE_ROLE=rehearsal`` give a name, the
:data:`UNNAMED_TOKEN`, to a run whose execution has another name.

:func:`namespaced_key` moves a record under ``.rehearsal/<token>/`` inside its own
top-level prefix. Readers of the live record do not see it there, and a role that can
write the live record can also write the copy.

Nothing here does I/O.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import Final, Optional

#: Execution-name prefix of a pipeline rehearsal.
REHEARSAL_PREFIX: Final[str] = "rehearsal-"
#: Env var :mod:`krepis.ssm_log_capture` sets to the execution name.
RUN_TOKEN_ENV: Final[str] = "RUN_TOKEN"  # noqa: S105 — an env var NAME, not a secret
#: Explicit override for a hand-launched rehearsal process.
PIPELINE_ROLE_ENV: Final[str] = "AE_PIPELINE_ROLE"
#: Token used when ``AE_PIPELINE_ROLE=rehearsal`` is set and ``RUN_TOKEN`` names no rehearsal.
UNNAMED_TOKEN: Final[str] = "rehearsal-unnamed"
#: Path segment a rehearsal's records sit under, below their own prefix.
NAMESPACE_SEGMENT: Final[str] = ".rehearsal"

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


def _name_from(value: Optional[str]) -> str:
    """The execution name inside ``value``: a bare name or an execution ARN."""
    text = (value or "").strip()
    if text.startswith("arn:"):
        text = text.rsplit(":", 1)[-1]
    return text


def rehearsal_token(
    execution_name: Optional[str] = None,
    *,
    env: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Return the rehearsal's execution name, or ``None`` if this is not one.

    ``execution_name`` is a name or an execution ARN. When it is given,
    ``RUN_TOKEN`` and ``AE_PIPELINE_ROLE`` are not looked at. Without it, a
    ``RUN_TOKEN`` that names a rehearsal gives that name; otherwise
    ``AE_PIPELINE_ROLE=rehearsal`` gives :data:`UNNAMED_TOKEN`, so a run started
    under another name can never write a live record. The result is safe as one
    S3 path segment.
    """
    env = os.environ if env is None else env
    name = _name_from(execution_name)
    if not name:
        name = _name_from(env.get(RUN_TOKEN_ENV))
        if not name.startswith(REHEARSAL_PREFIX):
            if (env.get(PIPELINE_ROLE_ENV) or "").strip().lower() != "rehearsal":
                return None
            return UNNAMED_TOKEN
    if not name.startswith(REHEARSAL_PREFIX):
        return None
    return _UNSAFE.sub("", name) or UNNAMED_TOKEN


def is_rehearsal(
    execution_name: Optional[str] = None,
    *,
    env: Optional[Mapping[str, str]] = None,
) -> bool:
    """True when :func:`rehearsal_token` names a rehearsal."""
    return rehearsal_token(execution_name, env=env) is not None


def namespaced_key(key: str, token: Optional[str]) -> str:
    """Return the key of a rehearsal's copy, or ``key`` when ``token`` is None.

    ``a/b.json`` becomes ``a/.rehearsal/<token>/b.json``. A key without a ``/``
    gets the segment in front.
    """
    if not token:
        return key
    head, sep, rest = key.partition("/")
    if not sep:
        return f"{NAMESPACE_SEGMENT}/{token}/{key}"
    return f"{head}/{NAMESPACE_SEGMENT}/{token}/{rest}"


__all__ = [
    "NAMESPACE_SEGMENT",
    "PIPELINE_ROLE_ENV",
    "REHEARSAL_PREFIX",
    "RUN_TOKEN_ENV",
    "UNNAMED_TOKEN",
    "is_rehearsal",
    "namespaced_key",
    "rehearsal_token",
]
