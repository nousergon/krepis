"""Let a module declare the S3 prefixes it uses, so that callers can grant them.

A test that compares a repository's IAM grants with its own S3 calls does not see the
prefixes that an imported library writes. A krepis module that uses S3 therefore
declares them in :data:`ATTRIBUTE`, and such a test asks :func:`prefixes_for`.

There are three kinds of declaration:

- :func:`literal`: a fixed top-level prefix.
- :func:`from_env_var`: the prefix is in an environment variable.
- :func:`caller_supplied`: the caller chooses bucket and prefix. It adds no prefix, but
  it says that the module was considered.

``tests/test_s3_surface.py`` fails for a module that writes to S3 without a declaration.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from types import ModuleType
from typing import Final, Iterable, Mapping, TypeGuard

__all__ = [
    "ATTRIBUTE",
    "KIND_CALLER_SUPPLIED",
    "KIND_ENV",
    "KIND_LITERAL",
    "MODE_READ",
    "MODE_READWRITE",
    "SurfaceEntry",
    "caller_supplied",
    "declarations_for",
    "from_env_var",
    "literal",
    "module_declares_surface",
    "prefixes_for",
    "widest_mode",
]

#: Module attribute that holds the declaration.
ATTRIBUTE: Final[str] = "S3_SURFACE"

KIND_LITERAL: Final[str] = "literal"
KIND_ENV: Final[str] = "env"
KIND_CALLER_SUPPLIED: Final[str] = "caller_supplied"

MODE_READ: Final[str] = "read"
MODE_READWRITE: Final[str] = "readwrite"

_KINDS: Final[frozenset[str]] = frozenset(
    {KIND_LITERAL, KIND_ENV, KIND_CALLER_SUPPLIED}
)
_MODES: Final[frozenset[str]] = frozenset({MODE_READ, MODE_READWRITE})


@dataclass(frozen=True)
class SurfaceEntry:
    """One declared prefix, or the reason why there is none.

    Attributes:
        kind: One of the ``KIND_*`` constants.
        mode: :data:`MODE_READ` or :data:`MODE_READWRITE`.
        prefix: For :data:`KIND_LITERAL`: the first path segment only, because
            grants are written for top-level prefixes.
        variable: For :data:`KIND_ENV`: the environment variable.
        reason: For :data:`KIND_CALLER_SUPPLIED`: why there is no prefix.
            Required, so that it cannot be an oversight.

    Raises ``ValueError`` for an invalid or incomplete entry.
    """

    kind: str
    mode: str = MODE_READWRITE
    prefix: str = ""
    variable: str = ""
    reason: str = ""

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(
                "SurfaceEntry.kind must be one of "
                + ", ".join(sorted(_KINDS))
                + f"; got {self.kind!r}"
            )
        if self.mode not in _MODES:
            raise ValueError(
                "SurfaceEntry.mode must be one of "
                + ", ".join(sorted(_MODES))
                + f"; got {self.mode!r}"
            )
        if self.kind == KIND_LITERAL:
            if not self.prefix:
                raise ValueError("a literal SurfaceEntry requires a prefix")
            if "/" in self.prefix:
                raise ValueError(
                    f"declare the TOP-LEVEL prefix only; got {self.prefix!r}. "
                    "IAM grants are written per top-level namespace and a "
                    "deeper path cannot match the consumer contract."
                )
        if self.kind == KIND_ENV and not self.variable:
            raise ValueError("an env SurfaceEntry requires a variable name")
        if self.kind == KIND_CALLER_SUPPLIED and not self.reason:
            raise ValueError(
                "a caller_supplied SurfaceEntry requires a reason — "
                "'nothing to declare' and 'nobody considered it' must not "
                "share a shape"
            )


def literal(prefix: str, mode: str = MODE_READWRITE) -> SurfaceEntry:
    """Declare a fixed top-level prefix this module reads or writes."""
    return SurfaceEntry(kind=KIND_LITERAL, prefix=prefix, mode=mode)


def from_env_var(name: str, mode: str = MODE_READWRITE) -> SurfaceEntry:
    """Declare that the prefix is named by the environment variable ``name``."""
    return SurfaceEntry(kind=KIND_ENV, variable=name, mode=mode)


def caller_supplied(reason: str, mode: str = MODE_READWRITE) -> SurfaceEntry:
    """Declare that the caller chooses the bucket and prefix, not this module."""
    return SurfaceEntry(kind=KIND_CALLER_SUPPLIED, reason=reason, mode=mode)


def widest_mode(left: str, right: str) -> str:
    """Return the mode that satisfies both."""
    return MODE_READWRITE if MODE_READWRITE in (left, right) else MODE_READ


def _top_segment(value: str) -> str:
    """Top-level segment of a prefix value (``'a/b' -> 'a'``)."""
    return value.strip().strip("/").split("/", 1)[0]


def _import(module: str) -> ModuleType:
    dotted = module if module.startswith("krepis") else f"krepis.{module}"
    try:
        return importlib.import_module(dotted)
    except ImportError as exc:  # fail loud: see the module docstring
        raise ImportError(
            f"krepis.s3_surface: cannot import {dotted!r} to read its declared "
            "S3 surface. Answering 'no prefixes' for an unimportable module "
            "would render a broken scan as a clean bill of health."
        ) from exc


def _is_sequence(value: object) -> TypeGuard[tuple[object, ...] | list[object]]:
    """``value`` is a ``tuple`` or ``list`` of items of unknown type.

    A ``TypeGuard`` states the container's item type as ``object``, which is
    what an unknown element would otherwise widen to. A bare string or bytes
    reads as one entry per character, so it is excluded.
    """
    return isinstance(value, (tuple, list))


def _is_entry(value: object) -> TypeGuard[SurfaceEntry]:
    """``value`` is a :class:`SurfaceEntry`."""
    return isinstance(value, SurfaceEntry)


def _as_entries(value: object) -> "list[object]":
    """The items of a ``tuple`` or ``list``, each typed ``object``."""
    if not _is_sequence(value):
        raise TypeError(
            f"a {ATTRIBUTE} declaration must be a tuple of SurfaceEntry; "
            f"got {type(value).__name__!r}"
        )
    entries: "list[object]" = []
    for item in value:
        entries.append(item)
    return entries


def _entries_of(module: ModuleType) -> tuple[SurfaceEntry, ...]:
    """The declarations ``module`` carries, as a tuple of :class:`SurfaceEntry`.

    The attribute is outside the type system, so it is read as ``object`` and
    narrowed to what a declaration must be: a tuple or list of entries. A module
    that declares nothing, or declares ``None``, declares no prefixes.
    """
    declared: object = getattr(module, ATTRIBUTE, None)
    if declared is None:
        return ()
    entries: "list[SurfaceEntry]" = []
    for item in _as_entries(declared):
        if not _is_entry(item):
            raise TypeError(
                f"{module.__name__}.{ATTRIBUTE} must contain SurfaceEntry "
                f"values; got {type(item).__name__!r}"
            )
        entries.append(item)
    return tuple(entries)


def declarations_for(modules: Iterable[str]) -> dict[str, tuple[SurfaceEntry, ...]]:
    """Return ``{module_name: entries}`` for the named modules.

    A bare name means a module of ``krepis``. A module without a declaration maps
    to an empty tuple. Raises ``ImportError`` for a module that cannot be
    imported, so that a typo does not read as "no prefixes".
    """
    out: dict[str, tuple[SurfaceEntry, ...]] = {}
    for name in modules:
        mod = _import(name)
        out[mod.__name__] = _entries_of(mod)
    return out


def prefixes_for(
    modules: Iterable[str],
    *,
    environment: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return ``{top_level_prefix: mode}`` for everything that ``modules`` declare.

    Args:
        modules: krepis module names, bare (``"cost_sink"``) or dotted.
        environment: Values for the declarations that name a variable. Pass the
            configuration of the deployed program; this process's own environment
            is never read. A variable that is missing or blank adds no prefix.

    A prefix declared twice gets the wider mode. Raises ``ImportError`` like
    :func:`declarations_for`.
    """
    configured: Mapping[str, str] = environment if environment is not None else {}
    resolved: dict[str, str] = {}
    for entries in declarations_for(modules).values():
        for entry in entries:
            if entry.kind == KIND_LITERAL:
                prefix = entry.prefix
            elif entry.kind == KIND_ENV:
                prefix = _top_segment(configured.get(entry.variable, "") or "")
            else:
                continue
            if not prefix:
                continue
            resolved[prefix] = (
                widest_mode(resolved[prefix], entry.mode)
                if prefix in resolved
                else entry.mode
            )
    return resolved


def module_declares_surface(module: str) -> bool:
    """Return True if ``module`` has a non-empty declaration."""
    return bool(_entries_of(_import(module)))
