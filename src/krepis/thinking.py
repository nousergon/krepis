"""Thinking levels: the one translation from a named level to provider parameters.

Every model reasons differently, and each provider spells the control
differently: Gemini takes a ``thinking_level``, Anthropic an adaptive
``thinking`` block plus an ``output_config.effort``, DeepSeek and xAI a
``reasoning_effort``, Zhipu a ``thinking.type``. The model registry declares,
per entry, the ordered levels the model accepts and the request-body fields
each level sends::

    thinking:
      wire: openai                # the wire the fields below are written for
      default: medium             # what the model does when no level is sent
      levels: [minimal, low, medium, high]
      params:                     # top-level request-body fields per level
        low: {reasoning_effort: low}
        ...
      source: https://...         # the provider page the mapping was read from

or ``thinking: unknown`` when nobody has confirmed the mapping from the
provider's own documentation. A caller names a level; :func:`select` checks it
against the declaration and returns the fields to merge into the request body.
Nothing else in krepis maps a level to a parameter.

A caller that names no level gets the router's default, :data:`ROUTER_DEFAULT`
(``medium``, Brian 2026-12-09), on every model that declares levels:
:func:`router_level` chooses it in this one place, and a model that declares
no ``medium`` gets its nearest declared level (see :func:`router_level`). A
model declared ``unknown`` has no mapping to send, so it gets nothing.

The registry's ``default`` field documents what the PROVIDER does when no
level is sent; the router never chooses it for a caller. A caller asks for
it by passing :data:`DEFAULT`, which is accepted for every model, declared or
not: it sends nothing, so the request is exactly what it was before levels
existed, and it records the declared default level's name (or ``default``
when the model is ``unknown``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple, cast

__all__ = [
    "DEFAULT",
    "ROUTER_DEFAULT",
    "UNKNOWN",
    "WIRES",
    "REASONS",
    "ThinkingLevelError",
    "Declared",
    "parse",
    "router_level",
    "select",
]

#: The level every caller may pass: send nothing, use the provider's own default.
DEFAULT = "default"
#: The level a caller that names none gets, on every model that declares levels.
ROUTER_DEFAULT = "medium"
#: Common level names from least to most reasoning, for choosing the declared
#: level nearest :data:`ROUTER_DEFAULT` on a model that lacks it. ``off`` is
#: not a depth of thinking, so it is never chosen in its place.
_SCALE = ("minimal", "low", "medium", "high", "xhigh", "max")
#: The registry value for a model whose mapping is not confirmed.
UNKNOWN = "unknown"
#: Wires a mapping can be written for (``krepis.router.WIRE_FORMATS``).
WIRES = ("openai", "anthropic")

#: Every reason :class:`ThinkingLevelError` can carry.
REASONS = (
    "thinking_unknown_for_model",
    "thinking_level_not_declared",
    "thinking_wire_mismatch",
    "thinking_not_per_model",
    "thinking_declaration_invalid",
)


class ThinkingLevelError(ValueError):
    """A requested thinking level cannot be sent. ``reason`` is one of :data:`REASONS`."""

    def __init__(self, reason: str, message: str) -> None:
        if reason not in REASONS:
            raise ValueError(f"unknown thinking refusal reason {reason!r}")
        super().__init__(f"{reason}: {message}")
        self.reason = reason


@dataclass(frozen=True)
class Declared:
    """One registry entry's parsed ``thinking`` block."""

    wire: str
    default: str
    levels: Tuple[str, ...]
    params: Mapping[str, Mapping[str, object]]
    source: str

    def as_dict(self) -> Dict[str, object]:
        """The block as the resolve contract carries it."""
        return {
            "wire": self.wire,
            "default": self.default,
            "levels": list(self.levels),
            "params": {name: dict(self.params[name]) for name in self.levels},
            "source": self.source,
        }


def _invalid(owner: str, why: str) -> ThinkingLevelError:
    return ThinkingLevelError(
        "thinking_declaration_invalid", f"{owner}: thinking block {why}"
    )


def parse(raw: object, *, owner: str = "registry entry") -> Optional[Declared]:
    """Parse a registry ``thinking`` value. ``None`` for ``unknown`` or absent.

    Absent and ``unknown`` mean the same thing to a caller (only ``default``
    may be passed); the registry validator is what requires every active
    entry to say one or the other. A malformed block raises: a mapping that
    cannot be read is never treated as "send nothing".
    """
    if raw is None or raw == UNKNOWN:
        return None
    if not isinstance(raw, Mapping):
        raise _invalid(owner, f"must be a mapping or {UNKNOWN!r}")
    block = cast("Mapping[str, object]", raw)
    keys = set(block)
    if keys != {"wire", "default", "levels", "params", "source"}:
        raise _invalid(owner, f"needs exactly wire, default, levels, params, source; got {sorted(keys)}")
    wire, default, levels_raw, params_raw, source = (
        block["wire"], block["default"], block["levels"], block["params"], block["source"],
    )
    if not isinstance(wire, str) or wire not in WIRES:
        raise _invalid(owner, f"wire must be one of {list(WIRES)}")
    if not isinstance(levels_raw, list) or not levels_raw:
        raise _invalid(owner, "levels must be a nonempty list")
    levels: List[str] = []
    for item in cast("List[object]", levels_raw):
        if not isinstance(item, str) or not item or item in (DEFAULT, UNKNOWN) or item in levels:
            raise _invalid(owner, f"level {item!r} is empty, reserved or repeated")
        levels.append(item)
    if not isinstance(default, str) or default not in levels:
        raise _invalid(owner, f"default {default!r} is not one of its levels")
    if not isinstance(params_raw, Mapping):
        raise _invalid(owner, "params must map exactly its levels")
    by_level = cast("Mapping[object, object]", params_raw)
    if set(by_level) != set(levels):
        raise _invalid(owner, "params must map exactly its levels")
    params: Dict[str, Mapping[str, object]] = {}
    for name in levels:
        fields = by_level[name]
        if not isinstance(fields, Mapping):
            raise _invalid(owner, f"params[{name!r}] must be a mapping of request-body fields")
        params[name] = dict(cast("Mapping[str, object]", fields))
    if not isinstance(source, str) or not source.startswith("https://"):
        raise _invalid(owner, "source must be the https URL the mapping was read from")
    return Declared(wire=wire, default=default, levels=tuple(levels), params=params, source=source)


def router_level(declared: Declared) -> str:
    """The level a caller that names none gets on *declared*.

    :data:`ROUTER_DEFAULT` when the model declares it. Otherwise the declared
    level nearest it on the common scale, the deeper one on a tie (DeepSeek's
    ``[off, low, high, max]`` gets ``high``), so a model never reasons less
    than asked for by default. A model whose only thinking levels are off the
    scale (Zhipu's ``[off, on]``) gets its first level other than ``off``.
    """
    levels = declared.levels
    if ROUTER_DEFAULT in levels:
        return ROUTER_DEFAULT
    thinking = [name for name in levels if name != "off"] or list(levels)
    scaled = [name for name in thinking if name in _SCALE]
    if not scaled:
        return thinking[0]
    target = _SCALE.index(ROUTER_DEFAULT)
    return min(scaled, key=lambda name: (abs(_SCALE.index(name) - target), -_SCALE.index(name)))


def select(
    declared: Optional[Declared],
    level: Optional[str],
    *,
    wire: str,
    model: str = "model",
) -> Tuple[str, Dict[str, object]]:
    """Return ``(recorded level, request-body fields)`` for *level* on a model.

    *level* ``None`` is the router's default, :func:`router_level`, on a
    declared model, and nothing on an ``unknown`` one; a declaration written
    for another wire than *wire* also sends nothing for ``None``, because the
    caller chose no level to refuse. :data:`DEFAULT` sends nothing. Any other
    level must be declared, and the declaration must be written for *wire*:
    fields written for the OpenAI chat wire mean nothing in an Anthropic
    Messages body.
    """
    if level is None:
        if declared is None or wire != declared.wire:
            return DEFAULT, {}
        level = router_level(declared)
    if level == DEFAULT:
        return (declared.default if declared is not None else DEFAULT), {}
    if declared is None:
        raise ThinkingLevelError(
            "thinking_unknown_for_model",
            f"{model} declares no thinking levels (registry `thinking: unknown`); "
            f"only {DEFAULT!r} may be passed, got {level!r}",
        )
    if level not in declared.levels:
        raise ThinkingLevelError(
            "thinking_level_not_declared",
            f"{model} declares levels {list(declared.levels)}; got {level!r}",
        )
    if wire != declared.wire:
        raise ThinkingLevelError(
            "thinking_wire_mismatch",
            f"{model} declares its levels for the {declared.wire} wire; this call speaks {wire}",
        )
    return level, {key: value for key, value in declared.params[level].items()}
