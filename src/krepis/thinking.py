"""Translate a named thinking level into provider parameters.

Each provider spells the control of reasoning differently. The model registry declares,
per entry, the levels of the model and the request-body fields of each::

    thinking:
      wire: openai                # the wire the fields below are written for
      default: medium             # what the provider does when no level is sent
      levels: [minimal, low, medium, high]
      params:                     # top-level request-body fields per level
        low: {reasoning_effort: low}
        ...
      source: https://...         # the provider page the mapping was read from

or ``thinking: unknown`` when the mapping is not confirmed. :func:`select` checks a level
against the declaration and returns the fields to merge into the request body. Nothing
else in krepis maps a level to a parameter.

A caller that names no level gets :func:`router_level`. A caller that passes
:data:`DEFAULT` sends nothing and gets the provider's own behaviour.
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

#: Send nothing and use the provider's own default. Accepted for every model.
DEFAULT = "default"
#: The level of a caller that names none.
ROUTER_DEFAULT = "medium"
#: Common names from least to most reasoning. ``off`` is not one of them, so it is never
#: chosen as the nearest level.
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
    """Parse a registry ``thinking`` value; ``None`` for ``unknown`` or absent.

    Raises :class:`ThinkingLevelError` for a malformed block, so that it is never
    treated as "send nothing".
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
            raise _invalid(owner, "a level is empty, reserved or repeated")
        levels.append(item)
    if not isinstance(default, str) or default not in levels:
        raise _invalid(owner, "default is not one of its levels")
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
    """Return the level for a caller that names none.

    :data:`ROUTER_DEFAULT` if the model declares it, else the nearest declared
    level and on a tie the deeper one: ``[off, low, high, max]`` gives ``high``.
    If no level has a common name, the first one other than ``off``.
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
    """Return ``(recorded level, request-body fields)`` for ``level`` on a model.

    ``None`` means :func:`router_level`. It sends nothing when the model declares
    no levels or declares them for another wire. :data:`DEFAULT` always sends
    nothing.

    Raises :class:`ThinkingLevelError` for any other level that the model does not
    declare, or that it declares for another wire than ``wire``.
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
