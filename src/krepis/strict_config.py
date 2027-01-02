"""YAML and JSON readers for config, refusing a mapping that repeats a key at any depth.

PyYAML and ``json`` keep the last of two equal keys, so a second one silently replaces a
setting before any schema sees it. Both formats leave that to the reader; here it is an error.
No message holds text from the document.
"""
from __future__ import annotations

import json
from typing import Any, NoReturn, TypeVar, cast

import yaml
from pydantic import BeforeValidator
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode, Node, ScalarNode

T = TypeVar("T")


def _filled(value: T) -> T:
    if value is None:
        raise ValueError("leave this setting out or give it a value")
    return value


#: An optional setting that is present but blank is a cut-off file, not a choice.
Filled = BeforeValidator(_filled)


class _Loader(yaml.SafeLoader):
    """Checked as the document is read: later, a merge (``<<``) puts the keys it overrides beside its own."""

    def compose_mapping_node(self, anchor: dict[Any, Node]) -> MappingNode:  # pyright: ignore[reportExplicitAny] - as PyYAML's stub has it
        node = super().compose_mapping_node(anchor)
        seen: set[object] = set()
        for key_node, _ in cast("list[tuple[Node, Node]]", node.value):
            if not isinstance(key_node, ScalarNode):  # PyYAML refuses it when it builds the mapping.
                continue
            merge = key_node.tag == "tag:yaml.org,2002:merge"
            key = "<<" if merge else cast(object, self.construct_object(key_node))  # pyright: ignore[reportUnknownMemberType]
            if key in seen:
                raise ConstructorError(None, None, "a mapping repeats a key", key_node.start_mark)
            seen.add(key)
        return node


def yaml_document(text: str) -> object:
    """``yaml.safe_load``, or ``yaml.YAMLError`` with the line of a repeated key."""
    return cast(object, yaml.load(text, Loader=_Loader))  # noqa: S506 - a SafeLoader


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    mapping = dict(pairs)
    if len(mapping) != len(pairs):
        raise ValueError("an object repeats a key")
    return mapping


def _not_json(_token: str) -> NoReturn:
    raise ValueError("NaN and Infinity are not JSON")


def json_document(text: str) -> object:
    """``json.loads``, or ``ValueError`` for a repeated key and for the numbers JSON does not have."""
    return cast(object, json.loads(text, object_pairs_hook=_unique, parse_constant=_not_json))
