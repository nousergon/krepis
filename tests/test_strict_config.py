"""A repeated key is refused at any depth, and nothing else is read differently."""
from __future__ import annotations

import json

import pytest
import yaml

from krepis.strict_config import json_document, yaml_document


@pytest.mark.parametrize("text", [
    "hidden-value: 1\nhidden-value: 2",
    "a: {b: [{hidden-value: x, c: 1, hidden-value: null}]}",
    "1: hidden-value\n0x1: b",
    "yes: hidden-value\ntrue: b",
    "'a': hidden-value\n? a\n: b",
    "base: &b {x: hidden-value}\nuse:\n  <<: *b\n  y: 1\n  <<: *b",
])
def test_a_repeated_yaml_key_is_refused_by_line_only(text):
    with pytest.raises(yaml.YAMLError) as caught:
        yaml_document(text)
    assert caught.value.problem == "a mapping repeats a key"
    assert caught.value.problem_mark is not None
    assert "hidden-value" not in caught.value.problem


@pytest.mark.parametrize("text", [
    "", "a: 1\nb: {a: 2}\nc: [1, {a: 3}]", "1: a\n'1': b",
    "base: &b {x: 1, y: 2}\nuse: &u {<<: *b, x: 3}\nagain: {<<: [*u, *b], y: 4}\nalias: *u",
    "when: 2030-01-01\nset: !!set {a, b}",
])
def test_every_other_document_reads_as_with_safe_load(text):
    assert yaml_document(text) == yaml.safe_load(text)


@pytest.mark.parametrize("text", ["!!python/object/apply:os.getcwd []", "? [1, 2]\n: x", "!!python/name:os.getcwd x: 1"])
def test_what_safe_load_refuses_is_refused(text):
    with pytest.raises(yaml.YAMLError):
        yaml_document(text)


@pytest.mark.parametrize("text", ['{"hidden-value": 1, "hidden-value": 1}', '[{"a": {"b": 1, "b": 2}}]', '{"a": NaN}', "{"])
def test_repeated_keys_and_numbers_json_lacks_are_refused(text):
    with pytest.raises(ValueError) as caught:
        json_document(text)
    assert "hidden-value" not in str(caught.value)


def test_a_json_document_reads_as_with_json_loads():
    text = '{"a": [1, 2.5, null, {"a": "b"}]}'
    assert json_document(text) == json.loads(text)
