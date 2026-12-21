from __future__ import annotations

from krepis.validate_llm_callsite_registry import (
    check_necessity_ratchet,
    emitted_callsite_ids,
)


def test_necessity_ratchet_rejects_new_omissions_and_stale_baseline_ids() -> None:
    rows = [
        {"id": "new"},
        {"id": "grandfathered", "status": "active"},
        {"id": "documented", "status": "active", "inference_necessity": {}},
        {"id": "retired", "status": "retired"},
    ]
    errors = check_necessity_ratchet(rows, frozenset({"grandfathered", "vanished"}))
    assert [error.split()[3 if error.startswith("new") else 2] for error in errors] == [
        "new",
        "vanished",
    ]


def test_ast_audit_finds_literals_without_treating_dynamic_values_as_ids() -> None:
    source = '''"""call(callsite_id="only-an-example")"""
EXAMPLE_CALLSITE_ID = "assignment"
DECLARED_CALLSITE_ID: str
ANNOTATED_CALLSITE_ID: str = "annotation"
linked = attribute.CALLSITE_ID = "unrelated"
record = {"callsite_id": "dict", "other": "ignore", **dynamic}
def build(callsite_id="positional", unused=0, *, other=0):
    return call(callsite_id=resolve(), other=0)
async def scripted(*, other, callsite_id="keyword-default"):
    return call(callsite_id="keyword", **dynamic)
def required(*, callsite_id):
    pass
'''
    assert sorted(emitted_callsite_ids(source), key=lambda hit: hit[1]) == [
        ("assignment", 2),
        ("annotation", 4),
        ("dict", 6),
        ("positional", 7),
        ("keyword-default", 9),
        ("keyword", 10),
    ]
