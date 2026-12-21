"""Static checks used to validate a callsite registry."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence


def check_necessity_ratchet(
    callsites: Sequence[Mapping[str, object]],
    baseline: frozenset[str],
) -> list[str]:
    """Only grandfathered active rows may omit a necessity record."""
    unrecorded = {
        str(row["id"])
        for row in callsites
        if row.get("status", "active") == "active" and "inference_necessity" not in row
    }
    return [
        f"new active row {identifier} has no inference_necessity record; add one "
        "(justified, not_applicable with reason, or unresolved with a tracking_issue)"
        for identifier in sorted(unrecorded - baseline)
    ] + [
        f"baseline entry {identifier} is stale; delete it (the baseline only shrinks)"
        for identifier in sorted(baseline - unrecorded)
    ]


def _literal(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def emitted_callsite_ids(source: str) -> list[tuple[str, int]]:
    """Collect literal callsite IDs and their line numbers from Python syntax."""
    found: list[tuple[str, int]] = []

    def append(value: ast.expr | None, line: int) -> None:
        literal = _literal(value)
        if literal is not None:
            found.append((literal, line))

    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            for keyword in node.keywords:
                if keyword.arg == "callsite_id":
                    append(keyword.value, keyword.value.lineno)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            args = node.args
            positional = args.posonlyargs + args.args
            defaults = zip(
                positional[len(positional) - len(args.defaults) :], args.defaults
            )
            for arg, default in defaults:
                if arg.arg == "callsite_id":
                    append(default, default.lineno)
            for arg, default in zip(args.kwonlyargs, args.kw_defaults):
                if arg.arg == "callsite_id" and default is not None:
                    append(default, default.lineno)
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if _literal(key) == "callsite_id":
                    append(value, value.lineno)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(
                isinstance(target, ast.Name) and target.id.endswith("CALLSITE_ID")
                for target in targets
            ):
                append(node.value, node.lineno)
    return found
