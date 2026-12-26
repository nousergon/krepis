"""Regression coverage for grounded helper placement."""


def test_review_placement_order_613_860b86f1() -> None:
    """Keep the provider helpers immediately before their grounded caller."""
    import ast
    import inspect

    from krepis.llm import LLMClient

    tree = ast.parse(inspect.getsource(LLMClient))
    client = tree.body[0]
    assert isinstance(client, ast.ClassDef)
    methods = [node.name for node in client.body if isinstance(node, ast.FunctionDef)]
    caller = methods.index("complete_grounded")
    assert methods[caller - 2:caller] == ["_grounded_anthropic", "_grounded_openrouter"]


