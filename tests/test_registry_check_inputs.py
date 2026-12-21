"""Every CLI rejects inputs it could not measure."""

from __future__ import annotations

from collections.abc import Callable
from io import BytesIO
from urllib import request
from pathlib import Path
from typing import Optional

import pytest

from krepis import check_model_group_membership_drift, reconcile_llm_model_registry


def _membership(path: Path) -> int:
    return check_model_group_membership_drift.main(["--registry", str(path)])


def _reconciler(path: Path) -> int:
    fixtures = Path(__file__).parent / "fixtures" / "registry_cli"
    args = [
        "--registry", str(path), "--check",
        "--offline-litellm", str(fixtures / "litellm.json"),
        "--offline-openrouter", str(fixtures / "openrouter.json"),
    ]
    return _exit_status(reconcile_llm_model_registry.main, args)


def _exit_status(main: Callable[[list[str]], Optional[int]], argv: list[str]) -> int:
    try:
        return main(argv) or 0
    except SystemExit as exc:
        assert isinstance(exc.code, int)
        return exc.code


@pytest.mark.parametrize("run", [_membership, _reconciler])
@pytest.mark.parametrize(
    "content",
    [
        pytest.param(None, id="missing"),
        pytest.param(b"unreadable", id="unreadable"),
        pytest.param("", id="empty"),
        pytest.param("null", id="null"),
        pytest.param("{}", id="empty-mapping"),
        pytest.param("[]", id="wrong-top-level"),
        pytest.param('{"schema_version": 1, "models": [{"id": []}], "model_groups": {}}', id="wrong-field"),
        pytest.param("{:", id="unparseable"),
        pytest.param("schema_version: 1\nschema_version: 2\nmodels: []", id="duplicate-key"),
    ],
)
def test_unmeasurable_input(
    run: Callable[[Path], int],
    content: Optional[str | bytes],
    input_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if isinstance(content, bytes):
        _deny_read(input_path, monkeypatch)
    elif content is not None:
        input_path.write_text(content, encoding="utf-8")
    assert run(input_path) == 2
    diagnostic = capsys.readouterr().err.splitlines()
    assert len(diagnostic) == 1
    assert diagnostic[0].startswith(f"Unmeasurable: {input_path}: ")


@pytest.mark.parametrize(
    ("catalogue", "body"),
    [
        ("litellm", b"not JSON"),
        ("litellm", b'{"fixture":{},"fixture":{}}'),
        ("litellm", b'{"fixture":{"input_cost_per_token":NaN}}'),
        ("litellm", b'{"fixture": {"max_input_tokens": "wrong"}}'),
        ("openrouter", b'{"error": "not a catalogue"}'),
        ("openrouter", b'{"data": [{"id": false}]}'),
    ],
)
def test_unmeasurable_catalogue_response(
    catalogue: str,
    body: bytes,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixtures = Path(__file__).parent / "fixtures" / "registry_cli"
    args = ["--registry", str(fixtures / "registry.yaml"), "--check"]
    other = "openrouter" if catalogue == "litellm" else "litellm"
    args.extend([f"--offline-{other}", str(fixtures / f"{other}.json")])

    class Response(BytesIO):
        status = 200

    urls: list[str] = []

    def fetch(url: str, *, timeout: int) -> Response:
        urls.append(url)
        return Response(body)

    monkeypatch.setattr(request, "urlopen", fetch)
    assert _exit_status(reconcile_llm_model_registry.main, args) == 2
    diagnostic = capsys.readouterr().err.splitlines()
    assert len(urls) == len(diagnostic) == 1
    assert diagnostic[0].startswith(f"Unmeasurable: {urls[0]}: ")


@pytest.fixture
def input_path(tmp_path: Path) -> Path:
    return tmp_path / "input.yaml"


def _deny_read(input_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    read_text = Path.read_text

    def read(path: Path, *args: str, **kwargs: str) -> str:
        if path == input_path:
            raise PermissionError("permission denied")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)


@pytest.mark.parametrize("row", [
    {"id": "sample", "execution_transport": "invalid"},
    {"id": "sample", "provider": "fixture"},
    {"id": "sample", "provider": "fixture", "model": "sample", "route": "invalid"},
])
def test_reconciler_requires_measurable_api_identity(
    row: dict[str, object], input_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    input_path.write_text(json.dumps({"schema_version": 1, "models": [row]}))
    assert _reconciler(input_path) == 2
    assert capsys.readouterr().err.startswith(f"Unmeasurable: {input_path}: ")
