"""Every CLI rejects inputs it could not measure."""

from __future__ import annotations

import json
from collections.abc import Callable
from io import BytesIO
from urllib import request
from pathlib import Path
from typing import NamedTuple, Optional

import pytest

from krepis import check_model_group_membership_drift, reconcile_llm_model_registry
from krepis._registry_check_inputs import CheckResult, verdict


_CLI_FIXTURES = Path(__file__).parent / "fixtures" / "registry_cli"


def _exit_status(main: Callable[[list[str]], Optional[int]], argv: list[str]) -> int:
    try:
        return main(argv) or 0
    except SystemExit as exc:
        assert isinstance(exc.code, int)
        return exc.code


class Cli(NamedTuple):
    """One CLI, run with ``path`` as its primary input, and its bad documents."""

    run: Callable[[Path], int]
    wrong_field: object
    no_items: object
    unexaminable: object


def _membership(path: Path) -> int:
    return check_model_group_membership_drift.main(["--registry", str(path)])


def _reconciler(path: Path) -> int:
    return reconcile_llm_model_registry.main([
        "--registry", str(path),
        "--offline-litellm", str(_CLI_FIXTURES / "litellm.json"),
        "--offline-openrouter", str(_CLI_FIXTURES / "openrouter.json"),
    ])


def _api_row(model: str) -> dict[str, object]:
    return {"id": "sample", "provider": "example", "route": "direct", "model": model, "status": "active"}


# A CLI added here inherits every kind of unmeasurable input below.
CLIS = {
    "membership": Cli(
        _membership,
        wrong_field={"schema_version": 1, "models": [], "model_groups": {"sample": "wrong"}},
        no_items={"schema_version": 1, "models": [], "model_groups": {}},
        unexaminable={"schema_version": 1, "models": [{"group": "sample"}], "model_groups": {}},
    ),
    "reconcile": Cli(
        _reconciler,
        wrong_field={"schema_version": 1, "models": [{"id": False}]},
        no_items={"schema_version": 1, "models": [
            {"id": "native", "execution_transport": "native", "status": "active"},
            {**_api_row("synthetic"), "status": "deprecated"},
        ]},
        # The only upstream card this row resolves to is malformed.
        unexaminable={"schema_version": 1, "models": [_api_row("malformed")]},
    ),
}

KINDS: dict[str, Callable[[Cli], object]] = {
    "missing": lambda _: None,
    "unreadable": lambda _: PermissionError,
    "empty": lambda _: "",
    "null": lambda _: "null",
    "empty-mapping": lambda _: "{}",
    "wrong-top-level": lambda _: "[]",
    "unparseable": lambda _: "{:",
    "duplicate-key": lambda _: "schema_version: 1\nschema_version: 2\nmodels: []",
    "wrong-field": lambda cli: cli.wrong_field,
    "no-items": lambda cli: cli.no_items,
    "unexaminable-item": lambda cli: cli.unexaminable,
}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("cli", CLIS)
def test_every_cli_exits_2_on_input_it_did_not_fully_examine(
    cli: str,
    kind: str,
    input_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = KINDS[kind](CLIS[cli])
    if content is PermissionError:
        _deny_read(input_path, monkeypatch)
    elif isinstance(content, str):
        input_path.write_text(content, encoding="utf-8")
    elif content is not None:
        input_path.write_text(json.dumps(content), encoding="utf-8")
    assert CLIS[cli].run(input_path) == 2
    report = capsys.readouterr()
    assert len(report.err.splitlines()) == 1
    assert report.err.startswith("Unmeasurable: ")
    assert not report.out


@pytest.mark.parametrize(
    ("catalogue", "body"),
    [
        ("litellm", b"not JSON"),
        ("litellm", b'{"fixture":{},"fixture":{}}'),
        ("litellm", b'{"fixture":{"input_cost_per_token":NaN}}'),
        ("openrouter", b'{"error": "not a catalogue"}'),
        ("openrouter", b'{"data": []}'),
        ("litellm", None),
        ("openrouter", b'{"data": [{"id": false}]}'),
    ],
)
def test_unmeasurable_catalogue_response(
    catalogue: str,
    body: Optional[bytes],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixtures = Path(__file__).parent / "fixtures" / "registry_cli"
    args = ["--registry", str(fixtures / "registry.yaml")]
    other = "openrouter" if catalogue == "litellm" else "litellm"
    args.extend([f"--offline-{other}", str(fixtures / f"{other}.json")])

    class Response(BytesIO):
        status = 503 if body is None else 200

    urls: list[str] = []

    def fetch(url: str, *, timeout: int) -> Response:
        urls.append(url)
        return Response(body or b"")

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
    input_path.write_text(json.dumps({"schema_version": 1, "models": [row]}))
    assert _reconciler(input_path) == 2
    assert capsys.readouterr().err.startswith(f"Unmeasurable: {input_path}: ")


@pytest.mark.parametrize(("examined", "unexamined"), [(1, ("second",)), (3, ())])
def test_a_count_mismatch_is_unmeasurable_and_suppresses_the_report(
    examined: int, unexamined: tuple[str, ...], capsys: pytest.CaptureFixture[str]
) -> None:
    def report() -> None:
        raise AssertionError("an unmeasurable result must not print its report")

    result = CheckResult("source", "rows", 2, examined, 0, report, unexamined)
    assert verdict(result) == 2
    assert capsys.readouterr().err == (
        f"Unmeasurable: source: examined {examined} of 2 rows"
        + ("; not examined: second" if unexamined else "") + "\n"
    )
