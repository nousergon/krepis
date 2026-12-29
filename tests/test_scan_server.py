"""The scan service, asked as the next router asks it, with the real gitleaks and the packaged rules."""
from __future__ import annotations

import json
import os
import shutil
import socket
import threading
from collections.abc import Iterator

import pytest

from krepis import scan_server
from krepis import session_dlp as dlp

KEY = dlp.MADE_UP_SECRET
needs_gitleaks = pytest.mark.skipif(not shutil.which("gitleaks"), reason="test.yml installs gitleaks")


@pytest.fixture
def port(monkeypatch: pytest.MonkeyPatch) -> Iterator[int]:
    packaged = dlp.packaged_gitleaks_dir()
    assert packaged
    monkeypatch.delenv("KREPIS_DLP_DISABLED", raising=False)
    monkeypatch.setattr(dlp, "GITLEAKS_DIR", packaged)
    monkeypatch.setattr(dlp, "GITLEAKS_CONFIG", os.path.join(packaged, "gitleaks-egress.toml"))
    with scan_server.Server(0) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield server.server_address[1]
        server.shutdown()


def ask(port: int, body: bytes) -> object:
    with socket.create_connection(("127.0.0.1", port), timeout=30) as connection, connection.makefile("rb") as answer:
        connection.sendall(body)
        connection.shutdown(socket.SHUT_WR)
        return json.loads(answer.read())


@needs_gitleaks
def test_a_secret_is_named_each_time_and_never_quoted(port: int) -> None:
    """A second request with the same secret must not pass on what the first one left in the cache."""
    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": f"before {KEY} after"}]}).encode()
    first, second = ask(port, body), ask(port, body)
    assert first == second and str(first).startswith("{'rules': ['") and KEY not in str(first)
    assert scan_server.works()
    assert ask(port, b'{"model": "m", "messages": [{"role": "user", "content": "nothing to hide"}]}') == {"rules": []}


@pytest.mark.parametrize("body", [
    b'{"model": "m", "content": "%s", "content": "clean"}' % KEY.encode(),
    b'[{"model": "m"}]',
    b"not json",
    b'{"model": "m", "temperature": NaN}',
    b'{"messages": []}',
    b'{"model": " "}',
    b'{"model": "m", "content": "%s"}' % (b"a" * scan_server.MAX_BYTES),
    json.dumps({"model": "m"}).encode("utf-16"),
    b'{"a":' * 100_000,
], ids=["a name twice", "no object", "no JSON", "no number", "no model", "an empty model", "too large", "not UTF-8", "too deep"])
def test_what_would_be_scanned_in_part_or_not_at_all_is_an_error(port: int, body: bytes) -> None:
    said = str(ask(port, body))
    assert said.startswith("{'error': ") and KEY not in said


def test_a_scan_that_does_not_run_is_an_error_and_stops_the_service(port: int, monkeypatch: pytest.MonkeyPatch) -> None:
    broken = {"error": scan_server.NOT_SCANNED}
    monkeypatch.setattr(dlp, "GITLEAKS_BIN", "/nonexistent/gitleaks")
    assert ask(port, b'{"model": "a new text"}') == broken
    monkeypatch.setenv("KREPIS_DLP_DISABLED", "1")
    assert ask(port, b'{"model": "a new text"}') == broken
    with scan_server.Server(0) as other:
        free = other.server_address[1]
    served: list[object] = []
    monkeypatch.setattr(scan_server.Server, "serve_forever", served.append)
    with pytest.raises(SystemExit) as stopped:
        scan_server.main([str(free)])
    assert "made-up secret" in str(stopped.value.code) and not served


def test_a_failure_shows_only_its_type(capfd: pytest.CaptureFixture[str]) -> None:
    """The error of a refused argument, or of a caller that went away, can quote what was sent."""
    with scan_server.Server(0) as server:
        for arguments in ([KEY], ["1", KEY], ["99999"], [str(server.server_address[1])]):
            with pytest.raises(SystemExit) as stopped:
                scan_server.main(arguments)
            assert stopped.value.code == 2
        try:
            raise ValueError(KEY)
        except ValueError:
            server.handle_error(None, None)
    said = capfd.readouterr().err
    assert KEY not in said and "ValueError at" in said
