"""The scan service, asked over HTTP, with the real gitleaks and the packaged rules."""
from __future__ import annotations

import http.client
import json
import os
import shutil
import threading
from collections.abc import Iterator

import pytest

from krepis import scan_server
from krepis import session_dlp as dlp

KEY = "sk-ant-api03-" + "planted" * 3
RULE = "nousergon-anthropic-api-key"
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
        yield server.server_port
        server.shutdown()


def ask(port: int, body: bytes) -> dict[str, object]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    connection.request("POST", "/", body)
    answer = connection.getresponse()
    assert answer.status == 200
    said = json.loads(answer.read())
    connection.close()
    return said


@needs_gitleaks
def test_a_secret_is_named_each_time_and_never_quoted(port: int) -> None:
    """A second request with the same secret must not pass on what the first one left in the cache."""
    body = json.dumps({"messages": [{"role": "user", "content": f"before {KEY} after"}]}).encode()
    assert ask(port, body) == ask(port, body) == {"rules": [RULE]}
    assert ask(port, b'{"messages": [{"role": "user", "content": "nothing to hide"}]}') == {"rules": []}


@pytest.mark.parametrize("body", [
    b'{"content": "%s", "content": "clean"}' % KEY.encode(),
    b'[{"content": "clean"}]',
    b"not json",
    b'{"temperature": NaN}',
    json.dumps({"content": "clean"}).encode("utf-16"),
    b'{"a":' * 100_000,
], ids=["a name twice", "no object", "no JSON", "no number", "not UTF-8", "too deep"])
def test_what_would_be_scanned_in_part_or_not_at_all_is_an_error(port: int, body: bytes) -> None:
    said = ask(port, body)
    assert list(said) == ["error"] and KEY not in str(said)


def test_a_scan_that_did_not_run_is_an_error(port: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dlp, "GITLEAKS_BIN", "/nonexistent/gitleaks")
    assert list(ask(port, b'{"content": "new text"}')) == ["error"]
    monkeypatch.setenv("KREPIS_DLP_DISABLED", "1")
    assert list(ask(port, b'{"content": "new text"}')) == ["error"]


def test_a_failure_shows_only_its_type(port: int, capfd: pytest.CaptureFixture[str]) -> None:
    """The error of a refused argument, a refused header or a caller that went away can quote what was sent."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    connection.request("POST", "/", headers={"Content-Length": KEY})
    assert connection.getresponse().status == 413
    for arguments in ([KEY], ["1", KEY], ["99999"], [str(port)]):
        with pytest.raises(SystemExit) as stopped:
            scan_server.main(arguments)
        assert stopped.value.code == 2
    server = scan_server.Server(0)
    try:
        raise ValueError(KEY)
    except ValueError:
        server.handle_error(None, None)
    server.server_close()
    said = capfd.readouterr().err
    assert KEY not in said and "ValueError at" in said
