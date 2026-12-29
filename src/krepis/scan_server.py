"""Answer which rules of :mod:`krepis.session_dlp` find a secret in a request, over HTTP on this host.

The next router's helper is a Rust program. It asks here, so both routers have the same scan. `POST` a request's
JSON body and the answer is `{"rules": [...]}`, empty for a clean one, or `{"error": "..."}` if it can't be scanned.
Only the first with no rule in it says that the request may be sent.

The request goes on as it came, so nothing is replaced in it, and one that repeats a name in an object is an error:
only one of the two values would be scanned.
"""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import cast

from krepis.safe_errors import failure
from krepis.session_dlp import redact_request

#: The size that Anthropic's API takes. Without a limit one request could use up the host's memory.
MAX_BYTES = 32 * 1024 * 1024


def _object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("a name is in an object twice")
    return fields


def answer(body: bytes) -> dict[str, object]:
    try:
        # As UTF-8, because json.loads guesses the encoding of bytes, and the provider may not.
        request = cast(object, json.loads(body.decode(), object_pairs_hook=_object))
        if not isinstance(request, dict):
            return {"error": "the request is not a JSON object"}
        verdict = redact_request(cast("dict[str, object]", request))
    except Exception as error:  # noqa: BLE001 - its text can quote the request
        return {"error": failure(error)}
    if verdict.ok or verdict.blocked:
        return {"rules": verdict.rules or (() if verdict.ok else ("unknown",))}
    return {"error": verdict.reason}


class _Handler(BaseHTTPRequestHandler):
    timeout = 30  # seconds for a caller that stops sending

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "-1"))
        if not 0 <= length <= MAX_BYTES:
            return self.send_error(413)
        body = self.rfile.read(length)
        if len(body) != length:
            return
        said = json.dumps(answer(body)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(said)))
        self.end_headers()
        _ = self.wfile.write(said)

    def log_message(self, format: str, *args: object) -> None:
        """The helper logs each request, with its caller."""


class Server(ThreadingHTTPServer):
    request_queue_size = 128

    def __init__(self, port: int) -> None:
        super().__init__(("127.0.0.1", port), _Handler)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m krepis.scan_server", description=__doc__)
    _ = parser.add_argument("port", type=int)
    port = cast(int, parser.parse_args().port)
    Server(port).serve_forever()


if __name__ == "__main__":
    main()
