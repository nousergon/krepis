"""Answer which rules of :mod:`krepis.session_dlp` find a secret in a request, to a program on this host.

The next router's helper is a Rust program. It asks here, so both routers have the same scan. One connection is one
request: the caller sends the JSON body as it is, closes its sending side, and reads the answer to the end. That is
`{"rules": [...]}`, empty for a clean request, or `{"error": "..."}` for one that can't be scanned. Only the first with
no rule in it says that the request may be sent.

It answers only after the scan found a made-up secret, looks again every minute, and stops when it doesn't find it three
times in a row. So a scan that
fails, or that finds nothing any more, shows as a unit that is down, and the host's alert for that names it.

The request goes on as it came, so nothing is replaced in it, and one that repeats a name in an object is an error:
only one of the two values would be scanned.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from socketserver import StreamRequestHandler, ThreadingTCPServer
from typing import cast

from krepis.safe_arguments import ArgumentParser
from krepis.safe_errors import failure
from krepis.session_dlp import finds_made_up_secret, redact_request
from krepis.strict_config import json_document

#: The size that Anthropic's API takes. Without a limit one request could use up the host's memory.
MAX_BYTES = 32 * 1024 * 1024
NOT_SCANNED = "the scan did not run or took too long; `python -m krepis.session_dlp preflight` says whether it can run"


def answer(body: bytes) -> dict[str, object]:
    try:
        # As UTF-8, because json.loads guesses the encoding of bytes, and the provider may not.
        request = json_document(body.decode())
        # A request to a model names it. So there is a text, and no rules means that it was scanned, now or before.
        model = cast("dict[str, object]", request).get("model") if isinstance(request, dict) else None
        if not isinstance(model, str) or not model.strip():
            return {"error": "the request is not a JSON object that names a model"}
        verdict = redact_request(cast("dict[str, object]", request))
    except Exception as error:  # noqa: BLE001 - its text can quote the request
        return {"error": failure(error)}
    if verdict.ok or verdict.blocked:
        return {"rules": verdict.rules or (() if verdict.ok else ("unknown",))}
    return {"error": NOT_SCANNED}


class _Handler(StreamRequestHandler):
    timeout = 30  # seconds for a caller that stops sending

    def handle(self) -> None:
        body = self.rfile.read(MAX_BYTES + 1)
        said = answer(body) if len(body) <= MAX_BYTES else {"error": "the request is larger than the scan takes"}
        _ = self.wfile.write(json.dumps(said).encode())


class Server(ThreadingTCPServer):
    allow_reuse_address = True  # a restart need not wait for the last connections to time out
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, port: int) -> None:
        super().__init__(("127.0.0.1", port), _Handler)

    def handle_error(self, request: object, client_address: object) -> None:
        """The inherited one prints the error's own text. A caller that got no answer sends nothing on."""
        if error := sys.exception():
            print(json.dumps({"step": "scan_request", "outcome": "failed", "reason": failure(error)}), file=sys.stderr)


def works() -> bool:
    try:
        return finds_made_up_secret()
    except Exception as error:  # noqa: BLE001 - its text can quote the request
        print(json.dumps({"step": "check", "outcome": "failed", "reason": failure(error)}), file=sys.stderr)
        return False


def passes() -> bool:
    return any(works() for _ in range(3))


def main(arguments: list[str] | None = None) -> None:
    parser = ArgumentParser(prog="python -m krepis.scan_server", description=__doc__)
    _ = parser.add_argument("port", type=int)
    port = cast(int, parser.parse_args(arguments).port)
    try:
        server = Server(port)
    except (OSError, OverflowError) as error:
        parser.refuse(f"can't listen on the port: {failure(error)}")
    # Whoever asks before the first check has passed waits for it, and gets no answer if it fails.
    if passes():
        threading.Thread(target=server.serve_forever, daemon=True).start()
        while passes():
            time.sleep(60)
    sys.exit(json.dumps({"step": "check", "outcome": "failed", "reason": "a made-up secret is not found"}))


if __name__ == "__main__":
    main()
