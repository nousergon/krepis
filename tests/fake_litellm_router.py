"""A fake LiteLLM router that serves each group from its first active member.

Groups named in ``degraded`` answer from a fallback and publish a ``tpm``
below any realistic admission floor. Run as a script to serve on a port.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Collection
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import cast

import yaml


def handler(registry: Path, degraded: Collection[str]) -> type[BaseHTTPRequestHandler]:
    document = cast("dict[str, object]", yaml.safe_load(registry.read_text()))
    models = {m["id"]: m for m in cast("list[dict[str, str]]", document["models"])}
    groups = cast("dict[str, list[str]]", document["model_groups"])

    def primary(group: str) -> str:
        active = [models[mid] for mid in groups[group] if models[mid].get("status") == "active"]
        return active[0].get("model", group)

    class Router(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

        def _send(self, body: object) -> None:
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            self._send({"data": [
                {"model_name": g, "litellm_params": {
                    "model": primary(g), "tpm": 50 if g in degraded else None,
                }}
                for g in groups
            ]})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", 0))
            group = cast("dict[str, str]", json.loads(self.rfile.read(length)))["model"]
            if self.path == "/v1/chat/completions":
                served = "other/fallback" if group in degraded else primary(group)
                self._send({"model": served, "choices": []})
            else:
                self._send({"type": "message", "content": []})

    return Router


if __name__ == "__main__":
    degraded = sys.argv[3].split(",") if len(sys.argv) > 3 else []
    HTTPServer(("127.0.0.1", int(sys.argv[2])), handler(Path(sys.argv[1]), degraded)).serve_forever()
