"""Runs the model gateway's real program with its real settings on this machine: does each model answer, and is each wrong call refused?

    python -m krepis.gateway_trial SETTINGS --program PATH

agentgateway's own ``--validate-only`` reads the file and sends nothing. Here the providers and the secret scan are stand-ins, the keys
are invented, and no address outside this machine is left in the settings. One JSON line says which calls went wrong, and the exit
status is 1 if one did. It holds names, statuses and error classes, never a key or what the program says.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import BaseServer, ThreadingMixIn, UnixStreamServer
from threading import Event, Thread, Timer
from typing import NamedTuple, cast
from urllib.parse import urlsplit

import yaml

from krepis.safe_arguments import ArgumentParser
from krepis.safe_errors import failure
from krepis.strict_config import json_document, yaml_document

Json = dict[str, object]

#: Seconds for the program to start, and for an answer.
PATIENCE = 30
#: What the stand-in for the providers answers.
ANSWER = "Good-evening"
#: How an answer looks on each route: a field and its value when it is whole, and the type of a stream's last event. None is OpenAI's `[DONE]`.
FORMS = {"/messages": ("type", "message", "message_stop"), "/responses": ("object", "response", "response.completed"),
         "/chat/completions": ("object", "chat.completion", None)}
#: The stand-in for the scan refuses a request that holds it.
PLANTED = "PLANTED"
#: The parts of `config` that a trial keeps: what the program writes and reads here, and what it knows of models.
CONFIG = ("logging", "storage", "standardAttributes", "modelCatalog")
#: A URL, or a bare host and port.
ADDRESS = re.compile(r"(?:[a-z][a-z0-9+.-]*://(?P<url>[^/?#]*)|(?P<bare>[\w.-]+:\d{2,5}$))", re.IGNORECASE)


class Call(NamedTuple):
    name: str
    path: str
    headers: dict[str, str]
    body: Json
    expected: int


class Result(NamedTuple):
    name: str
    expected: int
    seen: int
    """0 for a call without an answer, or with a 200 that isn't the provider's whole answer in the form that was asked for."""
    asked: int
    """How often the provider was asked meanwhile."""


# ── the settings ──


def _strings(node: object, path: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], str]]:
    """Each text in the settings, with the names that lead to it."""
    if isinstance(node, dict):
        for name, value in cast("dict[object, object]", node).items():
            yield from _strings(value, (*path, str(name)))
    elif isinstance(node, list):
        for value in cast("list[object]", node):
            yield from _strings(value, path)
    elif isinstance(node, str):
        yield path, node


def _only_named_providers(settings: Mapping[str, object]) -> None:
    """The program knows the makers' own addresses. It would call one that the settings leave out or leave empty."""
    llm = cast("dict[str, list[Json]]", settings.get("llm") or {})
    for one in (*llm.get("providers", ()), *llm.get("models", ())):
        named = one.get("provider")
        if isinstance(named, dict) and "reference" in named:
            continue
        address = cast(Json, one.get("params") or {}).get("baseUrl")
        if not (isinstance(address, str) and re.match(r"https?://[^/]", address)):
            raise ValueError("a provider has no baseUrl")


def rewired(settings: Mapping[str, object], *, port: int, provider: str, scan: Path, keys: Path) -> Json:
    """The same settings with every address on this machine: the gateways at ``port``, the providers at the URL ``provider``, the scan
    at the socket ``scan``, and the files with keys in the folder ``keys``. Settings that would still call out are refused."""
    stand_in = urlsplit(provider)

    def of(name: str, value: object) -> object:
        if isinstance(value, dict):
            return {key: of(key, one) for key, one in cast("dict[str, object]", value).items()}
        if isinstance(value, list):
            return [of(name, one) for one in cast("list[object]", value)]
        if isinstance(value, str):
            if name in {"host", "hostOverride"}:
                return f"unix:{scan}" if value.startswith("unix:") else stand_in.netloc
            if name == "baseUrl":
                return urlsplit(value)._replace(scheme=stand_in.scheme, netloc=stand_in.netloc).geturl()
            if name == "file":
                return str(keys / Path(value).name)
        return value

    _only_named_providers(settings)
    local = cast(Json, of("", dict(settings)))
    local["gateways"] = {name: {**one, "bindAddress": "127.0.0.1", "port": port}
                         for name, one in cast("dict[str, Json]", local["gateways"]).items()}
    config = cast(Json, local.get("config") or {})
    # Its other parts open ports of their own or report to other programs.
    local["config"] = {name: config[name] for name in CONFIG if name in config} | dict.fromkeys(("adminAddr", "statsAddr", "readinessAddr"), "off")
    for path, text in _strings(local):
        if (found := ADDRESS.match(text)) and (found["url"] or found["bare"]) != stand_in.netloc:
            raise ValueError(f"an address outside this machine is left under {path[-1]}")
    return local


# ── the calls ──


def _call(model: str, mode: object, key: str, *, name: str, expected: int, streamed: bool = False, text: str = "Hello") -> Call | None:
    """One call as a program of that ``mode`` makes it, with the gateway's ``key`` or with none. None for a mode that isn't known."""
    chat: list[Json] = [{"role": "user", "content": text}]
    asks: Json = {"model": model, "stream": streamed, "input": chat}
    messages: Json = {"model": model, "stream": streamed, "messages": chat}
    own = {"authorization": f"Bearer {key}"} if key else {}
    beside = {"x-litellm-api-key": f"Bearer {key}"} if key else {}  # Authorization holds the plan's sign-in
    if mode == "chat":
        return Call(name, "/v1/chat/completions", own, messages, expected)
    if mode == "responses":
        return Call(name, "/v1/responses", own, asks, expected)
    if mode == "claude-plan":
        theirs = {"user-agent": "claude-cli/2.0.0 (external, cli)", "anthropic-version": "2023-06-01", "authorization": "Bearer sk-ant-oat01-trial"}
        return Call(name, "/anthropic/v1/messages", theirs | beside, {**messages, "max_tokens": 5}, expected)
    if mode == "chatgpt-plan":
        theirs = {"user-agent": "codex_cli_rs/1.0.0", "authorization": "Bearer eyJ0cmlhbA.trial.trial"}
        return Call(name, "/backend-api/codex/responses", theirs | beside, asks, expected)
    return None


def calls(models: Sequence[object], key: str) -> list[Call | Result]:
    """Each listed model, whole and streamed, and the four refusals. A model that can't be called is a failed result already."""
    made: list[Call | Result] = []
    served: list[tuple[str, object]] = []
    for place, listed in enumerate(models, 1):
        model = cast(Json, listed) if isinstance(listed, dict) else {}
        name, mode = model.get("id"), model.get("mode")
        name = name if isinstance(name, str) and name else f"model {place} of the list"
        for streamed, how in ((False, "whole"), (True, "streamed")):
            call = _call(name, mode, key, name=f"{name} {how}", expected=200, streamed=streamed) if "id" in model else None
            if call is None:
                made.append(Result(name, 200, 0, 0))
                break
            made.append(call)
        else:
            served.append((name, mode))
    # A model that is paid by key if there is one: a plan takes any name.
    name, mode = min(served, key=lambda one: str(one[1]).endswith("-plan"), default=("none", "chat"))
    refusals = (
        _call(name, mode, "", name="no key", expected=401),
        _call(name, mode, f"sk-{secrets.token_hex(16)}", name="an unknown key", expected=401),
        _call(f"no-model-{secrets.token_hex(4)}", "chat", key, name="an unknown model", expected=404),
        _call(name, mode, key, name="a planted secret", expected=400, text=f"Keep {PLANTED}"),
    )
    return [*made, *(call for call in refusals if call)]


def judged(results: Sequence[Result]) -> Json:
    """The line to print. A 200 counts only if the provider was asked once, and a refusal only if it was not asked."""
    failed: list[Json] = []
    for name, expected, seen, asked in results:
        wanted = int(expected == http.client.OK)
        if seen != expected:
            failed.append({"call": name, "expected": expected, "seen": seen})
        elif asked != wanted:
            failed.append({"call": name, "expected": expected, "seen": seen, "provider_asked": asked})
    if not any(one.expected == http.client.OK for one in results):
        failed.append({"call": "the list of models", "why": "it is empty"})
    return {"event": "gateway_trial", "outcome": "failed" if failed else "ok", "calls": len(results), "failed": failed}


# ── the stand-ins ──


def _answer(path: str, model: object) -> tuple[Json, list[Json]]:
    """A provider's answer to a route: whole, and as the events of a stream."""
    if path.endswith("/messages"):
        message: Json = {"id": "msg_1", "type": "message", "role": "assistant", "model": model, "stop_reason": None, "stop_sequence": None}
        whole = {**message, "content": [{"type": "text", "text": ANSWER}], "stop_reason": "end_turn", "usage": {"input_tokens": 3, "output_tokens": 1}}
        return whole, [
            {"type": "message_start", "message": {**message, "content": [], "usage": {"input_tokens": 3, "output_tokens": 0}}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": ANSWER}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 1}},
            {"type": "message_stop"}]
    if path.endswith("/responses"):
        response: Json = {"id": "resp_1", "object": "response", "created_at": 1, "model": model, "status": "in_progress", "output": []}
        said = {"type": "output_text", "text": ANSWER, "annotations": list[object]()}
        whole = {**response, "status": "completed",
                 "output": [{"id": "msg_1", "type": "message", "role": "assistant", "status": "completed", "content": [said]}],
                 "usage": {"input_tokens": 3, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 1,
                           "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 4}}
        return whole, [
            {"type": "response.created", "sequence_number": 0, "response": response},
            {"type": "response.output_text.delta", "sequence_number": 1, "item_id": "msg_1", "output_index": 0, "content_index": 0, "delta": ANSWER},
            {"type": "response.completed", "sequence_number": 2, "response": whole}]
    completion: Json = {"id": "chatcmpl-1", "created": 1, "model": model}
    chunk: Json = {**completion, "object": "chat.completion.chunk"}
    usage = {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}
    message = {"role": "assistant", "content": ANSWER}
    return {**completion, "object": "chat.completion", "usage": usage, "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}, [
        {**chunk, "choices": [{"index": 0, "delta": message, "finish_reason": None}]},
        {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {**chunk, "choices": [], "usage": usage}]


class _Quiet(BaseHTTPRequestHandler):
    protocol_version: str = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        pass

    def read(self) -> bytes:
        return self.rfile.read(int(self.headers.get("content-length") or 0))

    def answer(self, status: int, body: bytes = b"", kind: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("content-type", kind)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        _ = self.wfile.write(body)


class _Silent(ThreadingMixIn):
    """An error ends its one connection. The usual handler prints it with what was sent."""

    daemon_threads: bool = True

    def handle_error(self, request: object, client_address: object) -> None:
        pass


class Provider(_Silent, HTTPServer):
    """Every provider at once. It keeps what it was asked."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _ProviderAnswers)
        self.asked: list[Json] = []
        """One entry for each request, also for one that it doesn't understand."""


class _ProviderAnswers(_Quiet):
    def parse_request(self) -> bool:
        self.note: Json = {}
        cast(Provider, self.server).asked.append(self.note)
        return super().parse_request()

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        try:
            body = cast(Json, json.loads(self.read()))
        except ValueError:
            return self.answer(400)
        self.note |= {"path": path, "model": body.get("model"), "key": self.headers.get("authorization") or self.headers.get("x-api-key")}
        if not path.endswith(tuple(FORMS)):
            return self.answer(404)
        whole, events = _answer(path, body.get("model"))
        if not body.get("stream"):
            return self.answer(200, json.dumps(whole).encode())
        lines = [(f"event: {event['type']}\n" if "type" in event else "") + f"data: {json.dumps(event)}\n\n" for event in events]
        end = "data: [DONE]\n\n" if path.endswith("/chat/completions") else ""
        self.answer(200, ("".join(lines) + end).encode(), "text/event-stream")


class _Scan(_Silent, UnixStreamServer):
    pass


class _ScanAnswers(_Quiet):
    def do_POST(self) -> None:
        self.answer(400 if PLANTED.encode() in self.read() else 200)

    do_GET = do_POST


@contextmanager
def _serving(server: BaseServer) -> Generator[None]:
    with server:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield
        finally:
            server.shutdown()


# ── the program ──


@contextmanager
def _started(program: Path, settings: Json, environment: dict[str, str], folder: Path) -> Generator[subprocess.Popen[bytes]]:
    file = folder / "settings.yaml"
    _ = file.write_text(yaml.safe_dump(settings, sort_keys=False))
    # No variable of ours: one could hold a real key, or a proxy that leads outside.
    running = subprocess.Popen([program.resolve(), "-f", file], cwd=folder, env=environment,
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        yield running
    finally:
        running.kill()  # it has nothing to save
        _ = running.wait()


class Answer(NamedTuple):
    status: int
    kind: str
    body: bytes


def _ask(port: int, method: str, path: str, headers: dict[str, str], body: Json | None = None) -> Answer:
    """The whole answer, or TimeoutError. The connection's own timeout starts again with each piece that comes."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=PATIENCE)
    over = Event()
    try:
        connection.connect()
        line = cast(socket.socket, connection.sock)

        def end() -> None:
            over.set()
            with suppress(OSError):
                line.shutdown(socket.SHUT_RDWR)

        timer = Timer(PATIENCE, end)
        timer.daemon = True
        timer.start()
        try:
            connection.request(method, path, json.dumps(body) if body else None, {"content-type": "application/json", **headers})
            answer = connection.getresponse()
            whole = Answer(answer.status, answer.headers.get_content_type(), answer.read())
        except (OSError, http.client.HTTPException):
            if over.is_set():
                raise TimeoutError from None
            raise
        finally:
            timer.cancel()
        if over.is_set():
            raise TimeoutError
        return whole
    finally:
        connection.close()


def _holds(answer: Answer, path: str, streamed: bool) -> bool:
    """Whether a 200 is the provider's answer, in the form that was asked for, and up to its end."""
    field, whole, last = next(form for route, form in FORMS.items() if path.endswith(route))
    text = answer.body.decode(errors="replace")
    if ANSWER not in text:
        return False
    try:
        if not streamed:
            return cast(Json, json_document(text)).get(field) == whole
        events = [line.removeprefix("data:").strip() for line in text.splitlines() if line.startswith("data:")]
        if answer.kind != "text/event-stream":
            return False
        if last is None:
            return events[-1] == "[DONE]"
        return [cast(Json, json_document(event)).get("type") for event in events if event != "[DONE]"][-1] == last
    except (ValueError, IndexError, AttributeError):
        return False


def _listed(running: subprocess.Popen[bytes], port: int, key: str) -> list[object]:
    """The gateway's own list of models, as soon as it serves."""
    until = time.monotonic() + PATIENCE
    while True:
        try:
            status, _, body = _ask(port, "GET", "/v1/models", {"authorization": f"Bearer {key}"})
            break
        except ConnectionError:
            if running.poll() is not None:
                raise RuntimeError("the program ended") from None
            if time.monotonic() > until:
                raise TimeoutError from None
            time.sleep(0.05)
    if status != http.client.OK:
        raise OSError(f"HTTP {status}")
    return cast("dict[str, list[object]]", json_document(body.decode()))["data"]


def _made(port: int, made: Sequence[Call | Result], provider: Provider) -> list[Result]:
    """The calls, one after another. After one without an answer in time the others are not made, and have none either."""
    results: list[Result] = []
    silent = False
    for call in made:
        if isinstance(call, Result):
            results.append(call)
            continue
        before, seen = len(provider.asked), 0
        if not silent:
            try:
                answer = _ask(port, "POST", call.path, call.headers, call.body)
                seen = answer.status if answer.status != http.client.OK or _holds(answer, call.path, bool(call.body["stream"])) else 0
            except TimeoutError:
                silent = True
            except (OSError, http.client.HTTPException):
                pass
        results.append(Result(call.name, call.expected, seen, len(provider.asked) - before))
    return results


def trial(settings: Mapping[str, object], program: Path) -> list[Result]:
    with tempfile.TemporaryDirectory() as temporary, Provider() as provider, socket.socket() as free:
        folder, keys = Path(temporary), Path(temporary, "keys")
        keys.mkdir()
        free.bind(("127.0.0.1", 0))
        port = cast(int, free.getsockname()[1])
        local = rewired(settings, port=port, provider=f"http://127.0.0.1:{provider.server_port}", scan=folder / "scan", keys=keys)
        environment: dict[str, str] = {}
        key = ""
        for path, text in _strings(local):
            if path[-1] == "file":
                _ = Path(text).write_text(f"trial-{secrets.token_hex(8)}")
            elif path[-1] == "keyHash" and text.startswith("$"):
                key = f"sk-{secrets.token_hex(16)}"
                environment[text.strip("${}")] = f"sha256:{hashlib.sha256(key.encode()).hexdigest()}"
        free.close()
        with _serving(provider), _serving(_Scan(str(folder / "scan"), _ScanAnswers)), _started(program, local, environment, folder) as running:
            return _made(port, calls(_listed(running, port, key), key), provider)


def main(*argv: str) -> int:
    parser = ArgumentParser(description=__doc__)
    _ = parser.add_argument("settings", type=Path)
    _ = parser.add_argument("--program", type=Path, required=True, help="agentgateway's file")
    args = parser.parse_args(argv)
    try:
        settings = yaml_document(cast(Path, args.settings).read_text())
        line = judged(trial(cast("dict[str, object]", settings), cast(Path, args.program)))
    except Exception as error:  # noqa: BLE001  # its words can hold a part of the settings
        line = {"event": "gateway_trial", "outcome": "failed", "calls": 0, "failed": [{"call": "the start", "why": failure(error)}]}
    print(json.dumps(line), flush=True)
    return int(line["outcome"] != "ok")


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
