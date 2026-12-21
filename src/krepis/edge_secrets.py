"""Give an nginx edge its bearer tokens: who each one is, and the key sent upstream.

nginx cannot read a secret store, so one file, ``<directory>/edge.conf``, is rendered
for the site to include in its ``http`` block. It sets three variables:

- ``$router_consumer``: the consumer whose token was presented, else ``""``.
- ``$router_upstream_authorization``: the header that replaces the consumer's token,
  ``""`` for an unrecognised one.
- ``$router_generation``: a random id of this rendering, unrelated to any secret.

The site needs::

    include <directory>/edge.conf;
    server {                                   # status_url: loopback only
        listen 127.0.0.1:<port>;
        location = /generation { return 200 $router_generation; }
    }
    # in the proxied location
    if ($router_consumer = "") { return 401; }
    proxy_set_header Authorization $router_upstream_authorization;

Run it as root from one oneshot unit, on a timer and at each deploy::

    python -m krepis.edge_secrets --config edge-secrets.yaml   # 0 served, 2 refused

All secrets are checked before a file is touched. The new generation then replaces the
file, passes the test command (``nginx -t``), is loaded by the reload command, and is
confirmed when nginx itself reports its id; a reload that returned 0 proves nothing.
nginx's old workers may still accept for a fraction of a second after that.
``confirmed.conf`` is the last confirmed generation. Any failure puts it back, and a run
that was killed is settled by the next one, because the two files or the served id then
differ. Nothing is written or reloaded when the store, both files and that id agree.

Exit 2 means that the store's current secrets may not be the ones served; the unit
fails, and its failure alarm is the signal. The log line holds a fixed code and a
consumer name, never exception or command output.
"""

from __future__ import annotations

import argparse
import fcntl
import http.client
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from secrets import token_hex
from typing import Annotated, TypeVar, cast
from urllib.parse import urlsplit

import yaml
from pydantic import Field, PositiveFloat, StringConstraints, field_validator

from krepis.agent_slot.secret_files import ssm_secret
from krepis.agent_slot.settings import StrictModel, UnitPath

#: RFC 6750 ``b64token``. No character in it can end or interpolate an nginx quoted
#: string, and the length keeps an escaped token far below nginx's parameter limit.
TOKEN = re.compile(r"(?=.{1,512}\Z)[A-Za-z0-9._~+/-]+=*")
GENERATION = re.compile(rb'\$router_generation \{ default "([0-9a-f]{16})"; \}')
UPSTREAM = "(upstream)"

ConsumerName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]*$")]
ParameterName = Annotated[str, StringConstraints(pattern=r"^/[A-Za-z0-9_.\-/]+$")]
Command = Annotated[tuple[str, ...], Field(min_length=1)]
T = TypeVar("T")


class Refused(Exception):
    """The edge was not updated: a fixed code and, for a secret, whose it is."""

    def __init__(self, code: str, consumer: str | None = None) -> None:
        super().__init__(code, consumer)
        self.code = code
        self.consumer = consumer
        #: Whether nginx still reports the last confirmed generation.
        self.previous_served = False


class Consumer(StrictModel):
    name: ConsumerName
    parameter: ParameterName


class Config(StrictModel):
    """Names of secrets, never values. A list, because YAML drops a repeated mapping key silently."""

    region: str
    consumers: tuple[Consumer, ...] = Field(min_length=1)
    upstream_parameter: ParameterName
    directory: UnitPath = Field(description="Used by nothing else; created 0700.")
    status_url: Annotated[str, StringConstraints(pattern=r"^http://127\.0\.0\.1:\d{1,5}/[\w./-]*$")]
    test_command: Command = Field(description="Validates the live nginx configuration.")
    reload_command: Command
    confirm_seconds: PositiveFloat = 15

    @field_validator("consumers")
    @classmethod
    def _distinct(cls, value: tuple[Consumer, ...]) -> tuple[Consumer, ...]:
        if len({consumer.name for consumer in value}) != len(value):
            raise ValueError("a consumer name is listed twice")
        return value


def _guard(code: str, action: Callable[[], T], consumer: str | None = None) -> T:
    """Run action. Its failure becomes the code alone: ``from None`` would keep it as ``__context__``."""
    try:
        return action()
    except Refused:
        raise
    except Exception:  # noqa: BLE001, S110 - its text may carry a secret
        pass
    raise Refused(code, consumer)


def resolve(config: Config, fetch: Callable[[str], str]) -> dict[str, str]:
    """Consumer name by token, with the upstream key last."""
    owners: dict[str, str] = {}
    sources = [(consumer.name, consumer.parameter) for consumer in config.consumers]
    for owner, parameter in [*sources, (UPSTREAM, config.upstream_parameter)]:
        value = _guard("secret_unresolved", partial(fetch, parameter), owner)
        if not TOKEN.fullmatch(value):
            raise Refused("secret_not_a_token", owner)
        if value in owners:
            raise Refused("secret_shared", owner)
        owners[value] = owner
    return owners


def render(owners: dict[str, str], generation: str) -> bytes:
    *tokens, upstream = owners
    # A regex because nginx compares plain map strings without regard to case.
    rows = "".join(f'    "~^Bearer\\s+{re.escape(token)}$" "{owners[token]}";\n' for token in tokens)
    return f"""# Generated by krepis.edge_secrets. Do not edit.
map "" $router_generation {{ default "{generation}"; }}
map $http_authorization $router_consumer {{
    default "";
{rows}}}
map $router_consumer $router_upstream_authorization {{
    default "Bearer {upstream}";
    "" "";
}}
""".encode()


def _write(path: Path, content: bytes) -> None:
    # One fixed name: a killed run leaves at most one, and the next write reuses it.
    staged = path.with_suffix(".new")
    with open(os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as output:
        _ = output.write(content)
        output.flush()
        os.fsync(output.fileno())
    os.replace(staged, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _read(path: Path) -> bytes | None:
    return path.read_bytes() if path.exists() else None


def _run(command: tuple[str, ...]) -> None:
    _ = subprocess.run(command, check=True, timeout=60, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _generation(content: bytes | None) -> str | None:
    found = GENERATION.search(content or b"")
    return found[1].decode() if found else None


def _served(config: Config) -> str | None:
    """The generation nginx reports, or None. http.client because it ignores proxy variables."""
    url = urlsplit(config.status_url)
    connection = http.client.HTTPConnection("127.0.0.1", url.port, timeout=2)
    try:
        connection.request("GET", url.path)
        response = connection.getresponse()
        return response.read(64).decode() if response.status == 200 else None
    except Exception:  # noqa: BLE001 - unknown is never a match
        return None
    finally:
        connection.close()


def _confirm(config: Config, generation: str) -> None:
    deadline = time.monotonic() + config.confirm_seconds
    while _served(config) != generation:
        if time.monotonic() >= deadline:
            raise Refused("generation_not_served")
        time.sleep(0.05)


def _restore(config: Config, live: Path, confirmed: bytes | None, *, reload: bool) -> bool:
    """Put the confirmed generation back; True if nginx reports it."""
    generation = _generation(confirmed)
    try:
        if confirmed is None or generation is None:
            live.unlink(missing_ok=True)
            return False
        if _read(live) != confirmed:
            _write(live, confirmed)
        if reload:
            _run(config.reload_command)
            _confirm(config, generation)
        return _served(config) == generation
    except Exception:  # noqa: BLE001 - the refusal being reported matters more
        return False


def _update(config: Config, fetch: Callable[[str], str], directory: Path) -> bool:
    live, record = directory / "edge.conf", directory / "confirmed.conf"
    confirmed = _guard("files_unusable", partial(_read, record))
    current = _generation(confirmed)
    # nginx may have loaded, or been told to load, something else: a killed run or a restart.
    unsettled = _guard("files_unusable", partial(_read, live)) != confirmed or _served(config) != current
    try:
        owners = resolve(config, fetch)
        if current and not unsettled and confirmed == render(owners, current):
            return False
        generation = token_hex(8)
        wanted = render(owners, generation)
        _guard("files_unusable", partial(_write, live, wanted))
        _guard("nginx_test_failed", partial(_run, config.test_command))
        unsettled = True
        _guard("nginx_reload_failed", partial(_run, config.reload_command))
        _confirm(config, generation)
        _guard("files_unusable", partial(_write, record, wanted))
        return True
    except Refused as refused:
        refused.previous_served = _restore(config, live, confirmed, reload=unsettled)
        raise


def apply(config: Config, fetch: Callable[[str], str]) -> bool:
    """Make nginx serve the store's secrets. True if it was reloaded, False if it already did."""
    directory = Path(config.directory)
    _guard("files_unusable", partial(directory.mkdir, mode=0o700, parents=True, exist_ok=True))
    status = _guard("files_unusable", directory.stat)
    if status.st_mode & 0o077 or status.st_uid != os.geteuid():
        raise Refused("directory_not_private")
    with _guard("files_unusable", partial(open, directory / "lock", "w")) as lock:
        # Held until the file closes, also when the process is killed.
        _guard("files_unusable", partial(fcntl.flock, lock, fcntl.LOCK_EX))
        return _update(config, fetch, directory)


def _load(path: Path) -> Config:
    return Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m krepis.edge_secrets", description="Update the edge's tokens.")
    parser.add_argument("--config", type=Path, required=True)
    path = cast(Path, parser.parse_args(argv).config)
    record: dict[str, object] = {"event": "edge_secrets", "run_id": os.environ.get("INVOCATION_ID")}
    try:
        config = _guard("config_unusable", partial(_load, path))
        record["consumers"] = len(config.consumers)
        changed = _guard("internal_error", partial(apply, config, partial(ssm_secret, region=config.region)))
        record["outcome"] = "reloaded" if changed else "unchanged"
    except Refused as refused:
        record.update(outcome="refused", code=refused.code, consumer=refused.consumer,
                      previous_served=refused.previous_served)
    print(json.dumps(record, sort_keys=True), file=sys.stderr)
    return 2 if record["outcome"] == "refused" else 0


if __name__ == "__main__":
    raise SystemExit(main())
