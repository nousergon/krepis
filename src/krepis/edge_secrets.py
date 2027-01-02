"""Give an nginx edge its bearer tokens: who each one is, and the key sent upstream.

nginx cannot read a secret store, so one file, ``<directory>/edge.conf``, is rendered
for the site to include in its ``http`` block. It sets three variables:

- ``$router_consumer``: the consumer whose token was presented, else ``""``. A caller presents it in ``Authorization``,
  or in ``x-litellm-api-key`` where ``Authorization`` holds a sign-in of its own, as Claude Code's does on a Claude plan.
  With both, ``x-litellm-api-key`` alone decides; an empty one is none.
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
    proxy_set_header x-litellm-api-key "";
    # or, where the caller's own sign-in goes on
    proxy_set_header x-litellm-api-key $router_upstream_authorization;

Run it as root from one oneshot unit, on a timer and at each deploy::

    python -m krepis.edge_secrets --config config.yaml           # 0 served, 2 refused
    python -m krepis.edge_secrets --config config.yaml --check   # 0 usable, 2 refused

``--check`` only reads the secrets and changes nothing. Run it before a release is
activated (``deploy.qualify``): an unusable secret is then found while the old edge serves.

The config is the file's ``edge_secrets`` section. ``krepis.host_jobs`` renders the unit.

``reload_command`` should also start a stopped nginx: ``systemctl reload-or-restart
nginx``. Keep the site's ``error_log`` at ``warn`` or above: at ``info`` nginx logs the
values of a repeated ``Authorization`` header.

``site_files`` names the files of the site itself. edge.conf holds one digest of their
contents, so a changed one is a changed edge.conf and is tested, loaded and confirmed like
a new token. nginx keeps the old site until then, and for as long as the test rejects the new.

``previous.conf`` is a write-ahead journal: the exact file, or a marker for none, that a
change started from. Without it, no change is under way. A change writes the journal,
replaces the file, runs the test command (``nginx -t``), reloads, waits until nginx
itself reports the new id (a reload that returned 0 proves nothing) and commits by
deleting the journal. No new file is written until config and secrets are valid, and
nothing is reloaded when the store, the site files, the file and the served id agree.

A run that finds a journal first commits a file that nginx already reports. If the journal
holds that same file, a change was undone, and nginx may have loaded a site file with it
that is gone since: the run loads everything once more. A refused
run undoes any other change under way, and logs as ``rollback`` how the host was left:

- ``not_run``: refused before the files were looked at. ``failed``: a file error.
- ``served``: nginx reports the file in place. ``unconfirmed``: it does not, the reload
  failed, the file has no id to report (one that this module did not write, or none), or
  the site files are not the ones it was served with.
- ``restored``: the earlier state is back and nginx reports it.
- ``candidate_kept``: the test rejects the earlier state but passes the new file, which stays.
- ``site_test_failed``: the test rejects both; the earlier state is back.

The journal is deleted only once nginx reports the id of the file in place: a status page
that does not answer proves nothing. Until then the next run settles it.

Exit 2 means that the store's current secrets may not be the ones served; the unit
fails, and its failure alarm is the signal. The log line holds fixed codes and consumer
names, never exception, library or command output. ``also_refused`` lists the further
unusable secrets, so one run names all of them, or all up to one that cannot be read.

Each consumer's own key goes upstream when ``upstream_parameter`` is not set: the router knows
each consumer by its key, ``sk-<token>``, and the edge needs no key of its own. Nothing asks the
router then. With ``upstream_parameter`` alone, that one key goes upstream for everyone. In both
ways a consumer's parameter that is missing is created with 32 random bytes, without replacing an
existing one, and logged as ``consumer_key_created``.

``router_keys``, which needs ``upstream_parameter``, gives each consumer its own litellm key
(``krepis.edge_keys``), limited by its ``key``. Each run makes,
corrects and tries every key before it renders the file, so an edge never sends a key that
litellm refuses. With ``upstream: consumer`` that key replaces
the consumer's token, and with ``master`` the file is the same as without this section. Only
once nginx serves the current tokens is a key blocked that was made here for another one. It
is not deleted, so its spend keeps an owner. If litellm does not answer, the run is refused
and the edge goes on with the file it serves.
"""

from __future__ import annotations

import fcntl
import hashlib
import http.client
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import closing, suppress
from functools import partial
from pathlib import Path
from secrets import token_hex
from typing import Annotated, TypeVar, cast
from urllib.parse import urlsplit

from pydantic import AfterValidator, Field, StringConstraints, field_validator, model_validator

from krepis.agent_slot.secret_files import ssm_secret
from krepis.agent_slot.settings import StrictModel, UnitPath
from krepis.edge_keys import SHORTEST_KEY, Keys, Limits, RouterKeys, ask, create_parameter, key_id, key_of, port_named
from krepis.host_cli import section
from krepis.router_host.settings import Filled
from krepis.safe_arguments import ArgumentParser
from krepis.safe_errors import start_logging

#: RFC 6750 ``b64token``. No character in it can end or interpolate an nginx quoted
#: string, and the length keeps an escaped token far below nginx's parameter limit.
TOKEN = re.compile(r"(?=.{1,512}\Z)[A-Za-z0-9._~+/-]+=*")
GENERATION = re.compile(rb'\$router_generation \{ default "([0-9a-f]{16})"; \}')
UPSTREAM = "(upstream)"
#: The journal of a change that started without a file.
ABSENT = b"# krepis.edge_secrets: there was no file\n"
#: Old workers answer for about 100 ms after the new ones start, so one answer proves
#: nothing: this many in a row, this far apart, do.
ANSWERS, INTERVAL = 5, 0.05
#: How long a generation loaded just before this run may take to be the only one answering.
OVERLAP_SECONDS = 2
#: A restarting router may need time to become ready before any keys are changed.
ROUTER_WAIT = 90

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
        #: The further unusable secrets, each as "<consumer>: <code>".
        self.also: list[str] = []
        #: How undoing the change ended; the module docstring lists the values.
        self.rollback = "not_run"


class Consumer(StrictModel):
    name: ConsumerName
    parameter: ParameterName
    key: Annotated[Limits | None, Filled] = None


class Config(StrictModel):
    """Names of secrets, never values."""

    region: str
    consumers: tuple[Consumer, ...] = Field(min_length=1)
    upstream_parameter: Annotated[ParameterName | None, Filled] = Field(
        default=None, description="The key sent for every consumer; without it each consumer's own key is sent.")
    directory: UnitPath = Field(description="Used by nothing else; created 0700 in an existing directory.")
    status_url: Annotated[str, StringConstraints(pattern=r"^http://127\.0\.0\.1:[0-9]{1,5}/[A-Za-z0-9_./-]*$"),
                          AfterValidator(port_named)]
    refused_url: str | None = Field(default=None, description="An HTTPS path on the edge that must deny consumers.")
    site_files: tuple[UnitPath, ...] = Field(default=(), description="As nginx includes them. A changed one is loaded.")
    test_command: Command = Field(description="Validates the live nginx configuration.")
    reload_command: Command
    confirm_seconds: Annotated[float, Field(ge=ANSWERS * INTERVAL, le=600)] = 15
    router_keys: Annotated[RouterKeys | None, Filled] = Field(default=None, description="Keep a litellm key for each consumer.")

    @field_validator("refused_url")
    @classmethod
    def _refused_address(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            url = urlsplit(value)
            if (url.scheme == "https" and url.hostname and url.username is None
                    and url.port != 0 and not any(char in value for char in "?#")
                    and all(32 < ord(char) < 127 for char in value)):
                return value
        except ValueError:
            pass
        raise ValueError("refused_url must be an HTTPS address without login, query or fragment")

    @field_validator("consumers")
    @classmethod
    def _distinct(cls, value: tuple[Consumer, ...]) -> tuple[Consumer, ...]:
        if len({consumer.name for consumer in value}) != len(value):
            raise ValueError("a consumer name is listed twice")
        return value

    @model_validator(mode="after")
    def _keys_are_made_with_the_upstream_key(self) -> Config:
        if self.router_keys and self.upstream_parameter is None:
            raise ValueError("router_keys needs upstream_parameter, the key that makes them")
        return self

    @property
    def own_keys(self) -> bool:
        """Whether each consumer's own key goes upstream."""
        return self.router_keys.upstream == "consumer" if self.router_keys else self.upstream_parameter is None

    @model_validator(mode="after")
    def _a_limit_is_enforced(self) -> Config:
        if self.router_keys is None and any(consumer.key for consumer in self.consumers):
            raise ValueError("a consumer's key needs router_keys")
        return self


def _guard(code: str, action: Callable[[], T], consumer: str | None = None) -> T:
    """Run action. Its failure becomes the code alone: ``from None`` would keep it as ``__context__``."""
    try:
        return action()
    except Refused:
        raise
    except Exception:  # noqa: BLE001, S110 - its text may carry a secret
        pass
    raise Refused(code, consumer)


def _secret(config: Config, owner: str, parameter: str, *, create: bool) -> str:
    try:
        return _guard("secret_unresolved", partial(ssm_secret, parameter, region=config.region), owner).strip()
    except Refused:
        if not create or owner == UPSTREAM:
            raise
    if _guard("secret_unresolved", partial(create_parameter, parameter, token_hex(32), region=config.region), owner):
        print(json.dumps({"event": "edge_secrets", "run_id": os.environ.get("INVOCATION_ID"),
                          "step": "consumer_key_created", "consumer": owner, "parameter": parameter},
                         sort_keys=True), file=sys.stderr)
    return _guard("secret_unresolved", partial(ssm_secret, parameter, region=config.region), owner).strip()


def resolve(config: Config, *, create: bool = True) -> dict[str, str]:
    """Consumer name by token, and ``UPSTREAM`` by the upstream key if there is one."""
    owners: dict[str, str] = {}
    refusals: list[Refused] = []
    sources = [(consumer.name, consumer.parameter) for consumer in config.consumers]
    if config.upstream_parameter:
        sources.append((UPSTREAM, config.upstream_parameter))
    for owner, parameter in sources:
        try:
            # A stored line often ends in a newline. HTTP drops space around a header's value, so none belongs to a token.
            value = _secret(config, owner, parameter, create=create)
            if not TOKEN.fullmatch(value):
                raise Refused("secret_not_a_token", owner)
            # litellm counts its key with the sk-; without litellm only the secret part counts.
            counted = key_of(value) if config.router_keys else value
            if (config.router_keys or config.own_keys) and owner != UPSTREAM and len(counted) < SHORTEST_KEY:
                raise Refused("secret_too_short", owner)
            # Both forms of a token name its consumer, and one whose own key is the upstream key would have all its rights.
            if not owners.keys().isdisjoint((value, key_of(value))) or value in map(key_of, owners):
                raise Refused("secret_shared", owner)
            owners[value] = owner
        except Refused as refused:
            refusals.append(refused)
            if refused.code == "secret_unresolved":
                break  # The store may be down; do not wait for it once per secret.
    if refusals:
        first, *others = refusals
        first.also = [f"{other.consumer}: {other.code}" for other in others]
        raise first
    return owners


def _site(config: Config) -> str:
    """The line of edge.conf that says which site files it goes with; empty if none are configured."""
    contents = [_guard("site_file_unreadable", Path(path).read_bytes) for path in config.site_files]
    each = "".join(hashlib.sha256(content).hexdigest() for content in contents)
    return f"# Site files: {hashlib.sha256(each.encode()).hexdigest()}\n" if each else ""


def _same_site(config: Config, content: bytes) -> bool:
    with suppress(Refused):
        return _site(config).encode() in content
    return False


def _log_keys(outcome: str, consumers: list[str]) -> None:
    if consumers:
        print(json.dumps({"event": "edge_secrets", "run_id": os.environ.get("INVOCATION_ID"), "step": "router_keys",
                          "outcome": outcome, "consumers": consumers}, sort_keys=True), file=sys.stderr)


def _keep_keys(config: Config, owners: dict[str, str]) -> Keys | None:
    """Give every consumer its key, and return them once litellm lists each as configured and admits it."""
    if config.router_keys is None:
        return None
    named = {owner: token for token, owner in owners.items()}
    keys = Keys(config.router_keys.url, named[UPSTREAM])
    deadline = time.monotonic() + ROUTER_WAIT
    while True:
        try:
            keys.read()
            break
        except OSError as error:
            # Keys reports HTTP failures as OSError with this fixed status text.
            if not isinstance(error, (ConnectionRefusedError, ConnectionResetError)) and str(error) not in (
                    "HTTP 502", "HTTP 503"):
                raise
            left = deadline - time.monotonic()
            if left <= 0:
                raise
            time.sleep(min(left, INTERVAL))
    wanted = [(named[consumer.name], consumer.name, consumer.key or Limits()) for consumer in config.consumers]
    for token, name, _ in wanted:
        if key_id(token) in keys.records and keys.owner(key_id(token)) is None:
            raise Refused("router_key_not_ours", name)  # a limit that someone else set would go
    if changed := [each[1] for each in wanted if keys.differs(*each)]:
        holders = {key_id(token): name for token, name, _ in wanted}
        for identity, record in keys.records.items():
            if keys.owner(identity) and record["key_alias"] in holders.values() and record["key_alias"] != holders.get(identity):
                _guard("router_key_refused", partial(keys.free_alias, identity), keys.owner(identity))
        for each in wanted:
            _guard("router_key_refused", partial(keys.make, *each), each[1])
        keys.read()
    for token, name, limits in wanted:
        if keys.differs(token, name, limits):
            raise Refused("router_key_not_applied", name)
        _guard("router_key_not_admitted", partial(keys.admits, token), name)
    _log_keys("set", changed)
    return keys


def _block_replaced(keys: Keys | None, owners: dict[str, str]) -> None:
    if keys is None:
        return
    current = set(map(key_id, owners))
    for identity, record in keys.records.items():
        if identity not in current and (owner := keys.owner(identity)) and not record["blocked"]:
            _guard("router_key_not_blocked", partial(keys.update, identity, {"blocked": True}), owner)
            _log_keys("blocked", [owner])


def render(owners: dict[str, str], generation: str, site: str = "", *, own_keys: bool = False) -> bytes:
    tokens = [token for token, owner in owners.items() if owner != UPSTREAM]
    # A regex because nginx compares plain map strings without regard to case; only the scheme may vary.
    # A caller of litellm knows its key as sk-<token>, so either form names it.
    rows = "".join(f'    "~^(?i:Bearer)\\s+(?:sk-)?{re.escape(token)}$" "{owners[token]}";\n' for token in tokens)
    # A regex here too: a plain "default" or "include" would be nginx's own word, not a consumer.
    sent = "".join(f'    "~^{owners[token]}$" "Bearer {key_of(token)}";\n' for token in tokens) if own_keys else "".join(
        f'    default "Bearer {token}";\n' for token in owners if token not in tokens)
    return f"""# Generated by krepis.edge_secrets. Do not edit.
{site}map "" $router_generation {{ default "{generation}"; }}
map $http_x_litellm_api_key $router_credential {{
    default "Bearer $http_x_litellm_api_key";
    ""      $http_authorization;
}}
map $router_credential $router_consumer {{
    default "";
{rows}}}
map $router_consumer $router_upstream_authorization {{
{sent}    "" "";
}}
""".encode()


def _write(path: Path, content: bytes) -> None:
    # Never read under this name, so a half-written file is never restored.
    staged = path.with_suffix(".new")
    with open(os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as output:
        _ = output.write(content)
        output.flush()
        os.fsync(output.fileno())
    os.replace(staged, path)
    _sync(path.parent)


def _remove(path: Path) -> None:
    if path.exists():
        os.unlink(path)
        _sync(path.parent)


def _sync(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _read(path: Path) -> bytes | None:
    return path.read_bytes() if path.exists() else None


def _run(command: tuple[str, ...]) -> bool:
    """Whether it exited 0. Its output is dropped because nginx's errors can quote a token."""
    quiet = subprocess.DEVNULL
    try:
        return subprocess.run(command, check=False, timeout=60, stdout=quiet, stderr=quiet).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _generation(content: bytes | None) -> str | None:
    found = GENERATION.search(content or b"")
    return found[1].decode() if found else None


def _served(config: Config, timeout: float) -> str | None:
    """The generation nginx reports, None if none of ours."""
    try:
        status, answer = ask(config.status_url, timeout=timeout, limit=64)
        body = answer.decode()
        return body if status == 200 and re.fullmatch("[0-9a-f]{16}", body) else None
    except Exception:  # noqa: BLE001 - unknown is never a match
        return None


def _check_refused_path(config: Config, owners: dict[str, str]) -> None:
    if config.refused_url is None:
        return
    url = urlsplit(config.refused_url)
    consumer = config.consumers[0].name
    token = next(token for token, owner in owners.items() if owner == consumer)
    status = None
    try:
        with closing(http.client.HTTPSConnection(url.hostname or "", url.port, timeout=10)) as connection:
            connection.request("GET", url.path or "/", headers={"Authorization": f"Bearer {token}"})
            status = connection.getresponse().status
    except (OSError, http.client.HTTPException):
        pass  # Request errors can include sensitive material; only the absence of a response is reported.
    print(json.dumps({"event": "edge_secrets", "run_id": os.environ.get("INVOCATION_ID"),
                      "step": "refused_path", "consumer": consumer, "status": status}), file=sys.stderr)
    if status not in (401, 403):
        raise Refused("refused_path_not_denied", consumer)


def _settles(config: Config, generation: str, seconds: float) -> bool:
    """Whether, within ``seconds``, nginx starts to answer with this generation and no other."""
    deadline, matched = time.monotonic() + seconds, 0
    while (left := deadline - time.monotonic()) > 0:
        matched = matched + 1 if _served(config, min(left, 2)) == generation else 0
        left = deadline - time.monotonic()
        if left <= 0 or matched == ANSWERS:
            return left > 0
        time.sleep(min(left, INTERVAL))
    return False


def _serves(config: Config, content: bytes | None, seconds: float = OVERLAP_SECONDS) -> bool:
    generation = _generation(content)
    return generation is not None and _settles(config, generation, seconds)


def _foreign(content: bytes | None, previous: bytes | None) -> bool:
    """Whether a person put this file there after ``previous`` was journalled: it is not ours to undo."""
    return content is not None and _generation(content) is None and content != previous


def _attempt(config: Config, live: Path, journal: Path) -> tuple[bool, dict[str, str]]:
    for path in (live, journal):
        _remove(path.with_suffix(".new"))
    found = _read(live)
    undone = journal.exists() and _read(journal) == found
    serving = _serves(config, found) and not undone
    if serving:
        _remove(journal)  # nginx confirms the file, so a killed run missed only this commit
    owners, site = resolve(config), _site(config)
    keys = _guard("router_keys_unreadable", partial(_keep_keys, config, owners))
    draw = partial(render, owners, site=site, own_keys=config.own_keys)
    if serving and found == draw(generation=_generation(found) or ""):
        _block_replaced(keys, owners)
        return False, owners
    live.parent.mkdir(mode=0o700, exist_ok=True)
    if not journal.exists() or _foreign(found, _read(journal)):
        _write(journal, ABSENT if found is None else found)
    generation = token_hex(8)
    _write(live, draw(generation=generation))
    if not _run(config.test_command):
        raise Refused("nginx_test_failed")
    if not _run(config.reload_command):
        raise Refused("nginx_reload_failed")
    if not _settles(config, generation, config.confirm_seconds):
        raise Refused("generation_not_served")
    if _site(config) != site:  # a deploy moved them during this run: nginx may have loaded either
        return _attempt(config, live, journal)
    _remove(journal)
    _block_replaced(keys, owners)
    return True, owners


def _roll_back(config: Config, live: Path, journal: Path) -> str:
    previous, candidate = _read(journal), _read(live)
    serving = _serves(config, candidate)
    if serving or previous is None or _foreign(candidate, previous):
        return "served" if serving else "unconfirmed"
    kept = candidate if candidate and _run(config.test_command) else None
    if previous == ABSENT:
        _remove(live)
    else:
        _write(live, previous)
    if not _run(config.test_command):
        if kept is None:
            return "site_test_failed"
        _write(live, kept)
        return "candidate_kept"
    if not (_run(config.reload_command) and _serves(config, previous, config.confirm_seconds) and _same_site(config, previous)):
        return "unconfirmed"
    _remove(journal)
    return "restored"


def _update(config: Config) -> bool:
    directory = Path(config.directory)
    if directory.exists():
        status = directory.stat()
        if status.st_mode & 0o077 or status.st_uid != os.geteuid():
            raise Refused("directory_not_private")
    live, journal = directory / "edge.conf", directory / "previous.conf"
    try:
        changed, owners = _guard("files_unusable", partial(_attempt, config, live, journal))
    except Refused as refused:
        refused.rollback = "failed"
        with suppress(Exception):  # the journal stays, and the refusal matters more
            refused.rollback = _roll_back(config, live, journal)
        raise
    # This is a health check of the confirmed edge, not a failure to install its tokens.
    _check_refused_path(config, owners)
    return changed


def apply(path: Path) -> bool:
    """Make nginx serve the store's secrets. True if it was reloaded, False if it already did."""
    waiting = _guard("config_unusable", partial(_load, path))
    # One run at a time. A lock on a directory leaves no file behind.
    parent = os.open(Path(waiting.directory).parent, os.O_RDONLY)
    try:
        fcntl.flock(parent, fcntl.LOCK_EX)
        # The run this one waited for may have used a newer config.
        config = _guard("config_unusable", partial(_load, path))
        if config.directory != waiting.directory:
            raise Refused("config_unusable")
        return _update(config)
    finally:
        os.close(parent)


def _load(path: Path) -> Config:
    return Config.model_validate(section(path, "edge_secrets"))


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(prog="python -m krepis.edge_secrets", description="Update the edge's tokens.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="only read the secrets and say whether each is usable")
    arguments = parser.parse_args(argv)
    path = cast(Path, arguments.config)
    start_logging(__spec__.name)  # library logs can quote a request
    record: dict[str, object] = {"event": "edge_secrets", "run_id": os.environ.get("INVOCATION_ID")}
    try:
        if arguments.check:
            _ = resolve(_guard("config_unusable", partial(_load, path)), create=False)
            record["outcome"] = "usable"
        else:
            record["outcome"] = "reloaded" if _guard("files_unusable", partial(apply, path)) else "unchanged"
    except Refused as refused:
        record.update(outcome="refused", code=refused.code, consumer=refused.consumer,
                      rollback=refused.rollback, also_refused=refused.also)
    print(json.dumps(record, sort_keys=True), file=sys.stderr)
    return 2 if record["outcome"] == "refused" else 0


if __name__ == "__main__":
    raise SystemExit(main())
