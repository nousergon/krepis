"""The pinned agent image and the role it runs with, both read from the deployed configuration
release; the image is pulled by digest and its signature and SLSA provenance are verified by
cosign before any bench uses it."""
from __future__ import annotations

import fcntl
import json
import os
import pwd
import re
import subprocess
import sys
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import yaml

from krepis.safe_arguments import ArgumentParser
from krepis.strict_config import json_document

from .settings import PLACEHOLDER_DIGEST, ImagePin, Runtime

#: Reason codes. Each one is the first word of the run's `reason` and is counted in `slot_runs`.
ACCOUNT_ID_CHANGED = "account_id_changed"
UNPINNED = "image_unpinned"
PULL_FAILED = "image_pull_failed"
SIGNATURE_UNVERIFIED = "image_signature_unverified"
TOOL_MISSING = "verify_tool_missing"
RELEASE_UNREADABLE = "config_release_unreadable"
COSIGN_MINIMUM = (3, 0, 1)
#: cosign's name for the SLSA v1 provenance predicate type.
PROVENANCE = "slsaprovenance1"
#: Each agent's role brief, `<agent>/CONTEXT.md` beside the deployment file in its release; mounted as
#: /etc/agent/role/CONTEXT.md.
ROLE_BRIEF = "CONTEXT.md"
PULL_TIMEOUT_S = 15 * 60
VERIFY_TIMEOUT_S = 5 * 60


class Runner(Protocol):
    def __call__(self, argv: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]: ...


class ImageRefused(Exception):
    """The pinned image cannot be benched. `code` is one of the reason codes above; the detail is
    written here, never copied from a tool's output."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code


@dataclass(frozen=True)
class Release:
    """One read of the deployed configuration release: its id, image pin, role brief and allowed services."""

    id: str
    pin: ImagePin
    role: bytes
    directory: Path | None = None
    units: tuple[str, ...] = ()


def read_release(config: Path, agent: str) -> Release:
    """Read the pin and `agent`'s role from the one release directory `config` resolves to, so a deploy
    that moves `current` meanwhile cannot pair one release's pin with another's role. An unreadable
    or invalid release is `config_release_unreadable` with the exception type only."""
    try:
        path = config.resolve(strict=True)
        runtime = Runtime.read(path)
        live = runtime.live.get(agent)
        units = live.approved_units if live else ()
        return Release(id=path.parent.parent.name, pin=runtime.image, role=(path.parent / agent / ROLE_BRIEF).read_bytes(),
                       directory=path.parent, units=units)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise ImageRefused(RELEASE_UNREADABLE, type(error).__name__) from None


def present(run: Runner, *, podman: str, reference: str) -> bool:
    """Whether `reference` (`<ref>@<digest>`) is in local storage: what a `Pull=never` unit can run.
    The slot reuses a pass and the swap promotes only when this holds."""
    try:
        return run([podman, "image", "exists", reference], timeout=60).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def require_pinned(pin: ImagePin) -> None:
    if pin.digest == PLACEHOLDER_DIGEST:
        raise ImageRefused(UNPINNED, "the configured digest is the placeholder")


def _run(run: Runner, argv: list[str], code: str, what: str, timeout: float) -> subprocess.CompletedProcess[str]:
    try:
        proc = run(argv, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as error:
        raise ImageRefused(code, f"{what}: {type(error).__name__}") from None
    if proc.returncode:
        raise ImageRefused(code, f"{what} exited {proc.returncode}")
    return proc


def pull(run: Runner, pin: ImagePin, *, podman: str) -> None:
    """Fetch the pinned digest; podman checks the manifest against it (content addressing)."""
    require_pinned(pin)
    _ = _run(run, [podman, "pull", "--quiet", pin.reference], PULL_FAILED, "podman pull", PULL_TIMEOUT_S)


def cosign_version(run: Runner, cosign: str) -> str:
    proc = _run(run, [cosign, "version", "--json"], TOOL_MISSING, "cosign version", 60)
    try:
        version: object = cast(dict[str, object], json_document(proc.stdout)).get("gitVersion")
    except (ValueError, AttributeError):
        version = None
    match = re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", version) if isinstance(version, str) else None
    if match is None or tuple(int(part) for part in match.groups()) < COSIGN_MINIMUM:
        raise ImageRefused(TOOL_MISSING, "cosign reports no release version at or above 3.0.1")
    return cast(str, version)


def _cached(path: Path) -> dict[str, object] | None:
    try:
        value: object = json_document(path.read_text())
    except (OSError, ValueError):
        return None  # absent, torn or unreadable: verified again, never trusted
    return cast(dict[str, object], value) if isinstance(value, dict) else None


def verify(run: Runner, pin: ImagePin, *, cosign: str, cache: Path, runner_version: str) -> dict[str, object]:
    """Pass only when cosign verifies both the signature and the SLSA v1 provenance of this
    digest against the configured identity, issuer and source repository. cosign also requires
    the provenance subject to name this digest. A pass is cached per digest, runner version and
    policy, and written only after both checks pass."""
    require_pinned(pin)
    policy: dict[str, object] = {"image": pin.reference, "runner_version": runner_version,
                                 **pin.verify.model_dump()}
    entry = cache / (pin.digest.replace(":", "-") + ".json")
    cached = _cached(entry)
    if cached is not None and cached.get("signature") == "verified" and all(
            cached.get(key) == value for key, value in policy.items()):
        return cached
    version = cosign_version(run, cosign)
    identity = ["--certificate-identity-regexp", pin.verify.certificate_identity_regexp,
                "--certificate-oidc-issuer", pin.verify.certificate_oidc_issuer,
                "--certificate-github-workflow-repository", pin.verify.source_repository]
    for what, argv in (
        ("cosign verify", [cosign, "verify", *identity, pin.reference]),
        ("cosign verify-attestation", [cosign, "verify-attestation", "--type", PROVENANCE, *identity, pin.reference]),
    ):
        _ = _run(run, argv, SIGNATURE_UNVERIFIED, what, VERIFY_TIMEOUT_S)
    record: dict[str, object] = {**policy, "cosign_version": version, "provenance": PROVENANCE,
                                 "signature": "verified"}
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    temp = entry.with_suffix(".tmp")
    with temp.open("w") as output:
        json.dump(record, output, sort_keys=True)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temp, entry)
    return record


def ensure(run: Runner, pin: ImagePin, *, podman: str, cosign: str, cache: Path, runner_version: str) -> bool:
    """Make the pinned image local for a `Pull=never` unit; True when it was missing and is restored.
    cosign verifies the digest before the pull, so an image that fails verification is never
    stored where the unit could run it, and a later `present` cannot skip its verification."""
    if present(run, podman=podman, reference=pin.reference):
        return False
    _ = verify(run, pin, cosign=cosign, cache=cache, runner_version=runner_version)
    pull(run, pin, podman=podman)
    if not present(run, podman=podman, reference=pin.reference):
        raise ImageRefused(PULL_FAILED, "the pulled digest is not in local storage")
    return True


def ensure_spec(pin: ImagePin, *, podman: str, cosign: str, cache: Path,
                account: str, uid: int, gid: int) -> dict[str, object]:
    """What the live unit's `ExecStartPre` hook (`main`) reads to restore its image."""
    return {"pin": pin.model_dump(), "podman": podman, "cosign": cosign, "cache": str(cache),
            "account": {"name": account, "uid": uid, "gid": gid}}


def main(argv: list[str], run: Runner | None = None) -> int:
    """`ensure SPEC`: the live unit's start hook. Exit 1 with the reason code when the image cannot
    be restored verified, so the start fails rather than running nothing."""
    from .slot import run_command, runner_version  # slot imports this module

    parser = ArgumentParser(prog="image", description=main.__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    _ = commands.add_parser("ensure").add_argument("spec", type=Path)
    args = parser.parse_args(argv)
    spec = cast(dict[str, object], json_document(cast(Path, args.spec).read_text()))
    pin = ImagePin.model_validate(spec["pin"])
    cache = Path(str(spec["cache"]))
    # A system unit without User= has no HOME; cosign keeps its trust root under it.
    _ = os.environ.setdefault("HOME", str(cache.parent))
    event: dict[str, object] = {"event": "agent_image_ensure", "image_digest": pin.digest}
    try:
        if "account" in spec:
            account = cast(dict[str, object], spec["account"])
            try:
                identity = pwd.getpwnam(str(account["name"]))
            except KeyError:
                raise ImageRefused(ACCOUNT_ID_CHANGED, "the agent's account does not exist on this host") from None
            if identity.pw_uid != account["uid"] or identity.pw_gid != account["gid"]:
                raise ImageRefused(ACCOUNT_ID_CHANGED, "the agent's uid or gid has changed")
        restored = ensure(run or run_command, pin, podman=str(spec["podman"]), cosign=str(spec["cosign"]),
                          cache=cache, runner_version=runner_version())
    except ImageRefused as refused:
        print(json.dumps({**event, "outcome": "error", "reason": refused.code}), file=sys.stderr)
        return 1
    print(json.dumps({**event, "outcome": "restored" if restored else "present"}))
    return 0


@contextmanager
def shared_deploy_lock(root: Path, *, wait: float, clock: Callable[[], float] = time.monotonic,
                       sleep: Callable[[float], None] = time.sleep) -> Generator[bool, None, None]:
    """Hold the host deploy's lock (`<deploy.root>/.deploy.lock`, which nousergon_lib.host_release
    takes exclusive) shared, so no deploy moves `current` or prunes a release meanwhile; yields
    False when a deploy kept it for `wait` seconds. Released when the file closes."""
    with (root / ".deploy.lock").open("a") as handle:
        deadline = clock() + wait
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                if clock() < deadline:
                    sleep(1)
                    continue
                yield False
                return
            yield True
            return


def retain(run: Runner, *, podman: str, ref: str, keep: frozenset[str]) -> int:
    """Remove the stored images of `ref` whose digest is not in `keep`; the number that failed.
    A listed line that is not a digest is left alone and counted as a failure; a command that
    cannot run or times out is a failure, never raised."""
    try:
        proc = run([podman, "images", "--noheading", "--format", "{{.Digest}}", f"--filter=reference={ref}"],
                   timeout=60)
    except (OSError, subprocess.SubprocessError):
        return 1
    if proc.returncode:
        return 1

    def kept(digest: str) -> bool:
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
            return False
        if digest in keep:
            return True
        try:
            return run([podman, "rmi", f"{ref}@{digest}"], timeout=120).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    return sum(not kept(line) for line in {line.strip() for line in proc.stdout.splitlines() if line.strip()})


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
