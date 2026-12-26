"""Stage container credentials on ramfs and expose only credential file paths."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Protocol, cast

from krepis.safe_arguments import ArgumentParser
from krepis.strict_config import json_document

MOUNT = "/run/agent-secrets"
#: The host folder of every lead credential ramfs (`lead.credential_dir()`), fixed rather than configured: the
#: deployment refuses any live path that overlaps it, so no live container can bind a lead's credentials.
LEAD_ROOT = "/run/agent-lead"
#: Never swapped. tmpfs is refused: its pages can reach the swapfile.
MEMORY_FS = "ramfs"
TARGET = re.compile(r"[A-Z_][A-Z0-9_]{0,127}")
MOUNT_OPTIONS = "mode=0700,nosuid,nodev,noexec"


class Refused(Exception):
    """A credential could not be staged; the message never carries a value."""


class _SSM(Protocol):
    def get_parameter(self, *, Name: str, WithDecryption: bool) -> dict[str, dict[str, str]]: ...


def ssm_secret(parameter: str, *, region: str) -> str:
    import boto3  # pyright: ignore[reportMissingTypeStubs]

    client = cast(_SSM, boto3.client("ssm", region_name=region))  # pyright: ignore[reportUnknownMemberType]
    return client.get_parameter(Name=parameter, WithDecryption=True)["Parameter"]["Value"]


def mounted(path: Path, mounts: str = "/proc/self/mounts") -> tuple[str, str]:
    """(mount point, filesystem type) of the longest mount point that contains path."""
    best, kind = "", ""
    for line in Path(mounts).read_text().splitlines():
        fields = line.split()
        point = fields[1].replace("\\040", " ")
        if (str(path) == point or str(path).startswith(point.rstrip("/") + "/")) and len(point) > len(best):
            best, kind = point, fields[2]
    return best, kind


def mount_ramfs(directory: Path, *, binary: str) -> None:
    subprocess.run([binary, "-t", MEMORY_FS, "-o", MOUNT_OPTIONS, MEMORY_FS, str(directory)],
                   check=True, capture_output=True, timeout=30)


def unmount(directory: Path, *, binary: str) -> None:
    subprocess.run([binary, str(directory)], check=True, capture_output=True, timeout=30)


def file_bindings(targets: list[str], mount: str = MOUNT) -> dict[str, str]:
    """`<NAME>_FILE` -> the file's path in the container: how a container finds each credential mounted at `mount`."""
    return {f"{target}_FILE": f"{mount}/{target}" for target in sorted(targets)}


def write(directory: Path, secrets: dict[str, str], resolve: Callable[[str], str], *,
          uid: int | None = None, gid: int | None = None, mounts: str = "/proc/self/mounts",
          mount: Callable[[Path], None], files: dict[str, str] | None = None) -> None:
    """Write each credential, and each of `files` (name -> literal text that is not a secret, such as pinned host
    keys), read-only into the directory's own ramfs."""
    if any(not TARGET.fullmatch(target) for target in [*secrets, *(files or {})]):
        raise Refused("invalid credential file name")
    own = (str(directory), MEMORY_FS)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if mounted(directory, mounts) != own:
        try:
            mount(directory)
        except (OSError, subprocess.SubprocessError) as error:
            raise Refused(f"cannot mount a ramfs at {directory} ({type(error).__name__})") from None
    if mounted(directory, mounts) != own:
        raise Refused(f"{directory} is not its own ramfs; refusing to write credentials where they can be swapped or stored")
    literal = files or {}
    for target, parameter in sorted({**secrets, **literal}.items()):
        try:
            value = literal[target] if target in literal else resolve(parameter).strip()
            if not value:
                raise ValueError("empty parameter")
            path = directory / target
            path.unlink(missing_ok=True)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
            with os.fdopen(fd, "w") as output:
                output.write(value)
            if uid is not None and gid is not None:
                os.chown(path, uid, gid)
        except Exception as error:  # noqa: BLE001  # SDK errors may carry request data.
            raise Refused(f"cannot stage credential {target} ({type(error).__name__})") from None
    if uid is not None and gid is not None:
        os.chown(directory, uid, gid)
        directory.chmod(0o500)


def remove(directory: Path, *, mounts: str = "/proc/self/mounts",
           release: Callable[[Path], None]) -> list[str]:
    """Delete the files, release the ramfs (its pages go back to the kernel) and remove the
    directory. Each step runs even when an earlier one failed, and nothing raises: cleanup never
    replaces the run's outcome. Returns why cleanup is incomplete (no values), for the caller to
    report; an empty list means the directory and its mount are gone."""
    failed: list[str] = []
    try:
        if directory.is_dir():
            # `write` leaves the directory read-only (0500); its owner, root or not, can make it writable to empty it.
            directory.chmod(0o700)
        for path in sorted(directory.iterdir()) if directory.is_dir() else ():
            try:
                path.unlink(missing_ok=True)
            except OSError as error:
                failed.append(f"cannot delete a credential file ({type(error).__name__})")
    except Exception as error:  # noqa: BLE001  # enumeration failed; still release the mount
        failed.append(f"cannot enumerate credential files ({type(error).__name__})")
    try:
        if mounted(directory, mounts) == (str(directory), MEMORY_FS):
            release(directory)
            if mounted(directory, mounts) == (str(directory), MEMORY_FS):
                failed.append("credential directory is still mounted")
    except Exception as error:  # noqa: BLE001
        failed.append(f"cannot release credential mount ({type(error).__name__})")
    shutil.rmtree(directory, ignore_errors=True)
    if directory.exists():
        failed.append("cannot remove credential directory")
    for reason in failed:
        print(f"agent-secrets: {reason}", file=sys.stderr)
    return failed


def main(argv: list[str]) -> int:
    parser = ArgumentParser(prog="secret_files", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    write_command = commands.add_parser("write")
    _ = write_command.add_argument("refs", type=Path)
    remove_command = commands.add_parser("remove")
    _ = remove_command.add_argument("directory", type=Path)
    _ = remove_command.add_argument("umount")
    args = parser.parse_args(argv)
    if args.command == "write":
        refs = cast(dict[str, object], json_document(cast(Path, args.refs).read_text()))
        write(Path(cast(str, refs["dir"])), cast(dict[str, str], refs["parameters"]),
              partial(ssm_secret, region=cast(str, refs["region"])),
              uid=cast(int, refs["uid"]), gid=cast(int, refs["gid"]),
              mount=partial(mount_ramfs, binary=cast(str, refs["mount"])))
        return 0
    return 1 if remove(cast(Path, args.directory), release=partial(unmount, binary=cast(str, args.umount))) else 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Refused as refused:
        print(str(refused), file=sys.stderr)
        sys.exit(1)
