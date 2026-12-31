"""Copy the S3 records an agent reads into a folder its bash sandbox can read, and publish its check.

The agent's sandbox reaches only its allowed hosts and holds no cloud credentials. Records it must judge
from (another program's published check, for example) are copied here, by the host's own role, to
`<state folder>/inputs/<file name>` (the names are the config's), each replaced atomically. The agent's config lists that folder in
`bash.read_paths`. A record that is missing or unreadable fails the run with a fixed reason, keeps the
last good copy, and the unit's `failure_page` stop hook pages.

`pages` copies a loopback page list as text too (a console's pages, for example): each listed page goes to
`inputs/<folder>/<name>.txt`, and a page the list no longer names is removed, so the folder mirrors the list."""
from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import BinaryIO, cast

from krepis.direct_http import open_direct
from krepis.safe_arguments import ArgumentParser

from . import slot
from .agent_folder import open_folder, write
from .backup_state import error_code
from .publish_agens_health import BuildEnvelope, load_builder, publish_envelope
from .settings import NEWEST, InputSettings, LiveSettings, PageSource, Settings

#: The largest record copied; a bigger one is refused, not truncated.
MAX_BYTES = 8 << 20


#: A page name, as the index lists it: also its file name, so a copy never leaves its folder.
PAGE = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
#: Fetches one loopback URL's body, at most MAX_BYTES + 1 bytes.
Fetch = Callable[[str], bytes]


def http_get(url: str) -> bytes:
    # The settings check the index once; a followed redirect or an ambient proxy would leave loopback.
    with open_direct(url, timeout=20) as response:
        return response.read(MAX_BYTES + 1)


def copy_pages(pages: PageSource, folder: int, fetch: Fetch, copied: list[dict[str, object]],
               failed: list[dict[str, object]]) -> int:
    """Copies each page the index lists; returns how many it lists. A failed index keeps every last copy."""
    try:
        listed = fetch(pages.index).decode("utf-8").split()
    except Exception as error:  # noqa: BLE001 - reported by reason code, never with its text
        failed.append({"key": pages.index, "reason": "read_failed", "error_code": type(error).__name__})
        return 1
    names = [name for name in listed if PAGE.fullmatch(name)]
    # An empty list is refused too: a transient empty answer must not remove every last copy.
    if not names or len(names) != len(listed) or len(set(names)) != len(names):
        failed.append({"key": pages.index, "reason": "bad_index"})
        return max(len(listed), 1)
    for name in names:
        url = url_of(pages, name)
        try:
            data = fetch(url)
        except Exception as error:  # noqa: BLE001 - reported by reason code, never with its text
            failed.append({"key": url, "reason": "read_failed", "error_code": type(error).__name__})
            continue
        if len(data) > MAX_BYTES:
            failed.append({"key": url, "reason": "too_large"})
            continue
        try:
            write(folder, f"{name}.txt", data)
        except OSError as error:
            failed.append({"key": url, "reason": "write_failed", "error_code": type(error).__name__})
            continue
        copied.append({"key": url, "file": f"{pages.folder}/{name}.txt", "bytes": len(data)})
    for old in os.listdir(folder):
        name = old.removesuffix(".txt")
        if name != old and name not in names:
            try:
                os.unlink(old, dir_fd=folder)
            except OSError as error:
                failed.append({"key": url_of(pages, name), "reason": "write_failed",
                               "error_code": type(error).__name__})
    return len(names)


def url_of(pages: PageSource, name: str) -> str:
    return f"{pages.index}/{name}"


@contextmanager
def opened(deployment: LiveSettings, *below: str) -> Generator[int]:
    """`inputs/` beside the agent's state database, inside the folder its container already mounts, or one below it."""
    fd = open_folder(Path(deployment.state).parent, "inputs", *below, create=True)
    try:
        yield fd
    finally:
        os.close(fd)


def dated_keys(s3: slot.InputStore, bucket: str, prefix: str, suffix: str) -> list[str]:
    """List every page before choosing the newest file or up to five dated folders."""
    request = {"Bucket": bucket, "Prefix": prefix, "Delimiter": "/"}
    if suffix.startswith("/"):
        collection, field, ending, limit = "CommonPrefixes", "Prefix", "/", 5
    else:
        collection, field, ending, limit = "Contents", "Key", suffix, 1
    dates: set[str] = set()
    while True:
        page = s3.list_objects_v2(**request)
        for item in cast(list[dict[str, str]], page.get(collection, [])):
            key = item[field]
            if not key.startswith(prefix) or not key.endswith(ending):
                continue
            day = key[len(prefix):-len(ending)]
            try:
                if date.fromisoformat(day).isoformat() == day:
                    dates.add(day)
            except ValueError:
                continue
        if page["IsTruncated"] is False:
            break
        token = page["NextContinuationToken"]
        if not isinstance(token, str) or not token or token == request.get("ContinuationToken"):
            raise ValueError("invalid S3 continuation token")
        request["ContinuationToken"] = token
    return [prefix + day + suffix for day in sorted(dates, reverse=True)[:limit]]


def run(*, settings: Settings, agent: str, deployment: LiveSettings, inputs: InputSettings,
        s3: slot.InputStore, build: BuildEnvelope, now: datetime,
        fetch: Fetch = http_get) -> tuple[int, dict[str, object]]:
    """One copy run: its exit status and the structured line `main` prints."""
    event: dict[str, object] = {"event": "agent_inputs", "agent": agent, "check_id": inputs.check_id,
                                "run_id": f"{inputs.check_id}:{now.strftime('%Y-%m-%dT%H:%M')}"}
    copied: list[dict[str, object]] = []
    failed: list[dict[str, object]] = []
    for name, source in inputs.files.items():
        if isinstance(source, str):
            bucket, key = cast(str, inputs.bucket), source
        else:
            bucket, key = source.bucket, source.key
        try:
            prefix, dated, suffix = key.partition(NEWEST)
            candidates = dated_keys(s3, bucket, prefix, suffix) if dated else [key]
            for candidate in candidates:
                try:
                    response = s3.get_object(Bucket=bucket, Key=candidate)
                except Exception as error:
                    if dated and suffix.startswith("/") and error_code(error) == "NoSuchKey":
                        continue
                    raise
                key = candidate
                break
            else:
                failed.append({"key": key, "reason": "no_dated_record"})
                continue
            body = cast(BinaryIO, response["Body"])
            try:
                data = body.read(MAX_BYTES + 1)
            finally:
                body.close()
            if len(data) > MAX_BYTES:
                failed.append({"key": key, "reason": "too_large"})
                continue
            if "ContentLength" in response and response["ContentLength"] != len(data):
                raise ValueError("incomplete S3 record")
            with opened(deployment) as folder:
                write(folder, name, data)
            copied.append({"key": key, "file": name, "bytes": len(data)})
        except Exception as error:  # noqa: BLE001 - reported by reason code, never with its text
            failed.append({"key": key, "reason": "read_failed", "error_code": error_code(error) or type(error).__name__})
    event["copied_keys"] = [row["key"] for row in copied]
    expected = len(inputs.files)
    if inputs.pages is not None:
        try:
            with opened(deployment, inputs.pages.folder) as folder:
                expected += copy_pages(inputs.pages, folder, fetch, copied, failed)
        except OSError as error:
            expected += 1
            failed.append({"key": inputs.pages.index, "reason": "write_failed", "error_code": type(error).__name__})
    event.update(copied=len(copied), failed=failed)
    status = "error" if failed else "ok"
    findings: list[dict[str, str]] = [{"key": str(row["key"]), "detail": f"{row['bytes']} bytes"} for row in copied]
    findings += [{"key": str(row["key"]), "detail": str(row["reason"])} for row in failed]
    try:
        envelope = build(check_id=inputs.check_id, label=inputs.label, status=status,
                         summary=f"{inputs.label}: {len(copied)} of {expected} records copied",
                         cadence_minutes=inputs.every_minutes, findings=findings, now=now, grace_minutes=None)
        publish_envelope(s3, settings, inputs.check_id, envelope)
    except Exception as error:  # noqa: BLE001 - reported by reason code, never with its text
        return 1, {**event, "outcome": "error", "reason": "publish_failed", "error_type": type(error).__name__}
    return (1 if failed else 0), {**event, "outcome": status, "published": True}


def main(argv: list[str] | None = None, *, s3: slot.InputStore | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--agent", required=True)
    args = parser.parse_args(argv)
    settings, agents = Settings.load(args.config)
    deployment = agents.get(args.agent)
    if deployment is None or deployment.inputs is None:
        parser.refuse("agent inputs settings are required")
    status, line = run(settings=settings, agent=args.agent, deployment=deployment, inputs=deployment.inputs,
                       s3=s3 or slot.s3_client(settings.region), build=load_builder(),
                       now=datetime.now(timezone.utc))
    print(json.dumps(line, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
