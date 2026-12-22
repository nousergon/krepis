"""Stage an agent's bench and live inputs from a candidate commit and hash them."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import cast

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as validated_dataclass

from krepis.strict_config import json_document, yaml_document

AGENT = re.compile(r"[a-z][a-z0-9-]{0,30}")
COMMIT = re.compile(r"[a-f0-9]{40}")
MAX_SOURCE = 4 * 1024 * 1024


@validated_dataclass(frozen=True, config=ConfigDict(extra="forbid", hide_input_in_errors=True))
class Layout:
    agents_dir: str
    policies_repo: str


def mapping(value: object, what: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{what} must be a string-keyed mapping")
    items = cast(dict[object, object], value)
    if not all(isinstance(key, str) for key in items):
        raise ValueError(f"{what} must be a string-keyed mapping")
    return cast(dict[str, object], items)


def text(row: dict[str, object], key: str, what: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{what}.{key} must be a non-empty string")
    return value


def git(repo: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          timeout=120, env={**os.environ, "LC_ALL": "C"}).stdout


def resolve(repo: Path, commit: str) -> str:
    if not COMMIT.fullmatch(commit):
        raise ValueError("a full 40-hex commit is required")
    resolved = git(repo, "rev-parse", "--verify", "--quiet", commit + "^{commit}").decode().strip()
    if resolved != commit:
        raise ValueError("commit is not present in the repository")
    return commit


def relative(path: str) -> str:
    if any(part in ("", ".", "..") for part in path.split("/")):
        raise ValueError("expected a repository-relative file path")
    return path


def show(repo: Path, commit: str, path: str) -> bytes:
    if not COMMIT.fullmatch(commit):
        raise ValueError("a full 40-hex commit is required")
    body = git(repo, "show", f"{commit}:{relative(path)}")
    if len(body) > MAX_SOURCE:
        raise ValueError(f"{path} exceeds the source bound")
    return body


def inputs_sha256(files: dict[str, bytes], extra: dict[str, str] | None = None) -> str:
    listing = {name: hashlib.sha256(body).hexdigest() for name, body in files.items()}
    listing.update(extra or {})
    return hashlib.sha256(json.dumps(listing, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def manifest_document(repo: Path, commit: str, agent: str, layout: Layout) -> tuple[bytes, dict[str, object]]:
    if not AGENT.fullmatch(agent):
        raise ValueError(f"agent name {agent!r} refused")
    path = f"{layout.agents_dir}/{agent}/agent.yaml"
    raw = show(repo, commit, path)
    doc = mapping(yaml_document(raw.decode()), path)
    if doc.get("name") != agent:
        raise ValueError(f"{path}: name must be {agent!r}")
    return raw, doc


def policies_pin(doc: dict[str, object]) -> str | None:
    """agent.yaml `image.policies_pin`: the file pinning the policies mounted beside the role."""
    image = mapping(doc.get("image") or {}, "image")
    return text(image, "policies_pin", "image") if "policies_pin" in image else None


def pinned_policies(repo: Path, commit: str, pin_path: str, layout: Layout) -> bytes:
    pin = mapping(json_document(show(repo, commit, pin_path).decode()), pin_path)
    row = mapping(pin.get("policies"), f"{pin_path}: policies")
    if row.get("repo") != layout.policies_repo:
        raise ValueError(f"{pin_path}: policies must name a file in the configured repository")
    pinned = resolve(repo, text(row, "commit", "policies"))
    path = text(row, "path", "policies")
    body = show(repo, pinned, path)
    if hashlib.sha256(body).hexdigest() != text(row, "sha256", "policies"):
        raise ValueError(f"{pin_path}: policies sha256 differs from {path} at {pinned[:12]}")
    return body


def contexts(repo: Path, commit: str, agent: str, layout: Layout, *, role: bytes) -> dict[str, bytes]:
    """The bench and live inputs besides the image: the manifest, the committed runtime config and
    the role files. `role` is the brief from the deployed configuration release; the pinned
    policies come from `commit`."""
    resolve(repo, commit)
    raw, doc = manifest_document(repo, commit, agent, layout)
    slot = mapping(doc.get("slot"), "slot")
    own = {"agent.yaml": raw, "config.json": show(repo, commit, text(slot, "config", "slot"))}
    if not role.strip():
        raise ValueError("the role brief is empty")
    own["role/CONTEXT.md"] = role
    pin = policies_pin(doc)
    if pin:
        own["role/pinned-policies.md"] = pinned_policies(repo, commit, pin, layout)
    return own


def stage(repo: Path, commit: str, agent: str, out: Path, layout: Layout, *, role: bytes,
          digest: str) -> dict[str, str]:
    """Write the inputs under `out` (files 0644, directories 0755, readable by the container's
    mapped user) and return their hash with the image digest: the release id."""
    own = contexts(repo, commit, agent, layout, role=role)
    out.mkdir(parents=True, exist_ok=True)
    for relative_name, body in own.items():
        target = out / relative_name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.parent.chmod(0o755)
        with target.open("xb") as stream:
            os.fchmod(stream.fileno(), 0o644)
            stream.write(body)
    return {"agent": agent, "commit": commit, "agent_inputs_sha256": inputs_sha256(own, {"@image": digest})}
