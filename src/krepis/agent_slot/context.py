"""Stage container build inputs from a candidate commit and hash them."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import yaml
from pydantic import TypeAdapter

AGENT = re.compile(r"[a-z][a-z0-9-]{0,30}")
COMMIT = re.compile(r"[a-f0-9]{40}")
MAX_SOURCE = 4 * 1024 * 1024


@dataclass(frozen=True)
class Layout:
    agents_dir: str
    image_prefix: str
    policies_repo: str
    legacy_base: str | None = None
    lock: str | None = None
    platform_args: tuple[str, ...] = ()
    source_roots: tuple[str, ...] = ()
    required_sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class Image:
    role: str
    policies_pin: str | None
    base: str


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


def source_names(repo: Path, commit: str, layout: Layout) -> list[str]:
    if not layout.source_roots:
        raise ValueError("legacy context has no configured source roots")
    files: list[str] = []
    for entry in git(repo, "ls-tree", "-r", "-z", "--full-tree", commit, "--", *layout.source_roots).split(b"\0"):
        if entry:
            meta, path = entry.split(b"\t", 1)
            if meta.split()[:2] not in ([b"100644", b"blob"], [b"100755", b"blob"]):
                raise ValueError("non-regular context source refused")
            files.append(relative(path.decode()))
    missing = set(layout.required_sources).difference(files)
    if missing:
        raise ValueError(f"missing required context files: {', '.join(sorted(missing))}")
    return sorted(files)


def inputs_sha256(files: dict[str, bytes], extra: dict[str, str] | None = None) -> str:
    listing = {name: hashlib.sha256(body).hexdigest() for name, body in files.items()}
    listing.update(extra or {})
    return hashlib.sha256(json.dumps(listing, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def manifest_document(repo: Path, commit: str, agent: str, layout: Layout) -> tuple[bytes, dict[str, object]]:
    if not AGENT.fullmatch(agent):
        raise ValueError(f"agent name {agent!r} refused")
    path = f"{layout.agents_dir}/{agent}/agent.yaml"
    raw = show(repo, commit, path)
    doc = mapping(yaml.safe_load(raw), path)
    if doc.get("name") != agent:
        raise ValueError(f"{path}: name must be {agent!r}")
    return raw, doc


def image_manifest(doc: dict[str, object], layout: Layout) -> Image:
    image = mapping(doc.get("image"), "image")
    base = text(image, "base", "image")
    name = base[len(layout.image_prefix):]
    if not base.startswith(layout.image_prefix) or not AGENT.fullmatch(name):
        raise ValueError("image.base must name a base image in the configured image prefix")
    pin = (text(image, "policies_pin", "image")
           if base == layout.legacy_base or "policies_pin" in image else None)
    return Image(role=text(image, "role", "image"), policies_pin=pin, base=base)


def pinned_policies(repo: Path, commit: str, pin_path: str, layout: Layout) -> bytes:
    pin = mapping(json.loads(show(repo, commit, pin_path)), pin_path)
    row = mapping(pin.get("policies"), f"{pin_path}: policies")
    if row.get("repo") != layout.policies_repo:
        raise ValueError(f"{pin_path}: policies must name a file in the configured repository")
    pinned = resolve(repo, text(row, "commit", "policies"))
    path = text(row, "path", "policies")
    body = show(repo, pinned, path)
    if hashlib.sha256(body).hexdigest() != text(row, "sha256", "policies"):
        raise ValueError(f"{pin_path}: policies sha256 differs from {path} at {pinned[:12]}")
    return body


def contexts(repo: Path, commit: str, agent: str, layout: Layout) -> tuple[Image, dict[str, dict[str, bytes]]]:
    resolve(repo, commit)
    raw, doc = manifest_document(repo, commit, agent, layout)
    image = image_manifest(doc, layout)
    base_dir = image.base[len(layout.image_prefix):]
    base = {"Containerfile": show(repo, commit, f"{layout.agents_dir}/{base_dir}/Containerfile")}
    own = {"Containerfile": show(repo, commit, f"{layout.agents_dir}/{agent}/Containerfile"), "agent.yaml": raw}
    config_path = None
    if "slot" in doc:
        slot = mapping(doc["slot"], "slot")
        config_path = text(slot, "config", "slot")
        own["config.json"] = show(repo, commit, config_path)
    if image.base == layout.legacy_base:
        if layout.lock is None or not layout.platform_args:
            raise ValueError("legacy context requires a lock and wheel platform arguments")
        base.update({"runtime-requirements.lock": show(repo, commit, layout.lock),
                     "pip-platform.args": ("\n".join(layout.platform_args) + "\n").encode()})
        for name in source_names(repo, commit, layout):
            own["src/" + name] = show(repo, commit, name)
    role = show(repo, commit, image.role)
    if not role.strip():
        raise ValueError(f"role brief {image.role} is empty")
    own["role/CONTEXT.md"] = role
    if image.policies_pin:
        own["role/pinned-policies.md"] = pinned_policies(repo, commit, image.policies_pin, layout)
    if image.base != layout.legacy_base and config_path is not None:
        config = mapping(json.loads(own["config.json"]), config_path)
        pins = {"context_sha256": role}
        if image.policies_pin:
            pins["policy_context_sha256"] = own["role/pinned-policies.md"]
        for field, contents in pins.items():
            if config.get(field) != hashlib.sha256(contents).hexdigest():
                raise ValueError(f"{config_path}: {field} does not match the packaged file")
    return image, {"base": base, agent: own}


def stage(repo: Path, commit: str, agent: str, out: Path, layout: Layout) -> dict[str, str]:
    image, staged = contexts(repo, commit, agent, layout)
    out.mkdir(parents=True, exist_ok=True)
    for name, files in staged.items():
        for relative_name, body in files.items():
            target = out / name / relative_name
            target.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
            with target.open("xb") as stream:
                os.fchmod(stream.fileno(), 0o644)
                stream.write(body)
    base_hash = inputs_sha256(staged["base"])
    lock = staged["base"].get("runtime-requirements.lock")
    return {"agent": agent, "commit": commit, "base_image": image.base,
            "base_inputs_sha256": base_hash,
            "agent_inputs_sha256": inputs_sha256(staged[agent], {"@base": base_hash}),
            "lock_sha256": hashlib.sha256(lock).hexdigest() if lock is not None else ""}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("--out must be absent or empty")
    doc = mapping(json.loads(args.config.read_text()), "deployment")
    layout = TypeAdapter(Layout).validate_python(doc.get("layout"))
    print(json.dumps(stage(args.repo, args.commit, args.agent, args.out, layout), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
