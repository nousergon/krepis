"""Sync the LiteLLM provider models map in an OpenCode config.

Use --check to report drift or --apply to update the models map.
Specify --path or OPENCODE_CONFIG to select the file. The registry
defaults to its committed HEAD blob. Use --working-tree to check edits."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import NoReturn, cast

from krepis.generate_litellm_proxy_config import (
    generate_opencode_models,
    materialised_committed_registry,
)
from krepis.model_registry import find_registry

DEFAULT_CONFIG = Path.home() / ".config" / "opencode" / "opencode.jsonc"
PROVIDER_KEY = "litellm"


def _fail(msg: str) -> NoReturn:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def resolve_config_path(argv: list[str]) -> Path:
    if "--path" in argv:
        return Path(argv[argv.index("--path") + 1]).expanduser()
    env = os.environ.get("OPENCODE_CONFIG")
    return Path(env).expanduser() if env else DEFAULT_CONFIG


def load_config(path: Path) -> dict[str, object]:
    if not path.is_file():
        _fail(
            f"{path} not found. This file is machine-local and is not created by "
            "any repo — a fresh machine has no OpenCode config until one is written."
        )
    raw = path.read_text()
    try:
        return cast("dict[str, object]", json.loads(raw))
    except json.JSONDecodeError as exc:
        hint = ""
        line = (
            raw.splitlines()[exc.lineno - 1]
            if 0 < exc.lineno <= len(raw.splitlines())
            else ""
        )
        if line.lstrip().startswith("//") or "/*" in line:
            hint = (
                "  This looks like a JSONC comment. Comments are valid in .jsonc but "
                "not parseable here; remove it or sync this block by hand."
            )
        _fail(
            f"{path} is not parseable as JSON at line {exc.lineno}: {exc.msg}\n    {line.strip()}\n{hint}"
        )


def _provider_block(cfg: dict[str, object], path: Path) -> dict[str, object]:
    providers = cfg.get("provider")
    if not isinstance(providers, dict):
        _fail(f"{path} has no top-level 'provider' object.")
    block = cast("dict[str, object]", providers).get(PROVIDER_KEY)
    if not isinstance(block, dict):
        _fail(
            f"{path} has no 'provider.{PROVIDER_KEY}' block. Clients "
            "reach the router through it; without it there is nothing to sync. Add the "
            "provider entry (npm/name/options.baseURL/options.apiKey) first."
        )
    return cast("dict[str, object]", block)


def main() -> None:
    argv = sys.argv[1:]
    if "--help" in argv or "-h" in argv:
        print(__doc__)
        return

    check = "--check" in argv
    apply_ = "--apply" in argv
    if check == apply_:
        _fail("pass exactly one of --check or --apply")

    path = resolve_config_path(argv)
    cfg = load_config(path)
    block = _provider_block(cfg, path)
    have = cast("dict[str, object]", block.get("models") or {})
    registry_path = find_registry()
    if "--working-tree" in argv:
        want = generate_opencode_models(registry_path)
    else:
        with materialised_committed_registry(registry_path) as (registry, _sha):
            want = generate_opencode_models(registry)

    if have == want:
        print(
            f"✅ {path} provider.{PROVIDER_KEY}.models is up to date ({len(want)} entries)."
        )
        return

    added = sorted(set(want) - set(have))
    removed = sorted(set(have) - set(want))
    changed = sorted(k for k in set(want) & set(have) if want[k] != have[k])

    print(
        f"provider.{PROVIDER_KEY}.models drift vs registry ({len(have)} → {len(want)} entries):"
    )
    for k in added:
        print(f"   + {k}")
    for k in removed:
        print(
            f"   - {k}  (no longer an active registry model — router would reject it)"
        )
    for k in changed:
        print(f"   ~ {k}  {have[k]} → {want[k]}")

    if check:
        print(
            "\n   Fix with:  python -m krepis.sync_opencode_provider --apply",
            file=sys.stderr,
        )
        sys.exit(1)

    block["models"] = want
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    print(
        f"\n✅ Applied to {path} ({len(want)} entries). Restart the client to pick it up."
    )


if __name__ == "__main__":
    main()
