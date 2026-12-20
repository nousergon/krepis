"""Migrate installed and rollback Quadlets to the wheel's credential hooks."""
from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path

from pydantic import TypeAdapter

from . import live, secret_files, swap
from .context import mapping
from .settings import Settings


def migrate(unit: Path, deployment: live.LiveSettings, settings: Settings, *, old_helper: str) -> bool:
    if not unit.is_file():
        return False
    updated: list[str] = []
    references: list[Path] = []
    changed = False
    for line in unit.read_text().splitlines(keepends=True):
        directive, _, command = line.partition("=")
        if directive not in ("ExecStartPre", "ExecStopPost") or old_helper not in command:
            updated.append(line)
            continue
        parts = shlex.split(command)
        if old_helper not in parts:
            updated.append(line)
            continue
        if len(parts) != 5 or parts[0].removeprefix("-") != deployment.python or parts[1:3] != ["-I", old_helper]:
            raise ValueError(f"{unit}: unexpected prior credential command")
        python, _, _, action, target = parts
        arguments = [action, target]
        if (directive, action) == ("ExecStartPre", "write"):
            refs = Path(target)
            if refs.parent.parent != Path(deployment.root) or refs.name != "secrets.json":
                raise ValueError(f"{unit}: unexpected credential references path")
            references.append(refs)
        elif (directive, action, target) == ("ExecStopPost", "remove", deployment.credential_dir):
            arguments.append(settings.umount)
        else:
            raise ValueError(f"{unit}: unexpected prior credential directive")
        prefix = "-" if python.startswith("-") else ""
        replacement = secret_files.hook_command(deployment.python, *arguments)
        updated.append(f"{directive}={prefix}{replacement}\n")
        changed = True

    if not changed:
        return False
    for refs in references:
        doc = mapping(json.loads(refs.read_text()), "credential references")
        if "parameters" not in doc:
            # A unit already loaded by systemd can still use the old field.
            doc.update(parameters=doc["secrets"], region=settings.region, mount=settings.mount)
            swap.atomic_json(refs, doc)
    live.atomic_text(unit, "".join(updated))
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    settings, agents = Settings.load(args.config)
    if not settings.legacy_secret_helper:
        parser.error("legacy credential helper path is required")

    adapter = TypeAdapter(live.LiveSettings)
    for name, raw in agents.items():
        deployment = adapter.validate_python(raw)
        # Update rollback candidates before the installed unit. The bundle unit is separate.
        candidates = sorted(Path(deployment.root).glob("sha256-*/*.container"))
        for unit in [*candidates, Path(deployment.quadlet_path)]:
            if migrate(unit, deployment, settings, old_helper=settings.legacy_secret_helper):
                print(f"migrated credential hooks for {name}: {unit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
