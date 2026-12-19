"""Load deployment details from an operator-controlled JSON file."""
from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import ModuleType

from pydantic import TypeAdapter

from .context import Layout, mapping


@dataclass(frozen=True)
class Settings:
    layout: Layout
    repo: str
    ref: str
    bucket: str
    check_prefix: str
    region: str
    podman: str
    state_root: str
    slot_secrets: str
    slot_cadence: int
    mount: str
    umount: str
    budget_files: tuple[str, ...] = ()
    notices: tuple[str, ...] = ()
    command_prefixes: tuple[str, ...] = ()
    command_replies: tuple[str, ...] = ()
    spot_module: str | None = None
    metrics_module: str | None = None
    metrics_table: str | None = None
    metrics_dir: str | None = None

    @classmethod
    def load(cls, path: Path) -> tuple[Settings, dict[str, object]]:
        doc = mapping(json.loads(path.read_text()), "deployment")
        slot = mapping(doc["slot"], "slot")
        settings = TypeAdapter(Settings).validate_python({**slot, "layout": doc["layout"]})
        return settings, mapping(doc.get("live", {}), "live")

    def image_repository(self, agent: str) -> str:
        return f"localhost/{self.layout.image_prefix}{agent}"

    def check_path(self, check_id: str) -> str:
        return f"{self.check_prefix.rstrip('/')}/{check_id}"


def load_integration(name: str, path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or not isinstance(spec.loader, SourceFileLoader):
        raise ValueError(f"integration module is unreadable: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
