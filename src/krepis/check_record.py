"""Publish a scheduled job's check record. Needs nousergon-lib, from the agent-slot-host extra."""
from __future__ import annotations

import sys
from collections.abc import Callable
from importlib import import_module
from typing import cast

from krepis.safe_errors import failure


def report(check_id: str, label: str, error: str | None, summary: str, cadence_minutes: int) -> bool:
    try:
        emit = cast(Callable[..., object], import_module("nousergon_lib.fleet_check_result").emit_result)
        return emit(check_id=check_id, label=label, status="error" if error else "ok", summary=summary,
                    cadence_minutes=cadence_minutes) is not None
    except Exception as exc:  # noqa: BLE001 - the caller reports the loss in the exit status
        print(f"check record failed: {failure(exc)}", file=sys.stderr)
        return False
