"""Publish a scheduled job's check record. Needs nousergon-lib, from the agent-slot-host extra."""
from __future__ import annotations

import sys
from collections.abc import Callable
from importlib import import_module
from typing import cast

from krepis.safe_errors import failure


def report(check_id: str, label: str, error: str | None, summary: str, cadence_minutes: int, *,
           findings: list[dict[str, object]] | None = None) -> bool:
    try:
        emit = cast(Callable[..., object], import_module("nousergon_lib.fleet_check_result").emit_result)
        status = "error" if error else "attention" if findings else "ok"
        return emit(check_id=check_id, label=label, status=status, summary=summary, findings=findings,
                    cadence_minutes=cadence_minutes) is not None
    except Exception as exc:  # noqa: BLE001 - the caller reports the loss in the exit status
        print(f"check record failed: {failure(exc)}", file=sys.stderr)
        return False
