"""Tell operators about findings without making requests wait for delivery."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from threading import Lock

from krepis.safe_errors import failure

from .serve import log


class Told:
    """Deduplicate queued and delivered findings for each UTC day."""

    def __init__(self, publish: Callable[..., object] | None = None,
                 clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self._publish = publish
        self._clock = clock
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scan-alert")
        self._lock = Lock()
        self._told: set[tuple[str, tuple[str, ...], date]] = set()

    def found(self, caller: str | None, route: str, rules: Sequence[str]) -> None:
        name = caller or "unnamed"
        key = (name, tuple(sorted(set(rules))), self._clock().astimezone(timezone.utc).date())
        with self._lock:
            if key in self._told:
                return
            self._told.add(key)
        try:
            self._worker.submit(self._tell, key, route)
        except Exception as error:  # noqa: BLE001 - alert failures must not refuse requests
            self._failed(key, route, error)

    def _tell(self, key: tuple[str, tuple[str, ...], date], route: str) -> None:
        try:
            publish = self._publish
            if publish is None:
                from krepis.alerts import publish
            caller, rules, _ = key
            identity = f"request-scan:{caller}:{','.join(rules)}"
            publish(
                f"Caller {caller} sent a secret on route {route}; rules: {', '.join(rules)}.",
                severity="warning", source="router-request-scan",
                dedup_key=identity, identity_key=identity, dedup_window_min=7 * 24 * 60,
                impact="A prompt contained a secret; the router removed it or refused the request.",
                action=f"Find where {caller} puts a secret in its prompt, take it out, "
                       "and rotate the secret if it was stored or sent before.",
                auto_fix="The router removes secrets it can redact and refuses the rest; "
                         "it cannot repair the caller or rotate its secrets.",
            )
        except Exception as error:  # noqa: BLE001 - exception text can contain secrets
            self._failed(key, route, error)

    def _failed(self, key: tuple[str, tuple[str, ...], date], route: str, error: Exception) -> None:
        with self._lock:
            self._told.discard(key)
        log("scan_alert", route, "failed", caller=key[0], reason=failure(error))
