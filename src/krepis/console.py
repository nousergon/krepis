"""Build links to the pages of the operations console.

    console_url("model-zoo")
    # -> "https://dashboard.nousergon.ai/model-zoo"
    console_url("eod-report", date="2026-06-22")
    # -> "https://dashboard.nousergon.ai/eod-report?date=2026-06-22"
"""

from __future__ import annotations

import os

# The host that serves the page slugs. ``console.nousergon.ai`` is another
# application and answers 404 for them.
DEFAULT_CONSOLE_BASE_URL = "https://dashboard.nousergon.ai"

#: Env var that overrides :data:`DEFAULT_CONSOLE_BASE_URL` at call time.
CONSOLE_BASE_URL_ENV = "CONSOLE_BASE_URL"


def console_url(slug: str, *, date: str | None = None, base: str | None = None) -> str:
    """Return ``{base}/{slug}``, with ``?date=`` when a date is given.

    Args:
        slug: The page's URL path, for example ``"eod-report"``.
        date: ``YYYY-MM-DD``; opens the page at that date.
        base: Base URL. Defaults to the ``CONSOLE_BASE_URL`` environment
            variable, then to :data:`DEFAULT_CONSOLE_BASE_URL`.
    """
    resolved = base or os.environ.get(CONSOLE_BASE_URL_ENV) or DEFAULT_CONSOLE_BASE_URL
    resolved = resolved.rstrip("/")
    if date:
        return f"{resolved}/{slug}?date={date}"
    return f"{resolved}/{slug}"
