"""No module in this repo reads a pinned secret via ``os.environ.get``.

A read of a secret with a literal ``os.environ.get(...)`` is invisible to every
CONSUMER's own secret scan once this module ships inside site-packages. This
test scans krepis's own tree on every CI run.

``nousergon_lib`` has the same scanner but depends on ``krepis.secrets``, so
importing it here would be circular. The scanner logic below is a small,
self-contained version. It has no half that scans installed packages, because
krepis has no first-party runtime dependency.
"""

from __future__ import annotations

import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"

# The secret names to look for. krepis is the home of `get_secret`,
# so any of these in a literal `os.environ.get(...)` is a defect.
_PINNED_SECRETS = frozenset(
    [
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
        "LANGCHAIN_API_KEY",
        "LANGSMITH_API_KEY",
        "VOYAGE_API_KEY",
        "POLYGON_API_KEY",
        "FMP_API_KEY",
        "FINNHUB_API_KEY",
        "FRED_API_KEY",
        "GMAIL_APP_PASSWORD",
        "GITHUB_TOKEN",
        "RAG_DATABASE_URL",
        "EDGAR_IDENTITY",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
        "LITELLM_MASTER_KEY",
    ]
)

# `secrets.py` itself is the one legitimate place a pinned-secret name is
# read via `os.environ.get` — it IS the SSM-first/env-fallback resolver
# every other module is required to route through. Excluding it here is not
# a scanner blind spot: `secrets.py`'s own reads are of the SOURCE-TOGGLE
# and per-secret NAME variables, never of a hardcoded pinned-secret literal
# (`get_secret` takes the name as an argument), so it never actually matches
# `_ENV_READ_RE` — this allowlist entry documents the intent rather than
# suppressing a real hit.
_ALLOWED_FILES: frozenset[str] = frozenset({"secrets.py"})

_ENV_READ_RE = re.compile(
    r'os\.(?:environ\.get|getenv)\(\s*["\']([A-Z_][A-Z0-9_]*)["\']'
)


def _iter_python_files():
    for path in _SRC_ROOT.rglob("*.py"):
        parts = set(path.parts)
        if parts & {".venv", "build", "tests", "node_modules", "package", "__pycache__"}:
            continue
        if path.name in _ALLOWED_FILES:
            continue
        yield path


def test_no_secret_environ_reads():
    violations: list[tuple[Path, int, str]] = []
    for path in _iter_python_files():
        text = path.read_text()
        for lineno, line in enumerate(text.splitlines(), start=1):
            for match in _ENV_READ_RE.finditer(line):
                name = match.group(1)
                if name in _PINNED_SECRETS:
                    violations.append((path.relative_to(_REPO_ROOT), lineno, name))
    assert not violations, (
        "Found os.environ.get reads of pinned secrets — use "
        "`from krepis.secrets import get_secret` instead:\n"
        + "\n".join(f"  {p}:{ln}  {name}" for p, ln, name in violations)
    )
