"""In-process DLP scan for request bodies — the Lambda-safe counterpart to
``llm_egress_proxy.py``.

The egress proxy is a **localhost** HTTP gateway (``127.0.0.1:8990``) that
scans outbound LLM request bodies before forwarding them upstream. It covers
the laptop and dashboard-box paths, but Lambda cannot reach ``127.0.0.1``,
and no Lambda is configured to reach a proxy anywhere else
(``alpha-engine-config-I4927``).

This module extracts the scan logic into a **caller-side hook** that runs
inside the same process — no network hop, no separate service, works on
Lambda without a VPC. It is the *in-process* tier of DLP enforcement
(``llm-egress-proxy-policy`` §2a: voluntary tier — the caller hooks itself
rather than being network-compelled) and pairs with the existing CI guard
tests that catch call-sites bypassing the shared client (config#4459).

**Coverage:** this module scans request bodies that pass through
:class:`krepis.llm.LLMClient`, which refuses one that holds a secret, and those that
pass through the router (``krepis.router_host.request_scan``), which sends it on
without the secret (:func:`redact_request`). It does NOT cover call-sites that construct
their own provider SDK clients directly — those are caught by CI guard
tests, not by runtime enforcement. Full network-layer interception (VPC /
route-table compulsion, the SOTA tier) remains the long-term posture;
this module closes the immediate gap at the chokepoint that fleet code
already uses.

**Dependency:** gitleaks must be on ``PATH`` at runtime. Its config
(``gitleaks-egress.toml`` + its ``[extend]`` chain) is **shipped as krepis
package data** (``krepis/dlp_config/``) and therefore present in every
context that can import krepis — Lambda, an ephemeral EC2 spot box, a CI
runner, a laptop, a container. An operator-managed directory still wins
when one exists: ``$KREPIS_GITLEAKS_DIR``, then
``/opt/{llm,groom,drain}-llm-routing``, then the packaged copy.

Until 2026-09-09 there was no packaged copy, so the resolver's last resort
was the string ``/opt/llm-routing`` whether or not anything was there, and
any context without that directory failed CLOSED on **every** outbound LLM
call. That was filed four times against four substrates
(``alpha-engine-config-I7913`` laptop, ``-I7719`` CI runner, ``-I9972``
crucible-v2 spot box, ``-I9407`` backtester tests), fixed on none, and ran
for 27 days undetected on the data-collector flow-doctor diagnosis path.
Provisioning a directory per substrate is a control that has to be
re-installed everywhere the code can run; packaging it is a control that
cannot be missing.

The gitleaks **binary** is still an environment dependency — a Go binary
krepis cannot ship in a wheel. Call :func:`preflight` at startup (or
``python -m krepis.session_dlp preflight``) to assert readiness where a
first outbound call would otherwise be the discovery mechanism.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time as _time
from collections import OrderedDict
from typing import Callable, Dict, Iterator, List, NamedTuple, Optional, Set, Tuple, Union, cast

logger = logging.getLogger(__name__)

__all__ = [
    "DLPVerdict",
    "DLPBlockError",
    "check_request",
    "redact_request",
    "scan_request",
    "DLP_DISABLED",
    "DLP_BLOCKED",
    "DLP_SCAN_ERROR",
    "DLP_OK",
    "dlp_enabled",
    "packaged_gitleaks_dir",
    "preflight",
    "DLPPreflight",
]

# ── verdict constants ────────────────────────────────────────────────────

DLP_OK = "ok"
"""Scan completed; no secrets found."""

DLP_BLOCKED = "dlp_block"
"""A gitleaks finding was confirmed — the request should be blocked."""

DLP_SCAN_ERROR = "scan_error"
"""The scanner itself failed (config, binary, timeout) — fail-closed."""

DLP_DISABLED = "dlp_disabled"
"""DLP scanning is administratively disabled (env / feature flag)."""


def dlp_enabled() -> bool:
    """True unless DLP scanning is explicitly disabled via env."""
    return os.environ.get("KREPIS_DLP_DISABLED", "").lower() not in (
        "1", "true", "yes",
    )


# ── config resolution ────────────────────────────────────────────────────

# The gitleaks ruleset shipped inside the wheel. Both files live in the same
# package directory, which matters: ``gitleaks-egress.toml``'s ``[extend].path``
# is relative and gitleaks resolves it against the PROCESS CWD, so the scan
# below runs with ``cwd=GITLEAKS_DIR`` and the two files must be siblings.
_PACKAGED_CONFIG_DIRNAME = "dlp_config"
_ENTRY_CONFIG_FILENAME = "gitleaks-egress.toml"

# Operator-managed directories, in precedence order. A box that manages its own
# ruleset keeps it; the packaged copy is the floor, not an override.
_OPERATOR_CONFIG_DIRS = (
    "/opt/llm-routing",
    "/opt/groom-llm-routing",
    "/opt/drain-llm-routing",
)


def packaged_gitleaks_dir() -> Optional[str]:
    """Filesystem path of the gitleaks ruleset shipped with krepis, or None.

    gitleaks is a subprocess: it needs a real directory on disk, both for
    ``--config`` and as the cwd its relative ``[extend].path`` resolves
    against. ``importlib.resources.files()`` is the correct accessor, but it
    returns a ``Traversable`` that need not be a real path (a zipimported
    krepis has none). Rather than extract to a temp directory whose lifetime
    nothing owns, this returns ``None`` in that case and the caller fails loud
    with a message naming the missing config — the same fail-closed outcome as
    any other unusable ruleset, never a silent skip.
    """
    candidates = []
    try:
        from importlib.resources import files as _files

        candidates.append(str(_files("krepis") / _PACKAGED_CONFIG_DIRNAME))
    except Exception:  # noqa: BLE001 - see __file__ fallback immediately below
        # importlib.resources can raise for a namespace package or an exotic
        # loader. That is not a reason to give up: __file__ answers the same
        # question for every ordinary install, and a genuinely unresolvable
        # ruleset still returns None below and fails closed at scan time.
        pass
    candidates.append(
        os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     _PACKAGED_CONFIG_DIRNAME)
    )
    for d in candidates:
        if os.path.isfile(os.path.join(d, _ENTRY_CONFIG_FILENAME)):
            return d
    return None


def _gitleaks_dir() -> str:
    """Resolve the gitleaks config directory.

    ``$KREPIS_GITLEAKS_DIR``, then the operator ``/opt`` directories, then the
    ruleset packaged inside krepis.

    Each candidate is tested for the ENTRY CONFIG FILE, not merely for the
    directory existing. A present-but-empty ``/opt/llm-routing`` — the shape a
    half-finished bootstrap leaves behind — used to satisfy ``os.path.isdir``
    and shadow every remaining candidate, turning a provisioning slip into a
    total egress outage with the packaged copy sitting unused on the same disk.
    """
    env_dir = os.environ.get("KREPIS_GITLEAKS_DIR")
    if env_dir and os.path.isfile(os.path.join(env_dir, _ENTRY_CONFIG_FILENAME)):
        return env_dir
    for candidate in _OPERATOR_CONFIG_DIRS:
        if os.path.isfile(os.path.join(candidate, _ENTRY_CONFIG_FILENAME)):
            return candidate
    packaged = packaged_gitleaks_dir()
    if packaged is not None:
        return packaged
    # Nothing resolved — including the packaged copy, which means krepis itself
    # is installed in a form whose package data is unreadable. Return the
    # conventional path so the scan-time error names something an operator can
    # act on; the scan fails closed either way.
    return _OPERATOR_CONFIG_DIRS[0]


GITLEAKS_DIR = _gitleaks_dir()
GITLEAKS_CONFIG = os.path.join(GITLEAKS_DIR, "gitleaks-egress.toml")
GITLEAKS_BIN = shutil.which("gitleaks") or "gitleaks"
GITLEAKS_TIMEOUT_S = 8

_EXTEND_PATH_RE = re.compile(
    r'^\s*\[extend\]\s*$.*?^\s*path\s*=\s*"([^"]+)"', re.M | re.S
)


def _verify_gitleaks_config_chain_at(config_dir: str) -> Optional[str]:
    """Verify the entry config in *config_dir* and its ``[extend]`` chain resolve.

    ``gitleaks-egress.toml`` extends its parent by a path that is **relative to
    the gitleaks process's CWD**, not to the referencing config file's
    directory (see the module docstring and the toml's own header). The caller
    invokes gitleaks with ``cwd=config_dir``, so the extend target must resolve
    relative to *config_dir*. Checking that here — before shelling out — turns
    a misconfigured chain into a message naming exactly the missing file,
    instead of a bare ``gitleaks exited 1`` that a caller has to re-derive from
    stderr.

    Returns ``None`` if the chain resolves; otherwise an error string naming
    the missing file. Parametrised by directory so :func:`preflight` can grade
    a candidate without mutating module state.
    """
    config = os.path.join(config_dir, _ENTRY_CONFIG_FILENAME)
    if not os.path.isfile(config):
        return f"gitleaks config not found: {config!r}"
    try:
        with open(config, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError as exc:
        return f"gitleaks config unreadable: {config!r} ({exc})"
    m = _EXTEND_PATH_RE.search(text)
    if not m:
        # No [extend] stanza — nothing further to resolve.
        return None
    extend_path = m.group(1)
    resolved = (
        extend_path
        if os.path.isabs(extend_path)
        else os.path.join(config_dir, extend_path)
    )
    if not os.path.isfile(resolved):
        return (
            f"gitleaks [extend].path {extend_path!r} in {config!r} "
            f"resolves to {resolved!r} (against GITLEAKS_DIR={config_dir!r}), "
            "which does not exist"
        )
    return None


def _verify_gitleaks_config_chain() -> Optional[str]:
    """Verify the chain under the module-resolved :data:`GITLEAKS_DIR`."""
    return _verify_gitleaks_config_chain_at(GITLEAKS_DIR)


# ── content substitution (mirrors llm_egress_proxy.py) ────────────────────

# Large base64 blobs dominate scan time; replaced in the scan copy only.
_BASE64_BLOB_RE = re.compile(r"[A-Za-z0-9+/_-]{2000,}={0,2}")

# Canonical UUIDs trip stock generic-api-key on agent turns; they carry no
# secret material for any fleet provider.  Substituted in scan copy only.
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)

# ── leaf cache ───────────────────────────────────────────────────────────


class _LeafScanCache:
    """LRU set of string-leaf digests already scanned clean.

    Keyed on SHA-256 of the leaf content.  Invalidated wholesale whenever
    the gitleaks config chain changes on disk — a rule tightening always
    re-scans from scratch.  Thread-safe.
    """

    def __init__(self, capacity: int = 100_000) -> None:
        self._capacity = capacity
        self._clean: OrderedDict = OrderedDict()
        self._lock = threading.Lock()
        self._config_sig: Optional[tuple] = None
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _config_signature() -> tuple:
        sig = []
        paths = [GITLEAKS_CONFIG]
        try:
            with open(GITLEAKS_CONFIG, encoding="utf-8", errors="replace") as f:
                paths.extend(
                    re.findall(r'^\s*path\s*=\s*"([^"]+)"', f.read(), re.M)
                )
        except OSError:
            pass
        # Resolve every extend target against GITLEAKS_DIR before stat-ing it.
        #
        # THE SECOND INSTANCE OF I8267's CLASS, IN THE SAME FILE, AND SILENT.
        # `[extend].path` is relative BY CONTRACT (see the toml's header), and
        # `os.stat` resolves a relative path against the process cwd exactly
        # as gitleaks does. PR183 gave the SCAN its `cwd=GITLEAKS_DIR`; this
        # read never got one, so off the routing directory every extend target
        # fell into the `except OSError` below and was recorded as
        # `(path, None, None)`.
        #
        # Measured 2026-08-25 from `/tmp` at v0.59.35, with the scan itself
        # healthy: `('./gitleaks-custom.toml', None, None)`.
        #
        # It degrades in the one direction this cache must never degrade. The
        # signature then cannot change when `gitleaks-custom.toml` does — and
        # that is the file holding every fleet-specific secret shape — so
        # TIGHTENING A RULE would not invalidate the leaf cache, and content
        # already scanned clean under the looser ruleset would keep passing on
        # a cached verdict. A stale ALLOW, reported by nothing: the scan goes
        # on returning `ok`, quickly, which is exactly what a healthy cache
        # looks like.
        #
        # The loud half of this class was fixed and the quiet half was left,
        # which is the ordinary shape of a partial fix — the instance that
        # announces itself gets the patch.
        paths = [
            path if os.path.isabs(path)
            else os.path.normpath(os.path.join(GITLEAKS_DIR, path))
            for path in paths
        ]
        for p in paths:
            try:
                st = os.stat(p)
                sig.append((p, st.st_mtime_ns, st.st_size))
            except OSError:
                sig.append((p, None, None))
        return tuple(sig)

    @staticmethod
    def digest(leaf: str) -> bytes:
        return hashlib.sha256(leaf.encode("utf-8", errors="replace")).digest()

    def refresh_config(self) -> None:
        sig = self._config_signature()
        with self._lock:
            if sig != self._config_sig:
                if self._config_sig is not None:
                    logger.info(
                        "dlp scan cache cleared: gitleaks config chain changed on disk"
                    )
                self._clean.clear()
                self._config_sig = sig

    def is_clean(self, digest: bytes) -> bool:
        with self._lock:
            if digest in self._clean:
                self._clean.move_to_end(digest)
                self.hits += 1
                return True
            self.misses += 1
            return False

    def mark_clean(self, digests: list) -> None:
        with self._lock:
            for d in digests:
                self._clean[d] = True
                self._clean.move_to_end(d)
            while len(self._clean) > self._capacity:
                self._clean.popitem(last=False)

    def stats(self) -> dict:
        with self._lock:
            return {
                "size": len(self._clean),
                "capacity": self._capacity,
                "hits": self.hits,
                "misses": self.misses,
            }


_cache = _LeafScanCache()


# ── string leaf extraction ───────────────────────────────────────────────


_Path = Tuple[Union[str, int], ...]
_Container = Union[Dict[str, object], List[object]]


class _Leaf(NamedTuple):
    """One string of a decoded JSON document, and where it can be replaced."""

    path: _Path
    text: str
    container: _Container

    def replace(self, text: str) -> None:
        cast("Dict[Union[str, int], object]", self.container)[self.path[-1]] = text

    def labelled(self) -> str:
        """The text with the name of its field, as in an assignment: some rules need both."""
        field = next((part for part in reversed(self.path) if isinstance(part, str)), "")
        return json.dumps(field, ensure_ascii=False) + " = " + self.text


def _leaves(container: _Container, path: _Path = ()) -> Iterator[_Leaf]:
    """Every string value under *container*, at any depth."""
    items = container.items() if isinstance(container, dict) else enumerate(container)
    for key, value in items:
        if isinstance(value, str):
            yield _Leaf((*path, key), value, container)
        elif isinstance(value, (dict, list)):
            yield from _leaves(cast("_Container", value), (*path, key))


# ── scan ─────────────────────────────────────────────────────────────────


def scan_request(body: bytes) -> Tuple[str, str, float, float]:
    """Scan *body* (raw JSON bytes of an outbound LLM request) for secrets.

    Returns ``(verdict, reason, scan_ms, cache_ratio)``.

    *verdict* is one of :data:`DLP_OK`, :data:`DLP_BLOCKED`,
    :data:`DLP_SCAN_ERROR`, or :data:`DLP_DISABLED`.

    Incremental: only string leaves never previously scanned clean under
    the current gitleaks config chain are scanned.  Leaves overlapping a
    finding are never cached; clean leaves from a blocked request still
    are, so a caller's automatic retry of a near-identical body stays
    cheap.

    Fail-closed: a scan-infrastructure failure (missing binary, broken
    config, timeout) returns :data:`DLP_SCAN_ERROR`.  Callers should
    treat this as a block — it is NOT safe to forward unscanned.
    """
    if not dlp_enabled():
        return DLP_DISABLED, "DLP scanning administratively disabled", 0.0, 1.0

    try:
        parsed = cast(object, json.loads(body))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return DLP_BLOCKED, "request body is not valid JSON — failing closed", 0.0, 0.0

    found = _scan([leaf.text for leaf in _leaves([parsed])])
    return found.verdict, found.reason, found.scan_ms, found.cache_ratio


class _Hit(NamedTuple):
    """One finding in one scanned text."""

    text: str
    secret: str
    rule: str


class _Scan(NamedTuple):
    verdict: str
    reason: str
    scan_ms: float
    cache_ratio: float
    hits: Tuple[_Hit, ...] = ()


_SCANNED_RE = re.compile(r"scanned ~(\d+) bytes")


class _Turn:
    """One request's text, waiting for a scan. It has an error until a scan has read it."""

    __slots__ = ("text", "taken", "done", "findings", "error")

    def __init__(self, text: bytes) -> None:
        self.text = text
        self.taken = False
        self.done = threading.Event()
        self.findings: List[Dict[str, object]] = []
        self.error = "the gitleaks scan did not finish"


class _Scanner:
    """Gives every request that waits to the next gitleaks process (a group commit).

    gitleaks compiles its rules at each start: 0.6 s of CPU whatever it scans, and it has no server mode. One process
    for each request made ten requests at once cost ten starts, and on a busy host some ran out of time.
    """

    #: Processes at once: a request that scans slowly holds up one, and the others go on.
    PROCESSES = 2
    #: Text of one process that scans more than one request. The slowest text we know, one line full of
    #: near-matches, takes about 5 s for this much.
    BATCH_BYTES = 256 * 1024

    def __init__(self) -> None:
        self._slots = threading.Semaphore(self.PROCESSES)
        self._lock = threading.Lock()
        self._waiting: List[_Turn] = []

    def scan(self, text: bytes) -> _Turn:
        turn = _Turn(text)
        with self._lock:
            self._waiting.append(turn)
        with self._slots:
            while not turn.taken:
                batch = self._take()
                try:
                    self._run(batch)
                finally:
                    for each in batch:
                        each.done.set()
        _ = turn.done.wait()  # another thread may be scanning it
        return turn

    def _take(self) -> List[_Turn]:
        with self._lock:
            size, count = 0, 0
            for turn in self._waiting:
                size += len(turn.text)
                if count and size > self.BATCH_BYTES:
                    break
                count += 1
            batch, self._waiting = self._waiting[:count], self._waiting[count:]
            for turn in batch:
                turn.taken = True
        return batch

    @classmethod
    def _run(cls, batch: List[_Turn]) -> None:
        def failed(error: str) -> None:
            for turn in batch:
                turn.error = error

        # One file for each request, so that no rule matches across two of them. The report names each secret, so that
        # it can be redacted, and gitleaks makes it readable by everyone. Only the directory, which nobody else can
        # enter, protects it.
        with tempfile.TemporaryDirectory(prefix="krepis-dlp-") as scan_dir:
            source = os.path.join(scan_dir, "source")
            os.mkdir(source)
            for i, turn in enumerate(batch):
                with open(os.path.join(source, f"{i}.txt"), "wb") as scan_file:
                    _ = scan_file.write(turn.text)
            report_path = os.path.join(scan_dir, "report.json")
            try:
                result = subprocess.run(
                    [
                        GITLEAKS_BIN, "detect", "--no-git",
                        "--source", source,
                        "--config", GITLEAKS_CONFIG,
                        "--no-banner", "--exit-code", "1",
                        "--report-format", "json", "--report-path", report_path,
                    ],
                    capture_output=True, text=True, timeout=GITLEAKS_TIMEOUT_S,
                    # gitleaks-egress.toml's [extend] target is a RELATIVE path,
                    # resolved against the process CWD — not against the config
                    # file's own directory. Every consumer must run gitleaks from
                    # the config's directory or the extend chain silently fails
                    # to load (alpha-engine-config-I8267; the exact condition
                    # that blocked 100% of outbound traffic on the dashboard box
                    # in alpha-engine-config-I4451 / -I4511).
                    cwd=GITLEAKS_DIR,
                )
            except subprocess.TimeoutExpired:
                if len(batch) == 1:
                    return failed("gitleaks scan timed out")
                result = None
            except FileNotFoundError:
                return failed("gitleaks binary not found on PATH")
            if result is None:  # one of them may be the cause, so each gets the time for itself
                for turn in batch:
                    cls._run([turn])
                return
            if result.returncode not in (0, 1):
                return failed(f"gitleaks scan errored (exit {result.returncode})")
            try:
                with open(report_path, "rb") as fh:
                    findings = cast("List[Dict[str, object]]", json.loads(fh.read()))
            except (OSError, ValueError) as exc:
                stderr_tail = (result.stderr or "").strip().replace("\n", " ")[-400:]
                return failed(
                    f"gitleaks exited {result.returncode} but wrote no readable report — the scan did "
                    "NOT run (this is a scanner/config failure, NOT a secret finding). "
                    f"report_error={type(exc).__name__} gitleaks_stderr={stderr_tail!r}")
        # gitleaks skips a file that it can't open or takes for a binary one, and says so only in this count.
        read = _SCANNED_RE.search(result.stderr or "")
        if read is None or int(read[1]) != sum(len(turn.text) for turn in batch):
            return failed("gitleaks did not read the whole text")
        by_file: Dict[str, List[Dict[str, object]]] = {f"{i}.txt": [] for i in range(len(batch))}
        placed = [by_file[name].append(f) for f in findings
                  if (name := os.path.basename(str(f.get("File")))) in by_file]
        if len(placed) != len(findings) or bool(findings) != (result.returncode == 1):
            return failed("the gitleaks report does not say which request each finding is in")
        for turn, found in zip(batch, by_file.values()):
            turn.findings, turn.error = found, ""


_scanner = _Scanner()


def _new_scanner() -> None:
    """For a forked child: a lock that another thread held at the fork stays locked there."""
    global _scanner
    _scanner = _Scanner()


os.register_at_fork(after_in_child=_new_scanner)


def _scan(leaves: List[str]) -> _Scan:
    """Scan the *leaves* that were not scanned clean before. The hits hold the secrets themselves."""
    t0 = _time.monotonic()
    _cache.refresh_config()

    new_leaves: List[str] = []
    new_digests: List[bytes] = []
    seen_this_request: Set[bytes] = set()
    for leaf in leaves:
        d = _LeafScanCache.digest(leaf)
        if d in seen_this_request:
            continue
        if _cache.is_clean(d):
            continue
        seen_this_request.add(d)
        new_leaves.append(leaf)
        new_digests.append(d)

    total = len(leaves)
    cache_ratio = 1.0 if not total else 1.0 - (len(new_leaves) / total)
    if not new_leaves:
        return _Scan(DLP_OK, "", (_time.monotonic() - t0) * 1000.0, cache_ratio)

    # Flatten only the NEW leaves, tracking each leaf's line range so a
    # finding's line numbers map back to the leaf that must not be cached.
    scan_lines: List[str] = ["request"]  # gitleaks skips a text that starts like a binary file
    leaf_line_ranges: List[Tuple[int, int]] = []  # (first_line_1based, last_line_1based) per new leaf
    for leaf in new_leaves:
        substituted = _BASE64_BLOB_RE.sub(
            "[[large-blob-excluded-from-scan]]", leaf
        )
        substituted = _UUID_RE.sub("[[uuid-excluded-from-scan]]", substituted)
        lines = substituted.split("\n")
        first = len(scan_lines) + 1
        scan_lines.extend(lines)
        leaf_line_ranges.append((first, len(scan_lines)))
    scan_text = "\n".join(scan_lines).encode("utf-8", errors="replace")

    config_chain_error = _verify_gitleaks_config_chain()
    if config_chain_error:
        return _Scan(DLP_SCAN_ERROR, (
            f"{config_chain_error} — failing closed"
        ), (_time.monotonic() - t0) * 1000.0, cache_ratio)

    turn = _scanner.scan(scan_text)
    scan_ms = (_time.monotonic() - t0) * 1000.0
    if turn.error:
        return _Scan(DLP_SCAN_ERROR, f"{turn.error} — failing closed", scan_ms, cache_ratio)
    findings = turn.findings
    if not findings:
        _cache.mark_clean(new_digests)
        return _Scan(DLP_OK, "", scan_ms, cache_ratio)

    # Cache clean leaves even on a block — only leaves overlapping a
    # finding stay uncached and will be re-scanned next time.
    hits: List[_Hit] = []
    dirty_leaf_idx: Set[int] = set()
    for f in findings:
        f_start = int(cast(int, f.get("StartLine", 1)))
        f_end = int(cast(int, f.get("EndLine", f_start)))
        for i, (first, last) in enumerate(leaf_line_ranges):
            if first <= f_end and last >= f_start:
                dirty_leaf_idx.add(i)
                hits.append(_Hit(new_leaves[i], str(f.get("Secret") or ""), str(f.get("RuleID", "unknown"))))
    if not dirty_leaf_idx:  # nothing says which leaf it is
        dirty_leaf_idx = set(range(len(new_leaves)))
    _cache.mark_clean(
        [d for i, d in enumerate(new_digests) if i not in dirty_leaf_idx]
    )

    rules = sorted({str(f.get("RuleID", "unknown")) for f in findings}) or ["unknown"]
    reason = (
        f"gitleaks flagged outbound request body — rules {rules}"
    )
    return _Scan(DLP_BLOCKED, reason, scan_ms, cache_ratio, tuple(hits))


class DLPVerdict:
    """A completed DLP scan result — callers branch on :attr:`verdict`."""

    __slots__ = ("verdict", "reason", "scan_ms", "cache_ratio", "redacted")

    def __init__(self, verdict: str, reason: str, scan_ms: float, cache_ratio: float,
                 redacted: Tuple[str, ...] = ()) -> None:
        self.verdict = verdict
        self.reason = reason
        self.scan_ms = scan_ms
        self.cache_ratio = cache_ratio
        #: The rules whose findings :func:`redact_request` replaced.
        self.redacted = redacted

    @property
    def ok(self) -> bool:
        return self.verdict == DLP_OK

    @property
    def disabled(self) -> bool:
        return self.verdict == DLP_DISABLED

    @property
    def blocked(self) -> bool:
        return self.verdict == DLP_BLOCKED

    @property
    def scan_error(self) -> bool:
        return self.verdict == DLP_SCAN_ERROR

    @property
    def should_block(self) -> bool:
        """True when the caller must NOT forward the request.

        Blocks on a confirmed finding AND on scan-infrastructure failure
        (fail-closed). Only :data:`DLP_OK` and :data:`DLP_DISABLED` are
        safe to forward.
        """
        return self.verdict not in (DLP_OK, DLP_DISABLED)

    def __repr__(self) -> str:
        return (
            f"DLPVerdict({self.verdict!r}, reason={self.reason!r}, "
            f"scan={self.scan_ms:.0f}ms, cache={self.cache_ratio:.0%})"
        )


def check_request(body: bytes) -> DLPVerdict:
    """Scan *body* and return a :class:`DLPVerdict`.

    The caller checks ``.should_block`` and either proceeds or raises.
    """
    verdict, reason, scan_ms, cache_ratio = scan_request(body)
    return DLPVerdict(verdict, reason, scan_ms, cache_ratio)


# ── redaction ────────────────────────────────────────────────────────────

#: Replacing one secret can uncover another, so the result is scanned again, but not forever.
REDACTION_ATTEMPTS = 3
_WHOLE_LEAF = "[proxy-redacted: secret-content]"


def _must_stay(path: _Path) -> bool:
    """Whether the provider refuses the request once this field changed: an identifier that another
    message refers to, or reasoning that the provider signed or encrypted. Arguments of a tool that use
    the same names sit deeper, and can be redacted."""
    if path in {("previous_response_id",), ("conversation",), ("conversation", "id")}:
        return True
    if len(path) == 3:
        return (path[0] == "input" and path[2] in {
                    "id", "call_id", "item_id", "approval_request_id", "encrypted_content"}
                or path[0] == "messages" and path[2] == "tool_call_id")
    if len(path) == 5 and path[0] in {"messages", "input"}:
        return (path[2] == "tool_calls" and path[4] == "id"
                or path[2] in {"content", "thinking_blocks"}
                and path[4] in {"id", "tool_use_id", "signature", "data"})
    return False


def _redacted(leaf: _Leaf, hits: Tuple[_Hit, ...]) -> str:
    """The leaf with every secret in it replaced. It is replaced whole if a finding can't be placed in it."""
    label = leaf.labelled()
    if any(hit.text == label and (not hit.secret or hit.secret not in leaf.text) for hit in hits):
        return _WHOLE_LEAF
    text = leaf.text
    secrets = {hit.secret: hit.rule for hit in hits if hit.secret and hit.secret in text}
    for secret in sorted(secrets, key=len, reverse=True):
        if secret not in text:  # it overlapped a longer one, and a part of it may be left
            return _WHOLE_LEAF
        rule = re.sub(r"[^a-zA-Z0-9_-]", "-", secrets[secret])
        text = text.replace(secret, f"[proxy-redacted:{rule}:{len(secret)}chars]")
    return text


def redact_request(payload: Dict[str, object], *, ignore: Callable[[_Path], bool] = lambda _: False) -> DLPVerdict:
    """Scan the decoded request *payload* and replace each secret in it, in place. A string is neither
    scanned nor changed if *ignore* is true for its path.

    Only a verdict that is ``ok`` says that *payload* may be sent: its last scan was clean. In every
    other case, and after an exception, it must not be sent, and it can be half redacted.
    """
    if not dlp_enabled():
        return DLPVerdict(DLP_DISABLED, "DLP scanning administratively disabled", 0.0, 1.0)
    redacted: Set[str] = set()
    scan_ms, attempts = 0.0, 0
    while True:
        leaves = [leaf for leaf in _leaves(payload) if not ignore(leaf.path)]
        found = _scan([leaf.labelled() for leaf in leaves])
        scan_ms += found.scan_ms
        reason = found.reason
        if found.verdict == DLP_BLOCKED and attempts < REDACTION_ATTEMPTS and found.hits:
            changes = [(leaf, text) for leaf in leaves if (text := _redacted(leaf, found.hits)) != leaf.text]
            if not any(_must_stay(leaf.path) for leaf, _ in changes):
                for leaf, text in changes:
                    leaf.replace(text)
                redacted.update(hit.rule for hit in found.hits)
                attempts += 1
                continue
            reason += " in a field that can't be changed"
        return DLPVerdict(found.verdict, reason, scan_ms, found.cache_ratio, tuple(sorted(redacted)))


class DLPBlockError(RuntimeError):
    """A DLP scan blocked this request — the request MUST NOT be forwarded."""

    def __init__(self, verdict: DLPVerdict) -> None:
        super().__init__(
            f"DLP scan blocked outbound LLM request: {verdict.reason}"
        )
        self.verdict = verdict


# ── preflight ────────────────────────────────────────────────────────────


class DLPPreflight:
    """The readiness of the in-process DLP control, as a value.

    Every field here was previously discoverable only by making a real
    outbound LLM call and reading the exception — which is why a missing
    ruleset ran for 27 days on the data-collector diagnosis path before a
    human happened to read the failure text inside an alert body
    (2026-08-13 last success .. 2026-09-09; the DLP cause from 2026-09-01).
    A control whose readiness can only be learned by tripping it is a
    control nothing can monitor.
    """

    __slots__ = (
        "enabled", "config_dir", "config_source", "config_error",
        "ruleset_sha256", "packaged_sha256", "binary_path", "binary_version",
        "binary_error",
    )

    def __init__(
        self,
        *,
        enabled: bool,
        config_dir: str,
        config_source: str,
        config_error: Optional[str],
        ruleset_sha256: Optional[str],
        packaged_sha256: Optional[str],
        binary_path: Optional[str],
        binary_version: Optional[str],
        binary_error: Optional[str],
    ) -> None:
        self.enabled = enabled
        self.config_dir = config_dir
        self.config_source = config_source
        self.config_error = config_error
        self.ruleset_sha256 = ruleset_sha256
        self.packaged_sha256 = packaged_sha256
        self.binary_path = binary_path
        self.binary_version = binary_version
        self.binary_error = binary_error

    @property
    def ready(self) -> bool:
        """True only if a real scan would run and could produce a verdict.

        Administratively disabled is NOT ready. ``KREPIS_DLP_DISABLED`` is one
        environment entry away from turning the fleet's only Lambda-path DLP
        control off, and a process running with it off is otherwise
        indistinguishable from one scanning cleanly (alpha-engine-config-I10001).
        Reporting that state as ready would preserve exactly that blindness.
        """
        return self.enabled and self.config_error is None and self.binary_error is None

    @property
    def ruleset_matches_packaged(self) -> Optional[bool]:
        """Whether the resolved ruleset is byte-identical to the packaged one.

        ``None`` when either side could not be hashed. A ``False`` here is the
        observable form of ruleset divergence between the operator directory
        and the shipped copy (alpha-engine-config-I9712), which until now
        changed detection strength with nothing reporting it.
        """
        if self.ruleset_sha256 is None or self.packaged_sha256 is None:
            return None
        return self.ruleset_sha256 == self.packaged_sha256

    def to_dict(self) -> dict:
        return {
            "ready": self.ready,
            "enabled": self.enabled,
            "config_dir": self.config_dir,
            "config_source": self.config_source,
            "config_error": self.config_error,
            "ruleset_sha256": self.ruleset_sha256,
            "packaged_sha256": self.packaged_sha256,
            "ruleset_matches_packaged": self.ruleset_matches_packaged,
            "binary_path": self.binary_path,
            "binary_version": self.binary_version,
            "binary_error": self.binary_error,
        }

    def __repr__(self) -> str:
        return f"DLPPreflight(ready={self.ready}, source={self.config_source!r})"


def _config_source_for(config_dir: str) -> str:
    env_dir = os.environ.get("KREPIS_GITLEAKS_DIR")
    if env_dir and os.path.abspath(env_dir) == os.path.abspath(config_dir):
        return "env"
    if config_dir in _OPERATOR_CONFIG_DIRS:
        return "operator"
    packaged = packaged_gitleaks_dir()
    if packaged is not None and os.path.abspath(packaged) == os.path.abspath(config_dir):
        return "packaged"
    return "unresolved"


def _hash_config_chain(config_dir: str) -> Optional[str]:
    """SHA-256 over the entry config and every file its ``[extend]`` chain names.

    Hashing the chain rather than the entry file alone is the point: the entry
    config is stable boilerplate and ``gitleaks-custom.toml`` is where every
    fleet-specific secret shape lives, so a hash of the entry file alone would
    read identical across two materially different rulesets.
    """
    entry = os.path.join(config_dir, _ENTRY_CONFIG_FILENAME)
    h = hashlib.sha256()
    seen = set()
    queue = [entry]
    while queue:
        path = queue.pop(0)
        real = os.path.abspath(path)
        if real in seen:
            continue
        seen.add(real)
        try:
            with open(real, "rb") as f:
                data = f.read()
        except OSError:
            return None
        h.update(os.path.basename(real).encode("utf-8"))
        h.update(data)
        text = data.decode("utf-8", errors="replace")
        for rel in re.findall(r'^\s*path\s*=\s*"([^"]+)"', text, re.M):
            queue.append(rel if os.path.isabs(rel) else os.path.join(config_dir, rel))
    return h.hexdigest()


def _binary_probe() -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Return ``(path, version, error)`` for the gitleaks binary."""
    path = shutil.which("gitleaks")
    if not path:
        return None, None, "gitleaks binary not found on PATH"
    try:
        proc = subprocess.run(
            [path, "version"], capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return path, None, f"gitleaks binary at {path!r} is not runnable ({exc})"
    if proc.returncode != 0:
        return path, None, (
            f"gitleaks binary at {path!r} exited {proc.returncode} on `version`"
        )
    return path, (proc.stdout or proc.stderr).strip() or None, None


def preflight() -> DLPPreflight:
    """Report whether an outbound DLP scan could run here, without running one.

    Call this at process start on any substrate whose first LLM call would
    otherwise be the readiness test. It performs no scan and makes no network
    call; it resolves the ruleset, hashes the chain, and probes the binary.
    """
    config_dir = _gitleaks_dir()
    config_error = _verify_gitleaks_config_chain_at(config_dir)
    ruleset = None if config_error else _hash_config_chain(config_dir)
    packaged_dir = packaged_gitleaks_dir()
    packaged = _hash_config_chain(packaged_dir) if packaged_dir else None
    binary_path, binary_version, binary_error = _binary_probe()
    return DLPPreflight(
        enabled=dlp_enabled(),
        config_dir=config_dir,
        config_source=_config_source_for(config_dir),
        config_error=config_error,
        ruleset_sha256=ruleset,
        packaged_sha256=packaged,
        binary_path=binary_path,
        binary_version=binary_version,
        binary_error=binary_error,
    )


def _main(argv: Optional[List[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m krepis.session_dlp",
        description="Report in-process DLP readiness on this substrate.",
    )
    parser.add_argument("command", choices=["preflight"])
    parser.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args(argv)

    pf = preflight()
    if args.json:
        print(json.dumps(pf.to_dict(), indent=2, sort_keys=True))
    else:
        for key, value in sorted(pf.to_dict().items()):
            print(f"{key}: {value}")
    return 0 if pf.ready else 1


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(_main())
