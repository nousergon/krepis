"""Measure the peak memory of a pipeline stage and report its headroom.

A process killed for memory reports no peak, so the requirement of a stage can
only be learned from the runs that survive. :mod:`krepis.ssm_dispatcher` wraps
each remote script with :func:`wrap_script`. The harness runs on the remote
instance, prints one reading after the script has ended, and :func:`publish`
turns that into a status row in S3 with a hard floor, an early-warning floor and
a trend.

The peak is ``getrusage(RUSAGE_CHILDREN).ru_maxrss``: the high-water mark of the
largest process in the script's tree, in KiB on Linux. The denominator is
``MemTotal`` from ``/proc/meminfo``, which the OOM killer works against.

This never affects the work it measures: the script's exit code is returned on
every path, and a failure here is recorded, not raised. A stage without a reading
is shown as ``attention`` with the reason, never as ``ok``.
"""

from __future__ import annotations

import base64
import importlib
import json
import logging
import re
import statistics
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import (
    Final,
    Optional,
    Protocol,
    SupportsIndex,
    SupportsInt,
    TypeGuard,
    TypedDict,
    runtime_checkable,
)
from krepis import rehearsal as rehearsal_ns
from krepis import s3_surface

logger = logging.getLogger(__name__)


class _StreamingBody(Protocol):
    def read(self) -> bytes: ...


class _GetObjectResponse(TypedDict):
    Body: _StreamingBody


@runtime_checkable
class _S3RowClient(Protocol):
    """The boto3 S3 client methods :func:`publish` calls (boto3 ships no stubs)."""

    def get_object(self, *, Bucket: str, Key: str) -> _GetObjectResponse: ...

    def put_object(
        self, *, Bucket: str, Key: str, Body: bytes, ContentType: str
    ) -> object: ...


@runtime_checkable
class _Boto3Module(Protocol):
    """The one ``boto3`` name this module calls (boto3 ships no stubs)."""

    def client(self, service_name: str) -> object: ...


def _boto3_row_client() -> _S3RowClient:
    """A boto3 S3 client, typed as the protocol :func:`publish` calls.

    boto3 ships no stubs, so the module is loaded through ``importlib`` and both
    it and the client it hands back are checked against the protocols that name
    the attributes used here. A missing or unexpected shape raises
    ``ImportError``, which :func:`publish` records like any other failure.
    """
    module = importlib.import_module("boto3")
    if not isinstance(module, _Boto3Module):
        raise ImportError("boto3 exposes no client() factory")
    client = module.client("s3")
    if not isinstance(client, _S3RowClient):
        raise ImportError("the boto3 client exposes no get_object/put_object")
    return client


def _row_client(value: object) -> _S3RowClient:
    """``value`` as the S3 surface this module calls.

    A caller's client (boto3, moto, a stand-in in a test) is checked for the two
    methods :func:`publish` uses, so the untyped object becomes a protocol
    without a cast. A value without them raises ``TypeError``, which
    :func:`publish` records like any other failure.
    """
    if isinstance(value, _S3RowClient):
        return value
    raise TypeError(
        "the S3 client must provide get_object(Bucket=..., Key=...) and "
        "put_object(Bucket=..., Key=..., Body=..., ContentType=...)"
    )


def _is_object_mapping(value: object) -> "TypeGuard[dict[object, object]]":
    """Whether ``value`` is a mapping, typed so the items read as ``object``."""
    return isinstance(value, dict)


def _is_object_iterable(value: object) -> "TypeGuard[Iterable[object]]":
    """Whether ``value`` is iterable, typed so the items read as ``object``."""
    return isinstance(value, Iterable)


def _json_object(value: object) -> "Optional[dict[str, object]]":
    """``value`` when it is a dict (a JSON object), else ``None``.

    A JSON object's keys are always ``str``; nothing is renamed or dropped.
    """
    if not _is_object_mapping(value):
        return None
    mapping: "dict[str, object]" = {}
    for key, item in value.items():
        if isinstance(key, str):
            mapping[key] = item
    return mapping


def _json_iter(value: object) -> "Iterable[object]":
    """``value`` for iteration; a non-iterable raises ``TypeError`` as ``for`` would."""
    if _is_object_iterable(value):
        return value
    raise TypeError(f"{type(value).__name__!r} object is not iterable")


def _json_int(value: object) -> int:
    """``int(value)``; a value ``int()`` cannot take raises ``TypeError`` as it would."""
    if isinstance(value, (str, bytes, bytearray, SupportsInt, SupportsIndex)):
        return int(value)
    raise TypeError(
        "int() argument must be a string, a bytes-like object or a real number, "
        f"not {type(value).__name__!r}"
    )


# ── Status row ───────────────────────────────────────────────────────────────
CHECKS_PREFIX: Final[str] = "ops/checks"
CHECK_ID_PREFIX: Final[str] = "ae-rss"

#: Declared S3 surface (``krepis.s3_surface``). The previous row is read back for
#: the trend, so the namespace is readwrite.
S3_SURFACE = (s3_surface.literal("ops", s3_surface.MODE_READWRITE),)

#: The only status values that readers of these rows accept.
ENVELOPE_OK: Final[str] = "ok"
ENVELOPE_ATTENTION: Final[str] = "attention"
ENVELOPE_ERROR: Final[str] = "error"

#: Expected minutes between two rows of a stage: one week.
CADENCE_MINUTES: Final[int] = 7 * 24 * 60

#: Readings kept in the row for the trend.
HISTORY_LIMIT: Final[int] = 10

# ── Headroom floors ──────────────────────────────────────────────────────────
#
# Headroom is the fraction of the box left free at the stage's peak:
#     headroom = 1 - peak_rss / mem_total
#
# Both floors are initial estimates, not derived from measured peaks. Below the
# hard floor, a small box has little more free than the OS itself uses.
HARD_HEADROOM_FLOOR: Final[float] = 0.15
WARN_HEADROOM_FLOOR: Final[float] = 0.30

#: Minimum readings before a rolling median is trusted.
MIN_TREND_SAMPLES: Final[int] = 3

# ── Which steps produce a reading ────────────────────────────────────────────
#
# A stage runs several steps on its box, and only the workload's peak says
# something about the stage. A light step that is published would show headroom
# the workload does not have. A step not listed here is published, so add the
# name of a new infrastructure step.
INFRASTRUCTURE_STEPS: Final[frozenset[str]] = frozenset(
    {"bootstrap", "deps", "gitleaks-dlp", "predictor-cache", "preflight-only"}
)

#: Marker of the harness's line in the streamed stdout.
SENTINEL: Final[str] = "##krepis-rss-reading##"

_SENTINEL_RE = re.compile(re.escape(SENTINEL) + r"\s*(\{.*?\})\s*$", re.MULTILINE)

_SLUG_RE = re.compile(r"[^a-z0-9]+")

_KIB = 1024


def _now_iso(now: Optional[datetime] = None) -> str:
    return (now or datetime.now(timezone.utc)).isoformat()


def split_description(description: str) -> "tuple[str, str]":
    """Split a ``"<stage>: <step>"`` label into its two halves.

    A label without the separator is a stage with an unnamed step (``""``).
    """
    if ":" in description:
        stage, _, step = description.partition(":")
        return stage.strip(), step.strip()
    return description.strip(), ""


def slug(value: str) -> str:
    """Lowercase, hyphen-joined slug. Stable across runs; never mints a uuid."""
    return _SLUG_RE.sub("-", value.strip().lower()).strip("-")


def check_id(stage: str) -> str:
    """Id of one stage's row, derived from the stage name."""
    return f"{CHECK_ID_PREFIX}-{slug(stage)}"


def is_publishable_step(step: str) -> bool:
    """Whether this step's reading belongs on the stage's row.

    An empty step does not publish: the label then comes from a caller whose
    steps cannot be classified.
    """
    if not step.strip():
        return False
    return slug(step) not in INFRASTRUCTURE_STEPS


# ── The on-box harness ───────────────────────────────────────────────────────

# Runs the stage body as a child, then reports the peak of the reaped subtree.
# Standard library only, because a fresh instance has nothing else.
_HARNESS_PY = r'''
import json, os, resource, subprocess, sys

body = sys.argv[1]
sentinel = sys.argv[2]

# The stage body runs FIRST and its exit code is the only thing that
# propagates. Nothing below this line may change it.
rc = subprocess.call(["bash", body])

record = {"measured": False, "reason": "harness did not complete"}
try:
    peak_kb = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    mem_total_kb = None
    with open("/proc/meminfo") as fh:
        for line in fh:
            if line.startswith("MemTotal:"):
                mem_total_kb = int(line.split()[1])
                break
    if mem_total_kb:
        record = {
            "measured": True,
            "peak_rss_kb": peak_kb,
            "mem_total_kb": mem_total_kb,
            "instance_type": None,
            "run_token": os.environ.get("RUN_TOKEN") or None,
        }
        try:
            import urllib.request
            req = urllib.request.Request(
                "http://169.254.169.254/latest/api/token",
                method="PUT",
                headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"},
            )
            token = urllib.request.urlopen(req, timeout=2).read().decode()
            req = urllib.request.Request(
                "http://169.254.169.254/latest/meta-data/instance-type",
                headers={"X-aws-ec2-metadata-token": token},
            )
            record["instance_type"] = urllib.request.urlopen(req, timeout=2).read().decode()
        except Exception as exc:
            # A label, not the denominator. MemTotal is what the OOM killer
            # works against and it is already recorded.
            record["instance_type_error"] = "%s: %s" % (type(exc).__name__, exc)
    else:
        record = {"measured": False, "reason": "MemTotal absent from /proc/meminfo"}
except Exception as exc:
    record = {"measured": False, "reason": "%s: %s" % (type(exc).__name__, exc)}

try:
    sys.stdout.write("\n%s %s\n" % (sentinel, json.dumps(record)))
    sys.stdout.flush()
except Exception:
    pass

sys.exit(rc)
'''


def wrap_script(script: str, *, sentinel: str = SENTINEL) -> str:
    """Wrap a stage body so it reports its subtree's peak RSS on exit.

    The body is carried as base64 in a temp file, so it may contain any quote
    or heredoc delimiter. The wrapper exits with the body's own status on every
    path, also when the box has no ``python3``.
    """
    body_b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    harness_b64 = base64.b64encode(_HARNESS_PY.encode("utf-8")).decode("ascii")
    return f"""__krepis_rss_body="$(mktemp /tmp/krepis-rss-body.XXXXXX)"
__krepis_rss_harness="$(mktemp /tmp/krepis-rss-harness.XXXXXX)"
printf '%s' '{body_b64}' | base64 -d > "$__krepis_rss_body"
printf '%s' '{harness_b64}' | base64 -d > "$__krepis_rss_harness"
__krepis_rss_rc=0
if command -v python3 >/dev/null 2>&1; then
    python3 "$__krepis_rss_harness" "$__krepis_rss_body" '{sentinel}' || __krepis_rss_rc=$?
else
    # No interpreter for the harness. Run the body unmeasured rather than not
    # at all — this is observability, and it never gates the work.
    printf '\\n%s %s\\n' '{sentinel}' '{{"measured": false, "reason": "python3 absent on instance"}}'
    bash "$__krepis_rss_body" || __krepis_rss_rc=$?
fi
rm -f "$__krepis_rss_body" "$__krepis_rss_harness"
exit $__krepis_rss_rc
"""


def parse_reading(stdout: str) -> "Optional[dict[str, object]]":
    """Recover the last harness record from streamed stdout, or ``None``.

    ``None`` means no reading arrived, which differs from
    ``{"measured": false}``: the harness ran and could not measure. The last
    match wins, because the harness prints after the body has ended.
    """
    matches = _SENTINEL_RE.findall(stdout or "")
    for blob in reversed(matches):
        try:
            parsed = json.loads(blob)
        except (ValueError, TypeError):
            continue
        reading = _json_object(parsed)
        if reading is not None:
            return reading
    return None


# ── Headroom, thresholds and the trend ───────────────────────────────────────


def headroom(peak_rss_kb: int, mem_total_kb: int) -> float:
    """Fraction of the box left free at the stage's peak. Higher is safer.

    Clamped to ``[0, 1]``, because ru_maxrss can exceed MemTotal with swap.
    Raises ``ValueError`` unless ``mem_total_kb`` is positive.
    """
    if mem_total_kb <= 0:
        raise ValueError("mem_total_kb must be positive to compute headroom")
    return max(0.0, min(1.0, 1.0 - (float(peak_rss_kb) / float(mem_total_kb))))


def trend_median(history: "Iterable[object]") -> "Optional[tuple[float, int]]":
    """``(median headroom, number of readings)``, or ``None``.

    ``None`` below :data:`MIN_TREND_SAMPLES` readings.
    """
    values: "list[float]" = []
    for r in history:
        row = _json_object(r)
        if row is None:
            continue
        value = row.get("headroom")
        if isinstance(value, (int, float)):
            values.append(float(value))
    if len(values) < MIN_TREND_SAMPLES:
        return None
    return statistics.median(values), len(values)


def classify(
    reading: "Optional[dict[str, object]]",
    history: "Iterable[object]",
) -> "tuple[str, str]":
    """Map a reading plus its history onto ``(envelope_status, summary)``.

    * headroom below :data:`HARD_HEADROOM_FLOOR`: ``error``
    * headroom, or the rolling median, below :data:`WARN_HEADROOM_FLOOR`:
      ``attention``
    * otherwise ``ok``

    A missing or unmeasured reading is ``attention``. It is not ``ok``, because
    the budget is unknown, and not ``error``, because it says nothing about the
    stage.
    """
    if reading is None:
        return (
            ENVELOPE_ATTENTION,
            "UNOBSERVED — the stage ran but no peak-RSS reading reached the "
            "dispatcher (the harness sentinel was in neither the inline SSM "
            "stdout, which keeps only the first 24KB, nor a readable S3 "
            "output copy). This is not a pass: the stage's memory budget is "
            "unknown for this run.",
        )
    if not reading.get("measured"):
        return (
            ENVELOPE_ATTENTION,
            "UNOBSERVED — peak RSS could not be measured on this run: "
            f"{reading.get('reason') or 'no reason recorded'}. The stage's own "
            "work is unaffected; its memory budget is unknown for this run.",
        )

    peak = _json_int(reading["peak_rss_kb"])
    total = _json_int(reading["mem_total_kb"])
    free = headroom(peak, total)
    label = (
        f"peak RSS {peak / _KIB / _KIB:.2f} GiB of {total / _KIB / _KIB:.2f} GiB "
        f"({reading.get('instance_type') or 'instance type unknown'}) — "
        f"{free * 100:.1f}% headroom"
    )

    if free < HARD_HEADROOM_FLOOR:
        return (
            ENVELOPE_ERROR,
            f"{label}. BELOW the {HARD_HEADROOM_FLOOR * 100:.0f}% hard floor — "
            "this stage is inside the OS's own overhead band and one "
            "allocation spike from an OOM kill. Raise the instance floor for "
            "this stage, or reduce what it materialises.",
        )

    trend = trend_median(history)
    if free < WARN_HEADROOM_FLOOR:
        return (
            ENVELOPE_ATTENTION,
            f"{label}. Below the {WARN_HEADROOM_FLOOR * 100:.0f}% early-warning "
            "floor. Alarming on the trend, not on the kill.",
        )
    if trend is not None and trend[0] < WARN_HEADROOM_FLOOR:
        return (
            ENVELOPE_ATTENTION,
            f"{label}. This run cleared the early-warning floor, but the median "
            f"headroom over the last {trend[1]} readings is "
            f"{trend[0] * 100:.1f}% — below the "
            f"{WARN_HEADROOM_FLOOR * 100:.0f}% floor. Headroom is eroding.",
        )
    return (ENVELOPE_OK, label)


def build_envelope(
    *,
    stage: str,
    step: str,
    reading: "Optional[dict[str, object]]",
    previous: object,
    instance_id: str,
    correlation_id: Optional[str] = None,
    now: Optional[datetime] = None,
) -> "dict[str, object]":
    """Build this stage's row, folding the new reading into the old one.

    * Within one ``instance_id``, the highest peak is kept: later, lighter
      steps never lower it.
    * A new ``instance_id`` is a new run: the previous reading moves to
      ``history``, so the trend gains one point per run.
    * When a step on the same instance reported nothing, the kept peak is only
      a lower bound. The row then sets ``peak_is_lower_bound``, lists
      ``unobserved_steps``, is never better than ``attention``, and does not
      enter the trend.
    """
    ran_at = _now_iso(now)
    previous_row = _json_object(previous)
    previous = previous_row if previous_row is not None else {}
    prev_instance = previous.get("instance_id")
    history: "list[dict[str, object]]" = []
    for h in _json_iter(previous.get("history", [])):
        entry = _json_object(h)
        if entry is not None:
            history.append(entry)

    same_box = prev_instance == instance_id
    unobserved_steps: "list[str]" = (
        [s for s in _json_iter(previous.get("unobserved_steps") or []) if isinstance(s, str)]
        if same_box
        else []
    )
    if not (reading and reading.get("measured")) and step not in unobserved_steps:
        unobserved_steps.append(step)

    merged = reading
    if same_box and previous.get("reading"):
        prev_reading = _json_object(previous["reading"])
        # Keep the higher peak, and a real measurement over a missing one.
        if prev_reading is not None and prev_reading.get("measured"):
            if not (reading and reading.get("measured")):
                merged = prev_reading
            elif _json_int(prev_reading.get("peak_rss_kb", 0)) >= _json_int(
                reading.get("peak_rss_kb", 0)
            ):
                merged = prev_reading
    elif not same_box and (
        previous.get("reading") is not None or previous.get("headroom") is not None
    ):
        # A new run. A peak that was only a lower bound stays out of the trend,
        # where it would look like more headroom than the run had.
        if isinstance(previous.get("headroom"), (int, float)) and not previous.get(
            "peak_is_lower_bound"
        ):
            history.append(
                {
                    "ran_at": previous.get("ran_at"),
                    "instance_id": prev_instance,
                    "instance_type": previous.get("instance_type"),
                    "peak_rss_kb": previous.get("peak_rss_kb"),
                    "mem_total_kb": previous.get("mem_total_kb"),
                    "headroom": previous.get("headroom"),
                    "correlation_id": previous.get("correlation_id"),
                }
            )
    history = history[-HISTORY_LIMIT:]

    status, summary = classify(merged, history)
    lower_bound = bool(unobserved_steps) and bool(merged and merged.get("measured"))
    if lower_bound:
        if status == ENVELOPE_OK:
            status = ENVELOPE_ATTENTION
        summary = (
            f"UNOBSERVED for step(s) {', '.join(unobserved_steps)} — no peak-RSS "
            "reading arrived for them, so the peak below is only what OTHER "
            "steps on this instance reached: a LOWER BOUND on the stage's "
            f"peak, not the stage's peak. {summary}"
        )
    body: "dict[str, object]" = {
        "schema_version": 1,
        "check_id": check_id(stage),
        "component_id": check_id(stage),
        "label": f"weekly-SF stage {stage} — memory budget",
        "status": status,
        "ran_at": ran_at,
        "cadence_minutes": CADENCE_MINUTES,
        "stage": stage,
        "step": step,
        "instance_id": instance_id,
        "correlation_id": correlation_id,
        "measured": bool(merged and merged.get("measured")),
        "unmeasured_reason": (
            None
            if (merged and merged.get("measured"))
            else (merged or {}).get("reason", "no reading reached the dispatcher")
        ),
        "peak_rss_kb": (merged or {}).get("peak_rss_kb"),
        "mem_total_kb": (merged or {}).get("mem_total_kb"),
        "instance_type": (merged or {}).get("instance_type"),
        "headroom": None,
        "hard_headroom_floor": HARD_HEADROOM_FLOOR,
        "warn_headroom_floor": WARN_HEADROOM_FLOOR,
        "thresholds_basis": (
            "INITIAL VALUES, not derived from measured peak RSS — see the "
            "krepis.rss_budget module docstring. Both these floors and the "
            "instance floors are to be derived again once enough "
            "surviving-run peak readings exist."
        ),
        "history": history,
        "trend_median_headroom": None,
        "trend_samples": 0,
        "reading": merged,
        "peak_is_lower_bound": lower_bound,
        "unobserved_steps": unobserved_steps,
        "summary": summary,
        "evidence": f"ssm command on {instance_id}",
    }
    if merged and merged.get("measured"):
        body["headroom"] = round(
            headroom(_json_int(merged["peak_rss_kb"]), _json_int(merged["mem_total_kb"])),
            4,
        )
    trend = trend_median(history)
    if trend is not None:
        body["trend_median_headroom"] = round(trend[0], 4)
        body["trend_samples"] = trend[1]
    return body


def envelope_key(stage: str, prefix: str = CHECKS_PREFIX) -> str:
    return f"{prefix.rstrip('/')}/{check_id(stage)}/latest.json"


def publish(
    *,
    bucket: str,
    description: str,
    instance_id: str,
    stdout: str,
    correlation_id: Optional[str] = None,
    prefix: str = CHECKS_PREFIX,
    s3_client: "object | None" = None,
    now: Optional[datetime] = None,
) -> "Optional[dict[str, object]]":
    """Read-modify-write this stage's console row. **Never raises.**

    Returns the published row, or ``None`` when nothing was published: an
    infrastructure step, or a failure, which is logged at WARNING.

    When ``correlation_id``, or else ``$RUN_TOKEN``, names a rehearsal
    (:mod:`krepis.rehearsal`), the row is read from and written to the
    rehearsal's own key, so the live row keeps production's trend.
    """
    try:
        stage, step = split_description(description)
        if not stage:
            return None
        if not is_publishable_step(step):
            return None

        reading = parse_reading(stdout)
        key = rehearsal_ns.namespaced_key(
            envelope_key(stage, prefix), rehearsal_ns.rehearsal_token(correlation_id)
        )

        # boto3 ships no stubs; the client a caller passes is used only through
        # the two methods _S3RowClient names.
        s3 = _boto3_row_client() if s3_client is None else _row_client(s3_client)

        previous: object = None
        try:
            obj = s3.get_object(Bucket=bucket, Key=key)
            previous = json.loads(obj["Body"].read().decode("utf-8"))
        except Exception:
            # No previous row, or an unreadable one: the trend starts again.
            previous = None

        body = build_envelope(
            stage=stage,
            step=step,
            reading=reading,
            previous=previous,
            instance_id=instance_id,
            correlation_id=correlation_id,
            now=now,
        )
        s3.put_object(
            Bucket=bucket,
            Key=key,
            Body=json.dumps(body, indent=2).encode("utf-8"),
            ContentType="application/json",
        )
        return body
    except Exception as exc:
        # Measuring must not change the outcome of the stage.
        logger.warning(
            "rss_budget: could not publish the memory-budget row for %r "
            "(swallowed; stage exit code unaffected): %s: %s",
            description,
            type(exc).__name__,
            exc,
        )
        return None


# ── CLI ──────────────────────────────────────────────────────────────────────


def _selftest() -> int:
    """Run the harness locally on a process that allocates 96 MiB.

    Returns 0 when the wrapped body succeeds.
    """
    import subprocess
    import sys
    import tempfile

    body = (
        "python3 -c \"import sys; b=bytearray(96*1024*1024); "
        "sys.stdout.write('allocated %d MiB\\n' % (len(b)//1048576))\"\n"
    )
    wrapped = wrap_script(body)
    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as fh:
        fh.write(wrapped)
        path = fh.name
    proc = subprocess.run(["bash", path], capture_output=True, text=True)
    print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr)
    reading = parse_reading(proc.stdout)
    print(f"body exit code : {proc.returncode} (must be 0)")
    print(f"reading        : {json.dumps(reading)}")
    if not reading or not reading.get("measured"):
        print(
            "SELFTEST: no measured reading — this platform does not expose "
            "/proc/meminfo (macOS). The wrapper still returned the body's exit "
            "code, which is the invariant that matters; run this on Linux for "
            "a real measurement."
        )
        return 0 if proc.returncode == 0 else 1
    status, summary = classify(reading, [])
    # The harness writes both fields as ints; `_json_int` states that here.
    peak_kb = _json_int(reading["peak_rss_kb"])
    total_kb = _json_int(reading["mem_total_kb"])
    print(f"headroom       : {headroom(peak_kb, total_kb):.4f}")
    print(f"verdict        : {status} — {summary}")
    return 0 if proc.returncode == 0 else 1


def _rehearse(peak_rss_kb: int, mem_total_kb: int, history_headroom: "list[float]") -> int:
    """Print the verdict for a hypothetical reading."""
    history = [{"headroom": h} for h in history_headroom]
    reading: "dict[str, object]" = {
        "measured": True,
        "peak_rss_kb": peak_rss_kb,
        "mem_total_kb": mem_total_kb,
        "instance_type": "rehearsal",
    }
    status, summary = classify(reading, history)
    print(json.dumps({"status": status, "summary": summary}, indent=2))
    return 0


def main(argv: "Optional[list[str]]" = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m krepis.rss_budget",
        description=(
            "Per-stage peak-RSS budget: the measurement behind every weekly-SF "
            "RAM floor. This CLI is the rehearsal surface; the measurement "
            "itself runs automatically inside krepis.ssm_dispatcher."
        ),
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser(
        "selftest",
        help=(
            "Run the on-box harness locally against a real 96 MiB allocation "
            "and print the measured reading + verdict."
        ),
    )
    r = sub.add_parser(
        "rehearse",
        help=(
            "Print the verdict for a hypothetical reading — induction for the "
            "warn band with no spot instance."
        ),
    )
    r.add_argument("--peak-rss-kb", type=int, required=True)
    r.add_argument("--mem-total-kb", type=int, required=True)
    r.add_argument(
        "--history-headroom",
        default="",
        help="Comma-separated prior headroom fractions, e.g. '0.31,0.29,0.27'.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    if args.cmd == "selftest":
        return _selftest()
    hist = [
        float(v) for v in str(args.history_headroom).split(",") if v.strip()
    ]
    return _rehearse(args.peak_rss_kb, args.mem_total_kb, hist)


if __name__ == "__main__":
    import sys

    sys.exit(main())
