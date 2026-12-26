"""Check that a pipeline stage wrote the artifacts it declares.

A Step Functions run that succeeds says that no stage threw, not that each stage
wrote something. Each stage makes this check itself, just before it exits, when
the answer is known and can be attributed.

- Shell launchers call the CLI::

      python -m krepis.stage_coverage assert --stage MyStage --run-date "$RUN_DATE"

- Lambda handlers call :func:`assert_stage_coverage` before returning.

What a stage declares comes from the ``pipeline_stages:`` and ``artifacts:``
sections of an artifact registry (YAML in S3, see :data:`REGISTRY_KEY`).

Verdicts are the ``STATUS_*`` constants, recorded by :func:`record_verdict`:

- A check that could not be made is ``UNMEASURED``: never a pass, and never a
  finding about the stage.
- A stage that declares ``output: none`` is covered by having said so.
- A stage whose own guard skipped the work passes ``not_applicable_reason``.
  That excuses staleness only: a declared artifact that does not exist is still
  ``MISSING``, because the skip does not explain that there is nothing to read.

Two dates are involved. ``run_date`` is the execution's own and groups its
verdicts. ``{date}`` and ``{trading_day}`` in a key template resolve to the last
closed trading day (:func:`resolve_cycle_date`), which differs on a weekend.

A key template may hold one ``*`` for a whole path segment that the producer
chooses. Such a key is listed, not HEADed, and the newest match counts
(:func:`_newest_match`).

The check never raises for a condition of the world, and by default never fails
the stage; ``--enforce`` changes the CLI's exit code for a finding.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from collections.abc import Iterable
from datetime import date, datetime, timezone
from typing import TYPE_CHECKING, Any, Final, Literal, Optional, Protocol, TypedDict, Union, cast

from krepis import rehearsal as rehearsal_ns
from krepis import s3_surface
from krepis.trading_calendar import last_closed_trading_day

if TYPE_CHECKING:
    from typing_extensions import Unpack

logger = logging.getLogger(__name__)


# ── Typed shapes (registry rows and the boto3 calls this module makes) ───────


class _StageRow(TypedDict, total=False):
    """One ``pipeline_stages:`` row of ``ARTIFACT_REGISTRY.yaml``."""

    stage: str
    stage_class: str
    output: str
    reason: str
    artifacts: list[str]


class _ArtifactRowBase(TypedDict):
    artifact_id: str


class _ArtifactRow(_ArtifactRowBase, total=False):
    """One ``artifacts:`` row of ``ARTIFACT_REGISTRY.yaml``."""

    s3_bucket: str
    s3_key_template: str
    refresh: str
    refresh_reason: str


class _Registry(TypedDict, total=False):
    """The two ``ARTIFACT_REGISTRY.yaml`` sections this module reads."""

    pipeline_stages: list[_StageRow]
    artifacts: list[_ArtifactRow]


class _StreamingBody(Protocol):
    def read(self) -> bytes: ...


class _GetObjectResponse(TypedDict):
    Body: _StreamingBody


class _HeadObjectResponse(TypedDict, total=False):
    LastModified: datetime


class _ListedObject(TypedDict, total=False):
    Key: str
    LastModified: datetime


class _ListObjectsPage(TypedDict, total=False):
    Contents: list[_ListedObject]


class _ListObjectsPaginator(Protocol):
    def paginate(self, *, Bucket: str, Prefix: str) -> Iterable[_ListObjectsPage]: ...


class _ClientErrorDetail(TypedDict, total=False):
    Code: str


class _ResponseMetadata(TypedDict, total=False):
    HTTPStatusCode: int


class _ClientErrorResponse(TypedDict, total=False):
    """``botocore.exceptions.ClientError.response``, the fields read here."""

    Error: _ClientErrorDetail
    ResponseMetadata: _ResponseMetadata


class _S3RegistryReader(Protocol):
    """The boto3 S3 client method :func:`load_registry` calls (boto3 ships no stubs)."""

    def get_object(self, *, Bucket: str, Key: str) -> _GetObjectResponse: ...


class _S3Prober(Protocol):
    """The boto3 S3 client methods the artifact probes call."""

    def head_object(self, *, Bucket: str, Key: str) -> _HeadObjectResponse: ...

    def get_paginator(
        self, operation_name: Literal["list_objects_v2"]
    ) -> _ListObjectsPaginator: ...


class _S3VerdictWriter(Protocol):
    """The boto3 S3 client method :func:`record_verdict` calls."""

    def put_object(
        self, *, Bucket: str, Key: str, Body: bytes, ContentType: str
    ) -> object: ...


class _S3CoverageClient(_S3RegistryReader, _S3Prober, _S3VerdictWriter, Protocol):
    """Every S3 method :func:`assert_stage_coverage` reaches."""


class _MetricDimension(TypedDict):
    Name: str
    Value: str


class _MetricDatum(TypedDict):
    MetricName: str
    Dimensions: list[_MetricDimension]
    Value: float
    Unit: str


class _CloudWatchMetrics(Protocol):
    """The boto3 CloudWatch client method :func:`record_verdict` calls."""

    def put_metric_data(
        self, *, Namespace: str, MetricData: list[_MetricDatum]
    ) -> object: ...


#: ``(outcome, payload)`` from one artifact probe — see :func:`_head`.
_ProbeResult = Union[
    tuple[Literal["present"], Optional[datetime]],
    tuple[Literal["absent"], str],
    tuple[Literal["probe_failed"], str],
]


class _UnmeasuredExtra(TypedDict, total=False):
    stage_class: str
    declared_output: str
    expected: list[str]

# ── Constants ────────────────────────────────────────────────────────────────

#: Bucket holding both the registry mirror and the verdict records.
DEFAULT_BUCKET: Final[str] = os.environ.get(
    "STAGE_COVERAGE_BUCKET", "alpha-engine-research"
)

#: Key of the artifact registry in that bucket.
REGISTRY_KEY: Final[str] = os.environ.get(
    "STAGE_COVERAGE_REGISTRY_KEY", "_freshness_monitor/ARTIFACT_REGISTRY.yaml"
)

#: Prefix under which verdicts land, one object per stage per run, because
#: parallel stages would overwrite each other in a shared object.
VERDICT_PREFIX: Final[str] = "_stage_coverage"

#: CloudWatch metric for the verdict: 1 for a covered stage, else 0, so an alarm
#: on the minimum catches a miss.
METRIC_NAMESPACE: Final[str] = "AlphaEngine"
METRIC_NAME: Final[str] = "StageCoverage"

#: The stage wrote every artifact it declared, inside this run's window.
STATUS_COVERED: Final[str] = "COVERED"
#: The stage positively declared it produces no durable artifact.
STATUS_COVERED_NO_OUTPUT: Final[str] = "COVERED_NO_OUTPUT"
#: At least one declared artifact does not exist. The real finding.
STATUS_MISSING: Final[str] = "MISSING"
#: Every declared artifact exists, but at least one is older than this run's
#: window, left over from a previous run.
STATUS_STALE: Final[str] = "STALE"
#: The assertion could not establish an answer. Never a pass, never a finding.
STATUS_UNMEASURED: Final[str] = "UNMEASURED"

#: Exit code of the CLI for a finding when ``--enforce`` is set. Not 1, which
#: an interpreter error also returns.
EXIT_COVERAGE_FAILURE: Final[int] = 3

#: Exit code of the CLI when ``--run-date`` resolves empty.
EXIT_NO_RUN_DATE: Final[int] = 4

#: Declared S3 surface (``krepis.s3_surface``). Artifact keys come from the
#: registry, so krepis cannot enumerate them.
S3_SURFACE = (
    s3_surface.literal(VERDICT_PREFIX, s3_surface.MODE_READWRITE),
    s3_surface.literal("_freshness_monitor", s3_surface.MODE_READ),
    s3_surface.caller_supplied(
        "declared artifacts are head_object-probed at keys the artifact "
        "registry names (a key carrying the producer-chosen '*' segment is "
        "list_objects_v2-probed at its fixed prefix instead); the consumer "
        "already owns those prefixes because they are the ones its own "
        "stages write",
        s3_surface.MODE_READ,
    ),
)


class StageCoverageContractError(ValueError):
    """A caller passed a missing or blank ``run_date``.

    That is a defect in the call, unlike an unreadable registry or a failed
    probe, which become :data:`STATUS_UNMEASURED`.
    """


def _require_run_date(run_date: object) -> str:
    """Return ``run_date`` as a non-empty string.

    Raises :class:`StageCoverageContractError` when it is blank. There is no
    fallback, because another date would file the verdict under another run.
    """
    text = "" if run_date is None else str(run_date).strip()
    if not text:
        raise StageCoverageContractError(
            "stage_coverage: run_date is REQUIRED and must be non-empty — it "
            "is the Step Functions execution's own run_date and the only key "
            "grouping one execution's verdicts. Pass the SF's $.run_date "
            "explicitly (CLI: --run-date; Lambda: run_date=). It is NOT the "
            "cycle date: cycle_date is derived here from "
            "last_closed_trading_day() and legitimately differs on a weekend."
        )
    return text


# ── Verdict record ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class StageVerdict:
    """The outcome of one stage's own output assertion.

    Attributes:
            stage: Name of the stage that was checked.
            status: One of the five ``STATUS_*`` constants.
            stage_class: ``product`` / ``infrastructure`` from the registry,
                or ``""`` when the stage could not be resolved.
            declared_output: The registry row's ``output`` value
                (``registered`` / ``none`` / ``variable_cardinality``).
            expected: Artifact ids the stage declares it writes.
            missing: Declared artifacts whose key does not exist.
            stale: Declared artifacts present but older than ``window_start``.
            covered: Declared artifacts present and inside the window.
            stale_conditional: The subset of ``stale`` whose registry row has
                ``refresh: conditional`` with a non-empty ``refresh_reason``.
            unmeasured: ``[(artifact_id, reason)]`` for probes that could not be
                evaluated.
            reason: Explanation, always set for ``UNMEASURED``.
            run_date: The execution's own ``run_date``, which determines the
                verdict's S3 prefix. Required despite its default; see
                :func:`_require_run_date`.
            cycle_date: The date substituted into ``{date}`` / ``{trading_day}``.
                Never a fallback for ``run_date``.
            window_start: ISO-8601 UTC instant before which an artifact counts
                as ``stale``. ``None`` disables that half; absence is still
                measured.
            recorded_at: ISO-8601 UTC instant the verdict was produced.
            enforce: Whether the caller asked for enforcement.
            not_applicable_reason: The stage's own reason for skipping the work
                in this run; ``""`` when none was given. Set on every status.
    """

    stage: str
    status: str
    stage_class: str = ""
    declared_output: str = ""
    expected: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    stale: list[str] = field(default_factory=list)
    covered: list[str] = field(default_factory=list)
    stale_conditional: list[str] = field(default_factory=list)
    unmeasured: list[tuple[str, str]] = field(default_factory=list)
    reason: str = ""
    run_date: str = ""
    cycle_date: str = ""
    window_start: str | None = None
    recorded_at: str = ""
    enforce: bool = False
    not_applicable_reason: str = ""

    def __post_init__(self) -> None:
        # Checked here so that every path that builds a verdict is covered.
        object.__setattr__(self, "run_date", _require_run_date(self.run_date))

    @property
    def is_finding(self) -> bool:
        """True for ``MISSING``, and for a ``STALE`` that is not excused.

        When nothing the stage declares was refreshed, the stage cannot be told
        from one that did not run, so that is always a finding. When some
        artifacts were refreshed, it is a finding unless every stale one is in
        :attr:`stale_conditional`. ``UNMEASURED`` says nothing about the stage
        and is never a finding.
        """
        if self.status == STATUS_MISSING:
            return True
        if self.status == STATUS_STALE:
            if not self.covered:
                return True
            return not set(self.stale).issubset(set(self.stale_conditional))
        return False

    def to_dict(self) -> dict[str, object]:
        """JSON-serialisable form (tuples flattened to lists)."""
        raw = asdict(self)
        raw["unmeasured"] = [list(pair) for pair in self.unmeasured]
        raw["is_finding"] = self.is_finding
        return raw


# ── Registry access ──────────────────────────────────────────────────────────


def load_registry(
    # Any: callers pass None with ``local_path``, and strict-mode consumers
    # pass untyped boto3 clients, which a Protocol would reject.
    s3_client: Any,  # pyright: ignore[reportExplicitAny]
    *,
    bucket: str = DEFAULT_BUCKET,
    key: str = REGISTRY_KEY,
    local_path: str | None = None,
) -> _Registry:
    """Return the parsed registry.

    ``local_path`` reads from disk instead of S3. Raises when the registry
    cannot be read or parsed.
    """
    import yaml  # imported lazily: not every consumer of this module needs it

    if local_path:
        with open(local_path, encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}

    reader = cast(_S3RegistryReader, s3_client)
    body = reader.get_object(Bucket=bucket, Key=key)["Body"].read()
    return yaml.safe_load(body) or {}


def resolve_stage_row(registry: _Registry, stage: str) -> _StageRow | None:
    """Return the ``pipeline_stages:`` row for ``stage``, or ``None``.

    ``None`` means the stage declared nothing, which is not the same as
    declaring that it writes nothing.
    """
    for row in registry.get("pipeline_stages") or []:
        if row.get("stage") == stage:
            return row
    return None


def index_artifacts(registry: _Registry) -> dict[str, _ArtifactRow]:
    """Return ``{artifact_id: row}`` for the registry's ``artifacts:`` list."""
    return {
        row["artifact_id"]: row
        for row in registry.get("artifacts") or []
        if row.get("artifact_id")
    }


# ── Cycle-date resolution ────────────────────────────────────────────────────


def resolve_cycle_date(now: datetime) -> date | None:
    """Return the last closed trading day, which ``{date}`` resolves to.

    Returns ``None`` when the calendar is unavailable.
    """
    try:
        resolved = last_closed_trading_day(now)
    except Exception:  # noqa: BLE001 — any calendar failure is UNMEASURED
        logger.warning("stage_coverage: trading calendar unavailable", exc_info=True)
        return None
    return _as_calendar_date(resolved)


def _as_calendar_date(resolved: object) -> date | None:
    """Normalise a calendar's answer to a ``date``; anything else is ``None``.

    Takes ``object`` so the checks also hold for a calendar (or a test double)
    that hands back something other than the declared ``date``.
    """
    if isinstance(resolved, datetime):
        return resolved.date()
    if isinstance(resolved, date):
        return resolved
    return None


def format_key(template: str, cycle_date: date) -> str:
    """Substitute cycle placeholders into an artifact key template.

    An unknown placeholder leaves the template as it is, so that the probe
    fails visibly instead of trying a wrong key.
    """
    iso = cycle_date.isoformat()
    try:
        return template.format(
            date=iso,
            trading_day=iso,
            cycle_label=iso,
        )
    except (KeyError, IndexError, ValueError):
        return template


# ── The pure core ────────────────────────────────────────────────────────────


def _head(s3_client: _S3Prober, bucket: str, key: str) -> _ProbeResult:
    """Probe one key. Returns ``(outcome, payload)``.

    ``outcome`` is ``"present"`` (payload = ``LastModified`` datetime),
    ``"absent"`` (payload = ``""``) or ``"probe_failed"`` (payload = reason).
    """
    try:
        head = s3_client.head_object(Bucket=bucket, Key=key)
        return "present", head.get("LastModified")
    except Exception as exc:  # noqa: BLE001 — classified below, never re-raised
        code = ""
        status = 0
        response: object = getattr(exc, "response", None)
        if isinstance(response, dict):
            # botocore ClientError.response; malformed shapes still fail as before.
            error_response = cast("_ClientErrorResponse", response)
            code = str((error_response.get("Error") or {}).get("Code", ""))
            status = int(
                (error_response.get("ResponseMetadata") or {}).get("HTTPStatusCode", 0)
                or 0
            )
        if code in {"404", "NoSuchKey", "NotFound"} or status == 404:
            return "absent", ""
        return "probe_failed", f"{type(exc).__name__}: {code or exc}"


#: The producer-chosen path segment in a key template.
WILDCARD_SEGMENT: Final[str] = "*"

#: Page cap for a wildcard LIST. A truncated listing is ``probe_failed``, never
#: ``absent``, because it cannot show that a key is missing.
WILDCARD_LIST_CAP_PAGES: Final[int] = 64


def _wildcard_pattern(key: str) -> tuple[str, re.Pattern[str]]:
    """Return ``(list_prefix, full_match_regex)`` for a ``*``-bearing key.

    ``key`` has its placeholders already substituted. It must hold exactly one
    ``*``, as one whole path segment that is not the last. Raises
    :class:`ValueError` naming the key otherwise.
    """
    count = key.count(WILDCARD_SEGMENT)
    if count != 1:
        raise ValueError(
            f"key {key!r} carries {count} '*' segments — exactly one "
            "producer-chosen segment is expressible"
        )
    segments = key.split("/")
    at = next(i for i, seg in enumerate(segments) if WILDCARD_SEGMENT in seg)
    if segments[at] != WILDCARD_SEGMENT:
        raise ValueError(
            f"key {key!r} uses '*' inside the segment {segments[at]!r} — the "
            "wildcard must occupy one whole path segment"
        )
    if at == len(segments) - 1:
        raise ValueError(
            f"key {key!r} ends in '*' — a trailing wildcard names a directory, "
            "not an artifact"
        )
    prefix, rest = key.split(WILDCARD_SEGMENT, 1)
    regex = re.escape(prefix) + r"[^/]+" + re.escape(rest) + r"\Z"
    return prefix, re.compile(regex)


def _newest_match(
    s3_client: _S3Prober,
    bucket: str,
    key: str,
    *,
    cap_pages: int = WILDCARD_LIST_CAP_PAGES,
) -> _ProbeResult:
    """Resolve a ``*``-bearing key to its newest instance by LIST.

    Same ``(outcome, payload)`` contract as :func:`_head`. ``"probe_failed"``
    also covers an illegal key and a listing that hit ``cap_pages``. Never
    falls back to the key without the segment.
    """
    try:
        prefix, pattern = _wildcard_pattern(key)
    except ValueError as exc:
        return "probe_failed", f"unresolvable wildcard key: {exc}"

    newest: Optional[datetime] = None
    try:
        paginator = s3_client.get_paginator("list_objects_v2")
        for page_index, page in enumerate(
            paginator.paginate(Bucket=bucket, Prefix=prefix)
        ):
            if page_index >= cap_pages:
                return "probe_failed", (
                    f"LIST of {prefix!r} exceeded the {cap_pages}-page cap; "
                    "a truncated listing cannot establish absence"
                )
            for obj in page.get("Contents") or []:
                if pattern.match(str(obj.get("Key") or "")) is None:
                    continue
                last_modified = obj.get("LastModified")
                if last_modified is None:
                    continue
                if last_modified.tzinfo is None:
                    last_modified = last_modified.replace(tzinfo=timezone.utc)
                if newest is None or last_modified > newest:
                    newest = last_modified
    except Exception as exc:  # noqa: BLE001 — classified below, never re-raised
        code = ""
        response: object = getattr(exc, "response", None)
        if isinstance(response, dict):
            # botocore ClientError.response; malformed shapes still fail as before.
            error_response = cast("_ClientErrorResponse", response)
            code = str((error_response.get("Error") or {}).get("Code", ""))
        return "probe_failed", f"{type(exc).__name__}: {code or exc}"

    if newest is None:
        return "absent", ""
    return "present", newest


def _probe(s3_client: _S3Prober, bucket: str, key: str) -> _ProbeResult:
    """HEAD a fixed key; LIST-and-match a key carrying the ``*`` segment."""
    if WILDCARD_SEGMENT in key:
        return _newest_match(s3_client, bucket, key)
    return _head(s3_client, bucket, key)


@dataclass
class _Measured:
    """The six lists one stage's declared artifacts sort into.

    Each is empty by default; :func:`_measure` fills them and
    :func:`_conclude` reads them.
    """

    missing: list[str] = field(default_factory=list)
    stale: list[str] = field(default_factory=list)
    covered: list[str] = field(default_factory=list)
    stale_conditional: list[str] = field(default_factory=list)
    stale_invalid_declaration: list[str] = field(default_factory=list)
    unmeasured: list[tuple[str, str]] = field(default_factory=list)


def _measure(
    artifacts: dict[str, _ArtifactRow],
    expected: list[str],
    *,
    s3_client: _S3Prober,
    cycle_date: date,
    window_start: datetime | None,
) -> _Measured:
    """Probe every expected artifact and sort it into the measured lists.

    Absence, staleness and a probe that could not measure each land in their
    own list; ``refresh: conditional`` decides whether a stale one is excused.
    """
    measured = _Measured()
    for artifact_id in expected:
        spec = artifacts.get(artifact_id)
        if spec is None:
            measured.unmeasured.append((artifact_id, "no artifacts: row for this id"))
            continue
        template = str(spec.get("s3_key_template", ""))
        if not template:
            measured.unmeasured.append(
                (artifact_id, "row carries no s3_key_template")
            )
            continue
        bucket = str(spec.get("s3_bucket") or DEFAULT_BUCKET)
        key = format_key(template, cycle_date)
        probe = _probe(s3_client, bucket, key)
        if probe[0] == "absent":
            measured.missing.append(artifact_id)
        elif probe[0] == "probe_failed":
            measured.unmeasured.append((artifact_id, str(probe[1])))
        elif window_start is None or probe[1] is None:
            # Without a window, a present key may be left over from an earlier
            # run, so it is not covered.
            measured.unmeasured.append(
                (artifact_id, "present but no execution window to judge recency")
            )
        else:
            last_modified = probe[1]
            if last_modified.tzinfo is None:
                last_modified = last_modified.replace(tzinfo=timezone.utc)
            if last_modified < window_start:
                measured.stale.append(artifact_id)
                # `refresh: conditional` without the required `refresh_reason`:
                # does not excuse the artifact, and is named in the verdict's
                # reason.
                refresh_mode = str(spec.get("refresh", ""))
                refresh_reason = str(spec.get("refresh_reason", "")).strip()
                if refresh_mode == "conditional":
                    if refresh_reason:
                        measured.stale_conditional.append(artifact_id)
                    else:
                        measured.stale_invalid_declaration.append(artifact_id)
            else:
                measured.covered.append(artifact_id)
    return measured


def _conclude(
    measured: _Measured, expected: list[str], declared_skip: str
) -> tuple[str, str]:
    """Return ``(status, reason)`` for what was measured.

    A confirmed absence outranks staleness, which outranks a probe that could
    not measure; a deliberate skip turns staleness into ``COVERED_NO_OUTPUT``.
    """
    missing = measured.missing
    stale = measured.stale
    covered = measured.covered
    stale_conditional = measured.stale_conditional
    stale_invalid_declaration = measured.stale_invalid_declaration
    unmeasured_pairs = measured.unmeasured

    # A confirmed absence outranks staleness, which outranks a probe that could
    # not measure.
    if missing:
        status = STATUS_MISSING
        reason = f"{len(missing)} declared artifact(s) absent: {', '.join(missing)}"
    elif stale and declared_skip:
        # A deliberate skip produces exactly this staleness.
        status = STATUS_COVERED_NO_OUTPUT
        reason = (
            f"not applicable this run — the stage's own guard skipped it: "
            f"{declared_skip}. {len(stale)} of {len(expected)} declared "
            f"artifact(s) not refreshed this run ({', '.join(stale)}); none "
            "absent."
        )
    elif stale:
        status = STATUS_STALE
        if not covered:
            reason = (
                f"WHOLLY STALE — 0 of {len(expected)} declared artifact(s) "
                f"refreshed this run: {', '.join(stale)}. This is "
                "indistinguishable from the stage not having run and is "
                "always a finding, unconditionally."
            )
        else:
            reason = (
                f"{len(stale)} declared artifact(s) predate this run's "
                f"window: {', '.join(stale)}"
            )
            if stale_conditional:
                reason += (
                    "; suppressed by a valid `refresh: conditional` "
                    f"declaration: {', '.join(stale_conditional)}"
                )
            if stale_invalid_declaration:
                reason += (
                    "; `refresh: conditional` on "
                    f"{', '.join(stale_invalid_declaration)} is missing the "
                    "required `refresh_reason` — INVALID, does NOT suppress "
                    "the finding"
                )
    elif unmeasured_pairs and not covered:
        status = STATUS_UNMEASURED
        reason = "no declared artifact could be measured"
    elif unmeasured_pairs:
        status = STATUS_UNMEASURED
        reason = f"{len(covered)} of {len(expected)} artifacts confirmed; {len(unmeasured_pairs)} could not be measured"
    else:
        status = STATUS_COVERED
        reason = f"all {len(covered)} declared artifact(s) written in-window"
    return status, reason


def evaluate_stage(
    registry: _Registry,
    stage: str,
    *,
    s3_client: _S3Prober,
    now: datetime,
    run_date: str,
    cycle_date: date | None = None,
    window_start: datetime | None = None,
    enforce: bool = False,
    not_applicable_reason: str | None = None,
) -> StageVerdict:
    """Return the verdict for ``stage``. Pure but for the injected S3 probes.

    ``run_date`` is the execution's own date; a blank one raises
    :class:`StageCoverageContractError`. Nothing else raises: a question that
    could not be answered is :data:`STATUS_UNMEASURED` with a ``reason``.

    A non-blank ``not_applicable_reason`` turns what would be ``STALE`` into
    :data:`STATUS_COVERED_NO_OUTPUT`. It never changes ``MISSING`` or
    ``UNMEASURED``.
    """
    run_date = _require_run_date(run_date)
    declared_skip = " ".join(str(not_applicable_reason or "").split())
    recorded_at = now.astimezone(timezone.utc).isoformat()
    window_iso = (
        window_start.astimezone(timezone.utc).isoformat() if window_start else None
    )

    def unmeasured(reason: str, **extra: Unpack[_UnmeasuredExtra]) -> StageVerdict:
        return StageVerdict(
            stage=stage,
            status=STATUS_UNMEASURED,
            reason=reason,
            run_date=run_date,
            cycle_date=cycle_date.isoformat() if cycle_date else "",
            window_start=window_iso,
            recorded_at=recorded_at,
            enforce=enforce,
            not_applicable_reason=declared_skip,
            **extra,
        )

    row = resolve_stage_row(registry, stage)
    if row is None:
        return unmeasured(
            f"stage {stage!r} has no row in pipeline_stages: — it has declared "
            "nothing, which is not the same as declaring it writes nothing"
        )

    stage_class = str(row.get("stage_class", ""))
    declared_output = str(row.get("output", ""))

    if declared_output != "registered":
        # A stage that declares no output is still recorded, so the run shows
        # that every stage answered.
        return StageVerdict(
            stage=stage,
            status=STATUS_COVERED_NO_OUTPUT,
            stage_class=stage_class,
            declared_output=declared_output,
            reason=str(row.get("reason", "")),
            run_date=run_date,
            cycle_date=cycle_date.isoformat() if cycle_date else "",
            window_start=window_iso,
            recorded_at=recorded_at,
            enforce=enforce,
            not_applicable_reason=declared_skip,
        )

    expected = [str(a) for a in (row.get("artifacts") or [])]
    if not expected:
        return unmeasured(
            f"stage {stage!r} declares output: registered with an empty "
            "artifacts list — the declaration is self-contradictory",
            stage_class=stage_class,
            declared_output=declared_output,
        )

    if cycle_date is None:
        return unmeasured(
            "cycle date unresolvable — refusing to guess the {date} "
            "substitution rather than probe a key that may not be this run's",
            stage_class=stage_class,
            declared_output=declared_output,
            expected=expected,
        )

    artifacts = index_artifacts(registry)
    measured = _measure(
        artifacts,
        expected,
        s3_client=s3_client,
        cycle_date=cycle_date,
        window_start=window_start,
    )
    status, reason = _conclude(measured, expected, declared_skip)

    return StageVerdict(
        stage=stage,
        status=status,
        stage_class=stage_class,
        declared_output=declared_output,
        expected=expected,
        missing=measured.missing,
        stale=measured.stale,
        covered=measured.covered,
        stale_conditional=measured.stale_conditional,
        unmeasured=measured.unmeasured,
        reason=reason,
        run_date=run_date,
        cycle_date=cycle_date.isoformat(),
        window_start=window_iso,
        recorded_at=recorded_at,
        enforce=enforce,
        not_applicable_reason=declared_skip,
    )


# ── Recording surface ────────────────────────────────────────────────────────


def verdict_key(
    verdict: StageVerdict,
    *,
    prefix: str = VERDICT_PREFIX,
    rehearsal: str | None = None,
) -> str:
    """S3 key the verdict record is written to.

    The date in it is the execution's ``run_date``. With ``rehearsal``, a token
    from :func:`krepis.rehearsal.rehearsal_token`, the key goes under
    ``{prefix}/.rehearsal/<token>/`` instead of the live one.
    """
    key = f"{prefix}/{_require_run_date(verdict.run_date)}/{verdict.stage}.json"
    return rehearsal_ns.namespaced_key(key, rehearsal)


def record_verdict(
    verdict: StageVerdict,
    *,
    s3_client: Optional[_S3VerdictWriter] = None,
    cloudwatch_client: Optional[_CloudWatchMetrics] = None,
    bucket: str = DEFAULT_BUCKET,
    prefix: str = VERDICT_PREFIX,
    execution_name: str | None = None,
) -> None:
    """Persist the verdict to S3 and publish its metric. Never raises.

    A failure is logged at ERROR: the stage's own output already exists and
    must not be lost to it.

    When ``execution_name``, or else ``$RUN_TOKEN``, names a rehearsal
    (:mod:`krepis.rehearsal`), the verdict goes to the rehearsal's own prefix
    and no metric is published. The metric has no execution dimension, so a
    rehearsal's 0 would look like a production failure.
    """
    rehearsal = rehearsal_ns.rehearsal_token(execution_name)
    if s3_client is not None:
        key = verdict_key(verdict, prefix=prefix, rehearsal=rehearsal)
        try:
            s3_client.put_object(
                Bucket=bucket,
                Key=key,
                Body=json.dumps(verdict.to_dict(), indent=2, default=str).encode(),
                ContentType="application/json",
            )
        except Exception:  # noqa: BLE001 — fail-soft, recorded at ERROR
            logger.error(
                "stage_coverage: FAILED to write verdict for %s to s3://%s/%s",
                verdict.stage,
                bucket,
                key,
                exc_info=True,
            )

    if rehearsal is not None:
        logger.info(
            "stage_coverage: %s verdict for %s recorded under the rehearsal "
            "namespace only; the %s/%s metric is not published for a rehearsal",
            verdict.status,
            verdict.stage,
            METRIC_NAMESPACE,
            METRIC_NAME,
        )
    elif cloudwatch_client is not None:
        try:
            cloudwatch_client.put_metric_data(
                Namespace=METRIC_NAMESPACE,
                MetricData=[
                    {
                        "MetricName": METRIC_NAME,
                        "Dimensions": [
                            {"Name": "Stage", "Value": verdict.stage},
                            {"Name": "Status", "Value": verdict.status},
                        ],
                        "Value": 1.0
                        if verdict.status in (STATUS_COVERED, STATUS_COVERED_NO_OUTPUT)
                        else 0.0,
                        "Unit": "None",
                    }
                ],
            )
        except Exception:  # noqa: BLE001 — fail-soft, recorded at ERROR
            logger.error(
                "stage_coverage: FAILED to publish coverage metric for %s",
                verdict.stage,
                exc_info=True,
            )


# ── Lambda-handler front door ────────────────────────────────────────────────


def assert_stage_coverage(
    stage: str,
    *,
    run_date: str,
    window_start: datetime | None = None,
    enforce: bool = False,
    now: datetime | None = None,
    s3_client: object = None,
    cloudwatch_client: object = None,
    bucket: str = DEFAULT_BUCKET,
    registry_local_path: str | None = None,
    not_applicable_reason: str | None = None,
    execution_name: str | None = None,
) -> dict[str, object]:
    """Assert ``stage`` wrote what it declared. Returns the verdict dict.

    For Lambda handlers: call it just before returning and add the result to
    the response. ``not_applicable_reason`` is described at
    :func:`evaluate_stage` and ``execution_name`` (a name or an execution ARN)
    at :func:`record_verdict`.

    Raises only :class:`StageCoverageContractError`, for a blank ``run_date``.
    Every other failure is an ``UNMEASURED`` verdict, because an observer must
    not kill the stage it observes. ``enforce`` is recorded and does not raise;
    the caller acts on ``is_finding``.
    """
    run_date = _require_run_date(run_date)
    now = now or datetime.now(timezone.utc)
    try:
        if s3_client is None:
            import boto3  # pyright: ignore[reportMissingTypeStubs]  # boto3 ships no stubs

            from krepis.aws_region import resolve_region

            s3_client = cast("_S3CoverageClient", boto3.client("s3", region_name=resolve_region()))  # pyright: ignore[reportUnknownMemberType]  # boto3 ships no stubs
        if cloudwatch_client is None:
            import boto3  # pyright: ignore[reportMissingTypeStubs]  # boto3 ships no stubs

            from krepis.aws_region import resolve_region

            cloudwatch_client = cast("_CloudWatchMetrics", boto3.client("cloudwatch", region_name=resolve_region()))  # pyright: ignore[reportUnknownMemberType]  # boto3 ships no stubs
        # boto3 ships no stubs; the clients are used only through the methods
        # these Protocols name.
        s3 = cast("_S3CoverageClient", s3_client)
        cloudwatch = cast("_CloudWatchMetrics", cloudwatch_client)

        try:
            registry = load_registry(
                s3, bucket=bucket, local_path=registry_local_path
            )
        except Exception as exc:  # noqa: BLE001
            verdict = StageVerdict(
                stage=stage,
                status=STATUS_UNMEASURED,
                reason=f"registry unreadable: {type(exc).__name__}: {exc}",
                run_date=run_date,
                recorded_at=now.astimezone(timezone.utc).isoformat(),
                enforce=enforce,
            )
        else:
            verdict = evaluate_stage(
                registry,
                stage,
                s3_client=s3,
                now=now,
                run_date=run_date,
                cycle_date=resolve_cycle_date(now),
                window_start=window_start,
                enforce=enforce,
                not_applicable_reason=not_applicable_reason,
            )

        record_verdict(
            verdict,
            s3_client=s3,
            cloudwatch_client=cloudwatch,
            bucket=bucket,
            execution_name=execution_name,
        )
        return verdict.to_dict()
    except Exception as exc:  # noqa: BLE001 — the assertion may never escape
        # resolve_region() always returns a region, so NoRegionError is a defect
        # in krepis and not a condition of the host. It gets its own level and
        # prefix, so that a log filter can match it.
        is_region_bug = type(exc).__name__ == "NoRegionError"
        if is_region_bug:
            logger.critical(
                "stage_coverage: REGION_RESOLVER_BUG — resolve_region() "
                "returned no usable region and boto3 raised NoRegionError; "
                "this is a defect in krepis.aws_region, not an environment "
                "gap",
                exc_info=True,
            )
        else:
            logger.error("stage_coverage: assertion itself failed", exc_info=True)
        reason_prefix = "REGION_RESOLVER_BUG: " if is_region_bug else ""
        return StageVerdict(
            stage=stage,
            status=STATUS_UNMEASURED,
            reason=f"{reason_prefix}assertion failed: {type(exc).__name__}: {exc}",
            run_date=run_date,
            recorded_at=now.astimezone(timezone.utc).isoformat(),
            enforce=enforce,
        ).to_dict()


# ── CLI front door (bash launchers) ──────────────────────────────────────────


def _parse_window(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m krepis.stage_coverage",
        description=(
            "Assert a pipeline stage wrote the artifact it declared. "
            "Called from the stage's own launcher, immediately before it exits."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)
    assert_cmd = sub.add_parser("assert", help="assert one stage's declared output")
    assert_cmd.add_argument("--stage", required=True, help="SF Task-state name")
    assert_cmd.add_argument(
        "--run-date",
        default=os.environ.get("RUN_DATE", ""),
        help=(
            "REQUIRED — the Step Functions execution's own run_date, the key "
            "grouping this run's verdicts (defaults to $RUN_DATE; an empty "
            f"resolution exits {EXIT_NO_RUN_DATE} and writes nothing)"
        ),
    )
    assert_cmd.add_argument(
        "--window-start",
        default=os.environ.get("STAGE_WINDOW_START", ""),
        help=(
            "ISO-8601 instant before which an artifact is STALE "
            "(defaults to $STAGE_WINDOW_START; absent ⇒ staleness unmeasured, "
            "absence still measured)"
        ),
    )
    assert_cmd.add_argument("--bucket", default=DEFAULT_BUCKET)
    assert_cmd.add_argument(
        "--registry-path",
        default=None,
        help="read the registry from a local file instead of S3 (tests)",
    )
    assert_cmd.add_argument(
        "--not-applicable-reason",
        default="",
        help=(
            "the stage's OWN guard deliberately skipped its work this run — "
            "pass the guard's reason. A verdict that would be STALE becomes "
            "COVERED_NO_OUTPUT carrying it; MISSING and UNMEASURED are "
            "unchanged. Omit (or empty) when the stage ran."
        ),
    )
    assert_cmd.add_argument(
        "--execution-name",
        default="",
        help=(
            "the orchestrator execution name or ARN (defaults to $RUN_TOKEN, "
            "which krepis.ssm_log_capture exports). A rehearsal's verdict is "
            "recorded in the rehearsal namespace only, with no metric."
        ),
    )
    assert_cmd.add_argument(
        "--enforce",
        action="store_true",
        default=os.environ.get("STAGE_COVERAGE_ENFORCE", "").lower()
        in {"1", "true", "yes"},
        help=(
            f"exit {EXIT_COVERAGE_FAILURE} on a real MISSING. Promotion is this "
            "one flag; it is guarded by a test so the flip is deliberate."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint. Returns the process exit code.

    - ``0``: always without ``--enforce``, and with it when there is no finding.
    - :data:`EXIT_COVERAGE_FAILURE`: a finding, with ``--enforce``.
    - :data:`EXIT_NO_RUN_DATE`: ``--run-date`` resolved empty; nothing is written.

    argparse exits with 2 on a usage error.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)

    # An exit code, not a raise: launchers call this behind `|| echo WARNING`,
    # which would swallow a traceback.
    try:
        _require_run_date(getattr(args, "run_date", ""))
    except StageCoverageContractError as exc:
        print(
            f"ERROR: stage-coverage {args.stage}: NO VERDICT RECORDED — {exc}",
            file=sys.stderr,
        )
        return EXIT_NO_RUN_DATE

    window_raw = getattr(args, "window_start", "") or ""
    window = _parse_window(window_raw)
    if window_raw and window is None:
        logger.warning(
            "stage_coverage: --window-start %r is unparseable; staleness will "
            "be UNMEASURED (absence is still measured)",
            window_raw,
        )

    verdict_dict = assert_stage_coverage(
        args.stage,
        run_date=args.run_date,
        window_start=window,
        enforce=args.enforce,
        bucket=args.bucket,
        registry_local_path=args.registry_path,
        not_applicable_reason=getattr(args, "not_applicable_reason", "") or None,
        execution_name=getattr(args, "execution_name", "") or None,
    )

    status = verdict_dict.get("status", STATUS_UNMEASURED)
    line = f"stage-coverage {args.stage}: {status} — {verdict_dict.get('reason', '')}"
    if status in (STATUS_COVERED, STATUS_COVERED_NO_OUTPUT):
        logger.info("%s", line)
    else:
        print(f"WARNING: {line}", file=sys.stderr)

    if args.enforce and verdict_dict.get("is_finding"):
        return EXIT_COVERAGE_FAILURE
    return 0


if __name__ == "__main__":  # pragma: no cover — exercised via main() in tests
    raise SystemExit(main())
