"""The ``MetricRecord`` of a report card, and how its status is derived.

A record holds a value with its context: confidence interval, sample size, target,
red line and trend. Producers and readers use the same ``derive_*`` functions, so that
the same numbers give the same status everywhere.

``N/A`` has four forms:

- ``N/A-NOT-IMPL``: nothing produces the value yet.
- ``N/A-NOT-RUN``: the producer did not run in this cycle.
- ``N/A-LOW-N``: fewer samples than half the floor.
- ``N/A-MISSING-INPUT``: a required input was absent.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

StatusLiteral = Literal[
    "GREEN",
    "WATCH",
    "RED",
    "N/A-NOT-IMPL",
    "N/A-NOT-RUN",
    "N/A-LOW-N",
    "N/A-MISSING-INPUT",
]
CriticalityLiteral = Literal["critical", "supporting", "diagnostic"]
MetricTypeLiteral = Literal[
    "ic", "lift", "ratio", "pct", "count", "duration",
    "sharpe", "calibration", "p_value", "zscore", "log_return",
    # A component's own measured contribution to the objective after costs, in
    # the unit ``log_alpha_21d`` with ``red_line=0.0``. ``lift`` is a difference
    # in a statistic and does not include costs.
    "contribution_lift",
]
TrendDecorationLiteral = Literal["↑↑", "↑", "→", "↓", "↓↓"]

_NA_PREFIX = "N/A"


class MetricRecord(BaseModel):
    """One graded component of the report card.

    Unknown fields are allowed, so that an older reader accepts a newer record.
    """

    model_config = ConfigDict(extra="allow")

    name: str = Field(description="snake_case stable key, e.g. 'predictor_meta_l2_ic'.")
    module: str = Field(
        description="Owning tile: portfolio | research | predictor | executor | "
        "backtester | substrate | agent."
    )
    metric_type: MetricTypeLiteral
    value: float | None = Field(default=None, description="Measured value (None when N/A-*).")
    unit: str | None = Field(
        default=None,
        description=(
            "Unit `value` is expressed in, e.g. 'ratio', 'bps', 'days', "
            "'usd'. `metric_type` names the metric's STATISTICAL KIND "
            "(ic/lift/ratio/pct/...), not its unit — the two are declared "
            "separately because a kind does not pin a unit (a 'ratio' "
            "metric_type can be a fraction-of-one or a percent-of-hundred). "
            "Required whenever `value` is set (see the validator below): a "
            "numeric field with no declared unit is the exact defect "
            "observability-policy.md §3.4 forbids — `avg_volume_20d` was "
            "emitted as a normalized ratio and consumed as raw shares, "
            "silently failing 901 of 903 tickers for months."
        ),
    )
    ci_low: float | None = Field(default=None)
    ci_high: float | None = Field(default=None)
    ci_method: str | None = Field(
        default=None, description="e.g. 'bootstrap', 'newey-west', 'wilson'."
    )
    n_samples: int | None = Field(default=None, description="Observations behind the value.")
    n_floor: int = Field(description="Documented minimum N for a confident reading.")
    target: float | None = Field(default=None, description="At/beyond here = good.")
    red_line: float | None = Field(default=None, description="At/beyond here = system-breaking.")
    trend_4w: list[float] | None = Field(default=None)
    trend_13w: list[float] | None = Field(default=None)
    trend_decoration: TrendDecorationLiteral = Field(default="→")
    status: StatusLiteral
    status_reason: str = Field(description="One operator-readable sentence; never generic.")
    criticality: CriticalityLiteral = Field(default="supporting")
    source_path: str = Field(description="S3 URI / SQLite path / artifact this was read from.")
    bh_fdr_adjusted_p: float | None = Field(default=None)
    last_updated_utc: datetime
    derived_letter: str = Field(default="N/A", description="Summary letter; derived from status+value.")

    @property
    def is_na(self) -> bool:
        return self.status.startswith(_NA_PREFIX)

    @model_validator(mode="after")
    def _unit_required_when_value_present(self) -> "MetricRecord":
        """Reject a value without a unit, because a reader could misread it."""
        if self.value is not None and not self.unit:
            raise ValueError(
                f"MetricRecord {self.name!r} sets `value`={self.value!r} with "
                "no `unit`. A numeric value with no declared unit is not a "
                "measurement a consumer can safely render or compare."
            )
        return self


def derive_trend_decoration(
    values: list[float] | None,
    *,
    higher_is_better: bool = True,
) -> TrendDecorationLiteral:
    """Return the trend glyph for the last four values.

    ``↑↑`` when all three steps improve, ``↑`` when the last two do, ``↓`` and
    ``↓↓`` likewise for a decline, else ``→``. ``higher_is_better`` says which
    direction is an improvement.
    """
    if not values or len(values) < 2:
        return "→"
    window = values[-4:]
    steps = [b - a for a, b in zip(window, window[1:])]
    if not higher_is_better:
        steps = [-s for s in steps]

    eps = 1e-12
    ups = sum(1 for s in steps if s > eps)
    downs = sum(1 for s in steps if s < -eps)
    recent2 = steps[-2:]

    if len(steps) >= 3 and ups == len(steps):
        return "↑↑"
    if len(steps) >= 3 and downs == len(steps):
        return "↓↓"
    if sum(1 for s in recent2 if s > eps) == len(recent2) and ups >= downs:
        return "↑"
    if sum(1 for s in recent2 if s < -eps) == len(recent2) and downs >= ups:
        return "↓"
    return "→"


def derive_letter(status: StatusLiteral) -> str:
    """Return the summary letter of a status. For display only."""
    if status.startswith(_NA_PREFIX):
        return "N/A"
    return {"GREEN": "A", "WATCH": "C", "RED": "F"}[status]


def derive_status(
    *,
    value: float | None,
    n_samples: int | None,
    n_floor: int,
    target: float | None = None,
    red_line: float | None = None,
    ci_low: float | None = None,
    ci_high: float | None = None,
    implemented: bool = True,
    ran: bool = True,
    input_present: bool = True,
) -> StatusLiteral:
    """Return the status of one component.

    The first condition that applies gives an ``N/A`` status, in this order: not
    implemented, not run, missing input, too few samples. Otherwise the value and
    its confidence interval are compared with ``target`` and ``red_line``. Higher
    is better when ``target >= red_line``, or when one of them is missing.
    """
    if not implemented:
        return "N/A-NOT-IMPL"
    if not ran:
        return "N/A-NOT-RUN"
    if not input_present:
        return "N/A-MISSING-INPUT"
    if value is None or n_samples is None or n_samples < 0.5 * n_floor:
        return "N/A-LOW-N"

    higher_is_better = target is None or red_line is None or target >= red_line

    def _at_or_better(a: float, b: float) -> bool:
        return a >= b if higher_is_better else a <= b

    def _at_or_worse(a: float, b: float) -> bool:
        return a <= b if higher_is_better else a >= b

    # At or beyond the red line, or a confidence interval that reaches it.
    if red_line is not None:
        if _at_or_worse(value, red_line):
            return "RED"
        bad_bound = ci_low if higher_is_better else ci_high
        if bad_bound is not None and _at_or_worse(bad_bound, red_line):
            return "RED"

    # Too few samples for GREEN.
    if n_samples < n_floor:
        return "WATCH"

    if target is not None:
        if _at_or_better(value, target):
            # GREEN needs an interval that stays clear of the red line.
            good_bound = ci_low if higher_is_better else ci_high
            if red_line is not None and good_bound is not None and _at_or_worse(good_bound, red_line):
                return "WATCH"
            return "GREEN"
        return "WATCH"

    return "GREEN"
