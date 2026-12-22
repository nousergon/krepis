"""The callsite registry's schema: every field a row may carry, declared once.

A callsite row records one place that calls a language model: where the code
is, which model group it asks for, how its traffic is scanned and how its cost
and trace are recorded. The rules here need nothing but the row. Rules that
need today's date, the model registry or the caller's policy belong to
:mod:`krepis.validate_llm_callsite_registry`.
"""

from __future__ import annotations

from datetime import date
from typing import Annotated, List, Literal, Optional, Union

from pydantic import Field, model_validator

from .model_registry import Name, SchemaVersion, Strict, Text, refused

#: The join key to the cost, trace and router rows, compared byte for byte.
CallsiteId = Annotated[str, Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")]
IssueRef = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]*-I[1-9][0-9]*$")]
ExecutionHost = Literal[
    "lambda", "gha", "ec2_spot", "ec2", "laptop", "cloud_run", "unknown", "n/a"
]
#: Transports that go through ``krepis.llm.LLMClient``, the one trace writer.
_TRACED_TRANSPORTS = ("krepis_llm", "krepis_router")

#: One rule: whether the row keeps it, and what the row must do.
_Rule = tuple[bool, str]


def _enforce(rules: List[_Rule]) -> None:
    broken = [message for kept, message in rules if not kept]
    if broken:
        raise refused("; ".join(broken))


class ContextDelivery(Strict):
    mechanism: Literal[
        "claude_code_auto", "shared_loader", "prompt_template", "hardcoded_inline", "none"
    ]
    source: Text
    summary: Text


class Cache(Strict):
    #: 1 and 2 repeat their prefix, 3 does not.
    bucket: Union[Annotated[int, Field(ge=1, le=3)], Literal["n/a"]]
    hit_rate_floor: Optional[Annotated[float, Field(gt=0, le=1)]]
    floor_status: Literal["measured", "pending_measurement", "not_applicable"]
    ttl: Literal["5m", "1h", "harness", "n/a"]
    why: Text


class DlpCoverage(Strict):
    mechanism: Literal["egress_proxy", "pretooluse_hooks", "both", "none", "session_dlp"]
    execution_host: ExecutionHost
    tier: Optional[Literal["voluntary", "compelled", "custodial"]] = None
    execution_target: Optional[Text] = None
    execution_host_established: Optional[str] = None
    establish_by: Optional[date] = None
    proxy_port: Optional[Annotated[int, Field(ge=1, le=65535)]] = None
    upstream_host: Optional[Name] = None
    exempt_reason: Optional[Text] = None
    reexam: Optional[date] = None

    @property
    def exempt(self) -> bool:
        return self.mechanism == "none" or (
            self.tier == "voluntary" and self.mechanism != "session_dlp"
        )


class OpenRouterCarveout(Strict):
    reason: Text
    tracking_issue: Name
    reexam: date


class Alternative(Strict):
    approach: Text
    inadequate_because: Text


class InferenceNecessity(Strict):
    """Why this call needs a model at all."""

    status: Literal["justified", "unresolved", "not_applicable"]
    reason: Optional[Text] = None
    tracking_issue: Optional[IssueRef] = None
    capability: Optional[Text] = None
    alternatives_assessed: Optional[Annotated[List[Alternative], Field(min_length=1)]] = None
    evidence: Optional[Text] = None
    residual_scope: Optional[Text] = None
    authority: Optional[Text] = None
    io_contract: Optional[Text] = None
    quality_baseline: Optional[Text] = None
    owner: Optional[Text] = None
    reexam: Optional[date] = None
    removal_condition: Optional[Text] = None

    @model_validator(mode="after")
    def _record_is_complete(self) -> InferenceNecessity:
        needed = {
            "unresolved": ("tracking_issue",),
            "not_applicable": ("reason",),
            "justified": (
                "capability", "alternatives_assessed", "evidence", "residual_scope", "authority",
                "io_contract", "quality_baseline", "owner", "reexam", "removal_condition",
            ),
        }[self.status]
        missing = [name for name in needed if getattr(self, name) is None]
        _enforce([(not missing, f"status {self.status} needs {', '.join(missing)}")])
        return self


class FanOutSerialization(Strict):
    status: Name
    reason: Text


class CallsiteRow(Strict):
    id: CallsiteId
    status: Literal["active", "retired", "pending"]
    repo: Name
    #: One path, several joined by `` + ``, or ``n/a``.
    file: Name
    function: Text
    provider: Name
    model: Text
    transport: Literal[
        "langchain", "openai_sdk", "claude_cli", "opencode_sdk", "krepis_llm", "anthropic_sdk",
        "krepis_router", "cursor_cli", "none",
    ]
    model_group: Name
    context_delivery: ContextDelivery
    cache: Cache
    dlp_coverage: DlpCoverage
    callsite_id: Optional[CallsiteId] = None
    addressing: Optional[Literal["pinned_registry_entry"]] = None
    retired_reason: Optional[Text] = None
    retired_date: Optional[date] = None
    pending_reason: Optional[Text] = None
    pinned_model: Optional[Name] = None
    pin_reason: Optional[Text] = None
    #: A date the pin lapses on, or the condition that ends it.
    unpin_trigger: Optional[Union[date, Text]] = None
    openrouter_carveout: Optional[OpenRouterCarveout] = None
    inference_necessity: Optional[InferenceNecessity] = None
    trace_capture: Optional[Literal["full", "hash_only", "off"]] = None
    trace_capture_reason: Optional[Text] = None
    grounded_output: Optional[Literal["required", "not_factual"]] = None
    grounded_output_reason: Optional[Text] = None
    requires_forced_tool_call: bool = False
    requires_streaming: bool = False
    requires_batches: bool = False
    router_consumer: Optional[bool] = None
    router_consumer_reason: Optional[Text] = None
    fan_out_serialization: Optional[FanOutSerialization] = None
    notes: Optional[Text] = None

    @property
    def paths(self) -> List[str]:
        """The source files the row names; none when it declares ``n/a``."""
        return [] if "n/a" in (self.repo, self.file) else [p.strip() for p in self.file.split(" + ")]

    @model_validator(mode="after")
    def _fields_agree(self) -> CallsiteRow:
        dlp, cache, live = self.dlp_coverage, self.cache, self.status != "retired"
        scanned = dlp.mechanism not in ("none", "session_dlp")
        pin = (self.pinned_model, self.pin_reason, self.unpin_trigger)
        measurable = live and cache.bucket in (1, 2)
        _enforce([
            (self.callsite_id in (None, self.id), "callsite_id differs from id: a row has one join key"),
            (live or None not in (self.retired_reason, self.retired_date),
             "a retired row needs retired_reason and retired_date"),
            (self.status != "pending" or self.pending_reason is not None,
             "a pending row needs pending_reason: what must hold before the first call"),
            (pin == (None, None, None) or None not in pin,
             "pinned_model, pin_reason and unpin_trigger come together"),
            ((self.trace_capture in ("hash_only", "off")) == (self.trace_capture_reason is not None),
             "trace_capture_reason explains a capture below full, and only that"),
            (self.trace_capture not in ("full", "hash_only") or self.transport in _TRACED_TRANSPORTS,
             "this transport writes no trace: declare trace_capture off"),
            ((self.grounded_output == "not_factual") == (self.grounded_output_reason is not None),
             "grounded_output_reason explains not_factual, and only that"),
            (self.grounded_output != "required" or self.trace_capture in ("full", "hash_only"),
             "grounded output is validated against a trace this row does not write"),
            (measurable == (cache.floor_status != "not_applicable"),
             "cache.floor_status is not_applicable exactly when no live prefix repeats"),
            ((cache.floor_status == "measured") == (cache.hit_rate_floor is not None),
             "cache.hit_rate_floor is the measured value, and null until measured"),
            (scanned == (dlp.proxy_port is not None) == (dlp.upstream_host is not None),
             "dlp_coverage.proxy_port and upstream_host belong to a scanning mechanism"),
            (not live or dlp.tier is not None, "dlp_coverage.tier is missing"),
            (not dlp.exempt or dlp.exempt_reason is not None,
             "dlp_coverage.exempt_reason is needed when nothing scans or coverage is voluntary"),
            (not live or not dlp.exempt or dlp.reexam is not None,
             "a live exemption needs dlp_coverage.reexam"),
            (not live or dlp.execution_host != "unknown" or dlp.establish_by is not None,
             "an unknown execution_host needs dlp_coverage.establish_by"),
        ])
        return self


class CustodialException(Strict):
    """One declared place that may hold a provider's own credential.

    These entries are checked for shape only: nothing compares ``re_exam`` with
    today, or ``path`` with a checkout.
    """

    id: CallsiteId
    repo: Name
    path: Name
    function: Name
    provider_key: Name
    client_type: Name
    classification: Literal["chokepoint", "dev_script", "exception"]
    reason: Text
    blocking_issue: Optional[Name] = None
    re_exam: Optional[date] = None


class CallsiteRegistryDocument(Strict):
    schema_version: SchemaVersion
    callsites: List[CallsiteRow] = Field(min_length=1)
    custodial_exceptions: List[CustodialException] = Field(
        default_factory=list, alias="_custodial_exceptions"
    )

    @model_validator(mode="after")
    def _ids_are_unique(self) -> CallsiteRegistryDocument:
        for rows in (self.callsites, self.custodial_exceptions):
            seen: set[str] = set()
            for index, row in enumerate(rows):
                if row.id in seen:
                    raise refused(f"row {index} repeats an id")
                seen.add(row.id)
        return self
