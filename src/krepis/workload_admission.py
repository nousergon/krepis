"""The request, the candidate and the result of one content-only run on a subscription plan."""
from dataclasses import dataclass
from typing import FrozenSet


def _string(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError("invalid " + field)
    return value


def _text(value: object, field: str) -> None:
    text = _string(value, field)
    if not text.strip() or len(text) > 512:
        raise ValueError("invalid " + field)


def _members(value: FrozenSet[str], field: str) -> None:
    if type(value) is not frozenset or not value:
        raise ValueError("nonempty immutable " + field + " required")
    for member in value:
        _text(member, field)


def _number(value: int, field: str, minimum: int = 1) -> None:
    if type(value) is not int or not minimum <= value <= 2**63 - 1:
        raise ValueError("invalid " + field)


@dataclass(frozen=True)
class ContentRequest:
    """Normalized trusted intake; byte limits cover the complete rendered input."""

    request_id: str
    profile_revision: str
    group: str
    data_class: str
    trigger: str
    input_bytes: int
    output_bytes: int
    timeout_seconds: int
    execution_id: str = ""

    def __post_init__(self) -> None:
        if self.execution_id != "":
            _text(self.execution_id, "execution_id")
        if self.execution_id and (len(self.execution_id) != 32 or any(c not in "0123456789abcdef" for c in self.execution_id)):
            raise ValueError("invalid execution_id")
        for field in ("request_id", "profile_revision", "group", "data_class", "trigger"):
            _text(getattr(self, field), field)
        _number(self.input_bytes, "input_bytes", minimum=0)
        for field in ("output_bytes", "timeout_seconds"):
            _number(getattr(self, field), field)


@dataclass(frozen=True)
class ContentCandidate:
    """Trusted deployment metadata, including every processor/intermediary.

    qualification_ref is evidence provenance, not evidence validation. The
    dispatch service must establish its validity/freshness before constructing
    this candidate; a nonempty reference alone does not qualify a deployment.
    """

    adapter_id: str
    processors: FrozenSet[str]
    group: str
    execution_class: str
    billing: str
    qualification_ref: str

    def __post_init__(self) -> None:
        for field in ("adapter_id", "group", "execution_class", "billing", "qualification_ref"):
            _text(getattr(self, field), field)
        _members(self.processors, "processors")


@dataclass(frozen=True)
class ContentResult:
    """An answer with the model and receipt that the transport reported, never the requested model."""

    text: str
    served_model: str
    trace_id: str

    def __post_init__(self) -> None:
        _string(self.text, "text")  # An empty answer is an answer.
        for field in ("served_model", "trace_id"):
            _text(getattr(self, field), field)
