"""The values that a native subscription runner takes and gives back: request, candidate and result."""
from dataclasses import dataclass
from typing import FrozenSet, cast


def _text(value: object, field: str) -> None:
    if not isinstance(value, str) or not value.strip() or len(value) > 512:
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
    execution_id: str = ""  # Minted durably by dispatch, never by caller intake.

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
    registry_id: str = ""
    registry_revision: str = ""

    def __post_init__(self) -> None:
        if self.registry_id or self.registry_revision:
            _text(self.registry_id, "registry_id")
            _text(self.registry_revision, "registry_revision")
            if len(self.registry_revision) != 64 or any(c not in "0123456789abcdef" for c in self.registry_revision):
                raise ValueError("invalid registry revision digest")
        for field in ("adapter_id", "group", "execution_class", "billing", "qualification_ref"):
            _text(getattr(self, field), field)
        _members(self.processors, "processors")


@dataclass(frozen=True)
class ContentResult:
    text: str
    served_model: str
    trace_id: str

    def __post_init__(self) -> None:
        if not isinstance(cast(object, self.text), str):
            raise ValueError("invalid result text")
        _text(self.served_model, "served model")
        _text(self.trace_id, "trace identity")
