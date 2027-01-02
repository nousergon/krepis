"""A request, candidate or result with a bad part is refused when it is built."""
from dataclasses import replace

import pytest

from krepis.workload_admission import ContentCandidate, ContentRequest, ContentResult

REQUEST = ContentRequest(
    request_id="req-1", profile_revision="rev-1", group="conversation",
    data_class="private", trigger="human", input_bytes=100,
    output_bytes=256, timeout_seconds=20,
)
CANDIDATE = ContentCandidate(
    adapter_id="native-a", processors=frozenset({"processor-a"}),
    group="conversation", execution_class="content", billing="subscription",
    qualification_ref="qualified-1",
)


@pytest.mark.parametrize("field,value", [("input_bytes", -1), ("input_bytes", True), ("output_bytes", 0), ("request_id", "")])
def test_invalid_request_fails_at_construction(field, value):
    with pytest.raises(ValueError):
        replace(REQUEST, **{field: value})


def test_unknown_processor_chain_or_qualification_is_not_eligible():
    for changes in ({"processors": frozenset()}, {"processors": {"mutable"}}, {"processors": frozenset({""})},
                    {"qualification_ref": ""}):
        with pytest.raises(ValueError):
            replace(CANDIDATE, **changes)


@pytest.mark.parametrize("field,value", [
    ("text", None), ("text", b"answer"), ("served_model", " "), ("served_model", "m" * 513), ("trace_id", ""), ("trace_id", "t" * 513),
])
def test_a_result_without_its_model_or_receipt_is_refused_but_an_empty_answer_is_not(field, value):
    result = ContentResult("", "model-a", "receipt-1")
    with pytest.raises(ValueError):
        replace(result, **{field: value})
