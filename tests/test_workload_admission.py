"""An invalid request, candidate or result is refused when it is built, before a runner sees it."""
from dataclasses import replace

import pytest

from krepis.workload_admission import ContentCandidate, ContentRequest, ContentResult

REQUEST = ContentRequest(
    request_id="req-1", profile_revision="rev-1", group="conversation", data_class="private", trigger="human",
    input_bytes=100, output_bytes=256, timeout_seconds=20,
)
CANDIDATE = ContentCandidate(
    adapter_id="native-a", processors=frozenset({"processor-a"}), group="conversation", execution_class="content",
    billing="subscription", qualification_ref="qualified-1",
)


@pytest.mark.parametrize("field,value", [
    ("input_bytes", -1), ("input_bytes", True), ("output_bytes", 0), ("request_id", ""), ("execution_id", "short"),
])
def test_an_invalid_request_is_refused(field, value):
    with pytest.raises(ValueError):
        replace(REQUEST, **{field: value})


@pytest.mark.parametrize("changes", [
    {"processors": frozenset()}, {"processors": {"mutable"}}, {"qualification_ref": ""},
    {"registry_id": "r", "registry_revision": "not-a-digest"},
])
def test_an_unknown_processor_or_qualification_is_refused(changes):
    with pytest.raises(ValueError):
        replace(CANDIDATE, **changes)


@pytest.mark.parametrize("values", [(None, "served", "trace"), ("text", " ", "trace"), ("text", "served", "t" * 513)])
def test_an_invalid_result_is_refused(values):
    with pytest.raises(ValueError):
        ContentResult(*values)
