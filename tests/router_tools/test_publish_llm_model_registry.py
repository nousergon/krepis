"""The command against moto's S3 through real boto3, which signs, parses and raises as in production."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import boto3
import pytest
import yaml
from botocore.awsrequest import AWSResponse
from botocore.exceptions import ClientError, ConnectTimeoutError
from moto import mock_aws

from krepis import publish_llm_model_registry as mod
from krepis.model_registry import load_agents, load_registry

FIXTURES = Path(__file__).parent / "fixtures"
SETTINGS = FIXTURES / "publisher-settings.json"
BUCKET, KEY, CHECK_KEY = "fixture-bucket", "registry.yaml", "checks/latest.json"
REGISTRY = (FIXTURES / "publishable-registry.yaml").read_text(encoding="utf-8")
CUTS = REGISTRY.index("native_registry:"), REGISTRY.index("agent_registry:")
PUBLIC, NATIVE, AGENT = REGISTRY[:CUTS[0]], REGISTRY[CUTS[0]:CUTS[1]], REGISTRY[CUTS[1]:]


class Killed(BaseException):
    """The process dies here."""


class Raw(BytesIO):
    def stream(self, *_args, **_kwargs):
        yield self.read()


def answer(status: int, body: bytes = b"", length: int | None = None) -> AWSResponse:
    return AWSResponse("https://s3", status, {"Content-Length": str(len(body) if length is None else length)}, Raw(body))


DENIED = ClientError({"Error": {"Code": "AccessDenied", "Message": "LEAKED"},
                      "ResponseMetadata": {"HTTPStatusCode": 403}}, "LEAKED")


class Publisher:
    """The contract of the check-result writer: a failed write is swallowed and gives None."""

    def __init__(self, s3):
        self.s3 = s3
        self.written = []

    def build(self, **fields):
        return {**fields, "ran_at": datetime.now(timezone.utc).isoformat()}

    def emit(self, envelope, *, dry_run):
        if dry_run:
            return None
        try:
            self.s3().put_object(Bucket=BUCKET, Key=CHECK_KEY, Body=json.dumps(envelope).encode())
        except Exception:
            return None
        self.written.append(envelope)
        return f"s3://{BUCKET}/{CHECK_KEY}"


@pytest.fixture
def world(monkeypatch, tmp_path):
    """``faults`` maps (operation, key, nth call) to an answer, an exception or a side effect.

    An answer replaces only what the caller sees: moto still acts. So a write is failed with an exception.
    """
    monkeypatch.setenv("AWS_MAX_ATTEMPTS", "1")
    with mock_aws():
        real = boto3.client
        bucket = real("s3", region_name="us-east-1")
        bucket.create_bucket(Bucket=BUCKET)

        class World:
            source = tmp_path / "source.yaml"

            def client(self, _service="s3"):
                client = real("s3", region_name="us-east-1")
                client.meta.events.register_first("before-send.s3", self.send)
                return client

            def send(self, request, event_name, **_):
                call = (event_name.rsplit(".", 1)[1], CHECK_KEY if CHECK_KEY in request.url else KEY)
                seen = self.calls[call] = self.calls.get(call, 0) + 1
                fault = self.faults.get((*call, seen))
                if isinstance(fault, BaseException):
                    raise fault
                return fault() if callable(fault) else fault

            def put(self, body, key=KEY):
                bucket.put_object(Bucket=BUCKET, Key=key, Body=body)

            def get(self, key=KEY):
                listed = bucket.list_objects_v2(Bucket=BUCKET, Prefix=key).get("Contents")
                return bucket.get_object(Bucket=BUCKET, Key=key)["Body"].read() if listed else None

            def check(self):
                return json.loads(self.get(CHECK_KEY) or "null")

            def run(self, event="push", *more):
                self.calls = {}
                return mod.main(["--settings", str(SETTINGS), "--registry", str(self.source), "--event-name", event, *more])

        it = World()
        it.faults, it.calls = {}, {}
        it.source.write_text(PUBLIC + NATIVE + AGENT, encoding="utf-8")
        it.publisher = Publisher(it.client)
        monkeypatch.setattr(mod.boto3, "client", it.client)
        monkeypatch.setattr(mod, "_publisher", lambda: it.publisher)
        yield it


@pytest.mark.parametrize("event", ["push", "schedule", "workflow_dispatch"])
def test_an_object_that_is_already_right_is_still_recorded_so_the_check_does_not_go_stale(world, event):
    world.put(PUBLIC.encode())
    assert world.run(event) == 0
    assert world.check()["status"] == "ok"
    assert [row["key"] for row in world.check()["findings"]] == ["fixture"]


@pytest.mark.parametrize("text", [PUBLIC + NATIVE + AGENT, NATIVE + PUBLIC + AGENT, AGENT + NATIVE + PUBLIC])
def test_a_private_section_never_reaches_the_published_object_wherever_it_stands(world, text):
    world.source.write_text(text, encoding="utf-8")
    assert world.run() == 0
    assert b"LEAKED" not in world.get()
    assert yaml.safe_load(world.get()) == yaml.safe_load(PUBLIC)


def test_the_published_bytes_are_the_sources_own_so_a_yaml_release_cannot_look_like_drift(world):
    assert world.run() == 0
    assert world.get() == PUBLIC.encode()


def edited(old: str, new: str) -> str:
    assert REGISTRY.count(old) == 1, old
    return REGISTRY.replace(old, new)


def test_a_registry_whose_first_model_has_no_price_is_refused(world, capfd):
    """A promotion of an unpriced model to a live group's first choice stops at the publish."""
    assert world.run() == 0
    assert world.get() == PUBLIC.encode()
    # The group's first model, while the exemption that names the priced one stays as it was.
    world.source.write_text(edited(
        "# A name with a price card in krepis/model_pricing.yaml: the publisher refuses a live group's\n"
        "    # first model without one, so the live first choice here stays publishable, byte for byte.\n"
        "    model: claude-opus-4-7\n",
        "# A promotion the publisher must refuse: it was not brought along with a price card.\n"
        "    model: deliberately-unpriced-model-xyz\n"), encoding="utf-8")
    assert world.run() == 2
    # The earlier published copy stays: the unpriced promotion never reaches the object.
    assert world.get() == PUBLIC.encode()
    assert world.check()["status"] == "error"
    assert "left as it was" in world.check()["summary"]
    assert "has no active price card" not in json.dumps(world.check())  # the ValueError is reported by type only
    printed = json.dumps(world.check()) + "".join(capfd.readouterr())
    assert "deliberately-unpriced-model-xyz" not in printed
    assert "alpha" not in printed


def with_row(row: str) -> str:
    return edited("  - id: old\n", f"  - {row}\n  - id: old\n")


def with_extra(fields: str) -> str:
    """One more row that would be published if *fields* held."""
    return with_row(f"{{<<: *row, id: extra, group: null, group_role: null, {fields}}}")


KEYWORDS = r"""keywords:
  alpha:
    offers: 'example/claude-opus-[\d.]+'
    versions:
    - {model: claude-opus-4-7, offered_as: example/claude-opus-4.7, since: 2026-06-01}
    - {model: claude-opus-4-6, offered_as: example/claude-opus-4.6, since: 2026-01-01, until: 2026-06-01}
    skip: [{offered_as: example/claude-opus-4.8, reason: Dearer.}]
"""


def with_keywords(old: str = "", new: str = "", source: str = REGISTRY) -> str:
    """The registry with one keyword, after *old* became *new* in that section."""
    assert old in KEYWORDS, old
    return KEYWORDS.replace(old, new, 1) + source


VISIBILITY = "group_visibility <0> needs a known group and two active models with different providers and hosts"
REFUSED = {  # case: (the damaged source, why the record says it was refused)
    "empty": ("", "<root>: model_type"),
    "not a mapping": ("- LEAKED\n", "<root>: model_type"),
    "not YAML": (PUBLIC + "LEAKED: [\n" + NATIVE + AGENT, "ParserError"),
    "truncated": (PUBLIC, "native_registry: missing; agent_registry: missing"),
    "misspelled private section": (edited("native_registry:", "native_registy:"), "native_registry: missing"),
    "unknown section": (REGISTRY + "LEAKED: 1\n", "<key>: extra_forbidden"),
    "repeated key": (PUBLIC + "schema_version: 1\n" + NATIVE + AGENT, "ConstructorError"),
    "no API models": ("models: []\n" + NATIVE + AGENT, "models: too_short"),
    "models of the wrong type": ("models: 7\n" + NATIVE + AGENT, "models: list_type"),
    "row that is not a mapping": (with_row("LEAKED"), "models.<key>: model_type"),
    "misspelled id": (edited("id: old", "idd: old"), "models.<key>.id: missing"),
    "id that is not text": (edited("id: old", "id: 7"), "models.<key>.id: string_type"),
    "blank id": (edited("id: old", 'id: " "'), "models.<key>.id: string_pattern_mismatch"),
    "two rows with one id": (with_row("{<<: *row, id: alpha}"), "models.0 repeats an id"),
    "native row": (with_row("{<<: *row, id: extra, execution_transport: native}"), "execution_transport: literal_error"),
    "native row without an id": (
        with_row("{name: LEAKED, execution_transport: native}"), "execution_transport: literal_error"),
    "native row that hides behind an API row's id": (
        with_row("{<<: *row, id: old, execution_transport: native}"), "execution_transport: literal_error"),
    "retired row with a misspelled status, which readers would call": (
        edited("status: deprecated", "statuss: deprecated"), "models.<key>.status: missing"),
    "unknown status": (edited("status: deprecated", "status: LEAKED"), "models.<key>.status: literal_error"),
    "misspelled reachable_from, which readers take as everywhere": (
        edited("deprecated\n    reachable_from", "deprecated\n    reachable_form"), "models.<key>.reachable_from: missing"),
    "native_egress as text, which readers take as false": (
        with_row('{<<: *row, id: extra, native_egress: "true"}'), "native_egress: bool_type"),
    "endpoint left empty, which the resolver takes as past the proxy": (
        with_row('{<<: *row, id: extra, endpoints: {openai: ""}}'), "expected an absolute http or https URL"),
    "wire without an address, which readers go by": (
        with_extra("endpoints: {openai: 'https://example.com', anthropic: null}"), "models.<key>.endpoints.<key>: string_type"),
    "address with a blank before it": (
        with_extra("endpoints: {openai: ' https://example.com'}"), "expected an absolute http or https URL"),
    "host written as an address, which the direct route cannot use": (
        with_extra("upstream_host: 'https://example.com'"), "models.<key>.upstream_host: string_pattern_mismatch"),
    "row without any wire": (with_extra("endpoints: {}"), "models.<key>.endpoints: too_short"),
    "group with an unknown model": (
        edited("high: [alpha, beta]", "high: [alpha, beta, LEAKED]"), "model_groups <0>.2 is an unknown model"),
    "group with one model twice": (
        edited("high: [alpha, beta]", "high: [alpha, beta, beta]"), "model_groups <0> lists a model twice"),
    "empty group": (edited("high: [alpha, beta]", "high: [alpha, beta]\n  LEAKED: []"), "model_groups.<key>: too_short"),
    "row that its group does not list": (
        edited("high: [alpha, beta]", "high: [alpha]"), "models.1 declares a group that does not list it"),
    "row without its role": (edited("id: beta, group_role: fallback", "id: beta, group_role: null"),
                             "models.1 needs both group and group_role"),
    "row excluded from an unknown group": (
        edited("excluded_from_group: high", "excluded_from_group: LEAKED"), "models.2 is excluded from an unknown group"),
    "row excluded without a reason": (edited("excluded_from_group_reason: |\n      Superseded.", "notes: LEAKED"),
                                      "models.2 needs both excluded_from_group and its reason"),
    "excluded row that is also a member": (
        edited("high: [alpha, beta]", "high: [alpha, beta, old]"), "models.2 is excluded from its group and also a member"),
    "visibility of an unknown model": (
        edited("public: alpha", "public: LEAKED"), VISIBILITY),
    "visibility that sends private work to the public provider": (
        edited("id: outside, provider: example-two", "id: outside, provider: example-one"), VISIBILITY),
    "visibility that sends private work to the public host": (
        edited("upstream_host: other.example.com", "upstream_host: example.com"), VISIBILITY),
    "visibility that does not say which host private work reaches": (
        edited("upstream_host: other.example.com", "upstream_host: null"), VISIBILITY),
    "visibility of an unknown group": (
        edited("group_visibility:\n  high:", "group_visibility:\n  LEAKED:"), VISIBILITY),
    "visibility of a retired model": (edited("private: outside", "private: old"), VISIBILITY),
    "exemption for an unknown group": (
        edited("groups: [high, high]", "groups: [high, LEAKED]"), "group_disjointness_exemptions.0 names an unknown group"),
    "billing for an unknown provider": (
        edited("  example-one:\n", "  LEAKED:\n"), "provider_billing names a provider that no model row has"),
    "price as text": (with_extra('cost_per_1m_input: "LEAKED"'), "models.<key>.cost_per_1m_input: float_type"),
    "long prompt from a length that LiteLLM would ignore": (
        with_extra("long_prompt: {above_tokens: 250000, cost_per_1m_input: 4, cost_per_1m_output: 15}"),
        "models.<key>.long_prompt.above_tokens: literal_error"),
    "long prompt that leaves one rate at the standard price": (
        with_extra("cost_per_1m_input: 2, cost_per_1m_output: 10, cost_per_1m_cache_read: 1, "
                   + "long_prompt: {above_tokens: 272000, cost_per_1m_input: 4, cost_per_1m_output: 15}"),
        "long_prompt must state exactly the rates that the row states"),
    "misspelled capability, which readers take as absent": (
        with_extra("capabilities: {<<: *capabilities, tool_choices: true}"),
        "models.<key>.capabilities.<key>: extra_forbidden"),
    "token limit as text": (with_extra('params: {max_tokens: "LEAKED"}'), "models.<key>.params.max_tokens: int_type"),
    "endpoint that is not a URL": (with_extra("endpoints: {openai: LEAKED}"), "expected an absolute http or https URL"),
    "thinking level without its parameters": (
        with_extra("thinking: {wire: openai, default: low, levels: [low, high], params: {low: {}}, "
                   + "source: 'https://example.com'}"), "default, levels and params disagree"),
    "exemption that ends before it begins": (edited("expires: 2099-01-01", "expires: 2025-01-01"), "expires precedes ruled"),
    "native row with a misspelled contract field": (
        edited("served_models: [native-model]", "served_model: [native-model]"), "native.served_models: missing"),
    "no live model": (
        edited("claude-opus-4-7\n    status: active", "claude-opus-4-7\n    status: unavailable")
        .replace("group_visibility:\n  high: {public: alpha, private: outside}\n", ""), "ValueError"),
    "two native rows with one id": (
        edited("native_registry:  # LEAKED\n", "native_registry:\n").replace("    - id: native-one", "    - &n\n      id: native-one")
        .replace("  model_groups: {native", "    - {<<: *n}\n  model_groups: {native"), "native_registry declares an id twice"),
    "native group with an unknown row": (
        edited("[native-one]", "[LEAKED]"), "native_registry.model_groups <0> needs unique members from its own rows"),
    "native name that is also an API name": (
        REGISTRY.replace("native-one", "alpha"), "an API and a native name are the same"),
    "API row among the native ones": (
        edited("execution_transport: native", "execution_transport: api"), "native_registry.models.<key>.execution_transport"),
    "invalid agents": (edited("kind: agent", "kind: LEAKED"), "agent_registry.agents.<key>.kind: literal_error"),
    "agent name that is also an API name": (
        REGISTRY.replace("agent-one", "alpha"), "a name is also used by API models or groups"),
    "agent name that is also a native name": (
        REGISTRY.replace("agent-one", "native-one"), "an agent and a native name are the same"),
    "agent name that is also a native group": (
        REGISTRY.replace("agent-one", "native-content"), "an agent and a native name are the same"),
    "plan for a native model, which the router cannot load": (
        REGISTRY + "  plans: {LEAKED: native-one}\n", "plans <0> names an unknown target"),
    "plan for a native group, which the router cannot load": (
        REGISTRY + "  plans: {LEAKED: native-content}\n", "plans <0> names an unknown target"),
    "plan with the name of a native model": (
        REGISTRY + "  plans: {native-one: agent-one}\n", "an agent and a native name are the same"),
    "flow style, which cannot be cut": (
        json.dumps({name: value for name, value in yaml.safe_load(REGISTRY).items()
                    if name != "group_disjointness_exemptions"}), "ParserError"),
    "explicit key, which cannot be cut": (edited("native_registry:  # LEAKED\n", "? native_registry\n:\n"), "ValueError"),
    "a keyword whose row runs another version": (
        with_keywords("- {model: claude-opus-4-7", "- {model: LEAKED"), "keywords <0> needs an active or unavailable model row"),
    "a keyword with no row": (with_keywords("alpha:", "LEAKED:"), "keywords <0> needs an active or unavailable model row"),
    "a row that runs a version no keyword names": (
        with_keywords(source=with_extra("model: LEAKED")), "models.2 runs a version that no keyword names"),
    "an id that names a version": (with_keywords(source=edited("id: outside", "id: LEAKED-4-7").replace(
        "private: outside", "private: LEAKED-4-7")), "models.3 has a version in its id"),
    "an old id that is gone": (with_keywords() + "old_ids: [LEAKED-4-7]\n", "old_ids names an id that is gone"),
    "a log whose running version has ended": (
        with_keywords("since: 2026-06-01}", "since: 2026-06-01, until: 2026-07-01}"), "only the first version has no until"),
    "a log with two running versions": (with_keywords(", until: 2026-06-01", ""), "only the first version has no until"),
    "a log out of order": (with_keywords("since: 2026-01-01", "since: 2026-07-01"), "versions must be in order"),
    "a pattern that would never see a version": (with_keywords("[\\d.]+", "LEAKED"), "offers must match each offered_as"),
    "a pattern that is none": (with_keywords("[\\d.]+", "[LEAKED"), "offers must match each offered_as"),
    "a private anchor used by a public section": (
        NATIVE.replace("status: active", "status: &s active") + PUBLIC.replace("Owner", "*s") + AGENT, "ComposerError"),
}


def test_the_row_that_the_damaged_rows_vary_is_published(world):
    world.source.write_text(with_extra("cost_per_1m_input: 1"), encoding="utf-8")
    assert world.run() == 0


def test_the_keyword_that_the_damaged_ones_vary_is_published_with_an_old_id(world):
    old_id = edited("id: outside", "id: outside-4-7").replace("private: outside", "private: outside-4-7")
    world.source.write_text(with_keywords(source=old_id).replace("keywords:", "old_ids: [outside-4-7]\nkeywords:", 1), encoding="utf-8")
    assert world.run() == 0


def test_a_keyword_whose_model_is_off_for_now_is_published(world):
    world.source.write_text(with_keywords("alpha:", "extra:", with_extra("status: unavailable")), encoding="utf-8")
    assert world.run() == 0


@pytest.mark.parametrize("target", ["agent-one", "agents", "alpha", "high"])
def test_a_plan_that_the_router_can_load_is_published(world, target):
    world.source.write_text(REGISTRY + f"  plans: {{plan: {target}}}\n", encoding="utf-8")
    assert world.run() == 0
    assert load_agents(load_registry(world.source)).plans == {"plan": target}


def test_a_registry_without_the_fields_that_no_reader_uses_is_published(world):
    slim = edited("    group: high\n    group_role: primary\n", "").replace(
        "id: beta, group_role: fallback", "id: beta").replace(", group: null, group_role: null", "")
    slim = slim[:slim.index("    excluded_from_group:")] + slim[slim.index("  # The model for private"):]
    slim = slim[:slim.index("provider_billing:")] + slim[slim.index("native_registry:"):]
    rows = yaml.safe_load(slim)["models"]
    assert not {"group", "group_role", "excluded_from_group", "excluded_from_group_reason", "max_context_tokens",
                "max_output_tokens", "api_key_env", "notes"} & {field for row in rows for field in row}
    assert "provider_billing" not in yaml.safe_load(slim)
    world.source.write_text(slim, encoding="utf-8")
    assert world.run() == 0
    assert yaml.safe_load(world.get())["model_groups"] == {"high": ["alpha", "beta"]}


@pytest.mark.parametrize("text, reason", REFUSED.values(), ids=REFUSED)
def test_a_refused_source_leaves_the_old_copy_and_turns_the_check_red(world, capfd, text, reason):
    assert world.run() == 0
    world.source.write_text(text, encoding="utf-8")
    assert world.run() == 2
    assert world.get() == PUBLIC.encode()
    assert world.check()["status"] == "error"
    assert "left as it was" in world.check()["summary"]
    assert reason in world.check()["findings"][0]["detail"]
    assert "LEAKED" not in json.dumps(world.check()) + "".join(capfd.readouterr())


def test_a_source_file_that_is_missing_or_not_text_is_refused_and_recorded(world):
    world.source.write_bytes(b"\xff\xfe")
    assert world.run() == 2
    world.source.unlink()
    assert world.run() == 2
    assert world.check()["status"] == "error"


@pytest.mark.parametrize("fault", [DENIED, ConnectTimeoutError(endpoint_url="https://LEAKED")], ids=["denied", "timeout"])
def test_a_failed_upload_leaves_the_old_copy_and_turns_the_check_red(world, capfd, fault):
    world.put(b"old")
    world.faults = {("PutObject", KEY, 1): fault}
    assert world.run() == 1
    assert world.get() == b"old"
    assert world.check()["status"] == "error"
    assert "The fixture registry is stale" in world.check()["summary"]
    assert "LEAKED" not in json.dumps(world.check()) + "".join(capfd.readouterr())


def test_a_run_that_could_not_upload_is_red_even_when_the_copy_is_right(world):
    world.put(PUBLIC.encode())
    world.faults = {("PutObject", KEY, 1): DENIED}
    assert world.run() == 1
    assert "could not upload" in world.check()["summary"]
    assert "HTTP 403" in world.check()["findings"][0]["detail"]


@pytest.mark.parametrize("fault", [DENIED, answer(200, PUBLIC.encode()[:50], len(PUBLIC.encode())), answer(200, b"other")],
                         ids=["denied", "cut off", "different"])
def test_a_read_back_that_is_not_the_whole_source_is_never_ok(world, fault):
    world.faults = {("GetObject", KEY, 2): fault}
    assert world.run() == 1
    assert world.check()["status"] == "error"


@pytest.mark.parametrize("before", [None, b"edited by hand"], ids=["absent", "different"])
def test_a_scheduled_run_repairs_the_copy_and_reports_that_no_push_run_had(world, before):
    if before:
        world.put(before)
    assert world.run("schedule") == 1
    assert world.get() == PUBLIC.encode()
    assert world.check()["status"] == "error"
    assert "no push run" in world.check()["summary"]


def test_a_scheduled_run_killed_after_its_repair_has_already_reported_the_fault(world):
    world.put(b"edited by hand")
    world.faults = {("GetObject", KEY, 2): Killed()}
    with pytest.raises(Killed):
        world.run("schedule")
    assert world.get() == PUBLIC.encode()
    assert world.check()["status"] == "error"


def test_a_scheduled_run_that_cannot_store_the_fault_leaves_it_for_the_next_run_to_find(world):
    world.put(b"edited by hand")
    world.faults = {("PutObject", CHECK_KEY, 1): DENIED}
    assert world.run("schedule") == 1
    assert world.get() == b"edited by hand"
    world.faults = {}
    assert world.run("schedule") == 1
    assert (world.get(), world.check()["status"]) == (PUBLIC.encode(), "error")


@pytest.mark.parametrize("step", [("PutObject", KEY, 1), ("GetObject", KEY, 2), ("PutObject", CHECK_KEY, 1)],
                         ids=["at the upload", "before the read-back", "before the record"])
def test_a_run_killed_at_any_step_records_nothing_as_ok_and_a_rerun_completes_it(world, step):
    world.put(b"old")
    world.faults = {step: Killed()}
    with pytest.raises(Killed):
        world.run()
    assert world.check() is None
    world.faults = {}
    assert world.run() == 0
    assert (world.get(), world.check()["status"]) == (PUBLIC.encode(), "ok")


def test_of_two_overlapping_runs_the_one_whose_copy_was_replaced_is_red(world):
    world.faults = {("GetObject", KEY, 2): lambda: world.put(b"the other run's registry")}
    assert world.run() == 1
    assert world.check()["status"] == "error"


@pytest.mark.parametrize("fault", [
    {("PutObject", CHECK_KEY, 1): DENIED},
    {("GetObject", CHECK_KEY, 1): DENIED},
    {("GetObject", CHECK_KEY, 1): answer(200, b'{"ran_at": "another run"}')},
], ids=["not written", "not readable", "another run's"])
def test_a_check_that_was_not_stored_fails_the_run_so_an_old_ok_is_not_trusted(world, fault):
    world.faults = fault
    assert world.run() == 1


def test_missing_credentials_fail_the_run_without_a_traceback(world, capfd):
    with pytest.MonkeyPatch.context() as patch:  # undone before moto takes its own credentials away
        for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE"):
            patch.delenv(name, raising=False)
        patch.setenv("AWS_EC2_METADATA_DISABLED", "true")
        for name in ("AWS_SHARED_CREDENTIALS_FILE", "AWS_CONFIG_FILE"):
            patch.setenv(name, "/dev/null")
        patch.setattr(mod.boto3, "client", lambda _service: boto3.session.Session().client("s3"))
        world.publisher.s3 = lambda: mod.boto3.client("s3")
        assert world.run() == 1
    printed = "".join(capfd.readouterr())
    assert "NoCredentialsError" in printed
    assert "Traceback" not in printed


def test_a_client_that_cannot_be_made_is_reported_by_type_only(world, monkeypatch, capfd):
    def refuse(_service):
        raise ValueError("LEAKED")

    monkeypatch.setattr(mod.boto3, "client", refuse)
    assert world.run() == 1
    printed = "".join(capfd.readouterr())
    assert "ValueError" in printed
    assert "LEAKED" not in printed


def test_a_dry_run_grades_the_source_and_touches_nothing(world):
    assert world.run("push", "--dry-run") == 0
    world.source.write_text("LEAKED")
    assert world.run("push", "--dry-run") == 2
    assert world.calls == {}


VALID = json.loads(SETTINGS.read_text())


@pytest.mark.parametrize("text", [
    "", "[]", "{", json.dumps({**VALID, "LEAKED": 1}), json.dumps({**VALID, "consumers": {}}),
    json.dumps({**VALID, "check_id": "LEAKED/check"}), json.dumps({**VALID, "registry_uri": "s3://LEAKED/key/"}),
    json.dumps({**VALID, "cadence_minutes": 0}), json.dumps({**VALID, "label": ""}),
    json.dumps({**VALID, "failure_impact": ""}),
    json.dumps({**VALID, "registry_uri": f"s3://{BUCKET}/{CHECK_KEY}"}),
    json.dumps(VALID)[:-1] + ', "label": "LEAKED"}',
], ids=["empty", "list", "cut off", "unknown field", "no readers", "nested check id", "prefix",
        "no cadence", "no label", "no impact", "where the check record goes", "repeated key"])
def test_unusable_settings_stop_the_run_before_it_publishes(world, tmp_path, capfd, text):
    settings = tmp_path / "settings.json"
    settings.write_text(text)
    with pytest.raises(SystemExit) as stopped:
        mod.main(["--settings", str(settings), "--registry", str(world.source), "--event-name", "push"])
    assert stopped.value.code == 2
    assert world.get() is None
    assert "LEAKED" not in "".join(capfd.readouterr())


@pytest.mark.parametrize("token", ["", "rehearsal-1"])
def test_no_check_record_of_the_shared_publisher_can_replace_the_registry(monkeypatch, token):
    lib = pytest.importorskip("nousergon_lib.fleet_check_result")
    sent = {}
    monkeypatch.setenv(lib.rehearsal.RUN_TOKEN_ENV, token)
    monkeypatch.setenv(lib.ALLOW_TEST_WRITES_ENV, "1")
    monkeypatch.setattr("boto3.client", lambda *_, **__: type("S3", (), {"put_object": lambda _, **call: sent.update(call)})())
    envelope = lib.build(check_id="registry.yaml", label="x", cadence_minutes=1, status="ok", summary="x", findings=[])
    assert lib.emit(envelope, dry_run=False)
    assert ("rehearsal-1" in sent["Key"]) is bool(token)
    with pytest.raises(mod.ValidationError):
        mod.PublishSettings.model_validate({**VALID, "registry_uri": f"s3://{sent['Bucket']}/{sent['Key']}"})
