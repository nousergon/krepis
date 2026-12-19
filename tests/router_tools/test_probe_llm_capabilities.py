"""Exercise capability classification and CLI outcomes with synthetic HTTP responses."""

from __future__ import annotations

import json
import sys
import urllib.error
from unittest import mock

import pytest


from krepis import probe_llm_capabilities as probe

REGISTRY_YAML = """
schema_version: 1
model_groups:
  ultra:
    - glm-5.2-direct
    - glm-5.2
models:
  - id: glm-5.2-direct
    provider: zhipu
    route: egress_proxy
    model: glm-5.2
    status: active
    params:
      structured_outputs: false
    capabilities:
      tool_choice: false
      web_search: false
  - id: glm-5.2
    provider: openrouter
    route: egress_proxy
    model: z-ai/glm-5.2
    status: active
    params:
      structured_outputs: false
    capabilities:
      tool_choice: false
      web_search: true
  - id: claude-sonnet-5
    provider: openrouter
    route: egress_proxy
    model: anthropic/claude-sonnet-5
    status: active
    params:
      structured_outputs: true
    capabilities:
      tool_choice: true
      web_search: true
  - id: deepseek-v4-flash
    provider: deepseek
    route: egress_proxy
    model: deepseek-v4-flash
    status: active
    params:
      structured_outputs: false
    capabilities:
      tool_choice: false
      web_search: false
"""


@pytest.fixture
def registry(tmp_path):
    p = tmp_path / "LLM_MODEL_REGISTRY.yaml"
    p.write_text(REGISTRY_YAML)
    return p


@pytest.fixture(autouse=True)
def _no_live_stream(request):
    """Never let a test reach a real `text/event-stream` endpoint."""
    if request.node.get_closest_marker("real_stream_transport"):
        yield
        return
    with mock.patch.object(probe, "_post_stream", return_value=(2, "stop")):
        yield


def _http_error(status, body: bytes):
    return urllib.error.HTTPError(
        "http://r", status, "err", {}, __import__("io").BytesIO(body)
    )


class TestProbeStructuredOutputs:
    def _probe(self, body=None, err=None):
        target = (
            mock.patch.object(probe, "_post", side_effect=err)
            if err
            else mock.patch.object(probe, "_post", return_value=body)
        )
        with target:
            return probe.probe_structured_outputs(
                "glm-5.2-direct", router_url="http://r", api_key="k", timeout=5
            )

    def test_schema_matching_json_is_observed(self):
        body = {"choices": [{"message": {"content": '{"answer": "ok"}'}}]}
        r = self._probe(body)
        assert r["applicable"] is True
        assert r["observed"] is True

    def test_json_missing_required_field_is_not_observed(self):
        body = {"choices": [{"message": {"content": '{"wrong_key": "ok"}'}}]}
        r = self._probe(body)
        assert r["observed"] is False
        assert "did not match" in r["detail"]

    def test_extra_property_violates_additional_properties_false(self):
        body = {
            "choices": [{"message": {"content": '{"answer": "ok", "extra": "nope"}'}}]
        }
        r = self._probe(body)
        assert r["observed"] is False

    def test_transport_failure_is_not_observed(self):
        r = self._probe(err=OSError("refused"))
        assert r["observed"] is False
        assert "OSError" in r["detail"]


class TestProbeToolChoice:
    def _probe(self, body=None, err=None):
        target = (
            mock.patch.object(probe, "_post", side_effect=err)
            if err
            else mock.patch.object(probe, "_post", return_value=body)
        )
        with target:
            return probe.probe_tool_choice(
                "claude-sonnet-5", router_url="http://r", api_key="k", timeout=5
            )

    def test_matching_tool_call_is_observed(self):
        body = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "tool_calls": [
                            {
                                "function": {
                                    "name": probe._TOOL_NAME,
                                    "arguments": '{"value":"ok"}',
                                }
                            }
                        ]
                    },
                }
            ]
        }
        r = self._probe(body)
        assert r["observed"] is True


class TestProbeWebSearch:
    def test_anthropic_provider_uses_forced_tool_choice_shape(self):
        entry = {"id": "claude-x", "provider": "anthropic"}
        captured = {}

        def _post(url, payload, api_key, timeout):
            captured.update(payload)
            return {
                "usage": {},
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "x",
                            "annotations": [{"type": "url_citation"}],
                        },
                    }
                ],
            }

        with mock.patch.object(probe, "_post", side_effect=_post):
            probe.probe_web_search(entry, router_url="http://r", api_key="k", timeout=5)
        assert captured["tool_choice"] == {"type": "tool", "name": "web_search"}


class TestSchemaMatcher:
    def test_wrong_type_fails(self):
        assert probe._matches_schema({"answer": 5}, probe._SCHEMA) is False

    def test_non_dict_fails_object_schema(self):
        assert probe._matches_schema("not an object", probe._SCHEMA) is False


class TestProbeEntryClassification:
    def _entry(self, **over):
        e = {
            "id": "x",
            "provider": "deepseek",
            "route": "egress_proxy",
            "model": "x",
            "status": "active",
            "params": {"structured_outputs": False},
            "capabilities": {"tool_choice": False, "web_search": False},
        }
        e.update(over)
        return e

    def test_declared_false_observed_true_is_advisory_not_fail(self):
        entry = self._entry()  # everything declared false
        with (
            mock.patch.object(
                probe,
                "probe_structured_outputs",
                return_value={
                    "applicable": True,
                    "observed": True,
                    "detail": "worked anyway",
                },
            ),
            mock.patch.object(
                probe,
                "probe_tool_choice",
                return_value={"applicable": True, "observed": False, "detail": ""},
            ),
            mock.patch.object(
                probe,
                "probe_web_search",
                return_value={"applicable": False, "observed": False, "detail": ""},
            ),
            mock.patch.object(
                probe,
                "probe_streaming",
                return_value={"applicable": True, "observed": False, "detail": ""},
            ),
        ):
            r = probe.probe_entry(entry, router_url="http://r", api_key="k", timeout=5)
        assert r["healthy"] is True  # advisory never fails the run
        so = next(f for f in r["findings"] if f["capability"] == "structured_outputs")
        assert so["status"] == "advisory"


class TestRun:
    def test_probes_every_live_entry(self, registry, monkeypatch):
        monkeypatch.setenv("LLM_MODEL_REGISTRY_PATH", str(registry))
        monkeypatch.setenv("LITELLM_MASTER_KEY", "k")
        healthy_body = {
            "usage": {"web_search_requests": 0},
            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
        }
        with mock.patch.object(probe, "_post", return_value=healthy_body):
            results = probe.run("http://r", 5)
        assert {r["id"] for r in results} == {
            "glm-5.2-direct",
            "glm-5.2",
            "claude-sonnet-5",
            "deepseek-v4-flash",
        }

    def test_only_with_unknown_id_is_a_probe_error(self, registry, monkeypatch):
        monkeypatch.setenv("LLM_MODEL_REGISTRY_PATH", str(registry))
        monkeypatch.setenv("LITELLM_MASTER_KEY", "k")
        with pytest.raises(probe.ProbeError, match="no live entry"):
            probe.run("http://r", 5, only_ids=["does-not-exist"])

    def test_empty_registry_is_a_probe_error(self, tmp_path, monkeypatch):
        p = tmp_path / "r.yaml"
        p.write_text("schema_version: 1\nmodel_groups: {}\nmodels: []\n")
        monkeypatch.setenv("LLM_MODEL_REGISTRY_PATH", str(p))
        monkeypatch.setenv("LITELLM_MASTER_KEY", "k")
        with pytest.raises(probe.ProbeError, match="no live models"):
            probe.run("http://r", 5)

    def test_missing_registry_is_a_probe_error(self, monkeypatch, tmp_path):
        monkeypatch.setenv("LLM_MODEL_REGISTRY_PATH", str(tmp_path / "nope.yaml"))
        with pytest.raises(probe.ProbeError, match="that file does not exist"):
            probe.run("http://r", 5)


UNSERVABLE_REGISTRY_YAML = """
schema_version: 1
model_groups: {}
models:
  - id: claude-sonnet-5
    provider: openrouter
    route: egress_proxy
    upstream_host: denied.example.invalid
    model: anthropic/claude-sonnet-5
    status: active
    params:
      structured_outputs: true
    capabilities:
      tool_choice: true
      web_search: true
  - id: deepseek-v4-flash
    provider: deepseek
    route: egress_proxy
    upstream_host: served.example.invalid
    model: deepseek-v4-flash
    status: active
    params:
      structured_outputs: false
    capabilities:
      tool_choice: false
      web_search: false
"""


class TestUnservableFromBox:
    @pytest.fixture
    def unservable_registry(self, tmp_path):
        p = tmp_path / "LLM_MODEL_REGISTRY.yaml"
        p.write_text(UNSERVABLE_REGISTRY_YAML)
        return p

    def test_refused_upstream_is_skipped_not_failed(
        self, unservable_registry, monkeypatch
    ):
        monkeypatch.setenv("LLM_MODEL_REGISTRY_PATH", str(unservable_registry))
        monkeypatch.setenv("LITELLM_MASTER_KEY", "k")
        served = frozenset({"served.example.invalid", "another.example.invalid"})
        with (
            mock.patch.object(probe, "_configured_upstream_hosts", return_value=served),
            mock.patch.object(
                probe,
                "_post",
                return_value={
                    "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]
                },
            ),
        ):
            results = probe.run("http://r", 5)
        by_id = {r["id"]: r for r in results}
        assert by_id["claude-sonnet-5"]["healthy"] is True
        assert by_id["claude-sonnet-5"]["findings"] == []
        assert "denied.example.invalid" in by_id["claude-sonnet-5"]["unservable"]
        assert "egress proxy route table" in by_id["claude-sonnet-5"]["unservable"]
        assert by_id["deepseek-v4-flash"].get("unservable") is None
        assert by_id["deepseek-v4-flash"]["findings"] != []

    def test_skipped_entry_never_makes_a_network_call(
        self, unservable_registry, monkeypatch
    ):
        """The whole point: a refused host is never dialed at all."""
        monkeypatch.setenv("LLM_MODEL_REGISTRY_PATH", str(unservable_registry))
        monkeypatch.setenv("LITELLM_MASTER_KEY", "k")
        served = frozenset({"served.example.invalid"})
        with (
            mock.patch.object(probe, "_configured_upstream_hosts", return_value=served),
            mock.patch.object(probe, "_post") as post,
        ):
            post.return_value = {
                "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]
            }
            probe.run("http://r", 5, only_ids=["claude-sonnet-5"])
        post.assert_not_called()

    def test_launcher_not_found_is_a_probe_error(
        self, unservable_registry, monkeypatch
    ):
        monkeypatch.setenv("LLM_MODEL_REGISTRY_PATH", str(unservable_registry))
        monkeypatch.setenv("LITELLM_MASTER_KEY", "k")
        with (
            mock.patch.object(
                probe,
                "_configured_upstream_hosts",
                side_effect=probe.ProbeError(
                    "could not derive egress-proxy route table"
                ),
            ),
            pytest.raises(probe.ProbeError, match="egress-proxy route table"),
        ):
            probe.run("http://r", 5)

    def test_no_egress_proxy_entries_never_derives_routes(self, registry, monkeypatch):
        """The shared `registry` fixture's entries carry no `upstream_host`, so"""
        monkeypatch.setenv("LLM_MODEL_REGISTRY_PATH", str(registry))
        monkeypatch.setenv("LITELLM_MASTER_KEY", "k")
        with (
            mock.patch.object(probe, "_configured_upstream_hosts") as bh,
            mock.patch.object(
                probe,
                "_post",
                return_value={
                    "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]
                },
            ),
        ):
            probe.run("http://r", 5)
        bh.assert_not_called()


class TestClosesWhen:
    """ "A probe exists that fails when a registry entry declares"""

    _FLIPPED_TRUE = REGISTRY_YAML.replace(
        "  - id: glm-5.2-direct\n"
        "    provider: zhipu\n"
        "    route: egress_proxy\n"
        "    model: glm-5.2\n"
        "    status: active\n"
        "    params:\n"
        "      structured_outputs: false\n",
        "  - id: glm-5.2-direct\n"
        "    provider: zhipu\n"
        "    route: egress_proxy\n"
        "    model: glm-5.2\n"
        "    status: active\n"
        "    params:\n"
        "      structured_outputs: true\n",
    )

    def _ignoring_json_schema_body(self):
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": "Here is a memorandum summarizing the "
                        "requested information in prose form."
                    },
                }
            ],
        }

    def test_current_correct_state_passes(self, registry, monkeypatch):
        """The real committed registry (structured_outputs: false on"""
        monkeypatch.setenv("LLM_MODEL_REGISTRY_PATH", str(registry))
        monkeypatch.setenv("LITELLM_MASTER_KEY", "k")

        with mock.patch.object(
            probe, "_post", return_value=self._ignoring_json_schema_body()
        ):
            results = probe.run("http://r", 5, only_ids=["glm-5.2-direct"])

        entry = results[0]
        assert entry["healthy"] is True
        so = next(
            f for f in entry["findings"] if f["capability"] == "structured_outputs"
        )
        assert so["status"] == "ok"


class TestExitCodes:
    def _main(self, results, argv):
        with (
            mock.patch.object(
                sys,
                "argv",
                ["p", "--router-url", "https://router.example.invalid", *argv],
            ),
            mock.patch.object(probe, "run", return_value=results),
        ):
            with pytest.raises(SystemExit) as e:
                probe.main()
            return e.value.code

    def _finding(self, status):
        return {
            "capability": "structured_outputs",
            "declared": True,
            "observed": status != "fail",
            "status": status,
            "detail": "d",
        }

    def test_all_healthy_exits_zero(self):
        healthy = [{"id": "x", "healthy": True, "findings": [self._finding("ok")]}]
        with (
            mock.patch.object(
                sys, "argv", ["p", "--router-url", "https://router.example.invalid"]
            ),
            mock.patch.object(probe, "run", return_value=healthy),
        ):
            probe.main()  # must NOT raise SystemExit

    def test_a_fail_exits_one(self):
        failing = [{"id": "x", "healthy": False, "findings": [self._finding("fail")]}]
        assert self._main(failing, []) == 1

    def test_cannot_run_exits_two(self):
        with (
            mock.patch.object(
                sys, "argv", ["p", "--router-url", "https://router.example.invalid"]
            ),
            mock.patch.object(
                probe, "run", side_effect=probe.ProbeError("no registry")
            ),
        ):
            with pytest.raises(SystemExit) as e:
                probe.main()
        assert e.value.code == 2

    def test_json_output_is_parseable(self, capsys):
        healthy = [{"id": "x", "healthy": True, "findings": [self._finding("ok")]}]
        with (
            mock.patch.object(
                sys,
                "argv",
                ["p", "--router-url", "https://router.example.invalid", "--json"],
            ),
            mock.patch.object(probe, "run", return_value=healthy),
        ):
            probe.main()  # must NOT raise SystemExit
        assert json.loads(capsys.readouterr().out)[0]["id"] == "x"


class TestUrlSchemeValidation:
    def test_http_schemes_allowed(self, folded_case) -> None:
        def check_case(url):
            assert probe._validate_url(url) == url

        cases = ["http://127.0.0.1:43123", "https://r.example"]
        for case_index, url in enumerate(cases, start=1):
            with folded_case(row=case_index):
                check_case(url)

    def test_other_schemes_rejected(self, folded_case) -> None:
        def check_case(url):
            with pytest.raises(probe.ProbeError, match="not one of"):
                probe._validate_url(url)

        cases = ["file:///etc/passwd", "ftp://x/y"]
        for case_index, url in enumerate(cases, start=1):
            with folded_case(row=case_index):
                check_case(url)


class TestProbeStreaming:
    """The capability that decides whether `resolve_group_spec(requires="""

    def _probe(self, ret=None, err=None):
        target = (
            mock.patch.object(probe, "_post_stream", side_effect=err)
            if err
            else mock.patch.object(probe, "_post_stream", return_value=ret)
        )
        with target:
            return probe.probe_streaming(
                "x", router_url="http://r", api_key="k", timeout=5
            )

    def test_single_buffered_chunk_is_not_a_stream(self):
        """The whole reason this probe asserts on chunk COUNT: a 200 with a"""
        r = self._probe(ret=(1, "stop"))
        assert r["observed"] is False
        assert "ONE chunk" in r["detail"]
        assert "idle_timeout" in r["detail"]

    def test_no_content_frames_is_not_observed(self):
        r = self._probe(ret=(0, "stop"))
        assert r["observed"] is False
        assert "no frame carried" in r["detail"]

    def test_http_error_is_reported_not_raised(self):
        r = self._probe(err=_http_error(400, b"stream unsupported"))
        assert r["observed"] is False
        assert "HTTP 400" in r["detail"]
        assert "stream unsupported" in r["detail"]

    def test_transport_exception_is_reported_not_raised(self):
        r = self._probe(err=TimeoutError("no first chunk"))
        assert r["observed"] is False
        assert "TimeoutError" in r["detail"]


@pytest.mark.real_stream_transport
class TestPostStreamFrameCounting:
    """`_post_stream` must count CONTENT deltas, not protocol frames."""

    def _run(self, frames: list[bytes]):
        resp = mock.MagicMock()
        resp.__enter__.return_value = iter(frames)
        resp.__exit__.return_value = False
        with mock.patch.object(probe.urllib.request, "urlopen", return_value=resp):
            return probe._post_stream("http://r", {"model": "x"}, "k", 5)

    def test_counts_only_content_deltas(self):
        chunks, finish = self._run(
            [
                b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n',
                b"\n",
                b'data: {"choices":[{"delta":{"content":"one"}}]}\n',
                b'data: {"choices":[{"delta":{"content":"two"}}]}\n',
                b"data: [DONE]\n",
            ]
        )
        assert chunks == 2  # the role-only preamble is not a content chunk

    def test_buffered_single_frame_counts_one(self):
        chunks, finish = self._run(
            [
                b'data: {"choices":[{"delta":{"content":"one two three"},'
                b'"finish_reason":"stop"}]}\n',
                b"data: [DONE]\n",
            ]
        )
        assert chunks == 1
        assert finish == "stop"

    def test_malformed_frame_is_skipped_not_fatal(self):
        chunks, _ = self._run(
            [
                b"data: {not json\n",
                b'data: {"choices":[{"delta":{"content":"a"}}]}\n',
                b'data: {"choices":[{"delta":{"content":"b"}}]}\n',
            ]
        )
        assert chunks == 2

    def test_reasoning_content_counts_as_a_chunk(self):
        """Reasoning models emit `reasoning_content` deltas before any"""
        chunks, _ = self._run(
            [
                b'data: {"choices":[{"delta":{"reasoning_content":"hmm"}}]}\n',
                b'data: {"choices":[{"delta":{"reasoning_content":"still"}}]}\n',
            ]
        )
        assert chunks == 2

    def test_stops_reading_once_the_verdict_is_reached(self):
        """A verdict that cannot change must not drain the rest of a"""
        frames = [b'data: {"choices":[{"delta":{"content":"x"}}]}\n'] * 50
        it = iter(frames)
        consumed = []

        def _tracking():
            for f in it:
                consumed.append(f)
                yield f

        resp = mock.MagicMock()
        resp.__enter__.return_value = _tracking()
        resp.__exit__.return_value = False
        with mock.patch.object(probe.urllib.request, "urlopen", return_value=resp):
            chunks, _ = probe._post_stream("http://r", {"model": "x"}, "k", 5)
        assert chunks == probe._STREAMING_MIN_CHUNKS
        assert len(consumed) == probe._STREAMING_MIN_CHUNKS


class TestStreamingIsGradedAgainstTheRouterContract:
    """`streaming` is one of exactly two ROUTABLE capabilities — a wrong"""

    def _entry(self, caps):
        return {
            "id": "x",
            "provider": "deepseek",
            "route": "egress_proxy",
            "model": "x",
            "status": "active",
            "params": {"structured_outputs": False},
            "capabilities": caps,
        }

    def _findings(self, entry, observed):
        with (
            mock.patch.object(
                probe,
                "probe_structured_outputs",
                return_value={"applicable": True, "observed": False, "detail": ""},
            ),
            mock.patch.object(
                probe,
                "probe_tool_choice",
                return_value={"applicable": True, "observed": False, "detail": ""},
            ),
            mock.patch.object(
                probe,
                "probe_web_search",
                return_value={"applicable": False, "observed": False, "detail": ""},
            ),
            mock.patch.object(
                probe,
                "probe_streaming",
                return_value={"applicable": True, "observed": observed, "detail": ""},
            ),
        ):
            r = probe.probe_entry(entry, router_url="http://r", api_key="k", timeout=5)
        return next(f for f in r["findings"] if f["capability"] == "streaming"), r

    def test_absent_key_but_streaming_works_is_advisory(self):
        """Under-claiming a ROUTABLE capability costs the group an arm it"""
        f, r = self._findings(self._entry({"tool_choice": False}), observed=True)
        assert f["status"] == "advisory"
        assert r["healthy"] is True

    def test_streaming_is_in_phase_1(self):
        assert "streaming" in probe.PHASE_1_CAPABILITIES

    def test_every_routable_capability_is_probed(self):
        """The invariant this change exists to establish: nothing that"""
        from krepis import model_registry as _mr

        accounted_for = probe.PHASE_1_CAPABILITIES + probe.PHASE_2_DEFERRED_CAPABILITIES
        for cap in _mr.ROUTABLE_CAPABILITIES:
            assert cap in accounted_for, (
                f"{cap!r} changes which rows a group resolves to but is not "
                f"probed or listed in PHASE_2_DEFERRED — a wrong declaration "
                f"is unobservable"
            )


class TestInconclusive:
    def _entry(self, **caps):
        return {
            "id": "m",
            "provider": "zhipu",
            "capabilities": {
                "structured_outputs": False,
                "tool_choice": True,
                "web_search": False,
                "streaming": False,
                **caps,
            },
        }

    def test_429_on_a_declared_capability_is_inconclusive_not_fail(self):
        with (
            mock.patch.object(probe, "_INCONCLUSIVE_RETRY_S", 0),
            mock.patch.object(
                probe, "_post", side_effect=_http_error(429, b"overloaded")
            ),
        ):
            r = probe.probe_entry(
                self._entry(), router_url="http://r", api_key="k", timeout=5
            )
        tc = next(f for f in r["findings"] if f["capability"] == "tool_choice")
        assert tc["status"] == "inconclusive"
        assert "HTTP 429" in tc["detail"]
        assert r["healthy"] is True

    def test_urlopen_does_not_retry_a_400(self):
        with mock.patch.object(
            probe.urllib.request, "urlopen", side_effect=_http_error(400, b"bad")
        ) as uo:
            with pytest.raises(urllib.error.HTTPError):
                probe._urlopen_retrying(object(), 5)
        assert uo.call_count == 1

    def test_second_429_propagates_for_the_caller_to_grade(self):
        with (
            mock.patch.object(probe, "_INCONCLUSIVE_RETRY_S", 0),
            mock.patch.object(
                probe.urllib.request,
                "urlopen",
                side_effect=[_http_error(429, b"a"), _http_error(429, b"b")],
            ),
        ):
            with pytest.raises(urllib.error.HTTPError) as ei:
                probe._urlopen_retrying(object(), 5)
        assert ei.value.code == 429

    def test_inconclusive_run_exits_zero_and_names_the_entry(self, capsys):
        results = [
            {
                "id": "m",
                "healthy": True,
                "findings": [
                    {
                        "capability": "tool_choice",
                        "declared": True,
                        "observed": False,
                        "status": "inconclusive",
                        "detail": "HTTP 429: x",
                    }
                ],
            }
        ]
        with (
            mock.patch.object(
                sys, "argv", ["probe", "--router-url", "https://router.example.invalid"]
            ),
            mock.patch.object(probe, "run", return_value=results),
        ):
            probe.main()  # no SystemExit: inconclusive is not a failure
        err = capsys.readouterr().err
        assert "inconclusive" in err and "m" in err


def test_empty_published_egress_route_table_fails_closed(monkeypatch):
    monkeypatch.setenv("LITELLM_EGRESS_ROUTE_TABLE", "fixture")
    provider = mock.Mock()
    provider.upstream_hosts.return_value = frozenset()
    monkeypatch.setattr(probe, "import_module", lambda _: provider)

    with pytest.raises(probe.ProbeError, match="route table 'fixture' is empty"):
        probe._configured_upstream_hosts()
    provider.upstream_hosts.assert_called_once_with("fixture")
