"""Tests for ``krepis.llm_config`` — spec parsing + env→SSM→default resolution."""

import json

import pytest

from krepis.llm_config import (
    LLMConfigError,
    ModelSpec,
    clear_spec_cache,
    parse_model_spec,
    resolve_model_spec,
)


@pytest.fixture(autouse=True)
def _clean_cache():
    clear_spec_cache()
    yield
    clear_spec_cache()


# ── parse_model_spec ──────────────────────────────────────────────────────


class TestParseCompact:
    def test_provider_model(self):
        spec = parse_model_spec("anthropic:claude-haiku-4-5")
        assert spec.provider == "anthropic"
        assert spec.model == "claude-haiku-4-5"

    def test_openrouter_slug_keeps_variant_suffix(self):
        # Split on FIRST colon only — the :floor variant belongs to the model.
        spec = parse_model_spec("openrouter:deepseek/deepseek-v4-flash:floor")
        assert spec.provider == "openrouter"
        assert spec.model == "deepseek/deepseek-v4-flash:floor"

    @pytest.mark.parametrize("bad", ["", "   ", "no-colon", ":model", "provider:"])
    def test_malformed_raises(self, bad):
        with pytest.raises(LLMConfigError):
            parse_model_spec(bad)


class TestParseJson:
    def test_full_object(self):
        spec = parse_model_spec(
            '{"provider": "openrouter", "model": "moonshotai/kimi-k2.6", '
            '"max_tokens": 8192, "structured_outputs": false}'
        )
        assert spec.provider == "openrouter"
        assert spec.model == "moonshotai/kimi-k2.6"
        assert spec.max_tokens == 8192
        assert spec.structured_outputs is False

    def test_unknown_field_raises(self):
        with pytest.raises(LLMConfigError, match="unknown field"):
            parse_model_spec('{"provider": "openai", "model": "x", "nope": 1}')

    def test_missing_required_raises(self):
        with pytest.raises(LLMConfigError, match="provider.*model|'provider' and 'model'"):
            parse_model_spec('{"provider": "openai"}')

    def test_json_array_raises(self):
        with pytest.raises(LLMConfigError):
            parse_model_spec("{broken json")

    def test_reasoning_field_parsed(self):
        spec = parse_model_spec(
            '{"provider": "openrouter", "model": "moonshotai/kimi-k2.6", '
            '"reasoning": {"effort": "low"}}'
        )
        assert spec.reasoning == {"effort": "low"}

    def test_reasoning_defaults_to_none(self):
        spec = parse_model_spec('{"provider": "openai", "model": "x"}')
        assert spec.reasoning is None


#: (field, wrong value, the type the error must name, the type it found).
#: A wrong value for each of the ten JSON fields: a dataclass checks no type,
#: so each of these used to be accepted here and fail inside a provider call.
_WRONG_TYPED_FIELDS = [
    ("provider", 7, "a string", "int"),
    ("model", ["x"], "a string", "list"),
    ("max_tokens", "invalid", "an integer", "str"),
    ("base_url", 42, "a string or null", "int"),
    ("api_key_env", True, "a string or null", "bool"),
    ("reasoning", "low", "an object or null", "str"),
    ("structured_outputs", "yes", "true or false", "str"),
    ("supports_automatic_prefix_caching", 1, "true or false", "int"),
    ("supports_streaming", [], "true or false", "list"),
    ("supports_prompt_caching", "yes", "true, false or null", "str"),
]


class TestWrongFieldTypeIsRefusedAtReadTime:
    """A wrong value type is refused where the setting is read, with the
    field's name, its expected type and the source — never from inside a
    provider call, far from the setting that caused it.
    """

    @pytest.mark.parametrize(
        ("field", "wrong", "expected", "found"),
        _WRONG_TYPED_FIELDS,
        ids=[row[0] for row in _WRONG_TYPED_FIELDS],
    )
    def test_wrong_type_raises_and_names_field_and_type(
        self, field, wrong, expected, found
    ):
        good = {"provider": "openai", "model": "example"}
        spec_object = {**good, field: wrong}
        with pytest.raises(LLMConfigError) as exc:
            parse_model_spec(json.dumps(spec_object), source="ssm /p/llm")
        message = str(exc.value)
        assert repr(field) in message, "the error must name the field"
        assert expected in message, "the error must name the expected type"
        assert found in message, "the error must name the type it found"
        assert "ssm /p/llm" in message, "the error must name the source"

    def test_the_value_itself_is_not_printed(self):
        # The wrong value may be credential-shaped; only its type is reported.
        with pytest.raises(LLMConfigError) as exc:
            parse_model_spec(
                '{"provider": "openai", "model": "example", "max_tokens": "sk-abc123"}'
            )
        assert "sk-abc123" not in str(exc.value)
        assert "str" in str(exc.value)

    @pytest.mark.parametrize("wrong", [True, False])
    def test_a_boolean_is_not_an_integer_for_max_tokens(self, wrong):
        with pytest.raises(LLMConfigError, match="max_tokens"):
            parse_model_spec(
                json.dumps(
                    {"provider": "openai", "model": "example", "max_tokens": wrong}
                )
            )

    @pytest.mark.parametrize("field", ["provider", "model", "max_tokens",
                                       "structured_outputs", "supports_streaming",
                                       "supports_automatic_prefix_caching"])
    def test_null_is_refused_where_the_field_has_no_null(self, field):
        with pytest.raises(LLMConfigError, match=f"{field}.*may not be null"):
            parse_model_spec(
                json.dumps({"provider": "openai", "model": "example", field: None})
            )

    def test_the_right_types_give_the_same_spec_as_before(self):
        spec = parse_model_spec(
            '{"provider": "openrouter", "model": "moonshotai/kimi-k2.6", '
            '"max_tokens": 8192, "base_url": null, "api_key_env": null, '
            '"reasoning": {"effort": "low"}, "structured_outputs": false, '
            '"supports_automatic_prefix_caching": true, '
            '"supports_prompt_caching": false, "supports_streaming": false}'
        )
        assert spec == ModelSpec(
            provider="openrouter",
            model="moonshotai/kimi-k2.6",
            max_tokens=8192,
            base_url=None,
            api_key_env=None,
            reasoning={"effort": "low"},
            structured_outputs=False,
            supports_automatic_prefix_caching=True,
            supports_prompt_caching=False,
            supports_streaming=False,
        )


# ── ModelSpec transport / resolution ──────────────────────────────────────


class TestModelSpec:
    def test_builtin_transports(self):
        assert ModelSpec("anthropic", "m").transport == "anthropic"
        assert ModelSpec("openai", "m").transport == "openai"
        assert ModelSpec("openrouter", "m").transport == "openai"

    def test_builtin_defaults(self):
        spec = ModelSpec("openrouter", "m")
        assert spec.resolved_base_url() == "https://openrouter.ai/api/v1"
        assert spec.resolved_api_key_env() == "OPENROUTER_API_KEY"

    def test_supports_automatic_prefix_caching_defaults_false(self):
        spec = ModelSpec("anthropic", "claude-haiku-4-5")
        assert spec.supports_automatic_prefix_caching is False

    def test_supports_automatic_prefix_caching_from_json(self):
        spec = parse_model_spec(
            '{"provider": "openrouter", "model": "deepseek/deepseek-v4-flash:floor", '
            '"supports_automatic_prefix_caching": true}'
        )
        assert spec.supports_automatic_prefix_caching is True

    def test_supports_automatic_prefix_caching_ssm_round_trip(self):
        ssm = _FakeSSM({
            "/p/llm": '{"provider": "openai", "model": "gpt-5", '
                      '"supports_automatic_prefix_caching": true}'
        })
        spec = resolve_model_spec("/p/llm", default=ModelSpec("anthropic", "x"), ssm_client=ssm)
        assert spec.supports_automatic_prefix_caching is True

    def test_custom_provider_requires_explicit_fields(self):
        bare = ModelSpec("vllm_spot", "my-model")
        assert bare.transport == "openai"
        with pytest.raises(LLMConfigError, match="base_url"):
            bare.resolved_base_url()
        with pytest.raises(LLMConfigError, match="api_key_env"):
            bare.resolved_api_key_env()

        full = ModelSpec(
            "vllm_spot",
            "my-model",
            base_url="http://10.0.0.12:8000/v1",
            api_key_env="VLLM_API_KEY",
        )
        assert full.resolved_base_url() == "http://10.0.0.12:8000/v1"
        assert full.resolved_api_key_env() == "VLLM_API_KEY"


# ── resolve_model_spec ────────────────────────────────────────────────────


class _FakeSSM:
    """Minimal get_parameter stub; raises KeyError-ish error on missing."""

    def __init__(self, params=None):
        self.params = dict(params or {})
        self.calls = 0

    def get_parameter(self, Name, WithDecryption):  # noqa: N803 — boto3 shape
        self.calls += 1
        if Name not in self.params:
            raise RuntimeError(f"ParameterNotFound: {Name}")
        return {"Parameter": {"Value": self.params[Name]}}


DEFAULT = ModelSpec("anthropic", "claude-haiku-4-5")


class TestResolve:
    def test_env_override_wins(self, monkeypatch):
        ssm = _FakeSSM({"/p/llm": "anthropic:claude-sonnet-4-6"})
        monkeypatch.setenv("P_LLM", "openrouter:moonshotai/kimi-k2.6")
        spec = resolve_model_spec(
            "/p/llm", env_var="P_LLM", default=DEFAULT, ssm_client=ssm
        )
        assert spec.provider == "openrouter"
        assert ssm.calls == 0  # env short-circuits SSM entirely

    def test_ssm_value_used_and_cached(self):
        ssm = _FakeSSM({"/p/llm": "openrouter:deepseek/deepseek-v4-flash:floor"})
        s1 = resolve_model_spec("/p/llm", default=DEFAULT, ssm_client=ssm)
        s2 = resolve_model_spec("/p/llm", default=DEFAULT, ssm_client=ssm)
        assert s1.model == "deepseek/deepseek-v4-flash:floor"
        assert s2 == s1
        assert ssm.calls == 1  # second hit served from TTL cache

    def test_flip_takes_effect_after_ttl(self):
        ssm = _FakeSSM({"/p/llm": "anthropic:claude-haiku-4-5"})
        s1 = resolve_model_spec(
            "/p/llm", default=DEFAULT, ssm_client=ssm, ttl_seconds=0
        )
        ssm.params["/p/llm"] = "openrouter:moonshotai/kimi-k2.6"
        s2 = resolve_model_spec(
            "/p/llm", default=DEFAULT, ssm_client=ssm, ttl_seconds=0
        )
        assert s1.provider == "anthropic"
        assert s2.provider == "openrouter"

    def test_malformed_ssm_raises_even_with_default(self):
        ssm = _FakeSSM({"/p/llm": "garbage-no-colon"})
        with pytest.raises(LLMConfigError):
            resolve_model_spec("/p/llm", default=DEFAULT, ssm_client=ssm)

    def test_unreadable_ssm_falls_back_to_default_with_warning(self, caplog):
        ssm = _FakeSSM({})  # parameter missing
        with caplog.at_level("WARNING"):
            spec = resolve_model_spec("/p/llm", default=DEFAULT, ssm_client=ssm)
        assert spec == DEFAULT
        assert any("unreadable" in r.message for r in caplog.records)

    def test_unreadable_ssm_no_default_raises(self):
        ssm = _FakeSSM({})
        with pytest.raises(LLMConfigError, match="no default"):
            resolve_model_spec("/p/llm", ssm_client=ssm)

    def test_malformed_env_raises(self, monkeypatch):
        monkeypatch.setenv("P_LLM", "nonsense")
        with pytest.raises(LLMConfigError):
            resolve_model_spec(
                "/p/llm", env_var="P_LLM", default=DEFAULT, ssm_client=_FakeSSM()
            )

    def test_max_tokens_override(self):
        ssm = _FakeSSM({"/p/llm": "anthropic:claude-haiku-4-5"})
        spec = resolve_model_spec(
            "/p/llm", default=DEFAULT, ssm_client=ssm, max_tokens=1500
        )
        assert spec.max_tokens == 1500


class TestInProcessLitellmProviderIsRefused:
    """`provider="litellm"` would select the in-process LiteLLM Router, which
    calls upstream providers directly from the consumer. A consumer naming it
    always means "the model group", so the name is refused with a pointer. An
    error at the first call instead would look like a provider outage to a
    consumer with a fallback.
    """

    def test_construction_raises(self):
        with pytest.raises(LLMConfigError) as exc:
            ModelSpec("litellm", "high")
        assert "resolve_group_spec" in str(exc.value), (
            "the error must name the supported alternative — an error that "
            "only says no leaves the caller to guess, and the guess is what "
            "produced this provider name in the first place"
        )

    def test_the_error_names_the_group_that_was_asked_for(self):
        with pytest.raises(LLMConfigError) as exc:
            ModelSpec("litellm", "ultra")
        assert "'ultra'" in str(exc.value)

    def test_parse_from_json_is_refused_too(self):
        """The production instance came from a JSON config value, not a
        literal — so the guard has to hold on the parse path."""
        with pytest.raises(LLMConfigError):
            parse_model_spec('{"provider": "litellm", "model": "high"}')

    def test_parse_from_colon_form_is_refused_too(self):
        with pytest.raises(LLMConfigError):
            parse_model_spec("litellm:high")

    def test_the_router_edge_provider_is_unaffected(self):
        """`litellm_proxy` is what `resolve_group_spec` emits for the edge —
        a custom OpenAI-compatible endpoint, and the whole point of the guard.
        Refusing it too would block the supported path."""
        spec = ModelSpec(
            "litellm_proxy", "high",
            base_url="https://router.example:8443",
            api_key_env="ROUTER_CONSUMER_TEST",
        )
        assert spec.provider == "litellm_proxy"
        assert spec.resolved_base_url() == "https://router.example:8443"

    def test_named_providers_are_unaffected(self):
        for provider in ("anthropic", "openai", "openrouter"):
            assert ModelSpec(provider, "some-model").provider == provider


class TestInProcessLitellmTransportIsRetired:
    """There is no in-process LiteLLM transport. These assert it cannot come
    back quietly: a registry entry or transport branch for it would restore
    consumer-side direct egress.
    """

    def test_litellm_is_not_in_the_provider_registry(self):
        from krepis.llm_config import PROVIDER_REGISTRY

        assert "litellm" not in PROVIDER_REGISTRY

    def test_only_two_transports_exist(self):
        from krepis.llm_config import PROVIDER_REGISTRY

        assert {d.transport for d in PROVIDER_REGISTRY.values()} == {
            "anthropic",
            "openai",
        }

    def test_the_llm_module_has_no_in_process_router(self):
        import krepis.llm as _llm

        assert not hasattr(_llm, "_get_router")
        assert not hasattr(_llm.LLMClient, "_structured_litellm")

    def test_the_alias_still_resolves_for_older_importers(self):
        """`TRANSPORT_LITELLM` was importable; keep the name resolving so a
        consumer pinned to an older krepis does not fail at IMPORT time, which
        would be a worse error than the one the guard gives it."""
        from krepis.llm_config import (
            REFUSED_IN_PROCESS_PROVIDER,
            TRANSPORT_LITELLM,
        )

        assert TRANSPORT_LITELLM == REFUSED_IN_PROCESS_PROVIDER == "litellm"
