"""Provider/model configuration for the :mod:`krepis.llm` adapter.

Which provider and model a product runs on is operator configuration, not
code. :func:`resolve_model_spec` resolves a :class:`ModelSpec` at call time
from, in order, an environment variable, an SSM parameter (cached for a short
TTL) or a code default. Changing the SSM parameter switches a running consumer
within one TTL.

The environment variable and the SSM parameter accept the same two formats:

1. ``"provider:model"``, split on the FIRST colon only, because OpenRouter
   slugs can contain colons
   (``"openrouter:deepseek/deepseek-v4-flash:floor"``).
2. A JSON object with ``provider``, ``model`` and any other field that
   :func:`parse_model_spec` allows::

       {"provider": "openrouter", "model": "moonshotai/kimi-k2.6",
        "max_tokens": 8192, "structured_outputs": true}

A value that is present but malformed raises :exc:`LLMConfigError`, so a typo
never silently keeps the old model. An unreadable SSM parameter falls back to
the default with a warning, or raises when there is no default.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, replace
from typing import Callable, Dict, Optional, Protocol, Union

logger = logging.getLogger(__name__)


class LLMConfigError(RuntimeError):
    """A model spec / provider configuration is malformed or unusable.

    Raised when a spec is resolved (bad value, unknown provider without a
    ``base_url``) and at call time when a request asks for a capability that
    the transport can't provide.
    """


# ── Provider registry ─────────────────────────────────────────────────────

TRANSPORT_ANTHROPIC = "anthropic"
TRANSPORT_OPENAI = "openai"

#: A provider name that :class:`ModelSpec` refuses to construct. Stored
#: configurations can still contain it, and they need an error that points to
#: the replacement rather than "unknown provider needs a base_url".
REFUSED_IN_PROCESS_PROVIDER = "litellm"

#: Alias of :data:`REFUSED_IN_PROCESS_PROVIDER`. It names no transport.
TRANSPORT_LITELLM = REFUSED_IN_PROCESS_PROVIDER

#: Provider name of the router edge, set by
#: :func:`krepis.router.resolve_group_spec`.
#:
#: Not ``"litellm"``, which :class:`ModelSpec` refuses. The name is absent from
#: :data:`PROVIDER_REGISTRY`, so the edge is treated as a custom
#: OpenAI-compatible endpoint. Defined here because both :mod:`krepis.router`
#: and :mod:`krepis.llm` import this module.
ROUTER_EDGE_PROVIDER = "litellm_proxy"


@dataclass(frozen=True)
class ProviderDefaults:
    """Transport + connection defaults for a named provider."""

    transport: str  # TRANSPORT_ANTHROPIC | TRANSPORT_OPENAI
    base_url: Optional[str]
    api_key_env: str
    #: Whether models of this provider need explicit ``cache_control``
    #: breakpoints when the spec declares nothing
    #: (``ModelSpec.supports_prompt_caching is None``). ``False`` is the safe
    #: default: a provider that rejects unknown fields fails on a marker, and
    #: one that caches transparently loses nothing without it.
    explicit_cache_breakpoints: bool = False


# Any other provider name needs an explicit ``base_url`` and ``api_key_env``,
# and uses the OpenAI-compatible transport.
PROVIDER_REGISTRY: Dict[str, ProviderDefaults] = {
    "anthropic": ProviderDefaults(
        transport=TRANSPORT_ANTHROPIC,
        base_url=None,
        api_key_env="ANTHROPIC_API_KEY",
        explicit_cache_breakpoints=True,
    ),
    "openai": ProviderDefaults(
        transport=TRANSPORT_OPENAI,
        base_url="https://api.openai.com/v1",
        api_key_env="OPENAI_API_KEY",
    ),
    "openrouter": ProviderDefaults(
        transport=TRANSPORT_OPENAI,
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
    ),
}


def provider_transport(provider: str) -> str:
    """Which SDK drives *provider*; an unknown one is a custom OpenAI-compatible endpoint."""
    defaults = PROVIDER_REGISTRY.get(provider)
    return TRANSPORT_OPENAI if defaults is None else defaults.transport


# ── Model spec ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ModelSpec:
    """One resolved (provider, model) target for the :class:`krepis.llm.LLMClient`.

    Attributes
    ----------
    provider
        Provider name: ``anthropic``, ``openai`` or ``openrouter``. Any
        other name is a custom OpenAI-compatible endpoint and REQUIRES
        ``base_url`` and ``api_key_env``.
    model
        Provider-native model identifier (``claude-haiku-4-5``,
        ``moonshotai/kimi-k2.6``, ``deepseek/deepseek-v4-flash:floor``).
    max_tokens
        Default output-token cap, which a call can override.
    base_url
        Endpoint override. ``None`` uses the provider's default.
    structured_outputs
        Whether the model supports strict ``response_format=json_schema`` on
        the OpenAI transport. When ``False``,
        :meth:`krepis.llm.LLMClient.structured` uses a JSON instruction in the
        prompt and tolerant extraction. Ignored on the Anthropic transport,
        which forces a tool choice.
    api_key_env
        Environment variable holding the API key. ``None`` uses the provider's
        default.
    reasoning
        OpenRouter's reasoning control, sent verbatim as
        ``extra_body["reasoning"]`` on the OpenAI transport (``{"effort":
        "low"}``, ``{"exclude": True}``, ``{"max_tokens": 500}``). ``None``
        sends nothing, so the model's own default applies. On the Anthropic
        transport any other value raises :exc:`LLMConfigError` at call time.

        Set it for a reasoning model with long prompts: without a limit the
        model can spend its whole output budget on reasoning and return an
        empty, fully billed answer with ``finish_reason="stop"``.
    supports_streaming
        Whether the route can serve ``stream=True``. A streamed call on a
        route that doesn't declare it raises
        :exc:`krepis.llm.StreamingUnsupportedError`; it never falls back to a
        non-streaming request, which could exceed the request deadline.

        A spec from :mod:`krepis.router` carries the registry's declaration, so
        an undeclared capability is ``False``. For a hand-built spec the default
        ``True`` is the caller's own claim about the endpoint.
    supports_automatic_prefix_caching
        Whether the provider caches repeated prompt prefixes by itself, without
        ``cache_control`` markers. Used for cache-aware logging only; it changes
        no request. Mutually exclusive with ``supports_prompt_caching``.
    supports_prompt_caching
        Whether the model needs explicit ``cache_control`` breakpoints from the
        client. ``None`` means undeclared and falls back to the provider's
        :attr:`ProviderDefaults.explicit_cache_breakpoints`.

        This is a property of the model, not of the transport: an Anthropic
        model behind an OpenAI-compatible route needs markers too, and without
        them it silently bills every input token at the uncached rate. A spec
        from :mod:`krepis.router` carries the declaration of the group's
        primary model.
    """

    provider: str
    model: str
    max_tokens: int = 4096
    base_url: Optional[str] = None
    structured_outputs: bool = True
    api_key_env: Optional[str] = None
    reasoning: Optional[dict] = None
    supports_automatic_prefix_caching: bool = False
    #: ``None`` (undeclared) defers to the provider's default; ``False``
    #: overrides it.
    supports_prompt_caching: Optional[bool] = None
    supports_streaming: bool = True
    # The registry entry this spec was resolved from, ``None`` for a hand-built
    # spec. Not the same as ``model``: several entries can share one upstream
    # model and differ only in their reasoning configuration, and the provider
    # reports the upstream name, so only this field tells them apart in a cost
    # record.
    registry_id: Optional[str] = None
    # The upstream model of the group's primary, when this spec addresses a
    # model group; otherwise ``None``. A request to a group carries the group
    # name, which makes LiteLLM apply the fallback chain. LiteLLM echoes that
    # name in the response's ``model`` when the primary served, and reports the
    # real model when a fallback did. This field is the name to bill and record
    # when the group name comes back.
    group_primary_model: Optional[str] = None
    # The thinking levels that the registry declares for the model (a dict or
    # "unknown"), and the level chosen at resolution. Both ``None`` for a
    # hand-built or group spec, on which nothing is sent.
    # :func:`krepis.thinking.select` is the only place that turns a level into
    # request fields.
    thinking_levels: Optional[Union[Dict[str, object], str]] = None
    thinking: Optional[str] = None
    # The upstream host for a multi-tenant egress proxy on loopback, sent as the
    # ``X-Upstream-Host`` header. :mod:`krepis.router` sets it for a direct
    # route; ``None`` sends no header.
    upstream_host: Optional[str] = None
    # LiteLLM's opaque model_info.id, if supplied by the resolved route.
    primary_deployment_id: Optional[str] = None
    router_group: Optional[str] = None

    def __post_init__(self) -> None:
        if self.upstream_host is not None and (
            not self.upstream_host
            or any(c.isspace() or c in "/:@" for c in self.upstream_host)
        ):
            raise LLMConfigError(
                "ModelSpec.upstream_host must be a bare host name, "
                f"got {self.upstream_host!r}"
            )
        # Refused by name: as an unknown provider it would only fail for a
        # missing ``base_url``, which points to the wrong fix. Raised here and
        # not at the first call, because a consumer with a fallback would hide
        # that error.
        if self.provider == REFUSED_IN_PROCESS_PROVIDER:
            raise LLMConfigError(
                "ModelSpec(provider='litellm') selects the IN-PROCESS LiteLLM "
                "Router, which calls upstream providers directly from this "
                "consumer — bypassing the egress proxy, the authenticated "
                "router edge, and per-consumer attribution.\n\n"
                "To address a model GROUP, resolve it instead:\n"
                "    from krepis.router import resolve_group_spec\n"
                "    spec, route = resolve_group_spec("
                f"{self.model!r}, exec_context=...)\n\n"
                "That returns a spec pointing at the router edge, with the "
                "model, endpoint and credential decided by the registry. To "
                "call one provider directly and deliberately, name that "
                "provider."
            )

    def _registry_defaults(self) -> Optional[ProviderDefaults]:
        return PROVIDER_REGISTRY.get(self.provider)

    @property
    def explicit_cache_breakpoints(self) -> bool:
        """Whether this spec's model wants client-placed ``cache_control``.

        The only fact that decides whether a request carries markers. A
        declared value wins; ``None`` uses the provider's default, and an
        unknown provider gives ``False``. Don't decide this from
        :attr:`transport`, which says nothing about the model.
        """
        if self.supports_prompt_caching is not None:
            return bool(self.supports_prompt_caching)
        defaults = self._registry_defaults()
        return bool(defaults is not None and defaults.explicit_cache_breakpoints)

    @property
    def transport(self) -> str:
        """``"anthropic"`` or ``"openai"`` — which SDK drives this spec."""
        return provider_transport(self.provider)

    def resolved_base_url(self) -> Optional[str]:
        if self.base_url is not None:
            return self.base_url
        defaults = self._registry_defaults()
        if defaults is not None:
            return defaults.base_url
        raise LLMConfigError(
            f"ModelSpec provider {self.provider!r} is not a built-in "
            f"({sorted(PROVIDER_REGISTRY)}) and no base_url was supplied. "
            f"Custom providers must set base_url explicitly."
        )

    def resolved_api_key_env(self) -> str:
        if self.api_key_env is not None:
            return self.api_key_env
        defaults = self._registry_defaults()
        if defaults is not None:
            return defaults.api_key_env
        raise LLMConfigError(
            f"ModelSpec provider {self.provider!r} is not a built-in "
            f"({sorted(PROVIDER_REGISTRY)}) and no api_key_env was supplied. "
            f"Custom providers must set api_key_env explicitly."
        )


#: What the error of a wrong-typed field names as the expected type.
_EXPECTED_STRING = "a string"
_EXPECTED_INTEGER = "an integer"
_EXPECTED_STRING_OR_NULL = "a string or null"
_EXPECTED_OBJECT_OR_NULL = "an object or null"
_EXPECTED_BOOLEAN = "true or false"
_EXPECTED_BOOLEAN_OR_NULL = "true, false or null"


def _is_string(value: object) -> bool:
    return isinstance(value, str)


def _is_integer(value: object) -> bool:
    # ``True`` is an ``int`` in Python, but it is not a token count.
    return isinstance(value, int) and not isinstance(value, bool)


def _is_boolean(value: object) -> bool:
    return isinstance(value, bool)


def _is_string_or_null(value: object) -> bool:
    return value is None or isinstance(value, str)


def _is_object_or_null(value: object) -> bool:
    return value is None or isinstance(value, dict)


def _is_boolean_or_null(value: object) -> bool:
    return value is None or isinstance(value, bool)


@dataclass(frozen=True)
class _JsonFieldCheck:
    """One JSON field's typed check: what it accepts, and what the error says."""

    accepts_null: bool
    #: Whether *value* has the field's type.
    accepts: Callable[[object], bool]
    #: The expected type, named in the error.
    expected: str


#: The only table: field name -> its check. :data:`_SPEC_JSON_FIELDS` and the
#: per-field errors are both read from it, so each name is written once.
_SPEC_JSON_CHECKS: Dict[str, _JsonFieldCheck] = {
    "provider": _JsonFieldCheck(False, _is_string, _EXPECTED_STRING),
    "model": _JsonFieldCheck(False, _is_string, _EXPECTED_STRING),
    "max_tokens": _JsonFieldCheck(False, _is_integer, _EXPECTED_INTEGER),
    "base_url": _JsonFieldCheck(True, _is_string_or_null, _EXPECTED_STRING_OR_NULL),
    "api_key_env": _JsonFieldCheck(
        True, _is_string_or_null, _EXPECTED_STRING_OR_NULL
    ),
    "reasoning": _JsonFieldCheck(True, _is_object_or_null, _EXPECTED_OBJECT_OR_NULL),
    "structured_outputs": _JsonFieldCheck(False, _is_boolean, _EXPECTED_BOOLEAN),
    "supports_automatic_prefix_caching": _JsonFieldCheck(
        False, _is_boolean, _EXPECTED_BOOLEAN
    ),
    "supports_streaming": _JsonFieldCheck(False, _is_boolean, _EXPECTED_BOOLEAN),
    "supports_prompt_caching": _JsonFieldCheck(
        True, _is_boolean_or_null, _EXPECTED_BOOLEAN_OR_NULL
    ),
}

#: The fields a JSON model spec may carry.
_SPEC_JSON_FIELDS = frozenset(_SPEC_JSON_CHECKS)


def _refuse_wrong_json_types(raw: Dict[str, object], where: str) -> None:
    """Raise :exc:`LLMConfigError` for the first field whose value has the wrong type.

    The error names the field, the expected type and the source; it never
    repeats the value, which may be a credential-shaped string.
    """
    for name, check in _SPEC_JSON_CHECKS.items():
        if name not in raw:
            continue
        value = raw[name]
        if check.accepts(value):
            continue
        forbidden = "" if check.accepts_null else " (it may not be null)"
        found = "null" if value is None else type(value).__name__
        raise LLMConfigError(
            f"model spec JSON field {name!r} must be {check.expected}"
            f"{forbidden}; got {found}{where}"
        )


def _field_string(fields: Dict[str, object], name: str) -> str:
    """Read a present string field, checked by :func:`_refuse_wrong_json_types`."""
    value = fields[name]
    if isinstance(value, str):
        return value
    raise AssertionError(f"checked field {name!r} is not a str")


def _field_optional_string(fields: Dict[str, object], name: str) -> Optional[str]:
    value = fields.get(name)
    if value is None or isinstance(value, str):
        return value
    raise AssertionError(f"checked field {name!r} is not a str or None")


def _field_int(fields: Dict[str, object], name: str, *, default: int) -> int:
    value = fields.get(name)
    if value is None:
        return default
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise AssertionError(f"checked field {name!r} is not an int")


def _field_optional_object(
    fields: Dict[str, object], name: str
) -> Optional[Dict[str, object]]:
    value = fields.get(name)
    if value is None:
        return None
    if isinstance(value, dict):
        return {**value}
    raise AssertionError(f"checked field {name!r} is not an object or None")


def _field_bool(fields: Dict[str, object], name: str, *, default: bool) -> bool:
    value = fields.get(name)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    raise AssertionError(f"checked field {name!r} is not a bool")


def _field_optional_bool(fields: Dict[str, object], name: str) -> Optional[bool]:
    value = fields.get(name)
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    raise AssertionError(f"checked field {name!r} is not a bool or None")


def _model_spec_from_json(fields: Dict[str, object]) -> ModelSpec:
    """Build the :class:`ModelSpec` of a JSON object whose types are already checked."""
    return ModelSpec(
        provider=_field_string(fields, "provider"),
        model=_field_string(fields, "model"),
        max_tokens=_field_int(fields, "max_tokens", default=4096),
        base_url=_field_optional_string(fields, "base_url"),
        api_key_env=_field_optional_string(fields, "api_key_env"),
        reasoning=_field_optional_object(fields, "reasoning"),
        structured_outputs=_field_bool(fields, "structured_outputs", default=True),
        supports_automatic_prefix_caching=_field_bool(
            fields, "supports_automatic_prefix_caching", default=False
        ),
        supports_streaming=_field_bool(fields, "supports_streaming", default=True),
        supports_prompt_caching=_field_optional_bool(fields, "supports_prompt_caching"),
    )


def parse_model_spec(value: str, *, source: str = "") -> ModelSpec:
    """Parse a wire-format model-spec value (compact string or JSON).

    Raises :exc:`LLMConfigError` on anything malformed.
    """
    where = f" (from {source})" if source else ""
    text = (value or "").strip()
    if not text:
        raise LLMConfigError(f"empty model spec value{where}")

    if text.startswith("{"):
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMConfigError(
                f"model spec JSON failed to parse{where}: {exc}"
            ) from exc
        if not isinstance(raw, dict):
            raise LLMConfigError(
                f"model spec JSON must be an object{where}; got "
                f"{type(raw).__name__}"
            )
        unknown = set(raw) - _SPEC_JSON_FIELDS
        if unknown:
            raise LLMConfigError(
                f"model spec JSON has unknown field(s) {sorted(unknown)}{where}; "
                f"allowed: {sorted(_SPEC_JSON_FIELDS)}"
            )
        if "provider" not in raw or "model" not in raw:
            raise LLMConfigError(
                f"model spec JSON must include 'provider' and 'model'{where}: "
                f"{text!r}"
            )
        json_fields: Dict[str, object] = {**raw}
        _refuse_wrong_json_types(json_fields, where)
        return _model_spec_from_json(json_fields)

    # Only the first colon separates: OpenRouter slugs have their own suffix
    # (':floor', ':online').
    if ":" not in text:
        raise LLMConfigError(
            f"model spec {text!r}{where} is neither JSON nor 'provider:model'"
        )
    provider, model = text.split(":", 1)
    provider, model = provider.strip(), model.strip()
    if not provider or not model:
        raise LLMConfigError(
            f"model spec {text!r}{where} must be 'provider:model' with both "
            f"parts non-empty"
        )
    return ModelSpec(provider=provider, model=model)


# ── Runtime resolution (env → SSM → default) ─────────────────────────────

# param name -> (monotonic expiry, ModelSpec)
_SPEC_CACHE: Dict[str, tuple[float, ModelSpec]] = {}
_SPEC_CACHE_LOCK = threading.Lock()


def clear_spec_cache() -> None:
    """Drop every cached spec (for tests)."""
    with _SPEC_CACHE_LOCK:
        _SPEC_CACHE.clear()


class _SSMClient(Protocol):
    """The one SSM call this module makes; a boto3 ``ssm`` client satisfies it."""

    def get_parameter(self, *, Name: str, WithDecryption: bool) -> Dict[str, object]: ...  # noqa: N803 — boto3 shape


def _read_ssm_parameter(name: str, ssm_client: Optional[_SSMClient]) -> str:
    client = ssm_client
    if client is None:
        import boto3

        from krepis.aws_region import resolve_region

        # boto3 ships no type information, so the client it returns is
        # ``Unknown``; the ``_SSMClient`` annotation is what holds it to the one
        # member this module uses, and it is checked against that protocol.
        boto_client: _SSMClient = boto3.client(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportAssignmentType]
            "ssm", region_name=resolve_region()
        )
        client = boto_client
    resp: Dict[str, object] = client.get_parameter(Name=name, WithDecryption=True)
    # The stubbed boto3 leaves this member ``Unknown``; the narrowing below is
    # what proves the shape.
    parameter = resp["Parameter"]
    if isinstance(parameter, dict):
        parameter_fields: Dict[str, object] = {**parameter}
        value = parameter_fields.get("Value")
        if isinstance(value, str):
            return value
    raise LLMConfigError(f"SSM parameter {name!r} carries no string 'Value'")


def resolve_model_spec(
    ssm_param: str,
    *,
    env_var: Optional[str] = None,
    default: Optional[ModelSpec] = None,
    ttl_seconds: int = 60,
    ssm_client: Optional[_SSMClient] = None,
    max_tokens: Optional[int] = None,
) -> ModelSpec:
    """Resolve the active :class:`ModelSpec` for a product or tier.

    The first hit wins:

    1. ``env_var``, read on every call and never cached.
    2. ``ssm_param``, cached for ``ttl_seconds``.
    3. ``default``. It is cached for the TTL too, so an unreadable parameter
       doesn't cost a failing request on every call.

    ``max_tokens``, when given, replaces the resolved spec's value.

    Raises :exc:`LLMConfigError` when a value is present but malformed, and
    when the parameter can't be read and there is no ``default``.
    """
    spec: Optional[ModelSpec] = None

    if env_var:
        env_value = os.environ.get(env_var)
        if env_value:
            spec = parse_model_spec(env_value, source=f"env {env_var}")

    if spec is None:
        now = time.monotonic()
        with _SPEC_CACHE_LOCK:
            cached = _SPEC_CACHE.get(ssm_param)
            if cached is not None and cached[0] > now:
                spec = cached[1]
        if spec is None:
            try:
                value = _read_ssm_parameter(ssm_param, ssm_client)
            except Exception as exc:  # noqa: BLE001 — categorized below
                if default is None:
                    raise LLMConfigError(
                        f"SSM parameter {ssm_param!r} could not be read and "
                        f"no default ModelSpec was provided: {exc}"
                    ) from exc
                logger.warning(
                    "resolve_model_spec: SSM parameter %r unreadable (%s); "
                    "falling back to code default %s:%s",
                    ssm_param,
                    exc,
                    default.provider,
                    default.model,
                )
                spec = default
            else:
                # Present-but-malformed raises through (no default rescue).
                spec = parse_model_spec(value, source=f"ssm {ssm_param}")
            with _SPEC_CACHE_LOCK:
                _SPEC_CACHE[ssm_param] = (now + ttl_seconds, spec)

    if max_tokens is not None:
        spec = replace(spec, max_tokens=max_tokens)
    return spec
