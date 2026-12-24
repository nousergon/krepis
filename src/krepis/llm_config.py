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
from typing import Dict, Optional, Protocol, TypedDict, Union, cast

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
PROVIDER_REGISTRY: dict[str, ProviderDefaults] = {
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
    reasoning: Optional[dict[str, object]] = None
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


class _RequiredSpecJson(TypedDict):
    provider: str
    model: str


class _SpecJson(_RequiredSpecJson, total=False):
    max_tokens: int
    base_url: Optional[str]
    structured_outputs: bool
    api_key_env: Optional[str]
    reasoning: Optional[dict[str, object]]
    supports_automatic_prefix_caching: bool
    supports_prompt_caching: Optional[bool]
    supports_streaming: bool


# JSON decoding produces exactly these builtin types. Exact matching also
# prevents bool (an int subclass) from being accepted as max_tokens.
_SPEC_JSON_CHECKS: dict[str, tuple[tuple[type, ...], str]] = {
    "provider": ((str,), "string"),
    "model": ((str,), "string"),
    "max_tokens": ((int,), "integer"),
    "base_url": ((str, type(None)), "string or null"),
    "structured_outputs": ((bool,), "boolean (true or false)"),
    "api_key_env": ((str, type(None)), "string or null"),
    "reasoning": ((dict, type(None)), "object or null"),
    "supports_automatic_prefix_caching": ((bool,), "boolean (true or false)"),
    "supports_prompt_caching": ((bool, type(None)), "boolean or null"),
    "supports_streaming": ((bool,), "boolean (true or false)"),
}
_SPEC_JSON_FIELDS = set(_SPEC_JSON_CHECKS)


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
            decoded: object = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMConfigError(
                f"model spec JSON failed to parse{where}: {exc}"
            ) from exc
        if not isinstance(decoded, dict):
            raise LLMConfigError(
                f"model spec JSON must be an object{where}; got "
                f"{type(decoded).__name__}"
            )
        # json.loads guarantees string keys for every decoded object.
        raw = cast("dict[str, object]", decoded)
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
        for field, field_value in raw.items():
            allowed_types, expected = _SPEC_JSON_CHECKS[field]
            if type(field_value) not in allowed_types:
                raise LLMConfigError(
                    f"model spec JSON field {field!r} must be {expected}{where}; "
                    f"got {type(field_value).__name__}"
                )
        # Required keys, allowed keys and each value's type were checked above;
        # JSON object keys (including reasoning's) are strings. Omitted values
        # retain ModelSpec's defaults, with no coercion of supplied values.
        return ModelSpec(**cast(_SpecJson, raw))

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
_SPEC_CACHE: dict[str, tuple[float, ModelSpec]] = {}
_SPEC_CACHE_LOCK = threading.Lock()


def clear_spec_cache() -> None:
    """Drop every cached spec (for tests)."""
    with _SPEC_CACHE_LOCK:
        _SPEC_CACHE.clear()


class _SSMClient(Protocol):
    def get_parameter(
        self, *, Name: str, WithDecryption: bool
    ) -> dict[str, dict[str, str]]: ...


def _read_ssm_parameter(name: str, ssm_client: Optional[_SSMClient]) -> str:
    client = ssm_client
    if client is None:
        import boto3

        from krepis.aws_region import resolve_region

        client = boto3.client("ssm", region_name=resolve_region())
    resp = client.get_parameter(Name=name, WithDecryption=True)
    return resp["Parameter"]["Value"]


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
