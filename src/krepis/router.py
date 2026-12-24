"""Model-group Router — single source of truth for LLM model routing.

Reads :file:`LLM_MODEL_REGISTRY.yaml` and builds a :class:`litellm.Router`
with fallback chains. Exposes a CLI for shell scripts and GHA workflows
to resolve model groups to the first healthy model.

Usage::

    # CLI — resolve a group to the best available model (bash/GHA)
    python3 -m krepis.router resolve low
    # → deepseek-v4-flash

    python3 -m krepis.router resolve ultra
    # → moonshotai/kimi-k3

    # resolve-shell-env — print KEY=value lines for `eval` in a shell caller.
    # Replaces a bash-side `resolve --json` + contract-checking `python3 -c`
    # heredoc (alpha-engine-config-I7373/G16) with one krepis-side derivation.
    eval "$(python3 -m krepis.router resolve-shell-env med)"
    # → RESOLVED_MODEL, ROUTE, PROVIDER, ANTHROPIC_BASE_URL, DEPLOYMENT_ID,
    #   AUTH_TYPE set in the calling shell

    # List all groups
    python3 -m krepis.router groups

    # Python API
    from krepis.router import get_router, resolve_group
    router = get_router()
    model = resolve_group("high")  # → "deepseek-v4-pro"

Registry lookup
    By default reads ``$LLM_MODEL_REGISTRY_PATH`` (env var).  If unset,
    walks up from *cwd* looking for
    ``private-docs/LLM_MODEL_REGISTRY.yaml`` (alpha-engine-config path).
    Failing that it FAILS CLOSED — there is exactly one source of truth
    (model-router-policy R1), so a built-in model list would be a
    per-consumer copy of the registry and is deliberately absent. This
    paragraph documented a ``_builtin_model_list`` fallback for some time
    after the function was removed; a docstring promising a hardcoded model
    list is an R1 violation to everyone who reads it.

Derivation
    This module does not parse the registry. :mod:`krepis.model_registry` is
    the single derivation (model-router-policy R6/R6a) and is shared with the
    proxy-config generator in ``alpha-engine-config``; what lives here is the
    in-process naming topology only.
"""

from __future__ import annotations

import http.client as _http_client
import itertools
import json
import logging
import os
import re
import sys
import urllib.parse
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, cast, get_args

if TYPE_CHECKING:
    from .cursor_runner import AgentResult

from krepis import thinking as _th
from krepis.model_registry import ExecContext

if TYPE_CHECKING:
    from krepis.llm_config import ModelSpec
    from krepis.model_registry import RegistryMapping

logger = logging.getLogger(__name__)

_MAX_WALK_DEPTH = 8

# ── Resolution contract version ──────────────────────────────────────────
# The dict returned by resolve_group_structured() / `resolve <group> --json`
# is a CROSS-REPO CONTRACT with consumers in alpha-engine-config (groom
# driver, groom_run.sh, disposition audit, reviewed-merge sweep) and
# claude-code-config (the clauder wrapper).  It is versioned, schema'd
# (resolve_schema.json), and evolved ADDITIVELY.
#
# Field renames are the recurring failure mode here: `resolve-group` -> `resolve`
# broke the wrapper (2026-07-24), and `anthropic_base_url` -> `api_base_url`
# broke all four alpha-engine-config consumers (alpha-engine-config-I4453) --
# two of which degraded to an EMPTY base URL and targeted api.anthropic.com.
#
# Rule (model-router-policy R19): emit BOTH names for one release, migrate
# consumers, then remove.  Never a same-commit rename.
RESOLVE_SCHEMA_VERSION = 2

#: Infix separating a group name from its capability qualifier on the wire.
#:
#: A consumer that declares ``requires=(...)`` addresses
#: ``{group}-cap-{sorted capabilities}`` — a name derived from WHAT IT ASKED
#: FOR, never from which member the derivation happened to pick.
#:
#: It used to address ``{group}-{capable[0]}``, and that name means several
#: things at once: the group's default primary, its streaming primary, its
#: tool_choice primary. Each meaning carries a different fallback chain under
#: one key, and whichever the generator wrote last won. Measured live
#: 2026-09-09 (alpha-engine-config-I10399): the Director's plan call put
#: ``ultra-glm-5.2-direct`` on the wire and took Zhipu's 429 with
#: ``Available Model Group Fallbacks=[]`` while ``ultra``'s declared chain —
#: one key away, in the same config — answered the identical prompt.
#:
#: `alpha-engine-config/scripts/generate_litellm_proxy_config.py` emits these
#: names; this module addresses them. The two derivations are deliberately
#: separate implementations, held together by a contract test on both sides
#: rather than by an import (importing would put a krepis version floor on a
#: script the launchd shim runs at every router start).
CAPABILITY_NAME_INFIX = "cap"


def capability_group_name(group: str, capabilities: Iterable[str]) -> str:
    """The wire name for *group* narrowed to *capabilities*.

    ``capability_group_name("ultra", ("streaming",)) -> "ultra-cap-streaming"``

    Capabilities are sorted, so the name depends on the SET a consumer
    declared and not on the order it listed them in.
    """
    return f"{group}-{CAPABILITY_NAME_INFIX}-" + "-".join(sorted(capabilities))


def _capability_subsets() -> list:
    """Every non-empty subset of :data:`ROUTABLE_CAPABILITIES`, each sorted.

    A consumer may declare more than one capability at once, so a name it can
    address has to exist for the combination too. Three routable capabilities
    means seven names per group — bounded, deterministic, and derived from the
    same list both this module and the proxy-config generator read.
    """
    from . import model_registry as _mr

    caps = tuple(sorted(_mr.ROUTABLE_CAPABILITIES))
    out = []
    for r in range(1, len(caps) + 1):
        out.extend(itertools.combinations(caps, r))
    return out


def group_wire_model(group: str, requires: tuple[str, ...] = ()) -> str:
    """The model name a consumer must put on the wire for *group*.

    The bare group when nothing is required; the capability-scoped group name
    when something is. Both are names LiteLLM applies a fallback chain to — a
    concrete deployment name is not, which is the whole of I10399.
    """
    return group if not requires else capability_group_name(group, requires)


# Fields kept only to avoid breaking not-yet-migrated consumers.  Each entry
# is (deprecated_name, current_name, remove_after_version).
_DEPRECATED_RESOLVE_ALIASES = (
    ("anthropic_base_url", "api_base_url", 3),
    # supports_automatic_prefix_caching was the per-provider path's name for
    # the same field the LiteLLM path already emits as automatic_prefix_caching.
    # The wrapper reads the shorter name, so on the per-provider path it
    # silently defaulted to False (krepis-I100). Both names are now emitted in
    # both paths; remove the alias once every consumer reads the canonical name.
    ("supports_automatic_prefix_caching", "automatic_prefix_caching", 4),
)


def _with_compat_aliases(info: dict) -> dict:
    """Add deprecated field aliases to a resolve-contract dict.

    Keeps consumers that have not yet migrated working through one release,
    per the additive-then-remove rule.  Drop an alias by removing its row
    from :data:`_DEPRECATED_RESOLVE_ALIASES` once every consumer is migrated
    and its contract test asserts the new name.
    """
    for old, new, _remove_after in _DEPRECATED_RESOLVE_ALIASES:
        if new in info and old not in info:
            info[old] = info[new]
    return info

_egress_placeholder = "unused-placeholder-see-key-isolation-config3007"

# LiteLLM proxy — the central model router on the dashboard box.  When healthy,
# this is the PREFERRED endpoint for the Claude CLI because it:
#   1. Translates between wire formats (CLI format ↔ provider-native format),
#      making every provider CLI-compatible regardless of its native API format.
#   2. Handles fallback chains with cooldown via litellm.Router.
#   3. Passes through prompt-caching hints and translates them to
#      provider-specific caching mechanisms where applicable.
#   4. Routes all traffic through egress proxies for DLP scanning.
LITELLM_PROXY_URL = "http://127.0.0.1:8980"

#: Env var overriding :data:`LITELLM_PROXY_URL`. A constant rather than a third
#: string literal: the name is read in the override map, in
#: :func:`_resolve_litellm_proxy_url`, and named in the error a consumer sees
#: when it has NOT set it — three copies of one name is how the remediation
#: instruction starts naming a variable the code no longer reads.
LITELLM_PROXY_URL_ENV = "KREPIS_LITELLM_PROXY_URL"

# Env-var overrides for every CLI-compatible endpoint (config#4923).
# Each resolves at resolution time from (env var → default constant), so a
# box-level bootstrap can export the override alongside its --port without
# krepis needing a config file or code change.
_ENV_OVERRIDE_MAP: dict[tuple[str, str | None], str] = {
    ("egress_proxy", "deepseek"): "KREPIS_DEEPSEEK_EGRESS_URL",
    ("openrouter", None):         "KREPIS_OPENROUTER_API_URL",
    ("litellm_proxy", None):      LITELLM_PROXY_URL_ENV,
}

# ── Execution context (model-router-policy R28/R29) ──────────────────────
# A DIRECT PROVIDER endpoint is not a global fact.  `http://127.0.0.1:8990` is
# true on the laptop and on the dashboard box and meaningless inside a Lambda
# container.  `reachable_from` scopes those, and only those.
#
# It does NOT scope the litellm_proxy route.  model-router-policy §3.4a R27a is
# categorical: the router is addressed by (url, credential) and reaching it may
# not depend on host, VPC, subnet, security group or private IP.  So the proxy
# path below is gated on its HEALTH PROBE and never on context — its
# unavailability is an outage, never a reachability fact about the caller.
#
# The names say WHERE CODE RUNS, never how it is attached.  An earlier draft of
# this constant read `lambda_vpc`, and a context name asserting a network
# attachment is an invitation to the R27a violation that cost a 2h20m
# fleet-wide SSM outage on 2026-08-03 (nous-ergon-ops-I417): the endpoint
# created to give one VPC-attached Lambda a private path to SSM carried a
# VPC-wide private-DNS override behind a security group that blocked the VPC.
#
# R29: the context is a DECLARED input, never inferred from hostname, the
# metadata service, or the presence of an env var.  Inference is what makes a
# mis-resolution look like a health failure.
EXEC_CONTEXT_LAPTOP = "laptop"
EXEC_CONTEXT_EC2 = "ec2"
EXEC_CONTEXT_LAMBDA = "lambda"
# A GitHub-hosted Actions runner (alpha-engine-config-I7853).  The first
# context here that is not one of our own hosts, and the reason it needed
# naming: crucible-research's `Judge Perturbation Smoke` reused the production
# judge's `lambda` declaration because there was no truer word available, and a
# consumer that has to lie about where it runs is a vocabulary gap, never a
# consumer defect (R29's corollary: give the registry the vocabulary and the
# resolver the input, rather than letting the caller act on what it knows).
#
# ZERO direct-provider entries are reachable from here, and that is the
# designed shape rather than an omission: a CI runner has no egress proxy, so a
# provider endpoint it could reach would be an UNCOMPELLED egress path with
# nothing observing it (llm-egress-proxy-policy §2a, CI row — custodial: it
# holds one credential, for the router, and no provider key).  The router edge
# is the single path there, which R28 already guarantees is enough, since the
# litellm_proxy route carries no `reachable_from` and is offered in every
# context.  Its unavailability from CI is an OUTAGE, not a degraded mode.
EXEC_CONTEXT_CI = "ci"
EXEC_CONTEXTS: tuple[str, ...] = get_args(ExecContext)
DEFAULT_EXEC_CONTEXT = EXEC_CONTEXT_LAPTOP

# ── Wire formats ─────────────────────────────────────────────────────────
# An endpoint speaks one wire format.  The Claude CLI speaks the Anthropic
# Messages format; programmatic callers built on the openai transport speak
# the OpenAI format.  The same provider is frequently reachable at BOTH, on
# different ports (DeepSeek: 8971 Anthropic-wire, 8990 OpenAI-wire), which is
# the fact the old (route, provider) -> URL table was encoding without saying
# so — and the reason a caller could be handed an endpoint in the wrong format.
WIRE_ANTHROPIC = "anthropic"
WIRE_OPENAI = "openai"
WIRE_FORMATS = (WIRE_ANTHROPIC, WIRE_OPENAI)
DEFAULT_WIRE = WIRE_ANTHROPIC

# The `(route, provider) -> URL` table this module used to carry
# (`_CLI_COMPATIBLE_ENDPOINTS`, later the `_LEGACY_CLI_ENDPOINTS` migration
# shim) is GONE (alpha-engine-config-I6186).  model-router-policy R7 forbids
# hardcoded hosts or ports in library code, and R29 names the failure it
# caused: a resolver that dropped an entry because its own table lacked a row
# for that provider had invented a routing fact at layer 3.  Its removal
# condition held: every route-bearing `LLM_MODEL_REGISTRY.yaml` row declares
# `endpoints`, and the registry validator fails a row that does not.  An entry
# that declares no endpoint for the caller's wire is now skipped with a
# reason naming the entry — a registry fact, never a dict lookup.


def _resolve_litellm_proxy_url() -> str:
    """LiteLLM proxy URL, from ``KREPIS_LITELLM_PROXY_URL`` env var or the
    module-level :data:`LITELLM_PROXY_URL` constant.

    This is the URL the LiteLLM health probe targets and the ``api_base_url``
    returned on the LiteLLM route — keeping the two in sync with one source
    of truth (config#4923)."""
    return os.environ.get(LITELLM_PROXY_URL_ENV, LITELLM_PROXY_URL)


def _resolve_exec_context(exec_context: str | None = None) -> str:
    """Return the caller's declared execution context (R29).

    Resolution order: explicit argument → ``KREPIS_EXEC_CONTEXT`` env var →
    :data:`DEFAULT_EXEC_CONTEXT`.

    The value is DECLARED, never inferred.  krepis does not read the EC2
    metadata service, the Lambda runtime env vars, or the hostname to guess
    where it is running: a wrong guess produces a resolution that looks like a
    health failure, which is the exact confusion R29 exists to prevent.

    Raises :exc:`ValueError` on an unrecognised context rather than falling
    back to the default — an unknown context means the caller believes it is
    somewhere krepis has no reachability facts about, and resolving anyway
    would hand it an endpoint chosen on a vocabulary mismatch.

    STAGED (alpha-engine-config-I7409 deliverable 1/3): an UNDECLARED context
    (neither argument nor env var set) still resolves to
    :data:`DEFAULT_EXEC_CONTEXT` for now, but logs a loud warning naming the
    call — R29 says this may never be inferred, and a silent default to
    ``laptop`` (the most-connected environment) is how a Lambda or spot box
    with no local egress proxy fails with an opaque "no model reachable"
    instead of an honest "you never said where you are". The warning makes
    the fleet sweep for every remaining undeclared call site observable from
    logs (deliverable 2) instead of asserted from reading code; once a full
    week of scheduled runs shows zero occurrences, this flips to raising.
    """
    _declared = exec_context or os.environ.get("KREPIS_EXEC_CONTEXT")
    if not _declared:
        logger.warning(
            "krepis.router: exec_context UNDECLARED (no argument, no "
            "KREPIS_EXEC_CONTEXT env var) — defaulting to %r (R29 violation, "
            "staged per alpha-engine-config-I7409). Set KREPIS_EXEC_CONTEXT "
            "explicitly at this call site's launcher/deploy config to one of "
            "%s.", DEFAULT_EXEC_CONTEXT, list(EXEC_CONTEXTS),
        )
    ctx = (_declared or DEFAULT_EXEC_CONTEXT).strip()
    if ctx not in EXEC_CONTEXTS:
        raise ValueError(
            f"Unknown execution context {ctx!r}. Declared contexts are "
            f"{list(EXEC_CONTEXTS)} — they name where code runs, never how it "
            "is attached (model-router-policy R28). Set KREPIS_EXEC_CONTEXT to "
            "one of them, or add the new context to this constant AND to the "
            "registry's reachable_from vocabulary. A context name encoding a "
            "network posture (e.g. 'lambda_vpc') is a defect: reaching the "
            "router may not depend on network position (§3.4a R27a)."
        )
    return ctx


def _entry_reachable_from(entry: RegistryMapping, exec_context: str) -> bool:
    """Thin alias for :func:`krepis.model_registry.entry_reachable_from`.

    The predicate itself — including the R28 rule that an entry declaring no
    ``reachable_from`` is reachable from nowhere — moved to
    :mod:`krepis.model_registry` in ``alpha-engine-config-I10349`` so it has
    one public name (``model_registry.entry_reachable_from``) alongside its
    sibling ``entry_declares_capability``, rather than living only as a
    private router symbol a second package would otherwise have to import
    directly or re-derive. This alias exists so no existing caller of this
    private name in this module needs to change.
    """
    from . import model_registry as _mr

    return _mr.entry_reachable_from(entry, exec_context)


def _entry_endpoint(entry: dict, wire: str) -> str:
    """Return *entry*'s declared base URL for the *wire* format.

    The registry owns endpoints (model-router-policy §2 layer 1), so this
    reads them rather than deciding them:

    1. Per-route env-var override (``_ENV_OVERRIDE_MAP``) — a box-level
       bootstrap exporting its own port, which is a deployment fact rather
       than a routing one.
    2. ``entry["endpoints"][wire]`` — the declared endpoint for this format.
    3. ``entry["api_base"]`` when *wire* is the OpenAI format — the pre-
       ``endpoints`` spelling of the same fact.

    Raises :exc:`ValueError` if the entry declares no endpoint for *wire*.
    The caller records that in ``skipped_entries`` and moves on, so "this
    provider does not speak your wire format" is a stated registry fact
    rather than a silent absence from a dict.
    """
    route = entry.get("route", "")
    provider = entry.get("provider", "")

    # 1. Env override — deployment fact, wins over the declared default.
    for key in ((route, provider), (route, None)):
        env_var = _ENV_OVERRIDE_MAP.get(key)
        if env_var:
            override = os.environ.get(env_var)
            if override:
                return override

    # 2. Declared per-wire endpoint.
    endpoints = entry.get("endpoints")
    if isinstance(endpoints, dict):
        if wire in endpoints:
            return endpoints[wire] or ""
        raise ValueError(
            f"registry entry {entry.get('id', '<unknown>')!r} declares no "
            f"{wire!r}-wire endpoint (declared: {sorted(endpoints)})"
        )

    # 3. Pre-`endpoints` spelling: bare `api_base` is the OpenAI-wire endpoint.
    if wire == WIRE_OPENAI and entry.get("api_base"):
        return entry["api_base"]

    raise ValueError(
        f"registry entry {entry.get('id', '<unknown>')!r} "
        f"(route={route!r}, provider={provider!r}) declares no endpoint for "
        f"the {wire!r} wire format — declare endpoints.{wire} on the row "
        "(model-router-policy R7; alpha-engine-config-I6186)"
    )


def _probe_egress_proxy(url: str, timeout: int = 3) -> bool:
    """Probe an egress proxy's health endpoint.

    Returns ``True`` if the proxy responds with ``200`` at ``/__proxy_health__``.
    Used by :func:`_resolve_group_json` to fail at resolve time rather than
    returning a dead endpoint (config#4923).

    Pure / no side-effects beyond the network call.  Tested by mocking
    ``http.client``.
    """
    if not url:
        return False  # empty URL (direct route) is not an egress proxy
    try:
        from urllib.parse import urlparse

        parsed = urlparse(url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8971

        import http.client as _http

        conn = _http.HTTPConnection(host, port, timeout=timeout)
        conn.request("GET", "/__proxy_health__")
        resp = conn.getresponse()
        resp.read()
        conn.close()
        return resp.status == 200
    except Exception:
        return False


# ── Router-edge credential resolution ────────────────────────────────────
# Same resolution order as the LiteLLM proxy shim and the clauder script,
# except that the NAME is this consumer's own — `router_credential_secret_name()`
# — rather than the literal `LITELLM_MASTER_KEY`:
#   1. <name> env var
#   2. secrets.env file (<name>=...)
#   3. AWS SSM, parameter derived from <name> (see _litellm_master_key_from_ssm)
# Returns the key string, or None if unresolvable.
LITELLM_MASTER_KEY_SSM_PARAM = "/symposion/LITELLM_MASTER_KEY"

# Health-probe timeout, seconds. Was 2, which suited a loopback proxy and
# nothing else: a TLS handshake to an internet-facing edge from a cold Lambda
# does not reliably complete in 2s, and the failure mode is silent — the route
# is reported unreachable and resolution falls through to a direct provider.
# Deliberately still short; this gates a routing decision, not a request.
LITELLM_PROBE_TIMEOUT_S = float(os.environ.get("KREPIS_LITELLM_PROBE_TIMEOUT_S", "5"))

def resolve_router_credential(name: Optional[str] = None) -> Optional[str]:
    """Resolve a router-edge credential VALUE, by credential *name*.

    Three legs, in order: process environment → ``secrets.env`` → AWS SSM
    (``krepis.secrets.SSM_PREFIX + name``, see
    :func:`_litellm_master_key_from_ssm`). Returns the credential, or ``None``
    when no leg answers.

    *name* defaults to :func:`router_credential_secret_name` — the same name
    :func:`resolve_group_spec` puts in ``ModelSpec.api_key_env`` — so one
    ``$KREPIS_ROUTER_CREDENTIAL_SECRET`` declaration serves both route
    admission and the call itself. Callers holding an already-resolved
    ``ModelSpec`` should pass ``spec.resolved_api_key_env()`` rather than
    re-deriving it, so a spec built with an explicit ``api_key_env`` resolves
    the credential it actually names.

    **Public because both halves of the contract need it** (I6373 / I6414).
    Route admission calls it to decide whether the edge is offered;
    :meth:`krepis.llm.LLMClient._resolve_api_key` calls it to authenticate the
    request. While it was private, the call half could not reach it and read
    ``os.environ`` alone: a consumer whose credential lived only in SSM — the
    shape :func:`resolve_group_spec` is designed around, because an SSM-only
    credential never enters an environment, a log, or an SSM command string —
    passed admission and then died at the call with ``no API key for provider
    'litellm_proxy'``. Measured 2026-08-04 on the Think Tank spot box
    (``manifest_1d6e7a653137``, aborted after 5s with 0 theses written) and on
    ``alpha-engine-research-runner``, both configured exactly as I6373 intends.
    I6414 fixed the admission half only; the two halves still disagreed, one
    layer further in.
    """
    import os as _os

    _name = name or router_credential_secret_name()

    # 1. Env var, under this consumer's name.
    _key = _os.environ.get(_name, "").strip()
    if _key:
        return _key

    # 2. secrets.env (same path conventions as the shim)
    _prefix = f"{_name}="
    _secrets_paths = [
        _os.path.expanduser("~/Development/.llm-routing/secrets.env"),
        _os.path.expanduser("~/.llm-routing/secrets.env"),
    ]
    for _sp in _secrets_paths:
        try:
            with open(_sp) as _sf:
                for _line in _sf:
                    _line = _line.strip()
                    if _line.startswith(_prefix):
                        _val = _line.split("=", 1)[1].strip().strip('"').strip("'")
                        if _val:
                            return _val
                        break
        except (OSError, IOError):
            continue

    # 3. AWS SSM
    return _litellm_master_key_from_ssm(_name)


def _resolve_litellm_master_key() -> Optional[str]:
    """Back-compat alias for :func:`resolve_router_credential` with no name.

    Retained rather than renamed at every call site: this is the in-module
    admission path, and keeping the private name means the I6414 change and
    this one stay separable in ``git blame``.
    """
    return resolve_router_credential()


def _litellm_master_key_from_ssm(name: str = "LITELLM_MASTER_KEY") -> Optional[str]:
    """Last-resort lookup of the router-edge credential from SSM, via boto3.

    ``name`` is the consumer's credential name (alpha-engine-config-I6414).
    Which SSM parameter that maps to, in precedence order:

    1. ``$KREPIS_LITELLM_MASTER_KEY_SSM_PARAM`` when set — an explicit operator
       override always wins, and callers already setting it keep working.
    2. The historical ``/symposion/LITELLM_MASTER_KEY`` when ``name`` is the
       default, so the shared-key path is byte-identical to before.
    3. Otherwise ``krepis.secrets.SSM_PREFIX + name`` — the same convention
       every other secret in the fleet resolves under, rather than a second
       naming scheme invented here. The prefix is imported rather than written
       out so there is one definition of it.

    Deliberately NOT ``krepis.secrets.get_secret(name)``, despite that being the
    obvious reuse: it resolves SSM **before** ``os.environ`` and caches
    per-process, both of which are wrong for this leg. Leg 1 of the caller has
    already checked the environment and found nothing, so an env-consulting
    resolver here would re-answer a question that was just answered; and the
    cache would make a credential rotation invisible until the process restarts,
    on the one code path whose failure takes a consumer entirely off the router.

    Split out of ``_resolve_litellm_master_key`` so tests can neutralise the one
    leg that reaches outside the process. Until 2026-07-30 this ran inline and
    the laptop had no working AWS credentials, so six tests in test_router.py
    passed only because the call always failed — they were asserting the state
    of the machine, not the behaviour of the code. Giving the laptop a machine
    identity that actually works turned all six red at once.

    This used to shell out to the ``aws`` CLI with ``--profile
    ne-laptop-daemon``, and it could only ever have worked on the laptop.
    Verified 2026-08-03 against the Director Lambda, where it fails three
    times over: ``public.ecr.aws/lambda/python:3.12`` ships no ``aws`` binary,
    so the ``subprocess.run`` raises ``FileNotFoundError``; there is no
    ``ne-laptop-daemon`` profile in a Lambda; and ``alpha-engine-evaluator-role``
    grants SSM only on ``/alpha-engine/*``, not ``/symposion/*``.

    All three failures were swallowed by a bare ``except Exception: pass``, so
    the only symptom was the LiteLLM path being skipped with a generic
    "not resolvable" — indistinguishable from the proxy being down. That would
    have surfaced as a mysterious routing failure the first time the Director
    could actually reach the router (alpha-engine-config-I6194), not before.

    Three changes:

    * **boto3, not a subprocess.** The credential chain is then whatever the
      execution context provides — an instance profile, a task role, a Lambda
      role, or the laptop's own — which is what "portable" means here. No
      profile name in library code.
    * **The parameter name is overridable** via
      ``KREPIS_LITELLM_MASTER_KEY_SSM_PARAM``. A fleet-specific path baked into
      an MIT library is a fact about our account, not about routing.
    * **The failure is recorded, not swallowed.** The caller needs to tell
      "no credentials", "no such parameter" and "access denied" apart; each is
      a different fix. This still returns ``None`` rather than raising — the
      SSM leg is one of three sources and an unresolvable key is a legitimate
      skip — but it says why, at WARNING.
    """
    param = os.environ.get("KREPIS_LITELLM_MASTER_KEY_SSM_PARAM", "").strip()
    if not param:
        if name == "LITELLM_MASTER_KEY":
            param = LITELLM_MASTER_KEY_SSM_PARAM
        else:
            from krepis.secrets import SSM_PREFIX  # noqa: PLC0415 - avoid cycle
            param = f"{SSM_PREFIX.rstrip('/')}/{name}"

    try:
        import boto3  # noqa: PLC0415 - optional, resolved at call time
    except ImportError:
        logger.warning(
            "LiteLLM master key: boto3 is not installed, so SSM parameter %r "
            "cannot be read. Install boto3 or set LITELLM_MASTER_KEY.", param,
        )
        return None

    try:
        from krepis.aws_region import resolve_region

        _ssm = boto3.client("ssm", region_name=resolve_region())
        _val = _ssm.get_parameter(
            Name=param, WithDecryption=True)["Parameter"]["Value"].strip()
    except Exception as exc:  # noqa: BLE001 - reason is logged, see docstring
        logger.warning(
            "LiteLLM master key: SSM parameter %r could not be read (%s: %s). "
            "This is one of three sources; resolution continues, but if the "
            "LiteLLM route is then skipped as unauthenticated, this is why.",
            param, type(exc).__name__, exc,
        )
        return None

    if not _val or _val == "None":
        logger.warning(
            "LiteLLM master key: SSM parameter %r resolved to an empty value.",
            param,
        )
        return None
    return _val


# ── LiteLLM config staleness check (RETIRED) ────────────────────────────
# alpha-engine-config-I4452: this mtime-glob heuristic is RETIRED.  It
# inferred staleness from filesystem mtimes over a /tmp glob, ran only in
# a laptop CLI path, and nothing on any box called it.  The authoritative
# provenance-based drift checker lives in alpha-engine-config:
#
#   scripts/check_router_config_provenance.py
#
# which compares a CONTENT DIGEST (sha256) stamped into the generated config
# against a fresh hash of the live registry — a fact, not an inference.
#
# The auto-reconcile script (scripts/reconcile_litellm_config.py) runs on
# a 10-minute timer and restarts the router on digest mismatch, satisfying
# the 15-minute propagation SLO (R10) with no human step.
#
# The function has been removed; the caller (get_router) now skips this
# check.  See alpha-engine-config-PR4773 and I4452 for details.

# ── registry file discovery ─────────────────────────────────────────────

def _find_registry() -> Optional[Path]:
    """Resolve the registry file path.

    Lookup order:
    1. ``$LLM_MODEL_REGISTRY_PATH`` (explicit override)
    2. AWS AppConfig — when ``KREPIS_APPCONFIG_APPLICATION`` is set, polls
       AppConfig for the registry content and caches it to a local temp file
       (config-I5199 AppConfig resolution path per Brian's 2026-07-28 ruling).
       Cached with the AppConfig poll interval as TTL; falls through to disk
       on any error (AppConfig unreachable, no config deployed, etc.).
    3. Walk up from cwd for ``private-docs/LLM_MODEL_REGISTRY.yaml``
       (alpha-engine-config convention)

    Returns ``None`` if none is found — the caller (:func:`get_router`)
    raises :exc:`FileNotFoundError` rather than falling back to a stale
    duplicate.  There is exactly ONE source of truth for model groupings,
    and it lives in ``alpha-engine-config/private-docs/``.
    """
    env_path = os.environ.get("LLM_MODEL_REGISTRY_PATH")
    if env_path:
        p = Path(env_path)
        return p if p.exists() else None

    # ── Tier 2: AppConfig (config-I4799, Brian's 2026-07-28 Option-A ruling) ─
    # AppConfig distributes the class→model mapping to consumers that cannot
    # reach the private alpha-engine-config repo on disk (public repos, Lambda
    # runtimes).  Opt-in: only activates when KREPIS_APPCONFIG_APPLICATION is
    # set, so environments that have a local checkout are unaffected.
    appconfig_path = _find_registry_from_appconfig()
    if appconfig_path:
        return appconfig_path

    # Walk up from cwd looking for alpha-engine-config/private-docs/
    cwd = Path.cwd().resolve()
    for _ in range(_MAX_WALK_DEPTH):
        candidate = cwd / "private-docs" / "LLM_MODEL_REGISTRY.yaml"
        if candidate.exists():
            return candidate
        # Also check the nested alpha-engine-config path
        candidate2 = cwd / "alpha-engine-config" / "private-docs" / "LLM_MODEL_REGISTRY.yaml"
        if candidate2.exists():
            return candidate2
        parent = cwd.parent
        if parent == cwd:
            break
        cwd = parent

    return None


# ── AppConfig registry resolution (config-I4799) ──────────────────────────

# AppConfig env-var opt-in — these MUST all be set for the AppConfig path to
# activate.  Environments with a local alpha-engine-config checkout are
# unaffected (the filesystem walk wins for them; AppConfig is only tried
# when the walk-up fails).
_APPCONFIG_ENV_APPLICATION = "KREPIS_APPCONFIG_APPLICATION"
_APPCONFIG_ENV_CONFIG_PROFILE = "KREPIS_APPCONFIG_CONFIG_PROFILE"
_APPCONFIG_ENV_ENVIRONMENT = "KREPIS_APPCONFIG_ENVIRONMENT"
_APPCONFIG_DEFAULT_CLIENT_ID = "krepis"

# Cache: the temp file path and its next-poll time (monotonic seconds).
# Thread-safe behind _router_lock (reused from the Router singleton).
_appconfig_cached_path: Optional[Path] = None
_appconfig_next_poll_s: float = 0.0
# Minimum poll interval enforced by AppConfig (the service returns a
# RequiredMinimumPollIntervalInSeconds on start_configuration_session).
_APPCONFIG_MIN_POLL_SECONDS = 15
# Fallback poll interval when the service doesn't specify one.
_APPCONFIG_DEFAULT_POLL_SECONDS = 300  # 5 min


def _find_registry_from_appconfig() -> Optional[Path]:
    """Poll AWS AppConfig for the LLM model registry and cache it locally.

    Returns a :class:`Path` to the cached registry file on success, or
    ``None`` when AppConfig is not configured / not reachable / has no
    deployed configuration — the caller falls through to the filesystem walk.

    Thread-safe: guarded by the module-level ``_router_lock`` so concurrent
    callers don't race on the cache file.  Errors are logged and swallowed —
    the AppConfig path is a best-effort distribution mechanism, and a
    transient AppConfig outage must not prevent a run that has a local
    checkout from working (the filesystem walk is the fallback).
    """
    global _appconfig_cached_path, _appconfig_next_poll_s

    app_id = os.environ.get(_APPCONFIG_ENV_APPLICATION)
    if not app_id:
        return None  # Opt-in not set — skip AppConfig entirely

    config_profile = os.environ.get(
        _APPCONFIG_ENV_CONFIG_PROFILE, "llm-model-registry"
    )
    environment = os.environ.get(
        _APPCONFIG_ENV_ENVIRONMENT, "production"
    )

    # ── Cache hit — return cached file if still fresh ────────────────────
    import time as _time
    from threading import Lock as _Lock

    _lock = _router_lock or _Lock()
    with _lock:
        now = _time.monotonic()
        if (
            _appconfig_cached_path is not None
            and _appconfig_cached_path.exists()
            and now < _appconfig_next_poll_s
        ):
            return _appconfig_cached_path

        # ── Cache miss or expired — poll AppConfig ───────────────────────
        try:
            import boto3 as _boto3
            from krepis.aws_region import resolve_region
            client = _boto3.client("appconfigdata", region_name=resolve_region())

            # Start a configuration session.
            session = client.start_configuration_session(
                ApplicationIdentifier=app_id,
                ConfigurationProfileIdentifier=config_profile,
                EnvironmentIdentifier=environment,
                RequiredMinimumPollIntervalInSeconds=_APPCONFIG_MIN_POLL_SECONDS,
            )
            token = session["InitialConfigurationToken"]

            # Fetch the latest configuration.
            response = client.get_latest_configuration(
                ConfigurationToken=token,
            )
            content = response["Configuration"].read()
            if not content:
                # Same reasoning as the exception branch below: the caller
                # opted in, so "AppConfig answered with nothing deployed" is
                # a configuration fault it needs to see, not a debug detail.
                logger.warning(
                    "AppConfig returned an EMPTY configuration for %s/%s/%s "
                    "— nothing is deployed to that profile/environment. "
                    "Falling through to the filesystem walk, which finds "
                    "nothing in an environment with no alpha-engine-config "
                    "checkout.",
                    app_id, config_profile, environment,
                )
                return None

            poll_interval = response.get(
                "NextPollIntervalInSeconds", _APPCONFIG_DEFAULT_POLL_SECONDS
            )

            # Write to a stable temp file so callers only need a Path.
            import tempfile as _tempfile
            cache_dir = Path(_tempfile.gettempdir()) / "krepis-registry"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file = cache_dir / "LLM_MODEL_REGISTRY.yaml"
            cache_file.write_bytes(content)

            _appconfig_cached_path = cache_file
            _appconfig_next_poll_s = now + max(
                poll_interval, _APPCONFIG_MIN_POLL_SECONDS
            )

            logger.info(
                "loaded LLM_MODEL_REGISTRY.yaml from AppConfig "
                "(%s/%s/%s), cached at %s, next poll in %ss",
                app_id, config_profile, environment,
                cache_file, poll_interval,
            )
            return cache_file

        except Exception:
            # WARNING, not debug.  This branch is only reachable when the
            # caller explicitly OPTED IN by setting
            # KREPIS_APPCONFIG_APPLICATION — it asked for AppConfig, so
            # AppConfig failing is news, not noise.
            #
            # It was debug, and that made the failure unobservable in every
            # deployed environment: `krepis.logging.setup_logging` pins the
            # root logger at INFO with no env override, so nothing below INFO
            # can ever be emitted by a consumer that uses it. Measured
            # 2026-08-04 on alpha-engine-research-runner — AppConfig resolution
            # failed on every invocation and the only visible symptom was
            # `FileNotFoundError: LLM_MODEL_REGISTRY.yaml not found — set
            # LLM_MODEL_REGISTRY_PATH ...` raised much later from
            # `_resolve_group_json`, naming neither AppConfig nor the cause.
            # Enabling Lambda's own DEBUG log level does not help, because
            # setup_logging clears the root handlers and re-pins the level.
            #
            # The message must also say what the fallback WILL do, because in
            # a Lambda or on a stock-AMI box the filesystem walk cannot
            # succeed — "falling through" reads as recovery when it is
            # actually the last step before a confusing raise.
            logger.warning(
                "AppConfig registry resolution FAILED for %s/%s/%s — falling "
                "through to the filesystem walk, which finds nothing in an "
                "environment with no alpha-engine-config checkout (a Lambda, "
                "a fresh spot box). If no registry is found the caller raises "
                "FileNotFoundError naming LLM_MODEL_REGISTRY_PATH, which is "
                "not the cause. Check the role's appconfigdata: "
                "StartConfigurationSession / GetLatestConfiguration grants "
                "and that a configuration is deployed.",
                app_id, config_profile, environment,
                exc_info=True,
            )
            # If we had a previously cached file that still exists, keep
            # using it past its TTL rather than returning None — a stale
            # registry beats no registry.
            if (
                _appconfig_cached_path is not None
                and _appconfig_cached_path.exists()
            ):
                logger.warning(
                    "AppConfig unreachable; serving stale cached registry "
                    "from %s (last poll was %ss ago)",
                    _appconfig_cached_path,
                    now - (_appconfig_next_poll_s - poll_interval)
                    if poll_interval
                    else "unknown",
                )
                return _appconfig_cached_path
            return None


# ── CLI endpoint helpers ──────────────────────────────────────────────────

def _caching_flags(entry: dict) -> tuple[bool, bool]:
    """Return ``(explicit_breakpoints, automatic_prefix)`` for one model entry.

    The two caching mechanisms are **mutually exclusive** and impose opposite
    client obligations:

    * ``explicit_breakpoints`` — the client must mark cacheable segments with
      ``cache_control: {"type": "ephemeral"}``. Anthropic-wire only.
    * ``automatic_prefix`` — the server caches repeated prefixes
      transparently. The client must send **no** markers; emitting them at a
      provider that does not accept the field is at best a wasted breakpoint
      and at worst a 400.

    This is the ONE place either flag is read, so a mis-declared entry
    produces one consistent answer everywhere rather than a different one per
    call site.

    Forward-compatible with the registry's move to a single
    ``capabilities.caching_mechanism`` enum
    (``explicit_breakpoint`` | ``automatic_prefix`` | ``none``), which makes
    the invalid both-true state unrepresentable rather than merely forbidden
    (alpha-engine-config-I4463). The enum wins when present; the two legacy
    booleans are the fallback until every registry entry carries it.

    An entry declaring BOTH legacy booleans is invalid. Rather than silently
    picking one, this resolves to ``automatic_prefix`` — the safe direction:
    a provider that caches transparently loses nothing by receiving no
    markers, whereas sending markers to one that rejects unknown fields is an
    outage. The registry validator rejects the state at PR time; this is the
    runtime backstop for a registry that predates it.
    """
    caps = entry.get("capabilities") or {}

    mechanism = caps.get("caching_mechanism")
    if mechanism:
        return mechanism == "explicit_breakpoint", mechanism == "automatic_prefix"

    explicit = bool(caps.get("prompt_caching", False))
    automatic = bool(caps.get("automatic_prefix_caching", False))
    if explicit and automatic:
        logger.warning(
            "model %r declares BOTH prompt_caching and automatic_prefix_caching "
            "— these are mutually exclusive; treating it as automatic_prefix "
            "(no client markers), the non-breaking direction",
            entry.get("id", "?"),
        )
        return False, True
    return explicit, automatic


def _cli_deployment_id(entry: dict) -> str:
    """Return the model string to set as the CLI model identifier.

    * For *egress_proxy* routes: bare model name (e.g. ``deepseek-v4-flash``)
      — the proxy translates to the upstream model ID.
    * For *openrouter* routes: full OpenRouter slug (e.g.
      ``deepseek/deepseek-v4-flash``) — already stored in the registry's
      *model* field.
    * For *direct* routes: canonical provider model ID.
    """
    route = entry.get("route", "")
    model = entry.get("model", "")

    if route == "egress_proxy":
        return model
    elif route == "openrouter":
        return model
    elif route == "direct" and entry.get("provider") == "anthropic":
        return model
    else:
        return model


# ── registry → Router config ─────────────────────────────────────────────

def _parse_registry(
    path: Path, openrouter_key: str = ""
) -> tuple[list[dict], list[dict], dict[str, str]]:
    """Parse LLM_MODEL_REGISTRY.yaml into litellm Router config.

    Returns ``(model_list, fallbacks, group_aliases)`` ready for
    ``litellm.Router(model_list=…, fallbacks=…, model_group_alias=…)``.

    EVERY deployment — the primary included — is named with the qualified
    ``{group}-{mid}`` form; the bare group name ("low", "med", …) is
    registered only as a ``model_group_alias`` onto the primary's qualified
    name. Naming the primary deployment with the bare group name (the
    pre-0.39.0 shape) made LiteLLM report the group ALIAS as
    ``response.model`` on every healthy primary-served call, which is
    exactly the masquerade the served-model guard in ``krepis.llm`` rejects
    (alpha-engine-config-I6543, 2026-08-09 comment). A group alias is an
    addressing convenience, never a served-model identity.

    ``fallbacks`` carries each group's chain under TWO keys: the bare group
    name and the primary's qualified name. Measured against litellm 1.93.0:
    the fallback lookup key is the model name AS ADDRESSED BY THE CALLER
    (``kwargs["model"]``) — alias resolution does not rewrite it — so the
    alias-keyed entry serves alias-addressed calls and the qualified-keyed
    entry serves callers that address the primary deployment directly.
    This function performs NO parsing of its own. Every registry fact it uses —
    discovery, YAML load, the status filter, per-group live membership and each
    deployment's litellm params — comes from :mod:`krepis.model_registry`, which
    is the single derivation model-router-policy R6 requires. What stays here is
    the one thing that is genuinely this consumer's: the in-process naming
    topology (qualified names, dual-keyed fallbacks, the alias map). See that
    module's header for the three divergences that accumulated while a second
    derivation existed, all three of which this path was on the wrong side of.
    """
    from . import model_registry as _mr

    registry = _mr.load_registry(path)

    model_list: list[dict] = []
    fallbacks: list[dict] = []
    group_aliases: dict[str, str] = {}
    seen_models: set[str] = set()

    overrides = {"OPENROUTER_API_KEY": openrouter_key} if openrouter_key else None

    for group_name, live_ids in registry.iter_live_groups():
        fallback_chain: list[str] = []
        primary_name: str | None = None
        for mid in live_ids:
            entry = registry.models[mid]

            # All deployments get the qualified name — "low-deepseek-v4-flash",
            # "low-gemini-2.5-flash", … The FIRST live entry is the primary;
            # the bare group name aliases to it below.
            model_name = f"{group_name}-{mid}"
            litellm_params = _mr.deployment_params(
                entry, api_key_style="value", api_key_overrides=overrides
            )
            # rpm/tpm are per-surface rendering, not registry facts, so
            # deployment_params leaves them out. The in-process Router honours
            # whatever the registry declares, with tpm held at the admissible
            # floor for the reason declared_tpm documents.
            if "rpm" in entry:
                litellm_params["rpm"] = entry["rpm"]
            tpm = _mr.declared_tpm(entry, _mr.MIN_ADMISSIBLE_TPM)
            if tpm is not None:
                litellm_params["tpm"] = tpm

            if model_name not in seen_models:
                model_list.append({"model_name": model_name, "litellm_params": litellm_params})
                seen_models.add(model_name)

            if primary_name is None:
                primary_name = model_name
            else:
                fallback_chain.append(model_name)

        if primary_name is not None:
            group_aliases[group_name] = primary_name
        if fallback_chain and primary_name is not None:
            fallbacks.append({group_name: fallback_chain})
            fallbacks.append({primary_name: fallback_chain})

    # ── Capability-scoped groups ────────────────────────────────────────
    #
    # A fallback chain may only contain members that can serve the same call
    # shapes as the deployment they back. A chain that degrades a forced-tool
    # -call request from a tool-capable member onto one the registry says
    # refuses `tool_choice` converts an availability blip into a permanent 400
    # — which is the same wrong answer as I7904, arrived at from the other
    # direction.
    #
    # Each capability SET a consumer may declare gets its OWN name
    # (:func:`capability_group_name`) and its own chain. It used to reuse the
    # qualified name of the filtered primary, `{group}-{capable[0]}`, and
    # where that collided with the group's own primary "the narrower chain
    # wins" emptied the key the unfiltered resolution addresses. That is the
    # in-process half of alpha-engine-config-I10399, whose proxy-side twin
    # left `ultra-glm-5.2-direct` with `Available Model Group Fallbacks=[]`
    # while `ultra`'s chain worked. One name, one meaning, one chain: nothing
    # here overwrites a chain another meaning declared.
    for group_name in registry.groups:
        live_ids = registry.live_group_ids(group_name)
        if not live_ids:
            continue
        capable_by_capability = {
            cap: registry.live_group_ids(group_name, requires=(cap,))
            for cap in _mr.ROUTABLE_CAPABILITIES
        }
        for caps in _capability_subsets():
            capable = [
                mid for mid in live_ids
                if all(mid in capable_by_capability[c] for c in caps)
            ]
            if not capable:
                continue
            key = capability_group_name(group_name, caps)
            primary_deployment = f"{group_name}-{capable[0]}"
            if key not in seen_models:
                params = next(
                    m["litellm_params"] for m in model_list
                    if m["model_name"] == primary_deployment
                )
                model_list.append({"model_name": key, "litellm_params": params})
                seen_models.add(key)
            chain = [f"{group_name}-{mid}" for mid in capable[1:]]
            if chain:
                fallbacks.append({key: chain})

    return model_list, fallbacks, group_aliases


# ── Contract-aware Router ────────────────────────────────────────────────

#: The loggers litellm attaches its own handler to at import time
#: (``litellm._logging``). The set has grown across versions; the sweep
#: below does not depend on this being exhaustive, and a name that no
#: longer exists simply has no handlers.
_LITELLM_LOGGER_NAMES = ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy")


class _StderrOnlyHandler(logging.StreamHandler):
    """A stream handler pinned to whatever ``sys.stderr`` is at emit time.

    Deliberately resolves the stream per record, exactly as litellm's own
    ``LevelRoutingStreamHandler`` does — because a handler that binds the
    stream once holds the object that was ``sys.stderr`` when it was built,
    which is the wrong one under any harness that replaces the stream later.
    """

    def emit(self, record: logging.LogRecord) -> None:
        self.stream = sys.stderr
        super().emit(record)


def _pin_litellm_logs_to_stderr() -> None:
    """Replace litellm's own log handlers with stderr-pinned equivalents.

    ``python -m krepis.router groups|models|resolve|resolve-shell-env`` is a
    MACHINE interface — shell consumers ``eval`` its output and read
    ``resolve``'s single line. litellm's ``LevelRoutingStreamHandler`` sends
    every record below WARNING to **stdout**, so building a Router prints
    ``LiteLLM Router:INFO: Routing strategy: simple-shuffle`` into that data
    channel: a line we did not write, in the output someone is parsing.
    Measured 2026-09-07 — it turned ``groups`` output from four tokens into
    twelve and failed ``tests/test_router.py::TestGroupResolutionThroughAlias
    ::test_cli_groups_lists_all_groups`` on all five CI interpreters the day a
    new litellm reached the unpinned CI install.

    The records are MOVED, not suppressed: same level, same formatter, same
    logger — only the sink is fixed at stderr. Nothing is silenced, because a
    swallow here would hide a router-build problem at exactly the moment
    someone is debugging one.

    Setting ``handler.stream`` is NOT sufficient and was tried first: that
    handler's ``emit`` re-resolves ``sys.stdout`` per record, so an assigned
    stream is overwritten on the next line. The handler itself has to go.

    Only handlers litellm installed are touched (``type(h).__module__``
    starts with ``litellm``) — a consumer that attached its own handler to
    one of these loggers keeps it. Idempotent, and safe before litellm is
    imported (the loggers simply have no handlers yet).
    """
    for name in _LITELLM_LOGGER_NAMES:
        log = logging.getLogger(name)
        for handler in list(log.handlers):
            if not type(handler).__module__.startswith("litellm"):
                continue
            replacement = _StderrOnlyHandler()
            replacement.setLevel(handler.level)
            if handler.formatter is not None:
                replacement.setFormatter(handler.formatter)
            log.removeHandler(handler)
            log.addHandler(replacement)


def _contract_aware_router_class() -> Any:
    """Return a :class:`litellm.Router` subclass that never fails a 4xx over.

    litellm's fallback layer catches ``Exception`` and tries the next
    deployment for ANY failure (``router.py::async_function_with_fallbacks``,
    measured against the installed release). There is no configuration key
    that narrows it, so the narrowing is done here, at the one seam both the
    sync and async paths pass through — ``function_with_fallbacks`` delegates
    to ``async_function_with_fallbacks``, which delegates its whole error
    handling to ``async_function_with_fallbacks_common_utils``.

    That seam is an internal name, so :mod:`tests.test_router_contract_errors`
    asserts the override actually fires. If a future litellm renames it, that
    test goes red — which is the loud failure. A silently-restored
    fallback-on-400 would be the quiet one, and it is the condition
    alpha-engine-config-I7904 was filed for.

    Built as a factory rather than a module-level class so importing
    :mod:`krepis.router` does not import litellm.
    """
    from litellm import Router as _BaseRouter

    from .llm_errors import raise_if_permanent_contract_error

    class ContractAwareRouter(_BaseRouter):  # type: ignore[misc, valid-type]
        """A Router whose fallback chains serve AVAILABILITY only."""

        #: Read by the contract test — proves the override is installed on the
        #: object actually serving calls, not merely defined in this module.
        krepis_contract_aware = True

        # *args/**kwargs stay an opaque passthrough on purpose: litellm calls this
        # helper both all-keyword and all-positional, and its parameter list moves
        # between releases, so mirroring it would pin a litellm version here.
        async def async_function_with_fallbacks_common_utils(  # type: ignore[override]
            self, e: Exception, disable_fallbacks: bool, *args: Any, **kwargs: Any  # pyright: ignore[reportExplicitAny]
        ) -> Any:  # pyright: ignore[reportExplicitAny]
            # litellm calls this helper BOTH all-keyword and all-positional
            # (two call sites, one of each, in the installed release), so the
            # model group is read from whichever form arrived. Only used to
            # NAME the group in the error; a miss costs a label, never the
            # classification.
            model_group = kwargs.get("model_group")
            if model_group is None and len(args) > 3 and isinstance(args[3], str):
                model_group = args[3]
            raise_if_permanent_contract_error(e, model_group=model_group)
            return await super().async_function_with_fallbacks_common_utils(
                e, disable_fallbacks, *args, **kwargs
            )

    return ContractAwareRouter


# ── Router singleton ─────────────────────────────────────────────────────

_router: Any = None
_router_lock: Any = None


def get_router() -> Any:
    """Return the module-level Router singleton, built from LLM_MODEL_REGISTRY.yaml.

    Raises :exc:`FileNotFoundError` if no registry file can be found —
    there is no hardcoded fallback.  The single source of truth lives in
    ``alpha-engine-config/private-docs/LLM_MODEL_REGISTRY.yaml``; set
    ``$LLM_MODEL_REGISTRY_PATH`` to point at it explicitly, or run from
    within a repo whose ``private-docs/`` directory contains the file.
    """
    global _router, _router_lock
    if _router is not None:
        return _router

    from threading import Lock as _Lock

    _Router = _contract_aware_router_class()
    # litellm is imported by the line above; its INFO records go to stdout
    # until this runs, and this CLI's stdout is a data channel (see helper).
    _pin_litellm_logs_to_stderr()

    _router_lock = _Lock()
    with _router_lock:
        if _router is not None:
            return _router

        # Routed through krepis.secrets.get_secret rather than a literal
        # os.environ.get — mirrors nousergon-lib PR#345/346
        # (alpha-engine-config-I7924/I7925): a literal `os.environ.get(NAME)`
        # read of a pinned secret is invisible to a consumer's repo-tree
        # secret scan once this module ships inside site-packages, which is
        # exactly the shape that let a stale GITHUB_TOKEN halt preopen
        # trading. get_secret() also gives this read the SSM-first
        # resolution every other pinned secret in the fleet gets, instead of
        # env-only (alpha-engine-config-I10233).
        from .secrets import get_secret

        openrouter_key = get_secret("OPENROUTER_API_KEY", required=False) or ""

        reg_path = _find_registry()
        if not reg_path:
            raise FileNotFoundError(
                "LLM_MODEL_REGISTRY.yaml not found — set "
                "LLM_MODEL_REGISTRY_PATH or run from within a repo "
                "whose private-docs/ directory contains the file.  "
                "The canonical copy lives in "
                "alpha-engine-config/private-docs/LLM_MODEL_REGISTRY.yaml."
            )

        logger.info("building Router from %s", reg_path)
        model_list, fallbacks, group_aliases = _parse_registry(reg_path, openrouter_key)

        _router = _Router(
            model_list=model_list,
            fallbacks=fallbacks,
            model_group_alias=group_aliases,
        )
        logger.info(
            "Router initialized: %d models, %d fallback entries, %d group aliases",
            len(model_list), len(fallbacks), len(group_aliases),
        )
        return _router


# ── group resolution (for shell scripts / GHA) ───────────────────────────

def resolve_group(group: str) -> str:
    """Return the upstream model identifier for *group*'s primary.

    Checks the Router's cooldown state — if the primary model is in
    cooldown (recent failure), returns the first healthy fallback.
    """
    router = get_router()

    # The bare group name is an ALIAS onto the primary's qualified
    # deployment name ("low" → "low-{mid}"); resolve it before any
    # model_list lookup — no deployment is named with the bare group name.
    primary_name = _alias_target(router, group) or group

    # Find the primary model's upstream identifier
    primary_model = _upstream_model_for(router, primary_name)
    if not primary_model:
        # Group not found in model list — return the group name as-is
        return group

    # Check if primary is in cooldown
    deployments = getattr(router, "cooldown_deployments", {})
    primary_key = _deployment_key_for(router, primary_name)
    if primary_key and primary_key in deployments:
        # Primary is in cooldown — try fallbacks
        for fb in router.fallbacks:
            if group in fb:
                for fb_name in fb[group]:
                    fb_key = _deployment_key_for(router, fb_name)
                    if fb_key and fb_key not in deployments:
                        fb_model = _upstream_model_for(router, fb_name)
                        if fb_model:
                            return fb_model
                break  # all fallbacks for this group exhausted

    return primary_model


def group_supports_explicit_cache_breakpoints(group: str) -> bool:
    """True when *group*'s primary honors explicit ``cache_control`` markers.

    The question a client actually needs answered before emitting Anthropic
    ephemeral cache breakpoints. Resolved from the PRIMARY — the entry that
    will serve the request — not from an ``any()`` over the fallback chain,
    which would claim support the served model may not have.

    Returns False when the registry cannot be read: refusing to claim a
    capability we could not verify is the safe direction, since the cost of a
    false negative is a missed cache hit and the cost of a false positive is
    markers sent to a provider that may reject them.
    """
    try:
        from . import model_registry as _mr

        reg_path = _find_registry()
        if not reg_path:
            return False
        registry = _mr.load_registry(reg_path)
        # LIVE members only: the primary that will serve the request is the
        # first live one, so asking a dead entry about its caching support
        # answers for a model that cannot be reached.
        live_ids = registry.live_group_ids(group)
        if not live_ids:
            return False
        explicit, _automatic = _caching_flags(registry.models.get(live_ids[0], {}))
        return explicit
    except Exception:
        logger.warning(
            "could not resolve caching capability for group %r — "
            "assuming no explicit breakpoints", group, exc_info=True,
        )
        return False


def get_group_primary(group: str) -> Optional[str]:
    """Return the litellm model string for *group*'s primary model.

    This is the litellm_params model string of the group's primary
    DEPLOYMENT, read out of a live :func:`get_router` object — so it is
    answerable only where an in-process litellm Router exists.

    Proxy fallback detection uses LiteLLM response headers in the LLM client.
    """
    router = get_router()
    # The primary deployment is named "{group}-{mid}", never the bare group
    # name; the group name is a model_group_alias onto it.
    primary_name = _alias_target(router, group)
    if primary_name is None:
        return None
    for m in router.model_list:
        if m["model_name"] == primary_name:
            return m["litellm_params"]["model"]
    return None


def _alias_target(router: Any, name: str) -> Optional[str]:
    """Resolve a ``model_group_alias`` key to its target deployment name.

    Returns ``None`` when *name* is not a registered alias. Handles both
    litellm alias value shapes (plain string and ``{"model": …}`` dict).
    """
    aliases = getattr(router, "model_group_alias", None) or {}
    target = aliases.get(name)
    if isinstance(target, dict):
        return target.get("model")
    return target


def served_model_for_deployment(deployment_name: str) -> Optional[str]:
    """Map a derived deployment name ``{group}-{mid}`` to its registry
    entry's upstream model identifier — the ``(model, route)`` key that
    ``krepis.cost`` price cards are written against.

    A LiteLLM response served by a named deployment can report the
    deployment's ``model_name`` (the qualified ``{group}-{mid}`` form)
    rather than the upstream model. That name embeds the registry model id,
    so it is honestly resolvable: strip the group prefix, look the id up in
    the registry, return the entry's ``model`` field verbatim. The field is
    returned unmodified because it is already route-correct for pricing —
    an OpenRouter entry carries the slug card key
    (e.g. ``moonshotai/kimi-k3``), a direct entry the bare key
    (e.g. ``deepseek-v4-flash``) — and price cards are per (model, ROUTE),
    never shared between the two.

    **A BARE registry id resolves too**, and must. The derivation layer
    emits every active entry as its own ``model_name`` deployment for direct
    calls by name, so a call pinned with :func:`resolve_model_spec` addresses
    the bare id and litellm echoes that id back as ``resp.model``. Without
    this branch every pinned call raised the alias-masquerade error in
    :func:`krepis.llm._resolve_group_served_model` — the same shape as the
    ``{group}-{mid}`` half of config-I6543, where the addressing change
    shipped without the accounting one and aborted the Think Tank challenger
    arm for ten days. A bare id is not a masquerade: it names a real registry
    entry with a real price card. Bare GROUP names still do not resolve —
    "low"/"med"/"high"/"ultra" are not model ids — so genuine masquerade
    still raises.

    Returns ``None`` when *deployment_name* is neither a derived deployment
    name for any group nor a registry entry id. Raises ``FileNotFoundError``
    when no registry can be found — a caller holding such a name resolved it
    through this registry in the first place, so an unreadable registry here
    is a real defect, not a soft miss.
    """
    reg_path = _find_registry()
    if not reg_path:
        raise FileNotFoundError(
            "LLM_MODEL_REGISTRY.yaml not found — cannot resolve deployment "
            f"name {deployment_name!r} to its upstream model. Set "
            "LLM_MODEL_REGISTRY_PATH or run from within a repo whose "
            "private-docs/ directory contains the file."
        )
    from . import model_registry as _mr

    registry = _mr.load_registry(reg_path)
    groups = registry.groups
    models = {mid: entry for mid, entry in registry.models.items()
              if _mr.entry_transport(entry) == "api"}
    for group_name, group_ids in groups.items():
        prefix = f"{group_name}-"
        if not deployment_name.startswith(prefix):
            continue
        mid = deployment_name[len(prefix):]
        if mid in group_ids and mid in models:
            return models[mid].get("model") or None
    entry = models.get(deployment_name)
    if entry is not None:
        return entry.get("model") or None
    return None


def registry_groups() -> tuple[str, ...]:
    """Return every model group name the registry declares.

    The PUBLIC enumerator over ``model_groups`` — the set that
    :func:`resolve_group`, :func:`resolve_group_structured`,
    :func:`get_group_primary` and :func:`group_supports_explicit_cache_breakpoints`
    all take as an unvalidated input, with no way for a caller to check a
    name against the real set first. Consumers needing membership
    validation had no choice but to approximate it — ``crucible/llm.py``
    unioned :data:`TIER_GROUPS` (a *tier* → *group* map, not the group set
    itself) with its keys and values, which admits ``mid`` (a tier, not a
    group) and drops ``ultra`` (a real group absent from that table)
    (alpha-engine-config-I9971).

    Resolved through the exact same :func:`_find_registry` /
    :func:`krepis.model_registry.load_registry` path every other
    group-facing function in this module uses, so it reads the one
    registry-to-config derivation this module already owns rather than a
    second copy (krepis-I64: the registry→config mapping must exist in
    exactly one place).

    Returns
    -------
    tuple[str, ...]
        Every key of the registry's ``model_groups`` mapping. Never empty
        when it returns at all — an empty tuple would make every
        membership check vacuously pass while looking healthy, which is
        worse than failing loud.

    Raises
    ------
    FileNotFoundError
        No registry file could be located. A caller validating a group
        name has no honest answer to give when the registry itself cannot
        be read, so this refuses rather than returning ``()``.
    """
    reg_path = _find_registry()
    if not reg_path:
        raise FileNotFoundError(
            "LLM_MODEL_REGISTRY.yaml not found — cannot enumerate model "
            "groups. Set LLM_MODEL_REGISTRY_PATH or run from within a repo "
            "whose private-docs/ directory contains the file."
        )
    from . import model_registry as _mr

    registry = _mr.load_registry(reg_path)
    return tuple(registry.groups.keys())


def _upstream_model_for(router: Any, model_name: str) -> Optional[str]:
    """Get the upstream model identifier for a Router model_name."""
    for m in router.model_list:
        if m["model_name"] == model_name:
            return _upstream_model(m["litellm_params"]["model"])
    return None


def _deployment_key_for(router: Any, model_name: str) -> Optional[str]:
    """Find the deployment key for a model in the Router's model list."""
    for m in router.model_list:
        if m["model_name"] == model_name:
            params = m.get("litellm_params", {})
            return params.get("model", "")
    return None


def _upstream_model(litellm_model: str) -> str:
    """Strip the litellm prefix: 'openai/deepseek-v4-flash' → 'deepseek-v4-flash'."""
    parts = litellm_model.split("/", 1)
    return parts[1] if len(parts) > 1 else litellm_model


# ── group resolution (structured, for shell scripts) ────────────────────

def _litellm_edge_admission() -> tuple[bool, str, list[str]]:
    """Decide whether the router edge may serve this process, and say why not.

    Returns ``(admitted, url, skip_reasons)``.  ``admitted`` is True only when
    the edge answered its health probe AND this consumer's router credential
    resolved; ``skip_reasons`` carries the stated cause otherwise, because a
    weekly unattended caller frequently leaves nothing else behind.

    Extracted from :func:`_resolve_group_json` so that group resolution and
    single-model resolution (:func:`_resolve_model_json`) share ONE admission
    implementation.  Two copies of this decision would be a second derivation
    of the same routing fact (model-router-policy R6), and the failure mode is
    the one that has already happened here: a probe that could only speak one
    scheme reported a live router as unreachable for weeks.
    """
    _litellm_url = _resolve_litellm_proxy_url()
    _litellm_reachable = False
    _litellm_probe_error = ""
    try:
        from urllib.parse import urlparse as _urlparse
        _parsed = _urlparse(_litellm_url)
        _host = _parsed.hostname or "127.0.0.1"
        _scheme = (_parsed.scheme or "http").lower()

        # The probe MUST speak the scheme the URL declares.
        #
        # This used to be `HTTPConnection` unconditionally, with a default port
        # of 8980 — correct for exactly one deployment: a loopback proxy on the
        # box. The moment the router got a TLS edge (model-router-policy §3.4a,
        # alpha-engine-config-I6194) the probe spoke plain HTTP at a TLS
        # listener, the handshake failed, and the whole path was reported as
        # "LiteLLM proxy at https://... not reachable" — indistinguishable from
        # the router being down. Measured live 2026-08-03: the router answered
        # `/v1/models` with 23 models over that exact URL while this probe
        # called it unreachable.
        #
        # R27f makes the URL, port and TLS posture part of the layer-4
        # contract. A probe that can only speak one of them is a resolver
        # holding a transport fact the contract already states.
        if _scheme == "https":
            _default_port = 443
            _conn_cls = _http_client.HTTPSConnection
        else:
            _default_port = 8980
            _conn_cls = _http_client.HTTPConnection
        _port = _parsed.port or _default_port

        conn = _conn_cls(_host, _port, timeout=LITELLM_PROBE_TIMEOUT_S)
        conn.request("GET", "/health")
        resp = conn.getresponse()
        resp.read()
        conn.close()
        # 200 = no master key set; 401 = master key required but proxy alive.
        # 401 is the EXPECTED answer through an authenticating edge (R27c): the
        # edge refuses the unauthenticated probe, which proves it is up and
        # guarding, and is not a reason to route elsewhere.
        _litellm_reachable = resp.status in (200, 401)
        if not _litellm_reachable:
            _litellm_probe_error = f"unexpected status {resp.status}"
    except Exception as exc:  # noqa: BLE001 - reason is surfaced in the skip
        # The reason is kept and reported. A bare swallow made "TLS handshake
        # failed against a plaintext probe" and "the router is down" the same
        # log line for as long as the two could differ.
        _litellm_reachable = False
        _litellm_probe_error = f"{type(exc).__name__}: {exc}"

    _litellm_ok = False
    _litellm_skip_reasons: list[str] = []

    # There is deliberately no way for a caller to skip this path. The router
    # route is offered in every execution context and gated only on its health
    # probe (R27a.4) — a consumer that could exclude it would be making the
    # router's reachability a property of its own network, which is the exact
    # inversion §3.4a exists to forbid.
    if not _litellm_reachable:
        _litellm_skip_reasons.append(
            f"LiteLLM proxy at {_litellm_url} not reachable"
            + (f" ({_litellm_probe_error})" if _litellm_probe_error else ""))
    else:
        # ── Check 2: master key resolvable ───────────────────────────────
        _master_key = _resolve_litellm_master_key()
        if _master_key is None:
            # Name the credential this consumer actually looked for. The
            # message used to say "LITELLM_MASTER_KEY" unconditionally, which
            # sent an operator to the wrong parameter on the one path where
            # the route is skipped and the reason is all they have.
            _litellm_skip_reasons.append(
                f"{router_credential_secret_name()} not resolvable "
                "(env → secrets.env → SSM)")
        else:
            # ── Check 3: config staleness (RETIRED — externalized) ──────
            # The mtime-glob heuristic (_litellm_config_is_stale) has been
            # RETIRED.  It inferred staleness from filesystem mtimes over a
            # /tmp glob — an inference, not a fact, and nothing called it.
            #
            # The authoritative check lives in alpha-engine-config:
            #   scripts/check_router_config_provenance.py
            # which compares a content digest (sha256) of the generated config
            # against the live registry.  The auto-reconcile script
            # (scripts/reconcile_litellm_config.py) runs on a 10-minute timer
            # and restarts the router on digest mismatch (15-minute SLO, R10).
            #
            # This krepis path skips the staleness check: the external
            # reconcile is authoritative.  Proceed assuming the config is
            # current — the reconcile loop will fix it within minutes if not.
            _litellm_ok = True
    return _litellm_ok, _litellm_url, _litellm_skip_reasons


def _resolve_group_json(
    group: str,
    *,
    exec_context: str | None = None,
    wire: str | None = DEFAULT_WIRE,
    requires: tuple[str, ...] = (),
) -> dict:
    """Return full routing info for *group* as a JSON-ready dict.

    Reads the registry directly (bypasses the Router's cooldown state).
    Prefers the LiteLLM proxy when healthy (port resolved from
    ``KREPIS_LITELLM_PROXY_URL`` env var or :data:`LITELLM_PROXY_URL`
    constant) — it handles format translation for all providers, making
    every registry model CLI-compatible.  Falls back to per-provider
    resolution when LiteLLM is unavailable.

    Parameters
    ----------
    group
        The model group name (``low``, ``med``, ``high``, ``ultra``).
    exec_context
        The caller's execution context — one of :data:`EXEC_CONTEXTS`.
        Declared, never inferred (R29). Defaults to ``KREPIS_EXEC_CONTEXT``
        and then to :data:`DEFAULT_EXEC_CONTEXT`. Entries the registry does
        not declare ``reachable_from`` this context are skipped, and each
        lands in ``skipped_entries`` naming the context — so "unreachable
        from here" is never confused with "unhealthy".
    wire
        The wire format the caller speaks: :data:`WIRE_ANTHROPIC` (the
        Claude CLI's Messages format, the default) or :data:`WIRE_OPENAI`.
        An entry that declares no endpoint for this format is skipped with
        that as the stated reason. ``None`` is a caller that hands the answer
        to :class:`krepis.llm.LLMClient`: each entry is then asked for the
        format that client speaks to its provider.
    requires
        Capabilities the caller's REQUEST SHAPE needs, from
        :data:`krepis.model_registry.ROUTABLE_CAPABILITIES`. A group is a cost
        and quality tier; its members can still differ on which call shapes
        they accept, and the registry has always recorded that in
        ``capabilities``. Declaring the requirement is how that record reaches
        routing. Members that do not declare every named capability are
        excluded BEFORE a primary is chosen, and a group with none raises
        :exc:`~krepis.model_registry.CapabilityUnavailableError` — a registry
        gap no retry or fallback can close (alpha-engine-config-I7904).

    Produces a dict with every field a shell script needs to configure
    the Claude CLI environment: endpoint URL, auth type, provider, route,
    deployment ID, registry ID, capabilities (prompt_caching, etc.), and
    cache pricing.

    The ``api_base_url`` is the CLI-compatible endpoint.  The LiteLLM proxy
    is the preferred path — it translates between CLI wire format and
    provider-native formats.  DeepSeek and OpenRouter are direct-fallback
    paths when LiteLLM is unavailable.  Every endpoint is resolvable via
    an env override (config#4923), so box-level bootstraps can export the
    override alongside their ``--port`` from a single configuration value.

    Raises :exc:`ValueError` if NO model in the group is CLI-compatible.
    """

    # `exclude_route` used to be accepted here. It let a caller narrow the
    # fallback chain — which is holding a routing table at layer 5, whatever
    # the mechanism (model-router-policy §2). Both callers that passed it were
    # expressing "this route is not reachable from where I am running", which
    # is `exec_context` plus the registry's `reachable_from` (R28/R29). It was
    # deprecated in 0.27.0, both call sites migrated (crucible-evaluator #170;
    # the clauder wrapper's degraded path), and this is the R19 removal.
    #
    # It is worth remembering WHY it is gone rather than merely deprecated: it
    # was added to make the Director Lambda succeed while the path to the
    # LiteLLM proxy was down, and it worked — resolution fell through to
    # `glm-5.2` at openrouter.ai, DLP-unscanned, logging a healthy route for
    # weeks. Nothing failed when the proxy path was never restored. An argument
    # that lets a consumer route around an unreachable control is a control the
    # consumer can turn off.
    exec_context = _resolve_exec_context(exec_context)
    if wire is not None and wire not in WIRE_FORMATS:
        raise ValueError(
            f"Unknown wire format {wire!r}; declared formats are "
            f"{list(WIRE_FORMATS)}"
        )

    reg_path = _find_registry()
    if not reg_path:
        raise FileNotFoundError(
            "LLM_MODEL_REGISTRY.yaml not found — set "
            "LLM_MODEL_REGISTRY_PATH or run from within a repo "
            "whose private-docs/ directory contains the file."
        )

    from . import model_registry as _mr
    from .llm_config import provider_transport

    registry = _mr.load_registry(reg_path)
    models_by_id: dict[str, RegistryMapping] = registry.models

    if group not in registry.groups:
        raise ValueError(
            f"Model group {group!r} not found in registry. "
            f"Available groups: {list(registry.groups)}"
        )

    for _cap in requires:
        if _cap not in _mr.ROUTABLE_CAPABILITIES:
            raise ValueError(
                f"{_cap!r} is not a routable capability; declared capabilities "
                f"are {list(_mr.ROUTABLE_CAPABILITIES)}. A flag that does not "
                "decide whether a request is ACCEPTED must not narrow a chain."
            )

    # The DECLARED chain drives the per-provider walk below, so every rejected
    # member still lands in `skipped_entries` with its own stated reason (R29:
    # "excluded by status", "lacks a required capability", "not reachable from
    # here" and "unhealthy" are four different answers).
    group_ids: list[str] = registry.groups.get(group, [])

    # The derivation's own filters, applied BEFORE a primary is chosen — status
    # (R4) and then the caller's required capabilities. The status filter used
    # to be applied only on the per-provider branch below, so the proxy branch
    # could name a `status: unavailable` row as the group's primary; both
    # branches now read the same list.
    live_ids: list[str] = registry.live_group_ids(group, requires=requires)

    if not live_ids:
        if requires:
            raise _mr.CapabilityUnavailableError(
                group, ", ".join(requires),
                registry.capability_rejections(group, requires=requires),
            )
        raise ValueError(
            f"Model group {group!r} has no live members. Declared members: "
            f"{registry.groups.get(group)}; rejected — "
            + "; ".join(
                f"{mid}: {why}" for mid, why in registry.capability_rejections(group)
            )
        )

    # ── Prefer LiteLLM proxy (format-translating central router) ──────────
    # When the LiteLLM proxy is healthy, it is ALWAYS the best endpoint for
    # the Claude CLI: it translates between CLI wire format and provider-native
    # formats, making every provider in the registry CLI-compatible regardless
    # of its native API format.  It also handles fallback chains with cooldown
    # and passes through caching hints.  All traffic still flows through egress
    # proxies for DLP scanning (placeholder key → real key injection).
    #
    # Admission (health probe + this consumer's router credential) lives in
    # `_litellm_edge_admission`, shared with `_resolve_model_json` so the two
    # resolvers cannot disagree about whether the edge is usable (R6).
    # Admission failing -> fall through to per-provider resolution below.
    _litellm_ok, _litellm_url, _litellm_skip_reasons = _litellm_edge_admission()

    if _litellm_ok:
        # Caching capability comes from the PRIMARY entry — the model that
        # will actually serve the request — never from an any() over the
        # whole fallback chain.
        #
        # It used to be any(). That declares a capability the served model
        # may not have: a group whose primary does transparent prefix
        # caching but whose fourth fallback honours explicit breakpoints
        # reported "explicit breakpoints supported", so the CLI emitted
        # Anthropic cache_control markers at a provider that never asked for
        # them. Live on `ultra` until 2026-07-27
        # (alpha-engine-config-I4463).
        #
        # Cache pricing below was already primary-derived, so the two are
        # now consistent: everything describing "what serves this group"
        # comes from one entry.
        _primary_entry = models_by_id.get(live_ids[0], {})
        _group_pc, _group_apc = _caching_flags(_primary_entry)
        # Per-model fact, read off the PRIMARY — never an any() over the
        # group (model-portability-policy §5): a group-level capability
        # derived from its members declares support the served model may not
        # have, and the client then builds a request it cannot honor.
        _group_stream = _mr.entry_declares_capability(_primary_entry, "streaming")
        # Same rule, same source — and this one was a literal `False` until
        # I8330. A capability-scoped resolution filters the chain to members
        # that DECLARE `tool_choice`, picks one as the primary, and then
        # described it as refusing forced tool calls: the filter that selected
        # the member and the block describing it disagreed. Same class as
        # I7904, where a capability fact that existed in the registry did not
        # reach the surface that describes the route.
        _group_tool_choice = _mr.entry_declares_capability(
            _primary_entry, "tool_choice"
        )
        _cache_pricing = {k: _primary_entry[k] for k in _mr.ROW_PRICE_KEYS if k in _primary_entry}

        # Derive max_tokens from the primary entry's params
        _params = dict(_primary_entry.get("params", {}))
        # LiteLLM doesn't set a default max_tokens — copy from the primary
        # entry so the Claude CLI has a sensible limit.
        if "max_tokens" not in _params:
            _params["max_tokens"] = 8192

        # The primary model from the registry — displayed to the user so they
        # know which concrete model serves this group.  LiteLLM may internally
        # fall back through the chain; the actual model appears in resp.model.
        _primary_model = _primary_entry.get("model", group)
        _primary_registry_id = _primary_entry.get("id", group)

        _display_name = f"{_primary_model} ({group})"

        # The model to ADDRESS on the wire is a MODEL GROUP — the bare group
        # when the caller required nothing, the capability-scoped group name
        # when it did. Never a concrete deployment name.
        #
        # This reverses config-I6727 deliverable 2, which had this emit the
        # qualified primary deployment name `{group}-{mid}`. That was chosen
        # to keep `resp.model` honest: litellm's proxy stamps the CLIENT-
        # REQUESTED model back onto every response that did not fall back
        # (`_override_openai_response_model`), so addressing a group makes a
        # healthy call report the group name as its served model.
        #
        # Honesty about what served and engagement of the fallback chain were
        # traded against each other, and the trade was made the wrong way
        # round. A fallback chain is declared ON A GROUP; a deployment name is
        # not a group, so addressing one silently opts out of every fallback
        # the registry declares. Measured live 2026-09-09
        # (alpha-engine-config-I10399), through the running router, back to
        # back: `model="ultra"` fell back to `deepseek-v4-pro` and answered;
        # `model="ultra-glm-5.2-direct"` returned Zhipu's 429 with
        # `Available Model Group Fallbacks=[]`. The Director addresses this
        # field, so `ultra`'s second arm (alpha-engine-config-I8165) was
        # defeated at the wire.
        #
        # The honesty half is not given up: `primary_model` below names the
        # entry the derivation picked, `_route_to_spec` carries it onto
        # `ModelSpec.group_primary_model`, and `krepis.llm.
        # _resolve_group_served_model` bills THAT when the response echoes the
        # group — which, per litellm's own documented exception, happens
        # exactly when no fallback occurred. When one did, the response
        # carries the real model and it is used verbatim.
        _wire_model = group_wire_model(group, tuple(requires))

        return _with_compat_aliases({
            "schema_version": RESOLVE_SCHEMA_VERSION,
            "model": _wire_model,
            "display_name": _display_name,
            "provider": "litellm",
            "route": "litellm_proxy",
            "api_base_url": _litellm_url,
            "deployment_id": _wire_model,
            # What KIND of name `model`/`deployment_id` is. A consumer or an
            # auditor can tell a group-addressed request from a
            # deployment-addressed one without pattern-matching the string,
            # and the guard in `tests/test_router.py` asserts on it.
            "wire_addressing": (
                "capability_group" if requires else "group"
            ),
            "auth_token_type": "litellm_master_key",
            "group": group,
            "registry_id": f"litellm:group:{group}",
            "primary_model": _primary_model,
            "primary_registry_id": _primary_registry_id,
            # Three of these were literal `False` and they read identically,
            # so nothing distinguished the oversight from the two decisions.
            # `tool_choice` is now derived; the other two are decisions and say
            # why (I8330).
            "capabilities": {
                # DELIBERATE, and a property of the ROUTE rather than of the
                # model: `LLMClient.complete_grounded` serves grounding on the
                # anthropic and openrouter transports only and raises
                # LLMConfigError on any other openai-transport provider — and
                # the router edge is `litellm_proxy`, which is neither. So a
                # group route genuinely cannot serve a grounded call no matter
                # what its primary declares, and reporting the primary's flag
                # here would advertise a capability this path cannot reach.
                "web_search": False,
                "tool_choice": _group_tool_choice,
                "prompt_caching": _group_pc,
                "automatic_prefix_caching": _group_apc,
                # DELIBERATE: `batches` names a different API surface
                # entirely. The edge exposes chat completions; there is no
                # batch endpoint behind a group alias to declare.
                "batches": False,
                "streaming": _group_stream,
            },
            "params": _params,
            "cache_pricing": _cache_pricing,
            # supports_prompt_caching: only true for explicit cache_control
            # breakpoints.  automatic_prefix_caching works transparently on
            # the server side without client markers.
            "supports_prompt_caching": _group_pc,
            "automatic_prefix_caching": _group_apc,
            "exec_context": exec_context,
            "wire": wire or WIRE_OPENAI,
            "skipped_entries": [],
        })

    # ── LiteLLM unavailable or gated — fall through to per-provider resolution ──
    # Log skip reasons to stderr so operators can diagnose routing decisions.

    if _litellm_skip_reasons:
        _msg = "; ".join(_litellm_skip_reasons)
        logger.warning("LiteLLM proxy skipped for group %r: %s", group, _msg)

    skips: list[RegistryMapping] = []

    # Iterate the fallback chain — first CLI-compatible entry wins
    for mid in group_ids:
        entry = models_by_id.get(mid)
        if entry is None:
            continue

        if _mr.entry_transport(entry) != "api":
            skips.append({
                "registry_id": mid,
                "provider": entry.get("provider", ""),
                "reason": "Native execution transport is excluded from API resolution",
            })
            continue

        # The same exclusion `live_group_ids` makes.
        if entry.get("native_egress") is True:
            skips.append({
                "registry_id": mid,
                "provider": entry.get("provider", ""),
                "reason": "native egress requires explicit named resolution",
            })
            continue

        # R4 — a deprecated or unavailable entry MUST NOT be reachable at
        # runtime: "not in a group and not callable by name". This path
        # filtered on reachability and wire format but never on status, so a
        # dead entry ahead of a live one in the chain was resolved and handed
        # to the caller as its route. Recorded as a skip rather than dropped
        # silently, per R29's first obligation: "unreachable from here",
        # "unhealthy" and "excluded by status" are three different answers and
        # a consumer reading skipped_entries must be able to tell them apart.
        _status = entry.get("status")
        if _status in _mr.EXCLUDED_STATUSES:
            skips.append({
                "registry_id": mid,
                "provider": entry.get("provider", ""),
                "reason": (
                    f"Registry status is {_status!r} — excluded from every "
                    "generated surface (model-router-policy R4). Deprecated is "
                    "the permanent exit; unavailable means the entry exists but "
                    "cannot serve, and emitting it would report depth the group "
                    "does not have."
                ),
            })
            continue

        _missing = [
            cap for cap in requires
            if not _mr.entry_declares_capability(entry, cap)
        ]
        if _missing:
            # A capability rejection is PERMANENT for this call shape, which is
            # what makes it worth a reason of its own: unlike a cooldown or an
            # unreachable endpoint, waiting changes nothing.
            skips.append({
                "registry_id": mid,
                "provider": entry.get("provider", ""),
                "reason": (
                    "Does not declare "
                    + ", ".join(f"capabilities.{c}: true" for c in _missing)
                    + ", which this caller requires. The registry's own record "
                    "of what this model accepts — not a health signal."
                ),
            })
            continue

        _entry_route = entry.get("route", "")

        # R28/R29 — is this entry's endpoint reachable from where the caller
        # says it is running?  Recorded with the context named, so a caller
        # reading skipped_entries can tell "not reachable from here" apart
        # from "unhealthy", which is the distinction the old resolution path
        # collapsed.
        if not _entry_reachable_from(entry, exec_context):
            _declared = entry.get("reachable_from")
            if _declared is None:
                _reason = (
                    "Registry entry declares no reachable_from, so it is "
                    "unreachable from every context (model-router-policy R28). "
                    "This registry copy is stale or hand-written — the "
                    "validator rejects the field's absence."
                )
            else:
                _reason = (
                    f"Not reachable from execution context "
                    f"{exec_context!r} (registry reachable_from={_declared!r})"
                )
            skips.append({
                "registry_id": mid,
                "provider": entry.get("provider", ""),
                "reason": _reason,
            })
            continue

        # Skip entries that declare no endpoint for the caller's wire format.
        # This used to be decided by absence from a hardcoded (route, provider)
        # table in this module — so an entry was dropped because krepis had no
        # row for its provider, which is a routing fact invented at layer 3
        # (R7/R29).  It is now the registry's statement about itself.
        _wire = wire or provider_transport(cast("str", entry.get("provider", "")))
        try:
            api_base_url = _entry_endpoint(entry, _wire)
        except ValueError as exc:
            skips.append({
                "registry_id": mid,
                "provider": entry.get("provider", ""),
                "reason": f"No {_wire!r}-wire endpoint declared: {exc}",
            })
            continue

        # An egress_proxy endpoint that does not answer its health probe is
        # unusable; fail at resolve time rather than handing back a dead
        # endpoint that surfaces later as an opaque ConnectionRefused
        # (config#4923).
        if _entry_route == "egress_proxy" and api_base_url:
            if not _probe_egress_proxy(api_base_url):
                skips.append({
                    "registry_id": mid,
                    "provider": entry.get("provider", ""),
                    "reason": f"Egress proxy at {api_base_url!r} is not reachable",
                })
                continue

        wire = _wire  # this row is the answer
        model_str = entry.get("model", "")
        route = entry.get("route", "")
        provider = entry.get("provider", "")
        capabilities = entry.get("capabilities", {})
        params = entry.get("params", {})

        # Determine auth token type
        if route == "egress_proxy":
            auth_token_type = "placeholder"
        elif route == "openrouter":
            auth_token_type = "openrouter_key"
        elif provider == "anthropic":
            auth_token_type = "direct_api_key"
        else:
            auth_token_type = "placeholder"

        # Extract cache pricing for the clauder script to decide caching config
        cache_pricing = {k: entry[k] for k in _mr.ROW_PRICE_KEYS if k in entry}

        _entry_pc, _entry_apc = _caching_flags(entry)

        _display_name = f"{model_str} ({group})"

        return _with_compat_aliases({
            "schema_version": RESOLVE_SCHEMA_VERSION,
            "model": model_str,
            "display_name": _display_name,
            "provider": provider,
            "route": route,
            "api_base_url": api_base_url,
            "deployment_id": _cli_deployment_id(entry),
            # A per-provider route addresses the provider's own model name.
            # There is no group in front of it to carry a chain, which is
            # exactly why this route is the DEGRADED one (§5).
            "wire_addressing": "deployment",
            "auth_token_type": auth_token_type,
            "group": group,
            "registry_id": mid,
            # The group's PRIMARY — `live_ids[0]`, the same entry the proxy
            # branch above names, so both branches answer "which entry should
            # have served this?" from one list. Emitting them here is what
            # makes `route_is_degraded`'s comparison reachable at all: this
            # branch declared neither key, so the function's absence guard
            # returned True for EVERY per-provider route, primary or not, and
            # its comparison branch was dead across the whole module. The two
            # tests that covered it hand-built an `egress_proxy` dict carrying
            # both keys — a shape no producer emitted (alpha-engine-config-I9995).
            "primary_registry_id": live_ids[0],
            "primary_model": models_by_id.get(live_ids[0], {}).get("model", ""),
            "capabilities": capabilities,
            # Same single reader as the LiteLLM branch, so the two paths
            # cannot disagree about a model's caching mechanism.
            "supports_automatic_prefix_caching": _entry_apc,
            "automatic_prefix_caching": _entry_apc,
            "params": params,
            "cache_pricing": cache_pricing,
            "supports_prompt_caching": _entry_pc,
            "upstream_host": cast("str | None", entry.get("upstream_host")),  # a multi-tenant proxy refuses a call without it
            "exec_context": exec_context, "wire": wire,
            "skipped_entries": skips if skips else [],
        })

    # R29 — fail closed. No entry in the group is reachable from this
    # context in this wire format, so there is nothing legitimate left to
    # reach for. The skip reasons are carried into the message because this
    # exception is frequently the only artifact a weekly unattended caller
    # leaves behind, and "no model was CLI-compatible" without them sent
    # operators looking at provider health for a reachability fault.
    _detail = "; ".join(
        f"{s_['registry_id']}: {s_['reason']}" for s_ in skips
    ) or "no entries examined"
    raise ValueError(
        f"No model in group {group!r} is reachable from execution context "
        f"{exec_context!r} in the {wire or 'client'!r} wire format. "
        f"Chain: {group_ids}. Skipped — {_detail}. "
        f"LiteLLM proxy skipped: {'; '.join(_litellm_skip_reasons) or 'no'}."
    )


def resolve_group_structured(
    group: str,
    *,
    exec_context: str | None = None,
    wire: str | None = DEFAULT_WIRE,
    requires: tuple[str, ...] = (),
) -> dict:
    """Resolve *group* to a full routing decision — the PUBLIC contract.

    This is the supported entry point for programmatic callers.  It returns
    the same dict the ``resolve <group> --json`` CLI prints, carrying every
    field a caller needs to configure an LLM client: endpoint, model,
    auth-token type, capabilities, params, and cache pricing.

    The returned dict conforms to ``resolve_schema.json`` (validated in CI)
    and carries ``schema_version`` (:data:`RESOLVE_SCHEMA_VERSION`).  Callers
    MUST branch on ``schema_version`` rather than probing for fields.

    Raises
    ------
    FileNotFoundError
        No registry file could be located.
    ValueError
        *group* is not in the registry, or no model in it is reachable.

    Notes
    -----
    ``alpha-engine-config``'s groom driver has imported this name since it was
    written, while the module only ever exposed the private
    ``_resolve_group_json`` — so the import failed on every run, the router
    path was dead code, and routing silently fell back to an endpoint exported
    by a bootstrap shell script (alpha-engine-config-I4454).  Consumers must
    bind to a supported public surface; a leading underscore is not one.

    Callers declare *where they are running* (``exec_context``) and *what wire
    format they speak* (``wire``), and nothing else about routing.  Which
    entries those two facts admit is a registry decision, resolved above the
    consumer (model-router-policy §2 layer 5, R28/R29).  ``exclude_route`` was
    removed in 0.30.0 after both call sites migrated; see
    :func:`_resolve_group_json`.
    """
    return _resolve_group_json(
        group,
        exec_context=exec_context,
        wire=wire,
        requires=requires,
    )


# ── Group → ModelSpec (the consumer-facing adapter) ───────────────────────
#
# `resolve_group_structured` returns a routing DECISION; every consumer then
# has to turn that decision into a `ModelSpec` before it can call anything.
# That adaptation was being written out by hand at each call site — the
# Director (`crucible-evaluator/director/agent.py`), the groom driver and
# `groomer_krepis_adapter.py` all carry their own copy of the same
# `auth_token_type` -> env-var-name table, and the Director's own comment
# records that this is past `policy-shared-code`'s second-adoption trigger.
#
# The table belongs here because this module is the only PRODUCER of
# `auth_token_type` values.  A consumer holding its own copy silently
# mis-authenticates the day a new value is introduced: the unknown key is
# absent from its dict, and the friendliest outcome is a KeyError at the call
# site rather than a wrong credential sent to a real endpoint.

#: ``auth_token_type`` -> the SECRET NAME holding that credential.
#:
#: ``placeholder`` is intentionally ABSENT from this table — it is resolved
#: separately in :func:`resolve_group_spec` to
#: :data:`krepis.model_registry.EGRESS_PLACEHOLDER_ENV`, never to ``None``.
#: A local egress proxy holds the real upstream key and the client sends a
#: literal placeholder; ``None`` here used to be read as "lets ``ModelSpec``
#: fall back to the provider registry default," which is true only when
#: ``provider`` also happens to be a krepis built-in (``anthropic`` /
#: ``openai`` / ``openrouter``). Every egress_proxy entry in practice names a
#: non-built-in upstream provider (``deepseek``, ``xai``, …), so
#: ``ModelSpec.resolved_api_key_env()`` had no registry default to fall back
#: to and raised "no api_key_env was supplied" at CALL time — reached only
#: when the compelled-route chain fell through past the router edge onto a
#: direct egress_proxy entry (morning-signal's canary, alpha-engine-config
#: I7031, 2026-08-12). :mod:`krepis.model_registry` already derives this
#: correctly for the litellm-config-generation path
#: (``api_key_env()``/``EGRESS_PLACEHOLDER_ENV``); this table had simply never
#: been updated to match — the exact `policy-shared-code` "same logic in two
#: places, one wrong" failure mode. Do not add a second placeholder-name
#: literal here — resolve it from :mod:`krepis.model_registry` so the two
#: derivations cannot diverge again.
_AUTH_TOKEN_SECRET: dict = {
    "openrouter_key": "OPENROUTER_API_KEY",
    "litellm_master_key": "LITELLM_MASTER_KEY",
    "direct_api_key": "ANTHROPIC_API_KEY",
}

#: Names the secret holding THIS consumer's router-edge credential.
#:
#: The authenticated router edge identifies each consumer by its own
#: credential (`nous-ergon-ops` `bin/render-router-secrets.sh` maps credential
#: -> consumer name, and nginx sets `X-Router-Consumer` from it).  Per-consumer
#: identity therefore requires per-consumer VALUES, and `krepis.secrets`
#: resolves SSM BEFORE `os.environ` — so two consumers both reading the secret
#: name `LITELLM_MASTER_KEY` receive the same SSM value and collapse into one
#: identity at the edge, however carefully their environments were set.
#:
#: Setting this env var to a distinct secret name (e.g.
#: ``ROUTER_CONSUMER_THINKTANK``, resolving to ``/alpha-engine/
#: ROUTER_CONSUMER_THINKTANK``) gives a consumer its own credential without a
#: new lookup mechanism.  Unset, behaviour is exactly as before.
ROUTER_CREDENTIAL_SECRET_ENV = "KREPIS_ROUTER_CREDENTIAL_SECRET"

#: Provider name emitted for the router-edge route.
#:
#: Re-exported from :mod:`krepis.llm_config`, which is where it now lives:
#: :mod:`krepis.llm` must recognise the same name to authenticate the edge on
#: the router credential chain (alpha-engine-config-I6373), and a second
#: literal in a second module is how the two halves drift apart. Imported at
#: call depth rather than module top because this module deliberately has no
#: top-level ``krepis`` imports.
from krepis.llm_config import ROUTER_EDGE_PROVIDER  # noqa: E402


#: A credential NAME is an identifier, never a path. Enforced rather than
#: assumed: this value is operator-supplied through the environment and is
#: interpolated into an SSM parameter path
#: (:func:`_litellm_master_key_from_ssm`), so an unvalidated one could name a
#: parameter outside the fleet's prefix — ``../../elsewhere/PARAM`` reads as a
#: traversal to the SSM API, not as a malformed name. It also reaches logs, and
#: an identifier cannot carry a newline into a log record.
_CREDENTIAL_NAME_RE = re.compile(r"\A[A-Za-z0-9_]{1,128}\Z")


def router_credential_secret_name() -> str:
    """The secret name holding this consumer's router-edge credential.

    ``$KREPIS_ROUTER_CREDENTIAL_SECRET`` when set and well-formed, else the
    historical ``LITELLM_MASTER_KEY``.

    A malformed value falls back rather than raising: this runs inside route
    admission, where the established contract is that an unusable credential
    SKIPS the route with a reason. Raising here would take down every group
    resolution in the process, including the per-provider routes that have
    nothing to do with the router edge.
    """
    raw = os.environ.get(ROUTER_CREDENTIAL_SECRET_ENV, "").strip()
    if not raw:
        return "LITELLM_MASTER_KEY"
    if not _CREDENTIAL_NAME_RE.match(raw):
        # The variable name is inlined rather than passed as an argument.
        # It is a module-level constant and cannot carry a secret, but
        # `py/clear-text-logging-sensitive-data` matches on the identifier, so
        # passing it flags an alert that says nothing. Inlining costs nothing
        # and leaves the alert list carrying only the flows worth arguing about.
        logger.warning(
            "KREPIS_ROUTER_CREDENTIAL_SECRET is set but is not a valid "
            "credential name (expected [A-Za-z0-9_]{1,128}); falling back to "
            "LITELLM_MASTER_KEY. This consumer will authenticate as whoever "
            "holds the shared key, so fix the variable rather than relying "
            "on the fallback."
        )
        return "LITELLM_MASTER_KEY"
    return raw


def _is_plaintext_loopback(url: str) -> bool:
    """True when *url* is plaintext HTTP to a loopback address.

    Scheme is half the predicate, deliberately. The authenticated edge
    terminates TLS, so ``https://127.0.0.1:8443`` is a legitimate way to
    address the EDGE from a co-tenant consumer and must keep working
    (model-router-policy R27d). Only ``http://`` to loopback is unambiguously
    the router PROCESS behind it.
    """
    try:
        parsed = urllib.parse.urlparse(url or "")
    except ValueError:
        return False
    if parsed.scheme != "http":
        return False
    host = (parsed.hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1") or host.startswith("127.")


def _refuse_unauthenticatable_pair(api_base_url: str, api_key_env: str) -> None:
    """Refuse a ``(url, credential)`` pair that cannot authenticate.

    A per-consumer credential is meaningful only AT the authenticated edge,
    which is what exchanges it for the router's own key. The router process
    behind that edge knows the master key and nothing else, and has no database
    in which to resolve a virtual key — so pairing a per-consumer credential
    with the plaintext loopback URL produces, on every single call::

        400 {"error":{"message":"No connected db.","type":"no_db_connection"}}

    ``resolve_group_spec`` returned that pair as a SUCCESSFUL resolution —
    ``route == "litellm_proxy"``, ``degraded == False`` — so a consumer had no
    way to tell it apart from a working one until the first call came back 400.

    Measured (alpha-engine-config-I6965): morning-signal's unit declared
    ``KREPIS_ROUTER_CREDENTIAL_SECRET`` and not ``KREPIS_LITELLM_PROXY_URL``,
    took the loopback default, and aborted its configured primary on that 400
    on EVERY scheduled run from 2026-08-09 to 2026-08-12, airing each episode
    from a fallback. The fallback it reached is direct-OpenRouter linkage,
    which alpha-engine-config-I6367 forbids.

    model-router-policy R20 requires a failed resolution to fail CLOSED. This
    pair is a resolution that cannot succeed, so it raises here rather than
    being handed back as callable.

    Master-key-on-loopback is untouched: that is the co-tenant arrangement
    R27d permits, and it authenticates.
    """
    if api_key_env == "LITELLM_MASTER_KEY":
        return
    if not _is_plaintext_loopback(api_base_url):
        return
    raise RuntimeError(
        f"router resolution produced a (url, credential) pair that cannot "
        f"authenticate: api_base_url={api_base_url!r} is the plaintext "
        f"loopback router PROCESS, but the credential is the per-consumer "
        f"{api_key_env!r}, which only the authenticated edge can exchange for "
        f"the router's own key. The process behind the edge has no database in "
        f"which to resolve a virtual key, so every call returns "
        f"400 no_db_connection (alpha-engine-config-I6965). "
        f"Fix: set {LITELLM_PROXY_URL_ENV}=https://<router-edge>:8443, or drop "
        f"{ROUTER_CREDENTIAL_SECRET_ENV} to authenticate as the master key over "
        f"loopback."
    )


def route_is_degraded(route: dict) -> bool:
    """Whether RESOLUTION already fell past the group's primary entry.

    ``model-router-policy`` R12 makes serving from a fallback an ALERT rather
    than a log line, so this is a supported predicate rather than something
    each consumer re-derives from ``skipped_entries``.

    **This answers a resolve-time question only, and on the ``litellm_proxy``
    route the honest answer is "not here".**  The chain is walked by the proxy,
    server-side, so which entry serves is not knowable at resolve time; it
    arrives at call time in LiteLLM response headers, and
    :meth:`krepis.llm.LLMClient._stamp_fallback_facts` is the detector that
    reads it, assigning :attr:`krepis.llm.LLMResult.fallback_used` and
    :attr:`~krepis.llm.LLMResult.served_deployment`.  Returning "degraded" for
    that route here would fire on every healthy router call: ``registry_id``
    is the synthetic ``litellm:group:<g>`` while ``primary_registry_id`` is a
    real model id, so the two NEVER match there.  A detector whose output does
    not vary with the condition it names is not a detector.

    So a caller asking "did a fallback serve this?" on a proxy-routed group
    must read the RESULT, not this predicate.  ``False`` here means "resolution
    did not fall past the primary", never "the primary served".

    The docstring previously named :func:`get_group_primary` as the
    compensating control ``LLMClient`` used for the proxy route.  It had zero
    call sites in ``krepis.llm``; the compensating control did not exist, and
    the comparison branch below was additionally unreachable for every
    per-provider route because that route dict declared no ``primary_*`` key,
    so the absence guard answered first — always ``True``.  Both halves fixed
    under alpha-engine-config-I9995: the per-provider branch of
    :func:`_resolve_group_json` now emits ``primary_registry_id`` and
    ``primary_model``, and the call-time detector is real.
    """
    if route.get("route") == "litellm_proxy":
        return False
    primary = route.get("primary_registry_id") or route.get("primary_model")
    serving = route.get("registry_id") or route.get("deployment_id")
    if not primary or not serving:
        # Absence is not health.  A per-provider route that cannot say which
        # entry is primary cannot be asserted undegraded, so say so.
        return True
    return primary != serving


def _route_to_spec(
    route: dict,
    *,
    requested: str,
    max_tokens: int | None = None,
    structured_outputs: bool | None = None,
) -> ModelSpec:
    """Adapt a resolution *route* to a ``ModelSpec``. The ONE adapter.

    Shared by :func:`resolve_group_spec` and :func:`resolve_model_spec`.  It
    holds the ``auth_token_type`` -> secret-name mapping, the router-edge
    provider substitution and the fail-closed check on an unauthenticatable
    pair.  A second copy of any of those at a call site is the layer-5
    duplication that has already mis-authenticated once (I7031), so both
    public entry points go through here rather than each doing it again.

    *requested* is what the caller asked for — a group name or a registry
    model id — and is used only for the log line.
    """
    from krepis.llm_config import ModelSpec

    if route.get("schema_version") != RESOLVE_SCHEMA_VERSION:
        raise RuntimeError(
            f"krepis.router resolve schema_version "
            f"{route.get('schema_version')!r} != expected "
            f"{RESOLVE_SCHEMA_VERSION!r} — refusing to guess field meanings"
        )

    auth_type = route["auth_token_type"]
    if auth_type == "placeholder":
        # Local egress proxy holds the real upstream key; the client sends a
        # literal placeholder (model-router-policy R25 key isolation). Must
        # NOT be `None` here — see the table comment above for why that broke
        # every direct-provider egress_proxy fallback (I7031). Sourced from
        # `krepis.model_registry`, the module that already derives this
        # correctly for litellm-config generation, so the two cannot diverge
        # again.
        from . import model_registry as _mr

        api_key_env = _mr.EGRESS_PLACEHOLDER_ENV
    elif auth_type not in _AUTH_TOKEN_SECRET:
        raise RuntimeError(
            f"unknown auth_token_type {auth_type!r} from krepis.router — "
            "refusing to authenticate against an unintended endpoint"
        )
    else:
        api_key_env = _AUTH_TOKEN_SECRET[auth_type]
        if auth_type == "litellm_master_key":
            api_key_env = router_credential_secret_name()

    # The router route is the EDGE, not the in-process Router.
    #
    # `resolve_group_structured` reports `provider: "litellm"` for the proxy
    # route, and ModelSpec maps that name to TRANSPORT_LITELLM — which is
    # `get_router()`, an in-process LiteLLM Router built from the registry
    # that calls each provider DIRECTLY from the consumer, reading
    # OPENROUTER_API_KEY out of the environment as it goes.
    #
    # That is the opposite of what a consumer under alpha-engine-config-I6367
    # needs.  It would (a) egress straight to openrouter.ai, unscanned, which
    # is the linkage the ruling forbids; (b) bypass the authenticated edge,
    # so per-consumer identity and rate limiting never apply; (c) require
    # `litellm` and a readable registry inside every consumer, which is the
    # constraint that reverted crucible-evaluator-PR157.
    #
    # `api_base_url` on this route is the edge WHEN THE DEPLOYMENT SAYS SO —
    # i.e. when $KREPIS_LITELLM_PROXY_URL names it. It is NOT the edge by
    # default: the default is `http://127.0.0.1:8980`, the router process, and
    # this comment previously asserted the opposite as an unconditional fact.
    # That is what a consumer author reads before concluding they need no URL
    # of their own, and morning-signal's did (alpha-engine-config-I6965).
    # `_refuse_unauthenticatable_pair` below now makes the difference a raise
    # rather than a 400 on every call.
    #
    # The edge speaks OpenAI-compatible chat completions with a MODEL GROUP
    # as the model — the bare group, or the capability-scoped group name when
    # the caller declared `requires`. Never a deployment name: a fallback
    # chain is declared on a group, so addressing a deployment opts out of
    # every fallback the registry declares (alpha-engine-config-I10399, which
    # reversed config-I6727's deliverable 2; the honesty that change was
    # bought for now comes from `group_primary_model` below).
    # So the proxy route is emitted as a CUSTOM OpenAI-compatible endpoint —
    # ModelSpec's documented shape for exactly that (any provider name it
    # does not know, plus base_url + api_key_env). The chain is then walked
    # by the proxy, server-side, which is the whole point of having one.
    provider = route["provider"]
    if route.get("route") == "litellm_proxy":
        provider = ROUTER_EDGE_PROVIDER
        # Fail CLOSED on a pair that cannot authenticate (R20), rather than
        # returning it as a successful resolution the caller discovers is
        # broken one 400 at a time.
        _refuse_unauthenticatable_pair(route.get("api_base_url") or "", api_key_env)

    params = route.get("params") or {}
    _route = cast("dict[str, object]", route)
    _thinking_levels = cast("dict[str, object] | str | None", _route.get("thinking_levels"))
    _thinking_level = cast("str | None", cast("dict[str, object]", _route.get("thinking") or {}).get("level"))
    spec = ModelSpec(
        provider=provider,
        model=route["deployment_id"],
        primary_deployment_id=cast("str | None", _route.get("primary_deployment_id")),
        router_group=cast("str | None", _route.get("group")),
        base_url=route["api_base_url"] or None,
        upstream_host=cast("str | None", _route.get("upstream_host")),
        api_key_env=api_key_env,
        max_tokens=(
            max_tokens if max_tokens is not None
            else params.get("max_tokens", 4096)
        ),
        structured_outputs=(
            structured_outputs if structured_outputs is not None
            else params.get("structured_outputs", True)
        ),
        reasoning=params.get("reasoning"),
        # The model's declared levels and the one chosen at resolution, sent
        # by LLMClient through `krepis.thinking.select` (aec#15760). A group
        # route declares none, so only the default can be sent on it.
        thinking_levels=_thinking_levels,
        thinking=_thinking_level,
        # An UNDECLARED capability is not a capability: a route whose
        # capability block says nothing about streaming resolves to False and
        # a streamed call against it fails closed, naming the registry entry
        # to fix. Absent-means-supported is how a request shape reaches a
        # deployment that refuses it (alpha-engine-config-I7904, I8164).
        supports_streaming=bool(
            (route.get("capabilities") or {}).get("streaming", False)
        ),
        # Which CACHING MECHANISM the served model uses. Both flags were
        # resolved, emitted on the contract, and then dropped on the floor
        # here: `_caching_flags` has derived them from the group's PRIMARY
        # since PR69 (alpha-engine-config-I4463), the resolve contract has
        # carried them since, and this adapter read neither — so every
        # router-resolved spec reached `krepis.llm` declaring no mechanism at
        # all, and marker emission fell back to a transport check. That check
        # gave an Anthropic (M1) model reached over an OpenAI-shaped route
        # zero caching, silently, at roughly 10x the cached input rate
        # (krepis-I67).
        #
        # Taken from the TOP-LEVEL contract fields, not from `capabilities`:
        # `capabilities` is the raw per-entry registry block, while these two
        # are the resolver's answer for the entry that will actually serve.
        supports_prompt_caching=bool(route.get("supports_prompt_caching", False)),
        supports_automatic_prefix_caching=bool(
            route.get("automatic_prefix_caching", False)
        ),
        # The route already knows which registry entry it picked; discarding it
        # here is what made a cost record unable to name it. For a proxy route
        # `registry_id` is `litellm:group:{group}` and the entry actually
        # walked to is server-side, so `primary_registry_id` is the closest
        # honest answer — what THIS process addressed, not a claim about what
        # served. alpha-engine-config-I6908.
        registry_id=(
            route.get("primary_registry_id")
            if route.get("route") == "litellm_proxy"
            else route.get("registry_id")
        ),
        # Which upstream model the derivation named as this group's primary.
        # Carried onto the spec so `krepis.llm._resolve_group_served_model`
        # can bill a group-addressed call whose response echoes the group
        # name — litellm restamps the requested model on every response that
        # did NOT fall back, so the echo IS the statement "the primary served
        # it" (alpha-engine-config-I10399). Only for a group route: a pinned
        # single-model resolution has no group and no primary to name.
        group_primary_model=(
            route.get("primary_model")
            if route.get("wire_addressing") in ("group", "capability_group")
            else None
        ),
    )
    logger.info(
        "resolved %s -> model=%s provider=%s route=%s exec_context=%s "
        "wire=%s degraded=%s (primary=%s)",
        requested, route["deployment_id"], route["provider"], route.get("route"),
        route.get("exec_context"), route.get("wire"), route_is_degraded(route),
        route.get("primary_registry_id") or route.get("primary_model"),
    )
    return spec


def resolve_group_spec(
    group: str,
    *,
    exec_context: str | None = None,
    wire: str | None = None,
    max_tokens: int | None = None,
    structured_outputs: bool | None = None,
    requires: tuple[str, ...] = (),
) -> tuple:
    """Resolve *group* and adapt it to a ``(ModelSpec, route)`` pair.

    The supported way for a consumer to go from "I want the ``med`` tier,
    and I am running in a Lambda" to a client it can call.  The consumer
    states its capability tier, where it runs and, only if it is not
    :class:`krepis.llm.LLMClient`, what wire format it speaks;
    everything else — model, endpoint, credential, params — is a registry
    decision resolved above it (model-router-policy §2 layer 5).

    *max_tokens* and *structured_outputs* override the registry's params when
    given.  Passing neither takes the registry values, which is what a caller
    with no specific requirement should do.

    *requires* states what the caller's REQUEST SHAPE needs of whichever model
    serves it. A caller that forces a tool call passes
    ``requires=("tool_choice",)``; the group then resolves to a member the
    registry says will accept one, instead of to a member it says will not
    (alpha-engine-config-I7904). An empty tuple keeps the pre-existing
    behaviour exactly.

    Returns
    -------
    tuple
        ``(ModelSpec, route)``.  The route dict is returned alongside because
        it carries the degradation and cost fields a caller must not have to
        re-resolve — see :func:`route_is_degraded`.

    Raises
    ------
    RuntimeError
        The resolver returned a schema version this function was not written
        against, or an ``auth_token_type`` it does not know.  Both refuse
        rather than guess: guessing a field meaning misroutes, and guessing a
        credential sends a real key to an unintended endpoint.
    """
    route = resolve_group_structured(
        group,
        exec_context=exec_context,
        wire=wire,
        requires=requires,
    )
    spec = _route_to_spec(
        route,
        requested=f"group={group}" + (f" requires={list(requires)}" if requires else ""),
        max_tokens=max_tokens,
        structured_outputs=structured_outputs,
    )
    return spec, route



# ── Complexity tier → registry model group (the ONE mapping, fleet-wide) ──
#
# WHY THIS LIVES HERE. Brian's 2026-08-29 ruling: "the entire nous ergon
# system should now be running through the krepis router... we should have no
# other parallel setups, it should all funnel through the krepis router."
#
# Before this, a complexity tier was turned into a MODEL ID by five separate
# hand-maintained tables — `nousergon_lib.groom_eligibility.TIER_MODELS` and
# `.FALLBACK_TIER_MODELS`, and three copies in `alpha-engine-config`
# (`scripts/groom_eligibility_fallback.py`, `scripts/disposition_audit.py`,
# `scripts/generate_drain_manifests.py`), two of which additionally carried a
# hardcoded model-ID ladder as a SILENT fallback for "the router CLI did not
# answer". That is a second routing plane: it names model IDs and providers at
# the call site (principle 8), it cannot honour `reachable_from`
# (model-router-policy R28/R29), and its silent degrade is exactly the
# unannounced provider switch R20 forbids.
#
# The mapping a consumer legitimately owns is tier → GROUP. Everything below
# the group — which model, which provider, which endpoint, which credential,
# which reasoning params, and the cross-provider fallback chain — is a
# registry decision resolved here. A group name is not a model ID, a base
# URL, or a provider name, so this table is addressable under principle 8;
# the tables it replaces were not.
#
# DELTA (principles.md §2.4), stated because the SOTA option is one step
# further on. SOTA: the tier→group alias is a block in
# `LLM_MODEL_REGISTRY.yaml` itself, covered by the R2 pull-request validator,
# so R1's "exactly ONE registry file is the source of truth for model
# identity, groups and endpoints" covers the alias too. Why this stands for
# now: it is a strictly smaller change that already collapses five tables to
# one and removes every model ID from every call site; the registry-native
# form additionally needs a schema change plus a validator change in a third
# repo. Cost of the SOTA path: alpha-engine-config registry schema +
# validator + a krepis reader, landing after this. Tracked follow-up:
# alpha-engine-config-I9297.

#: Complexity tiers, cheapest first. These are the `complexity:*` issue-label
#: values and the groom's own tier vocabulary — NOT registry group names.
COMPLEXITY_TIERS: tuple[str, ...] = ("low", "mid", "high")

#: Complexity tier → registry model group. The ONLY place this mapping
#: exists. `mid` maps to `med` because the tier vocabulary and the registry
#: group vocabulary were named independently; the map exists to reconcile
#: exactly that, and carries no model, provider, endpoint or price.
TIER_GROUPS: dict[str, str] = {
    "low": "low",
    "mid": "med",
    "high": "high",
}


def group_for_tier(tier: str) -> str:
    """Return the registry model group serving complexity tier *tier*.

    Raises
    ------
    ValueError
        *tier* is not a declared complexity tier. It REFUSES rather than
        defaulting to a middle tier: every table this replaced defaulted a
        typo to `mid`, which silently bills a wrong tier and looks healthy.
    """
    try:
        return TIER_GROUPS[tier]
    except KeyError:
        raise ValueError(
            f"Unknown complexity tier {tier!r}. Declared tiers are "
            f"{list(COMPLEXITY_TIERS)}. A tier is not a model group — the "
            f"registry groups are addressed by name via resolve_group_spec()."
        ) from None


def resolve_tier_structured(
    tier: str,
    *,
    exec_context: str | None = None,
    wire: str = DEFAULT_WIRE,
    requires: tuple[str, ...] = (),
) -> dict:
    """Resolve a complexity *tier* to a full routing decision.

    Exactly :func:`resolve_group_structured` on :func:`group_for_tier`'s
    answer, and it is the supported entry point for any consumer that thinks
    in complexity tiers. It FAILS CLOSED (model-router-policy R20): an
    unresolvable tier raises, and there is deliberately no hardcoded model
    ladder behind it to fall through to.
    """
    return resolve_group_structured(
        group_for_tier(tier),
        exec_context=exec_context,
        wire=wire,
        requires=requires,
    )


def resolve_tier_spec(
    tier: str,
    *,
    exec_context: str | None = None,
    wire: str | None = None,
    max_tokens: int | None = None,
    structured_outputs: bool | None = None,
    requires: tuple[str, ...] = (),
) -> tuple:
    """Resolve a complexity *tier* to a ``(ModelSpec, route)`` pair.

    :func:`resolve_group_spec` on :func:`group_for_tier`'s answer.
    """
    return resolve_group_spec(
        group_for_tier(tier),
        exec_context=exec_context,
        wire=wire,
        max_tokens=max_tokens,
        structured_outputs=structured_outputs,
        requires=requires,
    )


def reasoning_params(route: dict) -> dict | None:
    """The registry's declared reasoning params for a resolved *route*.

    Returns the registry's own ``params.reasoning`` mapping (e.g.
    ``{"effort": "max"}``) or ``None`` when the served entry declares no
    reasoning configuration — which is how the registry says "thinking off".

    This exists so a consumer that must render reasoning settings into a
    subprocess environment or a request body reads them from the registry
    instead of keeping a per-tier thinking/effort table beside its model
    table. Both of the tables this replaces carried one.

    Raises
    ------
    RuntimeError
        *route* carries a ``schema_version`` this function was not written
        against. Consumers MUST branch on schema_version rather than probing
        for fields, so reading an unknown one refuses rather than guessing.
    """
    version = route.get("schema_version")
    if version != RESOLVE_SCHEMA_VERSION:
        raise RuntimeError(
            f"reasoning_params() understands resolve schema_version "
            f"{RESOLVE_SCHEMA_VERSION}, got {version!r}. Refusing to guess "
            f"field meanings on an unknown contract version."
        )
    params = route.get("params") or {}
    reasoning = params.get("reasoning")
    return dict(reasoning) if reasoning else None



# ── Thinking levels (krepis.thinking) ────────────────────────────────────


def _declared_thinking(entry: "RegistryMapping", model_id: str) -> "_th.Declared | None":
    """Parse *entry*'s ``thinking`` block; ``None`` for ``unknown`` or absent."""
    return _th.parse(entry.get("thinking"), owner=f"registry entry {model_id!r}")


def _choose_thinking(route: "dict[str, object]", level: str | None, *, name: str) -> "dict[str, object]":
    """Stamp the chosen level and its request-body fields onto *route*.

    The route already says which levels its model declares
    (``thinking_levels``); this adds ``thinking: {"level", "params"}``, the
    fields a caller merges into its request body. A group route has no single
    model to choose a level for, so only ``default`` is accepted there.
    """
    declared_raw = route.get("thinking_levels")
    if declared_raw is None:
        if level not in (None, _th.DEFAULT):
            raise _th.ThinkingLevelError(
                "thinking_not_per_model",
                f"{name!r} is a model group; thinking levels are declared per model, "
                f"so only {_th.DEFAULT!r} may be passed (got {level!r}). Resolve a model id instead.",
            )
        route["thinking"] = {"level": _th.DEFAULT, "params": {}}
        return route
    declared = _th.parse(declared_raw, owner=f"route for {name!r}")
    chosen, params = _th.select(declared, level, wire=str(route.get("wire") or DEFAULT_WIRE), model=repr(name))
    route["thinking"] = {"level": chosen, "params": params}
    return route


# ── Single registered model (the pinned-model path) ───────────────────────


def _resolve_model_json(
    model_id: str,
    *,
    exec_context: str | None = None,
    wire: str = DEFAULT_WIRE,
) -> dict:
    """Return full routing info for ONE registry model id, through the edge.

    The companion to :func:`_resolve_group_json` for the call sites whose
    subject IS a named model rather than a capability tier — a concordance or
    replay harness measuring agreement against a *specific* model, where a
    group would silently vary the thing being measured from run to run.

    This is not a consumer holding a routing table (model-router-policy §2
    layer 5).  ``model_id`` is a **registry entry id** — a layer-1 fact — and
    every routing decision it implies (which provider, which upstream slug,
    which endpoint, which credential, whether it is still admissible at all)
    stays in the registry and is resolved here.  The registry already models
    exactly this: entries deliberately kept ``active`` and out of every
    ``model_groups`` list are annotated "callable BY NAME only" (e.g.
    ``claude-haiku-4-5``, Brian ruling 2026-07-29; ``deepseek-v4-flash``,
    alpha-engine-config-I6908), and the derivation layer emits each active
    entry as its own ``model_name`` deployment on the proxy for precisely that
    purpose (``alpha-engine-config/scripts/generate_litellm_proxy_config.py``,
    "Individual model entries (for direct calls by name)").  Until this
    function existed there was no supported way to reach one WITHOUT building
    a provider client at the call site, which is why the two remaining direct
    OpenRouter linkages in the fleet were both pinned-model call sites
    (alpha-engine-config-I7878).

    **Fails closed on the edge, with no per-provider fallback.**  Group
    resolution may fall through to a direct provider entry when the router is
    unreachable, because a group carries a declared chain and every member is
    a registry-sanctioned substitute.  A pinned model has no chain: the only
    "fallback" available would be to build a direct provider client for that
    same model, which is the DLP-unscanned direct linkage this path exists to
    remove (R26, Brian's 2026-08-03 ruling / alpha-engine-config-I6367).  So
    an unreachable edge raises here (R20) rather than quietly reaching for the
    provider.

    Raises
    ------
    FileNotFoundError
        No registry file could be located.
    ValueError
        *model_id* is not a registry entry, or its status excludes it from
        runtime reachability (R4), or *wire* is not a declared format.
    RuntimeError
        The router edge did not admit this process — the reasons are carried
        into the message because for a weekly unattended caller this exception
        is frequently the only artifact left behind.
    """
    exec_context = _resolve_exec_context(exec_context)
    if wire not in WIRE_FORMATS:
        raise ValueError(
            f"Unknown wire format {wire!r}; declared formats are "
            f"{list(WIRE_FORMATS)}"
        )

    reg_path = _find_registry()
    if not reg_path:
        raise FileNotFoundError(
            "LLM_MODEL_REGISTRY.yaml not found — set "
            "LLM_MODEL_REGISTRY_PATH or run from within a repo "
            "whose private-docs/ directory contains the file."
        )

    from . import model_registry as _mr

    registry = _mr.load_registry(reg_path)
    entry = registry.models.get(model_id)
    if entry is None:
        # Name what IS addressable. A pinned-model caller that typo'd a slug
        # otherwise gets a bare "not found" and no way to discover the id —
        # and a hand-written model id has already silently killed a live
        # consumer once (morning-signal, 2026-07-15).
        addressable = sorted(
            mid for mid in registry.live_models
        )
        raise ValueError(
            f"Model id {model_id!r} is not in the registry. This function "
            f"addresses REGISTRY ENTRY IDS, not provider slugs — "
            f"'deepseek/deepseek-v4-flash' is an OpenRouter slug, "
            f"'deepseek-v4-flash' is a registry id. Addressable ids: "
            f"{addressable}"
        )

    _mr.require_api_entry(entry)
    if entry.get("native_egress") is True:
        raise ValueError("native-only entry requires resolve_native_egress_spec; no general edge deployment")
    status = entry.get("status")
    if status in _mr.EXCLUDED_STATUSES:
        # R4: the derivation layer filters these out of the proxy config, so
        # the deployment does not exist at the edge. Saying so here beats a
        # 400 from the router that names nothing.
        raise ValueError(
            f"Model id {model_id!r} has status {status!r} and is deliberately "
            f"not reachable at runtime (model-router-policy R4). It remains in "
            f"the registry as documentation only."
        )

    admitted, url, skip_reasons = _litellm_edge_admission()
    if not admitted:
        raise RuntimeError(
            f"Router edge at {url} did not admit this process, so registry "
            f"model {model_id!r} cannot be reached: "
            f"{'; '.join(skip_reasons) or 'no reason reported'}. Refusing to "
            f"fall through to a direct provider endpoint — a pinned model has "
            f"no registry-declared substitute, and the only reachable "
            f"alternative would be a DLP-unscanned direct call "
            f"(model-router-policy R20/R26)."
        )

    # `group` is emitted ONLY when this id is genuinely a member of a
    # model_groups chain. Several entries carry a vestigial top-level `group`
    # field that the registry's own notes describe as "not read while the id is
    # absent from model_groups" (claude-haiku-4-5). Copying that here would
    # report a group membership the registry denies.
    _group = ""
    for _g, _ids in registry.groups.items():
        if model_id in _ids:
            _group = _g
            break

    _pc, _apc = _caching_flags(entry)
    _cache_pricing = {k: entry[k] for k in _mr.ROW_PRICE_KEYS if k in entry}

    _params = dict(entry.get("params", {}) or {})
    if "max_tokens" not in _params:
        _params["max_tokens"] = 8192

    _upstream_model = entry.get("model", model_id)
    # The levels this model accepts and the fields each sends, or "unknown"
    # (krepis.thinking). The CHOSEN level, `thinking`, is added by the public
    # resolvers.
    _thinking = _declared_thinking(entry, model_id)
    _thinking_levels = _thinking.as_dict() if _thinking else _th.UNKNOWN

    # The wire name is the REGISTRY ID, matching the individual-model
    # deployment the derivation layer emits (`model_name: <mid>`). Unlike the
    # group path there is no qualified `{group}-{mid}` form and no chain, so
    # litellm's requested-model stamping cannot masquerade: the model that was
    # asked for is the only model that can serve.
    return _with_compat_aliases({
        "schema_version": RESOLVE_SCHEMA_VERSION,
        "model": model_id,
        "display_name": f"{_upstream_model} ({model_id})",
        "provider": "litellm",
        "route": "litellm_proxy",
        "api_base_url": url,
        "deployment_id": model_id,
        # DELIBERATE, and the one legitimate deployment address: this resolver
        # answers "call THIS registry entry", pinned by name. A pinned model
        # has no group and therefore no chain — see `resolve_model_spec`'s
        # docstring — and a consumer that wanted availability should have
        # asked for a group (alpha-engine-config-I10399).
        "wire_addressing": "deployment",
        "auth_token_type": "litellm_master_key",
        "group": _group,
        "registry_id": model_id,
        "primary_model": _upstream_model,
        "primary_registry_id": model_id,
        "capabilities": {
            "web_search": bool(
                (entry.get("capabilities") or {}).get("web_search", False)),
            "tool_choice": bool(
                (entry.get("capabilities") or {}).get("tool_choice", False)),
            "prompt_caching": _pc,
            "automatic_prefix_caching": _apc,
            "batches": bool(
                (entry.get("capabilities") or {}).get("batches", False)),
            "streaming": _mr.entry_declares_capability(entry, "streaming"),
        },
        "params": _params,
        "thinking_levels": _thinking_levels,
        "cache_pricing": _cache_pricing,
        "supports_prompt_caching": _pc,
        "automatic_prefix_caching": _apc,
        "exec_context": exec_context,
        "wire": wire,
        "skipped_entries": [],
    })


def resolve_model_structured(
    model_id: str,
    *,
    exec_context: str | None = None,
    wire: str = DEFAULT_WIRE,
    thinking: str | None = None,
) -> dict:
    """Resolve a single registry model id — the PUBLIC contract.

    Same versioned ``resolve_schema.json`` answer as
    :func:`resolve_group_structured`, for the pinned-model path.  See
    :func:`_resolve_model_json` for why a pinned model is a registry fact
    rather than a routing decision at the call site, and why this path fails
    closed instead of falling through to the provider.

    *thinking* names one of the model's declared levels (``thinking_levels``
    on the answer); the answer's ``thinking`` carries the chosen level and the
    request-body fields it sends. ``None`` is the router's default
    (:func:`krepis.thinking.router_level`: ``medium``, or the nearest declared
    level); ``"default"`` sends nothing, leaving the provider's own. An
    undeclared level raises :class:`krepis.thinking.ThinkingLevelError`.
    """
    return _choose_thinking(
        cast("dict[str, object]", _resolve_model_json(model_id, exec_context=exec_context, wire=wire)),
        thinking,
        name=model_id,
    )


def _native_egress_route(model_id: str, *, exec_context: str) -> tuple[RegistryMapping, dict[str, object]]:
    """Return ``(entry, route)`` for an explicitly opted-in native egress entry.

    Only entries declaring ``native_egress: true`` are addressable, and no
    alternative route is tried. An ``anthropic`` entry answers on the Messages
    wire; any other provider answers on the OpenAI chat wire (approved by Brian,
    red line 1, alpha-engine-config-I15209). Either way the endpoint must be a
    bare loopback custodial proxy that answers its health probe, and a chat-wire
    entry must name its ``upstream_host``, which the proxy routes on.
    """
    from . import model_registry as mr
    from urllib.parse import urlsplit

    path = _find_registry()
    if not path:
        raise FileNotFoundError("model registry is required")
    registry = mr.load_registry(path)
    entry: RegistryMapping | None = registry.models.get(model_id)
    if not entry or entry.get("native_egress") is not True:
        raise ValueError("registry entry does not authorize native egress")
    mr.require_api_entry(entry)
    provider = entry.get("provider")
    if (entry.get("status") != "active" or entry.get("route") != "egress_proxy"
            or not isinstance(provider, str) or not provider
            or exec_context not in entry.get("reachable_from", [])):
        raise ValueError("native egress route is not admissible here")
    wire = "anthropic" if provider == "anthropic" else WIRE_OPENAI
    upstream_host = entry.get("upstream_host", "api.anthropic.com" if wire == "anthropic" else None)
    if (not isinstance(upstream_host, str) or not upstream_host
            or any(c.isspace() or c in "/:@" for c in upstream_host)):
        raise ValueError("native egress entry names no upstream host")
    endpoint = _entry_endpoint(entry, wire)
    address = urlsplit(endpoint)
    if (address.scheme != "http" or address.hostname != "127.0.0.1" or not address.port
            or address.username or address.password or address.query or address.fragment
            or address.path not in ("", "/")):
        raise ValueError("native egress requires an explicit loopback custodial proxy")
    if not _probe_egress_proxy(endpoint):
        raise RuntimeError("native egress proxy unavailable; no fallback")
    declared = _declared_thinking(entry, model_id)
    return entry, {"registry_id": model_id, "route": "egress_proxy", "provider": provider,
                   "api_base_url": endpoint, "deployment_id": entry["model"], "wire": wire,
                   "upstream_host": upstream_host,
                   "thinking_levels": declared.as_dict() if declared else _th.UNKNOWN,
                   "cache_pricing": {k: entry[k] for k in mr.ROW_PRICE_KEYS if k in entry}}


def resolve_native_egress_spec(model_id: str, *, exec_context: str) -> tuple[ModelSpec, dict[str, object]]:
    """Resolve an explicitly opted-in native route through DLP egress.

    This is not an edge-failure fallback; see :func:`_native_egress_route`. An
    ``anthropic`` entry gets a Messages spec. A chat-wire entry gets an OpenAI
    chat spec whose :attr:`~krepis.llm_config.ModelSpec.upstream_host` makes
    :class:`krepis.llm.LLMClient` send the ``X-Upstream-Host`` header the
    multi-tenant proxy routes on, so every native egress model is callable
    through the one client, never through a caller's own HTTP transport.
    """
    from . import model_registry as mr
    from .llm_config import ModelSpec

    entry, route = _native_egress_route(model_id, exec_context=exec_context)
    params: RegistryMapping = entry.get("params") or {}
    thinking_levels = cast("dict[str, object] | str", route["thinking_levels"])
    if route["wire"] == "anthropic":
        spec = ModelSpec(provider="anthropic", model=str(entry["model"]), base_url=str(route["api_base_url"]),
                         api_key_env=mr.EGRESS_PLACEHOLDER_ENV,
                         max_tokens=int(params.get("max_tokens", 4096)),
                         registry_id=model_id, supports_prompt_caching=False,
                         supports_streaming=mr.entry_declares_capability(entry, "streaming"),
                         thinking_levels=thinking_levels, upstream_host=str(route["upstream_host"]))
    else:
        spec = ModelSpec(provider=str(route["provider"]), model=str(entry["model"]),
                         base_url=str(route["api_base_url"]), api_key_env=mr.EGRESS_PLACEHOLDER_ENV,
                         max_tokens=int(params.get("max_tokens", 4096)),
                         structured_outputs=bool(params.get("structured_outputs", False)),
                         registry_id=model_id, supports_prompt_caching=False,
                         supports_streaming=mr.entry_declares_capability(entry, "streaming"),
                         thinking_levels=thinking_levels, upstream_host=str(route["upstream_host"]))
    return spec, route


def resolve_agent_structured(name: str) -> dict[str, object]:
    """Resolve an agent CLI by registry id or agent group.

    An agent is a command-line agent on a subscription, not an API
    deployment, so there is no edge to probe and no fallback chain: a group
    yields its first ``active`` member in declared order, and a name that is
    not active (R4) or not in ``agent_registry`` raises. The answer says how
    to invoke the CLI and which kind of credential it signs in with; it never
    carries a credential value or a path to one. ``prompt`` names the channel
    (``model_registry.AgentRunsVia``): ``stdin``, or ``arg`` for a
    prompt the caller appends as the final argv item.
    """
    from . import model_registry as _mr

    reg_path = _find_registry()
    if not reg_path:
        raise FileNotFoundError("LLM_MODEL_REGISTRY.yaml not found")
    agents = _mr.load_agents(_mr.load_registry(reg_path))
    if name in agents.groups:
        members = [m for m in agents.groups[name]
                   if agents.agents[m]["status"] not in _mr.EXCLUDED_STATUSES]
        if not members:
            raise ValueError(f"agent group {name!r} has no active member")
        group, agent_id = name, members[0]
    elif name in agents.agents:
        group, agent_id = None, name
        status = agents.agents[name]["status"]
        if status in _mr.EXCLUDED_STATUSES:
            raise ValueError(
                f"agent {name!r} has status {status!r} and is not reachable (model-router-policy R4)"
            )
    else:
        raise ValueError(
            f"{name!r} is not an agent id or agent group. Agents: "
            f"{sorted(agents.agents)}; agent groups: {sorted(agents.groups)}"
        )
    row = agents.agents[agent_id]
    # Copy the row's declared descriptive fields by name from one allowlist,
    # so the answer can never grow a field the registry schema does not
    # define. Every value is registry metadata (a CLI name, a vendor, a kind
    # of sign-in); none is a credential, and the reader rejects extra fields.
    answer: dict[str, object] = {"kind": "agent", "registry_id": agent_id, "group": group}
    answer.update({field: row[field] for field in _mr.AGENT_ANSWER_FIELDS})
    answer.update({field: row["runs_via"][field] for field in ("argv", "prompt")})
    answer["argv"] = list(cast("list[str]", answer["argv"]))
    return answer


def agent_command(argv: Sequence[str], flags: Sequence[str]) -> list[str]:
    """The router's argv with the lane's flags, unchanged, right after ``exec``. Refused when
    the argv sets one of them itself, because one of the two would silently lose."""
    options = {f.partition("=")[0] for f in flags if f.startswith("-")}
    if "exec" not in argv or options & {a.partition("=")[0] for a in argv}:
        raise ValueError("lane argv has no exec subcommand or already sets one of the lane's flags")
    at = list(argv).index("exec") + 1
    return [*argv[:at], *flags, *argv[at:]]


def run_agent(name: str, prompt: str, *, cwd: Path | None = None,
              deadline_s: float = 300.0) -> "AgentResult":
    """Run a resolved subscription target as the calling lane user.

    Cursor is the supported execution family. Other agent kinds refuse rather
    than falling back to another provider or crossing a credential boundary.
    """
    from .cursor_runner import run_resolved

    return run_resolved(resolve_target(name), prompt, cwd=cwd, deadline_s=deadline_s)


def resolve_target(
    name: str,
    *,
    exec_context: str | None = None,
    wire: str = DEFAULT_WIRE,
    thinking: str | None = None,
) -> dict[str, object]:
    """One lookup for any caller: a paid plan, an API model id or group, or an agent CLI.

    A plan name (``agent_registry.plans``) is replaced by its target first,
    one hop, and the answer carries ``"plan"``. Then: ``{"kind": "agent",
    ...}`` from :func:`resolve_agent_structured` for an agent id or group;
    otherwise ``{"kind": "api", ...}`` wrapping :func:`resolve_group_structured`
    (a group), :func:`_native_egress_route`'s answer (an opted-in native
    egress model: a direct credit route, or a chat-wire provider), or
    :func:`resolve_model_structured` (any other model id). Names are disjoint
    (enforced on load), so the order is not a preference.

    *thinking* chooses one of a model's declared levels; every ``api`` answer
    carries ``thinking: {"level", "params"}``, the request-body fields to send
    (empty for ``default``; no level means the router's default,
    :func:`krepis.thinking.router_level`). An agent CLI or a group takes only
    ``default``.
    """
    from . import model_registry as _mr

    reg_path = _find_registry()
    if not reg_path:
        raise FileNotFoundError("LLM_MODEL_REGISTRY.yaml not found")
    registry = _mr.load_registry(reg_path)
    plan: str | None = None
    agents = _mr.load_agents(registry) if "agent_registry" in registry.doc else None
    if agents is not None and name in agents.plans:
        plan, name = name, agents.plans[name]
    answer: dict[str, object]
    if agents is not None and (name in agents.agents or name in agents.groups):
        if thinking not in (None, _th.DEFAULT):
            raise _th.ThinkingLevelError(
                "thinking_not_per_model",
                f"{name!r} is an agent CLI; thinking levels apply to API models only",
            )
        answer = resolve_agent_structured(name)
    elif name in registry.groups:
        info = cast("dict[str, object]", resolve_group_structured(name, exec_context=exec_context, wire=wire))
        answer = {"kind": "api", **_choose_thinking(dict(info), thinking, name=name)}
    elif registry.models.get(name, {}).get("native_egress") is True:
        _entry, route = _native_egress_route(name, exec_context=_resolve_exec_context(exec_context))
        answer = {"kind": "api", **_choose_thinking(dict(route), thinking, name=name)}
    else:
        info = cast("dict[str, object]", resolve_model_structured(
            name, exec_context=exec_context, wire=wire, thinking=thinking))
        answer = {"kind": "api", **info}
    if plan is not None:
        answer["plan"] = plan
    return answer


def list_plans() -> dict[str, dict[str, str]]:
    """Every paid plan with its target and kind, read from the registry only.

    No probe and no resolution: this is the static listing (the edge, the
    egress proxy and subscription quota are checked when a plan is resolved).
    """
    from . import model_registry as _mr

    reg_path = _find_registry()
    if not reg_path:
        raise FileNotFoundError("LLM_MODEL_REGISTRY.yaml not found")
    registry = _mr.load_registry(reg_path)
    if "agent_registry" not in registry.doc:
        return {}
    agents = _mr.load_agents(registry)
    return {
        plan: {"target": target,
               "kind": "agent" if target in agents.agents or target in agents.groups else "api"}
        for plan, target in agents.plans.items()
    }


def resolve_model_spec(
    model_id: str,
    *,
    exec_context: str | None = None,
    wire: str | None = None,
    max_tokens: int | None = None,
    structured_outputs: bool | None = None,
    thinking: str | None = None,
) -> tuple:
    """Resolve *model_id* and adapt it to a ``(ModelSpec, route)`` pair.

    The pinned-model sibling of :func:`resolve_group_spec`, for the call sites
    whose subject is a named model — a concordance or replay harness, a
    champion/challenger arm — rather than a capability tier.  The consumer
    states a REGISTRY ENTRY ID, where it runs and, only if it is not
    :class:`krepis.llm.LLMClient`, what wire format it speaks;
    provider, upstream slug, endpoint, credential and params all remain
    registry decisions resolved above it.

    Returns
    -------
    tuple
        ``(ModelSpec, route)`` — the same shape :func:`resolve_group_spec`
        returns, so a caller can hand either to :class:`krepis.llm.LLMClient`
        and read degradation from the route with :func:`route_is_degraded`.
        The spec carries the model's declared thinking levels and *thinking*,
        the chosen one; :class:`krepis.llm.LLMClient` sends its fields.
    """
    route = resolve_model_structured(
        model_id,
        exec_context=exec_context,
        wire=WIRE_OPENAI if wire is None else wire,  # a pinned model is always served by the router
        thinking=thinking,
    )
    spec = _route_to_spec(
        route,
        requested=f"model={model_id}",
        max_tokens=max_tokens,
        structured_outputs=structured_outputs,
    )
    return spec, route


# ── CLI ──────────────────────────────────────────────────────────────────

#: Fields a shell consumer needs to configure the Claude CLI environment, and
#: the ``KEY=`` name each is printed under by ``resolve-shell-env``. This is
#: the byte-identical contract five alpha-engine-config runners each carried
#: their own ``python3 -c`` heredoc to parse (alpha-engine-config-I7373/G16) —
#: one KREPIS-side derivation replaces five bash-side copies.
_SHELL_ENV_FIELDS: tuple[tuple[str, str], ...] = (
    ("model", "RESOLVED_MODEL"),
    ("route", "ROUTE"),
    ("provider", "PROVIDER"),
    ("api_base_url", "ANTHROPIC_BASE_URL"),
    ("deployment_id", "DEPLOYMENT_ID"),
    ("auth_token_type", "AUTH_TYPE"),
)


def _resolve_shell_env(argv: list[str]) -> None:
    """``resolve-shell-env <group>`` — print ``KEY=value`` lines for ``eval``.

    Replaces the ``python3 -m krepis.router resolve <group> --json`` call plus
    the contract-checking ``python3 -c`` heredoc that ``alert_drain_run.sh``,
    ``ci_watch_run.sh``, ``groom_run.sh``, ``overseer_run.sh`` and
    ``sf_watch_run.sh`` each carried as a byte-identical copy. One resolve,
    one contract check, one output format — in krepis, not relocated to a
    sixth bash copy.

    Exits nonzero with a stderr message on failure: unresolvable group (a
    :class:`ValueError`/:class:`FileNotFoundError` from resolution) or a
    resolved dict missing a required field (a contract mismatch — the
    alpha-engine-config-I4453 failure mode, where a missing field silently
    produced an empty environment instead of an aborted run). Prints nothing
    to stdout on failure, so a caller doing
    ``out="$(... resolve-shell-env ...)" || true; [ -z "$out" ]`` still
    detects the failure exactly as it did against the old heredoc.
    """
    if not argv:
        print(
            "Usage: python3 -m krepis.router resolve-shell-env <low|med|high|ultra> "
            "[--exec-context <ctx>] [--wire <fmt>]",
            file=sys.stderr,
        )
        sys.exit(1)
    group = argv[0]
    exec_context: str | None = None
    wire = DEFAULT_WIRE
    for i, arg in enumerate(argv):
        if arg == "--exec-context" and i + 1 < len(argv):
            exec_context = argv[i + 1]
        elif arg == "--wire" and i + 1 < len(argv):
            wire = argv[i + 1]

    info = resolve_group_structured(group, exec_context=exec_context, wire=wire)

    missing = [field for field, _ in _SHELL_ENV_FIELDS if field not in info]
    if missing:
        print(
            f"krepis.router resolve-shell-env: resolved JSON missing fields: {missing}",
            file=sys.stderr,
        )
        sys.exit(1)

    for field, key in _SHELL_ENV_FIELDS:
        value = info[field]
        # Values come from the registry (operator-controlled YAML) and the
        # router's own resolution, not free-form user input, but a bare
        # newline in one would still split into a second, unintended
        # `eval`-able line. Refuse rather than emit a shell statement no
        # caller wrote.
        if "\n" in str(value):
            print(
                f"krepis.router resolve-shell-env: field {field!r} contains a "
                f"newline, cannot be emitted as a shell KEY=value line",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"{key}={value}")


def _messages_cli(argv: list[str], stdin: str) -> int:
    """``messages <plan> [--exec-context C] [--reserve-microusd N] [--timeout S] [--check]``.

    ``--check`` sends nothing: it answers ``{"open": true}`` when the credit route is open above
    the reserve, and refuses (exit 3) otherwise.

    Reads ``{"messages", "max_tokens", "system"?, "tools"?, "tool_choice"?, "user_id"?,
    "trace_id"?}`` on stdin and prints :func:`krepis.credit_messages.send`'s answer. A certain
    refusal prints ``{"refused": <fixed reason>}`` and exits 3; a malformed request exits 2.
    """
    from . import credit_messages as cm

    if not argv or argv[0].startswith("--"):
        print("Usage: python3 -m krepis.router messages <plan> [--exec-context <ctx>] "
              "[--reserve-microusd <n>] [--timeout <s>] < request.json", file=sys.stderr)
        return 2
    options = {"--exec-context": None, "--reserve-microusd": "0", "--timeout": "600"}
    for i, arg in enumerate(argv[1:], start=1):
        if arg in options and i + 1 < len(argv):
            options[arg] = argv[i + 1]
    try:
        if "--check" in argv:
            route = resolve_target(argv[0], exec_context=options["--exec-context"], wire="anthropic")
            cm.check(route, reserve_microusd=int(str(options["--reserve-microusd"])),
                     timeout=float(str(options["--timeout"])))
            print(json.dumps({"open": True}))
            return 0
        parsed: object = json.loads(stdin)
        if not isinstance(parsed, dict):
            raise ValueError("request must be a JSON object")
        request = cast("dict[str, object]", parsed)
        messages, max_tokens = request["messages"], request["max_tokens"]
        system, tools, choice = request.get("system"), request.get("tools"), request.get("tool_choice")
        user_id, trace_id = request.get("user_id"), request.get("trace_id")
        if (not isinstance(messages, list) or type(max_tokens) is not int
                or not all(v is None or isinstance(v, str) for v in (system, user_id, trace_id))
                or not (tools is None or isinstance(tools, list)) or not (choice is None or isinstance(choice, dict))):
            raise ValueError("malformed messages request")
        route = resolve_target(argv[0], exec_context=options["--exec-context"], wire="anthropic")
        try:
            body = cm.build_request(route, cast("list[object]", messages), max_tokens=max_tokens,
                                    system=cast("str | None", system), tools=cast("list[object] | None", tools),
                                    tool_choice=cast("dict[str, object] | None", choice),
                                    user_id=cast("str | None", user_id))
        except ValueError:
            # Certain and nothing sent: a request that is not a conversation ending in a user turn.
            raise cm.CreditRefusal(f"request is not a user-ending conversation; {cm.NOTHING_SENT}") from None
        answer = cm.send(route, body, reserve_microusd=int(str(options["--reserve-microusd"])),
                         timeout=float(str(options["--timeout"])), trace_id=cast("str | None", trace_id))
    except cm.CreditRefusal as exc:
        print(json.dumps({"refused": exc.reason}))
        return 3
    except (KeyError, TypeError, ValueError) as exc:
        print(f"krepis.router messages: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(answer))
    return 0


def _agent_command_cli(argv: list[str]) -> int:
    """Print a resolved agent command with the caller's flags."""
    from argparse import ArgumentParser

    parser = ArgumentParser(prog="python3 -m krepis.router agent-command")
    _ = parser.add_argument("name")
    _ = parser.add_argument("--flag", action="append", default=[])
    args = parser.parse_args(argv)
    try:
        answer = resolve_target(cast(str, args.name))
        if answer["kind"] != "agent":
            raise ValueError("target is not an agent")
        command = agent_command(cast("Sequence[str]", answer["argv"]), cast("list[str]", args.flag))
        print(json.dumps({"registry_id": answer["registry_id"], "argv": command, "prompt": answer["prompt"]}))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        print("krepis.router agent-command: " + " ".join(str(exc).splitlines()), file=sys.stderr)
        return 2
    return 0


def _cli() -> None:
    """Entry point for ``python3 -m krepis.router``."""
    if len(sys.argv) < 2:
        print("Usage: python3 -m krepis.router <command> [args]", file=sys.stderr)
        print("  resolve <group> [--json]  — print first healthy model for group", file=sys.stderr)
        print("  resolve-shell-env <group> — print KEY=value lines for `eval` (shell consumers)", file=sys.stderr)
        print("  resolve-target <name>     — JSON for a plan, API model/group (kind api) or agent CLI (kind agent)", file=sys.stderr)
        print("  agent-command <name> [--flag F ...] — JSON for an agent's final argv and prompt channel", file=sys.stderr)
        print("  messages <plan>           — one Messages call on a native credit route (request JSON on stdin)", file=sys.stderr)
        print("  plans                     — list paid plans and the registry name serving each", file=sys.stderr)
        print("  groups                    — list all model groups", file=sys.stderr)
        print("  models                    — list all models in the Router", file=sys.stderr)
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "resolve-shell-env":
        _resolve_shell_env(sys.argv[2:])

    elif cmd == "agent-command":
        sys.exit(_agent_command_cli(sys.argv[2:]))

    elif cmd == "resolve-target":
        if len(sys.argv) < 3:
            print("Usage: python3 -m krepis.router resolve-target <model-id|group|agent-id|agent-group> "
                  "[--exec-context <ctx>] [--wire <fmt>] [--thinking <level>]", file=sys.stderr)
            sys.exit(1)
        target_context: str | None = None
        target_wire = DEFAULT_WIRE
        target_thinking: str | None = None
        for i, arg in enumerate(sys.argv):
            if arg == "--exec-context" and i + 1 < len(sys.argv):
                target_context = sys.argv[i + 1]
            elif arg == "--wire" and i + 1 < len(sys.argv):
                target_wire = sys.argv[i + 1]
            elif arg == "--thinking" and i + 1 < len(sys.argv):
                target_thinking = sys.argv[i + 1]
        print(json.dumps(resolve_target(sys.argv[2], exec_context=target_context, wire=target_wire,
                                        thinking=target_thinking)))

    elif cmd == "messages":
        sys.exit(_messages_cli(sys.argv[2:], "" if "--check" in sys.argv else sys.stdin.read()))

    elif cmd == "plans":
        print(json.dumps(list_plans(), indent=2, sort_keys=True))

    elif cmd == "resolve":
        if len(sys.argv) < 3:
            print("Usage: python3 -m krepis.router resolve <low|med|high|ultra> [--json] [--exec-context <ctx>] [--wire <fmt>]", file=sys.stderr)
            print(f"  --exec-context  one of {list(EXEC_CONTEXTS)} (default: $KREPIS_EXEC_CONTEXT, else {DEFAULT_EXEC_CONTEXT})", file=sys.stderr)
            print(f"  --wire          one of {list(WIRE_FORMATS)} (default: {DEFAULT_WIRE})", file=sys.stderr)
            sys.exit(1)
        group = sys.argv[2]
        want_json = "--json" in sys.argv
        exec_context: str | None = None
        wire = DEFAULT_WIRE
        for i, arg in enumerate(sys.argv):
            if arg == "--exclude-route":
                # Removed in 0.30.0. Exiting beats silently ignoring it: a
                # caller passing it believes it is narrowing the chain, and a
                # flag that is accepted-and-dropped resolves to something the
                # caller did not ask for.
                print("--exclude-route was removed in krepis 0.30.0. Declare --exec-context instead and let the registry's reachable_from decide (model-router-policy R28/R29).", file=sys.stderr)
                sys.exit(2)
            elif arg == "--exec-context" and i + 1 < len(sys.argv):
                exec_context = sys.argv[i + 1]
            elif arg == "--wire" and i + 1 < len(sys.argv):
                wire = sys.argv[i + 1]
        if want_json:
            info = _resolve_group_json(
                group,
                exec_context=exec_context,
                wire=wire,
            )
            print(json.dumps(info))
        else:
            model = resolve_group(group)
            print(model)

    elif cmd == "groups":
        # Groups are the model_group_alias keys — the fallbacks structure is
        # dual-keyed (group name + qualified primary name) and omits groups
        # without a fallback chain, so it is the wrong source for this list.
        router = get_router()
        for group_name in getattr(router, "model_group_alias", None) or {}:
            print(group_name)

    elif cmd == "models":
        router = get_router()
        for m in router.model_list:
            name = m["model_name"]
            upstream = _upstream_model(m["litellm_params"]["model"])
            print(f"{name} → {upstream}")

    else:
        print(f"Unknown command: {cmd}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    _cli()
