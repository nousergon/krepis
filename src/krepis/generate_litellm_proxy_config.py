"""Generate a LiteLLM config from an LLM model registry.

Set LLM_MODEL_REGISTRY_PATH to locate the registry. The CLI uses its committed
HEAD blob by default. Use --working-tree to validate local edits, or
--emit-opencode-models to write an OpenCode provider models map instead.

Set LITELLM_PROVIDER_RPM_PATH to a JSON file mapping provider names to default
requests per minute. A registry row's explicit rpm takes precedence.

Set LITELLM_PROXY_SETTINGS_PATH to a JSON object with any of
deployment_timeout, request_timeout, cooldown_time, default_rpm,
proxy_batch_write_at, and user_api_key_cache_ttl. Set proxy_budget_rescheduler_min_time and
proxy_budget_rescheduler_max_time together. All values are positive integers.
Omitted settings are left to LiteLLM."""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import os
import sys
from collections.abc import Callable, Generator, Iterable, Mapping
from pathlib import Path
from typing import cast

import krepis as _krepis
import yaml as _yaml  # serialisation of the OUTPUT only — the registry is never parsed here
from krepis import model_registry as _mr
from krepis.router import caching_flags

_MIN_ADMISSIBLE_TPM = _mr.MIN_ADMISSIBLE_TPM


_EXCLUDED_STATUSES = _mr.EXCLUDED_STATUSES


def _litellm_model(entry: _mr.RegistryEntryArg) -> str:
    """Build the litellm model string. Delegates to the single derivation."""
    return _mr.litellm_model(entry)


def _api_key_env(entry: _mr.RegistryEntryArg) -> str:
    """Resolve the ``os.environ/...`` key reference for litellm."""
    return _mr.api_key_for(entry, style="reference")


def _extra_body(entry: _mr.RegistryEntryArg) -> _mr.RegistryMapping | None:
    """Extract reasoning → extra_body, plus OpenRouter provider pinning."""
    return _mr.extra_body(entry)


def _rpm_tpm(
    entry: _mr.RegistryEntryArg,
    provider_rpm: Mapping[str, int],
    default_rpm: int | None,
) -> tuple[int | None, int | None]:
    """Return (rpm, tpm) for an entry."""
    provider = entry.get("provider", "")
    rpm = entry.get("rpm", provider_rpm.get(provider, default_rpm))
    tpm = _mr.declared_tpm(entry, _MIN_ADMISSIBLE_TPM)
    return cast("int | None", rpm), tpm


def provider_rpm_config() -> tuple[dict[str, int], str | None]:
    """Load provider defaults and fingerprint the bytes used to derive them."""
    path = os.environ.get("LITELLM_PROVIDER_RPM_PATH")
    if not path:
        return {}, None
    raw = Path(path).read_bytes()
    data: object = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("provider RPM file must contain a JSON object")
    defaults: dict[str, int] = {}
    for provider, rpm in cast("dict[object, object]", data).items():
        if not isinstance(provider, str) or type(rpm) is not int or rpm <= 0:
            raise ValueError(
                "provider RPM defaults require string keys and positive integers"
            )
        defaults[provider] = rpm
    return defaults, hashlib.sha256(raw).hexdigest()


_SCHEDULER_MIN = "proxy_budget_rescheduler_min_time"
_SCHEDULER_MAX = "proxy_budget_rescheduler_max_time"
_GENERAL_TIMING_KEYS = (
    _SCHEDULER_MIN,
    _SCHEDULER_MAX,
    "proxy_batch_write_at",
    "user_api_key_cache_ttl",
)
_PROXY_SETTINGS = (
    *_GENERAL_TIMING_KEYS,
    "deployment_timeout",
    "request_timeout",
    "cooldown_time",
    "default_rpm",
)

# A provider refusing the router's own key (401) must not cool the deployment:
# otherwise every later call gets 429 "No deployments available" until the
# cooldown expires. With a policy present LiteLLM takes its allowed-fails branch
# for errors it does not name, where the router's allowed_fails applies instead
# of the single-deployment safety net; keep that at zero so a rate-limited or
# failing multi-model group is still set aside immediately.
_ALLOWED_FAILS_POLICY = {
    "AuthenticationErrorAllowedFails": 1_000_000,
    "NotFoundErrorAllowedFails": 0,
}
_ALLOWED_FAILS = 0


def proxy_settings_config() -> tuple[dict[str, int], str | None]:
    """Load and fingerprint caller-owned LiteLLM settings."""
    path = os.environ.get("LITELLM_PROXY_SETTINGS_PATH")
    if not path:
        return {}, None

    raw = Path(path).read_bytes()
    data: object = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("proxy settings file must contain a JSON object")

    settings: dict[str, int] = {}
    for key, value in cast("dict[str, object]", data).items():
        if key not in _PROXY_SETTINGS or type(value) is not int or value <= 0:
            raise ValueError(
                f"invalid proxy setting {key!r}: expected a supported key with a positive integer"
            )
        settings[key] = value

    if (_SCHEDULER_MIN in settings) != (_SCHEDULER_MAX in settings):
        raise ValueError(
            "proxy budget rescheduler minimum and maximum must be set together"
        )
    if (
        _SCHEDULER_MIN in settings
        and settings[_SCHEDULER_MAX] < settings[_SCHEDULER_MIN]
    ):
        raise ValueError(
            "proxy budget rescheduler maximum must be at least the minimum"
        )

    return settings, hashlib.sha256(raw).hexdigest()


def _krepis_module_digest() -> str | None:
    """sha256 of the krepis module that derives the config, or None."""

    try:
        source = Path(_mr.__file__)
        return hashlib.sha256(source.read_bytes()).hexdigest()
    except Exception as exc:  # noqa: BLE001
        print(
            f"warning: krepis.model_registry digest unavailable: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return None


class RegistryNotCommittedError(RuntimeError):
    """The committed registry blob could not be read."""


def committed_registry_blob(registry_path: Path) -> tuple[bytes, str]:
    """Return ``(committed bytes at HEAD, git SHA)`` for *registry_path*."""
    import subprocess

    directory = str(registry_path.parent)

    def _git(*args: str) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            ["git", "-C", directory, *args],  # noqa: S607 — git from PATH
            capture_output=True,
            timeout=10,
            check=False,
        )

    top = _git("rev-parse", "--show-toplevel")
    if top.returncode != 0:
        raise RegistryNotCommittedError(
            f"{registry_path} is not inside a git work tree, so there is no "
            f"committed blob to read. Pass --working-tree to generate from "
            f"the bytes on disk, accepting that they are mutable."
        )
    root = Path(top.stdout.decode().strip())

    head = _git("rev-parse", "HEAD")
    if head.returncode != 0:
        raise RegistryNotCommittedError(
            f"cannot resolve HEAD in {root}: "
            f"{head.stderr.decode().strip() or 'git rev-parse failed'}"
        )
    git_sha = head.stdout.decode().strip()

    rel = registry_path.resolve().relative_to(root.resolve())
    show = _git("show", f"HEAD:{rel.as_posix()}")
    if show.returncode != 0:
        raise RegistryNotCommittedError(
            f"{rel.as_posix()} is not present in HEAD of {root} "
            f"({show.stderr.decode().strip() or 'git show failed'}). A registry "
            f"that has never been committed has no production form; commit it, "
            f"or pass --working-tree for deliberate pre-commit validation."
        )
    return show.stdout, git_sha


@contextlib.contextmanager
def materialised_committed_registry(
    registry_path: Path,
) -> Generator[tuple[Path, str], None, None]:
    """Yield ``(path to a temp file holding HEAD's bytes, git SHA)``."""
    import tempfile

    raw, git_sha = committed_registry_blob(registry_path)
    with tempfile.TemporaryDirectory(prefix="llm-registry-head-") as tmpdir:
        materialised = Path(tmpdir) / registry_path.name
        materialised.write_bytes(raw)
        yield materialised, git_sha


def working_tree_differs(registry_path: Path) -> bool:
    """True when the on-disk registry differs from its committed blob."""
    try:
        committed, _ = committed_registry_blob(registry_path)
    except RegistryNotCommittedError:
        return False
    try:
        return registry_path.read_bytes() != committed
    except OSError:
        return False


def registry_provenance(
    registry_path: Path,
    *,
    canonical_path: Path | None = None,
    git_sha: str | None = None,
    registry_source: str = "working-tree",
) -> dict[str, str | int | None]:
    """Identify the exact registry content this config was derived from."""
    import subprocess

    raw = registry_path.read_bytes()
    stamped_path = canonical_path if canonical_path is not None else registry_path
    prov: dict[str, str | int | None] = {
        "registry_path": str(stamped_path),
        "registry_source": registry_source,
        "registry_sha256": hashlib.sha256(raw).hexdigest(),
        "registry_bytes": len(raw),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "krepis_version": getattr(_krepis, "__version__", None),
        "krepis_model_registry_sha256": _krepis_module_digest(),
        "git_sha": git_sha,
    }
    if git_sha is not None:
        return prov
    try:
        res = subprocess.run(
            ["git", "-C", str(stamped_path.parent), "rev-parse", "HEAD"],  # noqa: S607 — git from PATH
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode == 0:
            prov["git_sha"] = res.stdout.strip()
    except Exception as exc:  # noqa: BLE001
        print(
            f"warning: git SHA unavailable for {stamped_path}: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
    return prov


CAPABILITY_NAME_INFIX = "cap"


def capability_group_name(group: str, capabilities: Iterable[str]) -> str:
    """The wire name for *group* narrowed to *capabilities*."""
    caps = "-".join(sorted(capabilities))
    return f"{group}-{CAPABILITY_NAME_INFIX}-{caps}"


def capability_subsets() -> list[tuple[str, ...]]:
    """Every non-empty subset of :data:`ROUTABLE_CAPABILITIES`, sorted."""
    caps = tuple(sorted(_mr.ROUTABLE_CAPABILITIES))
    out: list[tuple[str, ...]] = []
    for r in range(1, len(caps) + 1):
        out.extend(itertools.combinations(caps, r))
    return out


_UpstreamLookup = Callable[[_mr.RegistryEntryArg], "tuple[str, str | None] | None"]


def _params_for(
    entry: _mr.RegistryEntryArg,
    *,
    upstream: tuple[str, str | None] | None,
    provider_rpm: Mapping[str, int],
    proxy_settings: Mapping[str, int],
) -> dict[str, object]:
    """This surface's rendering of one registry entry."""
    params: dict[str, object] = {
        "model": _litellm_model(entry),
        "api_key": _api_key_env(entry),
    }

    route = entry.get("route", "")
    api_base = entry.get("api_base")
    if api_base:
        params["api_base"] = api_base

    if upstream:
        params.update(api_base=upstream[0], api_key=f"os.environ/{upstream[1]}")
    elif route == "egress_proxy":
        upstream_host = entry.get("upstream_host")
        if upstream_host:
            params["extra_headers"] = {"X-Upstream-Host": upstream_host}

    entry_params = cast("_mr.RegistryMapping", entry.get("params") or {})
    if "max_tokens" in entry_params:
        params["max_tokens"] = entry_params["max_tokens"]

    eb = _extra_body(entry)
    if eb:
        params["extra_body"] = eb

    rpm, tpm = _rpm_tpm(entry, provider_rpm, proxy_settings.get("default_rpm"))
    if rpm is not None:
        params["rpm"] = rpm
    if tpm is not None:
        params["tpm"] = tpm
    if "deployment_timeout" in proxy_settings:
        params["timeout"] = proxy_settings["deployment_timeout"]

    if entry.get("provider") == "anthropic" and caching_flags(entry)[0]:
        # Anthropic caches only what a request marks. LiteLLM marks for every caller, beside a caller's own marks and
        # never more than the four that Anthropic takes. When a caller leaves one free, a chat completion spends it on
        # the last message, and a call to /v1/messages on the system prompt: that caller marks its last message itself.
        params["cache_control_injection_points"] = [
            {"location": "message", "index": -1}, {"location": "message", "role": "system"}]

    params.update(_mr.litellm_prices(entry))
    return params


class _ModelList:
    """The entries, names, fallbacks and aliases that make up the proxy config."""

    def __init__(self) -> None:
        self.model_list: list[dict[str, object]] = []
        self.seen_names: set[str] = set()
        self.fallbacks: list[dict[str, list[str]]] = []
        self.group_aliases: dict[str, str] = {}

    def add(self, name: str, params: dict[str, object]) -> None:
        """Append the entry for *name*, unless that name has been added already."""
        if name not in self.seen_names:
            self.model_list.append({"model_name": name, "litellm_params": params})
            self.seen_names.add(name)


def _live_members(
    group_name: str,
    group_ids: list[str],
    models: Mapping[str, _mr.RegistryEntryArg],
    live_models: Mapping[str, _mr.RegistryEntryArg],
) -> list[str]:
    """Return *group_ids* that are live, warning about each one that is not."""
    live_group_ids: list[str] = []
    for mid in group_ids:
        if mid in live_models:
            live_group_ids.append(mid)
        elif mid in models:
            print(
                f"Warning: model {mid!r} in group {group_name!r} is "
                f"status={models[mid].get('status')} — excluded from the "
                "generated config",
                file=sys.stderr,
            )
        else:
            print(
                f"Warning: model {mid!r} in group {group_name!r} not found",
                file=sys.stderr,
            )
    return live_group_ids


def _add_capability_entries(
    out: _ModelList,
    group_name: str,
    live_group_ids: list[str],
    capable_by_capability: Mapping[str, list[str]],
    live_models: Mapping[str, _mr.RegistryEntryArg],
    provider_rpm: Mapping[str, int],
    proxy_settings: Mapping[str, int],
    upstream: _UpstreamLookup,
) -> None:
    """Add the capability-subset entry and fallback chain of one group."""
    for caps in capability_subsets():
        capable = [
            mid
            for mid in live_group_ids
            if all(mid in capable_by_capability[c] for c in caps)
        ]
        if not capable:
            continue
        cap_name = capability_group_name(group_name, caps)
        if cap_name not in out.seen_names:
            model_list = out.model_list
            model_list.append(
                {
                    "model_name": cap_name,
                    "litellm_params": _params_for(
                        live_models[capable[0]],
                        upstream=upstream(live_models[capable[0]]),
                        provider_rpm=provider_rpm,
                        proxy_settings=proxy_settings,
                    ),
                }
            )
            out.seen_names.add(cap_name)
        cap_chain = [m for m in capable[1:] if m in out.seen_names]
        if cap_chain:
            out.fallbacks.append({cap_name: cap_chain})


def _add_legacy_entries(
    out: _ModelList,
    group_name: str,
    capable_by_capability: Mapping[str, list[str]],
    live_models: Mapping[str, _mr.RegistryEntryArg],
    provider_rpm: Mapping[str, int],
    proxy_settings: Mapping[str, int],
    upstream: _UpstreamLookup,
) -> None:
    """Add the legacy ``group-model`` entry and chain for each capability."""
    for capability in _mr.ROUTABLE_CAPABILITIES:
        capable = capable_by_capability[capability]
        if not capable:
            continue
        legacy_name = f"{group_name}-{capable[0]}"
        if legacy_name == out.group_aliases.get(group_name):
            continue
        if legacy_name not in out.seen_names:
            primary = live_models[capable[0]]
            out.model_list.append(
                {
                    "model_name": legacy_name,
                    "litellm_params": _params_for(
                        primary,
                        upstream=upstream(primary),
                        provider_rpm=provider_rpm,
                        proxy_settings=proxy_settings,
                    ),
                }
            )
            out.seen_names.add(legacy_name)
        legacy_chain = [m for m in capable[1:] if m in out.seen_names]
        existing = next((f for f in out.fallbacks if legacy_name in f), None)
        if existing is None:
            if legacy_chain:
                out.fallbacks.append({legacy_name: legacy_chain})
        else:
            keep = set(legacy_chain)
            existing[legacy_name] = [m for m in existing[legacy_name] if m in keep]


def _add_group(
    out: _ModelList,
    group_name: str,
    live_group_ids: list[str],
    capable_by_capability: dict[str, list[str]],
    live_models: Mapping[str, _mr.RegistryEntryArg],
    provider_rpm: Mapping[str, int],
    proxy_settings: Mapping[str, int],
    upstream: _UpstreamLookup,
) -> None:
    """Add one group's qualified primary, fallbacks, capability and legacy entries."""
    fallback_chain: list[str] = []

    for i, mid in enumerate(live_group_ids):
        entry = live_models[mid]

        if i == 0:
            params = _params_for(
                entry,
                upstream=upstream(entry),
                provider_rpm=provider_rpm,
                proxy_settings=proxy_settings,
            )

            qualified_primary = f"{group_name}-{mid}"
            out.add(qualified_primary, params)
            out.group_aliases[group_name] = qualified_primary
        else:
            if mid in out.seen_names:
                fallback_chain.append(mid)

    if fallback_chain and group_name in out.group_aliases:
        out.fallbacks.append({group_name: fallback_chain})
        out.fallbacks.append({out.group_aliases[group_name]: fallback_chain})

    _add_capability_entries(
        out,
        group_name,
        live_group_ids,
        capable_by_capability,
        live_models,
        provider_rpm,
        proxy_settings,
        upstream,
    )

    _add_legacy_entries(
        out,
        group_name,
        capable_by_capability,
        live_models,
        provider_rpm,
        proxy_settings,
        upstream,
    )


def generate(
    registry_path: Path | None = None,
    *,
    canonical_path: Path | None = None,
    git_sha: str | None = None,
    registry_source: str = "working-tree",
    upstreams: Mapping[str, tuple[str, str | None]] | None = None,
) -> dict[str, object]:
    """Read the registry and return a complete LiteLLM proxy config dict.

    *upstreams* gives, by ``upstream_host``, the address that litellm calls itself and the variable with
    its key. With no variable, the host's models are left out. The egress proxy serves every other host."""
    registry = _mr.load_registry(registry_path)
    registry_path = registry.path

    def _upstream(entry: _mr.RegistryEntryArg) -> tuple[str, str | None] | None:
        return (upstreams or {}).get(entry.get("upstream_host", "")) if entry.get("route") == "egress_proxy" else None

    for row in registry.models.values():
        if (upstream := _upstream(row)) and upstream[1] is None:
            row["status"] = "unavailable"  # so every group and fallback leaves it out

    groups: dict[str, list[str]] = registry.groups
    models = registry.models
    provider_rpm, provider_rpm_sha256 = provider_rpm_config()
    proxy_settings, proxy_settings_sha256 = proxy_settings_config()

    out = _ModelList()

    live_models = registry.live_models_for("api")

    for mid in live_models:
        entry = live_models[mid]
        out.add(
            mid,
            _params_for(
                entry,
                upstream=_upstream(entry),
                provider_rpm=provider_rpm,
                proxy_settings=proxy_settings,
            ),
        )

    for group_name, group_ids in groups.items():
        live_group_ids = _live_members(group_name, group_ids, models, live_models)

        if not live_group_ids:
            print(
                f"Warning: group {group_name!r} has no live members — "
                "no alias generated",
                file=sys.stderr,
            )
            continue

        capable_by_capability: dict[str, list[str]] = {
            cap: registry.live_group_ids(group_name, requires=(cap,))
            for cap in _mr.ROUTABLE_CAPABILITIES
        }

        _add_group(
            out,
            group_name,
            live_group_ids,
            capable_by_capability,
            live_models,
            provider_rpm,
            proxy_settings,
            _upstream,
        )

    model_list = out.model_list
    fallbacks = out.fallbacks
    group_aliases = out.group_aliases

    stamp = registry_provenance(
        registry_path,
        canonical_path=canonical_path,
        git_sha=git_sha,
        registry_source=registry_source,
    )
    if provider_rpm_sha256 is not None:
        stamp["provider_rpm_sha256"] = provider_rpm_sha256
    if proxy_settings_sha256 is not None:
        stamp["proxy_settings_sha256"] = proxy_settings_sha256

    config: dict[str, object] = {
        "general_settings": {
            "master_key": "os.environ/LITELLM_MASTER_KEY",
            **{
                key: proxy_settings[key]
                for key in _GENERAL_TIMING_KEYS
                if key in proxy_settings
            },
            "database_url": "os.environ/DATABASE_URL",
            "x_registry_provenance": stamp,
        },
        "model_list": model_list,
        "router_settings": {
            "fallbacks": fallbacks,
            "model_group_alias": group_aliases,
            **(
                {"cooldown_time": proxy_settings["cooldown_time"]}
                if "cooldown_time" in proxy_settings
                else {}
            ),
            "num_retries": 0,
            "routing_strategy": "usage-based-routing",
            "enable_pre_call_checks": True,
            "allowed_fails": _ALLOWED_FAILS,
            "allowed_fails_policy": dict(_ALLOWED_FAILS_POLICY),
        },
        "litellm_settings": {
            **(
                {"request_timeout": proxy_settings["request_timeout"]}
                if "request_timeout" in proxy_settings
                else {}
            ),
            "use_chat_completions_url_for_anthropic_messages": True,
            "drop_params": True,
            "set_verbose": False,
            "store_model_in_db": False,
            "success_callback": [],
            "failure_callback": [],
        },
    }
    return config


_GROUP_LABELS = {
    "low": "low — cheapest (mechanical)",
    "med": "med — standard reasoning",
    "high": "high — frontier judgment",
    "ultra": "ultra — maximum capability",
}


def generate_opencode_models(
    registry_path: Path | None = None,
) -> dict[str, dict[str, str | bool]]:
    """Return the `models` map for opencode.jsonc's `litellm` provider."""
    registry = _mr.load_registry(registry_path)

    groups: dict[str, list[str]] = registry.groups
    models = registry.live_models_for("api")

    out: dict[str, dict[str, str | bool]] = {}

    for group in groups:
        if not registry.live_group_ids(group, transport="api"):
            continue
        out[group] = {
            "name": _GROUP_LABELS.get(group, group),
            "tool_call": True,
            "reasoning": True,
        }

    for mid, entry in models.items():
        if entry.get("status") in _EXCLUDED_STATUSES:
            continue
        model: dict[str, str | bool] = {
            "name": entry.get("name", mid),
            "tool_call": True,
        }
        params = cast("_mr.RegistryMapping", entry.get("params") or {})
        if params.get("reasoning"):
            model["reasoning"] = True
        out[mid] = model

    return out


def _resolve_cli_registry(
    working_tree: bool,
) -> tuple[contextlib.AbstractContextManager[tuple[Path, str | None]], Path, str]:
    """Return ``(path to consume, canonical path, git SHA or None, source)``."""
    canonical = _mr.find_registry()
    if working_tree:
        return contextlib.nullcontext((canonical, None)), canonical, "working-tree"
    return materialised_committed_registry(canonical), canonical, "committed-head"


def main() -> None:
    """Entry point — read registry, write proxy config YAML to stdout."""
    if "--help" in sys.argv or "-h" in sys.argv:
        print(__doc__)
        sys.exit(0)

    working_tree = "--working-tree" in sys.argv

    if "--emit-opencode-models" in sys.argv:
        import json as _json

        try:
            ctx, _canonical, _source = _resolve_cli_registry(working_tree)
            with ctx as (consumed, _git_sha):
                print(_json.dumps(generate_opencode_models(consumed), indent=2))
        except (FileNotFoundError, RegistryNotCommittedError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            sys.exit(1)
        return

    try:
        ctx, canonical, source = _resolve_cli_registry(working_tree)
        if not working_tree and working_tree_differs(canonical):
            print(
                f"warning: {canonical} has uncommitted changes; generating from "
                f"the committed HEAD blob and IGNORING them. Pass --working-tree "
                f"to generate from the bytes on disk.",  # unchanged message
                file=sys.stderr,
            )
        with ctx as (consumed, git_sha):
            config = generate(
                consumed,
                canonical_path=canonical,
                git_sha=git_sha,
                registry_source=source,
            )
    except (OSError, ValueError, RegistryNotCommittedError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    _yaml.dump(
        config,
        sys.stdout,
        default_flow_style=False,
        allow_unicode=True,
        sort_keys=False,
        width=120,
    )


if __name__ == "__main__":
    main()
