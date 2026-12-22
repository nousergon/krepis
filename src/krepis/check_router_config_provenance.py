"""Detect stale inputs to a running LiteLLM proxy configuration.

Use --config to check a specific file or --auto to discover it from the
running LiteLLM process. Set LLM_MODEL_REGISTRY_PATH to the registry.
Exit status 0 means fresh, 1 means stale, and 2 means indeterminate."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Callable, Iterable, Iterator, Protocol, cast

from krepis import generate_litellm_proxy_config, model_registry


class ProvenanceError(RuntimeError):
    """The check could not run — distinct from a config being stale."""


class RouterProcess(Protocol):
    @property
    def pid(self) -> int: ...

    @property
    def info(self) -> dict[str, object]: ...

    def terminate(self) -> None: ...


def _processes() -> Iterable[RouterProcess]:
    try:
        psutil = import_module("psutil")
    except ImportError as exc:
        raise ProvenanceError(
            "process discovery requires krepis[router-tools]"
        ) from exc
    process_iter = cast(
        "Callable[[list[str]], Iterable[RouterProcess]]", psutil.process_iter
    )
    return process_iter(["cmdline"])


def running_routers(flag: str) -> Iterator[tuple[RouterProcess, list[str]]]:
    """Find running LiteLLM CLI processes whose argv contains the given flag."""
    try:
        for process in _processes():
            argv = cast("list[str]", process.info.get("cmdline") or [])
            if flag in argv and any(Path(arg).name == "litellm" for arg in argv[:3]):
                yield process, argv
    except ProvenanceError:
        raise
    except Exception as exc:
        raise ProvenanceError(f"could not list processes: {exc}") from exc


def find_running_config() -> Path:
    """Read the config path from the argv of the running LiteLLM process."""
    for _, argv in running_routers("--config"):
        offset = argv.index("--config") + 1
        if offset < len(argv):
            return Path(argv[offset])
    raise ProvenanceError(
        "no running 'litellm --config ...' process found — is the router up?"
    )


def read_stamp(config_path: Path) -> dict[str, str | int | None]:
    import yaml

    if not config_path.is_file():
        raise ProvenanceError(f"config not found: {config_path}")
    try:
        doc = yaml.safe_load(config_path.read_text())
    except Exception as exc:  # noqa: BLE001
        raise ProvenanceError(f"config is not parseable YAML: {exc}") from exc

    settings = cast("dict[str, object]", doc).get("general_settings") if isinstance(doc, dict) else None
    stamp = cast("dict[str, object]", settings).get("x_registry_provenance") if isinstance(settings, dict) else None
    if not isinstance(stamp, dict) or not stamp:
        raise ProvenanceError(
            f"{config_path} carries no x_registry_provenance stamp — it predates "
            "provenance stamping, so staleness cannot be determined. Restart the "
            "router to regenerate with a stamped config."
        )
    return cast("dict[str, str | int | None]", stamp)


GENERATOR_PATH = Path(__file__).resolve().parent / "generate_litellm_proxy_config.py"


def _live_krepis() -> tuple[str | None, str | None]:
    """(version, sha256 of krepis.model_registry) as importable RIGHT NOW."""
    try:
        import krepis
        from krepis import model_registry
    except Exception:  # noqa: BLE001
        return None, None
    version = getattr(krepis, "__version__", None)
    try:
        digest = hashlib.sha256(Path(model_registry.__file__).read_bytes()).hexdigest()
    except Exception:  # noqa: BLE001
        digest = None
    return version, digest


def compare(
    config_path: Path, registry_path: Path, generator_path: Path = GENERATOR_PATH
) -> dict[str, object]:
    """Is the running config what the CURRENT inputs would produce?"""
    stamp = read_stamp(config_path)

    registry_source = stamp.get("registry_source", "working-tree")
    if registry_source == "committed-head":
        try:
            live_bytes, _sha = generate_litellm_proxy_config.committed_registry_blob(
                registry_path
            )
        except Exception as exc:  # noqa: BLE001
            print(
                f"warning: cannot read the committed registry blob for "
                f"{registry_path} ({type(exc).__name__}: {exc}); comparing "
                f"against the working tree, which may report a false drift",
                file=sys.stderr,
            )
            live_bytes = registry_path.read_bytes()
    else:
        live_bytes = registry_path.read_bytes()

    live_registry = hashlib.sha256(live_bytes).hexdigest()
    registry_stale = stamp.get("registry_sha256") != live_registry

    stamped_generator = stamp.get("generator_sha256")
    live_generator = None
    generator_stale = False
    if generator_path.is_file():
        live_generator = hashlib.sha256(generator_path.read_bytes()).hexdigest()
        if stamped_generator is not None:
            generator_stale = stamped_generator != live_generator

    stamped_krepis_version = stamp.get("krepis_version")
    stamped_krepis_digest = stamp.get("krepis_model_registry_sha256")
    live_krepis_version, live_krepis_digest = _live_krepis()
    krepis_stale = False
    if stamped_krepis_digest is not None and live_krepis_digest is not None:
        krepis_stale = stamped_krepis_digest != live_krepis_digest
    elif stamped_krepis_version is not None and live_krepis_version is not None:
        krepis_stale = stamped_krepis_version != live_krepis_version

    try:
        _, live_provider_rpm = generate_litellm_proxy_config.provider_rpm_config()
    except (OSError, ValueError) as exc:
        raise ProvenanceError(f"could not read provider RPM defaults: {exc}") from exc
    stamped_provider_rpm = stamp.get("provider_rpm_sha256")
    provider_rpm_stale = stamped_provider_rpm != live_provider_rpm
    try:
        _, live_proxy_settings = generate_litellm_proxy_config.proxy_settings_config()
    except (OSError, ValueError) as exc:
        raise ProvenanceError(f"could not read proxy settings: {exc}") from exc
    stamped_proxy_settings = stamp.get("proxy_settings_sha256")
    proxy_settings_stale = stamped_proxy_settings != live_proxy_settings
    result: dict[str, object] = {
        "config": str(config_path),
        "registry": str(registry_path),
        "generator": str(generator_path),
        "config_registry_sha256": stamp.get("registry_sha256"),
        "live_registry_sha256": live_registry,
        "config_generator_sha256": stamped_generator,
        "live_generator_sha256": live_generator,
        "config_git_sha": stamp.get("git_sha"),
        "config_krepis_version": stamped_krepis_version,
        "live_krepis_version": live_krepis_version,
        "config_krepis_model_registry_sha256": stamped_krepis_digest,
        "live_krepis_model_registry_sha256": live_krepis_digest,
        "registry_stale": registry_stale,
        "generator_stale": generator_stale,
        "krepis_stale": krepis_stale,
        "generator_provenance_unknown": stamped_generator is None,
        "krepis_provenance_unknown": stamped_krepis_digest is None
        and stamped_krepis_version is None,
        "stale": registry_stale
        or generator_stale
        or krepis_stale
        or provider_rpm_stale
        or proxy_settings_stale,
    }
    if stamped_provider_rpm is not None or live_provider_rpm is not None:
        result.update(
            config_provider_rpm_sha256=stamped_provider_rpm,
            live_provider_rpm_sha256=live_provider_rpm,
            provider_rpm_stale=provider_rpm_stale,
        )
    if stamped_proxy_settings is not None or live_proxy_settings is not None:
        result.update(
            config_proxy_settings_sha256=stamped_proxy_settings,
            live_proxy_settings_sha256=live_proxy_settings,
            proxy_settings_stale=proxy_settings_stale,
        )
    return result


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Detect stale inputs to a running LiteLLM proxy configuration."
    )
    ap.add_argument("--config", type=Path, help="path to the running generated config")
    ap.add_argument(
        "--auto",
        action="store_true",
        help="discover the config from the running litellm process",
    )
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args()

    try:
        config_path = args.config if args.config else find_running_config()
        registry_path = model_registry.find_registry(configured_only=True)
        result = compare(config_path, registry_path)
    except (OSError, ProvenanceError) as exc:
        print(f"PROVENANCE CHECK COULD NOT RUN: {exc}", file=sys.stderr)
        sys.exit(2)

    if args.as_json:
        print(json.dumps(result, indent=2))
    elif result["stale"]:
        which: list[str] = []
        if result["registry_stale"]:
            which.append("REGISTRY")
        if result["generator_stale"]:
            which.append("GENERATOR")
        if result["krepis_stale"]:
            which.append("KREPIS")
        if result.get("provider_rpm_stale"):
            which.append("PROVIDER RPM")
        if result.get("proxy_settings_stale"):
            which.append("PROXY SETTINGS")
        print(
            f"STALE ({' + '.join(which)}) — the router is serving a config "
            f"that the current inputs would no longer produce.\n"
            f"  config    : {result['config']}\n"
            f"  registry  : built from {result['config_registry_sha256']}\n"
            f"              live      {result['live_registry_sha256']}\n"
            f"  generator : built from {result['config_generator_sha256']}\n"
            f"              live      {result['live_generator_sha256']}\n"
            f"  krepis    : built from {result['config_krepis_version']} "
            f"({str(result['config_krepis_model_registry_sha256'] or 'no digest')[:16]}…)\n"
            f"              live      {result['live_krepis_version']} "
            f"({str(result['live_krepis_model_registry_sha256'] or 'no digest')[:16]}…)\n"
            f"  config git SHA {result['config_git_sha']}\n"
            f"Restart the router to regenerate."
        )
    elif result["generator_provenance_unknown"]:
        print(
            f"OK (registry only) — running config matches the live registry "
            f"(sha256 {str(result['live_registry_sha256'])[:16]}…), but it carries "
            f"no generator_sha256, so generator drift cannot be determined. "
            f"Restart the router once to stamp it."
        )
    elif result["krepis_provenance_unknown"]:
        print(
            "OK (registry + generator) — running config matches both, but it "
            "carries no krepis provenance, so a derivation change inside "
            "krepis cannot be determined. Restart the router once to stamp it."
        )
    else:
        print(
            f"OK — running config matches the live registry, generator and krepis "
            f"(registry sha256 {str(result['live_registry_sha256'])[:16]}…, "
            f"generator sha256 {str(result['live_generator_sha256'])[:16]}…, "
            f"krepis {result['live_krepis_version']})"
        )

    sys.exit(1 if result["stale"] else 0)


if __name__ == "__main__":
    main()
