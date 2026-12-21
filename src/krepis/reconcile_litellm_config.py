"""Regenerate stale LiteLLM configuration and restart the running proxy.

Use --dry-run to report the action without applying it. CONFIG_DIR selects
the output directory, and GEN_PYTHON selects the generator's interpreter."""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

from krepis import check_router_config_provenance as prov
from krepis import model_registry

log = logging.getLogger(__name__)

DEFAULT_CONFIG_DIR = Path.cwd()
CONFIG_FILENAME = "litellm_config.generated.yaml"
REGENERATE_TIMEOUT = 30  # seconds

GEN_PYTHON = os.environ.get("GEN_PYTHON", sys.executable)


def _resolve_config_path() -> Path:
    """The config the RUNNING router is actually using."""
    env_dir = os.environ.get("CONFIG_DIR")
    if env_dir:
        return Path(env_dir) / CONFIG_FILENAME

    try:
        running = prov.find_running_config()
        log.info("using the running router's own config path: %s", running)
        return running
    except Exception as exc:  # noqa: BLE001 — bootstrap is a legitimate state
        log.info(
            "no running router to ask (%s: %s) — falling back to %s",
            type(exc).__name__,
            exc,
            DEFAULT_CONFIG_DIR,
        )
        return DEFAULT_CONFIG_DIR / CONFIG_FILENAME


def find_litellm_process() -> prov.RouterProcess | None:
    match = next(prov.running_routers("--port"), None)
    return match[0] if match else None


def _run_provenance_check(config_path: Path) -> int:
    """Run the provenance drift checker. Returns its exit code."""
    cmd = [
        sys.executable,
        "-m",
        "krepis.check_router_config_provenance",
        "--config",
        str(config_path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    except Exception as exc:
        log.error("provenance check could not run: %s", exc)
        return 2

    if res.returncode != 0:
        log.info("provenance check exit=%d: %s", res.returncode, res.stdout.strip())
    if res.stderr:
        log.warning("provenance check stderr: %s", res.stderr.strip())
    return res.returncode


def _registry_args() -> list[str]:
    """Inside a Git checkout, the generator's default: the committed registry, never local edits.

    An installed release holds the committed file and no repository, so there it reads the file.
    """
    registry = model_registry.find_registry(configured_only=True).absolute()
    in_checkout = any((parent / ".git").exists() for parent in (*registry.parents, *registry.resolve().parents))
    return [] if in_checkout else ["--working-tree"]


def regenerate_config() -> bool:
    """Regenerate the config to the durable path. Returns True on success."""
    config_dir = Path(os.environ.get("CONFIG_DIR", DEFAULT_CONFIG_DIR))
    config_dir.mkdir(parents=True, exist_ok=True)

    tmp_path = config_dir / f"{CONFIG_FILENAME}.tmp.{int(time.time())}"
    final_path = config_dir / CONFIG_FILENAME

    try:
        source = _registry_args()
    except OSError as exc:
        log.error("config regeneration failed: %s", exc)
        return False
    cmd = [GEN_PYTHON, "-m", "krepis.generate_litellm_proxy_config", *source]
    try:
        res = subprocess.run(
            cmd, capture_output=True, text=True, timeout=REGENERATE_TIMEOUT
        )
    except FileNotFoundError as exc:
        log.error(
            "declared krepis interpreter %r not found (%s) — the generator "
            "was never invoked. Set GEN_PYTHON or install the configured environment.",
            GEN_PYTHON,
            exc,
        )
        return False
    except Exception as exc:
        log.error("config regeneration failed: %s", exc)
        return False

    if res.returncode != 0:
        log.error(
            "config generator exited %d: %s",
            res.returncode,
            res.stderr.strip() or res.stdout.strip()[:200],
        )
        return False

    try:
        tmp_path.write_text(res.stdout)
        tmp_path.rename(final_path)
        log.info("config regenerated: %s (%d bytes)", final_path, len(res.stdout))
    except OSError as exc:
        log.error("config write failed: %s", exc)
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        return False

    _cleanup_old_tmp(config_dir)
    return True


def _cleanup_old_tmp(config_dir: Path) -> None:
    """Remove .tmp.* files older than 1 hour from the config directory."""
    import time as _time

    now = _time.time()
    for p in config_dir.glob(f"{CONFIG_FILENAME}.tmp.*"):
        try:
            age = now - p.stat().st_mtime
            if age > 3600:
                p.unlink()
                log.debug("cleaned up old tmp: %s", p.name)
        except OSError:
            pass


def restart_litellm(config_path: Path) -> bool:
    """Restart the running litellm process. Returns True on success."""
    try:
        process = find_litellm_process()
    except prov.ProvenanceError as exc:
        log.error("could not find the running router: %s", exc)
        return False
    if process is None:
        log.warning(
            "no running litellm process found to restart — config is ready at %s",
            config_path,
        )
        return True  # config is ready for next launch — not a failure

    log.info("restarting litellm (pid=%s) with config %s", process.pid, config_path)
    try:
        process.terminate()
    except Exception as exc:
        log.error("could not signal litellm pid %s: %s", process.pid, exc)
        return False

    for _ in range(15):
        time.sleep(1)
        replacement = find_litellm_process()
        if replacement is not None and replacement.pid != process.pid:
            log.info("litellm restarted (new pid=%s)", replacement.pid)
            return True
    log.warning("litellm did not restart within 15s — systemd may still be recovering")
    return True  # don't treat systemd recovery latency as failure


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [reconcile_litellm_config] %(message)s",
    )
    ap = argparse.ArgumentParser(
        description="Reconcile a running LiteLLM proxy configuration."
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="check only, do not regenerate or restart",
    )
    args = ap.parse_args(argv)

    config_path = _resolve_config_path()

    check_exit = _run_provenance_check(config_path)

    if check_exit == 0:
        log.info("config is fresh — no action needed")
        return 0

    if check_exit == 2:
        log.warning(
            "cannot determine freshness (exit=2): %s may need bootstrap", config_path
        )
        if not config_path.exists():
            log.info("no generated config exists — regenerating")
            if args.dry_run:
                log.info("DRY RUN: would regenerate config")
            elif regenerate_config():
                log.info("config regenerated from scratch")
                return 0
            else:
                return 1
        return 2

    if args.dry_run:
        log.info("DRY RUN: config is stale — would regenerate and restart")
        return 0

    log.info("config is STALE — regenerating")
    if not regenerate_config():
        return 1

    log.info("restarting litellm with new config")
    if not restart_litellm(config_path):
        return 1

    fresh_check = _run_provenance_check(config_path)
    if fresh_check == 0:
        log.info("reconcile complete — config is now fresh")
        return 0
    log.warning("reconcile finished but config is still stale (exit=%d)", fresh_check)
    return 1


if __name__ == "__main__":
    sys.exit(main())
