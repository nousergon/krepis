"""Unit tests for shared logging setup."""

from __future__ import annotations

import json
import logging
import os
import sys
from unittest import mock

import pytest

from krepis.logging import (
    JSONFormatter,
    SecretsRedactingFilter,
    redact_secrets,
    _seed_flow_doctor_secrets,
    get_flow_doctor,
    guard_entrypoint,
    monitor_handler,
    setup_logging,
)
from krepis.session_dlp import MADE_UP_SECRET


@pytest.fixture(autouse=True)
def _reset_root_logger():
    """Every test starts with a clean root logger."""
    yield
    logging.getLogger().handlers.clear()
    # Reset the module-level singleton so tests don't bleed state.
    import krepis.logging as m
    m._fd_instance = None
    m._alert_handler = None


# ── JSONFormatter ────────────────────────────────────────────────────────


def test_json_formatter_basic():
    fmt = JSONFormatter()
    record = logging.LogRecord(
        name="test", level=logging.INFO, pathname=__file__,
        lineno=1, msg="hello %s", args=("world",), exc_info=None,
    )
    out = json.loads(fmt.format(record))
    assert out["level"] == "INFO"
    assert out["msg"] == "hello world"
    assert "ts" in out


def test_json_formatter_with_exception():
    fmt = JSONFormatter()
    try:
        raise ValueError("boom")
    except ValueError:
        import sys
        record = logging.LogRecord(
            name="test", level=logging.ERROR, pathname=__file__,
            lineno=1, msg="failed", args=(), exc_info=sys.exc_info(),
        )
    out = json.loads(fmt.format(record))
    assert "exc" in out
    assert "ValueError" in out["exc"]


def test_json_formatter_with_ctx():
    fmt = JSONFormatter()
    record = logging.LogRecord(
        name="test", level=logging.INFO, pathname=__file__,
        lineno=1, msg="hi", args=(), exc_info=None,
    )
    record.ctx = {"ticker": "SPY", "qty": 10}
    out = json.loads(fmt.format(record))
    assert out["ctx"] == {"ticker": "SPY", "qty": 10}


# ── setup_logging ────────────────────────────────────────────────────────


def test_setup_logging_text_mode_default(monkeypatch):
    monkeypatch.delenv("ALPHA_ENGINE_JSON_LOGS", raising=False)
    monkeypatch.delenv("FLOW_DOCTOR_ENABLED", raising=False)
    setup_logging("test")
    root = logging.getLogger()
    assert len(root.handlers) == 1
    assert not isinstance(root.handlers[0].formatter, JSONFormatter)


def test_setup_logging_json_mode(monkeypatch):
    monkeypatch.setenv("ALPHA_ENGINE_JSON_LOGS", "1")
    monkeypatch.delenv("FLOW_DOCTOR_ENABLED", raising=False)
    setup_logging("test")
    root = logging.getLogger()
    assert isinstance(root.handlers[0].formatter, JSONFormatter)


def test_setup_logging_clears_existing_handlers(monkeypatch):
    """setup_logging replaces whatever handlers were previously attached
    (pytest's LogCaptureHandler, other loggers, etc.) with exactly one
    fresh StreamHandler."""
    monkeypatch.delenv("FLOW_DOCTOR_ENABLED", raising=False)
    root = logging.getLogger()
    root.addHandler(logging.StreamHandler())
    root.addHandler(logging.StreamHandler())
    setup_logging("test")
    assert len(root.handlers) == 1
    assert isinstance(root.handlers[0], logging.StreamHandler)


# ── Flow Doctor attach ───────────────────────────────────────────────────


def test_flow_doctor_disabled_by_default(monkeypatch):
    monkeypatch.delenv("FLOW_DOCTOR_ENABLED", raising=False)
    setup_logging("test")
    assert get_flow_doctor() is None


def test_flow_doctor_enabled_without_yaml_raises(monkeypatch):
    monkeypatch.setenv("FLOW_DOCTOR_ENABLED", "1")
    with pytest.raises(RuntimeError, match="not given a flow_doctor_yaml path"):
        setup_logging("test")


def test_flow_doctor_enabled_missing_yaml_file_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("FLOW_DOCTOR_ENABLED", "1")
    missing = tmp_path / "nope.yaml"
    # Even if flow_doctor is installed, the missing yaml must raise before
    # we try to init. Test that path.
    fake_module = mock.Mock()
    fake_module.init = mock.Mock(return_value=mock.Mock())
    fake_module.FlowDoctorHandler = mock.Mock(return_value=logging.NullHandler())
    with mock.patch.dict("sys.modules", {"flow_doctor": fake_module}):
        with pytest.raises(RuntimeError, match="flow-doctor config not found"):
            setup_logging("test", flow_doctor_yaml=str(missing))


def test_flow_doctor_enabled_missing_package_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("FLOW_DOCTOR_ENABLED", "1")
    yaml_path = tmp_path / "flow-doctor.yaml"
    yaml_path.write_text("flow_name: test\n")
    # Simulate flow_doctor not installed.
    with mock.patch.dict("sys.modules", {"flow_doctor": None}):
        with pytest.raises(RuntimeError, match="flow-doctor is not installed"):
            setup_logging("test", flow_doctor_yaml=str(yaml_path))


def test_flow_doctor_enabled_happy_path(monkeypatch, tmp_path):
    monkeypatch.setenv("FLOW_DOCTOR_ENABLED", "1")
    yaml_path = tmp_path / "flow-doctor.yaml"
    yaml_path.write_text("flow_name: test\n")

    fake_instance = mock.Mock()
    fake_module = mock.Mock()
    # flow-doctor 0.6.0+: lib prefers FlowDoctor.from_config() over the
    # removed init() free function (see logging._attach_flow_doctor).
    fake_module.FlowDoctor.from_config = mock.Mock(return_value=fake_instance)
    fake_module.FlowDoctorHandler = mock.Mock(return_value=logging.NullHandler())

    with mock.patch.dict("sys.modules", {"flow_doctor": fake_module}):
        setup_logging("test", flow_doctor_yaml=str(yaml_path))

    assert get_flow_doctor() is fake_instance
    # 0.58.0: from_config receives strict= (True here — FLOW_DOCTOR_ENABLED=1 is
    # an explicit opt-in, so a misconfig should fail loud).
    # flow_name is passed explicitly as None when the caller did not set it:
    # load_config drops None kwargs, so the yaml's own flow_name stands.
    fake_module.FlowDoctor.from_config.assert_called_once_with(
        config_path=str(yaml_path), strict=True, flow_name=None
    )
    # No exclude_patterns passed → kwarg must be absent so we don't
    # silently override the FlowDoctorHandler default.
    _, kwargs = fake_module.FlowDoctorHandler.call_args
    assert "exclude_patterns" not in kwargs


def test_flow_doctor_exclude_patterns_forwarded(monkeypatch, tmp_path):
    """exclude_patterns reaches FlowDoctorHandler unchanged. Consumers use it
    to suppress alerts that are known to be benign.
    """
    monkeypatch.setenv("FLOW_DOCTOR_ENABLED", "1")
    yaml_path = tmp_path / "flow-doctor.yaml"
    yaml_path.write_text("flow_name: test\n")

    fake_module = mock.Mock()
    fake_module.init = mock.Mock(return_value=mock.Mock())
    fake_module.FlowDoctorHandler = mock.Mock(return_value=logging.NullHandler())

    patterns = [r"Error 10197", r"benign warning"]
    with mock.patch.dict("sys.modules", {"flow_doctor": fake_module}):
        setup_logging("test", flow_doctor_yaml=str(yaml_path), exclude_patterns=patterns)

    _, kwargs = fake_module.FlowDoctorHandler.call_args
    assert kwargs.get("exclude_patterns") == patterns


def test_flow_doctor_empty_exclude_patterns_not_forwarded(monkeypatch, tmp_path):
    """Empty/None exclude_patterns must not set the kwarg — preserves
    the FlowDoctorHandler default rather than forcing it to ``[]``."""
    monkeypatch.setenv("FLOW_DOCTOR_ENABLED", "1")
    yaml_path = tmp_path / "flow-doctor.yaml"
    yaml_path.write_text("flow_name: test\n")

    fake_module = mock.Mock()
    fake_module.init = mock.Mock(return_value=mock.Mock())
    fake_module.FlowDoctorHandler = mock.Mock(return_value=logging.NullHandler())

    with mock.patch.dict("sys.modules", {"flow_doctor": fake_module}):
        setup_logging("test", flow_doctor_yaml=str(yaml_path), exclude_patterns=[])

    _, kwargs = fake_module.FlowDoctorHandler.call_args
    assert "exclude_patterns" not in kwargs


# ── _seed_flow_doctor_secrets ────────────────────────────────────────────

_FD_YAML = (
    "flow_name: test\n"
    "email:\n"
    "  sender: ${EMAIL_SENDER}\n"
    "  recipients: ${EMAIL_RECIPIENTS}\n"
    "  password: ${GMAIL_APP_PASSWORD}\n"
    "github:\n"
    "  token: ${FLOW_DOCTOR_GITHUB_TOKEN}\n"
)

_FD_VARS = (
    "EMAIL_SENDER",
    "EMAIL_RECIPIENTS",
    "GMAIL_APP_PASSWORD",
    "FLOW_DOCTOR_GITHUB_TOKEN",
)


@pytest.fixture
def _clean_fd_env():
    """Remove the flow-doctor vars before the test and after, so a
    direct ``os.environ[var] = ...`` write by the seed can't leak.
    Also resets the secrets per-process cache + SSM-unavailable latch
    so a real get_secret call in a sibling test can't bleed in."""
    import krepis.secrets as _secrets

    _secrets.clear_cache()
    saved = {k: os.environ.pop(k, None) for k in _FD_VARS}
    yield
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    _secrets.clear_cache()


@pytest.fixture
def _patch_get_secret(monkeypatch):
    """Patch ``get_secret`` on the *imported* secrets module object.

    The seed helper resolves it via ``from krepis.secrets
    import get_secret`` at call time. A string-path
    ``monkeypatch.setattr("krepis.secrets.get_secret", …)``
    can resolve a *different* module object than the one in
    ``sys.modules`` (installed copy vs. ``PYTHONPATH=src`` worktree),
    so the patch silently misses and the real SSM-backed get_secret
    runs. Patching the already-imported module object is identity-safe.
    """
    import krepis.secrets as _secrets

    def _apply(fn):
        monkeypatch.setattr(_secrets, "get_secret", fn)

    return _apply


def test_seed_derives_var_set_from_yaml_and_seeds_unset(
    _patch_get_secret, tmp_path, _clean_fd_env
):
    """Every ${VAR} in the yaml is resolved via get_secret and seeded.

    The var set is read from the yaml itself — not a hardcoded list —
    so a yaml-added secret can't silently re-open the env gap.
    """
    yaml_path = tmp_path / "flow-doctor.yaml"
    yaml_path.write_text(_FD_YAML)

    seen: list[str] = []

    def fake_get_secret(name, *, required=True, default=None):
        seen.append(name)
        return f"resolved-{name}"

    _patch_get_secret(fake_get_secret)
    _seed_flow_doctor_secrets(str(yaml_path))

    assert sorted(seen) == sorted(_FD_VARS)
    for var in _FD_VARS:
        assert os.environ[var] == f"resolved-{var}"


def test_seed_preset_env_var_wins(_patch_get_secret, tmp_path, _clean_fd_env, monkeypatch):
    """Local dev (not deployed): an already-set env var wins and the
    backend is never touched for it."""
    monkeypatch.delenv("ALPHA_ENGINE_DEPLOYED", raising=False)
    monkeypatch.delenv("AWS_LAMBDA_FUNCTION_NAME", raising=False)
    yaml_path = tmp_path / "flow-doctor.yaml"
    yaml_path.write_text(_FD_YAML)
    os.environ["EMAIL_SENDER"] = "preset@example.com"

    _patch_get_secret(
        lambda name, **kw: pytest.fail(f"get_secret({name}) called for preset var")
        if name == "EMAIL_SENDER" else "resolved"
    )
    _seed_flow_doctor_secrets(str(yaml_path))

    assert os.environ["EMAIL_SENDER"] == "preset@example.com"


def test_seed_deployed_ssm_overwrites_stale_env(
    _patch_get_secret, tmp_path, _clean_fd_env, monkeypatch
):
    """Deployed: SSM is authoritative. A stale value from the environment
    (e.g. a rotated token) is overwritten with the live SSM value."""
    monkeypatch.setenv("ALPHA_ENGINE_DEPLOYED", "1")
    yaml_path = tmp_path / "flow-doctor.yaml"
    yaml_path.write_text(_FD_YAML)
    os.environ["FLOW_DOCTOR_GITHUB_TOKEN"] = "stale-from-dotenv"

    _patch_get_secret(
        lambda name, **kw: "fresh-from-ssm"
        if name == "FLOW_DOCTOR_GITHUB_TOKEN" else "resolved"
    )
    _seed_flow_doctor_secrets(str(yaml_path))

    assert os.environ["FLOW_DOCTOR_GITHUB_TOKEN"] == "fresh-from-ssm"


def test_seed_deployed_ssm_miss_keeps_existing(
    _patch_get_secret, tmp_path, _clean_fd_env, monkeypatch
):
    """Deployed but SSM resolves nothing: the existing sourced value is
    left untouched (graceful SSM-miss fallback, not blanked)."""
    monkeypatch.setenv("ALPHA_ENGINE_DEPLOYED", "1")
    yaml_path = tmp_path / "flow-doctor.yaml"
    yaml_path.write_text(_FD_YAML)
    os.environ["FLOW_DOCTOR_GITHUB_TOKEN"] = "sourced-value"

    _patch_get_secret(lambda name, **kw: None)
    _seed_flow_doctor_secrets(str(yaml_path))

    assert os.environ["FLOW_DOCTOR_GITHUB_TOKEN"] == "sourced-value"


def test_seed_unresolvable_secret_left_unset(_patch_get_secret, tmp_path, _clean_fd_env):
    """get_secret → None leaves the var unset so flow-doctor's own
    ConfigError fires loudly."""
    yaml_path = tmp_path / "flow-doctor.yaml"
    yaml_path.write_text(_FD_YAML)

    _patch_get_secret(lambda name, **kw: None)
    _seed_flow_doctor_secrets(str(yaml_path))

    for var in _FD_VARS:
        assert var not in os.environ


def test_seed_backend_exception_swallowed_var_left_unset(
    _patch_get_secret, tmp_path, caplog, _clean_fd_env
):
    """A secrets-backend hiccup is logged at WARNING and the var is
    left unset — never blocks logging setup, never masked with ''."""
    yaml_path = tmp_path / "flow-doctor.yaml"
    yaml_path.write_text(_FD_YAML)

    def boom(name, **kw):
        raise RuntimeError("ssm unreachable")

    _patch_get_secret(boom)
    with caplog.at_level(logging.WARNING):
        _seed_flow_doctor_secrets(str(yaml_path))

    for var in _FD_VARS:
        assert var not in os.environ
    assert "flow-doctor secret seed" in caplog.text


def test_seed_missing_yaml_is_noop(_patch_get_secret, tmp_path):
    """An unreadable yaml is a no-op here — _attach_flow_doctor's
    os.path.exists guard reports it with a clearer message."""
    _patch_get_secret(
        lambda name, **kw: pytest.fail("get_secret must not run for missing yaml")
    )
    _seed_flow_doctor_secrets(str(tmp_path / "nope.yaml"))


def test_seed_runs_before_flow_doctor_init(
    monkeypatch, _patch_get_secret, tmp_path, _clean_fd_env
):
    """Integration: the seed populates os.environ *before*
    FlowDoctor.from_config() reads it."""
    monkeypatch.setenv("FLOW_DOCTOR_ENABLED", "1")
    yaml_path = tmp_path / "flow-doctor.yaml"
    yaml_path.write_text(_FD_YAML)

    _patch_get_secret(lambda name, **kw: f"resolved-{name}")

    env_at_init: dict[str, str] = {}

    def capturing_from_config(*, config_path, strict=True, flow_name=None):
        env_at_init.update({v: os.environ.get(v) for v in _FD_VARS})
        return mock.Mock()

    fake_module = mock.Mock()
    # 0.6.0+ path: lib reads the yaml via FlowDoctor.from_config().
    fake_module.FlowDoctor.from_config = mock.Mock(side_effect=capturing_from_config)
    fake_module.FlowDoctorHandler = mock.Mock(return_value=logging.NullHandler())

    with mock.patch.dict("sys.modules", {"flow_doctor": fake_module}):
        setup_logging("test", flow_doctor_yaml=str(yaml_path))

    for var in _FD_VARS:
        assert env_at_init[var] == f"resolved-{var}"


# ── flow_name: the alert names the COMPONENT, not the repo ───────────────


def _fake_flow_doctor_module():
    fake_module = mock.Mock()
    fake_module.FlowDoctor.from_config = mock.Mock(return_value=mock.Mock())
    fake_module.FlowDoctorHandler = mock.Mock(return_value=logging.NullHandler())
    return fake_module


def test_flow_name_overrides_the_yaml(monkeypatch, tmp_path):
    """A `flow-doctor.yaml` is owned per REPO; an alert is about a COMPONENT.

    Without an override every component's alert carries the repo-wide
    `flow_name`, and the reader looks in the wrong logs. `load_config` merges
    inline kwargs over the file, so the override is a pass-through, not a
    re-implementation.
    """
    monkeypatch.setenv("FLOW_DOCTOR_ENABLED", "1")
    yaml_path = tmp_path / "flow-doctor.yaml"
    yaml_path.write_text("flow_name: research-lambda\n")

    fake_module = _fake_flow_doctor_module()
    with mock.patch.dict("sys.modules", {"flow_doctor": fake_module}):
        setup_logging(
            "thinktank",
            flow_doctor_yaml=str(yaml_path),
            flow_name="thinktank-spot",
        )

    fake_module.FlowDoctor.from_config.assert_called_once_with(
        config_path=str(yaml_path), strict=True, flow_name="thinktank-spot"
    )


def test_flow_name_unset_leaves_the_yaml_authoritative(monkeypatch, tmp_path):
    """Every existing caller must be unaffected. None is forwarded rather
    than omitted because `load_config` already drops None kwargs — asserting
    the explicit None pins that contract instead of leaving it implied."""
    monkeypatch.setenv("FLOW_DOCTOR_ENABLED", "1")
    yaml_path = tmp_path / "flow-doctor.yaml"
    yaml_path.write_text("flow_name: research-lambda\n")

    fake_module = _fake_flow_doctor_module()
    with mock.patch.dict("sys.modules", {"flow_doctor": fake_module}):
        setup_logging("thinktank", flow_doctor_yaml=str(yaml_path))

    _, kwargs = fake_module.FlowDoctor.from_config.call_args
    assert kwargs["flow_name"] is None


def test_flow_name_does_not_change_the_log_prefix(monkeypatch, tmp_path, capsys):
    """`name` and `flow_name` are separate knobs: one is the stdout prefix,
    the other is what the alert is filed under. Coupling them would make a
    caller unable to fix its alert label without also rewriting its logs."""
    monkeypatch.setenv("FLOW_DOCTOR_ENABLED", "1")
    yaml_path = tmp_path / "flow-doctor.yaml"
    yaml_path.write_text("flow_name: research-lambda\n")

    fake_module = _fake_flow_doctor_module()
    with mock.patch.dict("sys.modules", {"flow_doctor": fake_module}):
        setup_logging(
            "thinktank",
            flow_doctor_yaml=str(yaml_path),
            flow_name="thinktank-spot",
        )
    logging.getLogger().warning("hello")

    assert "[thinktank]" in capsys.readouterr().err


# ── SecretsRedactingFilter ────────────────────────────────────────────────


class _CapturingHandler(logging.Handler):
    """Test helper that captures emitted messages."""

    def __init__(self):
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def _run_through_filter(message: str, *args) -> str:
    """Pipe a single log record through SecretsRedactingFilter + capture."""
    logger = logging.getLogger("_redaction_test")
    logger.handlers.clear()
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    handler = _CapturingHandler()
    handler.addFilter(SecretsRedactingFilter())
    logger.addHandler(handler)
    logger.warning(message, *args)
    return handler.messages[-1]


def test_redacts_fmp_apikey_in_url():
    msg = (
        "FMP grades-consensus failed for APO: 402 "
        "https://financialmodelingprep.com/stable/grades-consensus?"
        "apikey=1vR8poht91Y6snXRwZdGaAUgqGAalagf&symbol=APO"
    )
    out = _run_through_filter(msg)
    assert "1vR8poht91Y6snXRwZdGaAUgqGAalagf" not in out
    assert "<REDACTED>" in out
    assert "&symbol=APO" in out  # post-key URL params preserved


def test_redacts_apikey_in_args_substitution():
    """logger.warning('...%s', key) — redact AFTER format-string interp."""
    msg = "FMP failed: %s"
    url = "https://api.com/x?apikey=1vR8poht91Y6snXRwZdGaAUgqGAalagf"
    out = _run_through_filter(msg, url)
    assert "1vR8poht91Y6snXRwZdGaAUgqGAalagf" not in out
    assert "<REDACTED>" in out


def test_redacts_camelcase_apikey_in_url():
    """A provider can spell the parameter ``apiKey``, and a page URL can carry
    the key twice. Both occurrences must go."""
    fake = "FAKEpolygonKEY0123456789abcdefXY"
    msg = (
        "429 Client Error: Too Many Requests for url: "
        f"https://api.polygon.io/v3/reference/dividends?cursor=abc&apiKey={fake}"
        f"&APIKEY={fake}&limit=1000"
    )
    out = _run_through_filter(msg)
    assert fake not in out
    assert out.count("<REDACTED>") == 2
    assert "&limit=1000" in out


def test_redacts_aws_access_key_id():
    msg = "AWS credential AKIAIOSFODNN7EXAMPLE in env"
    out = _run_through_filter(msg)
    assert "AKIAIOSFODNN7EXAMPLE" not in out
    assert "<AWS_ACCESS_KEY_REDACTED>" in out


def test_redacts_anthropic_api_key():
    out = _run_through_filter(f"Anthropic call failed with key {MADE_UP_SECRET}")
    assert MADE_UP_SECRET not in out
    assert "<ANTHROPIC_KEY_REDACTED>" in out


def test_redacts_openai_style_key():
    msg = "OpenAI key sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
    out = _run_through_filter(msg)
    assert "sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789" not in out
    assert "<OPENAI_KEY_REDACTED>" in out


def test_redacts_bearer_token():
    msg = "Authorization: Bearer abc123def456ghi789jkl012"
    out = _run_through_filter(msg)
    assert "abc123def456ghi789jkl012" not in out
    assert "<REDACTED>" in out


def test_redacts_github_pat_classic_and_fine_grained():
    classic = _run_through_filter("Token: ghp_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789ab")
    assert "ghp_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789ab" not in classic
    assert "<GITHUB_TOKEN_REDACTED>" in classic
    fg = _run_through_filter("Token: github_pat_11ABCDEFG0AbCdEfGhIjKlMnOpQrStUv")
    assert "github_pat_11ABCDEFG0AbCdEfGhIjKlMnOpQrStUv" not in fg
    assert "<GITHUB_TOKEN_REDACTED>" in fg


def test_short_token_below_floor_not_redacted():
    """A ?apikey=abc value below the 16-char floor is NOT redacted —
    false-positive avoidance for short ID-like tokens."""
    out = _run_through_filter("Request: https://api.com/x?apikey=shortkey&y=1")
    assert "shortkey" in out  # under length floor
    assert "<REDACTED>" not in out


def test_no_match_is_unchanged():
    msg = "Normal log line with no secrets"
    out = _run_through_filter(msg)
    assert out == msg


def test_filter_never_raises_on_malformed_record():
    """A filter that crashes is worse than one that no-ops — verify the
    catch-all swallows exceptions silently."""
    f = SecretsRedactingFilter()
    # Synthesise a record whose getMessage will raise — args mismatch.
    record = logging.LogRecord(
        name="test", level=logging.INFO, pathname=__file__, lineno=1,
        msg="%s %s %s", args=("only-one-arg",), exc_info=None,
    )
    # Should not raise; should return True (record passes through).
    assert f.filter(record) is True


def test_per_record_opt_out_via_no_redact_attr():
    f = SecretsRedactingFilter()
    msg = "apikey=1vR8poht91Y6snXRwZdGaAUgqGAalagf"
    record = logging.LogRecord(
        name="test", level=logging.INFO, pathname=__file__, lineno=1,
        msg=msg, args=(), exc_info=None,
    )
    record.no_redact = True
    f.filter(record)
    # Unmodified since opt-out flag was set
    assert record.getMessage() == msg


def test_setup_logging_attaches_filter_by_default(monkeypatch):
    monkeypatch.delenv("ALPHA_ENGINE_DISABLE_LOG_REDACTION", raising=False)
    setup_logging("test")
    root = logging.getLogger()
    assert len(root.handlers) == 1
    handler = root.handlers[0]
    assert any(
        isinstance(f, SecretsRedactingFilter) for f in handler.filters
    ), "SecretsRedactingFilter must be attached by default"


def test_setup_logging_opt_out_via_env_var(monkeypatch):
    monkeypatch.setenv("ALPHA_ENGINE_DISABLE_LOG_REDACTION", "1")
    setup_logging("test")
    root = logging.getLogger()
    handler = root.handlers[0]
    assert not any(
        isinstance(f, SecretsRedactingFilter) for f in handler.filters
    ), "Filter must NOT be attached when ALPHA_ENGINE_DISABLE_LOG_REDACTION=1"


def test_end_to_end_setup_logging_redacts_emitted_message(monkeypatch, capsys):
    monkeypatch.delenv("ALPHA_ENGINE_DISABLE_LOG_REDACTION", raising=False)
    setup_logging("test")
    logging.getLogger().warning(
        "FMP failed: https://x.com/?apikey=1vR8poht91Y6snXRwZdGaAUgqGAalagf"
    )
    captured = capsys.readouterr()
    assert "1vR8poht91Y6snXRwZdGaAUgqGAalagf" not in (captured.out + captured.err)
    assert "<REDACTED>" in (captured.out + captured.err)


_KEY = "a1" * 12
_BOT = "bot123456789:" + "Ab_-9" * 7


def _fail_with_a_key() -> None:
    try:
        raise RuntimeError(f"GET https://host.example/x?apiKey={_KEY}")
    except RuntimeError as error:
        raise ValueError(f"no answer from /{_BOT}/sendMessage") from error


@pytest.mark.parametrize("json_logs", ["0", "1"])
def test_a_secret_in_a_traceback_is_not_logged(monkeypatch, capsys, json_logs):
    monkeypatch.delenv("ALPHA_ENGINE_DISABLE_LOG_REDACTION", raising=False)
    monkeypatch.setenv("ALPHA_ENGINE_JSON_LOGS", json_logs)
    setup_logging("test")
    later = mock.Mock(level=logging.ERROR)
    logging.getLogger().addHandler(later)
    try:
        _fail_with_a_key()
    except ValueError:
        logging.getLogger("a").exception("failed", stack_info=True)
    text = capsys.readouterr().err
    assert _KEY not in text and _BOT not in text
    assert "apiKey=<REDACTED>" in text and "bot<TELEGRAM_TOKEN_REDACTED>/sendMessage" in text
    assert "RuntimeError" in text and "in _fail_with_a_key" in text
    assert later.handle.call_args.args[0].exc_info[0] is ValueError  # a later handler still has the error itself


def test_a_secret_in_the_extra_fields_is_not_logged(monkeypatch, capsys):
    monkeypatch.delenv("ALPHA_ENGINE_DISABLE_LOG_REDACTION", raising=False)
    monkeypatch.setenv("ALPHA_ENGINE_JSON_LOGS", "1")
    setup_logging("test")
    url = f"https://host.example/x?apiKey={_KEY}"
    logging.getLogger("a").warning("asked", extra={"ctx": {"url": url, "tries": [url, {"error": RuntimeError(url)}],
                                                           "n": 3, "ok": True, "none": None, "share": 0.5}})
    clean = "https://host.example/x?apiKey=<REDACTED>"
    assert json.loads(capsys.readouterr().err)["ctx"] == {
        "url": clean, "tries": [clean, {"error": clean}], "n": 3, "ok": True, "none": None, "share": 0.5}


@pytest.mark.parametrize("json_logs", ["0", "1"])
def test_a_secret_in_a_traceback_from_another_process_is_not_logged(monkeypatch, capsys, json_logs):
    monkeypatch.delenv("ALPHA_ENGINE_DISABLE_LOG_REDACTION", raising=False)
    monkeypatch.setenv("ALPHA_ENGINE_JSON_LOGS", json_logs)
    setup_logging("test")
    # As a SocketHandler sends it: the text of the traceback, without the error itself.
    logging.getLogger().handle(logging.makeLogRecord({"levelno": logging.ERROR, "msg": "failed", "exc_text": f"E: {_BOT}"}))
    text = capsys.readouterr().err
    assert _BOT not in text and "E: bot<TELEGRAM_TOKEN_REDACTED>" in text


def test_an_empty_cached_traceback_is_replaced_by_the_cleaned_one():
    try:
        _fail_with_a_key()
    except ValueError:
        record = logging.makeLogRecord({"msg": "failed", "exc_text": "", "exc_info": sys.exc_info()})
    SecretsRedactingFilter().filter(record)
    for formatter in (JSONFormatter(), logging.Formatter()):
        assert _KEY not in formatter.format(record) and "in _fail_with_a_key" in formatter.format(record)


@pytest.mark.parametrize("before", ["", "TELEGRAM_BOT_TOKEN:", "token=", "/bot"])
def test_a_bot_token_is_cleaned_wherever_it_stands(before):
    assert _BOT[3:] not in redact_secrets(f"{before}{_BOT[3:]} is it")


@pytest.mark.parametrize("token", [_BOT[3:], "abc+def/ghi==", "eyJ.a-b_c.d"])
def test_a_bearer_token_goes_as_a_whole(token):
    assert redact_secrets(f'"Authorization: Bearer {token}", next') == '"Authorization: Bearer <REDACTED>", next'


def test_two_keys_that_differ_only_in_their_secret_are_both_logged(monkeypatch, capsys):
    monkeypatch.delenv("ALPHA_ENGINE_DISABLE_LOG_REDACTION", raising=False)
    monkeypatch.setenv("ALPHA_ENGINE_JSON_LOGS", "1")
    setup_logging("test")
    url = "https://host.example/x?apiKey="
    logging.getLogger("a").warning("asked", extra={"ctx": {url + _KEY: 1, url + _KEY[::-1]: 2, url + "<REDACTED>": 3}})
    assert json.loads(capsys.readouterr().err)["ctx"] == {
        url + "<REDACTED>": 1, url + "<REDACTED> (2)": 2, url + "<REDACTED> (3)": 3}


def test_a_time_a_port_and_a_commit_are_no_bot_token():
    text = "12:30:45 127.0.0.1:8980 12345678:short 1234567890:" + "a" * 40
    assert redact_secrets(text) == text


# ── alert_source ─────────────────────────────────────────────────────────


@pytest.fixture
def published(monkeypatch):
    """What a deployed process with an alert source publishes."""
    monkeypatch.setenv("ALPHA_ENGINE_DEPLOYED", "1")
    monkeypatch.delenv("FLOW_DOCTOR_ENABLED", raising=False)
    with mock.patch("krepis.alerts.publish") as publish:
        setup_logging("job", alert_source="my-job", exclude_patterns=["not worth it"])
        yield publish.call_args_list


def test_error_record_reaches_the_alert_path_once(published):
    log = logging.getLogger("app")
    log.warning("only a warning")
    log.error("this is not worth it")
    logging.getLogger("krepis.alerts").error("a channel failed")
    assert published == []
    log.error("no price for %s, key %s", "X", "AKIA" + "A" * 16)
    log.critical("down")
    first, second = published
    assert first.args == ("no price for X, key <AWS_ACCESS_KEY_REDACTED>",)
    assert first.kwargs | {"dedup_key": ""} == {
        "severity": "error", "source": "my-job", "dedup_key": "", "parse_mode": None, "raise_on_total_failure": False}
    assert second.kwargs["severity"] == "critical"


def test_failing_publish_does_not_reach_the_caller_or_recurse(published, capsys):
    def publish(*_, **__):
        logging.getLogger("botocore").error("no answer")
        raise OSError("no route")

    with mock.patch("krepis.alerts.publish", side_effect=publish) as failing:
        logging.getLogger("app").error("first")
        logging.getLogger("app").error("second")
    assert failing.call_count == 2
    assert "no route" in capsys.readouterr().err


@pytest.mark.parametrize("logged", [False, True], ids=["raised", "logged-and-raised"])
@pytest.mark.parametrize("decorated", [False, True], ids=["guard", "decorator"])
def test_uncaught_exception_is_published_and_raised(published, decorated, logged):
    def fails():
        try:
            raise ValueError("a" * 3000 + " end")
        except ValueError:
            if logged:
                logging.getLogger("app").exception("failed")
            raise

    with pytest.raises(ValueError):
        if decorated:
            monitor_handler(fails)()
        else:
            with guard_entrypoint():
                fails()
    (call,) = published
    assert call.args[0].endswith(" end")
    assert call.args[0].startswith("failed" if logged else "Uncaught ValueError: ")
    assert call.kwargs["dedup_key"].endswith(":ValueError")


def test_a_requested_exit_is_not_an_alert(published):
    for asked in (SystemExit, KeyboardInterrupt):
        with pytest.raises(asked), guard_entrypoint():
            raise asked
    assert published == []


def test_same_line_shares_a_dedup_key(published):
    for text in ("one", "two"):
        logging.getLogger("app").error(text)
    logging.getLogger("app").error("three")
    one, two, three = (call.kwargs["dedup_key"] for call in published)
    assert one == two != three


def test_text_with_angle_brackets_is_sent_as_plain_text(published):
    logging.getLogger("app").error("in <module>")
    assert published[0].args == ("in <module>",)
    assert published[0].kwargs["parse_mode"] is None


def test_without_a_source_or_a_deployment_nothing_is_published(published, monkeypatch):
    setup_logging("job")
    logging.getLogger("app").error("no source")
    monkeypatch.delenv("ALPHA_ENGINE_DEPLOYED")
    setup_logging("job", alert_source="my-job")
    logging.getLogger("app").error("not deployed")
    assert published == []


def test_two_alert_paths_are_refused():
    with pytest.raises(ValueError, match="not both"):
        setup_logging("job", alert_source="my-job", flow_doctor_yaml="x.yaml")
