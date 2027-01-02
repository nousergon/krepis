"""Logging setup with secret redaction and optional flow-doctor alerts.

Call :func:`setup_logging` once at process start. It writes text lines, or one JSON
object per record with ``ALPHA_ENGINE_JSON_LOGS=1``.

``setup_logging(name, alert_source="my-job")`` also sends each ERROR record through
:func:`krepis.alerts.publish` in a deployed runtime. Wrap entry points in
:func:`guard_entrypoint` or :func:`monitor_handler`, so that an uncaught exception
is sent as well.

flow-doctor is the older way: it turns ERROR records into alerts. It needs the ``flow_doctor`` extra and
a yaml path passed to :func:`setup_logging`, and it is active by default only in a
deployed runtime; see :func:`_flow_doctor_should_activate`.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import json
import logging
import os
import re
import sys
import threading
from collections.abc import Generator, Sequence
from datetime import datetime, timezone
from typing import Callable, Optional, Protocol, TypedDict, TypeVar, cast

# ``${VAR}`` tokens in a flow-doctor yaml. flow-doctor reads them from
# ``os.environ`` while it is constructed.
_FD_VAR_RE = re.compile(r"\$\{([A-Z][A-Z0-9_]*)\}")

# Set by setup_logging(). Typed as ``object``, because flow_doctor is optional.
_fd_instance: Optional[object] = None

_R = TypeVar("_R")


class _FlowDoctorLike(Protocol):
    """The two ``flow_doctor.FlowDoctor`` methods this module calls."""

    def guard(self) -> contextlib.AbstractContextManager[object]: ...

    def report(self, error: BaseException, /) -> object: ...


class _FlowDoctorFactory(Protocol):
    def from_config(
        self, *, config_path: str, strict: bool, flow_name: str | None
    ) -> _FlowDoctorLike: ...


class _FlowDoctorModule(Protocol):
    """The two ``flow_doctor`` names this module uses."""

    @property
    def FlowDoctor(self) -> _FlowDoctorFactory: ...

    def FlowDoctorHandler(
        self,
        fd: object,
        /,
        *,
        level: int = ...,
        exclude_patterns: list[str] = ...,
    ) -> logging.Handler: ...


class _HandlerKwargs(TypedDict, total=False):
    """Keyword arguments setup_logging forwards to ``FlowDoctorHandler``."""

    level: int
    exclude_patterns: list[str]


class JSONFormatter(logging.Formatter):
    """Emit log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "module": record.module,
            "func": record.funcName,
            "msg": record.getMessage(),
        }
        if record.exc_text:  # SecretsRedactingFilter leaves the cleaned traceback here.
            entry["exc"] = record.exc_text
        elif record.exc_info and record.exc_info[0] is not None:
            entry["exc"] = self.formatException(record.exc_info)
        if hasattr(record, "ctx"):
            entry["ctx"] = getattr(record, "ctx")
        return json.dumps(entry, default=str)


# Providers spell the parameter differently, for example `apiKey`.
_CREDENTIAL_NAME = r"(?:api_?key|\b(?:access_|auth_)?token)"

# Patterns that :func:`redact_secrets` and the log filter replace. They prefer a
# visible false positive to a leaked key.
_SECRET_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # An API key or a token by its name, in a URL or anywhere else, quoted or not. Its value holds any sign,
    # and ends at a space, `&`, a quote, a tag or the name of the next credential, which then has its own turn.
    # The minimum of 16 characters keeps short ids readable.
    (
        re.compile(
            rf"({_CREDENTIAL_NAME}=(?:b?\\?[\"'])?)((?:(?!{_CREDENTIAL_NAME}=|authorization:)[^&\s\"'<>\\]){{16,}})",
            re.IGNORECASE,
        ),
        r"\1<REDACTED>",
    ),
    # A `key` only in a URL query string: elsewhere that word names many things.
    (
        re.compile(
            # The separator can arrive HTML-escaped (`&amp;key=`). The value
            # class takes percent escapes and base64 characters, so that a
            # URL-encoded token is matched as a whole.
            r"((?:[?&]|&amp;)key=)([A-Za-z0-9_\-\.~%+/=]{16,})",
            re.IGNORECASE,
        ),
        r"\1<REDACTED>",
    ),
    # AWS access key id.
    (re.compile(r"\bAKIA[A-Z0-9]{16}\b"), "<AWS_ACCESS_KEY_REDACTED>"),
    # Anthropic keys.
    (re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{16,}"), "<ANTHROPIC_KEY_REDACTED>"),
    # OpenAI-style keys, project keys included.
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{32,}"), "<OPENAI_KEY_REDACTED>"),
    # Authorization: Bearer headers. The value goes as a whole: a token may hold `+`, `/`, `=` or `:`.
    (
        re.compile(r"(authorization:\s*bearer\s+)([^\s\"',;<>\\]+)", re.IGNORECASE),
        r"\1<REDACTED>",
    ),
    # GitHub tokens, classic and fine-grained.
    (re.compile(r"\b(?:ghp_|gho_|ghu_|ghs_|ghr_)[A-Za-z0-9_]{30,}"), "<GITHUB_TOKEN_REDACTED>"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"), "<GITHUB_TOKEN_REDACTED>"),
    # Telegram bot tokens, alone or in the address of a request (`/bot<token>/sendMessage`).
    (
        re.compile(r"(?<![A-Za-z0-9])(bot)?[0-9]{8,10}:[A-Za-z0-9_\-]{35}(?![A-Za-z0-9_\-])"),
        r"\1<TELEGRAM_TOKEN_REDACTED>",
    ),
)


def redact_secrets(text: str) -> str:
    """Return ``text`` with secret-shaped substrings replaced.

    For text that leaves the process outside logging, such as an alert body.
    Never raises; on an error the text comes back unchanged.
    """
    if not text:
        return text
    try:
        for pattern, replacement in _SECRET_REDACTION_PATTERNS:
            text = pattern.sub(replacement, text)
    except Exception:  # noqa: BLE001 - redaction must never block a send
        pass
    return text


def _redact_value(value: object) -> object:
    """*value* as JSON shows it, with every string in it cleaned."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        cleaned: dict[object, object] = {}
        for key, item in cast("dict[object, object]", value).items():
            name = redact_secrets(key) if isinstance(key, str) else key
            while name in cleaned:  # two keys that differed only in their secret
                name = f"{name} ({len(cleaned) + 1})"
            cleaned[name] = _redact_value(item)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_redact_value(item) for item in cast("Sequence[object]", value)]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return redact_secrets(str(value))


class SecretsRedactingFilter(logging.Filter):
    """Redact secret-shaped substrings in every record: its message, traceback, stack and ``ctx``.

    :func:`setup_logging` attaches it, unless
    ``ALPHA_ENGINE_DISABLE_LOG_REDACTION=1`` is set. A record with
    ``record.no_redact = True`` passes unchanged. Never raises: a part that
    cannot be read passes unchanged. ``record.exc_info`` stays as it is.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, "no_redact", False):
            return True
        for clean in (self._message, self._traceback, self._stack, self._ctx):
            with contextlib.suppress(Exception):  # the filter must not stop the log line
                clean(record)
        return True

    @staticmethod
    def _message(record: logging.LogRecord) -> None:
        # Render first: a secret is usually in the args, not in the format string.
        rendered = record.getMessage()
        redacted = redact_secrets(rendered)
        if redacted != rendered:
            # Clear the args, so that formatters do not interpolate again.
            record.msg = redacted
            record.args = ()

    @staticmethod
    def _traceback(record: logging.LogRecord) -> None:
        # A formatter adds this after the filters have run. It takes `exc_text` when that is set, and a record from
        # another process has nothing else.
        if not record.exc_text and record.exc_info and record.exc_info[0] is not None:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact_secrets(record.exc_text)

    @staticmethod
    def _stack(record: logging.LogRecord) -> None:
        if record.stack_info:
            record.stack_info = redact_secrets(record.stack_info)

    @staticmethod
    def _ctx(record: logging.LogRecord) -> None:
        if hasattr(record, "ctx"):
            setattr(record, "ctx", _redact_value(getattr(record, "ctx")))


_TRACEBACK_CHARS = 2000


class _AlertHandler(logging.Handler):
    """Send each ERROR record to :func:`krepis.alerts.publish`."""

    def __init__(self, source: str, exclude_patterns: list[str]) -> None:
        super().__init__(logging.ERROR)
        self._source = source
        self._exclude = [re.compile(pattern) for pattern in exclude_patterns]
        self._sending = threading.local()

    def emit(self, record: logging.LogRecord) -> None:
        # Publishing logs too, and a publish that fails must not cause the next one.
        if record.name.partition(".")[0] == "krepis" or getattr(self._sending, "now", False):
            return
        self._sending.now = True
        try:
            text = record.getMessage()
            if any(pattern.search(text) for pattern in self._exclude):
                return
            text, kind = redact_secrets(text), ""
            if record.exc_info and record.exc_info[0] is not None:
                kind = record.exc_info[0].__name__
                # Redact first: a cut through a secret would hide it from the patterns.
                trace = redact_secrets(logging.Formatter().formatException(record.exc_info))
                text = f"{text}\n{trace[-_TRACEBACK_CHARS:]}"
                with contextlib.suppress(Exception):  # so that `uncaught` does not send it again
                    setattr(record.exc_info[1], "_krepis_alerted", True)

            from krepis.alerts import publish

            _ = publish(
                text,
                severity="critical" if record.levelno >= logging.CRITICAL else "error",
                source=self._source,
                dedup_key=f"log:{self._source}:{record.name}:{record.lineno}:{kind}",
                parse_mode=None,  # nearly every traceback holds `<module>`, which the default markup refuses
                raise_on_total_failure=False,  # the record itself is in the process's log
            )
        except Exception:  # noqa: BLE001 - handleError prints it; logging must not break its caller
            self.handleError(record)
        finally:
            self._sending.now = False

    def uncaught(self, exc: Exception) -> None:
        """Send *exc*, unless a log line has sent it on its way up."""
        if getattr(exc, "_krepis_alerted", False):
            return
        trace = exc.__traceback__
        while trace is not None and trace.tb_next is not None:
            trace = trace.tb_next
        path, line = (trace.tb_frame.f_code.co_filename, trace.tb_lineno) if trace else ("", 0)
        # Named after the file, not its module: an exception from inside krepis counts as well.
        _ = self.handle(logging.LogRecord(path, logging.ERROR, path, line, f"Uncaught {type(exc).__name__}: {exc}", (),
                                          (type(exc), exc, exc.__traceback__)))


# Set by setup_logging().
_alert_handler: _AlertHandler | None = None


def get_flow_doctor() -> Optional[object]:
    """Return the shared flow-doctor instance, or None if it is not active."""
    return _fd_instance


@contextlib.contextmanager
def guard_entrypoint() -> Generator[None, None, None]:
    """Report an uncaught exception as an alert and re-raise it.

    The log handler sees only ``logger.error()`` and ``logger.exception()``, so a
    plain ``raise`` that ends the process is not reported without this. Does
    nothing when neither ``alert_source`` nor flow-doctor is active::

        def main():
            with guard_entrypoint():
                run_pipeline()
    """
    if _alert_handler is not None:
        try:
            yield
        except Exception as exc:
            _alert_handler.uncaught(exc)
            raise
        return
    fd = cast("Optional[_FlowDoctorLike]", _fd_instance)
    if fd is None:
        yield
        return
    with fd.guard():
        yield


def monitor_handler(func: Callable[..., _R]) -> Callable[..., _R]:
    """Decorator form of :func:`guard_entrypoint` for Lambda handlers.

    It looks up the alert path on each call, so a handler can be decorated before
    :func:`setup_logging` runs.
    """
    @functools.wraps(func)
    def wrapper(*args: object, **kwargs: object) -> _R:
        if _alert_handler is not None:
            with guard_entrypoint():
                return func(*args, **kwargs)
        fd = cast("Optional[_FlowDoctorLike]", _fd_instance)  # see guard_entrypoint
        if fd is None:
            return func(*args, **kwargs)
        try:
            return func(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - reported then re-raised
            try:
                fd.report(exc)
            except Exception:
                pass
            raise
    return wrapper


def _seed_flow_doctor_secrets(yaml_path: str) -> None:
    """Put the secrets that the flow-doctor yaml names into ``os.environ``.

    - Not deployed: a variable that is already set wins, and the secrets backend
      is not asked for it.
    - Deployed: the backend's value replaces one that is already set, because an
      environment file can hold a rotated secret. A set value stays when the
      backend has none.
    - A secret that cannot be found stays unset, not empty, so that flow-doctor
      itself reports it.

    A backend error is logged as a WARNING and does not raise.
    """
    try:
        with open(yaml_path, "r", encoding="utf-8") as fh:
            yaml_text = fh.read()
    except OSError:
        # _attach_flow_doctor reports a missing yaml.
        return

    from krepis.secrets import get_secret

    deployed = _is_deployed()
    for var in sorted(set(_FD_VAR_RE.findall(yaml_text))):
        existing = os.environ.get(var)
        if existing and not deployed:
            continue
        try:
            value = get_secret(var, required=False)
        except Exception as exc:  # noqa: BLE001 - backend hiccup is non-fatal
            logging.getLogger(__name__).warning(
                "flow-doctor secret seed: get_secret(%s) raised %r; leaving %s",
                var, exc,
                "prior value in place" if existing
                else "unset so flow-doctor fails loudly",
            )
            continue
        if value:
            os.environ[var] = value


def _is_deployed() -> bool:
    """Return True in Lambda, or when ``ALPHA_ENGINE_DEPLOYED=1`` is set."""
    return bool(
        os.environ.get("AWS_LAMBDA_FUNCTION_NAME")
        or os.environ.get("ALPHA_ENGINE_DEPLOYED") == "1"
    )


def _flow_doctor_should_activate(yaml_path: Optional[str]) -> bool:
    """Decide whether flow-doctor is active. The first match wins:

    1. ``FLOW_DOCTOR_DISABLED=1`` or ``FLOW_DOCTOR_ENABLED=0``: off.
    2. ``FLOW_DOCTOR_ENABLED=1``: on, also under pytest.
    3. Under pytest: off, unless ``FLOW_DOCTOR_ALLOW_IN_TESTS=1``. An imported
       ``pytest`` counts too, because pytest sets ``PYTEST_CURRENT_TEST`` only
       while a test runs, and an entry point calls :func:`setup_logging` while it
       is imported.
    4. Otherwise: on if a yaml path was given and the process is deployed. The
       yaml alone is not enough, because it is also present in a developer's
       checkout.
    """
    if os.environ.get("FLOW_DOCTOR_DISABLED", "0") == "1":
        return False
    enabled = os.environ.get("FLOW_DOCTOR_ENABLED")
    if enabled == "0":
        return False
    if enabled == "1":
        return True
    in_test_context = bool(os.environ.get("PYTEST_CURRENT_TEST")) or (
        "pytest" in sys.modules
    )
    if in_test_context and (
        os.environ.get("FLOW_DOCTOR_ALLOW_IN_TESTS", "0") != "1"
    ):
        return False
    return bool(yaml_path) and _is_deployed()


def _attach_flow_doctor(
    yaml_path: str,
    exclude_patterns: list[str] | None = None,
    strict: bool = True,
    flow_name: str | None = None,
) -> None:
    """Create the shared flow-doctor instance and attach its log handler.

    With ``strict``, a missing install, yaml or secret raises. Without it, each of
    them is logged as a WARNING and flow-doctor stays inactive. For the other
    arguments see :func:`setup_logging`.
    """
    global _fd_instance
    _log = logging.getLogger("krepis.logging")

    try:
        flow_doctor = importlib.import_module("flow_doctor")
    except ImportError as exc:
        msg = (
            # The hyphen in `[flow-doctor]` matters: pip before 23.3 does not
            # normalise `_` in a requested extra and installs nothing, with
            # exit code 0.
            "flow-doctor is not installed but a flow_doctor_yaml was provided. "
            "Install via nousergon-lib[flow-doctor] or add flow-doctor[diagnosis] "
            f"to requirements: {exc}"
        )
        if strict:
            raise RuntimeError(msg) from exc
        _log.warning("flow-doctor inactive (dev): %s", msg)
        return

    if not os.path.exists(yaml_path):
        msg = f"flow-doctor config not found at {yaml_path}"
        if strict:
            raise RuntimeError(msg)
        _log.warning("flow-doctor inactive (dev): %s", msg)
        return

    module = cast("_FlowDoctorModule", flow_doctor)
    _seed_flow_doctor_secrets(yaml_path)
    try:
        _fd_instance = module.FlowDoctor.from_config(
            config_path=yaml_path, strict=strict, flow_name=flow_name
        )
    except Exception as exc:  # noqa: BLE001 - strict re-raise below
        if strict:
            raise
        _log.warning("flow-doctor inactive (dev): construction failed: %s", exc)
        return

    handler_kwargs: _HandlerKwargs = {"level": logging.ERROR}
    if exclude_patterns:
        handler_kwargs["exclude_patterns"] = exclude_patterns
    handler = module.FlowDoctorHandler(_fd_instance, **handler_kwargs)
    logging.getLogger().addHandler(handler)


def setup_logging(
    name: str,
    flow_doctor_yaml: str | None = None,
    exclude_patterns: list[str] | None = None,
    flow_name: str | None = None,
    alert_source: str | None = None,
) -> None:
    """Configure the root logger. Existing root handlers are removed.

    :param name: Name shown in each text line.
    :param flow_doctor_yaml: Path of the flow-doctor yaml. See
        :func:`_flow_doctor_should_activate` for when it is used.
    :param exclude_patterns: Regular expressions. A matching ERROR record does
        not become an alert but stays in the log.
    :param flow_name: Replaces the yaml's ``flow_name`` in this process. Use it
        when several entry points share one yaml, so that an alert names the
        component it came from.
    :param alert_source: The name this process has in its alerts. In a deployed
        runtime, ERROR records and guarded uncaught exceptions are published under
        it. Not together with ``flow_doctor_yaml``.

    Raises ``ValueError`` if both alert paths are given, and ``RuntimeError`` if
    ``FLOW_DOCTOR_ENABLED=1`` is set without a yaml path, or if flow-doctor is
    active in a deployed runtime or by that variable and its package or yaml is
    missing.
    """
    global _alert_handler
    if alert_source and flow_doctor_yaml:
        raise ValueError("pass alert_source or flow_doctor_yaml, not both")
    json_mode = os.environ.get("ALPHA_ENGINE_JSON_LOGS", "0") == "1"

    handler = logging.StreamHandler()
    if json_mode:
        handler.setFormatter(JSONFormatter())
    else:
        handler.setFormatter(logging.Formatter(
            f"%(asctime)s %(levelname)s [{name}] %(message)s"
        ))

    if os.environ.get("ALPHA_ENGINE_DISABLE_LOG_REDACTION", "0") != "1":
        handler.addFilter(SecretsRedactingFilter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.INFO)

    _alert_handler = None
    if alert_source and _is_deployed():
        _alert_handler = _AlertHandler(alert_source, exclude_patterns or [])
        root.addHandler(_alert_handler)

    if os.environ.get("FLOW_DOCTOR_ENABLED") == "1" and not flow_doctor_yaml:
        raise RuntimeError(
            "FLOW_DOCTOR_ENABLED=1 but setup_logging() was not given a "
            "flow_doctor_yaml path"
        )

    # Strict where a silent failure would leave the process without alerts;
    # lenient on a developer's machine.
    if flow_doctor_yaml and _flow_doctor_should_activate(flow_doctor_yaml):
        strict = _is_deployed() or os.environ.get("FLOW_DOCTOR_ENABLED") == "1"
        _attach_flow_doctor(
            flow_doctor_yaml,
            exclude_patterns=exclude_patterns,
            strict=strict,
            flow_name=flow_name,
        )
