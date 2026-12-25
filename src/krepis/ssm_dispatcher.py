"""
Run a bash script on an EC2 instance over SSM and wait for it to finish.

:func:`run` base64-wraps the script, sends it as one ``AWS-RunShellScript``
command, polls until the command is terminal, streams the remote stdout as it
arrives, and returns the outcome as an exit code. A bash caller uses the CLI::

    python -m krepis.ssm_dispatcher run \\
      --instance-id "$INSTANCE_ID" \\
      --description "bootstrap" \\
      --timeout 3600 \\
      --output-bucket "$S3_BUCKET" \\
      --output-key-prefix "${S3_STAGING_PREFIX}/ssm-output" \\
      --region "$AWS_REGION" \\
      --script-stdin <<'BOOTSTRAP'
    set -eo pipefail
    ...
    BOOTSTRAP

Exit code 0 means Success, 1 any other terminal status or a failed send or
poll, 2 bad input. :func:`run` never raises: it reports and returns 1.

**Registration race.** Right after ``send-command``, the first polls can answer
``InvocationDoesNotExist``. That counts as pending for
:data:`REGISTRATION_GRACE_SECONDS` and as a failure after that.

**Peak memory.** With ``--diagnostics-bucket`` set, the script is wrapped by
:func:`krepis.rss_budget.wrap_script`, and on Success its peak resident set is
published to the stage's console record. The wrapper keeps the script's exit
status, and a failure to measure or publish never fails the stage.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from typing import Callable, Final, List, Mapping, Optional, Protocol, TypedDict, cast

from . import resource_kill, rss_budget, s3_surface

logger = logging.getLogger(__name__)


# boto3 ships no stubs. The protocols and TypedDicts below name every client
# method and response key this module uses. They are static only; nothing is
# validated at runtime.


class _TextSink(Protocol):
    """The stream methods this module calls on ``stdout_stream``/``stderr_stream``."""

    def write(self, s: str, /) -> object: ...

    def flush(self) -> object: ...


class _StreamingBody(Protocol):
    def read(self) -> bytes: ...


class _GetObjectResponse(TypedDict):
    Body: _StreamingBody


class _S3ObjectSummary(TypedDict):
    Key: str


class _ListObjectsV2Response(TypedDict, total=False):
    Contents: Optional[List[_S3ObjectSummary]]


class _S3Client(Protocol):
    """The boto3 S3 client methods this module calls."""

    def list_objects_v2(self, *, Bucket: str, Prefix: str) -> _ListObjectsV2Response: ...

    def get_object(self, *, Bucket: str, Key: str, Range: str) -> _GetObjectResponse: ...

    def put_object(
        self, *, Bucket: str, Key: str, Body: bytes, ContentType: str
    ) -> object: ...


class _SentCommand(TypedDict, total=False):
    CommandId: str


class _SendCommandResponse(TypedDict, total=False):
    Command: _SentCommand


class _CommandInvocation(TypedDict, total=False):
    Status: str
    StandardOutputContent: Optional[str]
    StandardErrorContent: Optional[str]
    ResponseCode: Optional[int]


class _SsmClient(Protocol):
    """The boto3 SSM client methods this module calls."""

    def send_command(self, **kwargs: object) -> _SendCommandResponse: ...

    def get_command_invocation(
        self, *, CommandId: str, InstanceId: str
    ) -> _CommandInvocation: ...

# Terminal statuses of get-command-invocation that map to exit code 1.
TERMINAL_NON_SUCCESS: Final[frozenset[str]] = frozenset(
    {"Cancelled", "Failed", "TimedOut", "Cancelling", "TerminalError"}
)
PENDING_STATUSES: Final[frozenset[str]] = frozenset(
    {"Pending", "InProgress", "Delayed"}
)
SUCCESS_STATUS: Final[str] = "Success"

# How long InvocationDoesNotExist counts as a registration race. The service
# normally settles within about 30 seconds.
REGISTRATION_GRACE_SECONDS: Final[int] = 60

DEFAULT_POLL_INTERVAL_SECONDS: Final[float] = 5.0

# SSM caps StandardOutputContent and StandardErrorContent at this size. The full
# output is only in the configured S3 output prefix.
SSM_INLINE_OUTPUT_CAP_BYTES: Final[int] = 24 * 1024

# Length of the stdout and stderr tails in the diagnostics JSON.
DIAGNOSTICS_TAIL_BYTES: Final[int] = 4 * 1024

#: Declared S3 surface (``krepis.s3_surface``). The caller names both namespaces,
#: so the caller also has to grant access to them.
S3_SURFACE = (
    s3_surface.caller_supplied(
        "--output-key-prefix (read back) and --diagnostics-prefix (written) "
        "are both supplied by the dispatching caller"
    ),
)

# SSM's ``ResponseCode`` is the exit code of the remote script. A script that
# replaces a killed child's 137 with 1 hides the kill there too, so the tail of
# the S3 output is also searched for the shell's "Killed" line.
# :mod:`krepis.resource_kill` owns the codes, patterns and verdict.


def _classify_terminal_failure(
    status: str, response_code: Optional[int], kill_line: Optional[str] = None
) -> Optional[str]:
    """Return ``"OOM"``, ``"TIMEOUT"``, or ``None`` for a terminal non-Success.

    Delegates to :func:`krepis.resource_kill.classify`. Consumers' contract
    tests import this name.
    """
    return resource_kill.classify(
        returncode=response_code, status=status, kill_line=kill_line
    )


# Bytes read from the END of each S3 output object after a failure. The inline
# capture keeps the head, so the end is the part it can miss.
REMOTE_TAIL_BYTES: Final[int] = 32 * 1024

# SSM uploads the output objects at about the moment the command ends, so the
# first list can come too early. Kept short: this runs on the failure path.
REMOTE_TAIL_ATTEMPTS: Final[int] = 4
REMOTE_TAIL_RETRY_SECONDS: Final[float] = 2.0


def _fetch_remote_output_tail(
    *,
    bucket: Optional[str],
    key_prefix: Optional[str],
    command_id: str,
    s3_client: "object | None" = None,
    sleep: Callable[[float], object] = time.sleep,
    attempts: int = REMOTE_TAIL_ATTEMPTS,
    tail_bytes: int = REMOTE_TAIL_BYTES,
) -> str:
    """Read the tail of SSM's own S3 upload of the remote stdout/stderr.

    SSM writes the full remote output under
    ``{key_prefix}/{command_id}/{instance-id}/awsrunShellScript/0.awsrunShellScript/{stdout,stderr}``
    when ``OutputS3BucketName`` is set. Read it before the launcher's EXIT trap
    runs, which can delete that prefix.

    Returns the joined tails, or ``""``. Never raises.
    """
    if not bucket or not key_prefix:
        return ""
    if s3_client is None:
        try:
            import boto3  # pyright: ignore[reportMissingTypeStubs]  # boto3 ships no stubs

            s3_client = boto3.client("s3")
        except Exception as exc:
            logger.warning(
                "ssm_dispatcher: no S3 client for the remote-output tail "
                "(swallowed): %s: %s",
                type(exc).__name__,
                exc,
            )
            return ""
    s3 = cast("_S3Client", s3_client)
    prefix = "{}/{}/".format(key_prefix.rstrip("/"), command_id)
    keys: List[str] = []
    for attempt in range(attempts):
        try:
            resp = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)
            keys = [
                item["Key"]
                for item in (resp.get("Contents", []) or [])
                if item["Key"].endswith("/stdout") or item["Key"].endswith("/stderr")
            ]
        except Exception as exc:
            logger.warning(
                "ssm_dispatcher: listing %s failed (swallowed): %s: %s",
                prefix,
                type(exc).__name__,
                exc,
            )
            return ""
        if keys or attempt == attempts - 1:
            break
        sleep(REMOTE_TAIL_RETRY_SECONDS)
    chunks: List[str] = []
    # stdout last: resource_kill searches from the end, and a launcher that
    # redirects 2>&1 puts bash's "Killed" message on stdout.
    for key in sorted(keys, key=lambda k: (not k.endswith("/stderr"), k)):
        try:
            obj = s3.get_object(
                Bucket=bucket, Key=key, Range="bytes=-{}".format(int(tail_bytes))
            )
            body = obj["Body"].read()
            chunks.append(
                "--- tail of s3://{}/{} ---\n{}".format(
                    bucket, key, body.decode("utf-8", errors="replace")
                )
            )
        except Exception as exc:
            logger.warning(
                "ssm_dispatcher: tail read of s3://%s/%s failed (swallowed): %s: %s",
                bucket,
                key,
                type(exc).__name__,
                exc,
            )
    return "\n".join(chunks)

# Bytes of streamed stdout kept in memory to find the peak-RSS sentinel, which
# the harness prints after the script ends. Bounded, because a long stage can
# print without limit.
RSS_SENTINEL_TAIL_BYTES: Final[int] = 64 * 1024

# SSM appends this when the inline field is full. The field keeps the HEAD, so
# nothing written after the marker ever appears inline.
SSM_OUTPUT_TRUNCATED_MARKER: Final[str] = "--output truncated--"


def _recover_rss_stdout(
    rss_tail: str,
    *,
    output_bucket: Optional[str],
    output_key_prefix: Optional[str],
    command_id: str,
    s3_client: "object | None",
    sleep: Callable[[float], object],
    err: _TextSink,
    description: str,
) -> str:
    """Return the stdout the peak-RSS sentinel should be parsed from.

    The harness prints its sentinel as the LAST line, and SSM's inline stdout
    keeps only the first ~24KB. When the inline copy has no sentinel or was
    truncated, the tail of the uncapped S3 copy is added. Never raises: when that
    read fails too, the row stays UNOBSERVED.
    """
    if (
        rss_budget.parse_reading(rss_tail) is not None
        and SSM_OUTPUT_TRUNCATED_MARKER not in rss_tail
    ):
        return rss_tail
    if not output_bucket or not output_key_prefix:
        return rss_tail
    remote_tail = _fetch_remote_output_tail(
        bucket=output_bucket,
        key_prefix=output_key_prefix,
        command_id=command_id,
        s3_client=s3_client,
        sleep=sleep,
    )
    if remote_tail:
        err.write(
            f"    [ssm {description}] peak-RSS sentinel not in the inline "
            f"stdout — read from the S3 output copy instead\n"
        )
        err.flush()
    # After the inline text: parse_reading takes the LAST sentinel, so the one
    # from the uncapped copy wins.
    return rss_tail + "\n" + remote_tail


def _tail_bytes(text: str, max_bytes: int = DIAGNOSTICS_TAIL_BYTES) -> str:
    """Return the last ``max_bytes`` of ``text``, starting at a line break.

    When the window has no newline, the raw byte tail is returned.
    """
    if not text:
        return ""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    tail = encoded[-max_bytes:].decode("utf-8", errors="replace")
    nl = tail.find("\n")
    if nl != -1 and nl < len(tail) - 1:
        return tail[nl + 1 :]
    return tail


def _ship_diagnostics(
    *,
    bucket: str,
    prefix: str,
    status: str,
    command_id: str,
    description: str,
    exit_window_utc: str,
    stdout_tail: str,
    stderr_tail: str,
    instance_id: str,
    boto3_client: "object | None" = None,
    stderr_stream: Optional[_TextSink] = None,
    response_code: Optional[int] = None,
    classification: Optional[str] = None,
    kill_line: Optional[str] = None,
    remote_tail: Optional[str] = None,
) -> tuple[bool, str]:
    """Write the diagnostics JSON of a failed command to S3.

    Returns ``(ok, detail)``. Never raises: an upload failure is written to
    ``stderr_stream``, and the caller's exit code stays the same.

    The key is ``{prefix}/{YYYY-MM-DD}.json`` with the UTC date, so a second
    failure on the same day overwrites the first. A caller that needs both puts
    a stage name in ``--diagnostics-prefix``.
    """
    err = stderr_stream if stderr_stream is not None else sys.stderr
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    key = f"{prefix.rstrip('/')}/{date_str}.json"
    payload = {
        "status": status,
        "command_id": command_id,
        "description": description,
        "exit_window_utc": exit_window_utc,
        "stdout_tail": stdout_tail,
        "stderr_tail": stderr_tail,
        "instance_id": instance_id,
        # SSM's ResponseCode, and "OOM", "TIMEOUT" or null.
        "response_code": response_code,
        "classification": classification,
        # The line the classification was made from, and the tail of the S3
        # output. This JSON outlives the staging prefix that holds the original.
        "kill_line": kill_line,
        "remote_tail": remote_tail,
    }
    s3: object
    try:
        if boto3_client is None:
            import boto3  # pyright: ignore[reportMissingTypeStubs]  # boto3 ships no stubs

            s3 = boto3.client("s3")
        else:
            s3 = boto3_client
        cast("_S3Client", s3).put_object(
            Bucket=bucket,
            Key=key,
            Body=json.dumps(payload, indent=2).encode("utf-8"),
            ContentType="application/json",
        )
        return True, f"s3://{bucket}/{key}"
    except Exception as exc:
        msg = (
            f"ssm_dispatcher: diagnostics-write to s3://{bucket}/{key} "
            f"failed (swallowed; inner exit preserved): "
            f"{type(exc).__name__}: {exc}\n"
        )
        err.write(msg)
        err.flush()
        return False, f"{type(exc).__name__}: {exc}"


def _encode_command_payload(script: str) -> str:
    """Wrap ``script`` for AWS-RunShellScript transport.

    Base64 lets the script contain heredocs, quotes and embedded code without
    any escaping for SSM.
    """
    b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    return f"echo {b64} | base64 -d | bash"


def _client(
    boto3_client: "object | None", region: str, err: _TextSink
) -> Optional[_SsmClient]:
    """Return the SSM client for ``region``, built when ``boto3_client`` is ``None``.

    Prints the construction failure and returns ``None`` when the client cannot
    be built; the caller then exits 1.
    """
    ssm: object
    try:
        if boto3_client is None:
            import boto3  # pyright: ignore[reportMissingTypeStubs]  # boto3 ships no stubs

            ssm = boto3.client("ssm", region_name=region)
        else:
            ssm = boto3_client
    except Exception as exc:
        print(
            f"ssm_dispatcher: boto3 client construction failed: "
            f"{type(exc).__name__}: {exc}",
            file=err,
        )
        return None
    return cast("_SsmClient", ssm)


def _send(
    ssm_client: _SsmClient,
    *,
    instance_id: str,
    description: str,
    payload: str,
    timeout_seconds: int,
    output_bucket: Optional[str],
    output_key_prefix: Optional[str],
    err: _TextSink,
) -> Optional[str]:
    """Send one AWS-RunShellScript command and announce it on ``err``.

    Builds the SendCommand arguments, sends, prints the command id and returns
    it. Returns ``None`` after printing the reason when the send fails or the
    response carries no CommandId.
    """
    send_kwargs: "dict[str, object]" = {
        "InstanceIds": [instance_id],
        "DocumentName": "AWS-RunShellScript",
        "Comment": description[:100],  # SSM Comment cap is 100 chars
        # TimeoutSeconds limits only the DELIVERY of the command. The runtime
        # limit is executionTimeout below; without it AWS-RunShellScript kills
        # every script after its own default of 3600s.
        "TimeoutSeconds": int(timeout_seconds),
        "Parameters": {
            "commands": [payload],
            "executionTimeout": [str(int(timeout_seconds))],
        },
    }
    if output_bucket:
        send_kwargs["OutputS3BucketName"] = output_bucket
    if output_key_prefix:
        send_kwargs["OutputS3KeyPrefix"] = output_key_prefix

    try:
        resp = ssm_client.send_command(**send_kwargs)
    except Exception as exc:
        print(
            f"ssm_dispatcher: send_command failed for {description!r}: "
            f"{type(exc).__name__}: {exc}",
            file=err,
        )
        return None

    command_id = resp.get("Command", {}).get("CommandId")
    if not command_id:
        print(
            f"ssm_dispatcher: send_command returned no CommandId for {description!r}",
            file=err,
        )
        return None

    print(f"    [ssm {description}] command-id={command_id}", file=err)
    return command_id


def _poll_refusal(
    exc: BaseException,
    elapsed: Callable[[], float],
    *,
    description: str,
    command_id: str,
) -> Optional[str]:
    """Decide what a failed get_command_invocation poll means.

    Returns the message to print before the caller exits 1, or ``None`` to
    poll again: the registration race inside the grace time, or a throttled
    call. ``elapsed`` is called only for the registration race.
    """
    code = _classify_boto_exception(exc)
    if code == "InvocationDoesNotExist":
        elapsed_s = elapsed()
        if elapsed_s <= REGISTRATION_GRACE_SECONDS:
            # Registration race: keep polling.
            return None
        return (
            f"ssm_dispatcher: {description!r} command {command_id} "
            f"never registered (InvocationDoesNotExist after "
            f"{elapsed_s:.0f}s)"
        )
    # Only these codes are transient; anything else is a failure.
    if code in {"ThrottlingException", "RequestLimitExceeded"}:
        return None
    return (
        f"ssm_dispatcher: get_command_invocation for {description!r} "
        f"raised {code}: {exc}"
    )


def _publish_memory(
    *,
    description: str,
    instance_id: str,
    rss_tail: str,
    output_bucket: Optional[str],
    output_key_prefix: Optional[str],
    command_id: str,
    diagnostics_bucket: Optional[str],
    s3_client: "object | None",
    sleep: Callable[[float], object],
    err: _TextSink,
) -> None:
    """Publish the peak-RSS reading of a successful command to the console record.

    Success only: a killed process reports no peak RSS, so a failed run must not
    overwrite the last real reading. Never raises.
    """
    rss_stdout = _recover_rss_stdout(
        rss_tail,
        output_bucket=output_bucket,
        output_key_prefix=output_key_prefix,
        command_id=command_id,
        s3_client=s3_client,
        sleep=sleep,
        err=err,
        description=description,
    )
    body = rss_budget.publish(
        # measure_rss is only ever True when diagnostics_bucket is truthy.
        bucket=cast(str, diagnostics_bucket),
        description=description,
        instance_id=instance_id,
        stdout=rss_stdout,
        correlation_id=os.environ.get("RUN_TOKEN") or None,
        s3_client=s3_client,
    )
    if body is not None:
        err.write(
            f"    [ssm {description}] memory budget: "
            f"{body['status']} — {body['summary']}\n"
        )
        err.flush()


def _report_failure(
    inv: _CommandInvocation,
    status: str,
    *,
    description: str,
    instance_id: str,
    command_id: str,
    std_out: str,
    start_monotonic: float,
    monotonic: Callable[[], float],
    output_bucket: Optional[str],
    output_key_prefix: Optional[str],
    timeout_seconds: int,
    resource_limit: Optional[str],
    diagnostics_bucket: Optional[str],
    diagnostics_prefix: Optional[str],
    s3_client: "object | None",
    sleep: Callable[[float], object],
    err: _TextSink,
) -> None:
    """Write the failure report of a terminal non-Success command.

    Prints the cause, the S3 output tail and the stderr capture, then ships the
    diagnostics JSON when a bucket and prefix are configured. Never raises.
    """
    std_err = inv.get("StandardErrorContent", "") or ""
    response_code = inv.get("ResponseCode")
    elapsed_seconds = monotonic() - start_monotonic
    # Read the full output's tail before the launcher tears down the
    # prefix: the kill line can be past the inline cap.
    remote_tail = _fetch_remote_output_tail(
        bucket=output_bucket,
        key_prefix=output_key_prefix,
        command_id=command_id,
        s3_client=s3_client,
        sleep=sleep,
    )
    kill_line = resource_kill.find_kill_line(
        remote_tail
    ) or resource_kill.find_kill_line("\n".join([std_err, std_out]))
    classification = _classify_terminal_failure(
        status, response_code, kill_line=kill_line
    )
    # Nested-log location is one copy-paste away rather than three
    # Always name the S3 prefix of the full output, because a "Killed"
    # line can be past the inline cap.
    full_log_hint = (
        f"s3://{output_bucket}/{output_key_prefix}/"
        if output_bucket
        else "no --output-bucket configured; only the 24KB inline capture above is available"
    )
    if classification:
        # The cause names the stage, the limit and the observed value. This
        # module knows only its execution budget; `resource_limit` adds what
        # the launcher knows.
        declared_limit = f"executionTimeout={int(timeout_seconds)}s"
        if resource_limit:
            declared_limit = f"{resource_limit}, {declared_limit}"
        observed = (
            f"{elapsed_seconds:.0f}s elapsed"
            if classification == resource_kill.TIMEOUT
            else None
        )
        err.write(
            resource_kill.format_cause(
                classification=classification,
                stage=description,
                returncode=response_code,
                kill_line=kill_line,
                limit=declared_limit,
                observed=observed,
            )
            # Keep the tokens "SSM step", response_code=, instance= and
            # status=: log watchers and consumers' tests search for them.
            + f" — SSM step {description!r} terminal status={status} "
            f"response_code={response_code} instance={instance_id} — "
            f"full remote log: {full_log_hint}\n"
        )
    else:
        err.write(
            f"ERROR: SSM step {description!r} terminal status={status} "
            f"response_code={response_code} instance={instance_id} — "
            f"full remote log: {full_log_hint}\n"
        )
    if remote_tail:
        # Always the tail: SSM's own truncated copy keeps the head, so it
        # lacks the part that describes the failure.
        err.write(
            f"--- remote output tail ({REMOTE_TAIL_BYTES // 1024}KB per "
            f"stream, read from S3 before teardown) ---\n"
        )
        err.write(remote_tail)
        if not remote_tail.endswith("\n"):
            err.write("\n")
    if std_err:
        err.write(
            f"--- stderr ({SSM_INLINE_OUTPUT_CAP_BYTES // 1024}KB cap; "
        )
        if output_bucket:
            err.write(
                f"full: s3://{output_bucket}/{output_key_prefix}/) ---\n"
            )
        else:
            err.write("configure --output-bucket for full log) ---\n")
        err.write(std_err)
        if not std_err.endswith("\n"):
            err.write("\n")
    err.flush()
    if diagnostics_bucket and diagnostics_prefix:
        exit_window_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
        ok, detail = _ship_diagnostics(
            bucket=diagnostics_bucket,
            prefix=diagnostics_prefix,
            status=status,
            command_id=command_id,
            description=description,
            exit_window_utc=exit_window_utc,
            stdout_tail=_tail_bytes(std_out),
            stderr_tail=_tail_bytes(std_err),
            instance_id=instance_id,
            boto3_client=s3_client,
            stderr_stream=err,
            response_code=response_code,
            classification=classification,
            kill_line=kill_line,
            remote_tail=_tail_bytes(remote_tail),
        )
        if ok:
            err.write(f"    [ssm {description}] diagnostics → {detail}\n")
            err.flush()


def run(
    instance_id: str,
    description: str,
    script: str,
    *,
    timeout_seconds: int = 3600,
    output_bucket: Optional[str] = None,
    output_key_prefix: Optional[str] = None,
    region: str = "us-east-1",
    poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
    diagnostics_bucket: Optional[str] = None,
    diagnostics_prefix: Optional[str] = None,
    resource_limit: Optional[str] = None,
    stdout_stream: Optional[_TextSink] = None,
    stderr_stream: Optional[_TextSink] = None,
    sleep: Callable[[float], object] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
    boto3_client: "object | None" = None,
    s3_client: "object | None" = None,
) -> int:
    """Send ``script`` to ``instance_id`` via SSM, poll until terminal, stream stdout.

    Args:
        instance_id: target EC2 instance, which must be registered with SSM.
        description: short label for the SSM history and the log lines.
        script: bash script body, run as one AWS-RunShellScript command.
        timeout_seconds: used both as SendCommand's TimeoutSeconds (delivery)
            and as the ``executionTimeout`` document parameter (runtime).
        output_bucket: S3 bucket where SSM writes the full stdout and stderr.
            Without it, only the inline output (24KB) is available.
        output_key_prefix: S3 key prefix in ``output_bucket``.
        region: AWS region.
        poll_interval_seconds: pause between polls.
        diagnostics_bucket: S3 bucket for the diagnostics JSON. When this and
            ``diagnostics_prefix`` are set, every terminal status other than
            Success writes ``{prefix}/{YYYY-MM-DD}.json``. An S3 failure doesn't
            change the exit code. Also turns on the peak-memory measurement.
        diagnostics_prefix: S3 key prefix for the diagnostics JSON.
        resource_limit: free text for a limit only the launcher knows, such as
            ``"instance-type=c5.4xlarge"``. Shown in the ``limit=`` field of a
            classified resource kill, next to ``executionTimeout``.
        stdout_stream: where the remote stdout goes (default ``sys.stdout``).
        stderr_stream: where this module's messages and the failure output go
            (default ``sys.stderr``).
        sleep / monotonic: time hooks for tests.
        boto3_client: boto3 ``ssm`` client; built for ``region`` when ``None``.
        s3_client: boto3 ``s3`` client; built when needed and ``None``.

    Returns:
        ``0`` on Success. ``1`` on any other terminal status, a failed send or
        an unrecoverable poll failure.

    Never raises.
    """
    out = stdout_stream if stdout_stream is not None else sys.stdout
    err = stderr_stream if stderr_stream is not None else sys.stderr

    ssm_client = _client(boto3_client, region, err)
    if ssm_client is None:
        return 1

    # Only when the caller lets this dispatcher write run records, and not for
    # infrastructure steps, whose readings would dilute the stage's record.
    _rss_stage, _rss_step = rss_budget.split_description(description)
    measure_rss = bool(diagnostics_bucket) and rss_budget.is_publishable_step(
        _rss_step
    )
    if measure_rss:
        try:
            script = rss_budget.wrap_script(script)
        except Exception as exc:
            # Measurement must not stop the stage: dispatch the script unwrapped.
            logger.warning(
                "ssm_dispatcher: could not wrap %r for peak-RSS measurement "
                "(swallowed; dispatching unwrapped): %s: %s",
                description,
                type(exc).__name__,
                exc,
            )
            measure_rss = False

    payload = _encode_command_payload(script)
    command_id = _send(
        ssm_client,
        instance_id=instance_id,
        description=description,
        payload=payload,
        timeout_seconds=timeout_seconds,
        output_bucket=output_bucket,
        output_key_prefix=output_key_prefix,
        err=err,
    )
    if command_id is None:
        return 1

    start_monotonic = monotonic()
    last_out_len = 0
    # Bounded tail of the streamed output, kept to find the peak-RSS sentinel.
    rss_tail = ""

    while True:
        sleep(poll_interval_seconds)

        try:
            inv = ssm_client.get_command_invocation(
                CommandId=command_id,
                InstanceId=instance_id,
            )
        except Exception as exc:
            refusal = _poll_refusal(
                exc,
                lambda: monotonic() - start_monotonic,
                description=description,
                command_id=command_id,
            )
            if refusal is None:
                continue
            print(refusal, file=err)
            return 1

        status = inv.get("Status", "Pending")
        std_out = inv.get("StandardOutputContent", "") or ""

        if len(std_out) > last_out_len:
            delta = std_out[last_out_len:]
            out.write(delta)
            out.flush()
            if measure_rss:
                rss_tail = (rss_tail + delta)[-RSS_SENTINEL_TAIL_BYTES:]
            last_out_len = len(std_out)
        elif len(std_out) < last_out_len:
            # The capped buffer rotated; the full log is only in S3.
            cap_note = (
                f"    [ssm {description}] (stdout exceeded "
                f"{SSM_INLINE_OUTPUT_CAP_BYTES // 1024}KB cap — full log: "
                f"s3://{output_bucket}/{output_key_prefix}/)\n"
                if output_bucket
                else (
                    f"    [ssm {description}] (stdout exceeded "
                    f"{SSM_INLINE_OUTPUT_CAP_BYTES // 1024}KB cap — "
                    "configure --output-bucket for full log)\n"
                )
            )
            err.write(cap_note)
            err.flush()
            if measure_rss:
                # This response is a new view, not a delta: append all of it,
                # because the sentinel can be inside the rotated window.
                rss_tail = (rss_tail + std_out)[-RSS_SENTINEL_TAIL_BYTES:]
            last_out_len = len(std_out)

        if status == SUCCESS_STATUS:
            if measure_rss:
                _publish_memory(
                    description=description,
                    instance_id=instance_id,
                    rss_tail=rss_tail,
                    output_bucket=output_bucket,
                    output_key_prefix=output_key_prefix,
                    command_id=command_id,
                    diagnostics_bucket=diagnostics_bucket,
                    s3_client=s3_client,
                    sleep=sleep,
                    err=err,
                )
            return 0
        if status in TERMINAL_NON_SUCCESS:
            _report_failure(
                inv,
                status,
                description=description,
                instance_id=instance_id,
                command_id=command_id,
                std_out=std_out,
                start_monotonic=start_monotonic,
                monotonic=monotonic,
                output_bucket=output_bucket,
                output_key_prefix=output_key_prefix,
                timeout_seconds=timeout_seconds,
                resource_limit=resource_limit,
                diagnostics_bucket=diagnostics_bucket,
                diagnostics_prefix=diagnostics_prefix,
                s3_client=s3_client,
                sleep=sleep,
                err=err,
            )
            return 1
        if status not in PENDING_STATUSES:
            # Unknown status — treat as a hard failure, log it.
            err.write(
                f"ssm_dispatcher: {description!r} returned unknown status "
                f"{status!r}; treating as failure\n"
            )
            err.flush()
            return 1
        # Pending / InProgress / Delayed — keep polling.


def _classify_boto_exception(exc: BaseException) -> str:
    """Extract the ``Error.Code`` from a botocore ClientError.

    Returns the exception's class name when there is no error code.
    """
    response: object = getattr(exc, "response", None)
    if isinstance(response, dict):
        # The cast does nothing at runtime; a malformed "Error" raises here.
        code = cast("Mapping[str, Mapping[str, object]]", response).get("Error", {}).get("Code")
        if code:
            return str(code)
    return type(exc).__name__


def _read_script(args: argparse.Namespace) -> str:
    if args.script_file:
        with open(args.script_file, "r", encoding="utf-8") as fh:
            return fh.read()
    if args.script_stdin:
        return sys.stdin.read()
    raise SystemExit(
        "ssm_dispatcher: must pass either --script-file PATH or --script-stdin "
        "(with the script body on stdin)"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m krepis.ssm_dispatcher",
        description=(
            "Send a bash script to an SSM-registered EC2 instance via "
            "AWS-RunShellScript, poll until terminal, stream stdout to "
            "this process, and propagate the inner exit status. The "
            "institutional replacement for the ~54-line run_ssm bash "
            "helper mirrored across alpha-engine-* dispatcher scripts."
        ),
    )
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    run_p = subparsers.add_parser(
        "run",
        help="Dispatch a script to an instance and stream its output.",
    )
    run_p.add_argument(
        "--instance-id",
        required=True,
        help="Target EC2 instance ID (must be SSM-registered).",
    )
    run_p.add_argument(
        "--description",
        required=True,
        help=(
            "Short label for the SSM command Comment + dispatcher log "
            "lines (e.g., 'bootstrap', 'full-training')."
        ),
    )
    run_p.add_argument(
        "--timeout",
        type=int,
        default=3600,
        help="Total command budget in seconds — sets delivery TimeoutSeconds AND the runtime executionTimeout document parameter (default: 3600).",
    )
    run_p.add_argument(
        "--output-bucket",
        default=None,
        help=(
            "S3 bucket where SSM writes the full stdout/stderr beyond "
            "the inline 24KB cap. Optional; without it, only the inline "
            "delta is available."
        ),
    )
    run_p.add_argument(
        "--output-key-prefix",
        default=None,
        help="S3 key prefix under --output-bucket for the SSM output.",
    )
    run_p.add_argument(
        "--region",
        default=os.environ.get("AWS_REGION", "us-east-1"),
        help="AWS region (default: $AWS_REGION or us-east-1).",
    )
    run_p.add_argument(
        "--poll-interval",
        type=float,
        default=DEFAULT_POLL_INTERVAL_SECONDS,
        help=(
            "Seconds between get-command-invocation polls (default: "
            f"{DEFAULT_POLL_INTERVAL_SECONDS:g})."
        ),
    )
    run_p.add_argument(
        "--diagnostics-bucket",
        default=None,
        help=(
            "S3 bucket for the terminal-non-Success diagnostics JSON (L369). "
            "When set together with --diagnostics-prefix, every terminal "
            "non-Success outcome writes a JSON record with status + "
            "command_id + stdout/stderr tails + instance_id. Best-effort; "
            "S3 failure is swallowed (never masks the inner exit code)."
        ),
    )
    run_p.add_argument(
        "--diagnostics-prefix",
        default=None,
        help=(
            "S3 key prefix for diagnostics JSON. Typical shape from "
            "consumer dispatchers: '_spot_diagnostics/{repo}'. Key: "
            "'{prefix}/{YYYY-MM-DD}.json'."
        ),
    )
    run_p.add_argument(
        "--resource-limit",
        default=None,
        help=(
            "Free-text description of the resource bound the launcher knows "
            "and this module cannot see — in practice the spot instance type, "
            "e.g. 'instance-type=c5.4xlarge'. Rendered into the limit= field "
            "of a classified OOM/TIMEOUT cause."
        ),
    )
    script_grp = run_p.add_mutually_exclusive_group(required=True)
    script_grp.add_argument(
        "--script-file",
        default=None,
        help="Path to a local file containing the bash script body.",
    )
    script_grp.add_argument(
        "--script-stdin",
        action="store_true",
        help="Read the bash script body from stdin (heredoc-friendly).",
    )

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    script = _read_script(args)
    if not script.strip():
        print(
            "ssm_dispatcher: empty script body (refusing to dispatch a no-op)",
            file=sys.stderr,
        )
        return 2

    return run(
        instance_id=args.instance_id,
        description=args.description,
        script=script,
        timeout_seconds=args.timeout,
        output_bucket=args.output_bucket,
        output_key_prefix=args.output_key_prefix,
        region=args.region,
        poll_interval_seconds=args.poll_interval,
        diagnostics_bucket=args.diagnostics_bucket,
        diagnostics_prefix=args.diagnostics_prefix,
        resource_limit=args.resource_limit,
    )


if __name__ == "__main__":
    sys.exit(main())
