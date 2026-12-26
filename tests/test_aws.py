"""Tests for krepis.aws — the Lambda invoke-with-throttle-retry chokepoint."""

from __future__ import annotations

import io
import json
import re

import pytest

from krepis.aws import (
    DEFAULT_RETRYABLE_INVOKE_CODES,
    InvokeResult,
    LambdaEnvMergeError,
    LambdaInvokeError,
    invoke_lambda_with_retry,
    main,
    merge_lambda_environment,
    remove_lambda_environment_keys,
    LambdaAliasPinnedError,
)

_NOSLEEP = lambda _d: None  # noqa: E731


def _client_error(code: str, message: str = "boom"):
    from botocore.exceptions import ClientError

    return ClientError(
        error_response={"Error": {"Code": code, "Message": message}},
        operation_name="Invoke",
    )


class _FakeLambda:
    """A boto3 lambda client stand-in driven by a scripted sequence of
    behaviors: each element is either a ClientError to raise or a dict to
    return from ``invoke``. Records every call for assertions."""

    def __init__(self, script):
        self._script = list(script)
        self.calls = []

    def invoke(self, **kwargs):
        self.calls.append(kwargs)
        behavior = self._script.pop(0)
        if isinstance(behavior, Exception):
            raise behavior
        return behavior


def _ok_response(status=200, payload=b'{"status": "OK"}', function_error=None):
    resp = {"StatusCode": status, "Payload": io.BytesIO(payload)}
    if function_error is not None:
        resp["FunctionError"] = function_error
    resp["ExecutedVersion"] = "42"
    return resp


def test_success_first_try_returns_metadata_and_payload():
    client = _FakeLambda([_ok_response()])
    result = invoke_lambda_with_retry(
        "fn:live", '{"dry_run": true}', client=client, sleep=_NOSLEEP
    )
    assert isinstance(result, InvokeResult)
    assert result.status_code == 200
    assert result.function_error is None
    assert result.executed_version == "42"
    assert json.loads(result.payload)["status"] == "OK"
    assert len(client.calls) == 1
    # Payload is passed as bytes.
    assert client.calls[0]["Payload"] == b'{"dry_run": true}'


def test_metadata_json_shape_matches_aws_cli_stdout():
    result = InvokeResult(200, None, "42", b"{}")
    meta = json.loads(result.metadata_json())
    assert meta == {"StatusCode": 200, "FunctionError": "", "ExecutedVersion": "42"}


def test_function_error_is_surfaced_not_raised():
    # An in-function unhandled exception sets FunctionError on the metadata but
    # the invoke API call SUCCEEDED — we return it for the caller to judge, we
    # do NOT raise (that's a bad-status, not a failed invoke).
    client = _FakeLambda(
        [_ok_response(payload=b'{"errorMessage": "boom"}', function_error="Unhandled")]
    )
    result = invoke_lambda_with_retry("fn:live", "{}", client=client, sleep=_NOSLEEP)
    assert result.function_error == "Unhandled"
    assert len(client.calls) == 1


def test_throttle_then_success_retries():
    client = _FakeLambda(
        [
            _client_error("TooManyRequestsException", "Rate Exceeded"),
            _client_error("TooManyRequestsException", "Rate Exceeded"),
            _ok_response(),
        ]
    )
    delays = []
    result = invoke_lambda_with_retry(
        "fn:live", "{}", client=client, sleep=delays.append, max_attempts=6
    )
    assert result.status_code == 200
    assert len(client.calls) == 3
    assert len(delays) == 2  # slept before each retry, not after success
    assert all(d > 0 for d in delays)


def test_non_throttle_error_fails_loud_immediately_no_retry():
    client = _FakeLambda([_client_error("AccessDeniedException", "nope")])
    with pytest.raises(LambdaInvokeError) as ei:
        invoke_lambda_with_retry("fn:live", "{}", client=client, sleep=_NOSLEEP)
    assert ei.value.code == "AccessDeniedException"
    assert ei.value.attempts == 1
    assert len(client.calls) == 1  # NOT retried


def test_persistent_throttle_exhausts_and_fails_loud():
    client = _FakeLambda(
        [_client_error("TooManyRequestsException", "Rate Exceeded")] * 6
    )
    with pytest.raises(LambdaInvokeError) as ei:
        invoke_lambda_with_retry(
            "fn:live", "{}", client=client, sleep=_NOSLEEP, max_attempts=6
        )
    assert ei.value.code == "TooManyRequestsException"
    assert ei.value.attempts == 6
    assert len(client.calls) == 6  # exactly max_attempts


def test_max_attempts_must_be_positive():
    client = _FakeLambda([_ok_response()])
    with pytest.raises(ValueError):
        invoke_lambda_with_retry("fn:live", "{}", client=client, max_attempts=0)


def test_reserved_concurrency_code_is_default_retryable():
    assert "TooManyRequestsException" in DEFAULT_RETRYABLE_INVOKE_CODES


def test_cli_invoke_canary_writes_payload_and_prints_metadata(tmp_path, monkeypatch, capsys):
    from krepis import aws

    out_file = tmp_path / "canary.json"
    fake = _FakeLambda([_ok_response(payload=b'{"status": "SKIPPED"}')])
    monkeypatch.setattr(
        aws, "invoke_lambda_with_retry", _passthrough_using(fake)
    )
    rc = aws.main(
        [
            "invoke-canary",
            "--function-name",
            "fn:live",
            "--payload",
            '{"dry_run": true}',
            "--out",
            str(out_file),
        ]
    )
    assert rc == 0
    assert json.loads(out_file.read_bytes())["status"] == "SKIPPED"
    meta = json.loads(capsys.readouterr().out.strip())
    assert meta["StatusCode"] == 200
    assert meta["FunctionError"] == ""


def test_cli_invoke_canary_returns_1_on_uninvokable(tmp_path, monkeypatch):
    from krepis import aws

    def _raise(*_a, **_k):
        raise LambdaInvokeError("fn:live", 6, "TooManyRequestsException", "Rate Exceeded")

    monkeypatch.setattr(aws, "invoke_lambda_with_retry", _raise)
    rc = aws.main(
        [
            "invoke-canary",
            "--function-name",
            "fn:live",
            "--payload",
            "{}",
            "--out",
            str(tmp_path / "x.json"),
        ]
    )
    assert rc == 1


def _passthrough_using(fake_client):
    """Return an invoke_lambda_with_retry that forces the fake client (so the
    CLI test exercises real invoke logic without boto3/AWS)."""

    def _inner(function_name, payload, **kwargs):
        kwargs.pop("client", None)
        kwargs.pop("region", None)
        return invoke_lambda_with_retry(
            function_name, payload, client=fake_client, sleep=_NOSLEEP,
            **{k: v for k, v in kwargs.items() if k in {"max_attempts", "label"}},
        )

    return _inner


class FakeWaiter:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def wait(self, **kw):
        self.log.append(("wait", self.name, kw.get("FunctionName")))


class FakeLambda:
    """Duck-typed boto3 lambda client with a declared starting environment."""

    def __init__(self, variables=None, read_error=None, write_error=None):
        self.variables = dict(variables or {})
        self.read_error = read_error
        self.write_error = write_error
        self.calls = []
        self.aliases: "list[dict]" = []
        self.next_version = "518"

    def get_waiter(self, name):
        return FakeWaiter(self.calls, name)

    def get_function_configuration(self, FunctionName):  # noqa: N803
        if self.read_error:
            raise self.read_error
        self.calls.append(("read", FunctionName))
        return {"Environment": {"Variables": dict(self.variables)}}

    def update_function_configuration(self, FunctionName, Environment):  # noqa: N803
        if self.write_error:
            raise self.write_error
        self.calls.append(("write", FunctionName))
        self.variables = dict(Environment["Variables"])

    # ── alias / version surface (remove_lambda_environment_keys) ──────────
    def list_aliases(self, FunctionName):  # noqa: N803
        self.calls.append(("list_aliases", FunctionName))
        return {"Aliases": list(self.aliases)}

    def publish_version(self, FunctionName):  # noqa: N803
        self.calls.append(("publish", FunctionName))
        return {"Version": self.next_version}

    def update_alias(self, FunctionName, Name, FunctionVersion):  # noqa: N803
        self.calls.append(("update_alias", Name, FunctionVersion))
        for a in self.aliases:
            if a["Name"] == Name:
                a["FunctionVersion"] = FunctionVersion


class TestMergeLambdaEnvironment:
    """Merging Lambda environment updates must preserve live-only variables
    that the caller does not know about."""

    def test_existing_variables_survive(self):
        client = FakeLambda({"ANTHROPIC_API_KEY": "live-only", "RAG_DATABASE_URL": "x"})
        total = merge_lambda_environment(
            "alpha-engine-replay-concordance",
            {"KREPIS_COST_SINK_BUCKET": "alpha-engine-research"},
            client=client,
        )
        assert client.variables["ANTHROPIC_API_KEY"] == "live-only"
        assert client.variables["RAG_DATABASE_URL"] == "x"
        assert client.variables["KREPIS_COST_SINK_BUCKET"] == "alpha-engine-research"
        assert total == 3

    def test_merge_overwrites_only_the_named_keys(self):
        client = FakeLambda({"KREPIS_COST_SINK_PREFIX": "old"})
        merge_lambda_environment("f", {"KREPIS_COST_SINK_PREFIX": "new"}, client=client)
        assert client.variables == {"KREPIS_COST_SINK_PREFIX": "new"}

    def test_absent_environment_block_is_not_a_crash(self):
        class Bare(FakeLambda):
            def get_function_configuration(self, FunctionName):  # noqa: N803
                return {}

        client = Bare()
        merge_lambda_environment("f", {"A": "1"}, client=client)
        assert client.variables == {"A": "1"}

    @pytest.mark.parametrize("value", ["", None])
    def test_empty_value_is_refused(self, value):
        """An empty variable reads as unset at the consumer and silently
        disables whatever it gates."""
        with pytest.raises(LambdaEnvMergeError):
            merge_lambda_environment("f", {"K": value}, client=FakeLambda())

    def test_no_updates_is_refused(self):
        with pytest.raises(LambdaEnvMergeError):
            merge_lambda_environment("f", {}, client=FakeLambda())

    def test_read_failure_fails_loud_and_does_not_write(self):
        client = FakeLambda(read_error=RuntimeError("denied"))
        with pytest.raises(LambdaEnvMergeError):
            merge_lambda_environment("f", {"A": "1"}, client=client)
        assert not any(c[0] == "write" for c in client.calls)

    def test_write_failure_fails_loud(self):
        client = FakeLambda(write_error=RuntimeError("conflict"))
        with pytest.raises(LambdaEnvMergeError):
            merge_lambda_environment("f", {"A": "1"}, client=client)


class TestMergeLambdaEnvCli:
    def test_values_are_never_printed(self, capsys, monkeypatch):
        client = FakeLambda()
        monkeypatch.setattr(
            "krepis.aws.merge_lambda_environment",
            lambda fn, updates, region=None: len(updates),
        )
        rc = main([
            "merge-lambda-env",
            "--function-name", "alpha-engine-evaluator-director",
            "--set", "KREPIS_COST_SINK_BUCKET=alpha-engine-research",
        ])
        out = capsys.readouterr().out
        assert rc == 0
        assert "KREPIS_COST_SINK_BUCKET" in out
        assert "alpha-engine-research" not in out
        assert client.calls == []

    def test_malformed_pair_is_rejected(self):
        assert main([
            "merge-lambda-env", "--function-name", "f", "--set", "NOEQUALS",
        ]) == 2


class TestRemoveLambdaEnvironmentKeys:
    """Removing stale credentials prevents dependencies from reading them;
    removal must preserve other variables, refuse absent keys by default, and ensure
    edits reach traffic even when an alias pins a published version."""

    def _unpinned(self, variables):
        client = FakeLambda(variables)
        client.aliases = [{"Name": "live", "FunctionVersion": "$LATEST"}]
        return client

    def test_only_the_named_keys_are_removed(self):
        client = self._unpinned(
            {"GITHUB_TOKEN": "dead", "ANTHROPIC_API_KEY": "live-only", "FMP_API_KEY": "x"}
        )
        remaining, published = remove_lambda_environment_keys(
            "alpha-engine-predictor-inference", ["GITHUB_TOKEN"], client=client
        )
        assert "GITHUB_TOKEN" not in client.variables
        assert client.variables["ANTHROPIC_API_KEY"] == "live-only"
        assert client.variables["FMP_API_KEY"] == "x"
        assert (remaining, published) == (2, None)

    def test_absent_key_is_refused(self):
        """A no-op reported as a removal is how a credential stays live
        somewhere nobody is looking."""
        client = self._unpinned({"FMP_API_KEY": "x"})
        with pytest.raises(LambdaEnvMergeError, match="not set"):
            remove_lambda_environment_keys("f", ["GITHUB_TOKEN"], client=client)
        assert not any(c[0] == "write" for c in client.calls)

    def test_absent_key_is_allowed_when_missing_ok(self):
        client = self._unpinned({"FMP_API_KEY": "x"})
        remaining, _ = remove_lambda_environment_keys(
            "f", ["GITHUB_TOKEN"], client=client, missing_ok=True
        )
        assert remaining == 1

    def test_no_keys_is_refused(self):
        with pytest.raises(LambdaEnvMergeError):
            remove_lambda_environment_keys("f", [], client=FakeLambda())

    def test_pinned_alias_without_promotion_raises_instead_of_no_op(self):
        """update-function-configuration mutates $LATEST only. An edit
        that cannot reach traffic is a failure, not a success."""
        client = FakeLambda({"GITHUB_TOKEN": "dead"})
        client.aliases = [{"Name": "live", "FunctionVersion": "517"}]
        with pytest.raises(LambdaAliasPinnedError, match="live"):
            remove_lambda_environment_keys("f", ["GITHUB_TOKEN"], client=client)
        assert not any(c[0] == "write" for c in client.calls)

    def test_pinned_alias_with_promotion_runs_the_full_procedure(self):
        client = FakeLambda({"GITHUB_TOKEN": "dead", "FMP_API_KEY": "x"})
        client.aliases = [{"Name": "live", "FunctionVersion": "517"}]
        remaining, published = remove_lambda_environment_keys(
            "f", ["GITHUB_TOKEN"], client=client, promote_aliases=["live"]
        )
        assert (remaining, published) == (1, "518")
        order = [c[0] for c in client.calls if c[0] in {"write", "publish", "update_alias"}]
        assert order == ["write", "publish", "update_alias"]
        assert client.aliases[0]["FunctionVersion"] == "518"

    def test_defer_publish_permits_a_latest_only_edit_on_a_pinned_function(self):
        """A deploy script publishes and moves the alias itself a few steps
        later. That is a claim about the CALLER, so it is spelled out rather
        than inferred from an empty promote list."""
        client = FakeLambda({"GITHUB_TOKEN": "dead", "FMP_API_KEY": "x"})
        client.aliases = [{"Name": "live", "FunctionVersion": "517"}]
        remaining, published = remove_lambda_environment_keys(
            "f", ["GITHUB_TOKEN"], client=client, defer_publish=True
        )
        assert (remaining, published) == (1, None)
        assert "GITHUB_TOKEN" not in client.variables
        assert not any(c[0] in {"publish", "update_alias"} for c in client.calls)
        assert client.aliases[0]["FunctionVersion"] == "517"

    def test_defer_publish_needs_no_permission_to_list_aliases(self):
        """With `defer_publish`, the caller must publish and move the alias;
        enumerating without `lambda:ListAliases` would abort before those
        steps and leave traffic on a stale image, so alias state must not
        change the outcome."""

        class NoListAliases(FakeLambda):
            def list_aliases(self, FunctionName):  # noqa: N803
                raise RuntimeError("AccessDeniedException: lambda:ListAliases")

        client = NoListAliases({"GITHUB_TOKEN": "stale", "FMP_API_KEY": "x"})
        remaining, published = remove_lambda_environment_keys(
            "f", ["GITHUB_TOKEN"], client=client, defer_publish=True
        )
        assert (remaining, published) == (1, None)
        assert "GITHUB_TOKEN" not in client.variables
        assert not any(c[0] == "list_aliases" for c in client.calls)

    def test_without_defer_publish_a_listing_failure_still_fails_loud(self):
        """The refusal itself stays: without the caller's claim, whether the
        edit reaches traffic is unknowable and must not be guessed."""

        class NoListAliases(FakeLambda):
            def list_aliases(self, FunctionName):  # noqa: N803
                raise RuntimeError("AccessDeniedException: lambda:ListAliases")

        client = NoListAliases({"GITHUB_TOKEN": "stale"})
        with pytest.raises(LambdaEnvMergeError, match="could not list aliases"):
            remove_lambda_environment_keys("f", ["GITHUB_TOKEN"], client=client)
        assert not any(c[0] == "write" for c in client.calls)

    def test_assert_unaliased_needs_no_permission_to_list_aliases(self):
        """A caller with no alias or version promotion must be able to declare
        that traffic uses $LATEST without listing aliases it cannot read or
        claiming a deferred publish it will not perform.
        """

        class NoListAliases(FakeLambda):
            def list_aliases(self, FunctionName):  # noqa: N803
                raise RuntimeError("AccessDeniedException: lambda:ListAliases")

        client = NoListAliases({"GITHUB_TOKEN": "stale", "FMP_API_KEY": "x"})
        remaining, published = remove_lambda_environment_keys(
            "f", ["GITHUB_TOKEN"], client=client, assert_unaliased=True
        )
        assert (remaining, published) == (1, None)
        assert "GITHUB_TOKEN" not in client.variables
        assert not any(c[0] == "list_aliases" for c in client.calls)
        assert not any(c[0] in {"publish", "update_alias"} for c in client.calls)

    def test_assert_unaliased_is_refused_alongside_either_alias_claim(self):
        """At most one of the three can be true of a given function, so
        stating two is a caller bug rather than a preference."""
        for kwargs in (
            {"defer_publish": True},
            {"promote_aliases": ["live"]},
        ):
            client = FakeLambda({"GITHUB_TOKEN": "dead"})
            client.aliases = [{"Name": "live", "FunctionVersion": "517"}]
            with pytest.raises(LambdaEnvMergeError, match="caller bug"):
                remove_lambda_environment_keys(
                    "f", ["GITHUB_TOKEN"], client=client,
                    assert_unaliased=True, **kwargs,
                )
            assert not any(c[0] == "write" for c in client.calls)

    def test_claiming_neither_still_enumerates_and_still_refuses(self):
        """The carve-outs are per-caller, never a weakening of the default.

        A caller that asserts nothing gets the original behaviour: enumerate,
        and raise rather than guess. Guessing "no aliases" on an enumeration
        failure is the silent no-op the helper exists to prevent, and adding a
        second carve-out must not soften it for anyone who has not claimed it.
        """

        class NoListAliases(FakeLambda):
            def list_aliases(self, FunctionName):  # noqa: N803
                raise RuntimeError("AccessDeniedException: lambda:ListAliases")

        client = NoListAliases({"GITHUB_TOKEN": "stale"})
        with pytest.raises(LambdaEnvMergeError, match="could not list aliases"):
            remove_lambda_environment_keys("f", ["GITHUB_TOKEN"], client=client)
        assert not any(c[0] == "write" for c in client.calls)

    def test_assert_unaliased_does_not_suppress_a_real_pin_for_others(self):
        """A genuinely alias-pinned function, with a caller claiming nothing,
        still raises LambdaAliasPinnedError."""
        client = FakeLambda({"GITHUB_TOKEN": "dead"})
        client.aliases = [{"Name": "live", "FunctionVersion": "517"}]
        with pytest.raises(LambdaAliasPinnedError):
            remove_lambda_environment_keys("f", ["GITHUB_TOKEN"], client=client)
        assert not any(c[0] == "write" for c in client.calls)

    def test_defer_publish_and_promote_together_are_refused(self):
        client = FakeLambda({"GITHUB_TOKEN": "dead"})
        client.aliases = [{"Name": "live", "FunctionVersion": "517"}]
        with pytest.raises(LambdaEnvMergeError, match="mutually exclusive"):
            remove_lambda_environment_keys(
                "f",
                ["GITHUB_TOKEN"],
                client=client,
                promote_aliases=["live"],
                defer_publish=True,
            )
        assert not any(c[0] == "write" for c in client.calls)

    def test_promoting_an_alias_that_does_not_exist_is_refused(self):
        client = FakeLambda({"GITHUB_TOKEN": "dead"})
        client.aliases = [{"Name": "live", "FunctionVersion": "517"}]
        with pytest.raises(LambdaEnvMergeError, match="do not exist"):
            remove_lambda_environment_keys(
                "f", ["GITHUB_TOKEN"], client=client, promote_aliases=["staging"]
            )

    def test_a_client_that_cannot_list_aliases_refuses_to_claim_success(self):
        class NoAliases(FakeLambda):
            list_aliases = None

        client = NoAliases({"GITHUB_TOKEN": "dead"})
        with pytest.raises(LambdaEnvMergeError, match="unknowable"):
            remove_lambda_environment_keys("f", ["GITHUB_TOKEN"], client=client)

    def test_read_failure_fails_loud_and_does_not_write(self):
        client = FakeLambda({"GITHUB_TOKEN": "dead"}, read_error=RuntimeError("denied"))
        with pytest.raises(LambdaEnvMergeError):
            remove_lambda_environment_keys("f", ["GITHUB_TOKEN"], client=client)
        assert not any(c[0] == "write" for c in client.calls)

    def test_write_failure_fails_loud(self):
        client = self._unpinned({"GITHUB_TOKEN": "dead"})
        client.write_error = RuntimeError("conflict")
        with pytest.raises(LambdaEnvMergeError):
            remove_lambda_environment_keys("f", ["GITHUB_TOKEN"], client=client)


def _aws_module_source():
    """The text of the module under test, for the typing-acceptance checks."""
    from pathlib import Path

    from krepis import aws

    return Path(aws.__file__).read_text(encoding="utf-8")


# An import of a dependency that ships no type stubs (boto3/botocore).
_STUBLESS_IMPORT = re.compile(r"^\s*(?:from|import)\s+(?:boto3|botocore)(?:\.|\s|$)")


def test_review_acceptance_849_b36f269d():
    """Acceptance line 1: no `reportMissingTypeStubs` row is left for
    src/krepis/aws.py in the basedpyright baseline.

    The baseline is generated (Praxis rewrites it from the gate's own run) and
    records only what basedpyright still reports, so the row survives exactly
    while a stub-less import is left uncovered: the refused draft ignored one
    boto3 import per line and left `from botocore.exceptions import ClientError`
    bare, and the baseline kept its row for the file. Assert the precondition
    that removes the row — the rule is turned off once for the whole file and
    no line carries a stubs ignore of its own.
    """
    lines = _aws_module_source().splitlines()

    # A per-line stubs ignore is what the baseline row is made of.
    assert not [
        line.strip()
        for line in lines
        if "reportMissingTypeStubs" in line and "pyright: ignore" in line
    ]

    # Non-vacuous: the module really does import stub-less packages, so the
    # row can only be gone if the rule is stated for the whole file.
    assert [line.strip() for line in lines if _STUBLESS_IMPORT.match(line)]

    assert any(
        line.strip() == "# pyright: reportMissingTypeStubs=false" for line in lines
    ), (
        "aws.py imports boto3/botocore, which ship no stubs: with no file-wide "
        "statement of the rule, basedpyright reports reportMissingTypeStubs for "
        "this file and the baseline keeps a row for it"
    )


def test_review_acceptance_849_70af108d():
    """Acceptance line 2: the boto3 client is typed the way locks.py does it
    — the ONE Protocol this file already had (``_LambdaClient``), a cast to
    it inside the factory that returns it, and one rule-scoped
    ``pyright: ignore`` with its reason.

    A second client Protocol, a factory handing callers ``object`` to cast
    again, or an added per-import missing-stubs ignore are the defects.
    """
    import typing

    from krepis import aws

    source = _aws_module_source()

    # The client surface is one Protocol: the `_LambdaClient` this file had.
    client_protocols = sorted(
        name
        for name, obj in vars(aws).items()
        if isinstance(obj, type)
        and getattr(obj, "_is_protocol", False)
        and name.endswith("Client")
    )
    assert client_protocols == ["_LambdaClient"]

    # The factory returns that Protocol, so no caller casts a client again.
    assert typing.get_type_hints(aws._lambda_client)["return"] is aws._LambdaClient

    # Exactly one rule-scoped ignore, with its reason: the boto3 client
    # factory call.
    ignores = [
        line.strip() for line in source.splitlines() if "pyright: ignore" in line
    ]
    assert len(ignores) == 1, ignores
    assert "reportUnknownMemberType" in ignores[0]


class TestRemoveLambdaEnvCli:
    def test_values_are_never_printed_and_keys_are(self, capsys, monkeypatch):
        monkeypatch.setattr(
            "krepis.aws.remove_lambda_environment_keys",
            lambda fn, keys, region=None, promote_aliases=None, missing_ok=False, defer_publish=False, assert_unaliased=False: (
                13,
                "518" if promote_aliases else None,
            ),
        )
        rc = main([
            "remove-lambda-env",
            "--function-name", "alpha-engine-predictor-inference",
            "--unset", "GITHUB_TOKEN",
            "--promote-alias", "live",
        ])
        out = capsys.readouterr().out
        assert rc == 0
        assert "GITHUB_TOKEN" in out
        assert "518" in out
        assert "13 remain" in out

    def test_a_refusal_exits_non_zero(self, capsys, monkeypatch):
        def _boom(fn, keys, region=None, promote_aliases=None, missing_ok=False, defer_publish=False, assert_unaliased=False):
            raise LambdaAliasPinnedError("alias live is pinned")

        monkeypatch.setattr("krepis.aws.remove_lambda_environment_keys", _boom)
        rc = main([
            "remove-lambda-env",
            "--function-name", "f",
            "--unset", "GITHUB_TOKEN",
        ])
        assert rc == 1
        assert "pinned" in capsys.readouterr().err
