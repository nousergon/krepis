"""Redaction, with the real gitleaks and the packaged rules."""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from typing import Any

import pytest

from krepis import session_dlp as dlp

KEY = "sk-ant-api03-" + "planted" * 3
MARK = "[proxy-redacted:nousergon-anthropic-api-key:34chars]"
needs_gitleaks = pytest.mark.skipif(not shutil.which("gitleaks"), reason="test.yml installs gitleaks")


@pytest.fixture(autouse=True)
def packaged_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    packaged = dlp.packaged_gitleaks_dir()
    assert packaged
    monkeypatch.delenv("KREPIS_DLP_DISABLED", raising=False)
    monkeypatch.setattr(dlp, "GITLEAKS_DIR", packaged)
    monkeypatch.setattr(dlp, "GITLEAKS_CONFIG", os.path.join(packaged, "gitleaks-egress.toml"))
    monkeypatch.setattr(dlp, "_cache", dlp._LeafScanCache())


@needs_gitleaks
def test_a_secret_is_replaced_wherever_it_is_and_the_text_around_it_stays() -> None:
    """A copy is left if a repeated string is scanned once, or if only its first place is redacted."""
    payload: dict[str, Any] = {
        "system": f"use {KEY} now",
        "messages": [
            {"role": "user", "content": f"line one\nkey {KEY} and {KEY}\nline three"},
            {"role": "user", "content": "nothing here"},
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"arguments": json.dumps({"id": KEY})}}]},
            {"role": "tool", "tool_call_id": "c1", "content": f"use {KEY} now"},
        ],
    }
    expected = json.loads(json.dumps(payload).replace(KEY, MARK))
    verdict = dlp.redact_request(payload)
    assert verdict.ok and verdict.redacted == ("nousergon-anthropic-api-key",)
    assert payload == expected


@needs_gitleaks
def test_a_secret_that_only_its_field_name_gives_away_is_replaced() -> None:
    value = "q7Zp2Lx9Vb4Nc8Rt1Ky6Wm3Hd5"
    payload: dict[str, Any] = {"input": [{"arguments": {"api_key": value, "path": "src/main.py"}}]}
    assert dlp.redact_request(payload).ok
    assert value not in json.dumps(payload) and payload["input"][0]["arguments"]["path"] == "src/main.py"


@needs_gitleaks
@pytest.mark.parametrize("payload", [
    {"previous_response_id": KEY},
    {"input": [{"type": "reasoning", "encrypted_content": KEY}]},
    {"messages": [{"role": "tool", "tool_call_id": KEY, "content": KEY}]},
    {"messages": [{"role": "assistant", "content": [{"type": "thinking", "thinking": "x", "signature": KEY}]}]},
    {"messages": [{"role": "assistant", "thinking_blocks": [{"type": "redacted_thinking", "data": KEY}]}]},
], ids=["response-id", "encrypted-reasoning", "call-id", "signature", "thinking-block"])
def test_a_field_the_provider_checks_is_refused_and_not_broken(payload: dict[str, Any]) -> None:
    before = copy.deepcopy(payload)
    verdict = dlp.redact_request(payload)
    assert verdict.blocked and KEY not in verdict.reason
    assert payload == before


@pytest.mark.parametrize("secrets", [["other line"], [""], ["cdefgh", "abcdef"]],
                         ids=["not-in-the-text", "not-named", "overlapping"])
def test_the_whole_text_goes_if_a_part_of_a_secret_could_stay(secrets: list[str]) -> None:
    [leaf] = dlp._leaves({"text": "x abcdefgh y"})
    hits = tuple(dlp._Hit(leaf.labelled(), secret, "rule") for secret in secrets)
    assert dlp._redacted(leaf, hits) == "[proxy-redacted: secret-content]"


def test_a_request_that_never_scans_clean_is_not_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    def always(leaves: list[str]) -> dlp._Scan:
        return dlp._Scan(dlp.DLP_BLOCKED, "found", 1.0, 0.0, (dlp._Hit(leaves[0], leaves[0][-1], "rule"),))

    monkeypatch.setattr(dlp, "_scan", always)
    assert dlp.redact_request({"text": "abc"}).blocked


def test_a_request_is_not_called_clean_while_the_scan_is_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KREPIS_DLP_DISABLED", "1")
    assert not dlp.redact_request({"text": KEY}).ok


@needs_gitleaks
def test_requests_at_once_share_a_scan_and_none_gets_the_finding_of_another(monkeypatch: pytest.MonkeyPatch) -> None:
    """A process for each request ran out of time on a busy host. A shared file would let a rule match across two."""
    scanner, run, runs = dlp._Scanner(), subprocess.run, []

    def counted(*args: Any, **options: Any) -> Any:
        while not runs and len(scanner._waiting) < 11:  # the others arrive during the first scan
            time.sleep(0.01)
        runs.append(args)
        return run(*args, **options)

    monkeypatch.setattr(dlp, "_scanner", scanner)
    monkeypatch.setattr(subprocess, "run", counted)
    texts = [f"{i} {KEY}" if i % 3 == 0 else f"{i} -----BEGIN RSA PRIVATE KEY-----" if i % 3 == 1
             else f"{i} {'MIIE' * 20}\n-----END RSA PRIVATE KEY-----" for i in range(12)]
    payloads: list[dict[str, object]] = [{"content": text} for text in texts]
    with ThreadPoolExecutor(12) as pool:
        verdicts = list(pool.map(dlp.redact_request, payloads))
    assert len(runs) <= 4  # not one for each request: a first scan, the others together, and the redacted ones once more
    assert all(verdict.ok for verdict in verdicts)
    assert payloads == [{"content": text.replace(KEY, MARK)} for text in texts]


@pytest.mark.parametrize("problem", [subprocess.TimeoutExpired("gitleaks", 1), OSError("disk full")])
def test_a_scan_that_fails_lets_none_of_its_requests_pass(monkeypatch: pytest.MonkeyPatch, problem: Exception) -> None:
    def fails(*_: object, **__: object) -> None:
        raise problem

    scanner = dlp._Scanner()
    monkeypatch.setattr(subprocess, "run", fails)
    other = dlp._Turn(b"other")
    scanner._waiting.append(other)
    with suppress(OSError):
        assert scanner.scan(b"mine").error
    assert other.taken and other.error


def test_a_very_long_request_is_scanned_alone() -> None:
    """It could make the short ones run out of time with it."""
    scanner = dlp._Scanner()
    short, long = [dlp._Turn(b"x") for _ in range(3)], dlp._Turn(b"x" * (scanner.BATCH_BYTES + 1))
    scanner._waiting.extend([*short, long, *short])
    assert [len(scanner._take()) for _ in range(3)] == [3, 1, 3]
