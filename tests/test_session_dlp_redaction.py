"""Redaction, with the real gitleaks and the packaged rules."""
from __future__ import annotations

import copy
import json
import os
import shutil
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from krepis import session_dlp as dlp

KEY = dlp.MADE_UP_SECRET
PRIVATE = "RSA PRIVATE" + " KEY"  # in parts, so the repository's own secret scan does not see a key here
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
    assert verdict.ok and verdict.rules == ("nousergon-anthropic-api-key",)
    assert payload == expected


@needs_gitleaks
@pytest.mark.parametrize(("before", "secret"), [
    ("IbPassword" + " = ", "madeup-pass-9"),
    ("IQoJb3JpZ2lu" + "X2Vj", "Zq7Lx9Vb4N" * 12),
    ("ZXlK" + "aGJHY2lPaU", "pJVXpJMU5pSjkuZXlK" * 4),
    ("ZXlK" + "aGJHY2lPaU", "a" * 50),  # gitleaks measures a limit for randomness on the secret, so without the group it would be here
    ("https://example.webhook." + "office.com/webhookb2/", "@".join(["zq12xw34-zq12-xw34-vt56-zq12xw34vt56"] * 2)
     + "/IncomingWebhook/" + "zq12xw34" * 4 + "/zq12xw34-zq12-xw34-vt56-zq12xw34vt56"),
], ids=["config-line", "session-token", "encoded-token", "encoded-token-of-one-letter", "webhook"])
def test_the_whole_match_of_a_rule_is_redacted_and_not_its_first_group(before: str, secret: str) -> None:
    payload: dict[str, object] = {"content": f"x {before}{secret} y"}
    assert dlp.redact_request(payload).ok
    assert secret[-9:] not in str(payload)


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
    assert verdict.rules == ("nousergon-anthropic-api-key",)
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
        runs.append(args)
        for _ in range(500):  # the others arrive during the first two scans
            if len(runs) > 2 or len(scanner._waiting) >= 10:
                break
            time.sleep(0.01)
        return run(*args, **options)

    monkeypatch.setattr(dlp, "_scanner", scanner)
    monkeypatch.setattr(subprocess, "run", counted)
    texts = [f"{i} {KEY}" if i % 3 == 0 else f"{i} -----BEGIN {PRIVATE}-----" if i % 3 == 1
             else f"{i} {'MIIE' * 20}\n-----END {PRIVATE}-----" for i in range(12)]
    payloads: list[dict[str, object]] = [{"content": text} for text in texts]
    with ThreadPoolExecutor(12) as pool:
        verdicts = list(pool.map(dlp.redact_request, payloads))
    assert len(runs) <= 8  # 16 when each request has its own: 12, and 4 again after the redaction
    assert all(verdict.ok for verdict in verdicts)
    assert payloads == [{"content": text.replace(KEY, MARK)} for text in texts]


def gitleaks_says(monkeypatch: pytest.MonkeyPatch, code: int, report: str, unread: int = 0, slow: bytes = b"\0") -> None:
    """Replace gitleaks by one that reports this. A process that is given the text *slow* runs out of time."""
    def run(argv: list[str], **_: object) -> SimpleNamespace:
        texts = [file.read_bytes() for file in Path(argv[argv.index("--source") + 1]).iterdir()]
        if any(slow in text for text in texts):
            raise subprocess.TimeoutExpired("gitleaks", 1)
        _ = Path(argv[argv.index("--report-path") + 1]).write_text(report)
        return SimpleNamespace(returncode=code, stdout="", stderr=f"scanned ~{sum(map(len, texts)) - unread} bytes")

    monkeypatch.setattr(subprocess, "run", run)


@pytest.mark.parametrize(("code", "report", "unread"), [
    (1, "[]", 0), (1, '[{"File": "x/7.txt"}]', 0), (0, '[{"File": "x/0.txt"}]', 0), (0, "", 0), (2, "[]", 0), (0, "[]", 1),
], ids=["found-nothing", "unknown-request", "found-and-clean", "no-report", "error", "text-not-read"])
def test_an_answer_that_does_not_cover_every_request_lets_none_pass(
        monkeypatch: pytest.MonkeyPatch, code: int, report: str, unread: int) -> None:
    gitleaks_says(monkeypatch, code, report, unread)
    batch = [dlp._Turn(b"one"), dlp._Turn(b"two")]
    dlp._Scanner._run(batch)
    assert all(turn.error for turn in batch)


def test_a_slow_request_does_not_take_the_others_with_it(monkeypatch: pytest.MonkeyPatch) -> None:
    gitleaks_says(monkeypatch, 0, "[]", slow=b"slow")
    batch = [dlp._Turn(b"one"), dlp._Turn(b"slow"), dlp._Turn(b"two")]
    dlp._Scanner._run(batch)
    assert [turn.error for turn in batch] == ["", "gitleaks scan timed out", ""]


def test_a_quick_request_does_not_wait_for_the_slow_one_scanned_after_it(monkeypatch: pytest.MonkeyPatch) -> None:
    gitleaks_says(monkeypatch, 0, "[]", slow=b"slow")
    run, quick, released = subprocess.run, dlp._Turn(b"quick"), []

    def recorded(*args: Any, **options: Any) -> Any:
        released.append(quick.done.is_set())
        return run(*args, **options)

    monkeypatch.setattr(subprocess, "run", recorded)
    dlp._Scanner._run([quick, dlp._Turn(b"slow")])
    assert released == [False, False, True]  # both at once, then the quick one, then the slow one
    assert not quick.error


def test_a_forked_child_can_scan_while_its_parent_does() -> None:
    """A slot that a thread of the parent held at the fork would stay taken in the child for ever."""
    scanner = dlp._scanner
    for _ in range(scanner.PROCESSES):
        assert scanner._slots.acquire(timeout=10)
    try:
        child = os.fork()
        if not child:
            code = 1
            try:
                mine = dlp._scanner
                if mine is not scanner and all(mine._slots.acquire(blocking=False) for _ in range(mine.PROCESSES)):
                    code = 0
            finally:
                os._exit(code)
        deadline = time.monotonic() + 10
        while (ended := os.waitpid(child, os.WNOHANG)) == (0, 0):
            if time.monotonic() > deadline:
                os.kill(child, signal.SIGKILL)
                _ = os.waitpid(child, 0)
                pytest.fail("the child did not finish")
            time.sleep(0.01)
        assert os.waitstatus_to_exitcode(ended[1]) == 0
    finally:
        scanner._slots.release(scanner.PROCESSES)


@needs_gitleaks
def test_a_text_that_starts_like_a_pdf_is_scanned() -> None:
    """gitleaks skips a file that starts like a binary one."""
    verdict, *_ = dlp.scan_request(json.dumps({"content": f"%PDF-1.4 {KEY}"}).encode())
    assert verdict == dlp.DLP_BLOCKED


def test_a_finding_outside_every_text_leaves_none_of_them_known_as_clean(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dlp, "_cache", dlp._LeafScanCache())
    monkeypatch.setattr(dlp, "_verify_gitleaks_config_chain", lambda: None)
    gitleaks_says(monkeypatch, 1, json.dumps([
        {"File": "x/0.txt", "StartLine": 2, "EndLine": 2, "Secret": "one"},
        {"File": "x/0.txt", "StartLine": 9, "EndLine": 9, "Secret": "two"}]))
    assert dlp._scan(["one", "two"]).verdict == dlp.DLP_BLOCKED
    assert dlp._cache.stats()["size"] == 0


def test_a_scan_that_breaks_refuses_its_requests_and_leaves_none_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    def fails(*_: object, **__: object) -> None:
        raise OSError("disk full")

    scanner = dlp._Scanner()
    monkeypatch.setattr(subprocess, "run", fails)
    other = dlp._Turn(b"other")
    scanner._waiting.append(other)
    with pytest.raises(OSError):
        _ = scanner.scan(b"mine")
    assert other.done.is_set() and other.error


def test_a_long_request_is_scanned_alone() -> None:
    """The short ones would wait for it."""
    scanner = dlp._Scanner()
    short, long = [dlp._Turn(b"x") for _ in range(3)], dlp._Turn(b"x" * (scanner.BATCH_BYTES + 1))
    scanner._waiting.extend([*short, long, *short])
    assert [len(scanner._take()) for _ in range(3)] == [3, 1, 3]
