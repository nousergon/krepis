"""The packaged DLP ruleset is the CANONICAL copy.

Other repositories compare their copy of ``gitleaks-custom.toml`` with this one
in CI and fail on any rule-level difference. A rule dropped or loosened here
would propagate as "the canonical ruleset", so these tests pin the properties
that are easy to lose:

* the Telegram rule has no trailing ``\\b``, because a token can end in ``-``;
* ``nousergon-aws-access-key-id`` exists, because the entropy gate of the stock
  rule misses most key ids;
* the Anthropic rule requires ``{8,}`` body chars, and the IBKR rule excludes
  ``<...>`` placeholders. Without them a diff of the rule file itself is
  blocked.
"""

from __future__ import annotations

import json
import os
import random
import re
import string
import tomllib
from pathlib import Path

import pytest

import krepis.session_dlp as session_dlp

#: Exactly the reconciled rule set. Adding or removing a rule is a change to a
#: security control in four repos at once, so it has to be made here on purpose.
RECONCILED_RULE_IDS = (
    "nousergon-telegram-bot-token",
    "nousergon-openrouter-api-key",
    "nousergon-anthropic-api-key",
    "nousergon-anthropic-oauth-token",
    "nousergon-deepseek-api-key",
    "nousergon-aws-session-token",
    "nousergon-ibkr-config-credential-line",
    "nousergon-ssm-secure-string-response",
    "nousergon-aws-access-key-id",
)


def _packaged(name: str) -> str:
    d = session_dlp.packaged_gitleaks_dir()
    assert d is not None, "packaged dlp_config/ not readable"
    return os.path.join(d, name)


@pytest.fixture(scope="module")
def custom() -> dict:
    with open(_packaged("gitleaks-custom.toml"), "rb") as fh:
        return tomllib.load(fh)


@pytest.fixture(scope="module")
def rules(custom) -> dict:
    return {r["id"]: r for r in custom["rules"]}


class TestReconciledRuleset:
    def test_both_files_parse(self):
        for name in ("gitleaks-custom.toml", "gitleaks-egress.toml"):
            with open(_packaged(name), "rb") as fh:
                tomllib.load(fh)

    def test_custom_extends_the_stock_ruleset(self, custom):
        assert custom["extend"] == {"useDefault": True}

    def test_rule_set_is_exactly_the_reconciled_one(self, custom):
        assert tuple(r["id"] for r in custom["rules"]) == RECONCILED_RULE_IDS

    def test_telegram_has_no_trailing_word_boundary(self, rules):
        """``-`` is a non-word char, so a trailing ``\\b`` can never follow a
        token ending in it. RE2 has no lookahead; the rule has no anchor."""
        regex = rules["nousergon-telegram-bot-token"]["regex"]
        assert not regex.endswith(r"\b"), regex
        assert re.fullmatch(regex, "123456789:" + "a" * 34 + "-")

    def test_anthropic_requires_a_short_open_ended_body(self, rules):
        """``{8,}`` keeps a bare prefix in prose from firing. It must stay
        OPEN-ENDED and SHORT: a long bounded quantifier (the 93-char form) is
        measured to silently not fire under ``useDefault = true`` on gitleaks
        8.30.1. A "cleanup" that tightens it disables the rule.
        """
        regex = rules["nousergon-anthropic-api-key"]["regex"]
        assert regex.endswith("{8,}"), regex
        assert not re.search(r"\{\d{2,}(,\d*)?\}", regex), (
            f"long quantifier in the Anthropic rule: {regex}"
        )

    def test_ibkr_excludes_placeholders(self, rules):
        regex = rules["nousergon-ibkr-config-credential-line"]["regex"]
        assert re.search(regex, "IbPassword" + " = hunter2")
        assert not re.search(regex, "IbPassword = <value>")

    def test_a_whole_key_in_a_file_here_sets_off_the_alarm_for_each_agent_that_reads_it(self, rules):
        """Seen 2026-12-26. A test builds its fake key from parts."""
        found = [
            (path.name, rule_id)
            for path in sorted(Path(__file__).parent.rglob("*.py"))
            for rule_id, rule in rules.items()
            for match in re.finditer(rule["regex"], path.read_text())
            if not any(re.search(allowed, match[0]) for one in rule.get("allowlists", []) for allowed in one["regexes"])
        ]
        assert found == []

    def test_aws_key_id_rule_is_ungated_with_a_match_target_allowlist(self, rules):
        """No entropy floor -- that floor is exactly what makes the stock rule
        fire on 5-25% of key ids. And ``regexTarget = "match"`` is the only
        allowlist form gitleaks 8.30.1 honours here."""
        rule = rules["nousergon-aws-access-key-id"]
        assert "entropy" not in rule and "keywords" not in rule
        (allow,) = rule["allowlists"]
        assert allow["regexTarget"] == "match"
        assert any("IOSFODNN7EXAMPLE" in r for r in allow["regexes"])


# ── End to end on the real engine ───────────────────────────────────────────
#
# Randomised: one fixed string can hide a rule that misses other tokens of the
# same class. Values are assembled from fragments so this file carries no
# secret-shaped literal for the repo's own gitleaks CI.

_B62 = string.ascii_letters + string.digits
_UPPER = string.ascii_uppercase + string.digits
_ANTHROPIC = "sk-" + "ant-" + "api03-"
_ANTHROPIC_OAUTH = "sk-" + "ant-" + "oat01-"
_AKIA = "AK" + "IA"


def _r(n: int, alpha: str = _B62) -> str:
    return "".join(random.choice(alpha) for _ in range(n))


@pytest.fixture
def packaged_scan(monkeypatch):
    packaged = session_dlp.packaged_gitleaks_dir()
    monkeypatch.setattr(session_dlp, "GITLEAKS_DIR", packaged)
    monkeypatch.setattr(
        session_dlp, "GITLEAKS_CONFIG", os.path.join(packaged, "gitleaks-egress.toml")
    )
    monkeypatch.delenv("KREPIS_DLP_DISABLED", raising=False)
    session_dlp._cache._config_sig = None
    session_dlp._cache._clean.clear()

    def scan(text: str):
        body = json.dumps({"messages": [{"role": "user", "content": text}]}).encode()
        verdict, reason, _ms, _ratio = session_dlp.scan_request(body)
        return verdict, reason

    return scan


_POSITIVES = {
    "telegram token ending in '-'":
        lambda: f"{random.randint(10**8, 10**10)}:{_r(34, _B62 + '_-')}-",
    "aws key id": lambda: f"AWS_ACCESS_KEY_ID={_AKIA}{_r(16, _UPPER)}",
    "aws key id in a presigned url": lambda: (
        f"https://b.s3.amazonaws.com/k?X-Amz-Credential={_AKIA}{_r(16, _UPPER)}"
        "%2F20261015%2Fus-east-1%2Fs3%2Faws4_request"),
    "anthropic key at the minimum body": lambda: f"x {_ANTHROPIC}{_r(8)} y",
    "anthropic key at a real length": lambda: f"{_ANTHROPIC}{_r(93)}AA",
    "ibkr credential line": lambda: "IbPassword" + f" = {random.choice(_B62)}{_r(12)}",
}

_NEGATIVES = {
    "anthropic prefix in prose": lambda: f'the prefix is "{_ANTHROPIC}" then a body',
    "anthropic prefix with a short body": lambda: f"see {_ANTHROPIC}{_r(5)} here",
    "ibkr placeholder": lambda: "FIXPassword = <your-password>",
    "aws published example key id": lambda: f"id {_AKIA}IOSFODNN7EXAMPLE in the docs",
}


@pytest.mark.skipif(
    not session_dlp.shutil.which("gitleaks"),
    reason="gitleaks binary not on PATH (test.yml installs 8.30.1)",
)
class TestReconciledRulesOnTheRealEngine:
    @pytest.mark.parametrize("label", sorted(_POSITIVES))
    def test_credential_is_blocked_every_time(self, packaged_scan, label):
        for _ in range(5):
            verdict, reason = packaged_scan(_POSITIVES[label]())
            assert verdict == session_dlp.DLP_BLOCKED, f"{label}: {verdict} {reason}"

    @pytest.mark.parametrize("label", sorted(_NEGATIVES))
    def test_description_of_a_secret_is_not_blocked(self, packaged_scan, label):
        for _ in range(3):
            verdict, reason = packaged_scan(_NEGATIVES[label]())
            assert verdict == session_dlp.DLP_OK, f"{label}: {verdict} {reason}"

    def test_the_rule_file_does_not_match_itself(self, packaged_scan):
        """An agent reading a diff of this file must not be blocked by it: the
        rules must not match themselves."""
        with open(_packaged("gitleaks-custom.toml"), encoding="utf-8") as fh:
            verdict, reason = packaged_scan(fh.read())
        assert verdict == session_dlp.DLP_OK, reason

    def test_claude_plan_oauth_token_is_blocked(self, packaged_scan):
        for _ in range(5):
            verdict, reason = packaged_scan(f"x {_ANTHROPIC_OAUTH}{_r(8, _B62 + '_-')} y")
            assert verdict == session_dlp.DLP_BLOCKED, reason
            verdict, reason = packaged_scan(f"{_ANTHROPIC_OAUTH}{_r(95, _B62 + '_-')}AA")
            assert verdict == session_dlp.DLP_BLOCKED, reason
        verdict, reason = packaged_scan(f'the prefix is "{_ANTHROPIC_OAUTH}" then a body')
        assert verdict == session_dlp.DLP_OK, reason
        verdict, reason = packaged_scan(f"see {_ANTHROPIC_OAUTH}{_r(5)} here")
        assert verdict == session_dlp.DLP_OK, reason

