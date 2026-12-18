"""A subscription response must come from the independently completed receipt."""
from contextlib import closing
import json
import sqlite3
import time

import pytest

from krepis.codex_adapter import CodexAdapter, CodexSpec
from krepis.content_service import NativeRoute, WorkloadBinding
from krepis.native_receipts import ReceiptRefused, ReceiptStore
from krepis.subscription_wire import SubscriptionRequest
from krepis.subscription_worker import SubscriptionDeployment, dispatch
from krepis.workload_admission import ContentCandidate, ContentProfile


def test_dispatch_withholds_cli_text_until_allowed_receipt_and_fences_replay(tmp_path, monkeypatch):
    for name in ("home", "login", "work"):
        (tmp_path / name).mkdir(mode=0o700)
    # A regular file: /bin/sh is a symlink on Ubuntu runners, which the spec refuses.
    binary = tmp_path / "codex"
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o700)
    spec = CodexSpec(binary, tmp_path / "home", tmp_path / "login", tmp_path / "work",
                     "qualified", "http://127.0.0.1", "fixture", "cli", "evidence")
    candidate = ContentCandidate("cli", frozenset({"fixture"}), "chat", "content", "subscription",
                                 "evidence", registry_id="route", registry_revision="a" * 64)
    route = NativeRoute(candidate, "qualified", "release", frozenset({"observed"}))
    profile = ContentProfile("proxy", "v1", "chat", frozenset({"cli"}), frozenset({"fixture"}),
                             frozenset({"text"}), frozenset({"request"}), 1000, 1000, 10)
    deployment = SubscriptionDeployment(route, spec, WorkloadBinding(profile, "text", "request"))
    path = tmp_path / "receipts.sqlite"

    def db():
        return closing(sqlite3.connect(path, isolation_level=None, timeout=0))

    def attempt(execution_id, served_model):
        request = SubscriptionRequest("route", execution_id, time.monotonic_ns() + 10**10, "prompt")

        def fake_cli(self, submitted, content, *args):
            assert content == "prompt"
            with db() as egress:
                store = ReceiptStore(egress)
                receipt = store.claim(submitted.execution_id, "thread", spec.upstream_host)
                if served_model is not None:
                    store.complete(receipt, served_model=served_model, response_id="upstream-response")
            return ("\n".join(map(json.dumps, [
                {"type": "thread.started", "thread_id": "thread"},
                {"type": "turn.started"},
                {"type": "item.completed", "item": {"type": "agent_message", "text": "answer"}},
                {"type": "turn.completed"},
            ]))).encode()

        monkeypatch.setattr(CodexAdapter, "_run", fake_cli)
        with db() as writer, closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True,
                                                     isolation_level=None, timeout=0)) as reader:
            return dispatch(request, deployment, writer=ReceiptStore(writer),
                            reader=ReceiptStore(reader, initialize=False), cancelled=lambda: False)

    with db() as initial:
        ReceiptStore(initial)
    with pytest.raises(ValueError, match="served-route evidence"):
        attempt("a" * 32, None)
    with pytest.raises(ReceiptRefused, match="already authorized"):
        attempt("a" * 32, "observed")
    with pytest.raises(ValueError, match="served-route evidence"):
        attempt("b" * 32, "other")
    result = attempt("c" * 32, "observed")
    assert (result.served_model, result.text) == ("observed", "answer")


def test_window_markers_are_each_runners_own_subset_of_its_usage_markers():
    """The worker names a seat-window refusal only from the adapter's own markers, so editing an
    adapter's marker cannot turn that refusal into outcome_unknown."""
    from krepis.native_runners import RUNNERS

    for runner in RUNNERS.values():
        assert runner.window_markers and set(runner.window_markers) <= set(runner.usage_limit_markers), runner.kind
    assert "rate_limit_error" not in RUNNERS["claude"].window_markers  # a generic 429 is not a window
