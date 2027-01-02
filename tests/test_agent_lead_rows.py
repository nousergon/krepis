"""A lead's run stays in the database after its run folder has dropped it."""
from __future__ import annotations

import json
import os
from contextlib import closing
from pathlib import Path

import pytest

from krepis.agent_slot import lead_rows, lead_run

FIRE = "0123456789abcdef"
TRACE_ID = "ab" * 16


@pytest.fixture
def connect():
    dsn = os.environ.get("KREPIS_TEST_DSN")
    if not dsn:
        if os.environ.get("CI"):
            pytest.fail("KREPIS_TEST_DSN is unset in CI")
        pytest.skip("set KREPIS_TEST_DSN to a scratch PostgreSQL database")
    psycopg = pytest.importorskip("psycopg")
    with closing(psycopg.connect(dsn)) as held:
        held.autocommit = True
        # One database for every pytest worker: a test waits here until the one before it has closed.
        held.cursor().execute("SELECT pg_advisory_lock(1)")
        held.cursor().execute("DROP SCHEMA IF EXISTS praxis CASCADE; CREATE SCHEMA praxis")
        yield lambda: psycopg.connect(dsn, options="-c lock_timeout=1s")
        held.cursor().execute("DROP SCHEMA praxis CASCADE")


def stored(connect) -> list[dict[str, object]]:
    with closing(connect()) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT to_jsonb(r) FROM praxis.lead_runs r")
        return [row for (row,) in cursor.fetchall()]


def away():
    raise RuntimeError("could not connect to the metrics database")


def test_a_run_keeps_one_row_with_its_end_after_the_folder_dropped_it(tmp_path: Path, connect) -> None:
    claimed = tmp_path / f"claimed-{FIRE}.json"
    claimed.write_text(json.dumps({"fire": FIRE, "track": "example/tools#7"}))
    os.utime(claimed, (1_900_000_000, 1_900_000_000))
    now = claimed.stat().st_ctime
    assert lead_rows.store(lead_run.ledger(tmp_path, "gen", now), connect=connect) is None
    [working] = stored(connect)
    assert (working["step"], working["ended_at"], working["trace_id"]) == ("working", None, None)

    outcome = tmp_path / f"outcome-{FIRE}.json"
    outcome.write_text(json.dumps({
        "fire": FIRE, "outcome": "applied", "repo": "tools", "item": 12, "track": "example/tools#7", "model": "example-1",
        # A NUL and half a surrogate pair, which PostgreSQL refuses.
        "said": "needs_decision #12: which\0 one\ud800?", "trace_id": TRACE_ID,
        "needs_person": [{"item": "example/tools#12", "question": "which\0 one?"}],
        "actions": [{"action": "issue-comment", "repo": "tools", "number": 12, "outcome": "applied"},
                    {"action": "issue-edit", "repo": "tools", "number": 13, "outcome": "refused", "bot_reason": "gated"}],
    }))
    runs = lead_run.ledger(tmp_path, "gen", now)
    # The check that couldn't reach the database leaves the row behind; the next one catches up.
    assert lead_rows.store(runs, connect=away) == "lead_rows_database_away"
    assert stored(connect) == [working]
    for _ in range(2):
        assert lead_rows.store(runs, connect=connect) is None
    [ended] = stored(connect)
    assert ended["ended_at"] is not None and ended["started_at"] == working["started_at"]
    assert {key: ended[key] for key in ("agent", "fire", "track", "step", "reason", "model", "item", "pull_request",
                                        "planned", "refused", "question", "said", "trace_id")} == {
        "agent": "gen", "fire": FIRE, "track": "example/tools#7", "step": "review", "reason": None,
        "model": "example-1", "item": "example/tools#12", "pull_request": None,
        "planned": ["example/tools#12", "example/tools#13"],
        "refused": [{"action": "issue-edit", "repo": "tools", "number": 13, "title": None, "reason": "gated", "found": []}],
        "question": "which one?", "said": "needs_decision #12: which one??", "trace_id": TRACE_ID}

    later = lead_run.ledger(tmp_path, "gen", outcome.stat().st_mtime + lead_run.LEDGER_KEEP_S + 1)
    assert later == [] and lead_rows.store(later, connect=connect) is None
    assert stored(connect) == [ended]


def test_a_lead_s_words_are_in_the_text_of_the_statement(connect) -> None:
    """What the server keeps and shows of a statement is its text."""
    class Watched:
        def __init__(self) -> None:
            self.real = connect()
            self.cursor, self.close = self.real.cursor, self.real.close

        def commit(self) -> None:
            with closing(connect()) as conn:
                kept.extend(conn.cursor().execute("SELECT query FROM pg_stat_activity WHERE pid = %s", (self.real.info.backend_pid,)))
            self.real.commit()

    kept, row = [], dict.fromkeys(("who", "fire", "track", "step", "reason", "model", "item", "pull", "trace_id"), "x")
    run = {**row, "taken": None, "ended": None, "planned": [], "refused": [], "needs_person": [], "said": "only for the person"}
    assert lead_rows.store([run], connect=Watched) is None
    assert [stored_run["said"] for stored_run in stored(connect)] == ["only for the person"]
    [(statement,)] = kept
    assert "INSERT INTO praxis.lead_runs" in statement and "only for the person" not in statement


def test_a_refused_write_is_named_without_the_database_s_words(connect) -> None:
    with closing(connect()) as conn:
        conn.cursor().execute("DROP SCHEMA praxis CASCADE")
        conn.commit()
    try:
        row = dict.fromkeys(("who", "fire", "track", "taken", "ended", "step", "reason", "model", "item", "pull",
                             "planned", "refused", "said", "trace_id"), "x")
        assert lead_rows.store([{**row, "needs_person": []}], connect=connect) == "lead_rows_write_failed"
    finally:
        with closing(connect()) as conn:
            conn.cursor().execute("CREATE SCHEMA praxis")
            conn.commit()
