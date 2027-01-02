"""What an agent's jobs posted stays in the database."""
from __future__ import annotations

import json
import subprocess
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pytest

from krepis.agent_slot import live, network, post_rows, publish_agens_health
from krepis.agent_slot.settings import Settings
from tests import test_agent_lead_rows, test_agent_slot

connect, settings, deployment = test_agent_lead_rows.connect, test_agent_slot.settings, test_agent_slot.deployment


def post(number: int, **changes: object) -> dict[str, object]:
    return {"event_id": f"job:todo:return-{number}", "job": "todo", "run_id": f"return-{number}", "returned": True,
            "sent_at": "2030-01-02T03:04:05.678Z", "text": f"PRIVATE {number}", **changes}


def end(posts: int) -> dict[str, object]:
    return {"event": "job_list", "posts": posts}


def container(*lines: object, code: int = 0, output: str | None = None):
    """Podman with a running agent that answers `agens job list` with these lines."""
    said = "".join(json.dumps(line) + "\n" for line in lines) if output is None else output

    def run(argv: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
        if argv[1] == "container":
            return subprocess.CompletedProcess(argv, 0, '["node", "/app/cli.js"]\n', "")
        assert argv[1:] == ["exec", "agent-gen", "node", "/app/cli.js", "job", "list", "--config", "/etc/agent.json"]
        return subprocess.CompletedProcess(argv, code, said, "")
    return run


def keep(command, connect) -> str | None:
    return post_rows.keep("gen", command, podman="/usr/bin/podman", container="agent-gen", config="/etc/agent.json", connect=connect)


def stored(connect) -> list[tuple[object, ...]]:
    with closing(connect()) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT agent, event_id, job, run_id, returned, sent_at, text FROM praxis.agent_posts ORDER BY event_id")
        return cursor.fetchall()


def test_a_post_is_stored_twice_or_lost_with_a_line_that_is_no_row(connect, capsys) -> None:
    at = datetime(2030, 1, 2, 3, 4, 5, 678000, timezone.utc)
    for _ in range(2):
        assert keep(container(post(2), post(1, sent_at=None, text="a NUL \0 and half \ud800"), end(2)), connect) is None
    both = [("gen", "job:todo:return-1", "todo", "return-1", True, None, "a NUL  and half ?"),
            ("gen", "job:todo:return-2", "todo", "return-2", True, at, "PRIVATE 2")]
    assert stored(connect) == both
    without_id = {key: value for key, value in post(5).items() if key != "event_id"}
    assert keep(container(post(4), without_id, post(3, sent_at="yesterday"), end(3)), connect) == "post_rows_left_out"
    assert [row[1] for row in stored(connect)] == ["job:todo:return-1", "job:todo:return-2", "job:todo:return-4"]
    said = capsys.readouterr().out
    assert json.loads(said.splitlines()[-1]) == {"event": "agent_posts", "agent": "gen", "outcome": "post_rows_left_out", "posts": 1, "left_out": 2}
    assert "PRIVATE" not in said


@pytest.mark.parametrize(("command", "reason"), [
    (container({"event": "x"}, end(1)), "post_rows_left_out"),
    (container(post(2), post(1), end(5)), "job_list_cut"),
    (container(post(2), post(1)), "job_list_cut"),
    (container(output=json.dumps(post(1)) + "\n" + json.dumps(end(1))), "job_list_cut"),
    (container(output=""), "job_list_cut"),
    # As Agens before the command says it, and one that knows no `job` at all.
    (container({"level": 50, "event": "command_failed", "error": "unexpected_error", "name": "TypeError", "code": "other"}, code=1), "job_list_unknown"),
    (container({"level": 50, "event": "command_failed", "error": "invalid_command"}, code=1), "job_list_unknown"),
    (container({"level": 50, "event": "command_failed", "error": "invalid_config"}, code=1), "job_list_failed"),
    (lambda argv, timeout: subprocess.CompletedProcess(argv, 125, "", "no such container"), "container_not_running"),
])
def test_a_list_that_was_cut_or_refused_reads_as_a_whole_one(command, reason) -> None:
    def never():
        raise AssertionError("nothing may be written")
    assert keep(command, never) == reason


@pytest.mark.parametrize("flushed", [True, False])
def test_a_database_that_is_away_hides_the_agent_s_health(
        tmp_path: Path, settings: Settings, deployment: live.LiveSettings, monkeypatch: pytest.MonkeyPatch, capsys, flushed: bool) -> None:
    now = datetime(2030, 1, 2, 3, 2, tzinfo=timezone.utc)
    doc = test_agent_slot.config_document(settings, deployment, agent="worker")
    Path(deployment.quadlet_path).write_text("[Container]\n")
    heartbeat = tmp_path / "heartbeat.json"
    heartbeat.write_text(json.dumps({"updated": now.timestamp(), "connected": True, "inference_available": True}))
    doc["live"]["worker"].update(health_path=str(heartbeat), health_fresh_seconds=60)
    health = doc["live"]["worker"]["health_publish"]
    health.update(metrics_outbox=str(tmp_path / "outbox"))
    config = tmp_path / "config.json"
    config.write_text(json.dumps(doc))
    s3 = test_agent_slot.ObjectStore()

    class Now(datetime):
        @classmethod
        def now(cls, tz: object = None) -> datetime:  # type: ignore[override]
            return now

    def run(argv: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
        answer = '["node"]' if argv[1] == "container" else json.dumps(post(1)) + "\n" + json.dumps(end(1)) + "\n"
        return subprocess.CompletedProcess(argv, 0, answer, "")

    monkeypatch.setattr(publish_agens_health, "datetime", Now)
    monkeypatch.setattr(publish_agens_health.slot, "s3_client", lambda _region: s3)
    monkeypatch.setattr(publish_agens_health.slot, "run_command", run)
    monkeypatch.setattr(publish_agens_health.network, "probe", lambda *_a, **_k: network.Isolation())
    monkeypatch.setattr(publish_agens_health.metrics, "connect_store", lambda *_a, **_k: test_agent_lead_rows.away())
    monkeypatch.setattr(publish_agens_health, "load_builder", lambda: lambda **fields: {**fields, "now": None})
    command = ["--config", str(config), "--agent", "worker"]
    monkeypatch.setattr(publish_agens_health.metrics, "metrics_write_window", lambda _at: now)
    if flushed:
        # This hour's daily rows are in already.
        (tmp_path / "outbox").mkdir()
        (tmp_path / "outbox" / "window").write_text(now.isoformat())
        assert publish_agens_health.main(command) == 0
    else:
        with pytest.raises(RuntimeError, match="metrics flush failed"):
            publish_agens_health.main(command)
    envelope = json.loads(s3.objects[settings.bucket, settings.check_path(f"{health['check_id']}/latest.json")])
    daily = [] if flushed else [{"key": "daily_rows", "detail": "unwritten"}]
    assert (envelope["status"], envelope["findings"]) == ("ok" if flushed else "error", [
        {"key": "state", "detail": "healthy"}, {"key": "posts_unkept", "detail": "post_rows_unwritten"}, *daily])
    record = json.loads(s3.objects[settings.bucket, settings.check_path(health["record_key"])])
    assert record[health["details_key"]]["posts_unkept"] == "post_rows_unwritten"
    assert "PRIVATE" not in str(s3.objects) + capsys.readouterr().out
