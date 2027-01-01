"""Daily comparison with the public list, offline."""
import json
import sys
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
import yaml

from krepis import http_retry
from krepis import model_versions as mv


def _listed(name, day, price="0.000002"):
    came_out = datetime(2026, 12, day, tzinfo=timezone.utc)
    return {"id": name, "created": int(came_out.timestamp()), "pricing": {"prompt": price, "completion": "0.00001"}}


RUNNING = _listed("p1/alpha-5", 10)
MODELS = [{"name": "alpha", "params": {"model": "alpha-5"}}, {"name": "claude-*"}, {"name": "*"}]


def _run(tmp_path, monkeypatch, listed, *, models=MODELS, skip=None, delivered=True):
    gateway = tmp_path / "gateway.yaml"
    gateway.write_text(yaml.safe_dump({"llm": {"models": models}}))
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"model_versions": {"gateway": str(gateway), "skip": skip or {}}}))
    checks = []

    def fetch(url, **kwargs):
        assert url.endswith("/models")
        if isinstance(listed, Exception):
            raise listed
        body = listed if isinstance(listed, str) else json.dumps({"data": listed})
        return SimpleNamespace(status_code=503 if listed is None else 200, text=body)

    def emit_result(**fields):
        checks.append(fields)
        return "check.json" if delivered else None

    monkeypatch.setattr(http_retry, "request_with_retry", fetch)
    monkeypatch.setitem(sys.modules, "nousergon_lib.fleet_check_result", SimpleNamespace(emit_result=emit_result))
    code = mv.main(["--config", str(config)])
    check, = checks
    assert check["cadence_minutes"] == 1440
    return code, check


@pytest.mark.parametrize("provider", ["p1", "p+1"])
def test_public_id_punctuation_hides_a_newer_version(tmp_path, monkeypatch, provider):
    listed = [_listed(f"{provider}/alpha-5", 10), _listed("p2/beta@preview", 11), _listed(f"{provider}/alpha-6", 12)]
    code, check = _run(tmp_path, monkeypatch, listed)
    finding, = check["findings"]
    assert (code, finding["condition"]) == (3, mv.NEWER)
    assert f"new: {provider}/alpha-6 " in finding["detail"]


def test_a_newer_version_of_a_model_goes_unseen(tmp_path, monkeypatch):
    code, check = _run(tmp_path, monkeypatch, [_listed("p1/alpha-5.1", 12), RUNNING, _listed("p1/alpha-6", 14, "0.000003")])
    finding, = check["findings"]
    assert (check["status"], code) == ("attention", 3)
    assert finding["key"] == "alpha" and finding["condition"] == mv.NEWER
    assert "runs p1/alpha-5 (2026-12-10, $2 in and $10 out" in finding["detail"]
    assert "new: p1/alpha-6 (2026-12-14, $3 in and $10 out" in finding["detail"]


@pytest.mark.parametrize(("listed", "skip"), [
    ([RUNNING], {}),
    ([RUNNING, _listed("p1/alpha-4", 1)], {}),
    ([RUNNING, _listed("p1/alpha-*", 14)], {}),
    ([RUNNING, _listed("p1/alpha-6-mini", 14), _listed("p1/alpha-6:batch", 14), _listed("p2/alpha-6", 14)], {}),
    ([RUNNING, _listed("p1/alpha-6", 14)], {"alpha": ["p1/alpha-6"]}),
], ids=["nothing new", "an older one", "literal star", "another model", "skipped"])
def test_a_version_that_nobody_has_to_look_at_is_reported(tmp_path, monkeypatch, listed, skip):
    code, check = _run(tmp_path, monkeypatch, listed, skip=skip)
    assert (code, check["status"], check["findings"]) == (0, "ok", [])


@pytest.mark.parametrize("listed", [
    [_listed("p1/alpha-6", 14)], [], OSError("SECRET"), [RUNNING, {"id": "p1/alpha-6"}],
    [RUNNING, _listed("p2/alpha-5", 10)], None, [RUNNING, RUNNING],
    [RUNNING, _listed("p2/SECRET\ninvalid", 11)],
    [dict(RUNNING, created=False)], [_listed("p1/alpha-5", 10, "Infinity")],
    '{"data": [], "data": [' + json.dumps(RUNNING) + ']}',
], ids=["the running version is gone", "empty", "no answer", "no date or price", "ambiguous provider", "HTTP error",
        "duplicate version", "multiline id", "invalid date", "nonfinite price", "duplicate data key"])
def test_a_list_that_cannot_be_compared_passes_for_nothing_new(tmp_path, monkeypatch, listed):
    code, check = _run(tmp_path, monkeypatch, listed)
    assert (check["status"], code) == ("error", 2)
    assert check["findings"][0]["key"] == "alpha"
    assert "SECRET" not in json.dumps(check)


def test_an_unmatched_gateway_value_leaks_into_the_check(tmp_path, monkeypatch, caplog):
    models = [{"name": "alpha", "params": {"model": "SECRET"}}]
    code, check = _run(tmp_path, monkeypatch, [RUNNING], models=models)
    assert code == 2 and check["findings"][0]["key"] == "alpha"
    assert "SECRET" not in json.dumps(check) + caplog.text


def test_a_missing_version_hides_a_newer_one_for_another_model(tmp_path, monkeypatch):
    models = [*MODELS, {"name": "beta", "params": {"model": "p2/beta-4-7"}}]
    listed = [_listed("p2/beta-4.7", 10), _listed("p2/beta-4.8", 11)]
    _, check = _run(tmp_path, monkeypatch, listed, models=models)
    assert check["status"] == "error"
    assert [(f["key"], f["condition"]) for f in check["findings"]] == [("alpha", "model_list"), ("beta", mv.NEWER)]


@pytest.mark.parametrize("models", [MODELS[1:], MODELS * 2, [*MODELS, {"name": "broken", "params": {"model": None}}]])
def test_an_empty_or_broken_gateway_passes_as_current(tmp_path, monkeypatch, models):
    code, check = _run(tmp_path, monkeypatch, [RUNNING], models=models)
    assert (code, check["status"]) == (2, "error")


def test_a_lost_check_passes_as_delivered(tmp_path, monkeypatch):
    assert _run(tmp_path, monkeypatch, [RUNNING], delivered=False)[0] == 2
