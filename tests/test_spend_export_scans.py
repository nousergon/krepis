"""The secret scan's time and outcome in the daily spend export."""
from __future__ import annotations

from tests.test_router_probes import EXIT_FINDING, _export, _spend


def test_a_day_of_refused_scans_is_a_finding(tmp_path):
    calls = [_spend(scan_seconds=seconds, scan_failed=True) for seconds in (0.5, 1, 2)]
    calls += [_spend(scan_seconds=0.1, scan_failed=False)] * 197
    payload, code, found, rec = _export(tmp_path, calls)
    detail = "3 of 200 requests were refused because the secret scan did not finish; 99 of 100 scans took 0.5 s"
    assert (code, found) == (EXIT_FINDING, {"scans:2026-12-20": detail})
    assert payload["days"][0]["scans"] == {
        "calls": 200, "failed": 3, "p99_seconds": 0.5, "max_seconds": 2}
    assert [kw["condition"] for _, kw in rec.alerts] == ["router-spend-export:WARNING:scans"]

    calls = [_spend(scan_seconds=0.5, scan_failed=True)] + [_spend(scan_seconds=0.5, scan_failed=False)] * 199
    one = tmp_path / "one"
    one.mkdir()
    payload, code, found, _ = _export(one, calls)
    assert (code, found, payload["days"][0]["scans"]["failed"]) == (0, {}, 1)

    five = tmp_path / "five"
    five.mkdir()
    payload, code, found, rec = _export(five, [_spend(scan_seconds=0.5)] * 5)
    assert (code, found) == (0, {})
    assert rec.checks[0]["extra"]["coverage"]["owed"] == 1  # calls only, no scans item


def test_a_row_without_a_scan_record_is_not_counted_as_a_good_scan(tmp_path):
    rows = [
        _spend(scan_seconds=0.5, scan_failed=True),
        _spend(scan_seconds=None, scan_failed=True),
        _spend(scan_seconds=-0.1, scan_failed=True),
        _spend(scan_seconds=float("nan"), scan_failed=True),
        _spend(scan_seconds=float("inf"), scan_failed=True),
    ]
    payload, code, found, _ = _export(tmp_path, rows)
    assert (code, found) == (0, {})
    assert payload["days"][0]["scans"] == {
        "calls": 1, "failed": 1, "p99_seconds": 0.5, "max_seconds": 0.5}
    assert [r["scan_seconds"] for r in payload["spend_records"]] == [0.5, None, None, None, None]
