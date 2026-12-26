"""The secret scan's time and failures on the spend row and in the daily export."""

from __future__ import annotations

import json

import pytest

from tests.test_router_probes import EXIT_FINDING, _export, _spend

DAY = "2026-12-20"


def _scanned(seconds: float = 0.5, failed: bool = False, **over: object) -> dict[str, object]:
    return _spend(meta={"spend_logs_metadata": {"scan_seconds": seconds, "scan_failed": failed}}, **over)


def test_a_day_of_refused_scans_is_a_finding(tmp_path) -> None:
    calls = [_scanned(failed=n < 3) for n in range(200)]
    payload, code, found, rec = _export(tmp_path, calls)
    detail = "3 of 200 requests were refused because the secret scan did not finish; 99 of 100 scans took 0.5 s"
    assert (code, found) == (EXIT_FINDING, {f"scans:{DAY}": detail})
    assert payload["days"][0]["scans"] == {"calls": 200, "failed": 3, "p99_seconds": 0.5, "max_seconds": 0.5}
    assert [kw["condition"] for _, kw in rec.alerts] == ["router-spend-export:WARNING:scans"]

    (tmp_path / "one").mkdir()
    payload, code, found, rec = _export(tmp_path / "one", [_scanned(failed=n < 1) for n in range(200)])
    assert (code, found, rec.alerts) == (0, {}, [])
    assert payload["days"][0]["scans"]["failed"] == 1

    (tmp_path / "five").mkdir()
    payload, code, found, rec = _export(tmp_path / "five", [_scanned(failed=n < 3) for n in range(5)])
    assert (code, found, rec.alerts) == (0, {}, [])
    assert payload["days"][0]["scans"]["calls"] == 5
    assert rec.checks[0]["extra"]["coverage"]["owed"] == 1  # calls only: five scans owe nothing


@pytest.mark.parametrize("value", [None, "0.5", True, -0.1, float("nan"), 10**400],
                         ids=["absent", "text", "boolean", "negative", "nan", "huge"])
def test_a_row_without_a_scan_record_is_not_counted_as_a_good_scan(tmp_path, value) -> None:
    row = _spend()
    if value is not None:
        meta = json.loads(row["metadata"])
        meta["spend_logs_metadata"] = {"scan_seconds": value, "scan_failed": False}
        row["metadata"] = meta  # a parsed row, so NaN reaches the export without breaking JSON text
    payload, code, _, _ = _export(tmp_path, [row])
    assert code == 0
    assert payload["spend_records"][0]["scan_seconds"] is None
    assert payload["days"][0]["scans"] == {"calls": 0, "failed": 0, "p99_seconds": None, "max_seconds": None}
