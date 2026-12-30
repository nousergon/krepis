"""krepis.gateway_plans: when a subscription would be used up too early, or lie idle."""
import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from krepis.gateway_plans import Body, Plan, plans

START = datetime(2030, 1, 7, 4, tzinfo=timezone.utc)
EVEN: dict[str, object] = {"record": "s3:" + "//example/plan.json", "percent": 98, "hours": 153}
HALF_FREE = EVEN | {"free": 50}


class Meter:
    """Also the clock: it reads the use at that moment."""

    def __init__(self, folder: Path, plan: dict[str, object]) -> None:
        self.plan, self.kept = Plan.model_validate(plan), folder / "plans.json"

    def at(self, hours: float, used: float, start: datetime = START, age: float = 0) -> object:
        now = start + timedelta(hours=hours)
        body = json.dumps({"utc": (now - timedelta(hours=age)).isoformat(), "weekly": {
            "used_percent": used, "week_start": start.isoformat(), "resets_at": (start + timedelta(days=7)).isoformat()}})

        class Store:
            def get_object(self, *, Bucket: str, Key: str) -> dict[str, Body]:
                assert (Bucket, Key) == ("example", "plan.json")
                return {"Body": io.BytesIO(body.encode())}

        said, unread = plans({"plan": self.plan}, self.kept, Store(), lambda: now)
        standing: dict[str, object] = dict(said["plan"])
        assert bool(unread) == (standing["open"] is None)
        if until := said["plan"].get("resets_at"):
            standing["resets_at"] = round((until - start.timestamp()) / 3600, 1)
        return standing


@pytest.mark.parametrize(("hours", "used", "said"), [
    (0, 0, {"open": True}),
    (76.6, 49, {"open": True}),
    (76, 49, {"open": False, "resets_at": 76.5}),
    (160, 97.9, {"open": True}),
    (160, 98, {"open": False, "full": True, "resets_at": 168}),
    (168.1, 5, {"open": False, "resets_at": 168.3}),  # the meter hasn't read the new week yet
])
def test_an_even_plan_is_used_up_early_or_lies_idle(tmp_path: Path, hours: float, used: float, said: object) -> None:
    assert Meter(tmp_path, EVEN).at(hours, used) == said


def test_the_free_half_waits_or_the_rest_is_not_spread_from_the_moment_it_ended(tmp_path: Path) -> None:
    meter = Meter(tmp_path, HALF_FREE)
    assert meter.at(1, 49.9) == {"open": True}
    # 50% after 24 hours: the other 48 points over the 129 hours up to 153.
    assert meter.at(24, 50) == {"open": True}
    assert meter.at(25, 62) == {"open": False, "resets_at": 56.2}
    assert meter.at(56.3, 62) == {"open": True}
    # The meter restarts in the middle of the week: free again, and the next half ends at its own moment.
    later = START + timedelta(hours=60)
    assert meter.at(0.5, 1, later) == {"open": True}
    assert meter.at(72, 50, later) == {"open": True}
    assert meter.at(72, 74, later) == {"open": False, "resets_at": 112.5}
    # A restart that the meter first sees above the half.
    assert meter.at(30, 74, later + timedelta(hours=100)) == {"open": False, "resets_at": 91.5}


def test_new_work_starts_on_a_plan_whose_meter_has_stopped(tmp_path: Path) -> None:
    assert Meter(tmp_path, HALF_FREE).at(20, 10, age=7) == {"open": None}
