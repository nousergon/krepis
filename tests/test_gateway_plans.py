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

    def at(self, hours: float, used: float, start: datetime = START, age: float = 0) -> tuple[float, float, bool] | None:
        """In hours of the week: when new work may start, and how long that holds. Then whether the plan is full."""
        now = start + timedelta(hours=hours)
        body = json.dumps({"utc": (now - timedelta(hours=age)).isoformat(), "weekly": {
            "used_percent": used, "week_start": start.isoformat(), "resets_at": (start + timedelta(days=7)).isoformat()}})

        class Store:
            def get_object(self, *, Bucket: str, Key: str) -> dict[str, Body]:
                assert (Bucket, Key) == ("example", "plan.json")
                return {"Body": io.BytesIO(body.encode())}

        said, unread = plans({"plan": self.plan}, self.kept, Store, lambda: now)
        assert set(said) | set(unread) == {"plan"}
        if unread:
            return None
        opens, until = (round((said["plan"][name] - start.timestamp()) / 3600, 1) for name in ("opens_at", "until"))
        return opens, until, said["plan"]["full"]


@pytest.mark.parametrize(("hours", "used", "said"), [
    (0, 0, (0, 6, False)),
    (20, 49, (76.5, 26, False)),
    (165, 97.9, (152.8, 168, False)),
    (160, 98, (168, 166, True)),
])
def test_an_even_plan_is_used_up_early_or_lies_idle(
    tmp_path: Path, hours: float, used: float, said: tuple[float, float, bool]
) -> None:
    assert Meter(tmp_path, EVEN).at(hours, used) == said


def test_the_free_half_waits_or_the_rest_is_not_spread_from_the_moment_it_ended(tmp_path: Path) -> None:
    meter = Meter(tmp_path, HALF_FREE)
    assert meter.at(1, 49.9) == (0, 7, False)
    # 50% after 24 hours: the other 48 points over the 129 hours up to 153.
    assert meter.at(24, 50) == (24, 30, False)
    assert meter.at(25, 62) == (56.2, 31, False)
    # The meter restarts in the middle of the week: free again, and the next half ends at its own moment.
    later = START + timedelta(hours=60)
    assert meter.at(0.5, 1, later) == (0, 6.5, False)
    assert meter.at(72, 50, later) == (72, 78, False)
    assert meter.at(73, 74, later) == (112.5, 79, False)
    # What was kept is broken, or the use is above the half when it is first read: then it ended now.
    _ = meter.kept.write_text("{")
    assert meter.at(80, 74, later) == (116.5, 86, False)


def test_new_work_starts_on_a_plan_whose_meter_has_stopped(tmp_path: Path) -> None:
    assert Meter(tmp_path, HALF_FREE).at(20, 10, age=7) is None
