"""Records an agent judges from, copied in by the host: atomic copies, a failed record keeps the last good one."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from krepis.agent_slot import failure_page, fetch_inputs, live
from krepis.agent_slot.settings import InputSettings, Settings
from tests import test_agent_slot
from tests.test_agent_slot_state_backup import NOW, ClientError, Store, build

deployment = test_agent_slot.deployment
settings = test_agent_slot.settings

INPUTS = InputSettings(bucket="example-records", check_id="sample_inputs", label="Sample agent records",
                       files={"tool-a.json": "ops/checks/tool-a/latest.json",
                              "tool-b.json": "ops/checks/tool-b/latest.json"})


class Missing(Store):
    def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
        if Key.endswith("tool-b/latest.json"):
            raise ClientError("NoSuchKey")
        return super().get_object(Bucket=Bucket, Key=Key)


def run(settings: Settings, deployment: live.LiveSettings, s3: Store) -> tuple[int, dict[str, object]]:
    return fetch_inputs.run(settings=settings, agent="assistant", deployment=deployment, inputs=INPUTS, s3=s3,
                            build=build, now=NOW)


def test_records_are_copied_where_the_sandbox_reads_them_and_a_missing_one_keeps_the_last_copy(
        settings: Settings, deployment: live.LiveSettings) -> None:
    s3 = Store()
    s3.objects[INPUTS.bucket, "ops/checks/tool-a/latest.json"] = b'{"a": 1}'
    s3.objects[INPUTS.bucket, "ops/checks/tool-b/latest.json"] = b'{"b": 1}'
    assert run(settings, deployment, s3)[0] == 0
    folder = Path(deployment.state).parent / "inputs"
    assert (folder / "tool-b.json").read_bytes() == b'{"b": 1}'
    assert (folder / "tool-a.json").stat().st_mode & 0o777 == 0o644
    envelope = json.loads(s3.objects[settings.bucket, settings.check_path(f"{INPUTS.check_id}/latest.json")])
    assert envelope["status"] == "ok"

    missing = Missing()
    missing.objects[INPUTS.bucket, "ops/checks/tool-a/latest.json"] = b'{"a": 2}'
    status, line = run(settings, deployment, missing)
    assert status == 1 and line["failed"] == [{"key": "ops/checks/tool-b/latest.json", "reason": "read_failed",
                                               "error_code": "NoSuchKey"}]
    assert (folder / "tool-a.json").read_bytes() == b'{"a": 2}'
    assert (folder / "tool-b.json").read_bytes() == b'{"b": 1}'
    assert not [p for p in folder.iterdir() if p.name.startswith(".fetch-")]
    envelope = json.loads(missing.objects[settings.bucket, settings.check_path(f"{INPUTS.check_id}/latest.json")])
    assert envelope["status"] == "error"


def test_input_units_render_only_when_configured(tmp_path: Path, settings: Settings,
                                                 deployment: live.LiveSettings) -> None:
    from krepis.agent_slot.deployment import Deployment
    from krepis.agent_slot.render import render

    names: list[set[str]] = []
    for on in (False, True):
        document = test_agent_slot.config_document(settings, deployment)
        document["slot"]["state_root"] = "/var/lib/example-slot"
        document["live"][test_agent_slot.AGENT]["root"] = "/var/lib/example-agent/assistant"
        if on:
            document["live"][test_agent_slot.AGENT]["inputs"] = INPUTS.model_dump()
        output = tmp_path / str(on)
        render(Deployment.model_validate(yaml.safe_load(yaml.safe_dump(document))), output)
        names.append({path.name for path in output.iterdir()})
    assert names[1] - names[0] == {"assistant-inputs.service", "assistant-inputs.timer"}
    timer = (tmp_path / "True" / "assistant-inputs.timer").read_text().splitlines()
    assert {"OnCalendar=*:0/15", "X-DeadManStaleness=45m", "Unit=assistant-inputs.service"} <= set(timer)
    # A failed copy pages under the run's own check id and cadence.
    assert failure_page.identity(settings, {"assistant": deployment.model_copy(update={"inputs": INPUTS})},
                                 "assistant", "inputs") == ("sample_inputs", 15, "Sample agent records")
