"""The memory limits of one systemd service, and the settings that go with them.

It imports nothing else of krepis, so that the settings of any package can use it.
"""
from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from pydantic_core import PydanticCustomError

#: MiB or GiB, as systemd reads them. No "infinity", and no share of a host whose size can change.
Size = Annotated[str, StringConstraints(pattern=r"^[1-9][0-9]{0,5}[MG]$")]
#: systemd turns `$$` into `$` and `%%` into `%`. A unit with Delegate=yes runs this in its subgroup `.control`.
_PEAK = ('g=$$(cut -d: -f3 /proc/self/cgroup); '
         'echo "memory_peak_bytes=$$(cat "/sys/fs/cgroup$${g%%/.control}/memory.peak")"')


def _mebibytes(size: str) -> int:
    return int(size[:-1]) * (1024 if size[-1] == "G" else 1)


class Memory(BaseModel):
    """What one service may use. A host that adds up its units' limits needs both, finite, in every unit."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    high: Size = Field(description="Above this the kernel slows the service and reclaims its memory.")
    max: Size = Field(description="At this the kernel kills the service.")

    @model_validator(mode="after")
    def _high_is_reached_first(self) -> Memory:
        if _mebibytes(self.high) > _mebibytes(self.max):
            raise PydanticCustomError("high_above_max", "high must not be above max")
        return self

    def settings(self) -> tuple[str, ...]:
        """Lines of the unit's [Service] section."""
        return (
            f"MemoryHigh={self.high}", f"MemoryMax={self.max}",
            # /tmp can be memory, and then counts as the unit's.
            "Environment=TMPDIR=/var/tmp",
            # What the run needed, page cache included, in its own journal. `-`: a peak that can't be read fails no run.
            f"ExecStopPost=-/bin/sh -c '{_PEAK}'",
        )
