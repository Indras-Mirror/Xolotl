"""Whether an engine may be held asleep: the RAM its GPU state would take and the floor that leaves."""
from __future__ import annotations

from serve.service_core import RamShort
from serve.util import vram


def meminfo_mib(field: str) -> int | None:
    """A field of /proc/meminfo in MiB; None where there is no such file."""
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) >> 10
    except (OSError, ValueError, IndexError):
        pass
    return None


def available_ram_mib() -> int | None:
    """MemAvailable, in MiB."""
    return meminfo_mib("MemAvailable")


class ServiceSleep:
    """Service's sleep checks."""

    def park_refusal(self, floor_mib: int) -> ValueError | None:
        """Why this engine may not be held asleep (RAM): the sleep's own margin, and the RAM floor once its state is
        in RAM; None when it may."""
        why = self._sleep_fits()
        if why is not None:
            return why
        avail, state = available_ram_mib(), self._gpu_state_mib()
        if avail is not None and state is not None and avail - state < floor_mib:
            return RamShort(avail, state, floor_mib, floor=True)
        return None

    def _sleep_fits(self) -> ValueError | None:
        """Whether the GPU memory the engine still holds fits in RAM with the margin left; None if so, else why not
        (a RamShort carrying the numbers)."""
        pid = getattr(getattr(self.engine, "proc", None), "pid", None)
        used = vram.process_mib(pid) if pid else None    # the engine's own memory: what the driver moves to RAM
        if used is None:
            used = self.used_vram_mib()
        avail = available_ram_mib()
        if used is None or avail is None:
            return None if avail is not None else ValueError("RAM unreadable")
        if avail - used < self.SLEEP_RAM_MARGIN_MIB:
            return RamShort(avail, used, self.SLEEP_RAM_MARGIN_MIB)
        return None
