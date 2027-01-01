"""The energy of a search, in joules.

It is *measured* with the counters of the processors (RAPL: Linux, Intel and AMD), if this computer lets ATFPM read them. They count
whole processors, other programs included. Therefore a run gets the part that equals its part of the CPU time that all programs
used meanwhile; the power that idle processors draw is divided in the same way. The memory and graphics cards are not included.

Otherwise it is *estimated* if the environment variable ``ATFPM_CPU_WATTS`` tells the power of all processors together under full
load: the CPU time of the run times the power of one thread. This is rough, and it holds no more information than the CPU time.

The CPU time is that of this Python process, so that other threads of the same program count, too. The counters advance about every
millisecond and the clock of the CPU time every 10 ms, so that the energy of a run of less than about 0.1 s is inaccurate.
"""

import glob
import os
import time
from dataclasses import dataclass

WATTS = "ATFPM_CPU_WATTS"


@dataclass(frozen=True, slots=True)
class Energy:
    """
    joules : the energy of the run, or None if it is unknown.
    source : ``"measured"``, ``"estimated"`` or None.
    processorJoules : what the counters showed: the energy of the whole processors, other programs included.
    """

    joules: float | None = None
    source: str | None = None
    processorJoules: float | None = None

    def __str__(self) -> str:
        return "unknown" if self.joules is None else f"{'about ' * (self.source == 'estimated')}{self.joules:.3g} J"

    @property
    def measured(self) -> float | None:
        """The joules if they were measured, which is what the experience keeps; else None."""
        return self.joules if self.source == "measured" else None


def counters(root: str = "/sys/class/powercap") -> dict[str, tuple[int, int]]:
    """The energy counters of the processors in microjoules, each with the value at which it starts again. Empty if this
    computer has none or, as usual, only its administrator may read them."""
    found = {}
    for folder in glob.glob(os.path.join(root, "intel-rapl:*")):
        try:
            if os.path.basename(folder).count(":") == 1 and _read(folder, "name").startswith("package"):
                found[folder] = int(_read(folder, "energy_uj")), int(_read(folder, "max_energy_range_uj"))
        except (OSError, ValueError):
            return {}
    return found


def _read(folder: str, name: str) -> str:
    with open(os.path.join(folder, name), encoding="utf-8") as file:
        return file.read().strip()


def difference(before: dict, after: dict) -> float | None:
    """The joules between two readings of the counters, or None if unknown."""
    if not before or before.keys() != after.keys():
        return None
    return sum((after[k][0] - before[k][0]) % (before[k][1] + 1) for k in before) / 1e6


def busySeconds(path: str = "/proc/stat") -> float | None:
    """The CPU time that all programs have used since the computer started, or None if unknown."""
    try:
        with open(path, encoding="utf-8") as file:
            user, nice, system, _idle, _wait, interrupts, softInterrupts = map(int, file.readline().split()[1:8])
        return (user + nice + system + interrupts + softInterrupts) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, AttributeError):
        return None


def watts() -> float | None:
    """The stated power of all processors together, or None."""
    try:
        value = float(os.environ.get(WATTS, ""))
    except ValueError:
        return None
    return value if 0 < value < 1e6 else None


class Meter:
    """Measures from its creation until :meth:`read`."""

    def __init__(self):
        self._counters = counters()
        self._busy = busySeconds() if self._counters else None
        self._own = time.process_time()

    def read(self) -> Energy:
        """The energy since the creation."""
        own = time.process_time() - self._own
        whole = difference(self._counters, counters()) if self._counters else None
        if whole is not None:
            busy = busySeconds()
            busy = None if busy is None or self._busy is None else busy - self._busy
            share = 1.0 if busy is None or busy <= own else own / busy
            return Energy(round(whole * share, 6), "measured", round(whole, 6))
        power = watts()
        return Energy() if power is None else Energy(round(own * power / (os.cpu_count() or 1), 6), "estimated")
