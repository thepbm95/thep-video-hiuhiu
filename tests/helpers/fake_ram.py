"""A fixed answer for psutil.virtual_memory (see tests/conftest.py)."""

from typing import NamedTuple

PLENTY_RAM_GB = 64.0


class FakeMemory(NamedTuple):
    total: int
    available: int
    percent: float
    used: int
    free: int


def fake_memory(free_gb: float, total_gb: float = PLENTY_RAM_GB) -> FakeMemory:
    free = int(free_gb * 2**30)
    total = int(max(total_gb, free_gb) * 2**30)
    return FakeMemory(total, free, 100.0 * (total - free) / total, total - free, free)
