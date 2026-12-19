"""Free RAM is a fixed number in every test, never the machine's.

The cut-out looks (seg_*) refuse to be planned when less than `seg_min_available_gb` (7 GB) of RAM
is free (`segmentation.low_memory`, which reads `segmentation.available_ram_gb`, which reads
`psutil.virtual_memory().available`). A test that reached that read went red whenever the machine
was busy. So `psutil.virtual_memory` is replaced for EVERY test by a fixed "plenty" (64 GB); a test
about too little RAM sets its own number: the `fake_ram(gb)` fixture, or
`monkeypatch.setattr(segmentation, "available_ram_gb", lambda: 3.2)`.
The real reader (`available_ram_gb`) still runs, so the GiB conversion stays tested.
"""

from collections.abc import Callable

import psutil
import pytest
from tests.helpers.fake_ram import PLENTY_RAM_GB, fake_memory


@pytest.fixture
def fake_ram(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    """Call `fake_ram(3.2)`: the machine now has 3.2 GiB free (and 64 GiB in all)."""

    def put(free_gb: float) -> None:
        monkeypatch.setattr(psutil, "virtual_memory", lambda: fake_memory(free_gb))

    return put


@pytest.fixture(autouse=True)
def _plenty_of_free_ram(fake_ram: Callable[[float], None]) -> None:
    fake_ram(PLENTY_RAM_GB)
