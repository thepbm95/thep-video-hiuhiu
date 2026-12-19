"""The cut-out looks' RAM gate depends only on the number the test puts in, never on the machine
(tests/conftest.py fixes psutil's answer for every test)."""

from collections.abc import Callable
from pathlib import Path

import psutil
import pytest
from tests.helpers.fake_ram import PLENTY_RAM_GB, fake_memory

from vian_studio.config import Settings
from vian_studio.rendering import segmentation
from vian_studio.rendering.seg_looks import seg_feasible

BOX = (200, 500, 900, 1300)


def _settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, data_root=tmp_path / "data", seg_enabled=True)


def _verdict(config: Settings) -> tuple[str | None, bool, str]:
    ok, reason = seg_feasible("sticker", "Cá kho", clip_ms=6000, settings=config, main_boxes=[BOX])
    return segmentation.unavailable(config), ok, reason.split(":")[0]


def test_by_default_every_test_sees_plenty_of_free_ram(tmp_path: Path) -> None:
    assert psutil.virtual_memory().available == fake_memory(PLENTY_RAM_GB).available
    assert segmentation.available_ram_gb() == pytest.approx(PLENTY_RAM_GB)


@pytest.mark.parametrize("machine_gb", [2.0, 64.0])
def test_the_verdict_follows_the_patched_reading_not_the_machine_ram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, machine_gb: float
) -> None:
    monkeypatch.setattr(segmentation, "extra_missing", lambda: None)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: fake_memory(machine_gb))
    config = _settings(tmp_path)
    monkeypatch.setattr(segmentation, "available_ram_gb", lambda: 3.2)
    low = _verdict(config)
    monkeypatch.setattr(segmentation, "available_ram_gb", lambda: 7.5)
    enough = _verdict(config)
    assert low[1:] == (False, "seg_low_memory") and (low[0] or "").startswith("seg_low_memory")
    assert enough == (None, True, "ok")


def test_two_gb_and_sixty_four_gb_machines_give_the_same_verdicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(segmentation, "extra_missing", lambda: None)
    config = _settings(tmp_path)
    seen = []
    for machine_gb in (2.0, 64.0):
        monkeypatch.setattr(psutil, "virtual_memory", lambda g=machine_gb: fake_memory(g))
        row = []
        for patched in (3.2, 7.5):
            monkeypatch.setattr(segmentation, "available_ram_gb", lambda p=patched: p)
            row.append(_verdict(config))
        seen.append(row)
    assert seen[0] == seen[1]


def test_the_real_reader_still_converts_the_fake_to_gigabytes(
    fake_ram: Callable[[float], None],
) -> None:
    fake_ram(5.0)
    assert segmentation.available_ram_gb() == pytest.approx(5.0)
    assert segmentation.low_memory(Settings(_env_file=None, seg_min_available_gb=7.0)) is not None
