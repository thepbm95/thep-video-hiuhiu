"""The two ffmpeg helpers of the track pass (B1b round 8) on a real clip: a red shot, a cut, a blue
shot. No model."""

import subprocess
from pathlib import Path

import pytest
from PIL import Image
from tests.helpers.media_factory import ffmpeg_binary

from vian_studio.config import Settings
from vian_studio.intelligence.regions import make_cuts_fn, make_frame_fn


@pytest.fixture
def clip(tmp_path: Path) -> Path:
    path = tmp_path / "two-shots.mp4"
    subprocess.run(
        [
            ffmpeg_binary(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=s=96x160:r=25:d=2",
            "-f", "lavfi", "-i", "color=c=blue:s=96x160:r=25:d=2",
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0,format=yuv420p[v]",
            "-map", "[v]", "-t", "4", str(path),
        ],
        check=True, capture_output=True, timeout=120,
    )  # fmt: skip
    return path


def test_the_cut_between_two_shots_is_found_and_the_scene_edges_are_not_cuts(
    clip: Path, tmp_path: Path
) -> None:
    cuts = make_cuts_fn(Settings(_env_file=None, data_root=tmp_path))
    found = cuts(clip, 0.0, 4.0)
    assert len(found) == 1 and found[0] == pytest.approx(2.0, abs=0.15)
    assert cuts(clip, 0.0, 1.9) == []  # a window that ends before the cut
    assert cuts(clip, 2.0, 1.9) == []  # a window that starts at the cut: the cut is its edge
    assert len(cuts(clip, 1.0, 2.0)) == 1  # the cut is one second into the window


def test_a_frame_is_taken_at_the_wanted_second_and_size(clip: Path, tmp_path: Path) -> None:
    grab = make_frame_fn(Settings(_env_file=None, data_root=tmp_path))
    first, second = tmp_path / "a.png", tmp_path / "b.png"
    grab(clip, 0.5, (27, 48), first)
    grab(clip, 3.0, (27, 48), second)
    with Image.open(first) as a, Image.open(second) as b:
        assert a.size == (27, 48) and b.size == (27, 48)
        assert b.convert("RGB").getpixel((13, 24)) == pytest.approx((0, 0, 255), abs=40)
        assert a.convert("RGB").getpixel((13, 24)) != b.convert("RGB").getpixel((13, 24))
