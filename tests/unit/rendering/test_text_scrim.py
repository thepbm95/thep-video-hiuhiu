"""The three-level scrim and the luma that picks it (decision 6)."""

import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from tests.helpers.media_factory import ffmpeg_binary

from vian_studio.config import Settings
from vian_studio.rendering.service import RenderService
from vian_studio.rendering.text_scrim import (
    LUMA_PAD_PX,
    SCRIM_ALPHA_SOFT,
    SCRIM_ALPHA_STRONG,
    keyframe_luma_p75,
    luma_p75,
    measure_luma_p75,
    nearest_keyframes,
    overlay_keyframes,
    scrim_level,
    scrim_picture,
    treatment,
)


def flat(value: int, size: tuple[int, int] = (108, 192)) -> Image.Image:
    return Image.new("RGB", size, (value, value, value))


def test_the_levels_change_at_130_and_175() -> None:
    assert [scrim_level(v) for v in (0, 129.9, 130, 150, 175, 175.1, 255)] == [0, 0, 1, 1, 1, 2, 2]


def test_the_percentile_is_the_75th_over_every_frame_and_needs_three_frames() -> None:
    bright_top = Image.new("RGB", (108, 192), (40, 40, 40))
    bright_top.paste((220, 220, 220), (0, 0, 108, 144))  # three quarters of the frame are bright
    assert luma_p75([bright_top] * 3, (0, 0, 1080, 1920), pad=0) == pytest.approx(220, abs=1)
    mostly_dark = Image.new("RGB", (108, 192), (40, 40, 40))
    mostly_dark.paste((220, 220, 220), (0, 0, 108, 40))  # a fifth: p75 stays dark, the mean too
    assert luma_p75([mostly_dark] * 3, (0, 0, 1080, 1920), pad=0) == pytest.approx(40, abs=1)
    with pytest.raises(ValueError, match="at least 3 frames"):
        luma_p75([flat(200), flat(200)], (0, 0, 100, 100))


def test_the_box_is_grown_by_the_pad_before_it_is_measured() -> None:
    frame = flat(30)
    frame.paste((250, 250, 250), (0, 0, 20, 192))  # a bright stripe, x 0-200 of 1080
    box = (260.0, 400.0, 600.0, 900.0)
    assert LUMA_PAD_PX == 24
    assert luma_p75([frame] * 3, box) == pytest.approx(30, abs=1)
    assert luma_p75([frame] * 3, (210.0, 400.0, 600.0, 900.0), pad=24) < 130
    assert luma_p75([frame] * 3, (210.0, 400.0, 600.0, 900.0), pad=100) > 30


def test_a_very_bright_picture_gives_dark_ink_to_the_clean_looks_and_a_scrim_to_the_rest() -> None:
    assert treatment(200, "m1") == (0, True)
    assert treatment(200, "m2") == (0, True)
    assert treatment(200, "m9") == (0, True)
    assert treatment(200, "m7") == (2, False)
    assert treatment(150, "m1") == (1, False)
    assert treatment(90, "m9") == (0, False)


@pytest.mark.parametrize("industry", ("food", "general"))
def test_the_patch_is_1_4_times_the_box_and_has_the_opacity_of_its_level(industry: str) -> None:
    for level, alpha in ((1, SCRIM_ALPHA_SOFT), (2, SCRIM_ALPHA_STRONG)):
        patch = scrim_picture(600, 300, industry, level)
        assert patch.size == (840, 420)
        peak = np.asarray(patch.getchannel("A")).max()
        assert 0.35 * 255 - 3 <= peak <= 0.55 * 255 + 3
        assert peak == pytest.approx(alpha * 255, abs=3)
        corner = np.asarray(patch.getchannel("A"))[0, 0]
        assert corner <= 2  # soft edge: next to nothing at the corner
    colour = np.asarray(scrim_picture(600, 300, industry, 1))[150:270, 300:540, :3].mean((0, 1))
    wanted = (0x2B, 0x18, 0x10) if industry == "food" else (0x0F, 0x13, 0x1C)
    assert tuple(round(v) for v in colour) == wanted


def test_the_patch_of_no_level_is_refused() -> None:
    with pytest.raises(ValueError):
        scrim_picture(100, 100, "food", 0)
    with pytest.raises(ValueError):
        scrim_picture(100, 100, "tech", 1)


def solid_video(path: Path, colour: str) -> Path:
    subprocess.run(
        [ffmpeg_binary(), "-y", "-v", "error", "-f", "lavfi", "-i",
         f"color=c={colour}:s=108x192:r=10:d=3", "-pix_fmt", "yuv420p", str(path)],
        check=True, timeout=60,
    )  # fmt: skip
    return path


def test_the_luma_of_a_clip_is_measured_on_its_own_frames(tmp_path: Path) -> None:
    box = (100.0, 200.0, 700.0, 600.0)
    white = measure_luma_p75(
        Path(ffmpeg_binary()), solid_video(tmp_path / "w.mp4", "white"), 0, 3, box
    )
    black = measure_luma_p75(
        Path(ffmpeg_binary()), solid_video(tmp_path / "b.mp4", "black"), 0, 3, box
    )
    assert scrim_level(white) == 2 and scrim_level(black) == 0


# ---- from the keyframes the render already has -------------------------------------
def test_the_keyframes_nearest_the_moment_come_first() -> None:
    names = ["k0", "k1", "k2", "k3", "k4"]
    assert nearest_keyframes(names, 0, 8000, 0) == ["k0", "k1", "k2"]
    assert nearest_keyframes(names, 0, 8000, 8000) == ["k4", "k3", "k2"]
    assert nearest_keyframes(names, 0, 8000, 4000)[0] == "k2"
    assert nearest_keyframes(names, 1000, 5000, 99_000, count=1) == ["k4"]  # past the end: clamped
    assert nearest_keyframes(["only"], 0, 100, 50) == ["only"]
    assert nearest_keyframes([], 0, 100, 50) == []


def test_luma_of_one_keyframe_is_enough_for_the_render_but_not_for_the_clip_measure() -> None:
    box = (100.0, 100.0, 500.0, 400.0)
    assert luma_p75([flat(220)], box, min_frames=1) == pytest.approx(220, abs=1)
    with pytest.raises(ValueError):
        luma_p75([flat(220)], box)
    with pytest.raises(ValueError):
        luma_p75([], box, min_frames=1)


def write_png(path: Path, value: int, size: tuple[int, int] = (320, 240)) -> Path:
    Image.new("RGB", size, (value, value, value)).save(path)
    return path


def test_a_keyframe_of_another_shape_is_fitted_like_the_clip_and_a_bad_file_raises(
    tmp_path: Path,
) -> None:
    wide = Image.new("RGB", (640, 360), (20, 20, 20))
    wide.paste((250, 250, 250), (220, 0, 420, 360))  # the middle third (the part the crop keeps)
    wide.save(tmp_path / "wide.png")
    box = (200.0, 400.0, 880.0, 1500.0)
    assert keyframe_luma_p75([tmp_path / "wide.png"], box) > 175
    assert keyframe_luma_p75([write_png(tmp_path / "dark.png", 30)], box) < 130
    with pytest.raises(OSError):
        keyframe_luma_p75([tmp_path / "missing.png"], box)
    (tmp_path / "bad.png").write_bytes(b"not a picture")
    with pytest.raises(OSError):
        keyframe_luma_p75([tmp_path / "bad.png"], box)


def test_each_chu_moi_text_gets_the_keyframes_of_the_clip_under_its_middle() -> None:
    scene = SimpleNamespace(keyframes=["a.png", "b.png", "c.png"], start_ms=0, end_ms=6000)
    other = SimpleNamespace(keyframes=[], start_ms=0, end_ms=5000)
    clips = [
        SimpleNamespace(scene_id="s1", timeline_in_ms=0, duration_ms=3000, source_in_ms=0),
        SimpleNamespace(scene_id="s2", timeline_in_ms=3000, duration_ms=3000, source_in_ms=3000),
        SimpleNamespace(scene_id="s3", timeline_in_ms=6000, duration_ms=2000, source_in_ms=0),
    ]
    texts = [
        SimpleNamespace(look="m1", start_ms=0, end_ms=2000),  # over s1 (starts at its source 0)
        SimpleNamespace(look="1", start_ms=0, end_ms=2000),  # not a chu-moi look
        SimpleNamespace(look="m9", start_ms=3500, end_ms=5500),  # over s2, source 3500-5500
        SimpleNamespace(look="m7", start_ms=6000, end_ms=8000),  # over s3: no keyframe
        SimpleNamespace(look="m2", start_ms=9000, end_ms=9500),  # over no clip
    ]

    def resolve(name: str) -> Path | None:
        return None if name == "c.png" else Path("data") / name

    found = overlay_keyframes(
        texts,
        clips,
        {"s1": scene, "s2": scene, "s3": other},
        resolve,
        frozenset({"m1", "m2", "m7", "m9"}),
    )
    assert set(found) == {0, 2}
    assert found[0][0] == Path("data/a.png")  # the start of the scene: the first keyframe
    assert Path("data/c.png") not in found[2] and found[2][0] == Path("data/b.png")


def test_the_service_hands_the_keyframes_of_chu_moi_texts_to_the_render(tmp_path: Path) -> None:
    from tests.helpers.planning import make_bounds
    from tests.helpers.timelines import make_draft

    keyframes = tmp_path / "scenes" / "x"
    keyframes.mkdir(parents=True)
    write_png(keyframes / "k1.png", 240)
    draft = make_draft(make_bounds(12, start_ms=1_000, length_ms=6_000)).model_copy(deep=True)
    timeline = draft.timeline
    first = timeline.tracks.video[0]
    hook = timeline.tracks.text[0].model_copy(update={"look": "m1", "start_ms": 0, "end_ms": 2000})
    timeline.tracks.text[:] = [hook, timeline.tracks.text[1]]
    scene = SimpleNamespace(keyframes=["scenes/x/k1.png"], start_ms=0, end_ms=9000)
    rows = {first.scene_id: SimpleNamespace(scene=scene)}
    on = SimpleNamespace(
        settings=Settings(_env_file=None, data_root=tmp_path, render_text_looks=True)
    )
    off = SimpleNamespace(settings=Settings(_env_file=None, data_root=tmp_path))
    found = RenderService._text_frames(on, timeline, rows)  # type: ignore[arg-type]
    assert list(found) == [0] and found[0] == (keyframes / "k1.png",)
    assert RenderService._text_frames(off, timeline, rows) == {}  # type: ignore[arg-type]
    escaping = {
        first.scene_id: SimpleNamespace(
            scene=SimpleNamespace(keyframes=["../outside.png"], start_ms=0, end_ms=9000)
        )
    }
    assert RenderService._text_frames(on, timeline, escaping) == {}  # type: ignore[arg-type]
