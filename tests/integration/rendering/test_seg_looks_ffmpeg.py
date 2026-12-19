"""Real FFmpeg draws the cut-out text looks (styles 4 and 5) through the studio's own filter graph,
with a fake segmenter (a brightness threshold) in place of rembg: the clip keeps its 150 frames, the
sticker holds a dimmed frame and goes back to the live picture, the word sits behind the object."""

import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from tests.helpers.media_factory import ffmpeg_binary
from tests.helpers.planning import make_bounds
from tests.helpers.timelines import make_draft
from tests.integration.rendering.test_text_video_fill_ffmpeg import frame_count

from vian_studio.config import Settings
from vian_studio.planning.schemas import SegLook, TimelineDraft
from vian_studio.rendering import seg_looks, segmentation
from vian_studio.rendering.filtergraph import (
    ClipAsset,
    FilterGraphBuilder,
    RenderAssets,
    RenderQuality,
)
from vian_studio.rendering.segmentation import SegRuntime
from vian_studio.rendering.subtitles import find_font

CAPTURED: dict[str, Any] = {}
FPS = 30
BOUNDS = make_bounds(12, start_ms=0, length_ms=7_000)
W, H = 540, 960  # the preview


def moving_disc(path: Path) -> Path:
    """8 s, 360x640: a dark grey picture with a bright disc (radius 100) that sways a little."""
    expression = "if(lt(hypot(X-(180+40*sin(T*1.5)),Y-320),100),230,50)"
    subprocess.run(
        [
            ffmpeg_binary(), "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
            f"nullsrc=s=360x640:r=30:d=8,geq=lum='{expression}':cb=128:cr=128",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(path),
        ],
        check=True, capture_output=True, timeout=120,
    )  # fmt: skip
    return path


def threshold(image: Image.Image) -> np.ndarray:
    """The fake model: what is bright is the object."""
    grey = np.asarray(image.convert("L"), dtype=np.float32)
    return (grey > 140).astype(np.float32)


def five_seconds(look: SegLook | None) -> TimelineDraft:
    draft = make_draft(BOUNDS).model_copy(deep=True)
    first = draft.timeline.tracks.video[0]
    clip = first.model_copy(update={"source_out_ms": first.source_in_ms + 5_000, "seg_look": look})
    draft.timeline.tracks.video[:] = [clip]
    draft.timeline.tracks.text[:] = []
    return draft


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    root = tmp_path_factory.mktemp("seg")
    mp = pytest.MonkeyPatch()
    mp.setattr(segmentation, "extra_missing", lambda: None)  # the fake needs no rembg
    original = seg_looks._prepare_behind

    def spy(*args: Any, **kwargs: Any) -> Any:
        prepared = original(*args, **kwargs)
        CAPTURED["behind"] = prepared
        return prepared

    mp.setattr(seg_looks, "_prepare_behind", spy)  # keep the plan to compare the render with
    settings = Settings(_env_file=None, data_root=root / "data", render_fps=FPS, seg_enabled=True)
    source = moving_disc(root / "disc.mp4")
    yield {"root": root, "settings": settings, "source": source}
    mp.undo()


def render(env: dict[str, object], name: str, look: SegLook | None) -> tuple[Path, SegRuntime]:
    root, settings, source = env["root"], env["settings"], env["source"]
    assert isinstance(root, Path) and isinstance(settings, Settings) and isinstance(source, Path)
    work = root / f"work_{name}"
    runtime = SegRuntime(settings, work / "seg", threshold)
    assets = RenderAssets(
        clips={s: ClipAsset(source, False) for s in BOUNDS},
        font=find_font(settings),
        seg=runtime,
    )
    out = root / f"{name}.mp4"
    plan = FilterGraphBuilder(settings).build(
        five_seconds(look),
        assets,
        quality=RenderQuality.PREVIEW,
        ffmpeg=ffmpeg_binary(),
        output=out,
    )
    work.mkdir(parents=True, exist_ok=True)
    for staged in plan.staged:
        if staged.data is not None:
            (work / staged.name).write_bytes(staged.data)
    result = subprocess.run(plan.argv, cwd=work, capture_output=True, timeout=300)
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")[-2500:]
    assert not [w for w in plan.warnings if w.startswith("seg_skipped")], plan.warnings
    return out, runtime


def grey(video: Path, at: float) -> np.ndarray:
    raw = subprocess.run(
        [
            ffmpeg_binary(), "-nostdin", "-loglevel", "error", "-ss", f"{at:.3f}", "-i", str(video),
            "-frames:v", "1", "-vf", f"scale={W}:{H}", "-pix_fmt", "gray", "-f", "rawvideo", "-",
        ],
        capture_output=True, check=True, timeout=60,
    ).stdout  # fmt: skip
    return np.frombuffer(raw, dtype=np.uint8).reshape(H, W)


@pytest.fixture(scope="module")
def renders(env: dict[str, object]) -> dict[str, tuple[Path, SegRuntime]]:
    return {
        "plain": render(env, "plain", None),
        "sticker": render(env, "sticker", SegLook(kind="sticker", text="Cá kho", sub="đậm đà")),
        "behind": render(
            env, "behind", SegLook(kind="behind", text="NGON", at_ms=200, until_ms=3_400)
        ),
    }


def test_every_clip_keeps_its_length(renders: dict[str, tuple[Path, SegRuntime]]) -> None:
    for name, (video, _) in renders.items():
        assert frame_count(video) == 5 * FPS, name


def test_the_sticker_dims_the_picture_while_it_holds_and_goes_live_again(
    renders: dict[str, tuple[Path, SegRuntime]],
) -> None:
    video = renders["sticker"][0]
    corner = (slice(10, 90), slice(10, 90))
    live_before = grey(video, 0.3)[corner].mean()
    held = grey(video, 2.0)[corner].mean()
    live_after = grey(video, 4.7)[corner].mean()
    assert held < live_before - 8  # the picture round the sticker is dimmed
    assert abs(live_after - live_before) < 8  # live again at the end
    centre = grey(video, 2.0)[H // 2 - 20 : H // 2 + 20, W // 2 - 20 : W // 2 + 20].mean()
    assert centre > 150  # the cut-out dish is still there, bright
    only_one_mask = renders["sticker"][1].clock
    assert only_one_mask.masks_computed == 1  # ONE frame went through the model


def test_the_word_goes_behind_the_object(renders: dict[str, tuple[Path, SegRuntime]]) -> None:
    plain, behind = grey(renders["plain"][0], 2.0), grey(renders["behind"][0], 2.0)
    inside = plain > 200  # the disc of the plain clip
    outside = ~inside
    assert np.abs(plain.astype(int) - behind.astype(int))[inside].mean() < 12  # in front, as it was
    assert np.abs(plain.astype(int) - behind.astype(int))[outside].max() > 60  # the word is there
    before = grey(renders["behind"][0], 0.05)
    assert np.abs(grey(renders["plain"][0], 0.05).astype(int) - before.astype(int)).mean() < 1.5


def test_the_masks_were_made_for_the_word_window_only(
    renders: dict[str, tuple[Path, SegRuntime]],
) -> None:
    clock = renders["behind"][1].clock
    # 3.2 s window: a key every 4th frame is about 25 masks, never one for each of the 150 frames
    assert 15 <= clock.masks_computed <= 40
    report = renders["behind"][1].report(run_s=6.0, total_ms=5_000)
    assert any(line.startswith("seg_timing: clip 0 behind") for line in report)


# ---------------------------------------------------------------- decision 117: one schedule
def all_gray(video: Path) -> np.ndarray:
    raw = subprocess.run(
        [
            ffmpeg_binary(), "-nostdin", "-loglevel", "error", "-i", str(video),
            "-vf", f"scale={W}:{H}", "-pix_fmt", "gray", "-f", "rawvideo", "-",
        ],
        capture_output=True, check=True, timeout=120,
    ).stdout  # fmt: skip
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, H, W)


def test_the_render_follows_the_schedule_the_chooser_measured_on(
    renders: dict[str, tuple[Path, SegRuntime]],
) -> None:
    """Real FFmpeg, real frames: the opacity the word has at every frame is the schedule's (within a
    frame), and the word is where the plan put it from the first frame it shows (within 2 px)."""
    plan = CAPTURED["behind"].plan
    assert plan is not None
    schedule = plan.schedule(5 * FPS)
    plain, behind = all_gray(renders["plain"][0]), all_gray(renders["behind"][0])
    assert len(plain) == len(behind) == 5 * FPS
    alpha = np.asarray(plan.sprite.getchannel("A")) > 128
    luma = np.asarray(plan.sprite.convert("L"), np.float32)
    ink = alpha & (luma > 50 + 30)  # the pixels that show on the dark picture (the cream letters)
    ys, xs = np.nonzero(ink)
    k = W / 1080
    left, right = (plan.top_left[0] + xs.min()) * k, (plan.top_left[0] + xs.max() + 1) * k
    top, bottom = (plan.top_left[1] + ys.min()) * k, (plan.top_left[1] + ys.max() + 1) * k
    region = (slice(int(top), int(bottom) + 1), slice(int(left), int(right) + 1))
    diff = np.abs(behind.astype(np.float32) - plain.astype(np.float32))
    background = plain < 100  # not under the dish, which is in front of the word
    series = []
    for frame in range(len(plain)):
        wanted = background[frame][region]
        series.append(float(diff[frame][region][wanted].mean()) if wanted.any() else 0.0)
    full = max(series)
    measured = np.asarray(series) / full
    assert measured[: plan.window_start + plan.placement.entry].max() < 0.05  # nothing before
    for frame in range(len(measured)):  # within one frame of the schedule
        near = [schedule[i] for i in (frame - 1, frame, frame + 1) if 0 <= i < len(schedule)]
        assert min(abs(measured[frame] - s) for s in near) < 0.08, (frame, measured[frame], near)
    entry = plan.window_start + plan.placement.entry
    judged = entry + 11  # opacity 11/14 = 0.786: the old fade filter drew about 0.725 here
    assert abs(measured[judged] - schedule[judged]) < 0.06
    assert abs(schedule[judged] - 11 / plan.placement.fade_in_frames) < 1e-6

    # position: the same from the first frame it shows (no slide), as planned
    def where(frame: int) -> tuple[float, float, float, float]:
        padded = (
            slice(max(0, region[0].start - 6), region[0].stop + 6),
            slice(max(0, region[1].start - 6), region[1].stop + 6),
        )  # the word's own place (the dish's edge differs a little too, elsewhere)
        shown = diff[frame][padded] > 0.35 * diff[frame][region].max()
        rows, cols = np.nonzero(shown & background[frame][padded])
        return (
            float(cols.min() + padded[1].start),
            float(rows.min() + padded[0].start),
            float(cols.max() + 1 + padded[1].start),
            float(rows.max() + 1 + padded[0].start),
        )

    plateau = int(np.argmax(measured))
    early = entry + 7
    box_full, box_early = where(plateau), where(early)
    assert abs(box_full[1] - top) <= 2 and abs(box_full[0] - left) <= 4  # as planned
    assert abs(box_early[1] - box_full[1]) <= 2 and abs(box_early[3] - box_full[3]) <= 2
