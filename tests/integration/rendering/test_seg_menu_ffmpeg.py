"""Real FFmpeg draws the menu card (K3) through the studio's own filter graph, with a fake
segmenter (a brightness threshold) in place of rembg: the video keeps its length, the picture is
held at each stop (the background moves in the plain render and does not here), the slabs stand
where the layout put them, and after the last card the running picture is blurred and brown."""

import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from tests.helpers.media_factory import ffmpeg_binary
from tests.helpers.planning import dish_claims, make_bounds
from tests.helpers.timelines import make_draft
from tests.integration.rendering.test_text_video_fill_ffmpeg import frame_count

from vian_studio.config import Settings
from vian_studio.planning.schemas import MenuCard, TimelineDraft
from vian_studio.rendering import segmentation
from vian_studio.rendering.filtergraph import (
    ClipAsset,
    FilterGraphBuilder,
    RenderAssets,
    RenderQuality,
)
from vian_studio.rendering.segmentation import SegRuntime
from vian_studio.rendering.subtitles import find_font

FPS = 30
BOUNDS = make_bounds(12, start_ms=0, length_ms=7_000)
W, H = 540, 960  # the preview
NAMES = ("Nem rán", "Sườn xào chua ngọt", "Đậu nhồi thịt sốt cà chua")
CLIP_MS = 3_000
STOPS = (1_000, 1_000, 600)  # ms from the start of each clip
SECONDS = 3 * CLIP_MS / 1000


def moving_disc(path: Path) -> Path:
    """9 s, 360x640: a bright disc on a dark picture that ripples everywhere (so that a held frame
    shows)."""
    expression = "if(lt(hypot(X-180,Y-320),100),230,30+20*sin(X/25+Y/40+T*7))"
    subprocess.run(
        [
            ffmpeg_binary(), "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
            f"nullsrc=s=360x640:r=30:d=9,geq=lum='{expression}':cb=110:cr=150",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(path),
        ],
        check=True, capture_output=True, timeout=120,
    )  # fmt: skip
    return path


def threshold(image: Image.Image) -> np.ndarray:
    grey = np.asarray(image.convert("L"), dtype=np.float32)
    return (grey > 140).astype(np.float32)


def three_dishes(cards: bool) -> TimelineDraft:
    scenes = list(BOUNDS)[:3]
    draft = make_draft(
        BOUNDS, claims=dish_claims(list(zip(scenes, NAMES, strict=True)))
    ).model_copy(deep=True)
    video = []
    for number, clip in enumerate(draft.timeline.tracks.video[:3]):
        update: dict[str, object] = {
            "source_out_ms": clip.source_in_ms + CLIP_MS,
            "timeline_in_ms": number * CLIP_MS,
            "transition_out": "cut",
            "motion": "none",
            "layout": "single",
            "panels": [],
            "label": None,
        }
        if cards:
            update["menu_card"] = MenuCard(at_ms=STOPS[number])
        video.append(clip.model_copy(update=update))
    draft.timeline.tracks.video[:] = video
    draft.timeline.tracks.text[:] = []
    return draft


@pytest.fixture(scope="module")
def renders(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[Path, SegRuntime]]:
    root = tmp_path_factory.mktemp("menu")
    mp = pytest.MonkeyPatch()
    mp.setattr(segmentation, "extra_missing", lambda: None)  # the fake needs no rembg
    settings = Settings(_env_file=None, data_root=root / "data", render_fps=FPS, seg_enabled=True)
    source = moving_disc(root / "disc.mp4")
    out: dict[str, tuple[Path, SegRuntime]] = {}
    for name, cards in (("plain", False), ("menu", True)):
        work = root / f"work_{name}"
        runtime = SegRuntime(settings, work / "seg", threshold)
        assets = RenderAssets(
            clips={s: ClipAsset(source, False) for s in BOUNDS},
            font=find_font(settings),
            seg=runtime,
        )
        video = root / f"{name}.mp4"
        plan = FilterGraphBuilder(settings).build(
            three_dishes(cards), assets, quality=RenderQuality.PREVIEW,
            ffmpeg=ffmpeg_binary(), output=video,
        )  # fmt: skip
        work.mkdir(parents=True, exist_ok=True)
        for staged in plan.staged:
            if staged.data is not None:
                (work / staged.name).write_bytes(staged.data)
        result = subprocess.run(plan.argv, cwd=work, capture_output=True, timeout=600)
        assert result.returncode == 0, result.stderr.decode("utf-8", "replace")[-2500:]
        assert not [w for w in plan.warnings if w.startswith("seg_skipped")], plan.warnings
        out[name] = (video, runtime)
    yield out
    mp.undo()


def rgb_frame(video: Path, frame: int) -> np.ndarray:
    raw = subprocess.run(
        [
            ffmpeg_binary(), "-nostdin", "-loglevel", "error", "-i", str(video),
            "-vf", f"select=eq(n\\,{frame}),scale={W}:{H}", "-frames:v", "1",
            "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
        ],
        capture_output=True, check=True, timeout=60,
    ).stdout  # fmt: skip
    return np.frombuffer(raw, dtype=np.uint8).reshape(H, W, 3)


def test_the_menu_keeps_the_length_of_the_video(
    renders: dict[str, tuple[Path, SegRuntime]],
) -> None:
    for name, (video, _) in renders.items():
        assert frame_count(video) == round(SECONDS * FPS), name


def test_before_the_first_stop_the_video_is_what_it_was(
    renders: dict[str, tuple[Path, SegRuntime]],
) -> None:
    for frame in (3, 20):
        plain, menu = rgb_frame(renders["plain"][0], frame), rgb_frame(renders["menu"][0], frame)
        assert np.abs(plain.astype(int) - menu.astype(int)).mean() < 1.5


@pytest.mark.parametrize("clip", [0, 1, 2])
def test_the_picture_is_held_at_each_of_the_three_stops(
    renders: dict[str, tuple[Path, SegRuntime]], clip: int
) -> None:
    stop = round(
        (clip * CLIP_MS + STOPS[clip]) * FPS / 1000
    )  # (the old test looked at clip 0 only)
    top = (slice(0, 100), slice(0, W))  # above the cards, away from the dish: the ripples only
    plain = [rgb_frame(renders["plain"][0], n)[top].astype(int) for n in (stop + 1, stop + 4)]
    held = [rgb_frame(renders["menu"][0], n)[top].astype(int) for n in (stop + 1, stop + 4)]
    assert np.abs(plain[0] - plain[1]).mean() > 3  # the plain picture moves
    assert np.abs(held[0] - held[1]).mean() < 1.0  # the held one does not
    # and it lives again after the hold (stop + HOLD_FRAMES): not held for good
    after = [rgb_frame(renders["menu"][0], n)[top].astype(int) for n in (stop + 7, stop + 10)]
    assert np.abs(after[0] - after[1]).mean() > 1.0


def test_after_the_last_card_the_picture_is_blurred_and_brown_and_the_slabs_are_up(
    renders: dict[str, tuple[Path, SegRuntime]],
) -> None:
    last = round(SECONDS * FPS) - 5
    plain, menu = rgb_frame(renders["plain"][0], last), rgb_frame(renders["menu"][0], last)
    strip = (slice(0, H), slice(W - 40, W))  # right of the slabs (x 60..960 of 1080)
    ripple = lambda a: float(a[strip].astype(float).mean(axis=2).std())  # noqa: E731
    assert ripple(menu) < 0.6 * ripple(plain)  # the ripples are washed out
    redder = menu[strip][..., 0].mean() - menu[strip][..., 2].mean()
    assert redder > 12  # house brown
    assert np.abs(plain.astype(int) - menu.astype(int)).mean() > 25  # slabs, pictures, wash
    # the three slabs: lighter bands in the left 90 % of the picture, one under another
    rows = (menu[:, 40:480].astype(float).mean(axis=(1, 2)) > menu[strip].mean() + 15).nonzero()[0]
    assert len(rows) > 150


def test_the_three_dishes_went_through_the_model_once_each(
    renders: dict[str, tuple[Path, SegRuntime]],
) -> None:
    clock = renders["menu"][1].clock
    assert clock.masks_computed == 3
    report = renders["menu"][1].report(run_s=6.0, total_ms=round(SECONDS * 1000))
    assert any(line.startswith("seg_timing: clip 0 menu") for line in report)
