"""Real FFmpeg draws style 3 (video in text) through the studio's own filter graph: a 5 s clip keeps
its 150 frames, shows the scene only through the letters while the word is held, and once the word
has opened the picture is the plain clip again (no black corner, no gap)."""

import subprocess
from pathlib import Path

import pytest
from tests.helpers.media_factory import ffmpeg_binary
from tests.helpers.planning import make_bounds
from tests.helpers.timelines import make_draft
from tests.integration.rendering.test_transitions_render import render

from vian_studio.config import Settings
from vian_studio.media.ffmpeg import resolve_tools
from vian_studio.planning.schemas import TimelineDraft
from vian_studio.rendering import text_video_fill as T
from vian_studio.rendering.filtergraph import ClipAsset, RenderAssets
from vian_studio.rendering.subtitles import find_font

FPS = 30
BOUNDS = make_bounds(12, start_ms=1_000, length_ms=7_000)
GW, GH = 54, 96  # the size of the grey frames below
# at least this bright everywhere in the plain clip (see bright_source); after the opening the
# render may not be darker than that, give or take what scaling and encoding do to it
SOURCE_FLOOR = 100
SLACK = 18


def bright_source(path: Path) -> Path:
    """8 s of a bright moving pattern: every pixel of every frame is at least SOURCE_FLOOR."""
    subprocess.run(
        [
            ffmpeg_binary(), "-nostdin", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i",
            "nullsrc=s=640x360:r=30:d=8,geq=lum='170+65*sin(X/23+T*3)*cos(Y/31-T*2)':cb=128:cr=128",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(path),
        ],
        check=True, capture_output=True, timeout=120,
    )  # fmt: skip
    return path


def five_seconds(text: str | None) -> TimelineDraft:
    draft = make_draft(BOUNDS).model_copy(deep=True)
    first = draft.timeline.tracks.video[0]
    clip = first.model_copy(
        update={"source_out_ms": first.source_in_ms + 5_000, "video_in_text": text}
    )
    draft.timeline.tracks.video[:] = [clip]
    draft.timeline.tracks.text[:] = []
    return draft


def frames(video: Path, times: list[float]) -> list[bytes]:
    out = []
    for at in times:
        result = subprocess.run(
            [
                ffmpeg_binary(), "-nostdin", "-loglevel", "error", "-ss", f"{at:.3f}",
                "-i", str(video), "-frames:v", "1", "-vf", f"scale={GW}:{GH}",
                "-pix_fmt", "gray", "-f", "rawvideo", "-",
            ],
            capture_output=True, check=True, timeout=60,
        )  # fmt: skip
        assert len(result.stdout) == GW * GH
        out.append(result.stdout)
    return out


def frame_count(video: Path) -> int:
    result = subprocess.run(
        [
            resolve_tools(Settings(_env_file=None)).ffprobe, "-v", "error", "-count_frames",
            "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames",
            "-of", "csv=p=0", str(video),
        ],
        capture_output=True, text=True, check=True, timeout=60,
    )  # fmt: skip
    return int(result.stdout.strip())


@pytest.fixture(scope="module")
def renders(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("fill")
    settings = Settings(_env_file=None, data_root=root / "data", render_fps=FPS)
    source = bright_source(root / "bright.mp4")
    assets = RenderAssets(
        clips={s: ClipAsset(source, False) for s in BOUNDS}, font=find_font(settings)
    )
    out: dict[str, Path] = {}
    for name, text in (("bare", None), ("word", "MỊ AN"), ("food_general", "PHỞ BÒ")):
        out[name] = root / f"{name}.mp4"
        render(settings, five_seconds(text), assets, root / f"work_{name}", out[name])
    return out


def test_the_clip_keeps_its_length_and_all_its_frames(renders: dict[str, Path]) -> None:
    assert frame_count(renders["bare"]) == 5 * FPS
    assert frame_count(renders["word"]) == 5 * FPS
    assert frame_count(renders["food_general"]) == 5 * FPS


def test_while_the_word_is_held_the_scene_shows_only_through_the_letters(
    renders: dict[str, Path],
) -> None:
    held, bare = frames(renders["word"], [1.2])[0], frames(renders["bare"], [1.2])[0]
    corners = [held[row * GW + col] for row in (2, 3, GH - 3) for col in (2, GW - 3)]
    assert max(corners) < 70  # the dark background (the scene is 100 or brighter there)
    assert min(bare) >= SOURCE_FLOOR - SLACK  # the plain clip is bright all over
    letters = [value for value in held if value >= SOURCE_FLOOR - SLACK]
    assert 0.03 * GW * GH < len(letters) < 0.45 * GW * GH  # some picture, through the letters


def mean_difference(a: bytes, b: bytes) -> float:
    return sum(abs(x - y) for x, y in zip(a, b, strict=True)) / len(a)


def test_after_the_opening_the_picture_is_the_plain_clip_with_no_black_in_it(
    renders: dict[str, Path],
) -> None:
    opened = T.HOLD_S + T.OPEN_S
    times = [opened + 0.05, opened + 0.5, 3.8, 4.9]
    for at, now, was in zip(
        times, frames(renders["word"], times), frames(renders["bare"], times), strict=True
    ):
        assert min(now) >= SOURCE_FLOOR - SLACK, at  # no black corner, no gap
        assert mean_difference(now, was) < 3, at


def test_the_clip_is_not_shifted_by_a_frame(renders: dict[str, Path]) -> None:
    """The style must not delay or hurry the clip: frame n of it is frame n of the plain clip (a
    picture read at 25 fps and drawn at 30 would shift it by a frame and stutter)."""
    for n in (90, 120, 145):
        mid = (n + 0.5) / FPS
        now = frames(renders["word"], [mid])[0]
        around = [frames(renders["bare"], [mid + d / FPS])[0] for d in (-1, 0, 1)]
        before, same, after = (mean_difference(now, other) for other in around)
        assert same < before and same < after, (n, before, same, after)


def test_the_opening_fills_up_and_never_loses_the_middle(renders: dict[str, Path]) -> None:
    """Once the window has reached the stroke it zooms into, the middle of the frame shows the
    scene; and the share of the frame showing the scene only grows over the opening, up to all."""
    reached = T.HOLD_S + T.OPEN_S / T.BLEND_RUSH + 0.05
    middle = [GH // 2 * GW + GW // 2 + shift for shift in (-3, 0, 3)]
    times = [reached + i * (T.HOLD_S + T.OPEN_S - reached) / 5 for i in range(6)]
    for at, frame in zip(times, frames(renders["word"], times), strict=True):
        assert min(frame[i] for i in middle) >= SOURCE_FLOOR - SLACK, at
    opening = [T.HOLD_S + i * T.OPEN_S / 9 for i in range(10)]
    shown = [
        sum(value >= SOURCE_FLOOR - SLACK for value in frame) / (GW * GH)
        for frame in frames(renders["word"], opening)
    ]
    assert all(later >= earlier - 0.03 for earlier, later in zip(shown, shown[1:], strict=False))
    assert shown[0] < 0.5 and shown[-1] > 0.99


def test_the_other_word_renders_too(renders: dict[str, Path]) -> None:
    opened = T.HOLD_S + T.OPEN_S
    now = frames(renders["food_general"], [opened + 0.3])[0]
    assert min(now) >= SOURCE_FLOOR - SLACK
