"""Real FFmpeg: a soft transition whose overlap rounds to 0 frames is a hard cut, not a lost clip.

A 10 ms overlap at 30 fps is 0 frames. The join used to become `xfade=fade:duration=0.010`
(0 ticks): FFmpeg 7.1 then dropped the whole incoming clip (59 frames out instead of 120, none
of them B's). `transition_joins` now makes it a hard cut before the lengths and sound follow."""

import shutil
import subprocess
from pathlib import Path

import pytest
from tests.helpers import media_factory
from tests.helpers.media_factory import ffmpeg_binary
from tests.helpers.planning import make_bounds
from tests.helpers.timelines import make_draft

from vian_studio.config import Settings
from vian_studio.planning.schemas import TimelineDraft
from vian_studio.rendering.filtergraph import (
    ClipAsset,
    FilterGraphBuilder,
    RenderAssets,
    RenderQuality,
    transition_joins,
)
from vian_studio.rendering.subtitles import find_font

FPS = 30
PIXELS = 54 * 96
SCENE_MS = 2_000  # A black, B white: 60 frames each, then a grey tail up to the 15 s minimum


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    settings = Settings(
        _env_file=None, data_root=tmp_path / "data", render_fps=FPS, render_dissolve_ms=10
    )
    if find_font(settings) is None:
        pytest.skip("no system font with Vietnamese support")
    return settings


def grey_frames(video: Path) -> list[bytes]:
    result = subprocess.run(
        [
            ffmpeg_binary(), "-nostdin", "-loglevel", "error", "-i", str(video),
            "-vf", "scale=54:96", "-pix_fmt", "gray", "-f", "rawvideo", "-",
        ],
        capture_output=True,
        timeout=120,
        check=True,
    )  # fmt: skip
    assert len(result.stdout) % PIXELS == 0
    return [result.stdout[i : i + PIXELS] for i in range(0, len(result.stdout), PIXELS)]


def draft_of(kind: str) -> tuple[TimelineDraft, list[str]]:
    bounds = make_bounds(4, start_ms=0, length_ms=12_000)
    draft = make_draft(
        bounds,
        plan=[
            ("hook", SCENE_MS),
            ("food", SCENE_MS),
            ("experience", 5_500),
            ("interaction", 5_500),
        ],
    )
    changed = draft.model_copy(deep=True)
    video = changed.timeline.tracks.video
    video[0] = video[0].model_copy(update={"transition_out": kind})
    return changed, list(bounds)


@pytest.mark.parametrize("kind", ["cut", "zoom", "zoom_strong"])
def test_a_tiny_overlap_still_shows_the_next_clip(
    kind: str, tmp_path: Path, settings: Settings
) -> None:
    draft, scene_ids = draft_of(kind)
    sources = tmp_path / "sources"
    sources.mkdir()
    colours = ("black", "white", "gray", "gray")
    assets = RenderAssets(
        clips={
            scene_id: ClipAsset(
                media_factory.flat(sources / f"{i}{colour}.mp4", colour, seconds=21), False
            )
            for i, (scene_id, colour) in enumerate(zip(scene_ids, colours, strict=True))
        },
        font=find_font(settings),
    )
    output = tmp_path / "out.mp4"
    plan = FilterGraphBuilder(settings).build(
        draft, assets, quality=RenderQuality.PREVIEW, ffmpeg=ffmpeg_binary(), output=output
    )
    work = tmp_path / "work"
    work.mkdir()
    for staged in plan.staged:
        if staged.text is not None:
            (work / staged.name).write_text(staged.text, encoding="utf-8", newline="\n")
        elif staged.data is not None:
            (work / staged.name).write_bytes(staged.data)
        elif staged.copy_from is not None:
            shutil.copyfile(staged.copy_from, work / staged.name)
    done = subprocess.run(plan.argv, cwd=work, capture_output=True, timeout=300)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")[-2000:]

    frames = grey_frames(output)
    means = [sum(frame) / PIXELS for frame in frames]
    white = sum(1 for mean in means if mean > 200)
    black = sum(1 for mean in means if mean < 40)
    assert abs(len(frames) - 15 * FPS) <= 2, len(frames)  # the planned 15 s
    assert abs(white - SCENE_MS * FPS // 1000) <= 3, (white, kind)  # B is there, about 2 s of it
    assert abs(black - SCENE_MS * FPS // 1000) <= 3, (black, kind)


@pytest.mark.parametrize("kind", ["cut", "zoom", "zoom_strong"])
def test_the_join_of_two_exact_length_clips_keeps_both(kind: str) -> None:
    """The join chain itself, fed exactly the footage the clip chains give it (A: its 2 s + the
    overlap, B: its 2 s), black then white: 120 frames, 60 of them white. With a 10 ms overlap
    kept as `xfade` FFmpeg ends the picture where A ends and B never shows (59-60 frames)."""
    draft, scene_ids = draft_of(kind)
    clips = draft.timeline.tracks.video[:2]
    assets = {scene_id: ClipAsset(Path("x.mp4"), False) for scene_id in scene_ids}
    joins = transition_joins(clips, 10, assets, FPS)
    overlaps = [join.overlap_ms for join in joins[:1]] + [0]
    lengths = [clip.duration_ms + overlap for clip, overlap in zip(clips, overlaps, strict=True)]
    chains = FilterGraphBuilder._join(  # noqa: SLF001
        clips, lengths, overlaps, FPS, with_audio=False, joins=joins[:2]
    )
    sources = ";".join(
        f"color=c={colour}:s=270x480:r={FPS}:d={length / 1000:.3f},fps={FPS},"
        f"format=yuv420p,setsar=1,"
        f"trim=duration={length / 1000:.3f},setpts=PTS-STARTPTS[v{i}]"
        for i, (colour, length) in enumerate(zip(("black", "white"), lengths, strict=True))
    )
    graph = f"{sources};{';'.join(chains)};[vjoin]scale=54:96,format=gray[g]"
    result = subprocess.run(
        [
            ffmpeg_binary(), "-nostdin", "-loglevel", "error", "-filter_complex", graph,
            "-map", "[g]", "-f", "rawvideo", "-",
        ],
        capture_output=True,
        timeout=60,
        check=True,
    )  # fmt: skip
    frames = [result.stdout[i : i + PIXELS] for i in range(0, len(result.stdout), PIXELS)]
    white = sum(1 for frame in frames if sum(frame) / PIXELS > 200)
    assert len(frames) == 4 * FPS, (len(frames), kind)
    assert abs(white - 2 * FPS) <= 1, (white, kind)
