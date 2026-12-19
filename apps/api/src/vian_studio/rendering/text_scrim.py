"""The three-level scrim of the chu-moi looks, and the luma measure that picks it.

A text on a bright picture needs help: measure the luma of the area the text will cover on at least
three frames of the clip under it (box padded by LUMA_PAD_PX), take the 75th percentile of all the
pixels, and pick:

- under LUMA_SOFT (130): no scrim;
- LUMA_SOFT to LUMA_STRONG (175): a soft dark patch, 35-42 % (SCRIM_ALPHA_SOFT), 1.4x the text box;
- over LUMA_STRONG: a strong patch, 48-55 % (SCRIM_ALPHA_STRONG), or dark ink (#1C2230) for the
  clean looks m1, m2 and m9, where a black patch would look dirty (design).

The patch colour is #2B1810 (food) or #0F131C (general). Everything here is deterministic. The
functions are general (no look knows about them): a later look asks `treatment` for its answer.
"""

import subprocess
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from vian_studio.rendering.chu_moi_opts import (
    INDUSTRY_FOOD,
    INDUSTRY_GENERAL,
    M1,
    M2,
    M9,
    NO_SCRIM_LOOKS,
    PER_WORD_SCRIM_LOOKS,
)
from vian_studio.rendering.thresholds import DEFAULT_THRESHOLDS, Thresholds

SCRIM_NONE, SCRIM_SOFT, SCRIM_STRONG = 0, 1, 2
LUMA_SOFT = DEFAULT_THRESHOLDS.luma_soft  # the defaults live in `thresholds`
LUMA_STRONG = DEFAULT_THRESHOLDS.luma_strong
LUMA_PAD_PX = 24  # the measured area is the text box grown by this much on every side
MIN_FRAMES = 3
PERCENTILE = 75.0
SCRIM_BOX_SCALE = 1.4  # the patch is this much bigger than the text box
SCRIM_ALPHA_SOFT = 0.385  # the middle of 35-42 %
SCRIM_ALPHA_STRONG = 0.515  # the middle of 48-55 %
# level 3 (deepest, m8 words only): when a strong patch still leaves a thin word without contrast
SCRIM_DEEPEST = 3
SCRIM_ALPHA_DEEPEST = 0.72
SCRIM_ALPHA = {
    SCRIM_SOFT: SCRIM_ALPHA_SOFT,
    SCRIM_STRONG: SCRIM_ALPHA_STRONG,
    SCRIM_DEEPEST: SCRIM_ALPHA_DEEPEST,
}
SCRIM_RGB = {INDUSTRY_FOOD: (0x2B, 0x18, 0x10), INDUSTRY_GENERAL: (0x0F, 0x13, 0x1C)}
DARK_INK_LOOKS = frozenset({M1, M2, M9})  # looks that turn to dark ink over a very bright picture
Box = tuple[float, float, float, float]  # left, top, right, bottom in the 1080x1920 frame


def luma_of(image: Image.Image) -> np.ndarray:
    """The Rec. 601 luma (0-255) of every pixel of an image."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    luma: np.ndarray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return luma


def luma_p75(
    frames: Sequence[Image.Image], box: Box, pad: int = LUMA_PAD_PX, min_frames: int = MIN_FRAMES
) -> float:
    """The 75th percentile of the luma of `box` (grown by `pad`) over all `frames`.

    The frames are full 1080x1920 pictures or smaller ones of the same shape (the box is scaled to
    each frame). At least MIN_FRAMES frames: one frame would measure a moment, not the shot."""
    if len(frames) < min_frames or not frames:
        raise ValueError(f"the luma is measured on at least {min_frames} frames, got {len(frames)}")
    samples: list[np.ndarray] = []
    for frame in frames:
        sx, sy = frame.width / 1080, frame.height / 1920
        left = max(0, int((box[0] - pad) * sx))
        top = max(0, int((box[1] - pad) * sy))
        right = min(frame.width, int(np.ceil((box[2] + pad) * sx)))
        bottom = min(frame.height, int(np.ceil((box[3] + pad) * sy)))
        if right <= left or bottom <= top:
            raise ValueError(f"the box {box} is outside the frame")
        samples.append(luma_of(frame)[top:bottom, left:right].ravel())
    return float(np.percentile(np.concatenate(samples), PERCENTILE))


def scrim_level(p75: float, limits: Thresholds | None = None) -> int:
    """0 none, 1 soft, 2 strong for a measured luma (inclusive lower edges: 130 is soft, 175 is
    still soft, over 175 is strong)."""
    th = limits or DEFAULT_THRESHOLDS
    soft, strong = th.luma_soft, th.luma_strong
    if p75 < soft:
        return SCRIM_NONE
    if p75 <= strong:
        return SCRIM_SOFT
    return SCRIM_STRONG


def treatment(p75: float, look: str, limits: Thresholds | None = None) -> tuple[int, bool]:
    """(scrim level, dark ink) for a look on a picture of luma `p75`: over LUMA_STRONG the clean
    looks (DARK_INK_LOOKS) take dark ink and no scrim, the others the strong scrim."""
    if look in NO_SCRIM_LOOKS:  # m8, m12: a patch under a block that spans the frame is wrong
        return SCRIM_NONE, False
    level = scrim_level(p75, limits)
    if level == SCRIM_STRONG and look in DARK_INK_LOOKS:
        return SCRIM_NONE, True
    return level, False


@lru_cache(maxsize=32)
def scrim_picture(width: int, height: int, industry: str, level: int) -> Image.Image:
    """The soft patch for a text box of `width` x `height`: SCRIM_BOX_SCALE times its size, a
    rounded shape with a feathered edge, the level's opacity at its heart. A shared picture: copy it
    before changing it."""
    if level not in SCRIM_ALPHA:
        raise ValueError("a scrim picture is level 1 (soft) or 2 (strong)")
    rgb = SCRIM_RGB.get(industry)
    if rgb is None:
        raise ValueError(f"unknown industry {industry!r}")
    w, h = round(width * SCRIM_BOX_SCALE), round(height * SCRIM_BOX_SCALE)
    feather = max(8, round(min(w, h) * 0.16))
    mask = Image.new("L", (w, h), 0)
    inset = feather
    ImageDraw.Draw(mask).rounded_rectangle((inset, inset, w - inset, h - inset), feather, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(feather * 0.8))
    alpha = np.asarray(mask, dtype=np.float32) * SCRIM_ALPHA[level]
    out = Image.new("RGBA", (w, h), (*rgb, 0))
    out.putalpha(Image.fromarray(np.clip(alpha, 0, 255).astype(np.uint8), "L"))
    return out


def measure_luma_p75(
    ffmpeg: Path, video: Path, start_s: float, duration_s: float, box: Box, frames: int = MIN_FRAMES
) -> float:
    """`luma_p75` of a clip's own frames: `frames` (at least 3) pictures spread over
    [start_s, start_s + duration_s], taken by ffmpeg as small 270x480 frames (fit to the frame
    like the render does: scaled to cover, centre-cropped)."""
    if frames < MIN_FRAMES:
        raise ValueError(f"at least {MIN_FRAMES} frames")
    pictures: list[Image.Image] = []
    for index in range(frames):
        at = start_s + duration_s * (index + 0.5) / frames
        command = [
            str(ffmpeg), "-v", "error", "-ss", f"{at:.3f}", "-i", str(video),
            "-vf", "scale=270:480:force_original_aspect_ratio=increase,crop=270:480",
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]  # fmt: skip
        result = subprocess.run(command, capture_output=True, check=True)  # noqa: S603
        if len(result.stdout) != 270 * 480 * 3:
            raise RuntimeError(f"ffmpeg gave no frame at {at:.2f} s of {video.name}")
        pictures.append(Image.frombytes("RGB", (270, 480), result.stdout))
    return luma_p75(pictures, box)


# ---- from the clips' keyframes (the render's way: no extra decoding) -------------------------
KEYFRAMES_USED = 3  # the keyframes nearest the moment the text shows that are measured
KEYFRAME_SIZE = (
    270,
    480,
)  # each is fitted to the frame (scaled to cover, centre-cropped) at this size


def nearest_keyframes(
    keyframes: Sequence[str], start_ms: int, end_ms: int, at_ms: int, count: int = KEYFRAMES_USED
) -> list[str]:
    """The `count` keyframes of a scene (spread evenly from its start to its end) nearest to the
    source moment `at_ms`, nearest first. None when the scene has none."""
    if not keyframes:
        return []
    last = len(keyframes) - 1
    span = max(1, end_ms - start_ms)
    ratio = min(1.0, max(0.0, (at_ms - start_ms) / span))
    spots = [(abs((i / last if last else 0.0) - ratio), i) for i in range(len(keyframes))]
    return [keyframes[i] for _, i in sorted(spots)[:count]]


def window_keyframes(
    keyframes: Sequence[str], start_ms: int, end_ms: int, from_ms: int, to_ms: int
) -> list[str]:
    """Every keyframe of a scene (spread evenly from its start to its end) that lies in the source
    window [from_ms, to_ms], in time order; the one nearest the window's middle when none does."""
    if not keyframes:
        return []
    last = len(keyframes) - 1
    span = max(1, end_ms - start_ms)
    inside = [
        name
        for i, name in enumerate(keyframes)
        if from_ms <= start_ms + span * (i / last if last else 0.0) <= to_ms
    ]
    return inside or nearest_keyframes(keyframes, start_ms, end_ms, (from_ms + to_ms) // 2, 1)


def overlay_keyframes(
    overlays: Sequence[Any],
    clips: Sequence[Any],
    scenes: Mapping[str, Any],
    resolve: Callable[[str], Path | None],
    looks: frozenset[str],
) -> dict[int, tuple[Path, ...]]:
    """For each text overlay in one of `looks`, the keyframe files nearest the middle of its time on
    screen, taken from the clip that is on screen then (index of the overlay -> paths). An overlay
    over no clip, over a scene with no keyframe, or whose files `resolve` refuses is left out: the
    renderer then draws it without a scrim and says so. A look in PER_WORD_SCRIM_LOOKS (m8: each
    word has its own patch) gets EVERY keyframe of the scene inside the overlay's window, so the
    contrast under a word is checked on all of them, not only on the ones near the middle."""
    found: dict[int, tuple[Path, ...]] = {}
    for index, overlay in enumerate(overlays):
        if overlay.look not in looks:
            continue
        middle = (overlay.start_ms + overlay.end_ms) // 2
        clip = next(
            (c for c in clips if c.timeline_in_ms <= middle < c.timeline_in_ms + c.duration_ms),
            None,
        )
        scene = None if clip is None else scenes.get(clip.scene_id)
        if clip is None or scene is None:
            continue
        at = clip.source_in_ms + (middle - clip.timeline_in_ms)
        if overlay.look in PER_WORD_SCRIM_LOOKS:
            first = clip.source_in_ms + (overlay.start_ms - clip.timeline_in_ms)
            last = clip.source_in_ms + (overlay.end_ms - clip.timeline_in_ms)
            names = window_keyframes(
                list(scene.keyframes or []), scene.start_ms, scene.end_ms, first, last
            )
        else:
            names = nearest_keyframes(list(scene.keyframes or []), scene.start_ms, scene.end_ms, at)
        paths = tuple(p for p in (resolve(n) for n in names) if p is not None)
        if paths:
            found[index] = paths
    return found


def frame_lumas(paths: Sequence[Path]) -> list[np.ndarray]:
    """The luma (0-255) of keyframe files, each fitted to the frame as the render fits a clip
    (KEYFRAME_SIZE), as arrays to be measured many times (`luma_p75_in`). Raises OSError or
    ValueError when a file cannot be read."""
    out: list[np.ndarray] = []
    for path in paths:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        scale = max(KEYFRAME_SIZE[0] / rgb.width, KEYFRAME_SIZE[1] / rgb.height)
        resized = rgb.resize(
            (
                max(KEYFRAME_SIZE[0], round(rgb.width * scale)),
                max(KEYFRAME_SIZE[1], round(rgb.height * scale)),
            )
        )
        left = (resized.width - KEYFRAME_SIZE[0]) // 2
        top = (resized.height - KEYFRAME_SIZE[1]) // 2
        out.append(
            luma_of(resized.crop((left, top, left + KEYFRAME_SIZE[0], top + KEYFRAME_SIZE[1])))
        )
    return out


def luma_p75_in(luma: np.ndarray, box: Box, pad: int = LUMA_PAD_PX) -> float:
    """The 75th percentile of the luma of `box` (1080x1920 frame px, grown by `pad`) in one fitted
    frame (`frame_lumas`). Raises ValueError when the box is outside the frame."""
    sx, sy = luma.shape[1] / 1080, luma.shape[0] / 1920
    left = max(0, int((box[0] - pad) * sx))
    top = max(0, int((box[1] - pad) * sy))
    right = min(luma.shape[1], int(np.ceil((box[2] + pad) * sx)))
    bottom = min(luma.shape[0], int(np.ceil((box[3] + pad) * sy)))
    if right <= left or bottom <= top:
        raise ValueError(f"the box {box} is outside the frame")
    return float(np.percentile(luma[top:bottom, left:right], PERCENTILE))


def keyframe_luma_p75(paths: Sequence[Path], box: Box) -> float:
    """`luma_p75` of keyframe files (each fitted to the 1080x1920 frame as the render fits a clip),
    from one frame up: the keyframes are all the render has without decoding the clip. Raises
    OSError or ValueError when a file cannot be read or the box is outside the frame."""
    pictures: list[Image.Image] = []
    for path in paths:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        scale = max(KEYFRAME_SIZE[0] / rgb.width, KEYFRAME_SIZE[1] / rgb.height)
        resized = rgb.resize(
            (
                max(KEYFRAME_SIZE[0], round(rgb.width * scale)),
                max(KEYFRAME_SIZE[1], round(rgb.height * scale)),
            )
        )
        left = (resized.width - KEYFRAME_SIZE[0]) // 2
        top = (resized.height - KEYFRAME_SIZE[1]) // 2
        pictures.append(resized.crop((left, top, left + KEYFRAME_SIZE[0], top + KEYFRAME_SIZE[1])))
    return luma_p75(pictures, box, min_frames=1)
