"""The soft dark patch under a text on a bright picture (decision 6): measure the luma of the
area the text will cover on at least three frames of the clip under it (the box grown by
LUMA_PAD_PX), take the 75th percentile, and pick

- under scrim_luma_soft (130): no scrim;
- scrim_luma_soft to scrim_luma_strong (175): a soft patch, 35-42 %, 1.4x the text box;
- over scrim_luma_strong: a strong patch, 48-55 % (SCRIM_ALPHA_STRONG).

The patch colour is #2B1810 (food) or #0F131C (general).

NOTE (merge): lane B1 has the general module (git show lane/chu-moi-B1:apps/api/src/
vian_studio/rendering/text_scrim.py, which also knows dark ink for the clean looks). This file keeps
the same thresholds, alphas, colours and padding, only what style 5 needs, so that lane B3 does not
depend on an unmerged branch. When B1 is merged, replace this module by an import of that one.
"""

from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from vian_studio.rendering.thresholds import DEFAULT, SegThresholds

SCRIM_NONE, SCRIM_SOFT, SCRIM_STRONG = 0, 1, 2
LUMA_PAD_PX = 24
MIN_FRAMES = 3
PERCENTILE = 75.0
SCRIM_BOX_SCALE = 1.4
SCRIM_ALPHA = {SCRIM_SOFT: 0.385, SCRIM_STRONG: 0.515}  # the middle of 35-42 % and 48-55 %
SCRIM_RGB = {"food": (0x2B, 0x18, 0x10), "general": (0x0F, 0x13, 0x1C)}
Box = tuple[float, float, float, float]  # left, top, right, bottom in the 1080x1920 frame


def luma_p75(frames: Sequence[Image.Image], box: Box, pad: int = LUMA_PAD_PX) -> float:
    """The 75th percentile of the luma (Rec. 601, 0-255) of `box` grown by `pad`, over all
    `frames` (1080x1920 or smaller pictures of the same shape; the box is scaled to each)."""
    if len(frames) < MIN_FRAMES:
        raise ValueError(f"the luma is measured on at least {MIN_FRAMES} frames, got {len(frames)}")
    samples: list[np.ndarray] = []
    for frame in frames:
        sx, sy = frame.width / 1080, frame.height / 1920
        left, top = max(0, int((box[0] - pad) * sx)), max(0, int((box[1] - pad) * sy))
        right = min(frame.width, int(np.ceil((box[2] + pad) * sx)))
        bottom = min(frame.height, int(np.ceil((box[3] + pad) * sy)))
        if right <= left or bottom <= top:
            raise ValueError(f"the box {box} is outside the frame")
        rgb = np.asarray(frame.convert("RGB"), dtype=np.float32)
        luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        samples.append(luma[top:bottom, left:right].ravel())
    return float(np.percentile(np.concatenate(samples), PERCENTILE))


def scrim_level(p75: float, limits: SegThresholds = DEFAULT) -> int:
    """0 none, 1 soft, 2 strong: the soft edge is inclusive (130 is soft, 175 is still soft)."""
    if p75 < limits.scrim_luma_soft:
        return SCRIM_NONE
    return SCRIM_SOFT if p75 <= limits.scrim_luma_strong else SCRIM_STRONG


@lru_cache(maxsize=16)
def scrim_picture(width: int, height: int, industry: str, level: int) -> Image.Image:
    """The patch for a text box of `width` x `height`: SCRIM_BOX_SCALE times its size, a rounded
    shape with a feathered edge, the level's opacity at its heart. Shared: copy before changing."""
    if level not in SCRIM_ALPHA:
        raise ValueError("a scrim picture is level 1 (soft) or 2 (strong)")
    rgb = SCRIM_RGB.get(industry, SCRIM_RGB["food"])
    w, h = round(width * SCRIM_BOX_SCALE), round(height * SCRIM_BOX_SCALE)
    feather = max(8, round(min(w, h) * 0.16))
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (feather, feather, w - feather, h - feather), feather, fill=255
    )
    mask = mask.filter(ImageFilter.GaussianBlur(feather * 0.8))
    alpha = np.asarray(mask, dtype=np.float32) * SCRIM_ALPHA[level]
    out = Image.new("RGBA", (w, h), (*rgb, 0))
    out.putalpha(Image.fromarray(np.clip(alpha, 0, 255).astype(np.uint8), "L"))
    return out
