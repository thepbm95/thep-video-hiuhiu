"""The "menu card" menu (K3, the approved demo C4b): the picture stops on a dish and the
dish is cut out WITH ITS PLATE and shrinks into a wide card with its name beside it; the next
dish does the same; when the last card has come in, the running video blurs and darkens to the house
brown and the cards slide into a column with an even gap between them.

It is a look of the WHOLE video (the cards stay up from the first stop to the end of the last
dish's clip), so unlike styles 4 and 5 (seg_looks.py, one clip each) it works on the joined picture
(chains() takes the join's label): VideoClip.menu_card marks up to MAX_CARDS clips, in time order.

How it is made (every number is a named constant):
- the frame of the stop is read through the clip's own chain (SegRuntime.read_frames), the model of
  rendering/segmentation.py cuts the FOOD out (SegRuntime.single_mask: the same loader, cache and
  clock as styles 4 and 5; nothing else is loaded), seg_menu_plate.py adds the plate (an ellipse
  or a quad fitted to the rim) and finishes the mask. The finished mask is cached by (scene, moment
  of the source, size, model version + plate-fit version).
- the cards are the demo's (900 x 280 glass slab, picture on one side and the name on the other,
  sides L R L), the picture is IMAGE_SHARE of the frame's width, shrunk by IMAGE_STEP_PX until the
  boxes round the pictures (picture + white border) and GAP_PX gaps lie inside the ZONE; then the
  gaps are exactly GAP_PX and the column is centred in the zone.
- Python draws what FFmpeg cannot (the flying pictures, the slabs, the names) frame by frame into
  three lossless videos: the picture layer (RGBA), the glass mask (the slabs' shapes; FFmpeg
  blurs the washed picture under them) and the wash ramp (how far the blur and the brown have
  come). The rest is a filter chain: the frame is held for HOLD_FRAMES at each stop, the blur and
  the brown wash come in on the ramp, the glass, then the layer.
- the names are the dish names the timeline VERIFIED for the clips (planning.effects
  .dish_names_by_clip); a clip without one blocks the look (k3_no_dish_name). No word is fixed in
  the code.
"""

import functools
import hashlib
import json
import logging
import math
import subprocess
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from vian_studio.config import Settings
from vian_studio.media.ffmpeg import IMAGE_INPUT_ARGS
from vian_studio.rendering import seg_menu_plate as plate
from vian_studio.rendering.font_packs import font_file, load_face
from vian_studio.rendering.seg_text import REF_H, REF_W, SAFE_X, png_bytes
from vian_studio.rendering.segmentation import (
    SegRequest,
    SegRuntime,
    too_slow,
    unavailable,
)
from vian_studio.rendering.text_looks import ACCENT_RGB

logger = logging.getLogger(__name__)

KIND = "menu"
MAX_CARDS = 3  # "tối đa 3 món"

# --- the picture and the column
IMAGE_SHARE = 0.40  # width of a dish's picture, as a share of the frame's width
IMAGE_STEP_PX = 2  # the picture is made this much narrower until the column fits
MIN_IMAGE_PX = 240
GAP_PX = 42  # the gap between two boxes (a box = the picture with its border, or the card)
ZONE_TOP_SHARE, ZONE_BOTTOM_SHARE = 0.10, 0.78  # the column lies between these shares of the height
BORDER_PX = 14  # the white border round the picture (the box grows by it on each side)
SLAB_W, SLAB_H = 900, 280
SLAB_X = SAFE_X[0]
SLAB_RADIUS = 40
PAD_X, GAP_TEXT, TEXT_PAD_R = 14, 18, 26
SIDES = ("L", "R", "L")  # the picture is on the left, the right, the left
PHASE_TOP = 200  # until the last card is in, the cards stack from here (the safe zone's top) ...
PHASE_GAP_PX = 50  # ... this far apart
SHADOW_MARGIN = 44

# --- the words
TEXT_FONT = "Phudu[wght].ttf"
TEXT_WEIGHT = 800
TEXT_SIZE, TEXT_FLOOR = 60, 34  # one size for every card of a video
LINE_HEIGHT = 1.14

# --- the time line (frames)
HOLD_FRAMES = 5  # the picture stays still this long at the stop
OUTLINE_FRAMES = 5  # the white border grows in over the first of them
FLIGHT_FRAMES = 15  # picture to card
TEXT_FRAMES = 6  # the name fades in after the flight
MIN_LIVE_BEFORE_MS = 600  # live picture before the stop
MIN_TAIL_MS = 2200  # what the last clip keeps after its stop: flight, name, the column held
MIN_AFTER_STOP_MS = 400  # what any clip keeps after its stop
DEFAULT_STOP_SHARE = 0.6  # the stop of a clip that names none, as a share of it
DEFAULT_LAST_STOP_SHARE = 0.35
MAX_SPAN_MS = 30_000  # from the first stop to the end of the last clip

# --- the colours (rendering/text_looks.py ACCENT_RGB) and the wash
BROWN = ACCENT_RGB["vi_an_brown"]
EARTH = ACCENT_RGB["earth_brown"]
CREAM = ACCENT_RGB["beige"]
DARK_INK = (58, 36, 32)
WASH_ALPHA = 0.66
WASH_EARTH_SHARE = 0.5  # the wash goes from brown at the top to this much earth at the bottom
BLUR_SIGMA = 36  # px at the reference frame
GLASS_BLUR_SIGMA = 20
GLASS_SATURATION = 0.55
SLAB_TINT_DARK = (22, 24, 30)
GLASS_WEIGHT = (0.32, 0.24)  # tint weight before / after the wash
CARD_SHADOW = 0.38

# --- the object
CLIP_MARGIN_SHARE = 0.02  # the dish with its plate keeps at least this share of the picture clear
# of each side (else the plate is cut flat by the edge of the picture)
ALT_STOP_OFFSETS_MS = (-300, 300, -600, 600, -900, 900, 1200)  # other stops tried, nearest first
MAX_ALT_STOPS = 4  # at most this many other frames are cut out for one dish (9 s of model each)
ALT_MIN_TAIL_MS = 1700  # the last clip may keep this little after a stop moved for a whole plate
MIN_OBJECT_SHARE = 0.04  # of the frame; under it the cut-out is no dish
MAX_OBJECT_SHARE = 2 / 3  # the DISH itself (the model's mask, before any plate) fills at most this
MAX_CUTOUT_SHARE = 0.85  # the dish with its plate fills at most this
STOP_VERSION = 3  # bump when what a stop keeps in the cache changes (part of CACHE_VARIANT)
RECT_FILL_MIN = 0.9  # a mask that fills this much of its tilted box is a rectangle (levelled)
CACHE_VARIANT = f"-menu-p{plate.PLATE_FIT_VERSION}f{plate.FINISH_VERSION}s{STOP_VERSION}"
GLASS_SCALE = 2  # the glass mask stream is this much smaller than the frame
WASH_FILE = "seg_menu_wash.png"


def stop_variant(req: SegRequest) -> str:
    """The cache variant of a clip's stops: CACHE_VARIANT and a signature of the clip's picture
    chain (its crop, look, bloom, finish grade: whatever is done to the source before a frame is
    read).
    The plate is fitted on the light parts of THAT picture, so the same scene at the same moment
    read through another chain is another mask (review K3 S6)."""
    chain = hashlib.sha1(req.chain_for(REF_W, REF_H).encode("utf-8")).hexdigest()[:10]  # noqa: S324
    return f"{CACHE_VARIANT}-c{chain}"


Box = tuple[int, int, int, int]


def _ease_out(p: float) -> float:
    return 1 - (1 - p) ** 3


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


# ---------------------------------------------------------------------- may it be planned
def menu_timing(
    length_ms: int,
    at_ms: int | None,
    *,
    last: bool,
    min_tail_ms: int = MIN_TAIL_MS,
    head_ms: int = 0,
    read_ms: int | None = None,
) -> int | str:
    """The stop (ms from the clip's start) or why not (code first). A clip that names none gets
    DEFAULT_STOP_SHARE of its live picture (the last clip DEFAULT_LAST_STOP_SHARE, so that the
    flight, the name and the held column fit after it).

    The live picture is what the source really plays: the clip's first `head_ms` hold its first
    frame, and past `read_ms` of the source the last frame is held (SegRequest.head_ms/read_ms), so
    it is [head_ms, min(length_ms, head_ms + read_ms)]. MIN_LIVE_BEFORE_MS of it must come before
    the stop and the keep (MIN_AFTER_STOP_MS, or `min_tail_ms` for the last clip) after it: a stop
    with a held picture after it has no motion left to show (review K3 S3)."""
    keep = min_tail_ms if last else MIN_AFTER_STOP_MS
    live_end = length_ms if read_ms is None else min(length_ms, head_ms + read_ms)
    live = live_end - head_ms
    if live < MIN_LIVE_BEFORE_MS + keep:
        real = "" if live == length_ms else f", phần chạy thật {live} ms"
        return (
            f"k3_clip_too_short: clip {length_ms} ms{real}, "
            f"cần ít nhất {MIN_LIVE_BEFORE_MS + keep} ms"
        )
    if at_ms is None:
        share = DEFAULT_LAST_STOP_SHARE if last else DEFAULT_STOP_SHARE
        at_ms = head_ms + min(max(round(live * share), MIN_LIVE_BEFORE_MS), live - keep)
    if at_ms - head_ms < MIN_LIVE_BEFORE_MS:
        return (
            f"k3_freeze_too_early: dừng hình ở {at_ms} ms, cần sau "
            f"{head_ms + MIN_LIVE_BEFORE_MS} ms"
        )
    if live_end - at_ms < keep:
        return (
            f"k3_freeze_too_late: sau chỗ dừng chỉ còn {live_end - at_ms} ms hình chạy thật, "
            f"cần {keep} ms"
        )
    return at_ms


def clip_margin(alpha: np.ndarray) -> float:
    """The nearest distance of the cut-out (alpha over SOLID) to a side of the picture, as a share
    of that side's length: 0 when it touches the edge (a plate cut flat there)."""
    ys, xs = np.nonzero(alpha > plate.SOLID)
    if len(xs) == 0:
        return 0.0
    height, width = alpha.shape
    return float(
        min(
            xs.min() / width,
            ys.min() / height,
            (width - 1 - xs.max()) / width,
            (height - 1 - ys.max()) / height,
        )
    )


def border_contact(alpha: np.ndarray) -> int:
    """How many cut-out pixels (alpha over SOLID) lie on the outermost ring of the picture: the
    length of the flat cut where the picture's edge crosses a plate."""
    solid = alpha > plate.SOLID
    return int(solid[0].sum() + solid[-1].sum() + solid[1:-1, 0].sum() + solid[1:-1, -1].sum())


def object_problem(mask: np.ndarray, dish_share: float | None = None) -> str | None:
    """Why the cut-out `mask` (the dish with its plate) is no dish, or None. `dish_share` is the
    share of the picture that the MODEL's mask of the dish took, before any plate was added: over
    MAX_OBJECT_SHARE (2/3) the dish is too big whatever the plate does (review K3 C3)."""
    return _size_problem(float((mask > plate.SOLID).mean()), dish_share)


def _size_problem(share: float, dish_share: float | None) -> str | None:
    if share < MIN_OBJECT_SHARE:
        return (
            f"k3_object_too_small: món chỉ chiếm {share:.0%} khung, "
            f"cần ít nhất {MIN_OBJECT_SHARE:.0%}"
        )
    if dish_share is not None and dish_share > MAX_OBJECT_SHARE:
        return (
            f"k3_object_too_big: món chiếm {dish_share:.0%} khung, "
            f"tối đa {MAX_OBJECT_SHARE:.0%}, không tách được"
        )
    if share > MAX_CUTOUT_SHARE:
        return f"k3_object_too_big: món chiếm {share:.0%} khung, không tách được"
    return None


# ---------------------------------------------------------------------- the words
def _face(size: int) -> ImageFont.FreeTypeFont:
    return load_face(font_file(TEXT_FONT), size, {"weight": TEXT_WEIGHT})


def text_width(image_px: int) -> int:
    """The room for the name on a card whose picture is `image_px` wide."""
    return SLAB_W - PAD_X - image_px - GAP_TEXT - TEXT_PAD_R


def _splits(name: str) -> list[tuple[str, ...]]:
    words = name.split()
    out: list[tuple[str, ...]] = [(" ".join(words),)]
    if len(words) >= 4:
        for cut in range(2, len(words) - 1):
            out.append((" ".join(words[:cut]), " ".join(words[cut:])))
    return out


def _fits(lines: Sequence[str], size: int, room: int) -> bool:
    face = _face(size)
    return max(face.getlength(line) for line in lines) <= room


def label_lines(names: Sequence[str], room: int) -> tuple[int, list[tuple[str, ...]]] | str:
    """(the font size shared by all the cards, the lines of each name), or "k3_label_too_wide: ..."
    when a name does not fit at TEXT_FLOOR. Per name the fewest lines that fit, the most even; the
    size is TEXT_SIZE, or the largest below it at which every name fits."""
    size = TEXT_SIZE
    while size >= TEXT_FLOOR:
        chosen: list[tuple[str, ...]] = []
        for name in names:
            options = [lines for lines in _splits(name) if _fits(lines, size, room)]
            if not options:
                break
            options.sort(key=lambda lines: (len(lines), abs(len(lines[0]) - len(lines[-1]))))
            chosen.append(options[0])
        if len(chosen) == len(names):
            return size, chosen
        size -= 2
    return f"k3_label_too_wide: tên món không vừa chỗ ở cỡ chữ {TEXT_FLOOR}"


def text_layer(lines: Sequence[str], size: int, room: int) -> tuple[np.ndarray, int]:
    """(premultiplied RGBA 0..1, shape (height, room, 4); height): white letters, a dark shadow."""
    face = _face(size)
    step = int(size * LINE_HEIGHT)
    height = step * len(lines) + 12
    base = Image.new("RGBA", (room, height), (0, 0, 0, 0))
    shade = Image.new("RGBA", (room, height), (0, 0, 0, 0))
    draw, draw_shade = ImageDraw.Draw(base), ImageDraw.Draw(shade)
    for row, line in enumerate(lines):
        x = (room - face.getlength(line)) / 2
        y = 4 + row * step
        draw_shade.text(
            (x + 2, y + 4), line, font=face, fill=(*DARK_INK, 230), stroke_width=4,
            stroke_fill=(*DARK_INK, 230),
        )  # fmt: skip
        draw.text((x, y), line, font=face, fill=(255, 255, 255, 255))
    out = Image.alpha_composite(shade.filter(ImageFilter.GaussianBlur(3)), base)
    array = np.asarray(out).astype(np.float32) / 255.0
    array[:, :, :3] *= array[:, :, 3:4]
    return array, height


# ---------------------------------------------------------------------- layout
@dataclass(frozen=True)
class MenuLayout:
    image_px: int  # the width of every picture
    heights: tuple[int, ...]  # the box of each card (picture + border, at least the slab)
    boxes: tuple[tuple[float, float], ...]  # top, bottom of each box in the column
    centres: tuple[float, ...]  # the final y of each card's centre
    gap: int

    @property
    def share(self) -> float:
        return self.image_px / REF_W


def plan_layout(aspects: Sequence[float]) -> MenuLayout | None:
    """The column for pictures whose height / width are `aspects`: IMAGE_SHARE of the width,
    narrower by IMAGE_STEP_PX until the boxes and the GAP_PX gaps lie inside the zone; None when
    even MIN_IMAGE_PX does not fit. The gaps are exactly GAP_PX and the column is centred."""
    count = len(aspects)
    if not 1 <= count <= MAX_CARDS:
        return None
    top, bottom = ZONE_TOP_SHARE * REF_H, ZONE_BOTTOM_SHARE * REF_H
    width = round(IMAGE_SHARE * REF_W) // 2 * 2
    while width >= MIN_IMAGE_PX:
        heights = tuple(max(SLAB_H, round(aspect * width) + 2 * BORDER_PX) for aspect in aspects)
        total = sum(heights) + (count - 1) * GAP_PX
        if total <= bottom - top:
            start = top + (bottom - top - total) / 2
            boxes: list[tuple[float, float]] = []
            for height in heights:
                boxes.append((start, start + height))
                start += height + GAP_PX
            return MenuLayout(
                width, heights, tuple(boxes), tuple((a + b) / 2 for a, b in boxes), GAP_PX
            )
        width -= IMAGE_STEP_PX
    return None


# ---------------------------------------------------------------------- the cut-out of one dish
def plate_tilt(alpha: np.ndarray) -> float:
    """How far (degrees, -45..45] a RECTANGULAR cut-out is turned; 0 for any other shape. A mask
    that fills RECT_FILL_MIN of its tilted bounding box is a rectangle (a spring-roll plate)."""
    import cv2

    contours, _ = cv2.findContours(
        (alpha > plate.SOLID).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return 0.0
    biggest = max(contours, key=cv2.contourArea)
    (_, _), (w, h), angle = cv2.minAreaRect(biggest)
    if w < 1 or h < 1 or cv2.contourArea(biggest) / (w * h) < RECT_FILL_MIN:
        return 0.0
    tilt = angle % 90
    return float(tilt - 90 if tilt > 45 else tilt)


class Cutout:
    """One dish: its picture and mask at the reference frame, its box (tilted level for a
    rectangle), and the pictures FFmpeg moves (the dish; the white border and its shadow)."""

    def __init__(self, frame: np.ndarray, alpha: np.ndarray, tilt: float | None = None) -> None:
        import cv2

        a = alpha.astype(np.float32) / 255.0
        self.alpha = a
        ys, xs = np.nonzero(a > 0.5)
        self.bx0, self.bx1 = int(xs.min()), int(xs.max()) + 1
        self.by0, self.by1 = int(ys.min()), int(ys.max()) + 1
        self.c0 = ((self.bx0 + self.bx1) / 2.0, (self.by0 + self.by1) / 2.0)
        self.ang = plate_tilt(alpha) if tilt is None else tilt
        contours, _ = cv2.findContours(
            (a > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        points = max(contours, key=len)[:, 0, :].astype(np.float32)
        matrix = cv2.getRotationMatrix2D(self.c0, self.ang, 1.0)
        rotated = points @ matrix[:, :2].T + matrix[:, 2]
        rx0, rx1 = float(rotated[:, 0].min()), float(rotated[:, 0].max())
        ry0, ry1 = float(rotated[:, 1].min()), float(rotated[:, 1].max())
        self.bw, self.bh = rx1 - rx0, ry1 - ry0  # the box of the LEVELLED picture
        self.off = ((rx0 + rx1) / 2.0 - self.c0[0], (ry0 + ry1) / 2.0 - self.c0[1])
        margin = BORDER_PX + 90
        x0, y0 = self.bx0 - margin, self.by0 - margin
        x1, y1 = self.bx1 + margin, self.by1 + margin
        self.cw, self.ch = x1 - x0, y1 - y0

        def crop(array: np.ndarray) -> np.ndarray:
            out = np.zeros((self.ch, self.cw) + array.shape[2:], array.dtype)
            sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, REF_W), min(y1, REF_H)
            out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = array[sy0:sy1, sx0:sx1]
            return out

        a_crop = crop(a)
        self._alpha_crop = a_crop
        self._frame_crop = crop(np.asarray(frame, np.uint8))
        solid = (a_crop > 0.5).astype(np.uint8)
        grown = cv2.dilate(solid, _disc(2 * BORDER_PX + 1))
        outline = cv2.GaussianBlur(grown.astype(np.float32), (0, 0), 1.2)
        shade = cv2.GaussianBlur(grown.astype(np.float32), (0, 0), 16.0)
        shadow = cv2.warpAffine(
            shade, np.array([[1, 0, 0], [0, 1, 16]], np.float32), (self.cw, self.ch)
        )
        self._ring_crop = outline.astype(np.float32)
        self._shade_crop = shadow.astype(np.float32)
        self.cc = (self.c0[0] - x0, self.c0[1] - y0)

    @property
    def aspect(self) -> float:
        return self.bh / self.bw

    def scale_for(self, image_px: int) -> float:
        return image_px / self.bw

    def pictures(self) -> tuple[Image.Image, Image.Image]:
        """(the dish, its white border with the shadow under it): straight RGBA pictures of ONE
        size, drawn so that the dish's centre is the picture's centre (FFmpeg turns and shrinks
        them about it). Made once; the motion is FFmpeg's."""
        a = self._alpha_crop
        dish = np.dstack([self._frame_crop, np.rint(a * 255).astype(np.uint8)])
        ring, shade = self._ring_crop, self._shade_crop * 0.55
        alpha = ring + shade * (1 - ring)
        colour = 255.0 * ring / np.maximum(alpha, 1e-4)
        border = np.dstack(
            [
                np.repeat(np.clip(colour, 0, 255)[:, :, None], 3, axis=2),
                np.clip(alpha * 255.0, 0, 255),
            ]
        )
        return (
            _centred(dish.astype(np.uint8), self.cc),
            _centred(np.rint(border).astype(np.uint8), self.cc),
        )


def _centred(rgba: np.ndarray, centre: tuple[float, float]) -> Image.Image:
    """`rgba` on a transparent canvas twice as wide and high as it needs to be, so that its point
    `centre` is the canvas' centre."""
    height, width = rgba.shape[:2]
    cx, cy = round(centre[0]), round(centre[1])
    half_w, half_h = max(cx, width - cx), max(cy, height - cy)
    canvas = np.zeros((2 * half_h, 2 * half_w, 4), np.uint8)
    canvas[half_h - cy : half_h - cy + height, half_w - cx : half_w - cx + width] = rgba
    return Image.fromarray(canvas, "RGBA")


def _disc(size: int) -> np.ndarray:
    import cv2

    return np.asarray(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))


# ---------------------------------------------------------------------- the slab
def _slab_arrays() -> dict[str, np.ndarray]:
    import cv2

    big = Image.new("L", (SLAB_W * 4, SLAB_H * 4), 0)
    ImageDraw.Draw(big).rounded_rectangle(
        (0, 0, SLAB_W * 4 - 1, SLAB_H * 4 - 1), radius=SLAB_RADIUS * 4, fill=255
    )
    mask = (
        np.asarray(big.resize((SLAB_W, SLAB_H), Image.Resampling.LANCZOS)).astype(np.float32) / 255
    )
    ring = np.clip(mask - cv2.erode(mask, np.ones((5, 5), np.uint8)), 0, 1)
    pad = np.zeros((SLAB_H + 2 * SHADOW_MARGIN, SLAB_W + 2 * SHADOW_MARGIN), np.float32)
    pad[SHADOW_MARGIN : SHADOW_MARGIN + SLAB_H, SHADOW_MARGIN : SHADOW_MARGIN + SLAB_W] = mask
    shadow = cv2.warpAffine(
        cv2.GaussianBlur(pad, (0, 0), 14),
        np.array([[1, 0, 0], [0, 1, 12]], np.float32),
        pad.shape[::-1],
    )
    light = np.broadcast_to(
        np.linspace(0.16, 0.04, SLAB_H, dtype=np.float32)[:, None, None], (SLAB_H, SLAB_W, 1)
    ).copy()
    half = cv2.resize(
        mask, (SLAB_W // GLASS_SCALE, SLAB_H // GLASS_SCALE), interpolation=cv2.INTER_AREA
    )
    return {
        "mask": mask,
        "ring": ring,
        "shadow": np.asarray(shadow),
        "light": light,
        "half": half,
    }


_SLAB: dict[str, np.ndarray] = {}


def slab() -> dict[str, np.ndarray]:
    if not _SLAB:
        _SLAB.update(_slab_arrays())
    return _SLAB


def _over(
    buffer: np.ndarray,
    colour: np.ndarray,
    alpha: np.ndarray,
    x: int,
    y: int,
    dirty: list[int] | None = None,
) -> None:
    """Premultiplied `colour` (h, w, 3) with `alpha` (h, w) over `buffer` (H, W, 4, premultiplied)
    at (x, y), clipped to the buffer; `dirty` [x0, y0, x1, y1] grows to hold what was touched."""
    height, width = alpha.shape
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + width, buffer.shape[1]), min(y + height, buffer.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    c = colour[y0 - y : y1 - y, x0 - x : x1 - x]
    a = alpha[y0 - y : y1 - y, x0 - x : x1 - x]
    region = buffer[y0:y1, x0:x1]
    region[..., :3] = c + region[..., :3] * (1 - a[:, :, None])
    region[..., 3] = a + region[..., 3] * (1 - a)
    if dirty is not None:
        dirty[:] = [min(dirty[0], x0), min(dirty[1], y0), max(dirty[2], x1), max(dirty[3], y1)]


def _darken(
    buffer: np.ndarray, alpha: np.ndarray, x: int, y: int, dirty: list[int] | None = None
) -> None:
    """Black with `alpha` over `buffer` (the slab's shadow): what is there is dimmed."""
    height, width = alpha.shape
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + width, buffer.shape[1]), min(y + height, buffer.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    a = alpha[y0 - y : y1 - y, x0 - x : x1 - x]
    region = buffer[y0:y1, x0:x1]
    region[..., :3] *= 1 - a[:, :, None]
    region[..., 3] = a + region[..., 3] * (1 - a)
    if dirty is not None:
        dirty[:] = [min(dirty[0], x0), min(dirty[1], y0), max(dirty[2], x1), max(dirty[3], y1)]


@functools.lru_cache(maxsize=300)
def _slab_glass(level: int) -> tuple[np.ndarray, np.ndarray]:
    """(premultiplied colour, alpha) of the slab's glass tint when the wash is `level`/255 in:
    the dark tint going to cream, lightened from the top; the slab's shape is not in it."""
    kt = level / 255.0
    parts = slab()
    tint = np.array(SLAB_TINT_DARK, np.float32) * (1 - kt) + np.array(CREAM, np.float32) * kt
    weight = GLASS_WEIGHT[0] * (1 - kt) + GLASS_WEIGHT[1] * kt
    light = parts["light"] * (1 - 0.5 * kt)
    colour = tint * weight * (1 - light) + 255.0 * light
    return colour.astype(np.float32), (1 - (1 - weight) * (1 - light)).astype(np.float32)


@dataclass
class CardArt:
    """One card of the column."""

    clip: int
    name: str
    lines: tuple[str, ...]
    side: str
    cutout: Cutout
    scale: float  # picture shrink: the picture lands IMAGE_SHARE wide
    text: np.ndarray
    text_h: int
    final_cy: float
    phase_cy: float

    def slot_pivot(self, cy: float, image_px: int) -> tuple[float, float]:
        """Where the cut-out's centre goes so that its (levelled) box centres on the card's slot."""
        cx = (
            SLAB_X + PAD_X + image_px / 2.0
            if self.side == "L"
            else SLAB_X + SLAB_W - PAD_X - image_px / 2.0
        )
        return cx - self.scale * self.cutout.off[0], cy - self.scale * self.cutout.off[1]

    def text_origin(self, cy: float) -> tuple[float, float]:
        image_px = round(self.cutout.bw * self.scale)
        x = SLAB_X + (PAD_X + image_px + GAP_TEXT if self.side == "L" else TEXT_PAD_R)
        return x, cy - self.text_h / 2.0


def _n(value: float) -> str:
    return f"{value:.6g}"


def _clip01(start: float, length: float) -> str:
    """FFmpeg expression: 0 until `start` seconds, then 1 over `length` seconds."""
    return f"clip((t-{_n(start)})/{_n(length)},0,1)"


def _ease(expression: str) -> str:
    return f"(1-pow(1-{expression},3))"


def _straight(premultiplied: np.ndarray) -> Image.Image:
    """A premultiplied float RGBA buffer (colour 0..255, alpha 0..1) as a straight RGBA picture."""
    alpha = premultiplied[..., 3:4]
    colour = np.clip(premultiplied[..., :3] / np.maximum(alpha, 1e-4), 0, 255)
    out = np.concatenate([colour, np.clip(alpha * 255.0, 0, 255)], axis=2)
    return Image.fromarray(np.rint(out).astype(np.uint8), "RGBA")


def slab_picture(kt: float) -> Image.Image:
    """The card's glass with its shadow and its edge, when the wash is `kt` (0..1) in: the dark
    tint at 0, cream at 1 (the picture is as big as the slab and SHADOW_MARGIN round it)."""
    parts = slab()
    buffer = np.zeros((SLAB_H + 2 * SHADOW_MARGIN, SLAB_W + 2 * SHADOW_MARGIN, 4), np.float32)
    _darken(buffer, CARD_SHADOW * parts["shadow"], 0, 0)
    base, base_a = _slab_glass(round(kt * 255))
    cover = parts["mask"][:, :, None]
    _over(buffer, cover * base, (cover * base_a)[:, :, 0], SHADOW_MARGIN, SHADOW_MARGIN)
    edge = (
        np.array((255, 255, 255), np.float32) * (1 - kt)
        + np.array((255, 246, 226), np.float32) * kt
    )
    ring = parts["ring"] * (0.38 + 0.3 * kt)
    _over(buffer, ring[:, :, None] * edge, ring, SHADOW_MARGIN, SHADOW_MARGIN)
    return _straight(buffer)


def glass_mask_picture() -> Image.Image:
    """The slab's shape at 1/GLASS_SCALE size: white, its alpha is the shape."""
    half = slab()["half"]
    out = np.zeros(half.shape + (4,), np.uint8)
    out[..., :3] = 255
    out[..., 3] = np.rint(np.clip(half, 0, 1) * 255)
    return Image.fromarray(out, "RGBA")


def text_picture(card: "CardArt") -> Image.Image:
    return _straight(np.concatenate([card.text[:, :, :3] * 255.0, card.text[:, :, 3:]], axis=2))


class MenuScene:
    """The menu as FFmpeg draws it: still pictures made once (the dish, its border, the card's
    glass in two tints, the name) and expressions of the time that move them. `stops` are the
    frames (counted from the window's first) at which each card's dish stops.

    Only one thing is not an expression: nothing. Everything that moves is a position, a size, a
    turn or a fade of a still picture; the one thing that cannot be a plain overlay (a picture that
    is turned and shrunk about its centre while it flies to its card) is turned first on a canvas
    of fixed size and then shrunk with `scale eval=frame`."""

    def __init__(self, cards: Sequence[CardArt], layout: MenuLayout, stops: Sequence[int]) -> None:
        self.cards, self.layout, self.stops = list(cards), layout, list(stops)
        self.slide_from = self.stops[-1] + HOLD_FRAMES

    # -- the clock (used by the tests, and the same numbers the expressions carry)
    def ramp_at(self, g: int) -> float:
        if g <= self.slide_from:
            return 0.0
        return _ease_out(_clamp01((g - self.slide_from) / FLIGHT_FRAMES))

    def card_cy(self, index: int, kt: float) -> float:
        card = self.cards[index]
        if index == len(self.cards) - 1:
            return card.final_cy
        return card.phase_cy + (card.final_cy - card.phase_cy) * kt

    # -- the still pictures
    def pictures(self) -> list[tuple[str, Image.Image]]:
        named: list[tuple[str, Image.Image]] = []
        dark, cream = slab_picture(0.0), slab_picture(1.0)
        for number, card in enumerate(self.cards):
            dish, border = card.cutout.pictures()
            named += [
                (f"seg_menu_dish{number}.png", dish),
                (f"seg_menu_ring{number}.png", border),
                (f"seg_menu_slab{number}d.png", dark),
                (f"seg_menu_slab{number}c.png", cream),
                (f"seg_menu_text{number}.png", text_picture(card)),
            ]
        named.append(("seg_menu_mask.png", glass_mask_picture()))
        return named

    def names(self) -> list[str]:
        """The files of the pictures, in the order of `pictures()`: by the index of the card, so
        that asking for a name makes no picture (it was five times a render before)."""
        named: list[str] = []
        for number in range(len(self.cards)):
            named += [
                f"seg_menu_dish{number}.png",
                f"seg_menu_ring{number}.png",
                f"seg_menu_slab{number}d.png",
                f"seg_menu_slab{number}c.png",
                f"seg_menu_text{number}.png",
            ]
        named.append("seg_menu_mask.png")
        return named

    # -- expressions of the time (seconds from the window's start)
    def _kt(self, fps: int) -> str:
        return _ease(_clip01(self.slide_from / fps, FLIGHT_FRAMES / fps))

    def _cy(self, index: int, fps: int) -> str:
        card = self.cards[index]
        if index == len(self.cards) - 1:
            return _n(card.final_cy)
        return f"({_n(card.phase_cy)}+({_n(card.final_cy - card.phase_cy)})*{self._kt(fps)})"

    def _pe(self, index: int, fps: int) -> str:
        start = (self.stops[index] + HOLD_FRAMES) / fps
        return _ease(_clip01(start, FLIGHT_FRAMES / fps))

    def ramp_chain(self, out: str, fps: int, frames: int) -> str:
        """The stream (16 x 16, grey) whose value is how far the blur and the wash have come."""
        ease = _ease(f"clip((T-{_n(self.slide_from / fps)})/{_n(FLIGHT_FRAMES / fps)},0,1)")
        return (
            f"color=c=black:s=16x16:r={fps}:d={_n(frames / fps + 1)},format=gray,"
            f"geq=lum='255*{ease}',trim=end_frame={frames},setpts=N/({fps}*TB)[{out}]"
        )

    def glass_chains(
        self, out: str, first_input: int, fps: int, size: tuple[int, int], frames: int
    ) -> list[str]:
        """The stream (grey, `size` / GLASS_SCALE) that is white where the cards' glass is: each
        card's shape slides with its card and comes in over the second half of its flight."""
        width, height = size
        k = width / REF_W
        index = first_input + self.names().index("seg_menu_mask.png")
        count = len(self.cards)
        chains = [
            f"color=c=black:s={round(width / GLASS_SCALE)}x{round(height / GLASS_SCALE)}"
            f":r={fps}:d={_n(frames / fps + 1)},format=rgba,trim=end_frame={frames},"
            f"setpts=N/({fps}*TB)[gl0]",
            f"[{index}:v:0]format=rgba,scale=iw*{_n(k)}:ih*{_n(k)}:flags=bilinear,"
            f"split={count}" + "".join(f"[gm{n}]" for n in range(count)),
        ]
        head = "gl0"
        for number in range(count):
            first = self.stops[number] + HOLD_FRAMES + 7  # the glass starts to show at f = 8
            chains.append(
                f"[gm{number}]loop=loop={frames - first}:size=1:start=0,"
                f"trim=end_frame={frames - first},setpts=N/({fps}*TB),"
                f"fade=t=in:st={_n(0.5 / fps)}:d={_n(7.5 / fps)}:alpha=1,"
                f"setpts=PTS+{_n(first / fps)}/TB[gmv{number}]"
            )
            y = f"round(({self._cy(number, fps)}-{_n(SLAB_H / 2)})/{GLASS_SCALE}*{_n(k)})"
            chains.append(
                f"[{head}][gmv{number}]overlay=x={round(SLAB_X / GLASS_SCALE * k)}:y='{y}'"
                f":eof_action=pass:format=auto[gl{number + 1}]"
            )
            head = f"gl{number + 1}"
        chains.append(f"[{head}]format=gray[{out}]")
        return chains

    def sprite_chains(
        self, base: str, out: str, first_input: int, fps: int, size: tuple[int, int], frames: int
    ) -> list[str]:
        """Overlay the cards on `base` (the window's picture): glass, name, then the dishes."""
        width, height = size
        k = width / REF_W
        names = self.names()

        def source(name: str) -> str:
            return f"[{first_input + names.index(name)}:v:0]format=rgba"

        def shrink() -> str:
            return "" if abs(k - 1) < 1e-9 else f",scale=iw*{_n(k)}:ih*{_n(k)}:flags=bilinear"

        def still(name: str, label: str, first: int, fades: str = "") -> list[str]:
            """The picture, still, from frame `first` to the window's end; `fades` act on it
            (times counted from `first`)."""
            count = frames - first
            tail = (
                f",loop=loop={count}:size=1:start=0,trim=end_frame={count},"
                f"setpts=N/({fps}*TB){fades},setpts=PTS+{_n(first / fps)}/TB"
            )
            return [f"{source(name)}{shrink()}{tail}[{label}]"]

        chains: list[str] = []
        head = base
        count = len(self.cards)
        for number, card in enumerate(self.cards):
            stop, shown = self.stops[number], self.stops[number] + HOLD_FRAMES + 7
            cy = self._cy(number, fps)
            top = f"round(({cy}-{_n(SLAB_H / 2 + SHADOW_MARGIN)})*{_n(k)})"
            left = round((SLAB_X - SHADOW_MARGIN) * k)
            slide = self.slide_from  # the cream glass comes in with the wash, the dark one goes
            begin = min(shown, slide)
            dark_fades = (
                f",fade=t=in:st={_n((shown + 0.5 - begin) / fps)}:d={_n(7.5 / fps)}:alpha=1"
                f",fade=t=out:st={_n((slide - begin) / fps)}:d={_n(FLIGHT_FRAMES / fps)}:alpha=1"
            )
            chains += still(f"seg_menu_slab{number}d.png", f"sd{number}", begin, dark_fades)
            chains.append(
                f"[{head}][sd{number}]overlay=x={left}:y='{top}':eof_action=pass:format=auto"
                f"[ov{number}a]"
            )
            head = f"ov{number}a"
            kt_fade = f",fade=t=in:st=0:d={_n(FLIGHT_FRAMES / fps)}:alpha=1"
            if number == count - 1:  # this card is still coming in while the wash comes
                kt_fade += (
                    f",fade=t=in:st={_n((shown + 0.5 - slide) / fps)}:d={_n(7.5 / fps)}:alpha=1"
                )
            chains += still(f"seg_menu_slab{number}c.png", f"sc{number}", slide, kt_fade)
            chains.append(
                f"[{head}][sc{number}]overlay=x={left}:y='{top}':eof_action=pass:format=auto"
                f"[ov{number}b]"
            )
            head = f"ov{number}b"
            room_first = stop + HOLD_FRAMES + FLIGHT_FRAMES
            rise = _clip01(room_first / fps, TEXT_FRAMES / fps)
            nudge = f"{_n(10 * k)}*pow(1-{rise},3)"
            tx, _ = card.text_origin(0.0)
            text_top = f"round(({cy}-{_n(card.text_h / 2)})*{_n(k)}+{nudge})"
            chains += still(
                f"seg_menu_text{number}.png", f"tx{number}", room_first,
                f",fade=t=in:st=0:d={_n(TEXT_FRAMES / fps)}:alpha=1",
            )  # fmt: skip
            chains.append(
                f"[{head}][tx{number}]overlay=x={round(tx * k)}:y='{text_top}'"
                f":eof_action=pass:format=auto[ov{number}c]"
            )
            head = f"ov{number}c"
        for number in range(count):
            head = self._dish_chains(chains, head, number, source, fps, k, frames)
        chains.append(f"[{head}]format=yuv420p,setsar=1[{out}]")
        return chains

    def _dish_chains(
        self,
        chains: list[str],
        head: str,
        number: int,
        source: Callable[[str], str],
        fps: int,
        k: float,
        frames: int,
    ) -> str:
        """The dish and its border of card `number`: the flight (turned, shrunk and moved by
        expressions, for HOLD_FRAMES + FLIGHT_FRAMES frames), then the landed picture (turned and
        shrunk once, moved with its card)."""
        card = self.cards[number]
        cut = card.cutout
        stop = self.stops[number]
        flight = HOLD_FRAMES + FLIGHT_FRAMES
        landed_at = stop + flight
        pe = self._pe(number, fps)
        pivot_x, pivot_y = card.slot_pivot(card.final_cy, self.layout.image_px)
        offset_y = pivot_y - card.final_cy  # the picture's centre is this far above its card's
        cy = self._cy(number, fps)
        px = f"({_n(cut.c0[0])}+({_n(pivot_x - cut.c0[0])})*{pe})"
        py = f"({_n(cut.c0[1])}+({cy}+({_n(offset_y)})-({_n(cut.c0[1])}))*{pe})"
        turn = ""
        landed_turn = ""
        if abs(cut.ang) > 1e-6:
            radians = math.radians(cut.ang)
            turn = (
                f"rotate=a='-({_n(radians)})*{pe}':ow='ceil(hypot(iw,ih))':oh='ceil(hypot(iw,ih))'"
                ":c=black@0,"
            )
            landed_turn = (
                f"rotate=a={_n(-radians)}:ow='ceil(hypot(iw,ih))':oh='ceil(hypot(iw,ih))'"
                ":c=black@0,"
            )
        grow = f"(1+({_n(card.scale - 1)})*{pe})"
        dish, ring = f"seg_menu_dish{number}.png", f"seg_menu_ring{number}.png"
        tag = f"fl{number}"
        # the flight: from the stop, HOLD_FRAMES + FLIGHT_FRAMES frames
        chains += [
            f"{source(dish)},split=2[{tag}d][{tag}D]",
            f"{source(ring)},split=2[{tag}r][{tag}R]",
            f"[{tag}d]loop=loop={flight}:size=1:start=0,trim=end_frame={flight},"
            f"setpts=N/({fps}*TB)[{tag}dd]",
            f"[{tag}r]loop=loop={flight + 1}:size=1:start=0,trim=end_frame={flight + 1},"
            f"setpts=N/({fps}*TB),fade=t=in:st=0:d={_n(OUTLINE_FRAMES / fps)}:alpha=1,"
            f"trim=start_frame=1,setpts=N/({fps}*TB)[{tag}rr]",
            f"[{tag}rr][{tag}dd]overlay=0:0:format=auto,setpts=PTS+{_n(stop / fps)}/TB,"
            f"{turn}scale=w='max(2,round(iw*{grow}*{_n(k)}))':h='max(2,round(ih*{grow}*{_n(k)}))'"
            f":eval=frame:flags=bilinear[{tag}s]",
            f"[{head}][{tag}s]overlay=x='round({px}*{_n(k)}-w/2)':y='round({py}*{_n(k)}-h/2)'"
            f":eof_action=pass:format=auto[ov{number}d]",
        ]
        # the landed picture: one still, moved with its card
        count = frames - landed_at
        still = f"ld{number}"
        chains += [
            f"[{tag}R][{tag}D]overlay=0:0:format=auto,{landed_turn}"
            f"scale=w='max(2,round(iw*{_n(card.scale * k)}))'"
            f":h='max(2,round(ih*{_n(card.scale * k)}))':flags=bilinear,"
            f"loop=loop={count}:size=1:start=0,trim=end_frame={count},"
            f"setpts=N/({fps}*TB)+{_n(landed_at / fps)}/TB[{still}]",
            f"[ov{number}d][{still}]overlay=x='round({_n(pivot_x * k)}-w/2)'"
            f":y='round(({cy}+({_n(offset_y)}))*{_n(k)}-h/2)':eof_action=pass:format=auto"
            f"[ov{number}e]",
        ]
        return f"ov{number}e"


def wash_picture() -> Image.Image:
    """The brown the blurred picture is washed with: house brown at the top, going to earth brown
    at the bottom (RGB, the reference frame)."""
    ramp = np.linspace(0.0, WASH_EARTH_SHARE, REF_H, dtype=np.float32)[:, None, None]
    colour = np.array(BROWN, np.float32) * (1 - ramp) + np.array(EARTH, np.float32) * ramp
    return Image.fromarray(
        np.rint(np.broadcast_to(colour, (REF_H, REF_W, 3))).astype(np.uint8), "RGB"
    )


# ---------------------------------------------------------------------- the videos
class _RawVideo:
    """Frames piped into FFmpeg and kept as a lossless FFV1 video."""

    def __init__(
        self, ffmpeg: str, out: Path, size: tuple[int, int], fps: int, pix_in: str, pix_out: str
    ) -> None:
        out.parent.mkdir(parents=True, exist_ok=True)
        self.out = out
        self._log = out.with_suffix(".log")
        argv = [
            ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", pix_in, "-video_size", f"{size[0]}x{size[1]}",
            "-framerate", str(fps), "-i", "pipe:0",
            "-c:v", "ffv1", "-pix_fmt", pix_out, str(out),
        ]  # fmt: skip
        self._errors = self._log.open("wb")
        self._process = subprocess.Popen(  # noqa: S603
            argv, stdin=subprocess.PIPE, stderr=self._errors
        )

    def write(self, data: bytes) -> None:
        assert self._process.stdin is not None
        self._process.stdin.write(data)

    def close(self, timeout: float) -> None:
        assert self._process.stdin is not None
        try:
            self._process.stdin.close()
            code = self._process.wait(timeout=timeout)
        finally:
            if self._process.poll() is None:
                self._process.kill()
            self._errors.close()
        if code != 0:
            raise ValueError(
                f"the menu video was not written: {self._log.read_text(errors='replace')[-300:]}"
            )


# ---------------------------------------------------------------------- the plan
@dataclass(frozen=True)
class MenuClip:
    """What the planner knows of one clip that wears a card."""

    index: int
    scene_id: str
    name: str | None  # the dish name the timeline verified for the clip
    start_ms: int  # the clip's place on the timeline
    length_ms: int
    at_ms: int | None  # the stop, from the clip's start
    request: SegRequest | None  # how to read the clip's frames; None: it cannot be read
    skip: str | None = None  # why this clip cannot wear a card (motion, 3D...)


@dataclass
class MenuPlan:
    first_frame: int  # the window: the first stop ...
    last_frame: int  # ... to the end of the last card's clip (exclusive)
    fps: int
    stops: tuple[int, ...]  # the stops, counted from first_frame
    scene: MenuScene
    clips: tuple[int, ...]
    layout: MenuLayout
    fits: tuple[str, ...]  # per card: "ellipse", "quad" or "none"
    kind: str = KIND
    retimes: bool = False
    notes: list[str] = field(default_factory=list)
    prepared: tuple[tuple[str, bytes], ...] | None = field(default=None, repr=False, compare=False)

    @property
    def frames(self) -> int:
        return self.last_frame - self.first_frame

    def files(self) -> tuple[tuple[str, bytes], ...]:
        """The still pictures (staged beside the render): made ONCE (plan_menu makes them while it
        can still fall back on the plain video; the builder only reads them)."""
        if self.prepared is None:
            named = [(name, png_bytes(image)) for name, image in self.scene.pictures()]
            named.append((WASH_FILE, png_bytes(wash_picture())))
            self.prepared = tuple(named)
        return self.prepared

    def inputs(self) -> tuple[tuple[str, ...], ...]:
        return tuple((*IMAGE_INPUT_ARGS, "-i", name) for name in (*self.scene.names(), WASH_FILE))

    def chains(
        self, *, video: str, first_input: int, out: str, fps: int, size: tuple[int, int],
        total_frames: int,
    ) -> list[str]:  # fmt: skip
        """The filter chains that take the joined picture `video` and give it back as `out` with
        the menu on it: the part before the window and the part after it pass through."""
        width, height = size
        k = width / REF_W
        wash_in = first_input + len(self.scene.names())
        f0, f1, count = self.first_frame, self.last_frame, self.frames
        stops = self.stops
        pieces = 2 * len(stops) + 1
        post = f1 < total_frames
        chains = [
            f"[{video}]split={3 if post else 2}[mnp][mnw]{'[mnq]' if post else ''}",
            f"[mnp]trim=end_frame={f0},setpts=PTS-STARTPTS[mnP]",
            f"[mnw]trim=start_frame={f0}:end_frame={f1},setpts=PTS-STARTPTS,"
            f"split={pieces}" + "".join(f"[mz{n}]" for n in range(pieces)),
        ]
        order: list[str] = []
        cursor = 0
        for n, stop in enumerate(stops):  # a stretch of live picture, then the held frame
            chains.append(
                f"[mz{2 * n}]trim=start_frame={cursor}:end_frame={stop},setpts=PTS-STARTPTS[mr{n}]"
            )
            chains.append(
                f"[mz{2 * n + 1}]trim=start_frame={stop}:end_frame={stop + 1},setpts=PTS-STARTPTS,"
                f"loop=loop={HOLD_FRAMES}:size=1:start=0,trim=end_frame={HOLD_FRAMES},"
                f"setpts=N/({fps}*TB)[mh{n}]"
            )
            order += [f"[mr{n}]", f"[mh{n}]"]
            cursor = stop + HOLD_FRAMES
        chains.append(f"[mz{pieces - 1}]trim=start_frame={cursor},setpts=PTS-STARTPTS[mrlast]")
        order.append("[mrlast]")
        sigma = _num(BLUR_SIGMA * k / 4)
        glass_sigma = _num(GLASS_BLUR_SIGMA * k / 4)
        chains += [
            f"{''.join(order)}concat=n={pieces}:v=1:a=0,fps={fps},setsar=1,format=yuv420p,"
            "split=2[mnA][mnB]",
            f"[mnB]scale=iw/4:ih/4:flags=area,gblur=sigma={sigma},"
            f"scale={width}:{height}:flags=bicubic,format=rgba[mnb0]",
            self.scene.ramp_chain("mnr0", fps, count),
            f"[mnr0]scale={width}:{height}:flags=neighbor,split=2[mnr1][mnr2]",
            f"[mnr2]lut=y=val*{_num(WASH_ALPHA)}[mnr3]",
            "[mnb0][mnr1]alphamerge[mnb1]",
            "[mnA][mnb1]overlay=format=auto[mnc]",
            f"[{wash_in}:v:0]format=rgb24,scale={width}:{height}:flags=bilinear,"
            f"loop=loop={count}:size=1:start=0,trim=end_frame={count},setpts=N/({fps}*TB)[mnw0]",
            "[mnw0][mnr3]alphamerge[mnw1]",
            "[mnc][mnw1]overlay=format=auto[mnd]",
            "[mnd]split=2[mnd1][mnd2]",
            f"[mnd2]scale=iw/4:ih/4:flags=area,gblur=sigma={glass_sigma},"
            f"eq=saturation={_num(GLASS_SATURATION)},scale={width}:{height}:flags=bicubic,"
            "format=rgba[mng0]",
            *self.scene.glass_chains("mngm", first_input, fps, size, count),
            f"[mngm]scale={width}:{height}:flags=bilinear,format=gray[mng2]",
            "[mng0][mng2]alphamerge[mng1]",
            "[mnd1][mng1]overlay=format=auto[mne]",
            *self.scene.sprite_chains("mne", "mnW", first_input, fps, size, count),
        ]
        if post:
            chains.append(f"[mnq]trim=start_frame={f1},setpts=PTS-STARTPTS[mnQ]")
            chains.append(
                f"[mnP][mnW][mnQ]concat=n=3:v=1:a=0,fps={fps},format=yuv420p,setsar=1[{out}]"
            )
        else:
            chains.append(f"[mnP][mnW]concat=n=2:v=1:a=0,fps={fps},format=yuv420p,setsar=1[{out}]")
        return chains


def _num(value: float) -> str:
    return f"{value:.6g}"


# ---------------------------------------------------------------------- planning
def _fit_note(kind: str) -> str | None:
    if kind == "none":
        return "k3_plate_fit_failed: không khớp được đĩa (elip hay tứ giác), chỉ món và viền trắng"
    return None


def _sidecar(path: Path) -> Path:
    return path.with_suffix(".json")


@dataclass
class _Stop:
    """One dish at its stop: the picture, and the finished mask when the cache had it. The `raw_*`
    numbers are what the cut-out was BEFORE a plate cut flat by the picture was trimmed whole:
    that is what frames are ranked by (a trimmed plate is whole in the video, but it was cut at the
    source)."""

    clip: MenuClip
    image: Image.Image
    rgb: np.ndarray
    source_ms: int
    alpha: np.ndarray | None = None  # the finished cut-out (trimmed whole when it could be)
    kind: str = "none"
    tilt: float | None = None  # how far the fitted quadrilateral plate is turned (degrees)
    dish_share: float = 0.0  # the share of the picture the MODEL's mask of the dish took
    raw_margin: float = 0.0  # clip_margin of the cut-out before the trim
    raw_contact: int = 0  # border_contact of the cut-out before the trim
    raw_share: float = 0.0  # the share of the picture it took before the trim
    trimmed: bool = False  # a cut plate was trimmed whole


_SIDECAR_KEYS = ("plate", "tilt", "dish_share", "raw_margin", "raw_contact", "raw_share", "trimmed")


def _load_sidecar(path: Path) -> dict[str, object] | None:
    """What a stop kept beside its mask, or None when it is missing or lacks anything (the mask
    without its numbers is no cache hit: it is made again)."""
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(saved, dict) or any(key not in saved for key in _SIDECAR_KEYS):
        return None
    return saved


def _stop_from(runtime: SegRuntime, clip: MenuClip, frame_no: int, image: Image.Image) -> _Stop:
    """The stop of `frame_no` with its finished mask read back from the cache when it is there."""
    req = clip.request
    assert req is not None
    size = (REF_W, REF_H)
    stop = _Stop(clip, image, np.asarray(image), req.source_ms(frame_no))
    cache = runtime.cache
    cached = cache.get(req.scene_id, stop.source_ms, size, stop_variant(req), req.source_key)
    if cached is not None:
        saved = _load_sidecar(
            _sidecar(
                cache.path(req.scene_id, stop.source_ms, size, stop_variant(req), req.source_key)
            )
        )
        if saved is not None:
            try:
                stop.kind = str(saved["plate"])
                stop.tilt = None if saved["tilt"] is None else float(saved["tilt"])  # type: ignore[arg-type]
                stop.dish_share = float(saved["dish_share"])  # type: ignore[arg-type]
                stop.raw_margin = float(saved["raw_margin"])  # type: ignore[arg-type]
                stop.raw_contact = int(saved["raw_contact"])  # type: ignore[call-overload]
                stop.raw_share = float(saved["raw_share"])  # type: ignore[arg-type]
                stop.trimmed = bool(saved["trimmed"])
            except (TypeError, ValueError):
                return stop
            runtime.clock.masks_cached += 1
            stop.alpha = cached
    return stop


def _read_clip_stops(runtime: SegRuntime, clip: MenuClip, frames: Sequence[int]) -> list[_Stop]:
    """The stops at `frames` of ONE clip, its pictures read in one pass of FFmpeg (a 4K source is
    opened once, not once for each frame)."""
    req = clip.request
    assert req is not None
    pictures = runtime.read_frames(req, list(frames), (REF_W, REF_H))
    return [_stop_from(runtime, clip, frame, pictures[frame].convert("RGB")) for frame in frames]


def _is_cached(runtime: SegRuntime, clip: MenuClip, frame_no: int) -> bool:
    req = clip.request
    assert req is not None
    path = runtime.cache.path(
        req.scene_id, req.source_ms(frame_no), (REF_W, REF_H), stop_variant(req), req.source_key
    )
    return path.exists() and _load_sidecar(_sidecar(path)) is not None


def _finish_stops(runtime: SegRuntime, stops: Sequence[_Stop]) -> None:
    """The masks the cache did not have: ONE call of the runtime's model path for all the dishes
    (the segmenter's own child process loads the model once), then each plate is fitted and the
    finished mask kept, with what it was before a cut plate was trimmed whole."""
    missing = [stop for stop in stops if stop.alpha is None]
    if not missing:
        return
    foods = runtime._model_masks([stop.image for stop in missing], largest_only=True)  # noqa: SLF001
    size = (REF_W, REF_H)
    for stop, food in zip(missing, foods, strict=True):
        req = stop.clip.request
        assert req is not None
        stop.dish_share = float((food > plate.SOLID).mean())
        if stop.dish_share > MAX_OBJECT_SHARE:  # too big: no plate is looked for (object_problem)
            alpha, found = plate.finish_mask(food), None
        else:
            alpha, found = plate.menu_mask(stop.rgb, food)
        stop.raw_margin = clip_margin(alpha)
        stop.raw_contact = border_contact(alpha)
        stop.raw_share = float((alpha > plate.SOLID).mean())
        # a plate cut flat by the picture's edge becomes a whole one: a round plate a whole
        # ellipse, a square plate a whole four-cornered one (a little smaller)
        target = CLIP_MARGIN_SHARE * 1.25
        trimmed = (
            None
            if stop.dish_share > MAX_OBJECT_SHARE
            else plate.trim_clipped_quad(alpha, found.outline, target)
            if found is not None and found.kind == "quad"
            else plate.trim_clipped_round(alpha, target)
        )
        stop.trimmed = trimmed is not None
        if trimmed is not None:
            alpha = trimmed
        stop.alpha, stop.kind = alpha, "none" if found is None else found.kind
        stop.tilt = found.tilt if found is not None and found.kind == "quad" else None
        runtime.cache.put(
            req.scene_id, stop.source_ms, size, alpha, stop_variant(req), req.source_key
        )
        sidecar = _sidecar(
            runtime.cache.path(
                req.scene_id, stop.source_ms, size, stop_variant(req), req.source_key
            )
        )
        try:
            sidecar.write_text(
                json.dumps(
                    {
                        "plate": stop.kind,
                        "score": None if found is None else round(found.score, 3),
                        "tilt": stop.tilt,
                        "dish_share": round(stop.dish_share, 4),
                        "raw_margin": stop.raw_margin,
                        "raw_contact": stop.raw_contact,
                        "raw_share": round(stop.raw_share, 4),
                        "trimmed": stop.trimmed,
                    }
                ),
                encoding="utf-8",
            )
        except OSError:
            pass


def stop_problem(stop: _Stop) -> str | None:
    """Why a frame is no dish at all (nothing, too small, too big), by what the cut-out was before
    the trim: such a frame is never ranked."""
    return _size_problem(stop.raw_share, stop.dish_share)


def stop_rank(stop: _Stop, offset: int) -> tuple[int, int, float, int, int, float]:
    """The order of the frames of one dish (the bigger the better): a frame that is a dish at all;
    then one whole in the picture (CLIP_MARGIN_SHARE, before any trim: a trimmed plate was cut at
    the source); then, among the cut ones, the REAL cut: the bigger margin, then the shorter flat
    cut at the edge; only then that the plate was fitted, and the frame nearest the asked stop
    (`offset` ms away)."""
    if stop_problem(stop) is not None:
        return 0, 0, 0.0, 0, 0, -abs(offset)
    found = int(stop.kind != "none")
    if stop.raw_margin >= CLIP_MARGIN_SHARE:
        return 1, 1, 0.0, 0, found, -abs(offset)
    return 1, 0, stop.raw_margin, -stop.raw_contact, found, -abs(offset)


def _loses_plate(best: _Stop, other: _Stop) -> bool:
    """Taking `other` in place of `best` would trade a plate for a smaller cut: `best` has its
    plate fitted, `other` has none and is not whole. The look the user approved has the plate (a
    dish with no plate is k3_plate_fit_failed), and a move is there to repair a cut, so such a frame
    is not taken (a WHOLE frame is: it needs no plate to be right)."""
    return (
        best.kind != "none"
        and other.kind == "none"
        and not (stop_problem(other) is None and other.raw_margin >= CLIP_MARGIN_SHARE)
    )


def _whole_stops(
    runtime: SegRuntime,
    settings: Settings,
    chosen: Sequence[MenuClip],
    stops_ms: list[int],
    read: list[_Stop],
    fps: int,
    warnings: list[str],
) -> None:
    """A dish whose plate is cut by the picture's edge (clip_margin under CLIP_MARGIN_SHARE) is
    stopped on a nearby frame where it is whole: of the ALT_STOP_OFFSETS_MS that the clip's time
    line allows (the last clip may keep ALT_MIN_TAIL_MS after the stop), the MAX_ALT_STOPS nearest
    go through the model, ALL in one call. The best frame wins by: whole in the picture, then its
    plate was found (a frame where the fit fails is no better than one where it works), then the
    nearest to the asked stop (when every frame is cut: the bigger margin, then the shorter flat
    cut). Moved: k3_stop_moved. Still cut: k3_plate_clipped (the least cut frame stays; a plate
    bigger than the picture is cut on every frame). `stops_ms` and `read` are changed in place."""
    wanted: list[tuple[int, int, int]] = []  # (card, stop ms, frame)
    for number, stop in enumerate(read):
        assert stop.alpha is not None
        if stop_problem(stop) is None and stop.raw_margin >= CLIP_MARGIN_SHARE:
            continue
        last = number == len(chosen) - 1
        req = chosen[number].request
        assert req is not None
        valid = [
            stops_ms[number] + offset
            for offset in ALT_STOP_OFFSETS_MS
            if isinstance(
                menu_timing(
                    chosen[number].length_ms, stops_ms[number] + offset, last=last,
                    min_tail_ms=ALT_MIN_TAIL_MS, head_ms=req.head_ms, read_ms=req.read_ms,
                ),
                int,
            )
            and (  # the first stop moving earlier must not stretch the menu past MAX_SPAN_MS
                number > 0
                or chosen[-1].start_ms + chosen[-1].length_ms
                - (chosen[0].start_ms + stops_ms[0] + offset)
                <= MAX_SPAN_MS
            )
        ]  # fmt: skip
        valid.sort(key=lambda at: abs(at - stops_ms[number]))
        wanted += [(number, at, round(at * fps / 1000)) for at in valid[:MAX_ALT_STOPS]]
    others: list[_Stop] = []
    if wanted:
        # the budget again, with the masks these frames would add (what the cache has costs nothing)
        extra = sum(1 for n, _, frame in wanted if not _is_cached(runtime, chosen[n], frame))
        span_s = (
            chosen[-1].start_ms + chosen[-1].length_ms - chosen[0].start_ms - stops_ms[0]
        ) / 1000
        slow = too_slow(settings, KIND, masks=len(chosen) + extra, clip_s=span_s)
        if slow is not None:
            warnings.append(
                f"k3_stop_search_skipped: không thử khung khác ({extra} mặt nạ nữa): {slow}"
            )
            wanted = []
    if wanted:
        by_clip: dict[int, list[int]] = {}
        for number, _, frame in wanted:
            by_clip.setdefault(number, [])
            if frame not in by_clip[number]:
                by_clip[number].append(frame)
        with ThreadPoolExecutor(max_workers=len(by_clip)) as pool:
            read_for = dict(
                zip(
                    by_clip,
                    pool.map(
                        lambda item: _read_clip_stops(runtime, chosen[item[0]], item[1]),
                        by_clip.items(),
                    ),
                    strict=True,
                )
            )
        found = {
            (number, frame): stop
            for number, frames in by_clip.items()
            for frame, stop in zip(frames, read_for[number], strict=True)
        }
        others = [found[(number, frame)] for number, _, frame in wanted]
        _finish_stops(runtime, list({id(s): s for s in others}.values()))  # one call of the model

    options: dict[int, list[tuple[int, _Stop]]] = {}
    for (number, at, _), stop in zip(wanted, others, strict=True):
        options.setdefault(number, []).append((at, stop))
    for number, stop in enumerate(read):
        if (
            number not in options
            and stop_problem(stop) is None
            and stop.raw_margin >= CLIP_MARGIN_SHARE
        ):
            continue
        best_at, best = stops_ms[number], stop
        for at, other in options.get(number, []):
            if _loses_plate(best, other):
                continue
            if stop_rank(other, at - stops_ms[number]) > stop_rank(
                best, best_at - stops_ms[number]
            ):
                best_at, best = at, other
        assert best.alpha is not None
        margin = best.raw_margin
        index = chosen[number].index
        if best_at != stops_ms[number]:
            warnings.append(
                f"k3_stop_moved: clip {index}: dừng ở {best_at} ms thay vì {stops_ms[number]} ms "
                "để đĩa ít bị khung ảnh cắt hơn"
            )
        if margin < CLIP_MARGIN_SHARE:
            warnings.append(
                f"k3_plate_clipped: clip {index}: không khung nào gần đó có đĩa trọn trong ảnh, "
                f"lấy khung bị xén ít nhất (lề {margin:.1%})"
                + (", đĩa được thu lại cho trọn" if best.trimmed else "")
            )
        stops_ms[number], read[number] = best_at, best


def plan_menu(
    clips: Sequence[MenuClip],
    runtime: SegRuntime | None,
    *,
    settings: Settings,
    fps: int,
) -> tuple[MenuPlan | None, list[str]]:
    """(the plan, the warnings). No plan (and a "seg_skipped: menu ..." warning that says why, the
    code first) when the look is off or its extra is missing (seg_*), a clip has no verified dish
    name (k3_no_dish_name), cannot wear it, is too short, or the dishes cannot be cut out; the
    video is then drawn as it always was. Clips past MAX_CARDS get a k3_too_many warning."""
    if not clips:
        return None, []
    warnings: list[str] = []
    chosen = sorted(clips, key=lambda c: c.start_ms)[:MAX_CARDS]
    for extra in sorted(clips, key=lambda c: c.start_ms)[MAX_CARDS:]:
        warnings.append(
            f"k3_too_many: clip {extra.index}: tối đa {MAX_CARDS} món trên thực đơn, clip này bỏ"
        )

    def refuse(why: str) -> tuple[None, list[str]]:
        label = ",".join(str(c.index) for c in chosen)
        message = f"seg_skipped: menu (clip {label}) is drawn as before: {why}"
        logger.warning(message)
        return None, [*warnings, message]

    why = unavailable(settings)
    if why is not None:
        return refuse(why)
    if runtime is None:
        return refuse("no_runtime: không có bộ tách nền cho lần dựng này")
    stops_ms: list[int] = []
    for number, clip in enumerate(chosen):
        problem = clip.skip
        if problem is None and (clip.name is None or not clip.name.strip()):
            problem = (
                f"k3_no_dish_name: clip {clip.index} chưa có tên món đã xác nhận "
                "(món chưa xác nhận chỉ dùng tên chung, nên không đặt chữ)"
            )
        if problem is None and clip.request is None:
            problem = f"no_runtime: clip {clip.index} không đọc được khung"
        if problem is not None:
            return refuse(problem)
        assert clip.request is not None  # said above: no request is a refusal
        timed = menu_timing(
            clip.length_ms,
            clip.at_ms,
            last=number == len(chosen) - 1,
            head_ms=clip.request.head_ms,
            read_ms=clip.request.read_ms,
        )
        if isinstance(timed, str):
            return refuse(f"clip {clip.index}: {timed}")
        stops_ms.append(timed)
    first_ms = chosen[0].start_ms + stops_ms[0]
    last_ms = chosen[-1].start_ms + chosen[-1].length_ms
    if last_ms - first_ms > MAX_SPAN_MS:
        return refuse(
            f"k3_span_too_long: từ chỗ dừng đầu tới hết clip cuối {last_ms - first_ms} ms"
        )
    slow = too_slow(settings, KIND, masks=len(chosen), clip_s=(last_ms - first_ms) / 1000)
    if slow is not None:
        return refuse(slow)
    started = time.perf_counter()
    arts: list[tuple[MenuClip, np.ndarray, np.ndarray, str]] = []
    tilts: list[float | None] = []
    try:
        # each stop is one FFmpeg run over a 4K source: they run side by side
        with ThreadPoolExecutor(max_workers=len(chosen)) as pool:
            read = list(
                pool.map(
                    lambda pair: _read_clip_stops(runtime, pair[0], [round(pair[1] * fps / 1000)])[
                        0
                    ],
                    zip(chosen, stops_ms, strict=True),
                )
            )
        _finish_stops(runtime, read)
        _whole_stops(runtime, settings, chosen, stops_ms, read, fps, warnings)
        first_ms = chosen[0].start_ms + stops_ms[0]
        if (
            last_ms - first_ms > MAX_SPAN_MS
        ):  # a moved first stop must not stretch it past the limit
            return refuse(
                f"k3_span_too_long: từ chỗ dừng đầu tới hết clip cuối {last_ms - first_ms} ms"
            )
        for stop in read:
            assert stop.alpha is not None
            problem = object_problem(stop.alpha, stop.dish_share)
            if problem is not None:
                return refuse(f"clip {stop.clip.index}: {problem}")
            arts.append((stop.clip, stop.rgb, stop.alpha, stop.kind))
            tilts.append(stop.tilt)
    except Exception as exc:  # the model, its child process, FFmpeg: the video is drawn as before
        logger.warning("menu: %s", exc)
        return refuse(f"seg_failed: {type(exc).__name__}: {str(exc)[:160]}")
    try:  # the pictures are made here, where a failure still leaves the video as it was
        cutouts = [
            Cutout(rgb, alpha, tilt) for (_, rgb, alpha, _), tilt in zip(arts, tilts, strict=True)
        ]
        layout = plan_layout([cut.aspect for cut in cutouts])
        if layout is None:
            return refuse("k3_layout_no_fit: 3 hộp bao và khe không lọt vùng cột")
        room = text_width(layout.image_px)
        words = label_lines([c.name or "" for c, *_ in arts], room)
        if isinstance(words, str):
            return refuse(words)
        size, lines = words
        cards: list[CardArt] = []
        for number, ((clip, _, _, kind), cut, name_lines) in enumerate(
            zip(arts, cutouts, lines, strict=True)
        ):
            text, height = text_layer(name_lines, size, room)
            phase = PHASE_TOP + number * (SLAB_H + PHASE_GAP_PX) + SLAB_H / 2.0
            cards.append(
                CardArt(
                    clip.index, clip.name or "", name_lines, SIDES[number % len(SIDES)], cut,
                    cut.scale_for(layout.image_px), text, height, layout.centres[number], phase,
                )
            )  # fmt: skip
            note = _fit_note(kind)
            if note is not None:
                warnings.append(
                    f"{note.split(':', 1)[0]}: clip {clip.index}: {note.split(':', 1)[1].strip()}"
                )
        f0 = round(first_ms * fps / 1000)
        f1 = round(last_ms * fps / 1000)
        stops = tuple(
            round((c.start_ms + at) * fps / 1000) - f0
            for c, at in zip(chosen, stops_ms, strict=True)
        )
        if any(b - a <= HOLD_FRAMES for a, b in zip(stops, stops[1:], strict=False)):
            return refuse("k3_stops_too_close: hai chỗ dừng cách nhau quá ngắn")
        plan = MenuPlan(
            f0, f1, fps, stops, MenuScene(cards, layout, stops),
            tuple(c.index for c in chosen), layout, tuple(kind for *_, kind in arts),
        )  # fmt: skip
        plan.files()  # made once; the filter graph builder only reads them
    except Exception as exc:  # out of memory, a font that will not load, a picture that is too big
        logger.warning("menu: %s", exc)
        return refuse(f"seg_failed: {type(exc).__name__}: {str(exc)[:160]}")
    # the clock of this render: the planner reads it back (SegRuntime.report -> record_timing)
    runtime.note(chosen[0].index, KIND, last_ms - first_ms, time.perf_counter() - started)
    return plan, warnings


__all__ = ["MenuClip", "MenuPlan", "plan_menu", "plan_layout", "menu_timing"]
