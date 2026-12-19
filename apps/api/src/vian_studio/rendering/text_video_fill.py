"""Style 3 of the new text looks: the scene shows through the letters, then the letters open until
the scene fills the frame (a video inside the text, built with FFmpeg alphamerge).

A clip with VideoClip.video_in_text set is drawn by this module and nothing else changes: a clip
without it keeps its filter graph byte for byte (tests/unit/rendering/test_text_video_fill.py).

How it is built (the approved demo script did it frame by frame in Python; here it is
FFmpeg alone, so the studio's own filter graph can carry it):
- build_mask: the word in Be Vietnam Pro Bold, white on black, as ONE picture twice the frame size.
  The letters are stretched upward 1.3x (a tall editorial look) but a dot below a vowel (Ị, Ạ,
  Ọ ...) is taken off first and drawn again as a round dot, so that it never turns into an oval
  that reads as "!" (the demo's "VỊ" read as "V!" before this). It also finds the PIVOT, the
  middle of the fattest stroke near the centre of the frame, that the opening zooms into.
- the picture is looped, then two zoompan in a row (one zoompan stops at 10x, the opening needs up
  to ~40x) hold the word for HOLD_S with a slow breath (1.00 -> 1.07), then open it for OPEN_S:
  exponential zoom into the pivot while the window centre moves from the middle of the frame to the
  pivot. For the last FADE_S of the opening a white layer fades in under a lighten blend, so no
  corner is left black whatever the word looks like.
- alphamerge puts that mask on the clip as its alpha, and the clip is laid over a background
  picture (house brown for food, a cool neutral for general). After the opening the mask is plain
  white: the clip is the whole picture, as it always was.

video_in_text_feasible says whether a scene may carry it (one continuous shot of at least 5 s, a
short word, a bright picture, something moving). The planner (B5) calls it; the renderer only
needs a clip long enough to open (MIN_RENDER_MS) and otherwise draws the clip as before with a
video_in_text_skipped warning.
"""

import functools
import io
import math
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vian_studio.rendering.font_packs import font_file

STYLE_ID = "video_in_text"
FONT_FILE = "BeVietnamPro-Bold.ttf"  # general: Bold + SemiBold only (decision 1)
DOT_BELOW = "\N{COMBINING DOT BELOW}"  # the dot of the heavy tone (nặng)

# the reference frame everything below is measured in (the studio's 9:16 frame)
REF_W, REF_H = 1080, 1920
MASK_SCALE = 2  # the mask picture is this many times the frame (zoompan crops it by whole pixels)

# --- the word
MAX_WORDS = 2
MAX_CHARS = 10  # with the space
FIT_WIDTH = (
    0.82  # the word is this share of the frame wide at the start (1.07x at the end of the hold)
)
STRETCH_Y = 1.3  # letters are taller than they are wide (the dots below are not stretched)
MAX_BLOCK_H = 0.30  # the block (letters, marks, dot) is at most this share of the frame high
STROKE_PX = 2  # a thin outline that keeps the letter edges from thinning when scaled
DOT_RADIUS_EM = 0.09  # the round dot below a vowel: its radius ...
DOT_GAP_EM = 0.062  # ... and its gap under the letters, in font sizes
DEFAULT_CENTER_Y = 0.55
# the safe zone of the new looks (decision 3): x in [60, 1020], y in [200, 1500] of 1080x1920
SAFE_X = (60, 1020)
SAFE_Y = (200, 1500)

# --- the time line of the clip (seconds from its start)
HOLD_S = 1.65
OPEN_S = 0.90
FADE_S = 0.28  # white fades in under the mask for the last part of the opening
ENTER_S = 0.22  # the mask fades in: the scene comes up inside the letters
BREATH = 0.07  # the word grows by this much over the hold
MAX_STAGE_ZOOM = 10.0  # one zoompan cannot go further
MAX_TOTAL_ZOOM = MAX_STAGE_ZOOM**2
MIN_TOTAL_ZOOM = 4.0  # whatever the pivot, the opening zooms at least this far
BLEND_RUSH = 2.2  # the window centre has reached the pivot at 1/BLEND_RUSH of the opening
MIN_RENDER_MS = (
    3000  # the clip must hold the word and open it (HOLD_S + OPEN_S = 2.55 s) and a bit more
)

# --- the pivot
CORRIDORS = (45, 90, 180, 360, REF_W)  # half-widths (px) searched around the frame's middle line
MIN_SOLID_RADIUS = 10  # a stroke fatter than this is a pivot worth zooming into
CENTER_BIAS = 0.08  # among equally fat strokes the one nearer the middle line wins

# --- may a scene carry it (the cut profile, cut_profile.py)
MIN_SHOT_MS = 5000
MIN_EDGE_LUMA = 70.0  # mean luma (0..255) of the first and of the last frames, each at least ...
MIN_MEAN_LUMA = 90.0  # ... this, and the two together this
MIN_MOVING_MS = 1000  # action or a pan inside the shot, in total


@dataclass(frozen=True)
class FillPalette:
    centre: tuple[int, int, int]  # the background, radial gradient: middle ...
    edge: tuple[int, int, int]  # ... and corners


PALETTES: dict[str, FillPalette] = {
    # house dark brown, as in the approved demo (#3a221b -> #1a0e0b)
    "food": FillPalette((0x3A, 0x22, 0x1B), (0x1A, 0x0E, 0x0B)),
    # neutral: the design's cool ink (the design notes: #1C2230 line, #0D111A shadow)
    "general": FillPalette((0x1C, 0x22, 0x30), (0x0D, 0x11, 0x1A)),
}
DEFAULT_INDUSTRY = "food"


def palette_for(industry: str | None) -> FillPalette:
    return PALETTES.get(industry or DEFAULT_INDUSTRY, PALETTES[DEFAULT_INDUSTRY])


# ---------------------------------------------------------------------- the word


def normalise_text(text: str) -> str:
    """The word as it is drawn: spaces collapsed, upper case, composed (NFC)."""
    return unicodedata.normalize("NFC", " ".join(text.split())).upper()


def split_dots(text: str) -> tuple[str, tuple[int, ...]]:
    """(the word without the dots below, the places of the characters that had one). Ị gives I
    and a dot at its place; the other marks (hook, circumflex, horn ...) stay on the letter."""
    body: list[str] = []
    dots: list[int] = []
    for char in unicodedata.normalize("NFC", text):
        decomposed = unicodedata.normalize("NFD", char)
        if DOT_BELOW in decomposed:
            dots.append(len(body))
            char = unicodedata.normalize("NFC", decomposed.replace(DOT_BELOW, ""))
        body.append(char)
    return "".join(body), tuple(dots)


def text_problem(text: str | None) -> str | None:
    """Why the word cannot be a video in text, or None."""
    if text is None or not text.strip():
        return "no_text: không có chữ để lồng video"
    clean = normalise_text(text)
    if len(clean.split()) > MAX_WORDS:
        return f"text_too_long: chữ quá {MAX_WORDS} từ"
    if len(clean) > MAX_CHARS:
        return f"text_too_long: chữ quá {MAX_CHARS} ký tự"
    return None


@dataclass(frozen=True)
class FillMask:
    image: Image.Image  # "L", MASK_SCALE x the frame
    pivot: tuple[float, float]  # frame px (1x) the opening zooms into
    radius: float  # px (1x) of the biggest round hole of white round the pivot
    box: tuple[int, int, int, int]  # the block's ink, frame px (1x): left, top, right, bottom
    dots: tuple[tuple[float, float, float], ...] = ()  # the round dots below: x, y, radius (1x)


def _ink(body: str, size: int, stroke: int) -> tuple[Image.Image, ImageFont.FreeTypeFont, int]:
    """The word as white ink on black, cropped to the ink: (picture, font, ink's left offset
    from the origin). getbbox also counts the advance, so the crop is made on the drawing."""
    font = ImageFont.truetype(str(font_file(FONT_FILE)), size)
    left, top, right, bottom = (int(v) for v in font.getbbox(body, stroke_width=stroke))
    canvas = Image.new("L", (right - left + 8, bottom - top + 8), 0)
    ImageDraw.Draw(canvas).text(
        (4 - left, 4 - top), body, font=font, fill=255, stroke_width=stroke, stroke_fill=255
    )
    box = canvas.getbbox() or (0, 0, canvas.width, canvas.height)
    return canvas.crop(box), font, left + box[0] - 4


def _fit_font(body: str, dots: Sequence[int], max_w: float, max_h: float) -> int:
    """Largest font size (px at 1x) whose word is at most max_w wide and block max_h high."""
    width, height = _ink(body, 200, STROKE_PX)[0].size
    extra = (DOT_GAP_EM + 2 * DOT_RADIUS_EM) * 200 if dots else 0.0
    by_width = 200 * max_w / max(width, 1)
    by_height = 200 * max_h / max(height * STRETCH_Y + extra, 1)
    return max(8, int(min(by_width, by_height)))


def _erode(alive: np.ndarray, square: bool) -> np.ndarray:
    padded = np.pad(alive, 1, constant_values=False)
    core = padded[1:-1, 1:-1]
    result = core & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    if square:
        result &= padded[:-2, :-2] & padded[:-2, 2:] & padded[2:, :-2] & padded[2:, 2:]
    return np.asarray(result, dtype=np.bool_)


def _solid_point(solid: np.ndarray, centre_x: float) -> tuple[float, float, float]:
    """(x, y, radius) of the fattest stroke near the line x = centre_x: the last pixels left when
    the shape is eroded again and again (a cross and a square in turn: an octagonal hole). The
    line's neighbourhood widens (CORRIDORS) until a stroke of MIN_SOLID_RADIUS is found."""
    height, width = solid.shape
    columns = np.abs(np.arange(width) - centre_x)
    best = (centre_x, height / 2, 0.0)
    for half in CORRIDORS:
        window = columns <= half
        alive = solid.copy()
        last = np.zeros_like(solid)
        radius = 0
        while (alive[:, window]).any():
            last = alive & window[None, :]
            radius += 1
            alive = _erode(alive, square=radius % 2 == 0)
        if radius == 0:
            continue
        ys, xs = np.nonzero(last)
        score = radius * (1 - CENTER_BIAS * np.abs(xs - centre_x) / max(half, 1))
        pick = int(np.argmax(score))
        found = (float(xs[pick]), float(ys[pick]), float(radius))
        if found[2] > best[2]:
            best = found
        if radius >= MIN_SOLID_RADIUS:
            return found
    return best


@functools.lru_cache(maxsize=16)
def build_mask(text: str, center_y: float = DEFAULT_CENTER_Y) -> FillMask:
    """The word as a white-on-black mask picture of the reference frame, MASK_SCALE times as
    large, with its pivot. Raises ValueError for a word that text_problem refuses."""
    problem = text_problem(text)
    if problem is not None:
        raise ValueError(problem)
    body, dots = split_dots(normalise_text(text))
    size = _fit_font(body, dots, FIT_WIDTH * REF_W, MAX_BLOCK_H * REF_H)
    scale = MASK_SCALE
    letters, font, left = _ink(body, size * scale, STROKE_PX * scale)
    tall = letters.resize(
        (letters.width, round(letters.height * STRETCH_Y)), Image.Resampling.LANCZOS
    )
    dot_r = round(DOT_RADIUS_EM * size * scale)
    dot_gap = round(DOT_GAP_EM * size * scale)
    extra = dot_gap + 2 * dot_r if dots else 0
    block_h = tall.height + extra
    frame_w, frame_h = REF_W * scale, REF_H * scale
    x0 = (frame_w - tall.width) // 2
    y_min = SAFE_Y[0] * scale
    y_max = SAFE_Y[1] * scale - block_h
    y0 = int(min(max(center_y * frame_h - block_h / 2, y_min), max(y_min, y_max)))
    mask = Image.new("L", (frame_w, frame_h), 0)
    mask.paste(tall, (x0, y0))
    draw = ImageDraw.Draw(mask)
    placed: list[tuple[float, float, float]] = []
    for place in dots:
        glyph = font.getbbox(body[place])
        centre = x0 + font.getlength(body[:place]) + (glyph[0] + glyph[2]) / 2 - left
        cy = y0 + tall.height + dot_gap + dot_r
        draw.ellipse([centre - dot_r, cy - dot_r, centre + dot_r, cy + dot_r], fill=255)
        placed.append((centre / scale, cy / scale, dot_r / scale))
    one = np.asarray(mask.resize((REF_W, REF_H), Image.Resampling.BILINEAR)) > 128
    ys, xs = np.nonzero(one)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    crop = one[box[1] : box[3], box[0] : box[2]]  # search the block only, then put its offset back
    px, py, radius = _solid_point(crop, REF_W / 2 - box[0])
    return FillMask(mask, (px + box[0], py + box[1]), radius, box, tuple(placed))


def mask_png(mask: FillMask, size: tuple[int, int]) -> bytes:
    """The mask picture for a frame of size (the same 9:16; a smaller render too)."""
    width = size[0] * MASK_SCALE
    image = mask.image
    if image.width != width:
        height = round(image.height * width / image.width)
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    image.save(out, format="PNG", compress_level=3)
    return out.getvalue()


@functools.lru_cache(maxsize=8)
def background_png(size: tuple[int, int], industry: str | None = None) -> bytes:
    """The background behind the letters: a radial gradient, dithered against banding."""
    palette = palette_for(industry)
    width, height = size
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    ring = np.hypot((xx - width * 0.50) / (width * 0.65), (yy - height * 0.52) / (height * 0.52))
    t = np.clip(ring, 0.0, 1.0)[:, :, None] ** 1.15
    inner, outer = (np.array(c, np.float32) for c in (palette.centre, palette.edge))
    dither = np.random.default_rng(7).uniform(-0.45, 0.45, (height, width, 1)).astype(np.float32)
    pixels = np.clip(inner * (1 - t) + outer * t + dither, 0, 255).astype(np.uint8)
    out = io.BytesIO()
    Image.fromarray(pixels, "RGB").save(out, format="PNG", compress_level=3)
    return out.getvalue()


# ---------------------------------------------------------------------- the opening


def _ease_in_out(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return 4 * u**3 if u < 0.5 else 1 - (2 - 2 * u) ** 3 / 2


def _ease_out(u: float) -> float:
    return 1 - (1 - min(max(u, 0.0), 1.0)) ** 3


def total_zoom(mask: FillMask) -> float:
    """How far the word is zoomed when the opening ends: the fat stroke at the pivot covers the
    frame's corners (a tenth more, for the edges that are still soft), between MIN_TOTAL_ZOOM
    and MAX_TOTAL_ZOOM."""
    half_diagonal = (REF_W**2 + REF_H**2) ** 0.5 / 2
    wanted = 1.1 * half_diagonal / max(mask.radius, 1.0)
    return float(min(max(wanted, MIN_TOTAL_ZOOM), MAX_TOTAL_ZOOM))


@dataclass(frozen=True)
class FillPlan:
    """What one clip needs: its pictures, its pivot and its zoom."""

    clip: int
    mask_name: str
    mask_data: bytes
    bg_name: str
    bg_data: bytes
    pivot: tuple[float, float]
    zoom_end: float  # the zoom at the end of the opening
    length_ms: int
    size: tuple[int, int]  # the frame the clip is drawn at

    def zoom(self, t: float) -> float:
        """The zoom of the word at t seconds (what the two zoompans make together)."""
        if t < HOLD_S:
            return 1 + BREATH * _ease_out(t / HOLD_S)
        ratio = self.zoom_end / (1 + BREATH)
        return float((1 + BREATH) * ratio ** _ease_in_out((t - HOLD_S) / OPEN_S))

    def centre(self, t: float) -> tuple[float, float]:
        """The point of the reference frame at the middle of the window at t."""
        blend = _ease_out(min(1.0, max(0.0, (t - HOLD_S) / OPEN_S) * BLEND_RUSH))
        return (
            REF_W / 2 * (1 - blend) + self.pivot[0] * blend,
            REF_H / 2 * (1 - blend) + self.pivot[1] * blend,
        )


def plan_fill(
    clip: int,
    text: str,
    length_ms: int,
    size: tuple[int, int],
    *,
    industry: str | None = None,
    dish_center: tuple[float, float] | None = None,
) -> tuple[FillPlan | None, str | None]:
    """(the plan, None) or (None, why not). dish_center (the scene's dish as a share of the frame,
    Scene.regions) lets the word sit at the dish's height (kept between 0.40 and 0.65)."""
    problem = text_problem(text)
    if problem is None and length_ms < MIN_RENDER_MS:
        problem = f"clip_too_short: clip {length_ms} ms, cần ít nhất {MIN_RENDER_MS} ms"
    if problem is not None:
        return None, problem
    center_y = DEFAULT_CENTER_Y if dish_center is None else min(max(dish_center[1], 0.4), 0.65)
    mask = build_mask(normalise_text(text), round(center_y, 3))
    plan = FillPlan(
        clip=clip,
        mask_name=f"fill_mask_{clip:02d}.png",
        mask_data=mask_png(mask, size),
        bg_name=f"fill_bg_{clip:02d}.png",
        bg_data=background_png(size, industry),
        pivot=mask.pivot,
        zoom_end=total_zoom(mask),
        length_ms=length_ms,
        size=size,
    )
    return plan, None


def _n(value: float) -> str:
    return f"{value:.6g}"


def zoom_expression(plan: FillPlan, fps: int) -> str:
    """The word's zoom as a filter expression of the output frame number on, with no if():
    lt/gte are 0 or 1, so the two phases add up."""
    t = f"(on/{fps})"
    hold = f"(1+{_n(BREATH)}*(1-pow(1-clip({t}/{_n(HOLD_S)},0,1),3)))"
    u = f"clip(({t}-{_n(HOLD_S)})/{_n(OPEN_S)},0,1)"
    ease = f"(lt({u},0.5)*4*pow({u},3)+gte({u},0.5)*(1-pow(2-2*{u},3)/2))"
    ratio = plan.zoom_end / (1 + BREATH)
    opening = f"{_n(1 + BREATH)}*pow({_n(ratio)},{ease})"
    return f"(lt({t},{_n(HOLD_S)})*{hold}+gte({t},{_n(HOLD_S)})*{opening})"


def centre_expression(plan: FillPlan, fps: int, axis: int) -> str:
    """The window centre, axis 0 = x, 1 = y, in px of the reference frame."""
    t = f"(on/{fps})"
    rush = f"clip(clip(({t}-{_n(HOLD_S)})/{_n(OPEN_S)},0,1)*{_n(BLEND_RUSH)},0,1)"
    blend = f"(1-pow(1-{rush},3))"
    middle = (REF_W, REF_H)[axis] / 2
    return f"({_n(middle)}*(1-{blend})+{_n(plan.pivot[axis])}*{blend})"


def fill_chains(
    plan: FillPlan,
    *,
    video: str,
    mask_input: int,
    bg_input: int,
    out: str,
    fps: int,
) -> list[str]:
    """The chains that turn the stream [video] (the clip, cropped to the frame, length_ms long)
    into [out]: mask, opening, alphamerge, over the background."""
    width, height = plan.size
    seconds = _n(plan.length_ms / 1000)
    # a picture is one frame of 25 fps: repeat it by frame count (a trim by time keeps 25 a second)
    frames = math.ceil(plan.length_ms * fps / 1000) + 1
    k = width / REF_W  # frame px of this render per reference px
    in_w, in_h = width * MASK_SCALE, height * MASK_SCALE
    zoom = zoom_expression(plan, fps)
    # stage 1 zooms up to MAX_STAGE_ZOOM about the moving centre; stage 2 the rest, about the middle
    cx = f"{_n(k * MASK_SCALE)}*{centre_expression(plan, fps, 0)}"
    cy = f"{_n(k * MASK_SCALE)}*{centre_expression(plan, fps, 1)}"
    stage_1 = (
        f"zoompan=z='min({zoom},{_n(MAX_STAGE_ZOOM)})':x='{cx}-iw/zoom/2':y='{cy}-ih/zoom/2'"
        f":d=1:s={width}x{height}:fps={fps}"
    )
    stage_2 = (
        f"zoompan=z='max({zoom}/{_n(MAX_STAGE_ZOOM)},1)':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2'"
        f":d=1:s={width}x{height}:fps={fps}"
    )
    white_from = HOLD_S + OPEN_S - FADE_S
    tag = f"fill{plan.clip}"
    return [
        f"[{mask_input}:v:0]loop=loop={frames}:size=1:start=0,trim=end_frame={frames},"
        f"setpts=N/({fps}*TB),scale={in_w}:{in_h},format=yuv420p,{stage_1},{stage_2},"
        f"format=gray,fade=t=in:st=0:d={_n(ENTER_S)}[{tag}a]",
        f"color=c=white:s={width}x{height}:r={fps}:d={seconds},format=gray,"
        f"fade=t=in:st={_n(white_from)}:d={_n(FADE_S)}[{tag}w]",
        f"[{tag}a][{tag}w]blend=all_mode=lighten,format=gray[{tag}m]",
        f"[{video}]format=rgba[{tag}v]",
        f"[{tag}v][{tag}m]alphamerge[{tag}f]",
        f"[{bg_input}:v:0]loop=loop={frames}:size=1:start=0,trim=end_frame={frames},"
        f"setpts=N/({fps}*TB),fps={fps},scale={width}:{height},format=yuv420p[{tag}b]",
        f"[{tag}b][{tag}f]overlay=0:0:format=auto:shortest=1,format=yuv420p[{out}]",
    ]


def plan_clip_fills(
    clips: Sequence[Any],
    lengths: Sequence[int],
    size: tuple[int, int],
    *,
    industry: str | None,
    dish_focus: Mapping[str, tuple[float, float]],
    skip: Mapping[int, str],
) -> tuple[dict[int, FillPlan], list[str]]:
    """(the plans by clip index, the warnings) for the clips of a timeline that carry
    video_in_text. A clip the style cannot be drawn on (not a one-panel clip, a word too long, too
    short, or its index in skip: why) is drawn as it always was, with a video_in_text_skipped
    warning. A timeline without the field gives ({}, []) and nothing else happens."""
    plans: dict[int, FillPlan] = {}
    warnings: list[str] = []
    for index, (clip, length) in enumerate(zip(clips, lengths, strict=True)):
        text = getattr(clip, "video_in_text", None)
        if text is None:
            continue
        why: str | None = skip.get(index)
        if why is None and clip.layout != "single":
            why = "layout: chỉ dùng cho clip một khung"
        if why is None:
            plan, why = plan_fill(
                index,
                text,
                length,
                size,
                industry=industry,
                dish_center=dish_focus.get(clip.scene_id),
            )
            if plan is not None:
                plans[index] = plan
        if why is not None:
            warnings.append(f"video_in_text_skipped: clip {index} is drawn as before: {why}")
    return plans, warnings


# ---------------------------------------------------------------------- may a scene carry it


def video_in_text_feasible(
    text: str | None,
    cut_profile: Mapping[str, Any] | None,
    *,
    start_ms: int = 0,
    need_ms: int = MIN_SHOT_MS,
) -> tuple[bool, str]:
    """(True, "ok") or (False, "<code>: <why>"): can a scene carry the word as a video in text?

    Needs: a word of at most MAX_WORDS words and MAX_CHARS characters; the scene's cut profile (no
    profile: no); ONE continuous shot of need_ms from start_ms (ms from the scene's start:
    nothing cut inside it and the measured part of the scene reaches that far); a bright picture
    (the first and the last frames, the only brightness the profile keeps); and something moving
    in it (action or a pan for at least MIN_MOVING_MS: the profile measures the dish and the wide
    middle of the frame, the nearest it has to "inside the letters"). The thresholds are not
    calibrated on a blind check yet; they are the named constants above."""
    problem = text_problem(text)
    if problem is not None:
        return False, problem
    if not cut_profile:
        return False, "no_cut_profile: cảnh chưa có nhịp cảnh (cut_profile)"
    end = start_ms + need_ms
    if int(cut_profile.get("analysed_ms") or 0) < end:
        return False, f"shot_too_short: cảnh đo được chưa đủ {need_ms} ms liền từ {start_ms} ms"
    if any(start_ms < int(cut) < end for cut in cut_profile.get("inner_cuts_ms") or []):
        return False, "inner_cut: có cú cắt trong đoạn cần, không phải một cú máy liền"
    lumas = [cut_profile.get("luma_in"), cut_profile.get("luma_out")]
    if any(value is None for value in lumas):
        return False, "no_luma: cảnh chưa đo độ sáng"
    luma_in, luma_out = (float(value) for value in lumas if value is not None)
    if min(luma_in, luma_out) < MIN_EDGE_LUMA or (luma_in + luma_out) / 2 < MIN_MEAN_LUMA:
        return False, f"too_dark: cảnh tối ({luma_in:.0f} và {luma_out:.0f} trên 255)"
    moving = 0
    for first, last, kind in cut_profile.get("segments") or []:
        if kind in ("action", "camera"):
            moving += max(0, min(int(last), end) - max(int(first), start_ms))
    if moving < MIN_MOVING_MS:
        return False, f"no_motion: chỉ {moving} ms có chuyển động, cần {MIN_MOVING_MS} ms"
    return True, "ok"
