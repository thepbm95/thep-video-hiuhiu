"""The chu-moi looks drawn (B1): m1 mixed fonts, m2 word stack with a hand-drawn stroke, m7
text on an arc, m9 fly-in with motion blur (m6, m8 and m12 of B1b are in `text_looks_chu_moi_b`).
Same rules as `text_looks`: Pillow only,
deterministic, one transparent PNG of the resting text (`draw_chu_moi`) plus, for every one of
them, the pictures that move one by one (`chu_moi_pieces`, `look_motion_chu_moi` moves them).

What the demos (the design notes) fixed by hand is computed
here from the text, so the same drawing serves any clip:

- m1: the words in rows (at most three); the key words (the last word, as for look 2) in the second
  font, 1.2x the size and tilted 3.5 degrees in food; the others upper-case in the bold font;
- m2: one word per line, flush to the corner the planner chose (`opts.align`), the last one or two
  words as the "hand" line with a hand-drawn stroke under it;
- m7: one picture per letter on a circle, each turned to the tangent; the circle is the one that
  makes the text span ARC_SPAN_DEG degrees, so the arc depends on the text and the size only (the
  planner picks the size that fits a round object: `chu_moi_place`);
- m9: the bold words fly in from the left and the key word from the right, each as a sharp picture
  and four horizontally blurred ones (blur on the premultiplied picture: no dark rim), which the
  motion shows in turn by the speed.

Industry `food`: Baloo 2 ExtraBold and Dancing Script Bold, the cream and honey of the demos.
Industry `general`: Be Vietnam Pro Bold and SemiBold, the silver palette of the design, no hand font
and
no tilt. The look wears these fonts whatever the video's font pack is.
"""

import math
import unicodedata
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from vian_studio.rendering.chu_moi_opts import (
    ARC_SPAN_DEG,
    DEFAULT_INDUSTRY,
    INDUSTRY_FOOD,
    M1,
    M2,
    M6,
    M7,
    M8,
    M9,
    M9_BLUR_K,
    M12,
    ZONE_LEFT,
    ZONE_RIGHT,
    ChuMoiOpts,
)
from vian_studio.rendering.font_packs import FONT_PACKS, FontSpec
from vian_studio.rendering.text_looks import (
    RGB,
    Extrude,
    Ink,
    LookPng,
    LookRequest,
    Shadow,
    _encode,
    _rotate,
    adv_of,
    ink_span,
    render_run,
)
from vian_studio.rendering.text_looks_more import LookPiece
from vian_studio.rendering.text_scrim import scrim_picture

Meta = tuple[tuple[str, float], ...]

# the largest font size of each look when nothing caps it (a placement's scale multiplies it)
DEFAULT_SIZE: dict[str, int] = {M1: 128, M2: 92, M6: 200, M7: 110, M8: 100, M9: 170, M12: 100}
MIN_SIZE = 44
TEXT_MAX_W = ZONE_RIGHT - ZONE_LEFT - 100  # the widest line of a block (room for shadow and marks)
M1_MAX_ROWS = 3
M1_KEY_TILT = 3.5  # degrees, counter-clockwise, food only
M2_MAX_W = 430  # the stack is a narrow column in a corner
M2_KEY_SHARE = 0.84  # the hand line is this much of the word size (the demo: 77 of 92)
M2_STROKE_W = 4  # px of the hand-drawn stroke
M9_GAP = 0.2  # em between the two flying words
CHAR_TRACK = 0.045  # m7 letter spacing in em
SS = 3  # supersampling of a turned picture

# the demo palette (food), the design palette (general); EDGE is the outline colour
CREAM: RGB = (255, 254, 250)
MILK: RGB = (250, 242, 228)
GOLD: RGB = (255, 236, 160)
HONEY: RGB = (255, 198, 92)
FOOD_EDGE: RGB = (73, 39, 24)
FOOD_SHADOW: RGB = (43, 24, 19)
DARK_INK: RGB = (28, 34, 48)  # #1C2230
DARK_INK_LOW: RGB = (43, 52, 70)
SILVER: tuple[RGB, ...] = (
    (255, 255, 255),
    (242, 244, 248),
    (215, 223, 236),
)  # #FFFFFF #F2F4F8 #D7DFEC
ICE: tuple[RGB, ...] = ((255, 255, 255), (232, 237, 245))  # #FFFFFF #E8EDF5 (second line)
GENERAL_EDGE: RGB = (28, 34, 48)
GENERAL_SHADOW: RGB = (13, 17, 26)
WHITE: RGB = (255, 255, 255)
GENERAL_STROKE_RGB: RGB = (220, 230, 247)  # #DCE6F7


@dataclass(frozen=True)
class Style:
    main_font: FontSpec
    key_font: FontSpec
    main_grad: tuple[RGB, ...]
    key_grad: tuple[RGB, ...]
    edge: RGB
    outline: int
    extrude: Extrude | None
    shadow: Shadow
    key_scale: float  # the key font's size against the main one (food: the hand font is small)
    key_tilt: float
    stroke_rgb: RGB  # the hand-drawn stroke of m2


def style_for(industry: str, dark: bool = False) -> Style:
    house = FONT_PACKS["vi_an"]
    if industry == INDUSTRY_FOOD:
        main_font = house.headline  # Baloo 2 ExtraBold
        key_font = FontSpec("dancingscript", "DancingScript-VF.ttf", (("weight", 700),))
        base = Style(
            main_font, key_font, (CREAM, MILK), (GOLD, HONEY), FOOD_EDGE, 2,
            Extrude(2, 0, 1, FOOD_EDGE, FOOD_EDGE), Shadow(0, 6.5, 9, 0.72, FOOD_SHADOW),
            1.2, M1_KEY_TILT, HONEY,
        )  # fmt: skip
    else:
        main_font = FontSpec("bevietnampro", "BeVietnamPro-Bold.ttf")
        key_font = house.secondary  # Be Vietnam Pro SemiBold
        base = Style(
            main_font, key_font, SILVER, ICE, GENERAL_EDGE, 3, None,
            Shadow(0, 5, 12, 0.45, GENERAL_SHADOW), 1.0, 0.0, GENERAL_STROKE_RGB,
        )  # fmt: skip
    if not dark:
        return base
    # dark ink on a bright picture: a pale halo instead of the dark outline
    return Style(
        base.main_font, base.key_font, (DARK_INK, DARK_INK_LOW), (DARK_INK, DARK_INK_LOW),
        WHITE, 2, None, Shadow(0, 0, 8, 0.35, WHITE), base.key_scale, base.key_tilt, DARK_INK,
    )  # fmt: skip


def _ink(style: Style, key: bool) -> Ink:
    return Ink(
        style.key_font if key else style.main_font,
        grad=style.key_grad if key else style.main_grad,
        stroke=style.outline,
        stroke_col=style.edge,
        shadow=style.shadow,
        extrude=style.extrude,
    )


# ---- parts -------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Part:
    """A picture that moves on its own: its centre on the block's canvas, what it is and its order.
    `inside` pictures make the resting picture and its box; the others (the scrim, the blurred
    copies) only move with the text."""

    img: Image.Image
    cx: float
    cy: float
    kind: str
    order: int
    meta: Meta = ()
    inside: bool = True


@dataclass(frozen=True)
class Placed:
    part: Part
    x: int  # top-left on the union canvas (may be negative for a picture that sticks out)
    y: int


@dataclass(frozen=True)
class Drawing:
    width: int
    height: int
    image: Image.Image  # the resting picture
    placed: tuple[Placed, ...]
    arc_centre: tuple[float, float] | None = None  # m7: the circle's centre on the union canvas


def _opts(request: LookRequest) -> ChuMoiOpts:
    return request.opts or ChuMoiOpts()


def _words(request: LookRequest) -> list[str]:
    return " ".join(request.lines).split()


def _key_index(words: list[str], request: LookRequest) -> set[int]:
    """Which words are key words: the ones named in the request, else the last word."""
    if not words:
        return set()
    named = {w.casefold() for w in request.key_words}
    found = {i for i, w in enumerate(words) if w.strip(".,!?;:\"'()").casefold() in named}
    return found or {len(words) - 1}


def _canvas_of(parts: list[Part]) -> tuple[list[Placed], int, int, int, int]:
    inside = [p for p in parts if p.inside]
    boxes = [(round(p.cx - p.img.width / 2), round(p.cy - p.img.height / 2), p.img) for p in inside]
    x0 = min(x for x, _, _ in boxes)
    y0 = min(y for _, y, _ in boxes)
    x1 = max(x + img.width for x, _, img in boxes)
    y1 = max(y + img.height for _, y, img in boxes)
    placed = [
        Placed(p, round(p.cx - p.img.width / 2) - x0, round(p.cy - p.img.height / 2) - y0)
        for p in parts
    ]
    return placed, x1 - x0, y1 - y0, x0, y0


def _compose(parts: list[Part], arc: tuple[float, float] | None = None) -> Drawing:
    placed, width, height, x0, y0 = _canvas_of(parts)
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    for item in placed:
        if item.part.inside:
            canvas.alpha_composite(item.part.img, (item.x, item.y))
    centre = None if arc is None else (arc[0] - x0, arc[1] - y0)
    return Drawing(width, height, canvas, tuple(placed), centre)


def _with_scrim(parts: list[Part], opts: ChuMoiOpts) -> list[Part]:
    """The scrim (a soft patch 1.4x the text box) goes first, so it lies under the words."""
    if not opts.scrim:
        return parts
    _, width, height, x0, y0 = _canvas_of(parts)
    patch = scrim_picture(width, height, opts.industry, opts.scrim)
    cx, cy = x0 + width / 2, y0 + height / 2
    return [Part(patch, cx, cy, "scrim", -1, inside=False), *parts]


def _run_part(
    text: str, ink: Ink, size: float, x_left: float, baseline: float, kind: str, order: int,
    tilt: float = 0.0, meta: Meta = (),
) -> tuple[Part, float]:  # fmt: skip
    """The picture of a word whose origin sits at (x_left, baseline); and its advance."""
    run = render_run(text, ink, size)
    img = run.img
    cx = x_left - run.ox + img.width / 2
    cy = baseline - run.base + img.height / 2
    if tilt:
        img = _rotate(img, tilt)
    return Part(img, cx, cy, kind, order, meta), run.adv


# ---- m1: mixed fonts ---------------------------------------------------------------------------
def m1_size(request: LookRequest) -> int:
    """The font size m1 is drawn at: the request's cap (the look's default when there is none),
    taken down in steps of 4 until the words fit in at most M1_MAX_ROWS rows of TEXT_MAX_W. A
    planner with a floor (`chu_moi_opts.M1_MIN_SIZE_PX`) compares it with this, not the cap."""
    return int(_m1_fit(request)[0])


def _m1_fit(request: LookRequest) -> tuple[float, list[list[int]], float]:
    """(size, rows of word indexes, gap) of m1 for `request`."""
    opts = _opts(request)
    style = style_for(opts.industry, opts.dark)
    words = _words(request)
    keys = _key_index(words, request)
    cap = request.max_size or DEFAULT_SIZE[M1]
    main_ink, key_ink = _ink(style, False), _ink(style, True)
    shown = [w if i in keys else w.upper() for i, w in enumerate(words)]

    def width(i: int, size: float) -> float:
        if i in keys:
            return adv_of(shown[i], key_ink, size * style.key_scale)
        return adv_of(shown[i], main_ink, size)

    size = cap
    rows: list[list[int]] = []
    while True:
        gap = 0.26 * size
        rows = []
        current: list[int] = []
        used = 0.0
        for i in range(len(words)):
            w = width(i, size)
            if current and used + gap + w > TEXT_MAX_W:
                rows.append(current)
                current, used = [], 0.0
            used += (gap if current else 0.0) + w
            current.append(i)
        rows.append(current)
        widest = max(sum(width(i, size) for i in row) + gap * (len(row) - 1) for row in rows)
        if (len(rows) <= M1_MAX_ROWS and widest <= TEXT_MAX_W) or size <= MIN_SIZE:
            break
        size -= 4
    return size, rows, gap


def _draw_m1(request: LookRequest) -> Drawing:
    opts = _opts(request)
    style = style_for(opts.industry, opts.dark)
    words = _words(request)
    keys = _key_index(words, request)
    main_ink, key_ink = _ink(style, False), _ink(style, True)
    shown = [w if i in keys else w.upper() for i, w in enumerate(words)]

    def width(i: int, size: float) -> float:
        if i in keys:
            return adv_of(shown[i], key_ink, size * style.key_scale)
        return adv_of(shown[i], main_ink, size)

    size, rows, gap = _m1_fit(request)
    parts: list[Part] = []
    pitch = size * 1.04
    order = 0
    for r, row in enumerate(rows):
        total = sum(width(i, size) for i in row) + gap * (len(row) - 1)
        x = -total / 2
        baseline = size + r * pitch
        for i in row:
            if i in keys:
                part, adv = _run_part(
                    shown[i], key_ink, size * style.key_scale, x, baseline - 0.02 * size,
                    "script", order, style.key_tilt,
                )  # fmt: skip
            else:
                part, adv = _run_part(shown[i], main_ink, size, x, baseline, "word", order)
            parts.append(part)
            x += adv + gap
            order += 1
    return _compose(_with_scrim(parts, opts))


# ---- m2: word stack and a hand-drawn stroke ----------------------------------------------------
def _stroke_image(width: int, rgb: RGB, shadow_rgb: RGB) -> Image.Image:
    """A hand-drawn stroke: a line that rises a little to the right with a soft hump, round ends,
    and a faint shadow under it."""
    pad = 10
    height = 40
    big = Image.new("L", ((width + 2 * pad) * SS, height * SS), 0)
    draw = ImageDraw.Draw(big)
    points = []
    for step in range(46):
        v = step / 45
        points.append(
            ((pad + width * v) * SS, (height / 2 + 5 - 8 * math.sin(v * math.pi) - 7 * v) * SS)
        )
    w = M2_STROKE_W * SS
    draw.line(points, fill=255, width=w, joint="curve")
    for px, py in (points[0], points[-1]):
        draw.ellipse((px - w / 2, py - w / 2, px + w / 2, py + w / 2), fill=255)
    mask = big.resize((width + 2 * pad, height), Image.Resampling.LANCZOS)
    shade = Image.new("RGBA", mask.size, (*shadow_rgb, 0))
    shade.putalpha(mask.filter(ImageFilter.GaussianBlur(2.5)).point(lambda v: int(v * 0.5)))
    line = Image.new("RGBA", mask.size, (*rgb, 0))
    line.putalpha(mask)
    out = Image.new("RGBA", mask.size, (0, 0, 0, 0))
    out.alpha_composite(shade, (0, 3))
    out.alpha_composite(line)
    return out


def m2_size(request: LookRequest) -> int:
    """The font size m2 is drawn at: the request's cap (the look's default when there is none),
    taken down in steps of 2 until the widest line fits the column (M2_MAX_W). A planner that has a
    floor on the size (`chu_moi_opts.M2_MIN_SIZE_PX`) compares it with this, not with the cap."""
    opts = _opts(request)
    style = style_for(opts.industry, opts.dark)
    words = _words(request)
    take = 1 if len(words) <= 3 else 2
    items = [(w, False) for w in words[:-take]] + [(" ".join(words[-take:]), True)]
    main_ink, key_ink = _ink(style, False), _ink(style, True)
    size = request.max_size or DEFAULT_SIZE[M2]

    def widest(at: int) -> float:
        return max(
            adv_of(t, key_ink if k else main_ink, at * (M2_KEY_SHARE if k else 1.0))
            for t, k in items
        )

    while size > MIN_SIZE and widest(size) > M2_MAX_W:
        size -= 2
    return size


def _draw_m2(request: LookRequest) -> Drawing:
    opts = _opts(request)
    style = style_for(opts.industry, opts.dark)
    words = _words(request)
    n = len(words)
    take = 1 if n <= 3 else 2
    items = [(w, False) for w in words[:-take]] + [(" ".join(words[-take:]), True)]
    main_ink, key_ink = _ink(style, False), _ink(style, True)

    def width(text: str, key: bool, size: float) -> float:
        return adv_of(text, key_ink if key else main_ink, size * (M2_KEY_SHARE if key else 1.0))

    size = m2_size(request)
    stack_w = max(width(t, k, size) for t, k in items)
    align = "right" if opts.align == "right" else "left"
    parts: list[Part] = []
    pitch = size * 0.97
    key_part: Part | None = None
    key_baseline = 0.0
    for r, (text, key) in enumerate(items):
        px = size * (M2_KEY_SHARE if key else 1.0)
        adv = width(text, key, size)
        x = 0.0 if align == "left" else stack_w - adv
        baseline = size * 0.9 + r * pitch
        part, _ = _run_part(
            text, key_ink if key else main_ink, px, x, baseline, "script" if key else "word", r
        )
        parts.append(part)
        if key:
            key_part, key_baseline, key_adv, key_x = part, baseline, adv, x
    assert key_part is not None
    stroke_w = round(key_adv + 0.16 * size)
    stroke = _stroke_image(stroke_w, style.stroke_rgb, style.edge)
    stroke_x = key_x + key_adv / 2
    stroke_y = key_baseline + 0.14 * size
    parts.append(Part(stroke, stroke_x, stroke_y, "stroke", len(items)))
    return _compose(_with_scrim(parts, opts))


# ---- m7: arc -----------------------------------------------------------------------------------
# a capital with a dot under it (Ị Ạ Ộ ...): Baloo's mark turns into a "!" on a tilted arc (design)
TILT_FONT_DEG = 20.0
DOT_BELOW = chr(0x323)  # the combining dot below


def is_dotted_capital(char: str) -> bool:
    return char.isupper() and DOT_BELOW in unicodedata.normalize("NFD", char)


def arc_inks(text: str, style: Style, size: float, key_words: tuple[str, ...] = ()) -> list[Ink]:
    """The ink of every letter of `text` on its arc: the main one; the accent colours (the demo's
    gold, for food) on the key word (the last one, or `key_words`); and where a capital with a dot
    under it (Ị, Ạ ...) leans more than TILT_FONT_DEG, Be Vietnam Pro Bold, whose dot cannot be
    taken for a "!". The tilt depends on where the letters fall, which depends on their widths: two
    passes settle it."""
    main = _ink(style, False)
    words = text.split(" ")
    named = {w.casefold() for w in key_words}
    keys = {i for i, w in enumerate(words) if w.strip(".,!?;:\"'()").casefold() in named}
    keys = keys or ({len(words) - 1} if len(words) > 1 else set())
    accent = replace(main, grad=style.key_grad)
    tall_font = FontSpec("bevietnampro", "BeVietnamPro-Bold.ttf")
    word_of: list[int] = []
    for i, w in enumerate(words):
        word_of += [i] * (len(w) + 1)
    inks = [accent if word_of[i] in keys else main for i in range(len(text))]
    for _ in range(2):
        letters, _radius = arc_geometry(text, inks, size)
        inks = [
            replace(
                inks[i],
                font=tall_font
                if is_dotted_capital(c) and abs(math.degrees(theta)) > TILT_FONT_DEG
                else main.font,
            )
            for i, (c, _adv, theta) in enumerate(letters)
        ]
    return inks


def arc_geometry(
    text: str, inks: Ink | list[Ink], size: float
) -> tuple[list[tuple[str, float, float]], float]:
    """(per letter: (char, advance, centre angle in radians) and the radius): the letters follow
    each other along the circle (spaces take their advance) and together span ARC_SPAN_DEG."""
    track = CHAR_TRACK * size
    per_char = inks if isinstance(inks, list) else [inks] * len(text)
    advances = [adv_of(c, per_char[i], size, 0.0) + track for i, c in enumerate(text)]
    total = sum(advances)
    radius = total / math.radians(ARC_SPAN_DEG)
    letters: list[tuple[str, float, float]] = []
    before = 0.0
    for char, adv in zip(text, advances, strict=True):
        theta = (before + adv / 2 - total / 2) / radius
        letters.append((char, adv, theta))
        before += adv
    return letters, radius


def arc_radius(text: str, size: float, industry: str = DEFAULT_INDUSTRY) -> float:
    """The radius of the circle the baseline of `text` follows at `size` px (food or general)."""
    text = text.strip()
    return arc_geometry(text, arc_inks(text, style_for(industry), size), size)[1]


def arc_span_degrees(text: str, size: float, industry: str = DEFAULT_INDUSTRY) -> float:
    """The angle the text spans on its circle (always ARC_SPAN_DEG, kept as a number to check)."""
    text = text.strip()
    letters, radius = arc_geometry(text, arc_inks(text, style_for(industry), size), size)
    first, last = letters[0], letters[-1]
    return math.degrees(last[2] - first[2] + (first[1] + last[1]) / 2 / radius)


def _turn_about(
    img: Image.Image, pivot: tuple[float, float], degrees_cw: float
) -> tuple[Image.Image, tuple[float, float]]:
    """`img` turned clockwise by `degrees_cw` about `pivot` (a point of it), cropped to its ink:
    returns the picture and where the pivot is in it."""
    reach = (
        math.ceil(
            max(
                math.hypot(x - pivot[0], y - pivot[1])
                for x in (0, img.width)
                for y in (0, img.height)
            )
        )
        + 2
    )
    side = 2 * reach
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.alpha_composite(img, (round(reach - pivot[0]), round(reach - pivot[1])))
    big = canvas.resize((side * SS, side * SS), Image.Resampling.LANCZOS)
    big = big.rotate(-degrees_cw, resample=Image.Resampling.BICUBIC, expand=False)
    turned = big.resize((side, side), Image.Resampling.LANCZOS)
    box = turned.getchannel("A").getbbox()
    assert box is not None
    left, top = max(0, box[0] - 1), max(0, box[1] - 1)
    right, bottom = min(side, box[2] + 1), min(side, box[3] + 1)
    return turned.crop((left, top, right, bottom)), (reach - left, reach - top)


def _draw_m7(request: LookRequest) -> Drawing:
    opts = _opts(request)
    style = style_for(opts.industry, opts.dark)
    text = " ".join(request.lines).strip()
    size = request.max_size or DEFAULT_SIZE[M7]
    inks = arc_inks(text, style, size, request.key_words)
    letters, radius = arc_geometry(text, inks, size)
    parts: list[Part] = []
    order = 0
    for (char, adv, theta), ink in zip(letters, inks, strict=True):
        if char == " ":
            continue
        run = render_run(char, ink, size)
        pivot = (run.ox + (adv - CHAR_TRACK * size) / 2, float(run.base))
        turned, anchor = _turn_about(run.img, pivot, math.degrees(theta))
        px, py = radius * math.sin(theta), -radius * math.cos(theta)  # the pivot on the circle
        meta: Meta = (("theta", theta), ("radius", radius))
        parts.append(
            Part(turned, px - anchor[0] + turned.width / 2, py - anchor[1] + turned.height / 2,
                 "char", order, meta)
        )  # fmt: skip
        order += 1
    return _compose(_with_scrim(parts, opts), arc=(0.0, 0.0))


# ---- m9: fly-in with a horizontal blur ---------------------------------------------------------
def blur_horizontal(img: Image.Image, k: int) -> Image.Image:
    """`img` blurred along x by a box of 2k+1 px, on the premultiplied picture (a transparent
    pixel carries no colour, so no dark rim); the result is 2k px wider, centred on the same
    point."""
    arr = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0
    alpha = arr[..., 3:4]
    pre = np.concatenate([arr[..., :3] * alpha, alpha], axis=2)
    pre = np.pad(pre, ((0, 0), (2 * k, 2 * k), (0, 0)))
    csum = np.concatenate([np.zeros_like(pre[:, :1]), np.cumsum(pre, axis=1)], axis=1)
    n = 2 * k + 1
    box = (csum[:, n:] - csum[:, :-n]) / n
    a = box[..., 3:4]
    rgb = np.where(a > 1e-6, box[..., :3] / np.maximum(a, 1e-6), 0.0)
    out = np.concatenate([np.clip(rgb, 0, 1), np.clip(a, 0, 1)], axis=2)
    return Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA")


def _draw_m9(request: LookRequest) -> Drawing:
    opts = _opts(request)
    style = style_for(opts.industry, opts.dark)
    words = _words(request)
    keys = _key_index(words, request)
    main_text = " ".join(w.upper() for i, w in enumerate(words) if i not in keys)
    key_text = " ".join(w for i, w in enumerate(words) if i in keys)
    main_ink, key_ink = _ink(style, False), _ink(style, True)
    cap = request.max_size or DEFAULT_SIZE[M9]
    pieces: list[tuple[str, Ink, float, int]] = []  # text, ink, size factor, direction
    if main_text:
        pieces.append((main_text, main_ink, 1.0, 1))
    # the hand word is 0.8 of the bold one in food (151 of 188 px in the demo), as big in general
    pieces.append((key_text, key_ink, 0.8 if style.key_scale > 1 else 1.0, -1))

    def widths(size: float) -> list[float]:
        return [adv_of(t, ink, size * f) for t, ink, f, _ in pieces]

    size = cap
    while size > MIN_SIZE:
        row = sum(widths(size)) + M9_GAP * size * (len(pieces) - 1)
        if row <= TEXT_MAX_W:
            break
        size -= 4
    row_w = sum(widths(size)) + M9_GAP * size * (len(pieces) - 1)
    stacked = row_w > TEXT_MAX_W  # still too wide at the smallest size: one word above the other
    parts: list[Part] = []
    x = -row_w / 2
    baseline = float(size)
    for index, (text, ink, factor, sign) in enumerate(pieces):
        px = size * factor
        adv = adv_of(text, ink, px)
        if stacked:
            x, baseline = -adv / 2, size * (1 + 1.05 * index)
        sharp, _ = _run_part(
            text, ink, px, x, baseline, "fly", index, meta=(("sign", float(sign)), ("k", 0.0))
        )
        parts.append(sharp)
        for k in M9_BLUR_K:
            blurred = blur_horizontal(sharp.img, k)
            parts.append(
                Part(blurred, sharp.cx, sharp.cy, "fly", index,
                     (("sign", float(sign)), ("k", float(k))), inside=False)
            )  # fmt: skip
        x += adv + M9_GAP * size
    return _compose(_with_scrim(parts, opts))


# ---- the entry points --------------------------------------------------------------------------
_DRAWERS = {M1: _draw_m1, M2: _draw_m2, M7: _draw_m7, M9: _draw_m9}


@lru_cache(maxsize=48)
def drawing(request: LookRequest) -> Drawing:
    """The drawing (resting picture and moving parts) of a chu-moi request."""
    request.validate()
    drawer = _DRAWERS.get(request.look)
    if drawer is None:  # m6, m8, m12 (B1b): their own module, which imports this one
        from vian_studio.rendering.text_looks_chu_moi_b import DRAWERS_B

        drawer = DRAWERS_B[request.look]
    return drawer(request)


def draw_chu_moi(request: LookRequest) -> Image.Image:
    """The resting picture of a chu-moi look (`text_looks.render_look` calls this)."""
    return drawing(request).image


def chu_moi_pieces(request: LookRequest) -> tuple[LookPiece, ...]:
    """The pictures of the look that move one by one, placed on `draw_chu_moi(request)`'s canvas
    (the order is the order they come in; the scrim first)."""
    import hashlib

    pieces: list[LookPiece] = []
    for index, item in enumerate(drawing(request).placed):
        key = hashlib.sha256(f"{request.key}:piece:{index}".encode()).hexdigest()
        png = _encode(key, item.part.img)
        pieces.append(
            LookPiece(
                key,
                png.png,
                png.width,
                png.height,
                item.x,
                item.y,
                item.part.kind,
                item.part.order,
                item.part.meta,
            )  # fmt: skip
        )
    return tuple(pieces)


def picture_with_scrim(request: LookRequest) -> tuple[LookPng, int, int] | None:
    """The resting picture with its scrim laid under it, for the motions that move one picture (a
    fade, a pop, a slide in: the pieces of a look's own motion carry the scrim themselves). The
    canvas grows to hold the scrim; (dx, dy) is where the old canvas sits on the new one, so the
    ink keeps its place. None: the request has no scrim."""
    import hashlib

    scrims = [item for item in drawing(request).placed if item.part.kind == "scrim"]
    if not scrims:
        return None
    shape = drawing(request)
    left = min([0, *[item.x for item in scrims]])
    top = min([0, *[item.y for item in scrims]])
    right = max([shape.width, *[item.x + item.part.img.width for item in scrims]])
    bottom = max([shape.height, *[item.y + item.part.img.height for item in scrims]])
    canvas = Image.new("RGBA", (right - left, bottom - top), (0, 0, 0, 0))
    for item in scrims:
        canvas.alpha_composite(item.part.img, (item.x - left, item.y - top))
    canvas.alpha_composite(shape.image, (-left, -top))
    key = hashlib.sha256(f"{request.key}:under-scrim".encode()).hexdigest()
    return _encode(key, canvas), -left, -top


def text_extent(request: LookRequest) -> tuple[int, int]:
    """The width and height of the resting picture."""
    d = drawing(request)
    return d.width, d.height


def ink_top_bottom(text: str, size: float, industry: str = DEFAULT_INDUSTRY) -> tuple[float, float]:
    """The highest mark above and the lowest tail below the baseline of the letters of `text` (the
    marks of Vietnamese included), main font: what the arc keeps clear of the object."""
    font = style_for(industry).main_font
    spans = [ink_span(c, font, size) for c in text if c.strip()]
    return min(s[0] for s in spans), max(s[1] for s in spans)
