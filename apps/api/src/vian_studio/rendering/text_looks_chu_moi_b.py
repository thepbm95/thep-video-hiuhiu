"""The three chu-moi looks of B1b drawn: m6 gradient title with glints, m8 words scattered round the
main thing, m12 a picture of another thing in a thought cloud. Same rules as
`text_looks_chu_moi` (Pillow only, deterministic, one resting PNG plus the pictures that move one
by one); the drawers are reached through `text_looks_chu_moi.drawing`.

What the demos (the design notes) fixed by hand is computed
here from the text, so the same drawing serves any clip:

- m6: the title (every word but the last one or two, upper case, a four-stop vertical gradient, a
  dark edge, depth, soft shadow) and under it the hand line (the last one or two words); three
  4-point glints of 28, 18 and 38 px next to the text, each put at the spot nearest its anchor that
  keeps R + 22 px off every inked pixel (marks, edge and shadow included). The glints are part of
  the picture, so the zone of the looks (the top of it is at y 200, over 180) holds their
  tips too;
- m8: the phrases come one by one, each at a slot of a fixed table around the block's centre
  (top and bottom bands first, the sides last), each tilted, alternating the two fonts. Fewer
  phrases use fewer slots, so the planner (`chu_moi_place_b`) can drop the words that would meet
  something. The size of the block is the scale of the placement; the words keep their own size
  (50-74 px, design);
- m12: a cream cloud (nine lobes, a soft shadow), the picture of another thing in it (cut to the
  shape of the cloud with a feathered rim of 14 px, a little brighter) and three dots that lead
  from the main thing to the cloud. `opts.align` "left" mirrors the whole drawing (never the
  picture).

Industry `food`: Baloo 2 ExtraBold and Dancing Script Bold, the cream, gold and honey of the demos.
Industry `general`: Be Vietnam Pro Bold and SemiBold, the silver palette of the design, no hand
font.
No look has words of its own: the text comes in as a parameter and the code only checks it.
"""

import math
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageOps

from vian_studio.rendering.chu_moi_opts import (
    AVOID_PAD_PX,
    INDUSTRY_FOOD,
    INDUSTRY_GENERAL,
    M6,
    M8,
    M8_HAND_FACTOR,
    M8_LIFE_MS,
    M8_MAX_INSTANCES,
    M8_MAX_WORDS,
    M8_STEP_MS,
    M12,
)
from vian_studio.rendering.font_packs import FONT_PACKS, FontSpec
from vian_studio.rendering.text_looks import (
    RGB,
    Extrude,
    Ink,
    LookRequest,
    Shadow,
    _rotate,
    adv_of,
    ink_span,
    render_run,
)
from vian_studio.rendering.text_looks_chu_moi import (
    CREAM,
    DEFAULT_SIZE,
    FOOD_EDGE,
    FOOD_SHADOW,
    GENERAL_EDGE,
    GENERAL_SHADOW,
    GOLD,
    HONEY,
    ICE,
    MILK,
    MIN_SIZE,
    SILVER,
    TEXT_MAX_W,
    WHITE,
    Drawing,
    Meta,
    Part,
    _canvas_of,
    _compose,
    _opts,
    _run_part,
    _with_scrim,
    _words,
)
from vian_studio.rendering.thresholds import DEFAULT_THRESHOLDS, Thresholds

BE_VIETNAM_BOLD = FontSpec("bevietnampro", "BeVietnamPro-Bold.ttf")
DANCING_BOLD = FontSpec("dancingscript", "DancingScript-VF.ttf", (("weight", 700),))


def _ramp(stops: tuple[tuple[float, RGB], ...], count: int = 9) -> tuple[RGB, ...]:
    """`count` evenly spaced colours along stops given as (position 0-1, colour): the gradient of
    `render_run` has evenly spaced stops, so uneven ones are sampled."""
    out: list[RGB] = []
    for i in range(count):
        at = i / (count - 1)
        for (p0, c0), (p1, c1) in zip(stops, stops[1:], strict=False):
            if p0 <= at <= p1:
                k = 0.0 if p1 == p0 else (at - p0) / (p1 - p0)
                out.append(
                    (
                        round(c0[0] + (c1[0] - c0[0]) * k),
                        round(c0[1] + (c1[1] - c0[1]) * k),
                        round(c0[2] + (c1[2] - c0[2]) * k),
                    )
                )
                break
    return tuple(out)


# ---- m6 ----------------------------------------------------------------------------------------
M6_FOOD_TITLE: tuple[RGB, ...] = ((255, 247, 232), GOLD, HONEY, (255, 184, 72))
M6_GENERAL_TITLE = _ramp(
    (
        (0.0, (255, 255, 255)),
        (0.45, (242, 244, 248)),
        (0.78, (215, 223, 236)),
        (1.0, (186, 198, 218)),
    )
)  # #FFFFFF #F2F4F8 #D7DFEC #BAC6DA (design, a)
M6_TITLE_MAX_W = TEXT_MAX_W - 120  # room for the glints beside the title (zone width - 100 - 120)
M6_STRETCH_X = 0.93  # the demo's title: 0.93 as wide, 1.22 x that as tall (build_kieu6_v3)
M6_STRETCH_Y = 1.22 * 0.93
M6_SUB_RATIO = 0.59  # the hand line is this much of the title (124 of 211 in the demo)
M6_SUB_GAP = 14  # px between the lowest ink of the title (its stroke too) and the hand line
M6_SUB_DROP = 0.56  # its baseline is this many title sizes under the title's
M6_STARS = ((28, 0.95, 0.15), (18, 0.85, 0.45), (38, 1.06, 0.77))  # radius px, period s, phase
# where each glint wants to be, as a fraction of the ink box of the text: top left of the first
# letter, the top right corner, the lower right beside the hand line (the demo's three spots)
M6_STAR_ANCHORS = ((-0.075, 0.27), (1.0, 0.0), (0.86, 0.83))
GLINT_BLUR = 7
GLINT_RGB = {INDUSTRY_FOOD: ((255, 249, 232), (255, 217, 125)), "general": (WHITE, (220, 230, 247))}
M6_ALPHA_INK = 24  # a pixel with more alpha than this is "ink" for the glints' clearance


def _m6_inks(industry: str) -> tuple[Ink, Ink, Ink]:
    """(title, hand line, gloss silhouette): how the three are painted."""
    house = FONT_PACKS["vi_an"]
    if industry == INDUSTRY_FOOD:
        title = Ink(
            house.headline, grad=M6_FOOD_TITLE, stroke=3, stroke_col=FOOD_EDGE,
            shadow=Shadow(0, 6, 12, 0.72, FOOD_SHADOW),
            extrude=Extrude(5, 0, 1, FOOD_EDGE, FOOD_EDGE),
        )  # fmt: skip
        sub = Ink(
            DANCING_BOLD, grad=(CREAM, MILK), stroke=1, stroke_col=FOOD_EDGE,
            shadow=Shadow(0, 3.5, 7, 0.72, FOOD_SHADOW),
            extrude=Extrude(1, 0, 1, FOOD_EDGE, FOOD_EDGE),
        )  # fmt: skip
        gloss = Ink(house.headline, fill=WHITE)
    else:
        title = Ink(
            BE_VIETNAM_BOLD, grad=M6_GENERAL_TITLE, stroke=3, stroke_col=GENERAL_EDGE,
            shadow=Shadow(0, 5, 12, 0.45, GENERAL_SHADOW),
        )  # fmt: skip
        sub = Ink(
            house.secondary, grad=ICE, stroke=2, stroke_col=GENERAL_EDGE,
            shadow=Shadow(0, 4, 8, 0.45, GENERAL_SHADOW),
        )  # fmt: skip
        gloss = Ink(BE_VIETNAM_BOLD, fill=WHITE)
    return title, sub, gloss


def m6_texts(words: list[str]) -> tuple[str, str]:
    """(title, hand line) of the words: the last one or two words are the hand line (as m2), the
    title is the rest in capitals; one word is a title alone."""
    if len(words) == 1:
        return words[0].upper(), ""
    take = 1 if len(words) <= 3 else 2
    return " ".join(words[:-take]).upper(), " ".join(words[-take:])


def m6_size(request: LookRequest) -> int:
    """The title size m6 is drawn at: the request's cap, taken down in steps of 4 until the title
    (narrowed by M6_STRETCH_X) fits M6_TITLE_MAX_W. A planner with a floor (`M6_MIN_SIZE_PX`)
    compares it with this."""
    opts = _opts(request)
    title, _ = m6_texts(_words(request))
    ink = _m6_inks(opts.industry)[0]
    size = request.max_size or DEFAULT_SIZE[M6]
    while size > MIN_SIZE and adv_of(title, ink, size) * M6_STRETCH_X > M6_TITLE_MAX_W:
        size -= 4
    return size


def _stretched_run(
    text: str, ink: Ink, size: float, centre_x: float, baseline: float, kind: str, order: int
) -> Part:
    """The title as the demo shows it: narrowed to 0.93 and drawn 1.22 times as tall (of that),
    about its baseline, centred on `centre_x`."""
    run = render_run(text, ink, size)
    width, height = round(run.img.width * M6_STRETCH_X), round(run.img.height * M6_STRETCH_Y)
    img = run.img.resize((width, height), Image.Resampling.LANCZOS)
    left = centre_x - run.adv * M6_STRETCH_X / 2  # where the origin of the text lands
    cx = left - run.ox * M6_STRETCH_X + width / 2
    cy = baseline - run.base * M6_STRETCH_Y + height / 2
    return Part(img, cx, cy, kind, order)


def glint_sprite(radius: float, core: RGB, glow: RGB) -> Image.Image:
    """A 4-point glint (an astroid, 0.79 as wide as high) at full size, with its soft glow."""
    side = 2 * (math.ceil(radius) + 4 * GLINT_BLUR)
    theta = np.linspace(0, 2 * np.pi, 180)
    u, v = radius * 0.79 * np.cos(theta) ** 3, radius * np.sin(theta) ** 3
    mask = Image.new("L", (side * 4, side * 4), 0)
    ImageDraw.Draw(mask).polygon(
        [(float((x + side / 2) * 4), float((y + side / 2) * 4)) for x, y in zip(u, v, strict=True)],
        fill=255,
    )
    mask = mask.resize((side, side), Image.Resampling.LANCZOS)
    halo = Image.new("RGBA", mask.size, (*glow, 0))
    halo.putalpha(
        mask.filter(ImageFilter.GaussianBlur(GLINT_BLUR)).point(lambda p: round(p * 0.45))
    )
    star = Image.new("RGBA", mask.size, (*core, 0))
    star.putalpha(mask)
    halo.alpha_composite(star)
    return halo


def _glint_spots(parts: list[Part], radii: list[int]) -> list[tuple[float, float] | None]:
    """The centre (in the parts' coordinates) of every glint: the spot nearest its anchor that is at
    least radius + AVOID_PAD_PX (+ 2 px for the sampling) from every inked pixel of `parts` and
    from the glints already put; None when there is none within 180 px of the anchor."""
    placed, width, height, x0, y0 = _canvas_of(parts)
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    for item in placed:
        if item.part.inside:
            canvas.alpha_composite(item.part.img, (item.x, item.y))
    alpha = np.asarray(canvas.getchannel("A"))
    ys, xs = np.nonzero(alpha[::2, ::2] > M6_ALPHA_INK)
    points = np.stack([xs * 2 + x0, ys * 2 + y0], axis=1).astype(np.float32)
    left, right = float(points[:, 0].min()), float(points[:, 0].max())
    top, bottom = float(points[:, 1].min()), float(points[:, 1].max())
    offsets = sorted(
        ((dx, dy) for dx in range(-180, 181, 6) for dy in range(-180, 181, 6)),
        key=lambda d: d[0] * d[0] + d[1] * d[1],
    )
    spots: list[tuple[float, float] | None] = []
    taken: list[tuple[float, float, int]] = []
    for radius, (fx, fy) in zip(radii, M6_STAR_ANCHORS, strict=True):
        anchor = (left + fx * (right - left), top + fy * (bottom - top))
        found = None
        for dx, dy in offsets:
            spot = (anchor[0] + dx, anchor[1] + dy)
            if any(
                math.hypot(spot[0] - tx, spot[1] - ty) < radius + tr + 14 for tx, ty, tr in taken
            ):
                continue
            gap = float(np.sqrt(((points - np.asarray(spot, dtype=np.float32)) ** 2).sum(1).min()))
            if gap >= radius + AVOID_PAD_PX + 2:
                found = spot
                break
        spots.append(found)
        if found is not None:
            taken.append((found[0], found[1], radius))
    return spots


def _draw_m6(request: LookRequest) -> Drawing:
    opts = _opts(request)
    title_text, sub_text = m6_texts(_words(request))
    title_ink, sub_ink, gloss_ink = _m6_inks(opts.industry)
    size = m6_size(request)
    parts: list[Part] = []
    title_base = size * M6_STRETCH_Y
    parts.append(_stretched_run(title_text, title_ink, size, 0.0, title_base, "title", 0))
    gloss = _stretched_run(title_text, gloss_ink, size, 0.0, title_base, "gloss", 0)
    gloss = replace(gloss, inside=False)
    if sub_text:
        sub_size = size * M6_SUB_RATIO
        while sub_size > MIN_SIZE and adv_of(sub_text, sub_ink, sub_size) > TEXT_MAX_W:
            sub_size -= 2
        sub_adv = adv_of(sub_text, sub_ink, sub_size)
        # the hand line starts under the lowest ink of the title (a dot under a capital, Ị Ạ ...)
        # and its own highest mark, so the two never touch
        title_low = ink_span(title_text, title_ink.font, size)[1] * M6_STRETCH_Y
        sub_high = -ink_span(sub_text, sub_ink.font, sub_size)[0]
        baseline = title_base + max(size * M6_SUB_DROP, title_low + M6_SUB_GAP + sub_high)
        sub, _ = _run_part(sub_text, sub_ink, sub_size, 5 - sub_adv / 2, baseline, "hand", 1)
        parts.append(sub)
    scale = min(1.3, max(0.75, size / DEFAULT_SIZE[M6]))
    radii = [round(r * scale) for r, _, _ in M6_STARS]
    core, halo = GLINT_RGB[opts.industry]
    for index, spot in enumerate(_glint_spots(parts, radii)):
        if spot is None:
            continue
        _, period, phase = M6_STARS[index]
        meta: Meta = (("r", float(radii[index])), ("period", period), ("phase", phase))
        sprite = glint_sprite(radii[index], core, halo)
        parts.append(Part(sprite, spot[0], spot[1], "star", 2 + index, meta))
    parts.append(gloss)
    return _compose(_with_scrim(parts, opts))


# ---- m8 ----------------------------------------------------------------------------------------
# Where the words go, as (dx, dy) of the centre of a word from the block's centre at scale 1, in
# the order they come: the top and bottom bands first, so that a block with fewer words (the
# planner drops the last ones) still leaves the sides free for a big thing in the middle.
M8_SLOTS: tuple[tuple[int, int], ...] = (
    (-210, -500), (200, 520), (215, -450), (-190, 470),
    (-10, -590), (10, 600), (-320, -40), (320, 30),
)  # fmt: skip
M8_SIZES = (66, 76, 70, 62, 70, 72, 70, 68)  # font px of each slot, bold; hand x M8_HAND_FACTOR
M8_TILTS = (10, -17, 12, 11, -9, -16, 12, 14)  # degrees, counter-clockwise (8-22 either way)
M8_RISES = (42, 48, 51, 46, 45, 52, 55, 47)  # px a word climbs while it lives
M8_LIGHT_SLOTS = (0, 1, 3, 6)  # the cream words; the others are gold (food) or ice (general)


def m8_phrases(text: str) -> list[str]:
    """The words m8 scatters: the comma list of the overlay's text, at most M8_MAX_WORDS. The code
    has no words of its own (B5 has the AI write them; `chu_moi_place_b.m8_text_problem` checks)."""
    return [p.strip() for p in text.split(",") if p.strip()][:M8_MAX_WORDS]


# The halo of a word (decision 130: no rectangle patch under m8's words): the outline and the
# soft shadow that follow the strokes of the letters, in four levels. A level is (outline px, shadow
# dy, shadow blur, shadow alpha). Level 0 is the ink as it was drawn before; each level up thickens
# the outline and deepens the shadow. The planner and the renderer pick, for each word, the mildest
# level whose halo (measured on the word's own picture, `m8_halo_gain`) leaves the word
# `min_text_contrast` brighter than what is round it on every frame; none does: the word is dropped.
M8_HALOS: dict[str, tuple[tuple[float, float, float, float], ...]] = {
    INDUSTRY_FOOD: ((2, 4, 5, 0.72), (3, 4, 7, 0.85), (4, 3, 9, 0.92), (5, 3, 11, 0.97)),
    INDUSTRY_GENERAL: ((2, 5, 12, 0.45), (3, 4, 10, 0.70), (4, 3, 10, 0.85), (5, 3, 11, 0.95)),
}
M8_HALO_LEVELS = 4
M8_HALO_BAND_PX = 7  # the band round a letter that the eye compares the letter with


def m8_ink(slot: int, industry: str, halo: int = 0) -> Ink:
    light = slot in M8_LIGHT_SLOTS
    levels = M8_HALOS.get(industry, M8_HALOS[INDUSTRY_FOOD])
    stroke, dy, blur, alpha = levels[halo]
    if industry == INDUSTRY_FOOD:
        font = DANCING_BOLD if slot % 2 else FONT_PACKS["vi_an"].headline
        return Ink(
            font, grad=(CREAM, MILK) if light else (GOLD, HONEY), stroke=round(stroke),
            stroke_col=FOOD_EDGE, shadow=Shadow(0, dy, blur, alpha, FOOD_SHADOW),
            extrude=Extrude(2, 0, 1, FOOD_EDGE, FOOD_EDGE),
        )  # fmt: skip
    font = FONT_PACKS["vi_an"].secondary if slot % 2 else BE_VIETNAM_BOLD
    return Ink(
        font, grad=SILVER if light else ICE, stroke=round(stroke), stroke_col=GENERAL_EDGE,
        shadow=Shadow(0, dy, blur, alpha, GENERAL_SHADOW),
    )  # fmt: skip


def m8_text_luma(slot: int, industry: str, limits: Thresholds | None = None) -> float:
    """How light the word of `slot` is (0-255): its darkest gradient stop, less
    `thin_font_luma_penalty` for the thin hand font (its strokes carry less light than a bold
    letter of the same colour). What is under it is compared with this (`word_scrim_levels`)."""
    ink = m8_ink(slot, industry)
    stops = ink.grad or (ink.fill,)
    luma = min(0.299 * r + 0.587 * g + 0.114 * b for r, g, b in stops)
    thin = industry == INDUSTRY_FOOD and slot % 2 == 1  # Dancing Script
    return luma - ((limits or DEFAULT_THRESHOLDS).thin_font_luma_penalty if thin else 0.0)


def m8_font_px(slot: int, industry: str) -> float:
    """The size a word of m8 is drawn at: never under M8_MIN_FONT_PX, whatever the block's scale."""
    hand = industry == INDUSTRY_FOOD and slot % 2 == 1
    return M8_SIZES[slot] * (M8_HAND_FACTOR if hand else 1.0)


def m8_scale(request: LookRequest) -> float:
    return (request.max_size or DEFAULT_SIZE[M8]) / DEFAULT_SIZE[M8]


@lru_cache(maxsize=512)
def _m8_sprite(
    phrase: str, slot: int, industry: str, halo: int = 0
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """The picture of one phrase at its slot (drawn at halo level `halo`, tilted) and the box of
    its ink; shared and never changed, so a plan that tries many blocks draws every word once."""
    run = render_run(phrase, m8_ink(slot, industry, halo), m8_font_px(slot, industry))
    sprite = _rotate(run.img, M8_TILTS[slot])
    box = sprite.getchannel("A").getbbox()
    assert box is not None
    return sprite, box


@lru_cache(maxsize=512)
def m8_halo_gains(phrase: str, slot: int, industry: str) -> tuple[tuple[float, float], ...]:
    """For each halo level of a word: (g, edge), measured on the word's own picture. The band
    round the letters (M8_HALO_BAND_PX px, outside the light strokes) is darkened by g (the mean
    alpha of the outline and shadow over the band) towards the luma `edge` of those pixels, so on a
    picture of luma b the band is b * (1 - g) + edge * g: what the letters are read against."""
    out: list[tuple[float, float]] = []
    for level in range(M8_HALO_LEVELS):
        sprite, _ = _m8_sprite(phrase, slot, industry, level)
        rgba = np.asarray(sprite.convert("RGBA"), dtype=np.float32)
        alpha = rgba[..., 3] / 255.0
        luma = 0.299 * rgba[..., 0] + 0.587 * rgba[..., 1] + 0.114 * rgba[..., 2]
        fill = (luma > 100.0) & (alpha > 0.05)
        if not fill.any():
            out.append((0.0, 0.0))
            continue
        grown = Image.fromarray((fill * 255).astype(np.uint8), "L").filter(
            ImageFilter.MaxFilter(2 * M8_HALO_BAND_PX + 1)
        )
        band = (np.asarray(grown) > 0) & ~fill
        weight = alpha[band]
        if not band.any() or weight.sum() <= 0:
            out.append((0.0, 0.0))
            continue
        out.append((float(weight.mean()), float((luma[band] * weight).sum() / weight.sum())))
    return tuple(out)


def m8_instances(count: int) -> int:
    """How many words are drawn for `count` phrases: each once, and, when there are enough of them
    for a phrase not to meet its own first showing (it lives M8_LIFE_MS, a word comes every
    M8_STEP_MS), each twice, up to M8_MAX_INSTANCES; so a long overlay keeps words on screen."""
    if count * M8_STEP_MS < M8_LIFE_MS:
        return count
    return min(2 * count, M8_MAX_INSTANCES)


def _draw_m8(request: LookRequest) -> Drawing:
    opts = _opts(request)
    text = " ".join(request.lines).strip()
    scale = m8_scale(request)
    parts: list[Part] = []
    phrases = m8_phrases(text)
    for order in range(m8_instances(len(phrases))):
        slot = order % len(phrases)  # the second round comes back to the same places
        phrase = phrases[slot]
        if slot in opts.dropped:  # no halo makes this word readable on the picture: not drawn
            continue
        halo = opts.scrims[slot] if slot < len(opts.scrims) else 0
        sprite, box = _m8_sprite(phrase, slot, opts.industry, halo)
        dx, dy = M8_SLOTS[slot]
        # the ink (not the padded picture) sits on the slot
        cx = dx * scale - ((box[0] + box[2]) / 2 - sprite.width / 2)
        cy = dy * scale - ((box[1] + box[3]) / 2 - sprite.height / 2)
        meta: Meta = (("slot", float(slot)), ("rise", float(M8_RISES[slot])))
        parts.append(Part(sprite, cx, cy, "word", order, meta))
    return _compose(parts)


# ---- m12 ---------------------------------------------------------------------------------------
M12_MASK = (704, 552)  # the demo's cloud canvas
M12_BODY = (124, 131, 578, 424)  # its central ellipse
M12_LOBES = (
    (158, 295, 82, 82), (215, 211, 86, 84), (333, 183, 119, 107), (448, 187, 66, 69),
    (512, 256, 97, 95), (554, 319, 73, 69), (465, 353, 105, 86), (351, 386, 83, 72),
    (234, 338, 107, 92),
)  # fmt: skip
M12_CENTRE = (352, 276)  # the middle of that canvas
M12_DOTS = ((666, 743, 12), (727, 710, 20), (769, 652, 30))  # the demo's frame x, y, radius
M12_CLOUD_AT = (707, 418)  # where the demo's cloud centre is, to take the dots' offsets from
M12_ANCHOR = (13, 157)  # the cloud unfurls from this far under its centre (px at scale 1)
M12_INSET_SIZE = (368, 339)
M12_INSET_AT = (345 - M12_CENTRE[0], 266 - M12_CENTRE[1])  # the picture's centre from the cloud's
M12_FEATHER = 14  # px of the soft rim of the picture
M12_PAD = 44  # room round the cloud for its shadow
CLOUD_FOOD = ((250, 244, 232), (43, 24, 16), 0.33)  # #FAF4E8, shadow #2B1810 33 %
CLOUD_GENERAL = ((247, 248, 250), (20, 25, 35), 0.32)  # #F7F8FA, shadow #141923 32 %


def _cream(mask: Image.Image, industry: str, k: float) -> Image.Image:
    """A cream body with a soft rim and the warm (or neutral) shadow, cloud and dots alike."""
    skin_rgb, shadow_rgb, shadow_alpha = CLOUD_FOOD if industry == INDUSTRY_FOOD else CLOUD_GENERAL
    layer = Image.new("RGBA", mask.size, (*shadow_rgb, 0))
    shadow = ImageChops.offset(mask, 0, round(8 * k)).filter(ImageFilter.GaussianBlur(18 * k))
    layer.putalpha(shadow.point(lambda p: round(p * shadow_alpha)))
    skin = Image.new("RGBA", mask.size, (*skin_rgb, 0))
    skin.putalpha(mask.filter(ImageFilter.GaussianBlur(2.4 * k)))
    layer.alpha_composite(skin)
    return layer


def _cloud_mask(k: float, mirrored: bool) -> Image.Image:
    ss = 3
    big = Image.new("L", (round(M12_MASK[0] * k * ss), round(M12_MASK[1] * k * ss)), 0)
    draw = ImageDraw.Draw(big)
    f = k * ss
    draw.ellipse(tuple(v * f for v in M12_BODY), fill=255)
    for x, y, rx, ry in M12_LOBES:
        draw.ellipse(((x - rx) * f, (y - ry) * f, (x + rx) * f, (y + ry) * f), fill=255)
    mask = big.resize((round(M12_MASK[0] * k), round(M12_MASK[1] * k)), Image.Resampling.LANCZOS)
    return ImageOps.mirror(mask) if mirrored else mask


def inset_picture(path: str, k: float) -> Image.Image:
    """The picture for the cloud: cut to the cloud's aspect, a little brighter and richer, its rim
    feathered over M12_FEATHER px so it melts into the cream (no rectangle corners)."""
    with Image.open(path) as source:
        photo = source.convert("RGB")
    width, height = round(M12_INSET_SIZE[0] * k), round(M12_INSET_SIZE[1] * k)
    cover = max(width / photo.width, height / photo.height)
    photo = photo.resize(
        (max(width, round(photo.width * cover)), max(height, round(photo.height * cover))),
        Image.Resampling.LANCZOS,
    )
    left, top = (photo.width - width) // 2, (photo.height - height) // 2
    photo = photo.crop((left, top, left + width, top + height))
    photo = ImageEnhance.Color(ImageEnhance.Brightness(photo).enhance(1.09)).enhance(1.08)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    rx, ry = width / 2, height / 2
    radial = np.sqrt(((xx + 0.5 - rx) / rx) ** 2 + ((yy + 0.5 - ry) / ry) ** 2)
    inside = (1.0 - radial) * min(rx, ry)  # px from the edge of the ellipse, going in
    t = np.clip(inside / (M12_FEATHER * k), 0.0, 1.0)
    alpha = (t * t * (3 - 2 * t) * 255).astype(np.uint8)
    out = photo.convert("RGBA")
    out.putalpha(Image.fromarray(alpha, "L"))
    return out


def _draw_m12(request: LookRequest) -> Drawing:
    opts = _opts(request)
    k = (request.max_size or DEFAULT_SIZE[M12]) / DEFAULT_SIZE[M12]
    mirrored = opts.align == "left"
    sign = -1.0 if mirrored else 1.0
    mask = ImageOps.expand(_cloud_mask(k, mirrored), border=round(M12_PAD * k), fill=0)
    cloud = _cream(mask, opts.industry, k)
    inset_dx, inset_dy = M12_INSET_AT[0] * k * sign, M12_INSET_AT[1] * k
    if opts.inset:
        picture = inset_picture(opts.inset, k)
        cloud.alpha_composite(
            picture,
            (
                round(cloud.width / 2 + inset_dx - picture.width / 2),
                round(cloud.height / 2 + inset_dy - picture.height / 2),
            ),
        )
    parts: list[Part] = []
    for j, (x, y, r) in enumerate(M12_DOTS):
        side = round(2 * (r * k + M12_PAD * k))
        big = Image.new("L", (side * 3, side * 3), 0)
        radius = r * k * 3
        ImageDraw.Draw(big).ellipse(
            (side * 1.5 - radius, side * 1.5 - radius, side * 1.5 + radius, side * 1.5 + radius),
            fill=255,
        )
        dot = _cream(big.resize((side, side), Image.Resampling.LANCZOS), opts.industry, k)
        dx = (x - M12_CLOUD_AT[0]) * k * sign
        dy = (y - M12_CLOUD_AT[1]) * k
        parts.append(Part(dot, dx, dy, "dot", j, (("r", r * k), ("j", float(j)))))
    anchor: Meta = (("ax", M12_ANCHOR[0] * k * sign), ("ay", M12_ANCHOR[1] * k))
    parts.append(Part(cloud, 0.0, 0.0, "cloud", len(M12_DOTS), anchor))
    return _compose(parts)


# ---- the table the drawer hook reads -----------------------------------------------------------
DRAWERS_B = {M6: _draw_m6, M8: _draw_m8, M12: _draw_m12}


@lru_cache(maxsize=16)
def inset_luma_p75(path: str, mtime_ns: int, size: int) -> float:
    with Image.open(path) as source:
        small = source.convert("L").resize((96, 96), Image.Resampling.BILINEAR)
    return float(np.percentile(np.asarray(small, dtype=np.float32), 75))


def inset_file_problem(path: str, limits: Thresholds | None = None) -> str | None:
    """Why the file cannot be the picture of a cloud (None: it can): unreadable, or too dark."""
    floor = (limits or DEFAULT_THRESHOLDS).m12_inset_min_luma
    try:
        stat = Path(path).stat()
        luma = inset_luma_p75(path, stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError) as exc:
        return f"the file cannot be read ({exc.__class__.__name__})"
    if luma < floor:
        return f"the picture is too dark (luma p75 {luma:.0f}, at least {floor:g})"
    return None
