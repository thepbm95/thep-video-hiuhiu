"""The words of the cut-out looks, drawn as pictures (Pillow) at the studio's reference frame
(1080 x 1920): the filter graph scales them to the render and moves them.

Food keeps the approved look of the demos (Baloo 2, cream and warm brown); general reads the
industry profile (Be Vietnam Pro Bold and SemiBold only, a cool ink and white: decision 1,
the design notes). A word with a dot below a capital (Ị, Ạ) is always set in Be Vietnam Pro:
Baloo 2 draws that dot so that it reads as an exclamation mark.
"""

import io
import unicodedata
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from vian_studio.rendering.font_packs import font_file, load_face

RGB = tuple[int, int, int]
DOT_BELOW = "\N{COMBINING DOT BELOW}"
SS = 2  # supersampling
REF_W, REF_H = 1080, 1920
SAFE_X = (60, 1020)  # the safe zone of the new looks (decision 3)
SAFE_Y = (200, 1500)
DEFAULT_INDUSTRY = "food"


@dataclass(frozen=True)
class SegPalette:
    top: RGB  # the headline's colour at the top ...
    bottom: RGB  # ... and at the bottom
    stroke: tuple[int, int, int, int]
    shadow: RGB
    pill: RGB  # the label's paper
    pill_text: RGB
    note: RGB  # the hand note under the label
    paper: RGB  # the sticker's border
    paper_edge: RGB
    paper_shadow: RGB
    backdrop_tint: RGB  # the dimmed scene behind the sticker


PALETTES: dict[str, SegPalette] = {
    # food: cream and warm brown, as in the approved demos of styles 4 and 5
    "food": SegPalette(
        top=(255, 253, 248),
        bottom=(242, 228, 202),
        stroke=(59, 34, 27, 195),
        shadow=(42, 24, 18),
        pill=(250, 243, 230),
        pill_text=(110, 69, 59),
        note=(252, 232, 162),
        paper=(250, 244, 232),
        paper_edge=(234, 224, 206),
        paper_shadow=(24, 12, 8),
        backdrop_tint=(45, 27, 21),
    ),
    # general: the design's cool ink (#1C2230 line, #0D111A shadow) and porcelain white (#F7F8FA)
    "general": SegPalette(
        top=(255, 255, 255),
        bottom=(215, 223, 236),
        stroke=(28, 34, 48, 205),
        shadow=(13, 17, 26),
        pill=(247, 248, 250),
        pill_text=(28, 34, 48),
        note=(232, 237, 245),
        paper=(247, 248, 250),
        paper_edge=(228, 232, 240),
        paper_shadow=(13, 17, 26),
        backdrop_tint=(20, 25, 36),
    ),
}


def palette_for(industry: str | None) -> SegPalette:
    return PALETTES.get(industry or DEFAULT_INDUSTRY, PALETTES[DEFAULT_INDUSTRY])


def normalise(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join(text.split()))


def has_dot_below_capital(text: str) -> bool:
    return any(
        char.isupper() and DOT_BELOW in unicodedata.normalize("NFD", char)
        for char in unicodedata.normalize("NFC", text)
    )


def _headline_face(text: str, industry: str | None, size: int) -> ImageFont.FreeTypeFont:
    if (industry or DEFAULT_INDUSTRY) == "food" and not has_dot_below_capital(text):
        return load_face(font_file("Baloo2[wght].ttf"), size, {"weight": 800})
    return ImageFont.truetype(str(font_file("BeVietnamPro-Bold.ttf")), size)


def _sub_face(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(font_file("BeVietnamPro-SemiBold.ttf")), size)


def _ink_box(font: ImageFont.FreeTypeFont, text: str, stroke: int) -> tuple[int, int, int, int]:
    probe = Image.new("L", (8, 8))
    box = ImageDraw.Draw(probe).textbbox((0, 0), text, font=font, stroke_width=stroke)
    return int(box[0]), int(box[1]), int(box[2]), int(box[3])


def stroke_widths(size: int) -> tuple[int, int]:
    """(embolden, outline) in px at 1x for a headline of this font size: the letters are made
    heavier by `embolden` (a stroke in the fill's own colour: Be Vietnam Pro has no heavier cut) and
    wrapped in a dark outline `outline` wide, as in the approved demo of style 5."""
    return max(1, round(size * 0.022)), max(2, round(size * 0.016))


def headline_width(text: str, industry: str | None, size: int) -> int:
    """The width in px (at 1x) of the word's ink (heavier letters and outline included)."""
    embolden, outline = stroke_widths(size)
    face = _headline_face(text, industry, size * SS)
    left, _, right, _ = _ink_box(face, text, (embolden + outline) * SS)
    return int(np.ceil((right - left) / SS))


def fit_headline_size(
    text: str, industry: str | None, max_width: int, max_size: int, min_size: int
) -> int:
    """The largest font size (px at 1x) whose word is at most `max_width` wide, between
    `min_size` and `max_size`; `min_size` when even that is too wide (the caller refuses it)."""
    size = max_size
    while size > min_size and headline_width(text, industry, size) > max_width:
        size -= 2
    return max(min_size, size)


def _gradient(width: int, height: int, top: RGB, bottom: RGB, y0: int, y1: int) -> np.ndarray:
    ramp = np.clip((np.arange(height, dtype=np.float32) - y0) / max(1, y1 - y0), 0.0, 1.0)[:, None]
    rows = np.stack([top[c] * (1 - ramp) + bottom[c] * ramp for c in range(3)], axis=2)
    return np.broadcast_to(rows, (height, width, 3))


def _down(sprite: Image.Image) -> Image.Image:
    return sprite.resize(
        (max(1, sprite.width // SS), max(1, sprite.height // SS)), Image.Resampling.LANCZOS
    )


def headline_sprite(text: str, industry: str | None, size: int) -> Image.Image:
    """The headline: the word in heavy letters (vertical gradient), a dark outline and a soft
    shadow, on a transparent picture with room round it. Size and positions are at 1x."""
    palette = palette_for(industry)
    embolden, outline = stroke_widths(size)
    font = _headline_face(text, industry, size * SS)
    pad = int(size * SS * 0.6)
    left, top, right, bottom = _ink_box(font, text, (embolden + outline) * SS)
    width, height = right - left + 2 * pad, bottom - top + 2 * pad
    origin = (pad - left, pad - top)
    letters = Image.new("L", (width, height), 0)
    ImageDraw.Draw(letters).text(
        origin, text, font=font, fill=255, stroke_width=embolden * SS, stroke_fill=255
    )
    ink = _gradient(width, height, palette.top, palette.bottom, pad, pad + (bottom - top))
    sprite = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shadow = Image.new("RGBA", (width, height), (*palette.shadow, 0))
    shadow.putalpha(letters.point(lambda p: int(p * 0.72)))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=14 * SS))
    sprite.alpha_composite(shadow, dest=(0, 8 * SS))
    edge = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ImageDraw.Draw(edge).text(
        origin,
        text,
        font=font,
        fill=palette.stroke,
        stroke_width=(embolden + outline) * SS,
        stroke_fill=palette.stroke,
    )
    sprite.alpha_composite(edge)
    sprite.alpha_composite(
        Image.fromarray(np.dstack([ink.astype(np.uint8), np.asarray(letters)]), "RGBA")
    )
    return _down(sprite)


def headline_letter_boxes(
    text: str, industry: str | None, size: int
) -> list[tuple[str, tuple[float, float, float, float]]]:
    """The box of every letter (not the spaces) of the headline, in the pixels of the picture
    `headline_sprite` draws for the same arguments (1x). A letter's box is its glyph's, which
    already holds its marks: Ị is the I and its dot, Ẩ the A and its circumflex and hook."""
    embolden, outline = stroke_widths(size)
    font = _headline_face(text, industry, size * SS)
    pad = int(size * SS * 0.6)
    left, top, _, _ = _ink_box(font, text, (embolden + outline) * SS)
    origin = (pad - left, pad - top)
    boxes: list[tuple[str, tuple[float, float, float, float]]] = []
    for index, char in enumerate(text):
        if char.isspace():
            continue
        start = font.getlength(text[: index + 1]) - font.getlength(char)
        g_left, g_top, g_right, g_bottom = font.getbbox(char)
        boxes.append(
            (
                char,
                (
                    (origin[0] + start + g_left) / SS,
                    (origin[1] + g_top) / SS,
                    (origin[0] + start + g_right) / SS,
                    (origin[1] + g_bottom) / SS,
                ),
            )
        )
    return boxes


def fit_pill_size(
    text: str, industry: str | None, max_width: int, max_size: int, min_size: int
) -> int:
    """The largest label font size (px at 1x) whose pill is at most `max_width` wide."""
    size = max_size
    while size > min_size:
        face = _headline_face(text, industry, size * SS)
        left, _, right, _ = _ink_box(face, text, 0)
        if (right - left) / SS + 2.2 * 0.55 * size + 40 <= max_width:
            break
        size -= 2
    return size


def pill_sprite(text: str, industry: str | None, size: int, *, rotate: float = 0.0) -> Image.Image:
    """A paper label with the text on it, a soft shadow under it and no white outline."""
    palette = palette_for(industry)
    font = _headline_face(text, industry, size * SS)
    pad_x, pad_y = int(size * SS * 0.55), int(size * SS * 0.45)
    left, top, right, bottom = _ink_box(font, text, 0)
    width, height = right - left + 2 * pad_x, bottom - top + 2 * pad_y
    sprite = Image.new("RGBA", (width + 40 * SS, height + 50 * SS), (0, 0, 0, 0))
    box = (20 * SS, 10 * SS, 20 * SS + width, 10 * SS + height)
    radius = 24 * SS
    shade = Image.new("RGBA", sprite.size, (0, 0, 0, 0))
    ImageDraw.Draw(shade).rounded_rectangle(
        (box[0], box[1] + 9 * SS, box[2], box[3] + 9 * SS),
        radius=radius,
        fill=(*palette.shadow, 155),
    )
    sprite.alpha_composite(shade.filter(ImageFilter.GaussianBlur(radius=7 * SS)))
    draw = ImageDraw.Draw(sprite)
    draw.rounded_rectangle(box, radius=radius, fill=(*palette.pill, 250))
    draw.text(
        (box[0] + pad_x - left, box[1] + pad_y - top),
        text,
        font=font,
        fill=(*palette.pill_text, 255),
    )
    if abs(rotate) > 0.01:
        sprite = sprite.rotate(rotate, resample=Image.Resampling.BICUBIC, expand=True)
    return _down(sprite)


def note_sprite(text: str, industry: str | None, size: int, *, rotate: float = 0.0) -> Image.Image:
    """A short note written over the picture: SemiBold in the palette's note colour with a dark
    outline and shadow so that it reads on a bright dish as well."""
    palette = palette_for(industry)
    font = _sub_face(size * SS)
    pad = int(size * SS * 0.3)
    left, top, right, bottom = _ink_box(font, text, 3 * SS)
    width, height = right - left + 2 * pad, bottom - top + 2 * pad
    origin = (pad - left, pad - top)
    sprite = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).text(
        origin, text, font=font, fill=255, stroke_width=3 * SS, stroke_fill=255
    )
    shadow = Image.new("RGBA", (width, height), (*palette.shadow, 0))
    shadow.putalpha(mask.point(lambda p: int(p * 0.75)))
    sprite.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(radius=6 * SS)), dest=(0, 5 * SS))
    draw = ImageDraw.Draw(sprite)
    draw.text(
        origin,
        text,
        font=font,
        fill=palette.stroke,
        stroke_width=3 * SS,
        stroke_fill=palette.stroke,
    )
    draw.text(origin, text, font=font, fill=(*palette.note, 255))
    if abs(rotate) > 0.01:
        sprite = sprite.rotate(rotate, resample=Image.Resampling.BICUBIC, expand=True)
    return _down(sprite)


def png_bytes(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.save(out, format="PNG", compress_level=3)
    return out.getvalue()
