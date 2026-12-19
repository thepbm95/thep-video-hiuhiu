"""Word stack in reference pixels: a wide, staggered block with one or two big words.

The layout includes the whole entrance (rise and trailing copies) in the collision box."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from typing import TYPE_CHECKING

from PIL import ImageFont

from vian_studio.rendering.font_packs import font_file, load_face
from vian_studio.rendering.subtitles import (
    POSITION_ANCHORS,
    REF_HEIGHT,
    REF_WIDTH,
    SAFE_ZONE,
    STYLES,
    TextLayout,
    clean_text,
)

if TYPE_CHECKING:
    from vian_studio.planning.schemas import TextOverlay

FONT = "BeVietnamPro-Bold.ttf"
STEP_MS = 350
ENTER_MS = 250  # the rise and the trailing copies are gone after this
FADE_IN_MS = 90  # the word itself is fully opaque after this
HOLD_MS = 1100
TRAVEL = 56  # the word rises this far into its place
# (how far behind the word a copy starts, its opacity at the start): far and faint first
TRAILS = ((150, 0.30), (100, 0.45), (50, 0.65))
PAD = 16  # the least margin round the ink; `ink_pad` grows it with the outline of big words
GAP = 26  # between words of a row
ROW_GAP = 12
SHIFT = 90  # rows lean left and right by at least this much
WIDTH_TARGET = 0.78  # the block is at most this share of the frame width
MAX_INK_HEIGHT = 700
ACCENT = 1.64  # an emphasised word is this much bigger than the others (they keep >= 0.6x)
SIZE_CAP = 300
MIN_WORD_PX = 64  # the smallest word, in pixels of the 1080-wide frame; below it: no stack
# The placer shrinks a block that has no clear spot to these shares of the size it would have
# drawn at (not of the 300 px cap): the last, 0, is the floor MIN_WORD_PX itself.
SHRINK_STEPS = (1.0, 0.85, 0.72, 0.6, 0.5, 0.42, 0.0)


@dataclass(frozen=True)
class StackWord:
    text: str
    size: int
    x: int
    baseline: int
    accent: bool


@dataclass(frozen=True)
class Stack:
    layout: TextLayout
    words: tuple[StackWord, ...]
    motion: float = 1.0  # how much of the full rise and trailing distance a small block keeps
    full_size: int = 0  # the size of a normal word with no shrink; `layout.font_size` is smaller
    # when the block was shrunk (0: not known)

    @property
    def ratio(self) -> float:
        """The share of its full size this block is drawn at."""
        return self.layout.font_size / self.full_size if self.full_size else 1.0


@dataclass(frozen=True)
class _Shape:
    """A block with no position: what is measured once and moved around by the placer."""

    size: int  # a normal word's size
    lines: tuple[str, ...]
    words: tuple[StackWord, ...]
    width: int
    height: int
    motion: float
    sizes: tuple[int, ...]
    pad: int


@lru_cache(maxsize=256)
def _face(size: int) -> ImageFont.FreeTypeFont:
    return load_face(font_file(FONT), size)


@lru_cache(maxsize=16384)
def _ink(text: str, size: int) -> tuple[int, int, int, int]:
    return tuple(round(v) for v in _face(size).getbbox(text, anchor="ls"))  # type: ignore[return-value]


def ink_pad(biggest: int) -> int:
    """Room the outline, the shadow side and the rounding need round the ink of a word of
    `biggest` px, at any render scale: the outline is max(4, size/26) px in the picture drawn
    (so up to twice as much in 1080x1920 pixels in a half-size preview), plus a few for rounding."""
    outline = max(4, round(biggest / 26), 2 * max(4, round(biggest / 52)))
    return max(PAD, outline + 4)


def _shadow(biggest: int) -> int:
    """How far the shadow of a word of `biggest` px reaches below it, at any render scale."""
    return max(4, round(biggest / 22), 2 * max(4, round(biggest / 44)))


def accents(words: tuple[str, ...], phrase: str | None) -> tuple[bool, ...]:
    """Which words are big: only the words of the script's phrase (one or two, whole words in
    order), and never all of them. No phrase, a phrase that does not match or one that covers the
    whole sentence: no word is emphasised."""
    flags = [False] * len(words)
    target = tuple(clean_text(phrase).split()) if phrase else ()
    if 0 < len(target) <= min(2, len(words) - 1):
        for i in range(len(words) - len(target) + 1):
            if words[i : i + len(target)] == target:
                flags[i : i + len(target)] = [True] * len(target)
                break
    return tuple(flags)


def _words_of(overlay: "TextOverlay") -> tuple[str, ...] | None:
    """The words of a stack, or None when this overlay is not drawn as one (not the style, a
    turned text, or no 1-8 words): it is drawn as fade."""
    placement = overlay.placement
    if overlay.animation != "stack_ghost" or (placement and placement.rotation):
        return None
    words = tuple(clean_text(overlay.text).split())
    return words if 1 <= len(words) <= 8 else None


def fits_slot(overlay: "TextOverlay") -> bool:
    """Whether the slot is long enough for the words to enter one after the other and be read."""
    words = _words_of(overlay)
    return words is not None and (
        overlay.end_ms - overlay.start_ms >= (len(words) - 1) * STEP_MS + ENTER_MS + HOLD_MS
    )


def stack_for(overlay: "TextOverlay", shrink: float = 1.0) -> Stack | None:
    """None uses the normal reveal fallback for unsuitable slots and turned text.

    `shrink` (SHRINK_STEPS): the share of the size the block would otherwise have, never below
    MIN_WORD_PX (0 = exactly that floor); a block that cannot get smaller still returns."""
    words = _words_of(overlay)
    if words is None or not fits_slot(overlay):
        return None
    placement = overlay.placement
    style = STYLES[overlay.style]
    anchor, y = POSITION_ANCHORS.get(overlay.position or "", (style.anchor, style.y))
    cx, scale = REF_WIDTH / 2, 1.0
    if placement:
        anchor, y = "center", round(placement.y * REF_HEIGHT)
        cx, scale = placement.x * REF_WIDTH, placement.scale
    flags = accents(words, overlay.highlight_text)
    cap = round(SIZE_CAP * scale)
    full = _shape(words, flags, cap)
    if full is None:
        return None
    smaller = full
    if shrink < 1.0:
        found = _shape(words, flags, min(full.size, max(MIN_WORD_PX, round(full.size * shrink))))
        if found is None:
            return None
        smaller = found
    return _placed(smaller, full.size, overlay.style, anchor, y, cx)


def shrunk(overlay: "TextOverlay", factor: float) -> "TextOverlay | None":
    """`overlay` as the renderer will draw it at `factor` (SHRINK_STEPS) of the size it has now:
    the same text with a placement scale that caps the block at that size. 1 or more: unchanged.
    None when it is not drawn as a stack at all."""
    from vian_studio.planning.schemas import Placement  # local: schemas imports rendering

    full = stack_for(overlay)
    if full is None:
        return None
    if factor >= 1.0:
        return overlay
    target = max(MIN_WORD_PX, round(full.full_size * factor))
    base = overlay.placement or Placement(x=0.5, y=0.5)
    return overlay.model_copy(
        update={"placement": base.model_copy(update={"scale": target / SIZE_CAP})}
    )


def _splits(count: int, rows: int) -> list[tuple[int, ...]]:
    """Every way to cut `count` words into `rows` rows, fewest one-word rows first."""
    out = [
        (0, *cuts, count)
        for cuts in combinations(range(1, count), rows - 1)
        if all(b > a for a, b in zip((0, *cuts), (*cuts, count), strict=True))
    ]
    singles = [sum(1 for a, b in zip(s, s[1:], strict=False) if b - a == 1) for s in out]
    best = min(singles, default=0)
    return [s for s, n in zip(out, singles, strict=True) if n == best]


def _fit(
    words: tuple[str, ...], flags: tuple[bool, ...], rows: int, cap: int
) -> tuple[int, tuple[int, ...], list[int], list[tuple[int, int, int, int]]] | None:
    """The biggest base size (at most `cap`) at which some split of `rows` rows fits the width
    of a block. A word never gets smaller than MIN_WORD_PX. The fit only gets easier as the size
    falls, so the size is found by halving, not by trying every one."""
    count = len(words)
    splits = _splits(count, rows)
    avail = min(REF_WIDTH - SAFE_ZONE.left - SAFE_ZONE.right, round(WIDTH_TARGET * REF_WIDTH))
    sizes = [*range(cap, MIN_WORD_PX, -4), MIN_WORD_PX] if cap > MIN_WORD_PX else [MIN_WORD_PX]

    def attempt(
        size: int,
    ) -> tuple[int, tuple[int, ...], list[int], list[tuple[int, int, int, int]]] | None:
        biggest = [round(size * ACCENT) if flags[i] else size for i in range(count)]
        ink = [_ink(w, s) for w, s in zip(words, biggest, strict=True)]
        widths = [right - left for left, _, right, _ in ink]
        limit = avail - 2 * ink_pad(max(biggest))

        def lengths(split: tuple[int, ...]) -> list[int]:
            return [
                sum(widths[a:b]) + GAP * (b - a - 1) for a, b in zip(split, split[1:], strict=False)
            ]

        def height(split: tuple[int, ...]) -> int:
            spans = [
                max(box[3] for box in ink[a:b]) - min(box[1] for box in ink[a:b])
                for a, b in zip(split, split[1:], strict=False)
            ]
            return sum(spans) + ROW_GAP * (len(spans) - 1)

        fits = [
            s
            for s in splits
            if max(lengths(s)) + (SHIFT if rows > 1 else 0) <= limit and height(s) <= MAX_INK_HEIGHT
        ]
        if not fits:
            return None
        best = min(fits, key=lambda s: max(lengths(s)) - min(lengths(s)))
        return size, best, widths, ink

    low, high = 0, len(sizes) - 1  # sizes fall: find the first index that fits
    if attempt(sizes[high]) is None:
        return None
    while low < high:
        middle = (low + high) // 2
        if attempt(sizes[middle]) is not None:
            high = middle
        else:
            low = middle + 1
    return attempt(sizes[low])


@lru_cache(maxsize=256)
def _shape(words: tuple[str, ...], flags: tuple[bool, ...], cap: int) -> _Shape | None:
    """The block of `words` at the biggest size up to `cap` that fits the frame, or None."""
    count = len(words)
    zone = SAFE_ZONE
    base_rows = 1 if count == 1 else max(2, -(-count // 3))
    found = None
    for rows in (base_rows, base_rows + 1):
        if rows > count:
            break
        found = _fit(words, flags, rows, cap)
        if found and found[0] >= 80:
            break
    if found is None:
        return None
    size, best, widths, ink = found
    sizes = [round(size * ACCENT) if flags[i] else size for i in range(count)]
    pad = ink_pad(max(sizes))
    spans = list(zip(best, best[1:], strict=False))
    lengths = [sum(widths[a:b]) + GAP * (b - a - 1) for a, b in spans]
    block = max(lengths) + (SHIFT if len(spans) > 1 else 0)
    lines = []
    placed = []
    cursor = pad
    for row, (a, b) in enumerate(spans):
        lines.append(" ".join(words[a:b]))
        # even rows lean left, odd rows lean right: a block, not a column
        x = -block // 2 if row % 2 == 0 else block // 2 - lengths[row]
        baseline = cursor - min(box[1] for box in ink[a:b])
        for i in range(a, b):
            placed.append(StackWord(words[i], sizes[i], x - ink[i][0], baseline, flags[i]))
            x += widths[i] + GAP
        cursor = baseline + max(box[3] for box in ink[a:b]) + ROW_GAP
    motion = min(1.0, max(0.6, size / SIZE_CAP))
    height = cursor - ROW_GAP + pad + _shadow(max(sizes)) + round(motion * (TRAVEL + TRAILS[0][0]))
    if height > REF_HEIGHT - zone.bottom - zone.top:
        return None
    return _Shape(
        size, tuple(lines), tuple(placed), block + 2 * pad, height, motion, tuple(sizes), pad
    )


def _placed(shape: _Shape, full_size: int, style: str, anchor: str, y: int, cx: float) -> Stack:
    """`shape` at the position asked for, moved in until it lies in the safe zone."""
    zone = SAFE_ZONE
    width, height = shape.width, shape.height
    left = min(max(round(cx - width / 2), zone.left), REF_WIDTH - zone.right - width)
    top = y - {"bottom": height, "center": height // 2, "top": 0}[anchor]
    top = min(max(top, zone.top), REF_HEIGHT - zone.bottom - height)
    layout = TextLayout(
        style,
        shape.lines,
        min(shape.sizes),
        width,
        height,
        left,
        top,
        (),
        anchor,
        center_x=left + width // 2,
    )
    return Stack(layout, shape.words, shape.motion, full_size)
