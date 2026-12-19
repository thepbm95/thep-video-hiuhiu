"""Style 4 of the new text looks: the picture stops on one frame, the dish is cut out of it and
wrapped in a paper-sticker border, the rest of the frame is dimmed and blurred, a label and a short
note come in beside it, and the clip plays on (the approved demo script, made
general: nothing is placed by hand).

The clip keeps its length: it plays live to the freeze moment, the frozen frame is held, and the
live picture goes on from the same moment of the source, so the clip reads that much less of its
scene (its own sound is dropped, as for a re-timed clip).

Only ONE frame goes through the model: that is why this look is cheap (rendering/segmentation.py).
The border is the cut-out grown by BORDER_PX (distance field of the smoothed mask) with a slow
hand-cut wobble, paper colour by industry (rendering/seg_text.py), a soft shadow under it.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from vian_studio.media.ffmpeg import IMAGE_INPUT_ARGS
from vian_studio.rendering import seg_text
from vian_studio.rendering.seg_text import REF_H, REF_W, SAFE_X, SAFE_Y, palette_for
from vian_studio.rendering.thresholds import DEFAULT, SegThresholds

STYLE_ID = "sticker"
BoxPx = tuple[int, int, int, int]  # left, top, right, bottom in the reference frame

# --- text limits

# --- time line (ms from the clip's start)
POP_S = 0.38  # the sticker springs out in this time
BLUR_IN_S = 0.30  # the dimmed picture comes in under it
LABEL_AT_S = 0.28
NOTE_AT_S = 0.62
SLIDE_PX = 26

# --- the sticker
BORDER_PX = 20
WOBBLE_PX = 3.5
SHADOW_DY = 16
SHADOW_BLUR = 22
SHADOW_STRENGTH = 0.72
END_ZOOM = 0.085  # the sticker ends this much bigger
MARGIN_SHARE = 0.16  # canvas room round the sticker for the zoom and the shadow
LABEL_SIZE = 78  # a label a phone reader can take in (the demo's 56 was small); fitted to the width
NOTE_SIZE = 64
ARROW_ROOM = 170  # the label is lifted this far off the sticker so an arrow has room to run
ARROW_WIDTH = 7
DOODLE_AT_S = 0.5
STAR_RADII = (30, 17)
GAP_PX = 26
NOTE_TUCK_PX = 14  # the note lies this far over the paper's edge, as if written across it


@dataclass(frozen=True)
class StickerArt:
    sprite: Image.Image  # RGBA: shadow, paper, cut-out; the canvas has room all round
    origin: tuple[int, int]  # where the canvas' top left is in the reference frame (may be < 0)
    pivot: tuple[float, float]  # the object's centre, in canvas pixels
    paper: BoxPx  # the paper's box in the reference frame (no shadow)
    paper_mask: np.ndarray | None = field(default=None, compare=False, repr=False)  # frame size


def timing(
    length_ms: int,
    at_ms: int | None,
    until_ms: int | None,
    limits: SegThresholds = DEFAULT,
) -> tuple[int, int] | str:
    """(freeze at ms, hold ms) or why not (code first). Unless the caller gives them, the freeze is
    at about a quarter of the clip and the hold fills the clip less the live picture at its end."""
    if length_ms < limits.sticker_min_clip_ms:
        return f"clip_too_short: clip {length_ms} ms, cần ít nhất {limits.sticker_min_clip_ms} ms"
    before = limits.sticker_min_live_before_ms
    at = (
        at_ms
        if at_ms is not None
        else min(
            max(round(length_ms * limits.sticker_default_freeze_share), before),
            limits.sticker_default_freeze_max_ms,
        )
    )
    hold = (
        until_ms - at
        if until_ms is not None
        else min(limits.sticker_max_hold_ms, length_ms - at - limits.sticker_default_live_after_ms)
    )
    if hold > limits.sticker_max_hold_ms:  # the ceiling holds for a hold the caller names too
        return f"hold_too_long: giữ hình {hold} ms, tối đa {limits.sticker_max_hold_ms} ms"
    if at < before:
        return f"freeze_too_early: dừng hình ở {at} ms, cần sau {before} ms"
    if hold < limits.sticker_min_hold_ms:
        return f"hold_too_short: giữ hình {hold} ms, cần ít nhất {limits.sticker_min_hold_ms} ms"
    after = limits.sticker_min_live_after_ms
    if length_ms - at - hold < after:
        return f"no_live_after: sau khi giữ còn {length_ms - at - hold} ms, cần {after} ms"
    return at, hold


def text_problem(
    text: str | None, note: str | None = None, limits: SegThresholds = DEFAULT
) -> str | None:
    """Why the words cannot be printed (missing, too long), or None. The code never writes words
    of its own: a missing label blocks the look (k4_no_words)."""
    if text is None or not text.strip():
        return "k4_no_words: thiếu chữ cho nhãn (planner/AI phải đưa vào, code không tự đặt)"
    if len(seg_text.normalise(text)) > limits.sticker_max_label_chars:
        return f"text_too_long: nhãn quá {limits.sticker_max_label_chars} ký tự"
    if note is not None and len(seg_text.normalise(note)) > limits.sticker_max_note_chars:
        return f"text_too_long: ghi chú quá {limits.sticker_max_note_chars} ký tự"
    return None


def object_problem(mask: np.ndarray, limits: SegThresholds = DEFAULT) -> str | None:
    """Why the cut-out is no sticker (nothing found, too small, or the whole frame), or None."""
    share = float((mask > 127).mean())
    if share < limits.sticker_min_object_share:
        return (
            f"object_too_small: vật chỉ chiếm {share:.0%} khung, "
            f"cần ít nhất {limits.sticker_min_object_share:.0%}"
        )
    if share > limits.sticker_max_object_share:
        return f"object_too_big: vật chiếm {share:.0%} khung, không tách được viền"
    return None


# ---------------------------------------------------------------------- the sticker
def _low_noise(height: int, width: int, seed: int) -> np.ndarray:
    import cv2

    rng = np.random.default_rng(seed)
    coarse = rng.normal(0.0, 1.0, (max(2, height // 48), max(2, width // 48))).astype(np.float32)
    field = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
    return np.asarray(field / (np.abs(field).max() + 1e-6))


def build_sticker(
    frame: Image.Image, mask: np.ndarray, industry: str | None, *, seed: int = 42
) -> StickerArt:
    """The sticker of the object `mask` (uint8, frame size) cuts out of `frame`."""
    import cv2

    palette = palette_for(industry)
    height, width = mask.shape
    alpha = mask.astype(np.float32) / 255.0
    solid = (alpha > 0.45).astype(np.uint8)
    smooth = (cv2.GaussianBlur(solid.astype(np.float32), (0, 0), 6.5) > 0.45).astype(np.uint8)
    dist = cv2.distanceTransform((1 - smooth).astype(np.uint8), cv2.DIST_L2, 5)
    reach = BORDER_PX + WOBBLE_PX * _low_noise(height, width, seed)
    paper = np.clip(reach - dist + 0.5, 0.0, 1.0)
    edge = np.clip(1.0 - np.abs(reach - 1.0 - dist) / 1.4, 0.0, 1.0) * (paper > 0.5)
    rgba = np.zeros((height, width, 4), dtype=np.float32)
    rgba[..., :3] = np.array(palette.paper, np.float32)
    rgba[..., :3] = (
        rgba[..., :3] * (1 - edge[..., None])
        + np.array(palette.paper_edge, np.float32) * edge[..., None]
    )
    rgba[..., 3] = paper
    shade = cv2.GaussianBlur(paper * SHADOW_STRENGTH, (0, 0), SHADOW_BLUR)
    shade = np.roll(shade, SHADOW_DY, axis=0)
    shade[:SHADOW_DY] = 0
    out = np.zeros((height, width, 4), dtype=np.float32)
    out[..., :3] = np.array(palette.paper_shadow, np.float32)
    out[..., 3] = shade
    # paper over shadow, then the cut-out over the paper (straight-alpha "over")
    for layer_rgb, layer_a in (
        (rgba[..., :3], rgba[..., 3]),
        (np.asarray(frame.convert("RGB"), np.float32), alpha),
    ):
        total = layer_a + out[..., 3] * (1 - layer_a)
        safe = np.maximum(total, 1e-6)[..., None]
        out[..., :3] = (
            layer_rgb * layer_a[..., None] + out[..., :3] * out[..., 3:4] * (1 - layer_a[..., None])
        ) / safe
        out[..., 3] = total
    ys, xs = np.nonzero(solid)
    cx, cy = float(xs.mean()), float(ys.mean())
    ink_y, ink_x = np.nonzero(out[..., 3] > 0.01)
    x0, x1, y0, y1 = int(ink_x.min()), int(ink_x.max()) + 1, int(ink_y.min()), int(ink_y.max()) + 1
    margin_x, margin_y = round((x1 - x0) * MARGIN_SHARE), round((y1 - y0) * MARGIN_SHARE)
    pad = np.pad(
        out[max(0, y0) : y1, max(0, x0) : x1],
        ((margin_y, margin_y), (margin_x, margin_x), (0, 0)),
    )
    pad[..., 3] *= 255.0
    canvas = Image.fromarray(np.rint(np.clip(pad, 0, 255)).astype(np.uint8), "RGBA")
    px_ys, px_xs = np.nonzero(paper > 0.5)
    paper_box = (int(px_xs.min()), int(px_ys.min()), int(px_xs.max()) + 1, int(px_ys.max()) + 1)
    return StickerArt(
        canvas,
        (x0 - margin_x, y0 - margin_y),
        (cx - (x0 - margin_x), cy - (y0 - margin_y)),
        paper_box,
        (paper > 0.5).astype(np.uint8),
    )


# ---------------------------------------------------------------------- the words
def _grown(box: BoxPx, pivot: tuple[float, float], zoom: float, extra: int) -> BoxPx:
    left, top, right, bottom = box
    px, py = pivot
    return (
        round(px + (left - px) * zoom) - extra,
        round(py + (top - py) * zoom) - extra,
        round(px + (right - px) * zoom) + extra,
        round(py + (bottom - py) * zoom) + extra,
    )


def _hits(a: BoxPx, b: BoxPx) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def place_words(
    art: StickerArt,
    label: tuple[int, int],
    note: tuple[int, int] | None,
    avoid: Sequence[BoxPx] = (),
) -> tuple[tuple[int, int], tuple[int, int] | None, list[str]]:
    """Top-left corners (reference frame) of the label and of the note, and the problems. The
    label goes on the side of the sticker with more room (above, else below), centred and kept in
    the safe zone; the note on the other side, offset to the side with more room. Boxes of the
    scene's own text or faces (`avoid`) are kept off when a place allows it."""
    problems: list[str] = []
    centre = (art.pivot[0] + art.origin[0], art.pivot[1] + art.origin[1])
    grown = _grown(art.paper, centre, 1 + END_ZOOM, GAP_PX)
    room_above = grown[1] - SAFE_Y[0]
    room_below = SAFE_Y[1] - grown[3]
    above_first = room_above >= room_below

    snug = _grown(art.paper, centre, 1 + END_ZOOM, 0)  # the note may lie on the paper's edge

    def spot(size: tuple[int, int], above: bool, dx: int, tuck: int = 0) -> tuple[int, int]:
        x = min(max(round(REF_W / 2 - size[0] / 2 + dx), SAFE_X[0]), SAFE_X[1] - size[0])
        y = grown[1] - size[1] + tuck if above else grown[3] - tuck
        return x, min(max(y, SAFE_Y[0]), SAFE_Y[1] - size[1])

    def free(
        size: tuple[int, int], at: tuple[int, int], taken: Sequence[BoxPx], clear: BoxPx = grown
    ) -> bool:
        box = (at[0], at[1], at[0] + size[0], at[1] + size[1])
        return not any(_hits(box, other) for other in (*avoid, *taken, clear))

    taken: list[BoxPx] = []
    label_at: tuple[int, int] | None = None
    for above in (above_first, not above_first):
        for dx in (0, -120, 120):
            candidate = spot(label, above, dx)
            if free(label, candidate, taken):
                label_at = candidate
                break
        if label_at is not None:
            break
    if label_at is None:
        label_at = spot(label, above_first, 0)
        problems.append(
            "k4_label_no_room: nhãn không có chỗ trống ngoài vật, mặt và chữ in sẵn, "
            "trong vùng an toàn"
        )
    above_label = label_at[1] + label[1] / 2 < centre[1]
    for lift in (ARROW_ROOM, 120, 70):  # off the sticker, so that an arrow can run between them
        y = label_at[1] - lift if above_label else label_at[1] + lift
        if SAFE_Y[0] <= y <= SAFE_Y[1] - label[1] and free(label, (label_at[0], y), []):
            label_at = (label_at[0], y)
            break
    taken.append((label_at[0], label_at[1], label_at[0] + label[0], label_at[1] + label[1]))
    note_at: tuple[int, int] | None = None
    if note is not None:
        left_room = centre[0] - SAFE_X[0]
        right_room = SAFE_X[1] - centre[0]
        for above in (not above_first, above_first):
            for dx in (140, -140) if right_room >= left_room else (-140, 140):
                candidate = spot(note, above, dx, tuck=NOTE_TUCK_PX)
                if free(note, candidate, taken, snug):
                    note_at = candidate
                    break
            if note_at is not None:
                break
        if note_at is None:  # stacked on the label, above it or under it, a little to a side
            for row in (label_at[1] - note[1] - 8, label_at[1] + label[1] + 8):
                for dx in (0, 90, -90):
                    x = min(
                        max(label_at[0] + (label[0] - note[0]) // 2 + dx, SAFE_X[0]),
                        SAFE_X[1] - note[0],
                    )
                    candidate = (x, row)
                    if SAFE_Y[0] <= row <= SAFE_Y[1] - note[1] and free(
                        note, candidate, taken, snug
                    ):
                        note_at = candidate
                        break
                if note_at is not None:
                    break
        if note_at is None:
            problems.append("sticker_note_left_out: ghi chú không có chỗ trống, bỏ")
    return label_at, note_at, problems


# ---------------------------------------------------------------------- the hand drawing
Point = tuple[float, float]


def forbidden_mask(art: StickerArt, limits: SegThresholds = DEFAULT) -> np.ndarray:
    """Where a stroke must not go: the paper as it ends up (grown by the spring's zoom about the
    object's centre) and `sticker_arrow_clear_px` more (thresholds.py), in the reference frame."""
    import cv2

    if art.paper_mask is None:
        raise ValueError("the sticker has no paper mask")
    cx, cy = art.pivot[0] + art.origin[0], art.pivot[1] + art.origin[1]
    zoom = 1 + END_ZOOM
    matrix = np.array([[zoom, 0, cx - zoom * cx], [0, zoom, cy - zoom * cy]], np.float32)
    grown = cv2.warpAffine(art.paper_mask, matrix, (REF_W, REF_H), flags=cv2.INTER_NEAREST)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * limits.sticker_arrow_clear_px + 1,) * 2
    )
    return np.asarray(cv2.dilate(grown, kernel) > 0)


def _bezier(start: Point, control: Point, end: Point, count: int = 48) -> list[Point]:
    points = []
    for index in range(count + 1):
        t = index / count
        points.append(
            (
                (1 - t) ** 2 * start[0] + 2 * (1 - t) * t * control[0] + t**2 * end[0],
                (1 - t) ** 2 * start[1] + 2 * (1 - t) * t * control[1] + t**2 * end[1],
            )
        )
    return points


def _blocked(point: Point, forbidden: np.ndarray) -> bool:
    x, y = round(point[0]), round(point[1])
    if not (0 <= x < REF_W and 0 <= y < REF_H):
        return True
    return bool(forbidden[y, x])


def plan_arrow(
    label_box: BoxPx, centre: Point, forbidden: np.ndarray, limits: SegThresholds = DEFAULT
) -> list[Point] | None:
    """The curve (points, reference frame) of an arrow that leaves the label on the side facing the
    object and ends `sticker_arrow_clear_px` off the paper, never over it; None when there is no
    room (shorter than `sticker_arrow_min_len_px`) or no curve clears the object."""
    left, top, right, bottom = label_box
    above = (top + bottom) / 2 < centre[1]
    width = right - left
    toward = 1 if centre[0] >= (left + right) / 2 else -1
    start: Point = (
        (left + right) / 2 + toward * 0.2 * width,
        (bottom + 14) if above else (top - 14),
    )
    if _blocked(start, forbidden):
        return None
    dx, dy = centre[0] - start[0], centre[1] - start[1]
    length = float(np.hypot(dx, dy))
    if length < 1:
        return None
    ux, uy = dx / length, dy / length
    steps = int(length // 3)
    tip: Point | None = None
    for step in range(steps):
        probe = (start[0] + ux * 3 * step, start[1] + uy * 3 * step)
        if _blocked(probe, forbidden):
            back = max(0, step - 3)  # a few pixels short of the paper
            tip = (start[0] + ux * 3 * back, start[1] + uy * 3 * back)
            break
    if tip is None:
        return None
    reach = float(np.hypot(tip[0] - start[0], tip[1] - start[1]))
    if reach < limits.sticker_arrow_min_len_px:
        return None
    mid = ((start[0] + tip[0]) / 2, (start[1] + tip[1]) / 2)
    for bend in (0.22, -0.22, 0.1, -0.1, 0.0):
        control = (mid[0] - uy * bend * reach, mid[1] + ux * bend * reach)
        curve = _bezier(start, control, tip)
        if not any(_blocked(point, forbidden) for point in curve[:-1]):
            return curve
    return None


def _star(
    draw: ImageDraw.ImageDraw, at: Point, radius: float, fill: tuple[int, int, int], ss: int
) -> None:
    points = []
    for index in range(8):
        angle = -math.pi / 2 + index * math.pi / 4
        reach = radius * (1.0 if index % 2 == 0 else 0.3)
        points.append(
            ((at[0] + math.cos(angle) * reach) * ss, (at[1] + math.sin(angle) * reach) * ss)
        )
    draw.polygon(points, fill=(*fill, 255), outline=(250, 244, 230, 235))


def draw_doodle(
    art: StickerArt,
    arrow: list[Point] | None,
    stars: Sequence[tuple[Point, float]],
    industry: str | None,
) -> tuple[Image.Image, tuple[int, int]] | None:
    """The hand-drawn strokes as ONE picture and where its top left is in the reference frame: the
    arrow (a smooth curve with a two-wing head and a soft shadow) and the twinkling stars."""
    if not arrow and not stars:
        return None
    palette = palette_for(industry)
    ss = 2
    canvas = Image.new("RGBA", (REF_W * ss, REF_H * ss), (0, 0, 0, 0))
    shade = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ink = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    sd, idr = ImageDraw.Draw(shade), ImageDraw.Draw(ink)
    cream = (*palette.paper, 245)
    if arrow:
        line = [(x * ss, y * ss) for x, y in arrow]
        sd.line(
            [(x, y + 4 * ss) for x, y in line],
            fill=(*palette.paper_shadow, 150),
            width=(ARROW_WIDTH + 3) * ss,
            joint="curve",
        )
        idr.line(line, fill=cream, width=ARROW_WIDTH * ss, joint="curve")
        tip, back = arrow[-1], arrow[-7]
        heading = math.atan2(tip[1] - back[1], tip[0] - back[0])
        for turn in (math.radians(150), math.radians(-150)):
            wing = (tip[0] + math.cos(heading + turn) * 32, tip[1] + math.sin(heading + turn) * 32)
            sd.line(
                [(tip[0] * ss, (tip[1] + 4) * ss), (wing[0] * ss, (wing[1] + 4) * ss)],
                fill=(*palette.paper_shadow, 150),
                width=(ARROW_WIDTH + 3) * ss,
            )
            idr.line(
                [(tip[0] * ss, tip[1] * ss), (wing[0] * ss, wing[1] * ss)],
                fill=cream,
                width=ARROW_WIDTH * ss,
            )
        for end in (arrow[0], tip):
            r = ARROW_WIDTH * ss / 2
            idr.ellipse(
                (end[0] * ss - r, end[1] * ss - r, end[0] * ss + r, end[1] * ss + r), fill=cream
            )
    for at, radius in stars:
        _star(sd, (at[0], at[1] + 4), radius, palette.paper_shadow, ss)
        _star(idr, at, radius, palette.note, ss)
    canvas.alpha_composite(shade.filter(ImageFilter.GaussianBlur(3 * ss)))
    canvas.alpha_composite(ink)
    flat = canvas.resize((REF_W, REF_H), Image.Resampling.LANCZOS)
    box = flat.getchannel("A").point(lambda v: 255 if v > 3 else 0).getbbox()
    if box is None:
        return None
    pad = 6
    box = (
        max(0, box[0] - pad),
        max(0, box[1] - pad),
        min(REF_W, box[2] + pad),
        min(REF_H, box[3] + pad),
    )
    return flat.crop(box), (box[0], box[1])


def place_stars(
    art: StickerArt,
    forbidden: np.ndarray,
    taken: Sequence[BoxPx],
    avoid: Sequence[BoxPx],
) -> list[tuple[Point, float]]:
    """Up to two twinkling stars in clear places (in the safe zone, off the paper, off the words
    and the scene's own text): one by the top right of the first word, one on the side of the
    object with more room."""
    centre = (art.pivot[0] + art.origin[0], art.pivot[1] + art.origin[1])
    chosen: list[tuple[Point, float]] = []
    anchors: list[list[Point]] = []
    first = taken[0]
    anchors.append(
        [
            (first[2] + 44, first[1] - 6),
            (first[0] - 44, first[1] - 6),
            (first[2] + 44, first[1] + 40),
        ]
    )
    side = []
    for angle in (200, 340, 160, 20, 250, 290):
        radius = max(art.paper[2] - art.paper[0], art.paper[3] - art.paper[1]) / 2 + 80
        side.append(
            (
                centre[0] + math.cos(math.radians(angle)) * radius,
                centre[1] + math.sin(math.radians(angle)) * radius,
            )
        )
    anchors.append(side)
    for radius, options in zip(STAR_RADII, anchors, strict=True):
        for point in options:
            box = (
                round(point[0] - radius - 8),
                round(point[1] - radius - 8),
                round(point[0] + radius + 8),
                round(point[1] + radius + 8),
            )
            inside = (
                SAFE_X[0] <= box[0]
                and box[2] <= SAFE_X[1]
                and SAFE_Y[0] <= box[1]
                and box[3] <= SAFE_Y[1]
            )
            if (
                inside
                and not _blocked(point, forbidden)
                and not any(
                    _hits(box, other)
                    for other in (
                        *taken,
                        *avoid,
                        *(
                            (
                                round(p[0][0] - 40),
                                round(p[0][1] - 40),
                                round(p[0][0] + 40),
                                round(p[0][1] + 40),
                            )
                            for p in chosen
                        ),
                    )
                )
            ):
                chosen.append((point, radius))
                break
    return chosen


# ---------------------------------------------------------------------- the plan
def _even(value: float) -> int:
    return max(2, int(value / 2) * 2)


def _n(value: float) -> str:
    return f"{value:.6g}"


@dataclass(frozen=True)
class StickerPlan:
    clip: int
    length_ms: int
    at_frame: int
    hold_frames: int
    art: StickerArt
    label: Image.Image
    note: Image.Image | None
    label_at: tuple[int, int]
    note_at: tuple[int, int] | None
    industry: str | None
    doodle: Image.Image | None = None  # the arrow and the stars, one picture
    doodle_at: tuple[int, int] | None = None
    kind: str = STYLE_ID
    retimes: bool = True  # the picture is held: the clip's own sound no longer fits

    def pictures(self) -> list[tuple[str, Image.Image]]:
        named = [(f"seg_sticker_{self.clip:02d}.png", self.art.sprite)]
        named.append((f"seg_label_{self.clip:02d}.png", self.label))
        if self.note is not None:
            named.append((f"seg_note_{self.clip:02d}.png", self.note))
        if self.doodle is not None:
            named.append((f"seg_doodle_{self.clip:02d}.png", self.doodle))
        return named

    def files(self) -> tuple[tuple[str, bytes], ...]:
        return tuple((name, seg_text.png_bytes(image)) for name, image in self.pictures())

    def inputs(self) -> tuple[tuple[str, ...], ...]:
        return tuple((*IMAGE_INPUT_ARGS, "-i", name) for name, _ in self.pictures())

    def chains(
        self, *, video: str, first_input: int, out: str, fps: int, size: tuple[int, int]
    ) -> list[str]:
        width, height = size
        k = width / REF_W
        tag = f"sg{self.clip}"
        total = math.ceil(self.length_ms * fps / 1000 - 1e-6)
        nf, hold = self.at_frame, self.hold_frames
        seconds = _n(self.length_ms / 1000)
        # the sticker: scaled to the render once, then a spring about the object's centre (zoompan
        # keeps its size, so no filter sees the size change), a slow turn, a quick fade in
        sw, sh = _even(self.art.sprite.width * k), _even(self.art.sprite.height * k)
        px, py = self.art.pivot[0] * k, self.art.pivot[1] * k
        p = f"clip(on/{fps}/{_n(POP_S)},0,1)"
        spring = f"(1+2.8*pow({p}-1,3)+1.8*pow({p}-1,2))"
        zoom = f"1+{_n(END_ZOOM)}*{spring}+0.012*sin(on/{fps}*2)"
        turn = f"({_n(1.3)}*sin(t*2.2)+4*pow(1-clip(t/{_n(POP_S)},0,1),2))*PI/180"

        def picture(source: int, w: int, h: int, label: str) -> str:
            return (
                f"[{source}:v:0]format=rgba,scale={w}:{h}:flags=lanczos,loop=loop={hold}:size=1:start=0,"
                f"trim=end_frame={hold},setpts=N/({fps}*TB),setsar=1[{label}]"
            )

        chains = [
            f"[{video}]split=3[{tag}a][{tag}z][{tag}r]",
            f"[{tag}a]trim=end_frame={nf},setpts=PTS-STARTPTS,setsar=1,format=yuv420p[{tag}A]",
            f"[{tag}z]trim=start_frame={nf}:end_frame={nf + 1},setpts=PTS-STARTPTS,split=2"
            f"[{tag}o][{tag}b]",
            f"[{tag}o]loop=loop={hold}:size=1:start=0,trim=end_frame={hold},setpts=N/({fps}*TB),"
            f"setsar=1[{tag}so]",
            f"[{tag}b]gblur=sigma={_n(11 * k)},eq=saturation=0.45:brightness=-0.16,"
            f"vignette=angle=0.9,format=yuva420p,loop=loop={hold}:size=1:start=0,"
            f"trim=end_frame={hold},setpts=N/({fps}*TB),"
            f"fade=t=in:st=0:d={_n(BLUR_IN_S)}:alpha=1[{tag}sb]",
            f"[{tag}so][{tag}sb]overlay=0:0:format=auto[{tag}z1]",
            picture(first_input, sw, sh, f"{tag}p0"),
            f"[{tag}p0]zoompan=z='{zoom}':x='{_n(px)}-{_n(px)}/zoom':y='{_n(py)}-{_n(py)}/zoom'"
            f":d=1:s={sw}x{sh}:fps={fps},format=rgba,"
            f"rotate=a='{turn}':ow=iw:oh=ih:c=black@0,format=rgba,"
            f"fade=t=in:st=0:d=0.1:alpha=1[{tag}p1]",
            f"[{tag}z1][{tag}p1]overlay=x={_n(self.art.origin[0] * k)}"
            f":y={_n(self.art.origin[1] * k)}"
            f":format=auto[{tag}z2]",
        ]
        head = f"{tag}z2"
        # (input, picture, top left, fade-in start, tag, slides in): the strokes first, words on top
        words: list[tuple[int, Image.Image, tuple[int, int], float, str, bool]] = []
        next_source = first_input + 1
        label_source = next_source
        next_source += 1
        note_source = None
        if self.note is not None:
            note_source, next_source = next_source, next_source + 1
        if self.doodle is not None and self.doodle_at is not None:
            words.append((next_source, self.doodle, self.doodle_at, DOODLE_AT_S, "d", False))
        words.append((label_source, self.label, self.label_at, LABEL_AT_S, "l", True))
        if self.note is not None and self.note_at is not None and note_source is not None:
            words.append((note_source, self.note, self.note_at, NOTE_AT_S, "n", True))
        for source, image, at, start, mark, slides in words:
            w, h = _even(image.width * k), _even(image.height * k)
            chains.append(picture(source, w, h, f"{tag}{mark}0"))
            chains.append(f"[{tag}{mark}0]fade=t=in:st={_n(start)}:d=0.3:alpha=1[{tag}{mark}1]")
            nxt = f"{tag}{mark}2"
            dy = _n(SLIDE_PX * k)
            rise = f"+{dy}*pow(1-clip((t-{_n(start)})/0.35,0,1),3)" if slides else ""
            chains.append(
                f"[{head}][{tag}{mark}1]overlay=x={_n(at[0] * k)}"
                f":y='{_n(at[1] * k)}{rise}':format=auto[{nxt}]"
            )
            head = nxt
        chains += [
            f"[{head}]format=yuv420p,setsar=1[{tag}Z]",
            f"[{tag}r]trim=start_frame={nf}:end_frame={max(nf + 1, total - hold)},"
            f"setpts=PTS-STARTPTS,setsar=1,format=yuv420p[{tag}R]",
            f"[{tag}A][{tag}Z][{tag}R]concat=n=3:v=1:a=0,fps={fps},tpad=stop_mode=clone:stop_duration=1,"
            f"trim=duration={seconds},setpts=PTS-STARTPTS,format=yuv420p,setsar=1[{out}]",
        ]
        return chains


def make_plan(
    clip: int,
    *,
    length_ms: int,
    fps: int,
    at_ms: int,
    hold_ms: int,
    art: StickerArt,
    text: str,
    note: str | None,
    industry: str | None,
    avoid: Sequence[BoxPx] = (),
    limits: SegThresholds = DEFAULT,
) -> tuple[StickerPlan | None, list[str]]:
    """(the plan, notes) or (None, [the code that blocks the look]): a label that does not fit the
    safe zone at the smallest size (k4_label_too_wide) or has no room off the object, the faces and
    the scene's own text (k4_label_no_room) blocks style 4 (decision 82, 91)."""
    word = seg_text.normalise(text)
    size = seg_text.fit_pill_size(
        word, industry, limits.label_max_width, LABEL_SIZE, limits.label_min_size
    )
    label = seg_text.pill_sprite(word, industry, size, rotate=1.8)
    if label.width > SAFE_X[1] - SAFE_X[0]:  # measured after the turn, at the smallest size
        return None, [
            f"k4_label_too_wide: nhãn rộng {label.width} px ở cỡ {size}, vùng an toàn chỉ "
            f"{SAFE_X[1] - SAFE_X[0]} px"
        ]
    note_image = (
        seg_text.note_sprite(seg_text.normalise(note), industry, NOTE_SIZE, rotate=-4.5)
        if note
        else None
    )
    label_at, note_at, problems = place_words(
        art, label.size, None if note_image is None else note_image.size, avoid
    )
    if any(problem.startswith("k4_") for problem in problems):
        return None, problems
    taken = [(label_at[0], label_at[1], label_at[0] + label.width, label_at[1] + label.height)]
    if note_image is not None and note_at is not None:
        taken.append(
            (note_at[0], note_at[1], note_at[0] + note_image.width, note_at[1] + note_image.height)
        )
    doodle: Image.Image | None = None
    doodle_at: tuple[int, int] | None = None
    if art.paper_mask is not None:
        forbidden = forbidden_mask(art, limits)
        centre = (art.pivot[0] + art.origin[0], art.pivot[1] + art.origin[1])
        arrow = plan_arrow(taken[0], centre, forbidden, limits)
        if arrow is None:
            problems.append("sticker_arrow_left_out: không đủ chỗ cho mũi tên từ nhãn tới món, bỏ")
        stars = place_stars(art, forbidden, taken, avoid)
        drawn = draw_doodle(art, arrow, stars, industry)
        if drawn is not None:
            doodle, doodle_at = drawn
    plan = StickerPlan(
        clip,
        length_ms,
        round(at_ms * fps / 1000),
        max(1, round(hold_ms * fps / 1000)),
        art,
        label,
        note_image,
        label_at,
        note_at,
        industry,
        doodle,
        doodle_at,
    )
    return plan, problems


__all__ = ["REF_H", "StickerPlan", "build_sticker", "make_plan"]
