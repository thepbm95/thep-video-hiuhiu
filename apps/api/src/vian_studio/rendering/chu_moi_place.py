"""Where the chu-moi looks go, and whether a scene can have them (B1; B5 reads this).

For each look:

- `feasible_<look>(scene, text)` -> (ok, reason in Vietnamese): measures taken on the clip, no
  table of "which scene suits which look": room for the ink of the text (marks included) outside
  the dish, pot, wok and head boxes of `scene.regions` and the text burned into the clip, kept
  AVOID_PAD_PX = 22 px off them, over every moment of the text's window; the words and letters of
  the text; the length of the scene against the look's entrance + HOLD_MIN_MS + the soft exit; and
  for m7 a round thing (the project's "round" role) and a camera that holds still;
- `scene_problem` and `placement_problem` are the SAME checks for an overlay that is already placed
  (the builder calls them for every chu-moi overlay, saved ones and API ones included, with the
  state of the scene that the service hands over): no way into `look_text` skips them;
- `plan_look(look, scene, text)` -> `ChuMoiPlan` (the centre as a placement, the size as its
  scale, the side of m2) or the reason why not. No hand-made coordinates: the place comes from the
  regions, inside the safe zone of these looks only (x 60-1020, y 200-1500).

A scene the detector has not looked at (`regions` NULL or empty) cannot have any of them: nothing
is known about the dishes and faces. A scene it has looked at that holds no box: m1, m2 and m9 are
placed at their default spot inside the zone (`verified=False`); m7 still needs a round object.

`chu_moi_look_text` is the layout of an overlay drawn in one of these looks (`look_layout.look_text`
calls it): the same box contract as every look (`LookText`), in the zone of these looks.
"""

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vian_studio.intelligence.regions import (
    AVOID_MIN_SCORE,
    SceneRegions,
    _dish_avoid,
    people_tracked,
)
from vian_studio.rendering.chu_moi_drift import Drift, drift_over, keyframe_time_ms
from vian_studio.rendering.chu_moi_opts import (
    ARC_MAX_CHARS,
    ARC_MAX_DEG,
    ARC_MIN_CHARS,
    AVOID_PAD_PX,
    BLOCK_BOX_TOO_BIG,
    BLOCK_CAMERA_MOVES,
    BLOCK_HITS_BOX,
    BLOCK_M1_MIN_SIZE,
    BLOCK_M2_MIN_SIZE,
    BLOCK_M6_MIN_SIZE,
    BLOCK_M6_NO_WORDS,
    BLOCK_M7_CAMERA,
    BLOCK_M7_CAMERA_UNKNOWN,
    BLOCK_M7_HITS,
    BLOCK_M7_LETTERS,
    BLOCK_M7_NO_ROUND,
    BLOCK_M7_SIZE,
    BLOCK_M7_SPAN,
    BLOCK_M7_ZONE,
    BLOCK_M8_MIN_SIZE,
    BLOCK_M8_NO_WORDS,
    BLOCK_M12_INSET,
    BLOCK_M12_MIN_SIZE,
    BLOCK_M12_NO_INSET,
    BLOCK_MOTION_UNKNOWN,
    BLOCK_NO_ROOM,
    BLOCK_NOT_A_LOOK,
    BLOCK_OVERLAY_SHORT,
    BLOCK_REGIONS_UNKNOWN,
    BLOCK_SCENE_SHORT,
    BLOCK_SOURCE_TEXT_UNKNOWN,
    BLOCK_TEXT_CHARS,
    BLOCK_TEXT_EMPTY,
    BLOCK_TEXT_WORDS,
    BLOCK_TOO_BIG,
    BLOCK_TURNED,
    CAMERA_PROXY_TO_FRAME,
    CHU_MOI_LOOKS,
    DEFAULT_INDUSTRY,
    FADE_OUT_MS,
    HARD_EXTRA_LABELS,
    HOLD_MIN_MS,
    INDUSTRY_FOOD,
    M1,
    M1_MIN_SIZE_PX,
    M2,
    M2_MIN_SIZE_PX,
    M6,
    M6_MIN_SIZE_PX,
    M7,
    M8,
    M8_RISE_MAX_PX,
    M9,
    M12,
    M12_MIN_SCALE_PX,
    TEXT_LIMITS,
    ZONE_BOTTOM,
    ZONE_LEFT,
    ZONE_RIGHT,
    ZONE_TOP,
    ChuMoiOpts,
    block_code,
    blocked,
)
from vian_studio.rendering.chu_moi_place_b import (
    dish_problem,
    head_box,
    m8_text_problem,
    plan_m8,
    slot_people,
    soft_boxes,
    track_in_window,
    word_boxes,
)
from vian_studio.rendering.look_layout import LookText
from vian_studio.rendering.look_motion_chu_moi import entrance_ms, min_overlay_ms
from vian_studio.rendering.region_avoid import FrameRegions, _to_frame, frame_regions
from vian_studio.rendering.source_text import (
    SourceBox,
    frame_boxes,
    keyframe_size,
    scene_source_boxes,
)
from vian_studio.rendering.subtitles import (
    POSITION_ANCHORS,
    REF_HEIGHT,
    REF_WIDTH,
    TextLayout,
)
from vian_studio.rendering.text_looks import DEFAULT_ACCENT, LookPng, LookRequest, look_png
from vian_studio.rendering.text_looks_chu_moi import (
    DEFAULT_SIZE,
    MIN_SIZE,
    arc_radius,
    arc_span_degrees,
    drawing,
    ink_top_bottom,
    m1_size,
    m2_size,
    picture_with_scrim,
)
from vian_studio.rendering.text_looks_chu_moi_b import (
    inset_file_problem,
    m6_size,
    m6_texts,
    m8_phrases,
)
from vian_studio.rendering.thresholds import DEFAULT_THRESHOLDS, Thresholds, thresholds_from

if TYPE_CHECKING:
    from vian_studio.config import Settings
    from vian_studio.planning.schemas import Placement, TextOverlay

CUT_PROFILE_MAX_MS = 15_000  # a cut profile is measured over 15 s of a scene at most
ANCHOR_TOLERANCE_PX = 2.0  # the box of the thing an arc hugs matches its dish box this closely
GRID_PX = 20  # the search for a free spot steps this far
MIN_SCALE, MAX_SCALE = 0.5, 2.0  # Placement.scale limits
Rect = tuple[float, float, float, float]
# the looks with a floor on the size they are drawn at (decision 48, 60), the code of the
# refusal and the function that gives the size really drawn (after the fit to the column / rows)
# (m6: the title; m12: the cloud's scale in hundredths of the demo's, so it is never made too
# small to know the picture in it)
MIN_SIZES: dict[str, int] = {
    M1: M1_MIN_SIZE_PX, M2: M2_MIN_SIZE_PX, M6: M6_MIN_SIZE_PX, M12: M12_MIN_SCALE_PX,
}  # fmt: skip
MIN_SIZE_CODES: dict[str, str] = {
    M1: BLOCK_M1_MIN_SIZE, M2: BLOCK_M2_MIN_SIZE, M6: BLOCK_M6_MIN_SIZE, M12: BLOCK_M12_MIN_SIZE,
}  # fmt: skip


def min_sizes(limits: Thresholds | None = None) -> dict[str, int]:
    """The floors of MIN_SIZES under `limits` (default: the safe defaults of `thresholds`)."""
    th = limits or DEFAULT_THRESHOLDS
    return {
        M1: th.m1_min_size_px, M2: th.m2_min_size_px, M6: th.m6_min_size_px,
        M12: th.m12_min_scale_px,
    }  # fmt: skip


FITTED_SIZE: dict[str, Callable[[LookRequest], int]] = {
    M1: m1_size,
    M2: m2_size,
    M6: m6_size,
    M12: lambda request: request.max_size or DEFAULT_SIZE[M12],
}


@dataclass(frozen=True)
class SceneFacts:
    """What the checks need of a scene: its stored regions (`Scene.regions`), how long it lasts,
    the pixel size of the keyframe the regions were found on (None: read as the frame), the text
    already burned into the clip (`source_boxes`, frame px: `source_text.scene_source_boxes` of
    `Scene.ocr`) and its cut profile (`Scene.cut_profile`: the camera's motion, for m7)."""

    regions: Mapping[str, Any] | None
    duration_ms: int
    keyframe_size: tuple[int, int] | None = None
    source_boxes: tuple[SourceBox, ...] = ()
    cut_profile: Mapping[str, Any] | None = None
    # when (ms from the start of the scene) the keyframe that `regions` was found on is; None: not
    # known (then the whole path of the camera counts as the reach, see `chu_moi_drift`)
    keyframe_ms: int | None = None
    # False: the scene has text burned in (`ocr`) but the size of the keyframes that its boxes were
    # read from could not be had, so the boxes are unknown (never silently dropped)
    source_known: bool = True
    # the scene's keyframes in order (`Scene.keyframes`), spread evenly over the scene: m8 needs
    # them to know when the people of `regions["people_track"]` were seen; () = not given, the one
    # keyframe the regions were found on is then all that is known
    keyframes: tuple[str, ...] = ()


@dataclass(frozen=True)
class TextScene:
    """What the builder is handed for one chu-moi overlay: the state of the scene under it and
    where in the scene the overlay shows (ms from the start of the scene)."""

    facts: SceneFacts
    window_ms: tuple[int, int]


def facts_of(scene: object, settings: "Settings | None" = None) -> SceneFacts:
    """`scene` as facts: a `SceneFacts`, or any object with `regions` and either `duration_ms` or
    `start_ms` and `end_ms` (the `Scene` row), plus its `ocr` and `cut_profile` when it has them.
    The boxes of the burned-in text come from `scene.source_boxes` if it has them, else from
    `scene.ocr`: with `settings` the keyframe sizes are read from the data folder (as the renderer
    does), without it the size of the regions' keyframe (`keyframe_size`) stands for them."""
    if isinstance(scene, SceneFacts):
        return scene
    duration = getattr(scene, "duration_ms", None)
    if duration is None:
        duration = int(getattr(scene, "end_ms", 0)) - int(getattr(scene, "start_ms", 0))
    regions = getattr(scene, "regions", None)
    size = getattr(scene, "keyframe_size", None)
    if size is None and settings is not None and isinstance(regions, Mapping):
        name = regions.get("keyframe")  # an ORM `Scene` has no size: read the real keyframe
        size = keyframe_size(name, settings) if isinstance(name, str) else None
    boxes = getattr(scene, "source_boxes", None)
    known = True
    if boxes is None:
        ocr = getattr(scene, "ocr", None)
        if settings is not None:
            sizes: dict[str, tuple[int, int] | None] = {}
            boxes = scene_source_boxes(ocr, settings, sizes)
            known = all(v is not None for v in sizes.values())  # a keyframe that cannot be read
        else:
            boxes = frame_boxes(ocr, lambda _keyframe: size)
            # text read from keyframes whose size cannot be had is unknown, not "no text"
            known = size is not None or not _has_boxed_text(ocr)
    profile = getattr(scene, "cut_profile", None)
    key_ms = getattr(scene, "keyframe_ms", None)
    if key_ms is None and isinstance(regions, Mapping):
        key_ms = keyframe_time_ms(
            getattr(scene, "keyframes", None), regions.get("keyframe"), int(duration)
        )
    return SceneFacts(
        regions if isinstance(regions, Mapping) else None,
        int(duration),
        size,
        tuple(boxes),
        profile if isinstance(profile, Mapping) else None,
        key_ms,
        known,
        tuple(str(k) for k in (getattr(scene, "keyframes", None) or ())),
    )


def _has_boxed_text(ocr: object) -> bool:
    return isinstance(ocr, list) and any(isinstance(s, dict) and s.get("box") for s in ocr)


@dataclass(frozen=True)
class ChuMoiPlan:
    """What a planner sets on an overlay to draw it in a chu-moi look: the centre of its picture
    (fractions of the frame), the scale of its size, the side of m2."""

    look: str
    x: float
    y: float
    scale: float
    align: str
    verified: bool  # False: the scene had no regions, so the spot is the default one
    note: str = ""
    # m8: the phrases the plan keeps (a comma list, fewer than asked when the scene has no room for
    # all of them): the overlay's text must be this. Empty: the text asked for stands.
    text: str = ""
    # the part of the scene the plan was made for (ms from the start of the scene): the whole
    # window of the text, or a shorter one when the camera moves too far over the full one. The
    # overlay must lie inside it (B5).
    window_ms: tuple[int, int] | None = None

    def placement(self) -> "Placement":
        from vian_studio.planning.schemas import Placement

        return Placement(x=self.x, y=self.y, scale=self.scale)


# ---- geometry ----------------------------------------------------------------------------------
def _inflate(box: Rect, pad: float) -> Rect:
    return box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad


def _hit(a: Rect, b: Rect) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _avoid_boxes(
    facts: SceneFacts,
    reach: float = 0.0,
    limits: Thresholds | None = None,
    anchor: Rect | None = None,
) -> list[Rect]:
    """What the ink of a text keeps AVOID_PAD_PX off: the dish, pot and wok boxes scoring
    `avoid_min_score` or more, the heads of people (the face box grown up and sideways,
    `head_up_ratio`, `head_side_ratio`) and the text already burned into the clip
    (`facts.source_boxes`: a subtitle must stay readable). With `reach` the things that go with the
    camera (dishes, heads) are grown by that much: where they can be while the text shows
    (`chu_moi_drift`); the burned-in text stays on the screen."""
    fixed, moving = _avoid_parts(facts, limits, anchor)
    return [*fixed, *[_inflate(b, reach) for b in moving]]


def _avoid_parts(
    facts: SceneFacts, limits: Thresholds | None = None, anchor: Rect | None = None
) -> tuple[list[Rect], list[Rect]]:
    """(the boxes that stay on the screen, the ones that go with the camera) in frame px."""
    fixed: list[Rect] = [tuple(float(v) for v in box) for box in facts.source_boxes]  # type: ignore[misc]
    kept, _ = _moving_boxes(facts, limits or DEFAULT_THRESHOLDS, anchor)
    return fixed, kept


def _head_box(face: Rect, th: Thresholds) -> Rect:
    """A face box grown to the head: up by `head_up_ratio` of its height (hair, forehead), sideways
    by `head_side_ratio` of its width on each side; the chin stays where it is."""
    return head_box(face, th)


def _moving_boxes(
    facts: SceneFacts, th: Thresholds, anchor: Rect | None = None
) -> tuple[list[Rect], list[Rect]]:
    """(the boxes that go with the camera, the ones thrown away as too big): dishes, pots and woks
    from `avoid_min_score` (the detector's own policy keeps 0.35 and leaves the wok out, because
    wok boxes are often weak: a wok of 0.28 had the words on the pan), and heads. A box over
    `big_box_share` of the frame is the whole picture mistaken for a thing: thrown away."""
    boxes: list[Rect] = []
    if facts.regions:
        try:
            parsed = SceneRegions.from_json(dict(facts.regions))
        except (KeyError, TypeError, ValueError, IndexError):
            parsed = None
        size = facts.keyframe_size or (REF_WIDTH, REF_HEIGHT)
        raw = (
            [] if parsed is None else list(_dish_avoid(parsed.boxes, min_score=th.avoid_min_score))
        )
        raw += [
            b.box
            for b in (() if parsed is None else parsed.boxes)
            if b.label in HARD_EXTRA_LABELS and b.score >= th.avoid_min_score
        ]
        for box in raw:
            mapped = _to_frame(box, size)
            if mapped is None:
                continue
            frame_box = tuple(float(v) for v in mapped)
            if anchor is not None and all(
                abs(a - b) <= ANCHOR_TOLERANCE_PX for a, b in zip(frame_box, anchor, strict=True)
            ):
                continue  # THE thing the arc hugs: the only box left out
            boxes.append(frame_box)  # type: ignore[arg-type]
    faces: list[SourceBox] = list(_frame_regions(facts).faces)
    boxes += [_head_box((float(a), float(b), float(c), float(d)), th) for a, b, c, d in faces]
    kept: list[Rect] = []
    dropped: list[Rect] = []
    for box in boxes:
        share = (box[2] - box[0]) * (box[3] - box[1]) / (REF_WIDTH * REF_HEIGHT)
        (dropped if share > th.big_box_share else kept).append(box)
    return kept, dropped


def box_warnings(facts: SceneFacts, limits: Thresholds | None = None) -> str:
    """The warning (stable code first) for boxes thrown away as too big; empty when none was."""
    th = limits or DEFAULT_THRESHOLDS
    _, dropped = _moving_boxes(facts, th)
    if not dropped:
        return ""
    return blocked(
        BLOCK_BOX_TOO_BIG,
        f"bỏ {len(dropped)} hộp chiếm hơn {th.big_box_share:.0%} khung (nhận nhầm cả khung)",
    )


def _frame_regions(facts: SceneFacts) -> FrameRegions:
    size = facts.keyframe_size or (REF_WIDTH, REF_HEIGHT)
    return frame_regions(facts.regions, lambda _keyframe: size)


@dataclass(frozen=True)
class RoundObject:
    label: str
    centre: tuple[float, float]  # frame px
    radius: float
    box: Rect


ROUND_ROLE = "round"  # the role a detector word has when the thing it names is round


def round_objects(
    facts: SceneFacts,
    round_labels: Collection[str] | None = None,
    limits: Thresholds | None = None,
) -> list[RoundObject]:
    """The round things of the scene, in frame px, best first (score x sqrt(area)): the boxes that
    have the role "round" (a `role` on the box in `scenes.regions`) or whose label is one of
    `round_labels` (the labels the project's detector words gave that role: B0c ROUND_KEYS, written
    by the AI for the project). The code fixes no label: with neither, nothing is round. A box
    needs AVOID_MIN_SCORE and a width/height inside the thresholds' aspect range."""
    th = limits or DEFAULT_THRESHOLDS
    raw = (facts.regions or {}).get("boxes") if facts.regions else None
    if not isinstance(raw, list):
        return []
    labels = frozenset(round_labels or ())
    size = facts.keyframe_size or (REF_WIDTH, REF_HEIGHT)
    found: list[tuple[float, RoundObject]] = []
    for item in raw:
        try:
            label, score = str(item["label"]), float(item["score"])
            box = tuple(float(v) for v in item["box"])
        except (KeyError, TypeError, ValueError):
            continue
        if len(box) != 4 or score < AVOID_MIN_SCORE:  # noqa: PLR2004
            continue
        if not (item.get("role") == ROUND_ROLE or label in labels):
            continue
        mapped = _to_frame(box, size)
        if mapped is None:
            continue
        left, top, right, bottom = (float(v) for v in mapped)
        width, height = right - left, bottom - top
        if height <= 0 or not th.m7_round_aspect_min <= width / height <= th.m7_round_aspect_max:
            continue
        thing = RoundObject(
            label, ((left + right) / 2, (top + bottom) / 2), (width + height) / 4,
            (left, top, right, bottom),
        )  # fmt: skip
        found.append((score * math.sqrt(width * height), thing))
    return [thing for _, thing in sorted(found, key=lambda pair: pair[0], reverse=True)]


def _request(look: str, text: str, industry: str, size: int, align: str = "center") -> LookRequest:
    return LookRequest(
        look, (text.strip(),), accent=DEFAULT_ACCENT, max_size=size,
        opts=ChuMoiOpts(industry=industry, align=align),
    )  # fmt: skip


def ink_box(request: LookRequest) -> Rect:
    """The ink of the resting picture (shadow included): left, top, right, bottom on its canvas."""
    shape = drawing(request)
    box = shape.image.getchannel("A").getbbox()
    if box is None:
        return 0.0, 0.0, float(shape.width), float(shape.height)
    rise = M8_RISE_MAX_PX if request.look == M8 else 0  # m8's words climb while they live
    return float(box[0]), float(box[1] - rise), float(box[2]), float(box[3])


def _unit_counts(look: str, text: str) -> tuple[int, int]:
    """(units for the timing, letters): words for m1, lines for m2 (the words, the last one or two
    as one), letters for m7, flying words for m9."""
    words = text.split()
    letters = sum(1 for c in text if not c.isspace())
    if look == M1:
        return len(words), letters
    if look == M2:
        take = 1 if len(words) <= 3 else 2
        return max(1, len(words) - take) + 1, letters
    if look == M7:
        return letters, letters
    if look == M6:
        return (1 if not m6_texts(words)[1] else 2), letters
    if look == M8:
        return max(1, len([p for p in text.split(",") if p.strip()])), letters
    if look == M12:
        return 1, letters
    return (2 if len(words) > 1 else 1), letters


def text_problem(look: str, text: str, limits: Thresholds | None = None) -> str | None:
    """Why `text` cannot be drawn in `look` (words, letters), or None."""
    max_words, max_chars = TEXT_LIMITS[look]
    if look == M8:
        return m8_text_problem(text, limits)
    words = len(text.split())
    letters = sum(1 for c in text if not c.isspace())
    if not words and look == M6:
        return blocked(BLOCK_M6_NO_WORDS, "kiểu m6 cần chữ do AI/người dùng đưa vào, chữ trống")
    if not words:
        return blocked(BLOCK_TEXT_EMPTY, "chữ trống")
    if words > max_words:
        return blocked(
            BLOCK_TEXT_WORDS, f"chữ có {words} từ, kiểu {look} nhận tối đa {max_words} từ"
        )
    if look == M7 and not ARC_MIN_CHARS <= letters <= ARC_MAX_CHARS:
        return blocked(
            BLOCK_M7_LETTERS,
            f"kiểu m7 cần {ARC_MIN_CHARS}-{ARC_MAX_CHARS} ký tự (không tính dấu cách), "
            f"chữ có {letters}",
        )
    if len(text.strip()) > max_chars:
        return blocked(
            BLOCK_TEXT_CHARS,
            f"chữ dài {len(text.strip())} ký tự, kiểu {look} nhận tối đa {max_chars}",
        )
    return None


# ---- searching a free spot ---------------------------------------------------------------------
def _search(
    union: tuple[float, float],
    ink: Rect,
    hit: Rect,
    avoid: list[Rect],
    cost: Callable[[float, float], float],
) -> tuple[float, float] | None:
    """The centre (x, y) of the picture (`union` px) that costs least, with its ink (a box on the
    picture: what is seen) inside the zone of the chu-moi looks and `hit` (the part that must be
    clear: the ink, or the room asked for, also a box on the picture) AVOID_PAD_PX off every
    box of `avoid`; None when there is none. The empty rim of the picture may leave the zone."""
    width, height = union
    x_lo, x_hi = ZONE_LEFT + width / 2 - ink[0], ZONE_RIGHT + width / 2 - ink[2]
    y_lo, y_hi = ZONE_TOP + height / 2 - ink[1], ZONE_BOTTOM + height / 2 - ink[3]
    if x_lo > x_hi or y_lo > y_hi:
        return None
    best: tuple[float, float, float] | None = None
    y = y_lo
    while y <= y_hi + 1e-6:
        x = x_lo
        while x <= x_hi + 1e-6:
            left, top = x - width / 2, y - height / 2
            covered = _inflate(
                (left + hit[0], top + hit[1], left + hit[2], top + hit[3]), AVOID_PAD_PX
            )
            if not any(_hit(covered, b) for b in avoid):
                value = cost(x, y)
                if best is None or value < best[0]:
                    best = (value, x, y)
            x += GRID_PX
        y += GRID_PX
    return None if best is None else (best[1], best[2])


def _fraction(x: float, y: float) -> tuple[float, float]:
    return round(min(1.0, max(0.0, x / REF_WIDTH)), 4), round(min(1.0, max(0.0, y / REF_HEIGHT)), 4)


def _scale_of(size: int, look: str) -> float:
    return round(min(MAX_SCALE, max(MIN_SCALE, size / DEFAULT_SIZE[look])), 4)


def _size_of(scale: float, look: str) -> int:
    return round(DEFAULT_SIZE[look] * scale)


# ---- the plans ---------------------------------------------------------------------------------
def _duration_problem(
    look: str, text: str, facts: SceneFacts, limits: Thresholds | None = None
) -> str | None:
    units, _ = _unit_counts(look, text)
    need = min_overlay_ms(look, units, limits)
    if facts.duration_ms < need:
        return blocked(
            BLOCK_SCENE_SHORT,
            f"cảnh dài {facts.duration_ms / 1000:.1f} s, kiểu {look} cần {need / 1000:.1f} s "
            "(vào chữ + giữ rõ 1,2 s + thoát mềm 0,3 s)",
        )
    return None


def _cost(look: str, side: str, room_w: float) -> Callable[[float, float], float]:
    """How much a centre (x, y) of the picture costs: m1, m6 and m9 want the top of the safe zone
    and the middle, m2 and m12 the top corner of their side (`room_w`: the width of the block)."""
    if look in (M1, M6, M9):  # the top of the safe zone, the middle of the width
        return lambda x, y: y + 0.6 * abs(x - REF_WIDTH / 2)
    if side == "left":
        return lambda x, y: 0.8 * y + abs(x - room_w / 2 - ZONE_LEFT)
    return lambda x, y: 0.8 * y + abs(x + room_w / 2 - ZONE_RIGHT)


def _plan_box(
    look: str,
    text: str,
    facts: SceneFacts,
    industry: str,
    limits: Thresholds | None = None,
    reach: float = 0.0,
) -> ChuMoiPlan | str:
    """m1, m2, m6, m9 and m12: a block in a free spot. The ink of the text (marks included) keeps
    AVOID_PAD_PX off the hard boxes (grown by `reach`), inside the safe zone; the biggest size that
    has room wins, and the floor of the look (never under it) is always tried last."""
    top = DEFAULT_SIZE[look]
    avoid = _avoid_boxes(facts, reach, limits)
    verified = bool(avoid)
    note = (
        "" if verified else "đã dò vùng nhưng không thấy món hay mặt người: đặt ở vị trí mặc định"
    )
    floors = min_sizes(limits)
    floor = floors.get(look, int(0.6 * top))
    fitted = FITTED_SIZE.get(look)
    column = fitted(_request(look, text, industry, top)) if fitted else top
    if column < floor:
        return blocked(
            MIN_SIZE_CODES[look],
            f"chữ quá dài cho kiểu {look}: vừa khung ở cỡ {column} px, dưới cỡ tối thiểu "
            f"{floor} px (không thu nhỏ chữ để lấp chỗ)",
        )
    sizes = list(range(top, floor - 1 if look in floors else floor, -8))
    if look in floors and floor not in sizes:
        sizes.append(floor)  # the step of 8 may jump over the floor: try exactly the floor
    for size in sizes:
        found: list[tuple[float, ChuMoiPlan]] = []
        for side in ("left", "right") if look in (M2, M12) else ("center",):
            request = _request(look, text, industry, size, side)
            if look in floors and fitted is not None and fitted(request) < floors[look]:
                continue  # drawn smaller than the floor (the text is not shrunk to fit)
            shape = drawing(request)
            ink = ink_box(request)
            cost = _cost(look, side, ink[2] - ink[0])
            spot = _search((float(shape.width), float(shape.height)), ink, ink, avoid, cost)
            if spot is None:
                continue
            x, y = _fraction(*spot)
            plan = ChuMoiPlan(look, x, y, _scale_of(size, look), side, verified, note)
            found.append((cost(*spot), plan))
        if found:
            return min(found, key=lambda pair: pair[0])[1]
    if look in floors:
        return blocked(
            MIN_SIZE_CODES[look],
            f"không đủ chỗ trống cho {look} ở cỡ tối thiểu {floor} px, ngoài hộp món/mặt người/"
            "chữ in sẵn; không thu nhỏ",
        )
    return blocked(
        BLOCK_NO_ROOM,
        f"không còn chỗ trống cho {look} ngoài hộp món/mặt người/chữ in sẵn",
    )


def _plan_m7(
    text: str,
    facts: SceneFacts,
    industry: str,
    limits: Thresholds | None = None,
    round_labels: Collection[str] | None = None,
) -> ChuMoiPlan | str:
    th = limits or DEFAULT_THRESHOLDS
    objects = round_objects(facts, round_labels, limits)
    if not objects:
        return blocked(
            BLOCK_M7_NO_ROUND,
            'kiểu m7 cần một vật có vai "round" (bộ từ dò của dự án) với hộp tin cậy, cảnh '
            "không có (hoặc chưa biết nhãn nào là vật tròn)",
        )
    still = camera_problem(facts, limits)
    if still:
        return still
    reasons: list[str] = []
    for obj in objects:
        # everything the arc keeps off except THE round thing it hugs: the burned-in text and the
        # heads are always kept, and so is any other dish, even one drawn inside the anchor's box
        others = _avoid_boxes(facts, 0.0, limits, anchor=obj.box)
        centre_x, centre_y = obj.centre
        # the baseline circle clears the object by AVOID_PAD_PX plus the tails under the baseline:
        # the radius of an arc is proportional to its size, so solve for the size
        unit = arc_radius(text, 100.0, industry) / 100.0
        size = (obj.radius + AVOID_PAD_PX) / unit
        for _ in range(3):
            tail = ink_top_bottom(text, size, industry)[1]
            size = (obj.radius + AVOID_PAD_PX + tail) / unit
        px = round(size)
        if not th.m7_size_min_px <= px <= th.m7_size_max_px:
            reasons.append(
                blocked(
                    BLOCK_M7_SIZE,
                    f"{obj.label} cần chữ cỡ {px} px, ngoài khoảng "
                    f"{th.m7_size_min_px}-{th.m7_size_max_px}",
                )
            )
            continue
        request = _request(M7, text, industry, px)
        shape = drawing(request)
        if shape.arc_centre is None or arc_span_degrees(text, px, industry) > ARC_MAX_DEG + 0.5:
            reasons.append(
                blocked(BLOCK_M7_SPAN, f"cung quanh {obj.label} rộng hơn {ARC_MAX_DEG:g} độ")
            )
            continue
        pic_x = centre_x - shape.arc_centre[0] + shape.width / 2
        pic_y = centre_y - shape.arc_centre[1] + shape.height / 2
        left, top = pic_x - shape.width / 2, pic_y - shape.height / 2
        ink = ink_box(request)
        if not (
            ZONE_LEFT <= left + ink[0] and left + ink[2] <= ZONE_RIGHT
            and ZONE_TOP <= top + ink[1] and top + ink[3] <= ZONE_BOTTOM
        ):  # fmt: skip
            reasons.append(
                blocked(
                    BLOCK_M7_ZONE, f"cung quanh {obj.label} vượt vùng an toàn x 60-1020, y 200-1500"
                )
            )
            continue
        covered = _inflate((left + ink[0], top + ink[1], left + ink[2], top + ink[3]), AVOID_PAD_PX)
        if any(_hit(covered, b) for b in others):
            reasons.append(
                blocked(
                    BLOCK_M7_HITS,
                    f"cung quanh {obj.label} chạm hộp món khác, mặt người hoặc chữ in sẵn",
                )
            )
            continue
        x, y = _fraction(pic_x, pic_y)
        return ChuMoiPlan(M7, x, y, _scale_of(px, M7), "center", True)
    return "; ".join(reasons) or blocked(BLOCK_M7_SPAN, "không dựng được cung quanh vật tròn")


def _camera_values(profile: Mapping[str, Any] | None) -> tuple[list[float], float] | None:
    """The camera samples and the rate of a cut profile when they are sound: a list of finite,
    non-negative numbers (a bool, null or a string is not one) and a positive rate. None: not."""
    camera = None if profile is None else profile.get("camera")
    fps = None if profile is None else profile.get("fps")
    if (
        not isinstance(camera, list)
        or not camera
        or isinstance(fps, bool)
        or not isinstance(fps, int | float)
        or not math.isfinite(fps)
        or fps <= 0
    ):
        return None
    values: list[float] = []
    for v in camera:
        if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) or v < 0:
            return None
        values.append(float(v))
    return values, float(fps)


def camera_problem(facts: SceneFacts, limits: Thresholds | None = None) -> str | None:
    """Why the camera of the scene is too restless for m7 (None: it holds still enough). The arc
    is placed round an object found on one keyframe, so over the time the look is on screen (the
    scene's duration, as far as the profile reaches) the picture may travel at most
    `m7_max_camera_drift_px` frame px (the sum of `cut_profile.camera`, px of the 108 px proxy) and
    a pan (a "camera" segment) may cover at most `m7_max_pan_ms` of it. A profile that is missing,
    holds anything but finite non-negative numbers, does not reach over the window (a profile is
    measured over 15 s at most) or has segments that are not [start, end, kind] is "unknown"
    (`m7_camera_unknown`): nothing is guessed."""
    th = limits or DEFAULT_THRESHOLDS
    profile = facts.cut_profile
    unknown = blocked(
        BLOCK_M7_CAMERA_UNKNOWN,
        "chưa đo được chuyển động máy quay của cảnh (cut_profile thiếu, sai kiểu hoặc không phủ "
        "hết cửa sổ): chưa dùng kiểu m7",
    )
    parsed = _camera_values(profile)
    if parsed is None or profile is None:
        return unknown
    camera, fps = parsed
    window = min(facts.duration_ms, CUT_PROFILE_MAX_MS)
    frames = max(1, math.ceil(window * fps / 1000))
    if len(camera) < frames - 1:  # the profile must cover the window (one frame short is rounding)
        return unknown
    drift = sum(camera[:frames]) * CAMERA_PROXY_TO_FRAME
    pan = 0
    segments = profile.get("segments")
    for segment in segments if isinstance(segments, list) else ():
        if (
            not isinstance(segment, list | tuple)
            or len(segment) != 3  # noqa: PLR2004
            or isinstance(segment[0], bool)
            or isinstance(segment[1], bool)
            or not isinstance(segment[0], int | float)
            or not isinstance(segment[1], int | float)
            or not isinstance(segment[2], str)
        ):
            return unknown
        if segment[2] == "camera":
            pan += max(0, min(int(segment[1]), window) - max(int(segment[0]), 0))
    if drift > th.m7_max_camera_drift_px or pan > th.m7_max_pan_ms:
        return blocked(
            BLOCK_M7_CAMERA,
            f"máy quay chuyển động (trôi {drift:.0f} px, lia {pan / 1000:.1f} s trong "
            f"{window / 1000:.1f} s; cho phép {th.m7_max_camera_drift_px:g} px và "
            f"{th.m7_max_pan_ms / 1000:g} s): cung sẽ rời khỏi vật tròn",
        )
    return None


def plan_look(
    look: str,
    scene: object,
    text: str,
    industry: str = DEFAULT_INDUSTRY,
    inset: str | None = None,
    thresholds: Mapping[str, float] | Thresholds | None = None,
    round_labels: Collection[str] | None = None,
    frames: Sequence[Path] | None = None,
    settings: "Settings | None" = None,
    dish_labels: Collection[str] | None = None,
) -> ChuMoiPlan | str:
    """The plan for `text` in `look` over `scene`, or why it is not possible (Vietnamese).
    `dish_labels`: the labels that have the dish / vessel role in the project's words (B0c; JOIN
    POINT for the merge); m8 of the food industry only, which needs one of them in the track of its
    window (`chu_moi_no_dish`); default `chu_moi_place_b.food_dish_labels`.
    `settings`: with a `Scene` row (ORM) the keyframe sizes of its regions and burned-in text are
    read from the data folder; without them a row that has text burned in is "unknown", never
    "none".
    `inset` is the picture file of an m12 cloud: given, it is checked (readable, bright enough);
    not given, only the room is planned and the note says the picture is still needed.
    `thresholds`: overrides of the safe defaults (`thresholds.Thresholds`), by field name.
    `round_labels`: the labels that have the role "round" in the project's detector words (B0c;
    JOIN POINT for the merge: pass `ROUND_KEYS` of the project here); m7 only. A box may also carry
    `role: "round"` in `scenes.regions`.
    `frames`: the keyframes of the overlay's window (files); m8 then refuses the places where a word
    cannot be made readable on one of them (`chu_moi_contrast_low`)."""
    if look not in CHU_MOI_LOOKS:
        return blocked(BLOCK_NOT_A_LOOK, f"{look!r} không phải kiểu chữ mới")
    limits = thresholds_from(thresholds)
    facts = facts_of(scene, settings)
    text = " ".join(text.split())
    problem = scene_problem(look, facts, text, limits, round_labels=round_labels)
    if problem:
        return problem
    if look == M7:
        return _plan_m7(text, facts, industry, limits, round_labels)
    return _plan_over_windows(look, text, facts, industry, limits, inset, frames, dish_labels)


def regions_problem(facts: SceneFacts) -> str | None:
    """The state of the detector's work on a scene: NULL or empty (`scenes.regions` not written: not
    looked at) and data that does not parse (broken) are both `chu_moi_regions_unknown`; only a
    valid document, with or without boxes, says "looked at". Text burned into the clip whose box
    sizes could not be had is `chu_moi_source_text_unknown`."""
    if not facts.regions:
        return blocked(
            BLOCK_REGIONS_UNKNOWN,
            "cảnh chưa dò vùng (scenes.regions trống): chưa dùng kiểu chữ mới",
        )
    try:
        SceneRegions.from_json(dict(facts.regions))
    except (KeyError, TypeError, ValueError, IndexError, AttributeError):
        return blocked(
            BLOCK_REGIONS_UNKNOWN, "dữ liệu vùng của cảnh hỏng (scenes.regions): chưa dùng kiểu mới"
        )
    if not facts.source_known:
        return blocked(
            BLOCK_SOURCE_TEXT_UNKNOWN,
            "cảnh có chữ in sẵn nhưng chưa đọc được kích thước keyframe của chúng: không biết chỗ",
        )
    return None


def overlay_short_problem(look: str, text: str, life_ms: int, limits: Thresholds) -> str | None:
    """An overlay too short to keep the text readable HOLD_MIN_MS: the entrance of m1, m2, m6, m7
    and m9 shrinks to a fifth (`entrance_factor`), m8 and m12 do not shrink: their own minimum."""
    units, _ = _unit_counts(look, text)
    if look in (M8, M12):
        need = min_overlay_ms(look, units, limits)
    else:
        need = math.ceil(0.2 * entrance_ms(look, units)) + HOLD_MIN_MS + FADE_OUT_MS
    if life_ms < need:
        return blocked(
            BLOCK_OVERLAY_SHORT,
            f"overlay dài {life_ms / 1000:.1f} s, kiểu {look} cần ít nhất {need / 1000:.1f} s để "
            "chữ đứng rõ 1,2 s rồi thoát mềm",
        )
    return None


def scene_problem(
    look: str,
    facts: SceneFacts,
    text: str,
    limits: Thresholds | None = None,
    *,
    window: tuple[int, int] | None = None,
    round_labels: Collection[str] | None = None,
) -> str | None:
    """THE check of a scene for a chu-moi look, the same for the planner and for the builder (an
    overlay already saved, or set through the API, goes through it too): the text; the length (the
    scene's, or the overlay's own `window` when it is placed); what the detector has done
    (`regions_problem`); for m7 a round thing and a camera that holds still; for the looks that
    stand still the camera over the window. None: the scene can have the look (where it goes is
    `placement_problem`)."""
    th = limits or DEFAULT_THRESHOLDS
    problem = text_problem(look, text, th)
    if problem:
        return problem
    if window is None:
        problem = _duration_problem(look, text, facts, th)
    else:
        problem = overlay_short_problem(look, text, window[1] - window[0], th)
    if problem:
        return problem
    problem = regions_problem(facts)
    if problem:
        return problem
    if look == M7:
        if not round_objects(facts, round_labels, th):
            return blocked(
                BLOCK_M7_NO_ROUND,
                'kiểu m7 cần một vật có vai "round" (bộ từ dò của dự án) với hộp tin cậy, cảnh '
                "không có (hoặc chưa biết nhãn nào là vật tròn)",
            )
        return camera_problem(facts, th)
    if window is not None and look in STILL_LOOKS:
        drift = drift_over(
            facts.cut_profile, (float(window[0]), float(window[1])), facts.keyframe_ms,
            facts.duration_ms,
        )  # fmt: skip
        return _still_problem(drift, th)
    return None


def placement_problem(
    request: LookRequest,
    left: float,
    top: float,
    facts: SceneFacts,
    window: tuple[int, int],
    limits: Thresholds | None = None,
    round_labels: Collection[str] | None = None,
    dish_labels: Collection[str] | None = None,
) -> str | None:
    """Whether a look drawn with its picture's top-left at (left, top) (frame px) keeps clear of the
    hard boxes of the scene (dishes, pots, woks, heads, burned-in text; the dishes and heads grown
    by where they can be over the overlay's `window`): the planner's own rule, for an overlay that
    was placed by someone else. m7 keeps off everything but the round thing it hugs; m8 checks each
    word over that word's own window. None: it keeps clear."""
    th = limits or DEFAULT_THRESHOLDS
    look = request.look
    shape = drawing(request)
    ink = ink_box(request)
    block = (left + ink[0], top + ink[1], left + ink[2], top + ink[3])
    covered = _inflate(block, AVOID_PAD_PX)
    if look == M8:
        industry = request.opts.industry if request.opts is not None else DEFAULT_INDUSTRY
        if industry == INDUSTRY_FOOD:
            missing = dish_problem(facts, (float(window[0]), float(window[1])), dish_labels, th)
            if missing:
                return missing
        return _words_placement_problem(request, left, top, facts, window, th)
    if look == M7:
        if shape.arc_centre is None:
            return None
        centre = (left + shape.arc_centre[0], top + shape.arc_centre[1])
        objects = round_objects(facts, round_labels, th)
        if not objects:
            return blocked(BLOCK_M7_NO_ROUND, "không còn vật tròn nào để cung ôm")
        anchor = min(
            objects, key=lambda o: math.hypot(o.centre[0] - centre[0], o.centre[1] - centre[1])
        )
        if any(_hit(covered, b) for b in _avoid_boxes(facts, 0.0, th, anchor=anchor.box)):
            return blocked(
                BLOCK_M7_HITS, "cung chạm hộp món khác, mặt người hoặc chữ in sẵn của cảnh"
            )
        return None
    drift = drift_over(
        facts.cut_profile,
        (float(window[0]), float(window[1])),
        facts.keyframe_ms,
        facts.duration_ms,
    )
    problem = _still_problem(drift, th)
    if problem:
        return problem
    reach = drift.reach_px if drift else 0.0
    if any(_hit(covered, b) for b in _avoid_boxes(facts, reach, th)):
        return blocked(BLOCK_HITS_BOX, f"chữ {look} đè hộp món, mặt người hoặc chữ in sẵn của cảnh")
    return None


def _words_placement_problem(
    request: LookRequest, left: float, top: float, facts: SceneFacts, window: tuple[int, int],
    th: Thresholds,
) -> str | None:  # fmt: skip
    from vian_studio.rendering.chu_moi_place_b import _slot_reaches

    shape = drawing(request)
    centre = (left + shape.width / 2, top + shape.height / 2)
    boxes = word_boxes(request)
    life = window[1] - window[0]

    def drift_of(word: tuple[float, float]) -> Drift | None:
        shifted = (window[0] + word[0], window[0] + word[1])
        return drift_over(facts.cut_profile, shifted, facts.keyframe_ms, facts.duration_ms)

    def people_of(word: tuple[float, float]) -> list[Rect] | str:
        return track_in_window(facts, (window[0] + word[0], window[0] + word[1]), th)

    reaches = _slot_reaches(len(boxes), life, drift_of, th)
    if isinstance(reaches, str):
        return reaches
    around = slot_people(len(boxes), life, people_of)
    if isinstance(around, str):
        return around
    fixed, moving = _avoid_parts(facts, th)
    for slot, word in enumerate(boxes):
        env = (
            centre[0] + word.envelope[0], centre[1] + word.envelope[1],
            centre[0] + word.envelope[2], centre[1] + word.envelope[3],
        )  # fmt: skip
        covered = _inflate(env, AVOID_PAD_PX)
        hard = [*fixed, *[_inflate(m, reaches[slot]) for m in moving], *around[slot]]
        if any(_hit(covered, b) for b in hard):
            return blocked(
                BLOCK_HITS_BOX, f"từ thứ {slot + 1} của m8 đè hộp món, mặt người hoặc chữ in sẵn"
            )
    return None


def _windows(look: str, text: str, facts: SceneFacts, limits: Thresholds) -> list[tuple[int, int]]:
    """The windows of the scene a still text is planned for, in the order they are tried: the whole
    one (at most still_window_max_ms), then shorter ones, down to still_window_min_ms and never
    under what the look needs, each slid along the scene."""
    top = limits.m8_max_life_ms if look == M8 else limits.still_window_max_ms
    full = min(facts.duration_ms, top)
    units, _ = _unit_counts(look, text)
    floor = max(limits.still_window_min_ms, min_overlay_ms(look, units, limits))
    out = [(0, full)]
    length = full - limits.still_window_step_ms
    while length >= floor:
        for start in range(0, facts.duration_ms - length + 1, limits.still_window_slide_ms):
            out.append((start, start + length))
        length -= limits.still_window_step_ms
    return out


def _plan_over_windows(
    look: str,
    text: str,
    facts: SceneFacts,
    industry: str,
    limits: Thresholds,
    inset: str | None,
    frames: Sequence[Path] | None = None,
    dish_labels: Collection[str] | None = None,
) -> ChuMoiPlan | str:
    """A text that stands still: plan the whole window; when that is refused (the camera moves too
    far, or the room is not there) try shorter ones. The reason returned is the whole window's."""
    if look == M12 and inset is not None:
        why = inset_file_problem(inset, limits)
        if why:
            return blocked(BLOCK_M12_INSET, why)
    first: str | None = None
    for window in _windows(look, text, facts, limits):
        plan = _plan_in_window(look, text, facts, industry, limits, window, frames, dish_labels)
        if not isinstance(plan, str):
            if look == M12 and inset is None:
                plan = replace(plan, note="cần ảnh món phụ (opts.inset) trước khi dựng")
            return plan
        if first is None:
            first = plan
        if block_code(plan) in (BLOCK_MOTION_UNKNOWN, BLOCK_M8_NO_WORDS, BLOCK_M8_MIN_SIZE):
            return plan  # a shorter window cannot help
    return first or blocked(BLOCK_NO_ROOM, "không có cửa sổ nào đủ yên")


def _plan_in_window(
    look: str,
    text: str,
    facts: SceneFacts,
    industry: str,
    limits: Thresholds,
    window: tuple[int, int],
    frames: Sequence[Path] | None = None,
    dish_labels: Collection[str] | None = None,
) -> ChuMoiPlan | str:
    start, end = window
    if look == M8:
        if industry == INDUSTRY_FOOD:  # the detector may have missed the food: no dish, no words
            missing = dish_problem(facts, (float(start), float(end)), dish_labels, limits)
            if missing:
                return missing
        plan = _plan_scatter(text, facts, industry, limits, window, frames)
    else:
        drift = drift_over(
            facts.cut_profile, (float(start), float(end)), facts.keyframe_ms, facts.duration_ms
        )
        problem = _still_problem(drift, limits)
        if problem:
            return problem
        plan = _plan_box(look, text, facts, industry, limits, drift.reach_px if drift else 0.0)
    if isinstance(plan, ChuMoiPlan):
        plan = replace(plan, window_ms=(start, end))
        warning = box_warnings(facts, limits)
        if warning:  # a box over most of the frame was thrown away (a stable code)
            plan = replace(plan, note=(plan.note + " " if plan.note else "") + warning)
        full = min(
            facts.duration_ms, limits.m8_max_life_ms if look == M8 else limits.still_window_max_ms
        )
        if (start, end) != (0, full):
            plan = replace(
                plan,
                note=(plan.note + " " if plan.note else "")
                + f"cửa sổ rút ngắn {start / 1000:g}-{end / 1000:g} s (cả cửa sổ bị chặn)",
            )
    return plan


STILL_LOOKS = frozenset({M1, M2, M6, M9, M12})  # m8 plans per word, m7 has its own camera check


def _still_problem(drift: Drift | None, limits: Thresholds) -> str | None:
    """Why a text that stands still cannot be shown over this shot: the camera's path is unknown
    (`chu_moi_motion_unknown`) or longer than the threshold while it shows
    (`chu_moi_camera_moves`). None: it holds still enough."""
    if drift is None:
        return blocked(
            BLOCK_MOTION_UNKNOWN,
            "chưa đo được chuyển động máy quay của cảnh (cut_profile trống): không biết vật chính "
            "ở đâu lúc chữ hiện, chưa dùng kiểu chữ mới",
        )
    if drift.window_px > limits.still_text_max_drift_px:
        return blocked(
            BLOCK_CAMERA_MOVES,
            f"máy quay chuyển động {drift.window_px:.0f} px trong lúc chữ hiện (cho phép "
            f"{limits.still_text_max_drift_px:g} px): chữ đứng yên sẽ rơi lên vật chính",
        )
    return None


def _plan_scatter(
    text: str,
    facts: SceneFacts,
    industry: str,
    limits: Thresholds | None = None,
    window: tuple[int, int] | None = None,
    frames: Sequence[Path] | None = None,
) -> ChuMoiPlan | str:
    """m8: the block's centre, its scale and how many of the given phrases it keeps
    (decision 36). The words are the text's: the code has none of its own."""
    fixed, moving = _avoid_parts(facts, limits)
    hard = [*fixed, *moving]
    soft = soft_boxes(facts, limits)
    start, end = window if window is not None else (0, facts.duration_ms)

    def drift_of(
        word: tuple[float, float],
    ) -> Drift | None:  # a word's window, from the overlay's start
        return drift_over(
            facts.cut_profile,
            (start + word[0], start + word[1]),
            facts.keyframe_ms,
            facts.duration_ms,
        )

    def people_of(word: tuple[float, float]) -> list[Rect] | str:
        # hard for m8: a word lies on the background only, never where a person can be while it
        # shows (every keyframe of the word's window)
        return track_in_window(facts, (start + word[0], start + word[1]), limits)

    found = plan_m8(
        m8_phrases(text),
        end - start,
        fixed,
        moving,
        soft,
        industry,
        ink_box,
        limits,
        drift_of,
        frames,
        people_of=people_of,
    )
    if isinstance(found, str):
        return found
    x, y, scale, listed = found
    fx, fy = _fraction(x, y)
    note = "" if hard else "đã dò vùng nhưng không thấy món hay mặt người: đặt theo giữa khung"
    return ChuMoiPlan(
        M8,
        fx,
        fy,
        _scale_of(round(scale * DEFAULT_SIZE[M8]), M8),
        "center",
        bool(hard),
        note,
        listed,
    )


def m8_people_tracked(scene: object, settings: "Settings | None" = None) -> bool:
    """True when the track pass has looked at `scene` on every moment of it
    (`intelligence.regions.people_tracked`: a `Scene` row, or `SceneFacts`). m8 is not feasible on
    a scene for which this is False (B1b round 8, decision 19/12): B5 asks this before it
    offers m8, and `feasible_m8` / `plan_look` answer `chu_moi_motion_unknown` for it. A scene
    that does not list its keyframes is not tracked."""
    facts = facts_of(scene, settings)
    return people_tracked(facts.regions, facts.keyframes, facts.duration_ms)


def _feasible(
    look: str,
    scene: object,
    text: str,
    industry: str,
    thresholds: Mapping[str, float] | Thresholds | None = None,
    round_labels: Collection[str] | None = None,
) -> tuple[bool, str]:
    plan = plan_look(look, scene, text, industry, thresholds=thresholds, round_labels=round_labels)
    if isinstance(plan, str):
        return False, plan
    return True, plan.note or "đủ chỗ và đủ thời gian"


def feasible_m1(
    scene: object,
    text: str,
    industry: str = DEFAULT_INDUSTRY,
    thresholds: Mapping[str, float] | Thresholds | None = None,
) -> tuple[bool, str]:
    return _feasible(M1, scene, text, industry, thresholds)


def feasible_m2(
    scene: object,
    text: str,
    industry: str = DEFAULT_INDUSTRY,
    thresholds: Mapping[str, float] | Thresholds | None = None,
) -> tuple[bool, str]:
    return _feasible(M2, scene, text, industry, thresholds)


def feasible_m7(
    scene: object,
    text: str,
    industry: str = DEFAULT_INDUSTRY,
    thresholds: Mapping[str, float] | Thresholds | None = None,
    round_labels: Collection[str] | None = None,
) -> tuple[bool, str]:
    return _feasible(M7, scene, text, industry, thresholds, round_labels)


def feasible_m9(
    scene: object,
    text: str,
    industry: str = DEFAULT_INDUSTRY,
    thresholds: Mapping[str, float] | Thresholds | None = None,
) -> tuple[bool, str]:
    return _feasible(M9, scene, text, industry, thresholds)


def feasible_m6(
    scene: object,
    text: str,
    industry: str = DEFAULT_INDUSTRY,
    thresholds: Mapping[str, float] | Thresholds | None = None,
) -> tuple[bool, str]:
    return _feasible(M6, scene, text, industry, thresholds)


def feasible_m8(
    scene: object,
    text: str,
    industry: str = DEFAULT_INDUSTRY,
    thresholds: Mapping[str, float] | Thresholds | None = None,
) -> tuple[bool, str]:
    return _feasible(M8, scene, text, industry, thresholds)


def feasible_m12(
    scene: object,
    text: str,
    industry: str = DEFAULT_INDUSTRY,
    thresholds: Mapping[str, float] | Thresholds | None = None,
) -> tuple[bool, str]:
    return _feasible(M12, scene, text, industry, thresholds)


FEASIBLE: dict[str, Callable[..., tuple[bool, str]]] = {
    M1: feasible_m1, M2: feasible_m2, M6: feasible_m6, M7: feasible_m7, M8: feasible_m8,
    M9: feasible_m9, M12: feasible_m12,
}  # fmt: skip


# ---- the layout of an overlay ------------------------------------------------------------------
def with_scrim_under(looked: LookText) -> LookText:
    """`looked` with its scrim laid under the picture, for a motion that moves the one picture (the
    generic fade, pop and slide in, or the fade a look falls back to): without this the scrim, which
    is not a part of the resting picture, would be left out. The ink stays where it is. A look with
    no scrim is returned as it is."""
    merged = picture_with_scrim(looked.request)
    if merged is None:
        return looked
    picture, dx, dy = merged
    old = looked.layout
    layout = replace(
        old,
        width=picture.width,
        height=picture.height,
        left=old.left - dx,
        top=old.top - dy,
        center_x=old.left - dx + picture.width / 2,
    )
    return replace(
        looked, picture=picture, layout=layout, centre_y=old.top - dy + picture.height / 2
    )


def chu_moi_look_text(
    overlay: "TextOverlay", industry: str, opts: ChuMoiOpts | None = None
) -> LookText | str:
    """`overlay` drawn as its chu-moi look (picture, request and box), or why it is drawn as plain
    text instead. The box is the picture's own (shadow included) in the zone of these looks; a
    placement says where its centre is and (scale) how big the text is; without one the position
    (top, middle, bottom) of the overlay's style does, as for every look."""
    short = overlay_short_problem(
        overlay.look or "", " ".join(overlay.text.split()), overlay.end_ms - overlay.start_ms,
        DEFAULT_THRESHOLDS,
    )  # fmt: skip
    if short and (overlay.look or "") in CHU_MOI_LOOKS:
        return short
    placement = overlay.placement
    spot = (
        None
        if placement is None
        else (placement.x, placement.y, placement.scale, placement.rotation)
    )
    return _layout(
        overlay.text, overlay.style, overlay.position, spot, overlay.look or "", industry, opts
    )


@lru_cache(maxsize=128)
def _layout(
    text: str,
    style: str,
    position: str | None,
    spot: tuple[float, float, float, float] | None,
    look: str,
    industry: str,
    treatment: ChuMoiOpts | None,
) -> LookText | str:
    from vian_studio.planning.formats import DEFAULT_TEXT_POSITION

    if look not in CHU_MOI_LOOKS:
        return blocked(BLOCK_NOT_A_LOOK, f"{look!r} is not a chu-moi look")
    text = " ".join(text.split())
    problem = text_problem(look, text)
    if problem:
        return problem
    if spot is not None and spot[3] != 0:
        return blocked(
            BLOCK_TURNED,
            f"look {look} does not turn (the pieces move apart); its placement has a turn",
        )
    scale = 1.0 if spot is None else spot[2]
    align = "center"
    if look == M2:
        align = "right" if spot is not None and spot[0] >= 0.5 else "left"
    if look == M12:  # the demo's cloud is on the right; a placement left of the middle mirrors it
        align = "left" if spot is not None and spot[0] < 0.5 else "right"
    extra = treatment or ChuMoiOpts()
    if look == M12:
        if not extra.inset:
            return blocked(
                BLOCK_M12_NO_INSET, "m12 needs the picture of another dish (opts.inset): none given"
            )
        why = inset_file_problem(extra.inset)
        if why:
            return blocked(BLOCK_M12_INSET, why)
    opts = ChuMoiOpts(
        industry, align, extra.scrim, extra.dark, extra.inset, extra.scrims, extra.dropped
    )
    size = _size_of(scale, look)
    room_w, room_h = ZONE_RIGHT - ZONE_LEFT, ZONE_BOTTOM - ZONE_TOP
    while True:
        request = LookRequest(look, (text,), accent=DEFAULT_ACCENT, max_size=size, opts=opts)
        if look in MIN_SIZES and FITTED_SIZE[look](request) < MIN_SIZES[look]:  # never shrunk
            return blocked(
                MIN_SIZE_CODES[look],
                f"{look} would be drawn at {FITTED_SIZE[look](request)} px, under its floor of "
                f"{MIN_SIZES[look]} px (the text is not shrunk to fit)",
            )
        ink = ink_box(request)
        if ink[2] - ink[0] <= room_w and ink[3] - ink[1] <= room_h:
            break
        if size - 4 < MIN_SIZE:
            return blocked(
                BLOCK_TOO_BIG, f"the picture is bigger than the safe zone even at {size} px"
            )
        size -= 4
    picture: LookPng = look_png(request)
    w, h = picture.width, picture.height
    if spot is not None:
        cx, cy = spot[0] * REF_WIDTH, spot[1] * REF_HEIGHT
    else:  # the ink (what is seen) sits where the position says, as the plain text does
        anchor, y = POSITION_ANCHORS[position or DEFAULT_TEXT_POSITION.get(style, "top")]
        if align == "left":
            cx = ZONE_LEFT - ink[0] + w / 2
        elif look == M12:
            cx = ZONE_RIGHT - ink[2] + w / 2
        else:
            cx = REF_WIDTH / 2 - (ink[0] + ink[2] - w) / 2
        if anchor == "top":
            cy = y - ink[1] + h / 2
        elif anchor == "bottom":
            cy = y - ink[3] + h / 2
        else:
            cy = y - (ink[1] + ink[3] - h) / 2
    # the ink stays inside the zone of these looks, the whole picture inside the frame
    cx = min(max(cx, ZONE_LEFT - ink[0] + w / 2), ZONE_RIGHT - ink[2] + w / 2)
    cy = min(max(cy, ZONE_TOP - ink[1] + h / 2), ZONE_BOTTOM - ink[3] + h / 2)
    cx = min(max(cx, w / 2), REF_WIDTH - w / 2)
    cy = min(max(cy, h / 2), REF_HEIGHT - h / 2)
    layout = TextLayout(
        style=style, lines=request.lines, font_size=size, width=w, height=h,
        left=math.floor(cx - w / 2), top=math.floor(cy - h / 2), problems=(),
        anchor="center", center_x=cx,
    )  # fmt: skip
    return LookText(request, 0.0, picture, layout, cy)
