"""Where m8 goes, and what its text may be (B1b; the planner of m6 and m12 is `chu_moi_place`'s own
box search, which they share with m1, m2 and m9).

m8 scatters its phrases round the block's centre (`text_looks_chu_moi_b.M8_SLOTS`, the top and
bottom bands first), so the plan is a search over the block's centre, its scale and how many
phrases it keeps - the renderer draws exactly what the planner tested, from the text and the
placement only:

- every word, over everything it covers while it lives (its box grown by the climb at the top, the
  sway at the sides and AVOID_PAD_PX all round), must keep clear of the hard boxes (the dishes,
  faces and the text already burned into the clip: `chu_moi_place._avoid_boxes`);
- the person boxes (a torso, arms: decision 130) are hard too: a word lies on the background
  only (a wall, an empty table, the empty air), never on a speaker; the boxes are grown by the
  camera's reach like the dishes;
- the soft boxes (everything else the detector found: side dishes, trays, chopsticks) are not
  forbidden but cost: a word over one costs M8_SOFT_PENALTY times the share of the word that lies
  over it (decision 36, design: the small things on the table are soft);
- the whole block stays in the zone of these looks; more phrases beat a bigger block, which beats a
  block close to the main thing.

- the people are looked for on EVERY keyframe of a word's window (B1b round 7, decision 9a): the
  scene's regions come from its middle keyframe, but someone may walk through the shot, so the
  planner takes the UNION of the person boxes and heads of the keyframes that lie in the word's
  window and the ones just before and after it (`people_in_window`), each grown by how far the
  camera went between that keyframe and the window (`chu_moi_drift`). A keyframe that was not
  looked at for people: `chu_moi_motion_unknown`; people that fill the room: `chu_moi_no_room`.

Only the words that can show are checked (a 3 s overlay never reaches the sides' slots).
"""

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vian_studio.intelligence.regions import (
    AVOID_LABELS,
    COOKING_LABELS,
    SERVED_LABELS,
    THING_LABELS,
    SceneRegions,
    people_tracked,
    track_points,
)
from vian_studio.rendering.chu_moi_drift import Drift, drift_over
from vian_studio.rendering.chu_moi_opts import (
    AVOID_PAD_PX,
    BLOCK_CAMERA_MOVES,
    BLOCK_CONTRAST_LOW,
    BLOCK_M8_MIN_SIZE,
    BLOCK_M8_MIN_WORDS,
    BLOCK_M8_NO_WORDS,
    BLOCK_M8_PHRASE,
    BLOCK_MOTION_CUT,
    BLOCK_MOTION_UNKNOWN,
    BLOCK_NO_DISH,
    BLOCK_NO_ROOM,
    BLOCK_TEXT_WORDS,
    FADE_OUT_MS,
    HARD_EXTRA_LABELS,
    M8,
    M8_DROPPED_WORD_COST,
    M8_LIFE_MS,
    M8_MAX_WORDS,
    M8_PHRASE_MAX_CHARS,
    M8_PHRASE_MAX_WORDS,
    M8_RISE_MAX_PX,
    M8_SOFT_PENALTY,
    M8_STEP_MS,
    PLACEMENT_ROUNDING_PX,
    ZONE_BOTTOM,
    ZONE_LEFT,
    ZONE_RIGHT,
    ZONE_TOP,
    ChuMoiOpts,
    block_code,
    blocked,
)
from vian_studio.rendering.look_motion_chu_moi_b import M8_READ_MS, M8_SWAY_PX
from vian_studio.rendering.region_avoid import _to_frame, frame_regions
from vian_studio.rendering.subtitles import REF_HEIGHT, REF_WIDTH
from vian_studio.rendering.text_looks import DEFAULT_ACCENT, LookRequest
from vian_studio.rendering.text_looks_chu_moi import DEFAULT_SIZE, drawing
from vian_studio.rendering.text_looks_chu_moi_b import (
    M8_HALO_LEVELS,
    M8_SIZES,
    m8_halo_gains,
    m8_instances,
    m8_phrases,
    m8_text_luma,
)
from vian_studio.rendering.text_scrim import frame_lumas, luma_p75_in
from vian_studio.rendering.thresholds import DEFAULT_THRESHOLDS, Thresholds

Rect = tuple[float, float, float, float]
GRID_PX = 40  # m8's block is big and its spots are few: a coarse search is enough
SCALES = (1.0, 0.9, 0.8, 0.7, DEFAULT_THRESHOLDS.m8_min_scale)


def m8_text_problem(text: str, limits: Thresholds | None = None) -> str | None:
    """Why `text` cannot be scattered by m8 (a comma list of phrases), or None: fewer than
    M8_MIN_WORDS phrases (`m8_no_words`), more than M8_MAX_WORDS, or a phrase too long."""
    th = limits or DEFAULT_THRESHOLDS
    given = [p.strip() for p in text.split(",") if p.strip()]
    if len(given) < th.m8_min_words:
        return blocked(
            BLOCK_M8_NO_WORDS,
            f"kiểu m8 cần ít nhất {th.m8_min_words} cụm chữ (danh sách cách nhau dấu phẩy) do AI/"
            f"người dùng đưa vào, có {len(given)}",
        )
    if len(given) > M8_MAX_WORDS:
        return blocked(
            BLOCK_TEXT_WORDS, f"có {len(given)} cụm, kiểu m8 rải tối đa {M8_MAX_WORDS} cụm"
        )
    for phrase in given:
        if len(phrase.split()) > M8_PHRASE_MAX_WORDS or len(phrase) > M8_PHRASE_MAX_CHARS:
            return blocked(
                BLOCK_M8_PHRASE,
                f"cụm {phrase!r} dài quá: kiểu m8 nhận mỗi cụm tối đa {M8_PHRASE_MAX_WORDS} từ và "
                f"{M8_PHRASE_MAX_CHARS} ký tự",
            )
    smallest = min(M8_SIZES[: len(given)])
    if smallest < th.m8_min_font_px:  # the words are never made smaller, so the look is refused
        return blocked(
            BLOCK_M8_MIN_SIZE,
            f"chữ m8 nhỏ nhất {smallest} px, dưới cỡ tối thiểu {th.m8_min_font_px} px "
            "(không thu nhỏ chữ)",
        )
    return None


def words_shown(count: int, duration_ms: int) -> int:
    """How many words of m8 are really shown for `count` phrases over `duration_ms`: the words
    that are drawn (`m8_instances`) and start early enough to be read (`words_that_show`)."""
    return min(m8_instances(count), words_that_show(duration_ms))


def keeps_words_on_screen(count: int, life_ms: int) -> bool:
    """True when the words of `count` phrases are still coming until the overlay leaves: a word
    lives M8_LIFE_MS, so the last one that shows (it starts at most M8_READ_MS before the end) must
    start no earlier than M8_LIFE_MS + FADE_OUT_MS before the end; else the screen is empty at the
    end and the look is not chosen (`m8_min_words`)."""
    last_start = M8_STEP_MS * (min(m8_instances(count), words_that_show(life_ms)) - 1)
    return last_start + M8_LIFE_MS >= life_ms - FADE_OUT_MS


def words_that_show(duration_ms: int) -> int:
    """How many words of m8 can be on screen in an overlay of `duration_ms`."""
    return max(0, (duration_ms - M8_READ_MS) // M8_STEP_MS + 1)


def soft_boxes(facts: object, limits: Thresholds | None = None) -> list[Rect]:
    """The boxes of the scene that are not hard: everything else the detector found, in frame px
    (the people are hard for m8: `person_boxes`). `facts` is a `chu_moi_place.SceneFacts`."""
    regions = getattr(facts, "regions", None)
    if not regions:
        return []
    try:
        parsed = SceneRegions.from_json(dict(regions))
    except (KeyError, TypeError, ValueError, IndexError):
        return []
    size = getattr(facts, "keyframe_size", None) or (REF_WIDTH, REF_HEIGHT)
    th = limits or DEFAULT_THRESHOLDS
    kept: set[tuple[float, ...]] = {tuple(round(v, 3) for v in box) for box in parsed.avoid_dish}
    out: list[Rect] = []
    for item in parsed.boxes:  # the people are hard boxes (`person_boxes`), not soft ones
        if tuple(round(v, 3) for v in item.box) in kept:
            continue
        if item.label in (*AVOID_LABELS, *HARD_EXTRA_LABELS) and item.score >= th.avoid_min_score:
            continue  # a dish, pot or wok of that score is a hard box (chu_moi_place._avoid_boxes)
        mapped = _to_frame(item.box, size)
        if mapped is not None:
            out.append(tuple(float(v) for v in mapped))  # type: ignore[arg-type]
    return out


def person_boxes(facts: object, limits: Thresholds | None = None) -> list[Rect]:
    """The person boxes of the scene (a torso, arms: where the detector found someone) in frame px.
    A box over `big_box_share` of the frame is the whole picture taken for a person: thrown away,
    as for the dishes. m8 keeps off them like off the dishes (decision 130). `facts` is a
    `chu_moi_place.SceneFacts`."""
    regions = getattr(facts, "regions", None)
    if not regions:
        return []
    try:
        parsed = SceneRegions.from_json(dict(regions))
    except (KeyError, TypeError, ValueError, IndexError):
        return []
    size = getattr(facts, "keyframe_size", None) or (REF_WIDTH, REF_HEIGHT)
    th = limits or DEFAULT_THRESHOLDS
    out: list[Rect] = []
    for item in parsed.people:
        mapped = _to_frame(item.box, size)
        if mapped is None:
            continue
        box = tuple(float(v) for v in mapped)
        if (box[2] - box[0]) * (box[3] - box[1]) / (REF_WIDTH * REF_HEIGHT) > th.big_box_share:
            continue
        out.append(box)  # type: ignore[arg-type]
    return out


def head_box(face: Rect, limits: Thresholds | None = None) -> Rect:
    """A face box grown to the head: up by `head_up_ratio` of its height (hair, forehead), sideways
    by `head_side_ratio` of its width on each side; the chin stays where it is."""
    th = limits or DEFAULT_THRESHOLDS
    width, height = face[2] - face[0], face[3] - face[1]
    return (
        face[0] - th.head_side_ratio * width,
        face[1] - th.head_up_ratio * height,
        face[2] + th.head_side_ratio * width,
        face[3],
    )


def _frame_boxes(
    frame: Any, size: tuple[int, int], th: Thresholds, *, with_things: bool
) -> list[Rect]:
    """The person boxes, heads and (`with_things`) things to keep off of one frame of the track
    (`TrackFrame`-like: `people`, `faces`, `things` of `RegionBox`es), in frame px. A box over
    `big_box_share` of the frame is the whole picture taken for something: thrown away (as for the
    dishes). A thing counts from `avoid_min_score`, like a dish."""
    out: list[Rect] = []
    for item in frame.people:
        mapped = _to_frame(item.box, size)
        if mapped is not None:
            out.append(tuple(float(v) for v in mapped))  # type: ignore[arg-type]
    if with_things:
        for item in frame.things:
            mapped = _to_frame(item.box, size) if item.score >= th.avoid_min_score else None
            if mapped is not None:
                out.append(tuple(float(v) for v in mapped))  # type: ignore[arg-type]
    seen = frame_regions(
        {
            "version": "-",
            "keyframe": "-",
            "boxes": [],
            "faces": [face.to_json() for face in frame.faces],
        },
        lambda _keyframe: size,
    ).faces  # the faces to keep off: from FACE_MIN_SCORE, padded as for every other look
    out += [head_box(tuple(float(v) for v in f), th) for f in seen]  # type: ignore[arg-type]
    return [
        box
        for box in out
        if (box[2] - box[0]) * (box[3] - box[1]) / (REF_WIDTH * REF_HEIGHT) <= th.big_box_share
    ]


def _window_samples(
    facts: object, window: tuple[float, float], th: Thresholds
) -> "list[tuple[int | None, Any]] | str | None":
    """The moments of the track that a window needs (see `track_in_window`), as (ms, frame) with
    the frame's people, faces, things and dishes; a reason string when the window cannot be known
    (a cut inside it, a scene not tracked); None when the scene has no readable regions."""
    regions = getattr(facts, "regions", None)
    if not regions:
        return None
    try:
        parsed = SceneRegions.from_json(dict(regions))
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    duration = int(getattr(facts, "duration_ms", 0))
    names: Sequence[str] = tuple(getattr(facts, "keyframes", ()) or ())
    start, end = window
    cuts = parsed.track_cuts_ms or ()
    if any(start < c < end for c in cuts):
        return blocked(
            BLOCK_MOTION_CUT,
            f"clip cắt cảnh lúc {', '.join(f'{c / 1000:g}' for c in cuts if start < c < end)} s "
            "trong lúc chữ hiện: không theo dõi vật qua điểm cắt",
        )
    samples: list[tuple[int | None, Any]] = []
    if not names:  # the one keyframe that is known: what the regions say, as before round 7
        samples.append(
            (
                getattr(facts, "keyframe_ms", None),
                _TrackLike(parsed.people, parsed.faces, (), parsed.boxes),
            )
        )
    else:
        if not people_tracked(regions, names, duration):
            return blocked(
                BLOCK_MOTION_UNKNOWN,
                "chưa dò người và vật chính trên mọi khoảnh khắc của cảnh (people_track): m8 chưa "
                "dùng được (chạy regions_backfill --people-track)",
            )
        by_key = {frame.key: frame for frame in parsed.people_track}
        low = max([c for c in cuts if c <= start], default=None)
        high = min([c for c in cuts if c >= end], default=None)
        moments = [
            (t, key)
            for key, t in track_points(names, duration)
            if (low is None or t > low) and (high is None or t < high)
        ]
        picked: list[tuple[int, str]] = [m for m in moments if start <= m[0] <= end]
        picked += [m for m in moments if m[0] <= start][-1:]
        picked += [m for m in moments if m[0] >= end][:1]
        if not picked:
            return blocked(
                BLOCK_MOTION_UNKNOWN, "không có khoảnh khắc nào đã dò trong cùng một cảnh quay"
            )
        for at, key in dict.fromkeys(picked):
            seen = by_key[key]
            if key == parsed.keyframe:  # the regions' own people count too
                samples.append(
                    (
                        at,
                        _TrackLike(
                            (*seen.people, *parsed.people),
                            (*seen.faces, *parsed.faces),
                            seen.things,
                            (*seen.things, *parsed.boxes),
                        ),
                    )
                )
            else:
                samples.append((at, _TrackLike(seen.people, seen.faces, seen.things, seen.things)))
    return samples


def track_in_window(
    facts: object, window: tuple[float, float], limits: Thresholds | None = None
) -> list[Rect] | str:
    """Where a person or the main thing can be while something is shown from `window[0]` to
    `window[1]` ms of the scene (B1b rounds 7-8): the UNION of the person boxes, heads and things
    (frame px) of every moment of the track (`chu_moi_place.SceneFacts`: each keyframe and the
    frame halfway between each two, `intelligence.regions.track_points`) that lies in the window,
    plus the nearest one before and after it, each grown by how far the camera travelled between
    that moment and the window (`chu_moi_drift.drift_over`).

    - the clip cuts inside the window (`regions["track_cuts_ms"]`): `chu_moi_motion_cut`, the words
      are not followed across a cut; moments on the other side of a cut are not used for a window
      that lies between two cuts;
    - a scene that was not looked at on all its moments (`people_tracked`), or a camera that is not
      known: `chu_moi_motion_unknown` (the reason string, not a list).
    A scene that does not list its keyframes has the one keyframe its regions were found on (its
    boxes are grown from `facts.keyframe_ms`, as for the dishes), and no things."""
    th = limits or DEFAULT_THRESHOLDS
    samples = _window_samples(facts, window, th)
    if samples is None:
        return []
    if isinstance(samples, str):
        return samples
    size = getattr(facts, "keyframe_size", None) or (REF_WIDTH, REF_HEIGHT)
    duration = int(getattr(facts, "duration_ms", 0))
    out: list[Rect] = []
    for moment, found in samples:
        drift = drift_over(getattr(facts, "cut_profile", None), window, moment, duration)
        if drift is None:
            return blocked(BLOCK_MOTION_UNKNOWN, "chưa đo được máy quay của cảnh (cut_profile)")
        out += [
            _inflate(b, drift.reach_px) for b in _frame_boxes(found, size, th, with_things=True)
        ]
    return out


def food_dish_labels() -> frozenset[str]:
    """The labels of the dish roles of the food industry: a served dish, a cooking vessel
    (`regions.SERVED_LABELS`, `COOKING_LABELS`) and the food labels of the track pass
    (`THING_LABELS`: cake, food, dish). JOIN POINT with B0c: pass the labels the project's words
    give the dish / vessel role as `dish_labels` instead."""
    return frozenset(SERVED_LABELS + COOKING_LABELS + tuple(spec.key for spec in THING_LABELS))


def dish_problem(
    facts: object,
    window: tuple[float, float],
    labels: "Collection[str] | None" = None,
    limits: Thresholds | None = None,
) -> str | None:
    """The food rule of m8 (B1b round 10, decision 19/12): the window must hold at least one
    dish box (a label of `labels`, default `food_dish_labels`, from `avoid_min_score`, not over
    `big_box_share` of the frame) among the moments of the track that serve it (those in the window
    and the ones just before and after it, in the same shot; the main pass's own boxes count for
    the middle keyframe), else `chu_moi_no_dish`: the detector may have missed the food, and
    words must not land on it. The reason of `track_in_window` (a cut, not looked at) comes back
    as it is. A scene that does not list its keyframes is not asked (None). For the food industry
    only: the caller does not ask for `general`."""
    th = limits or DEFAULT_THRESHOLDS
    if not tuple(getattr(facts, "keyframes", ()) or ()):
        return None
    samples = _window_samples(facts, window, th)
    if samples is None:
        return None
    if isinstance(samples, str):
        return samples
    wanted = frozenset(labels) if labels is not None else food_dish_labels()
    for _moment, found in samples:
        for item in found.dishes:
            area = (item.box[2] - item.box[0]) * (item.box[3] - item.box[1])
            if (
                item.label in wanted
                and item.score >= th.avoid_min_score
                and area <= th.big_box_share
            ):
                return None
    return blocked(
        BLOCK_NO_DISH,
        f"trong {window[0] / 1000:g}-{window[1] / 1000:g} s của cảnh không dò thấy món, đĩa, bát "
        "hay nồi nào (có thể bộ dò sót món): chữ m8 của ngành món ăn không đặt khi chưa biết món "
        "ở đâu, kẻo đè lên món",
    )


@dataclass(frozen=True)
class _TrackLike:
    """The people, faces and things of one moment (the shape `_frame_boxes` reads)."""

    people: Sequence[Any]
    faces: Sequence[Any]
    things: Sequence[Any]
    dishes: Sequence[Any] = ()  # what the dish rule looks at (things, and the main pass's boxes)


def slot_people(
    count: int,
    life_ms: int,
    people_of: Callable[[tuple[float, float]], list[Rect] | str] | None,
) -> list[list[Rect]] | str:
    """For each slot of `count` phrases the boxes of people and things to keep off over every
    window in which its word shows (the union), or the reason (`people_of` gave a string: a cut
    of the clip, or the moments were not looked at) why they cannot be known."""
    boxes: list[list[Rect]] = [[] for _ in range(count)]
    if people_of is None:
        return boxes
    for slot, windows in instance_windows(count, life_ms).items():
        for window in windows:
            found = people_of(window)
            if isinstance(found, str):
                return found
            boxes[slot] += found
    return boxes


@dataclass(frozen=True)
class WordBox:
    box: Rect  # the ink of the word at its slot, from the block's centre
    envelope: Rect  # everything it covers while it lives (climb, sway), unpadded


def word_boxes(request: LookRequest) -> list[WordBox]:
    """Where every word of an m8 `request` is, relative to the centre of its picture."""
    shape = drawing(request)
    out: list[WordBox] = []
    seen: set[int] = set()
    for item in shape.placed:
        slot = int(dict(item.part.meta).get("slot", -1))
        if (
            item.part.kind != "word" or slot in seen
        ):  # a phrase that comes twice stands at one place
            continue
        seen.add(slot)
        ink = item.part.img.getchannel("A").getbbox()
        if ink is None:
            continue
        left = item.x + ink[0] - shape.width / 2
        top = item.y + ink[1] - shape.height / 2
        right = item.x + ink[2] - shape.width / 2
        bottom = item.y + ink[3] - shape.height / 2
        rise = dict(item.part.meta).get("rise", 0.0)
        out.append(
            WordBox(
                (left, top, right, bottom),
                (left - M8_SWAY_PX, top - rise, right + M8_SWAY_PX, bottom),
            )
        )
    return out


def _overlap(a: Rect, b: Rect) -> float:
    wide = min(a[2], b[2]) - max(a[0], b[0])
    high = min(a[3], b[3]) - max(a[1], b[1])
    return wide * high if wide > 0 and high > 0 else 0.0


def _hit(a: Rect, b: Rect) -> bool:
    return _overlap(a, b) > 0


def plan_m8(
    phrases: list[str],
    duration_ms: int,
    fixed: list[Rect],
    moving: list[Rect],
    soft: list[Rect],
    industry: str,
    ink_of: object,
    limits: Thresholds | None = None,
    drift_of: Callable[[tuple[float, float]], Drift | None] | None = None,
    frames: Sequence[Path] | None = None,
    people: Sequence[Rect] = (),
    people_of: Callable[[tuple[float, float]], list[Rect] | str] | None = None,
) -> tuple[float, float, float, str] | str:
    """(x, y of the block's centre in frame px, scale, the text to draw) or the reason why not.
    `phrases` are the words (`choose_phrases`); words are never made smaller to fit: when a block
    has no room, the last words are dropped, down to M8_MIN_WORDS.
    `fixed` are the boxes that stay on the screen (the text burned into the clip), `moving` the
    ones that go with the camera (dishes, faces): each word keeps off the `moving` ones grown by
    how far they can be from their place on the keyframe while THAT word shows (`drift_of(window)`,
    `chu_moi_drift.drift_over`): a word is on screen M8_LIFE_MS, so the words of a panning shot
    do not all see the thing where the keyframe saw it. No data (`drift_of` says None):
    `chu_moi_motion_unknown`; a word whose window the camera travels more than the threshold:
    that count of phrases is refused, and if none is left, `chu_moi_camera_moves`.
    `people` are the person boxes: hard like `moving` (they go with the camera) but they do not
    count as "the main thing" the block stays near. `people_of(window)` (`people_in_window`,
    `window` as for `drift_of`) gives the boxes of the people over a word's window, already grown
    by the camera's reach and taken over every keyframe of the window: hard for that word; a
    string is a block (`chu_moi_motion_unknown`) and ends the plan.
    `frames` (the keyframes of the overlay's window, B5 gives them): a word that no halo level can
    make readable on some frame (`readable_level`) is dropped; a place that would leave fewer than
    `m8_min_words` words is not taken (a place that keeps every word costs less than one that drops
    some); none left and some were refused for that: `chu_moi_contrast_low`.
    `ink_of(request)` is `chu_moi_place.ink_box` (passed in: this module cannot import it)."""
    th = limits or DEFAULT_THRESHOLDS
    life = min(duration_ms, th.m8_max_life_ms)  # the overlay of m8 is planned at most this long
    reach = min(len(phrases), words_that_show(life))
    main = _centre_of(moving)
    scales = (*SCALES[:-1], th.m8_min_scale)
    if words_shown(reach, life) < th.m8_min_words or not keeps_words_on_screen(reach, life):
        return blocked(
            BLOCK_M8_MIN_WORDS,
            f"trong {life / 1000:.1f} s chỉ hiện được {words_shown(reach, life)} từ "
            f"({len(phrases)} cụm), không đủ từ để luôn có chữ trên màn hình "
            f"(cần ít nhất {th.m8_min_words} từ hiện ra, nhiều cụm hơn hoặc overlay ngắn hơn)",
        )
    moved = cut = False
    lumas = frame_lumas(frames) if frames else []
    unreadable = False
    for count in range(reach, th.m8_min_words - 1, -1):
        if not keeps_words_on_screen(count, life):
            continue  # with fewer phrases the effect would end before the overlay does
        reaches = _slot_reaches(count, life, drift_of, th)
        if isinstance(reaches, str):
            if block_code(reaches) == BLOCK_MOTION_UNKNOWN:
                return reaches
            moved = True
            continue
        around = slot_people(count, life, people_of)
        if isinstance(around, str):
            if block_code(around) == BLOCK_MOTION_CUT:
                cut = True  # fewer phrases means fewer words and shorter windows: try them
                continue
            return around  # the moments of the window were not looked at
        hard_by_slot = [
            [*fixed, *[_inflate(b, r) for b in [*moving, *people]], *around[slot]]
            for slot, r in enumerate(reaches)
        ]
        listed = ", ".join(phrases[:count])
        shown_slots = min(count, words_that_show(life))
        for scale in scales:
            request = LookRequest(
                M8, (listed,), accent=DEFAULT_ACCENT, max_size=round(DEFAULT_SIZE[M8] * scale),
                opts=ChuMoiOpts(industry=industry),
            )  # fmt: skip
            shape = drawing(request)
            ink = ink_of(request)  # type: ignore[operator]
            boxes = word_boxes(request)
            lights = [m8_text_luma(slot, industry, th) for slot in range(len(boxes))]
            gains = [m8_halo_gains(phrases[slot], slot, industry) for slot in range(len(boxes))]
            if _words_collide(boxes, count):
                continue  # two words that are on screen together would touch
            best = None
            x_lo, x_hi = ZONE_LEFT + shape.width / 2 - ink[0], ZONE_RIGHT + shape.width / 2 - ink[2]
            y_lo, y_hi = (
                ZONE_TOP + shape.height / 2 - ink[1],
                ZONE_BOTTOM + shape.height / 2 - ink[3],
            )
            if x_lo > x_hi or y_lo > y_hi:
                continue
            y = y_lo
            while y <= y_hi + 1e-6:
                x = x_lo
                while x <= x_hi + 1e-6:
                    cost = _cost_at(x, y, boxes, hard_by_slot, soft, main)
                    if cost is not None and lumas:
                        ok = _readable_slots(x, y, boxes, lights, gains, lumas, th)
                        kept_words = sum(ok[:shown_slots])
                        if kept_words < th.m8_min_words:
                            unreadable = True
                            cost = None
                        else:
                            cost += M8_DROPPED_WORD_COST * (shown_slots - kept_words)
                    if cost is not None and (best is None or cost < best[0]):
                        best = (cost, x, y)
                    x += GRID_PX
                y += GRID_PX
            if best is not None:
                return best[1], best[2], scale, listed
    if unreadable:
        return blocked(
            BLOCK_CONTRAST_LOW,
            "chữ không đạt tương phản trên nền ở chỗ nào còn trống (kể cả với viền và bóng đậm "
            f"nhất): còn dưới {th.m8_min_words} từ đọc được, không dùng kiểu m8",
        )
    if cut:
        return blocked(
            BLOCK_MOTION_CUT,
            "clip cắt cảnh trong lúc một từ hiện: chữ m8 không vắt qua điểm cắt, không theo dõi "
            "vật qua cắt",
        )
    if moved:
        return blocked(
            BLOCK_CAMERA_MOVES,
            f"máy quay chuyển động hơn {th.still_text_max_drift_px:g} px trong lúc một từ hiện "
            f"({M8_LIFE_MS / 1000:g} s): chữ đứng yên sẽ rơi lên vật chính",
        )
    return blocked(
        BLOCK_NO_ROOM,
        f"không đặt được ít nhất {th.m8_min_words} cụm chữ rải ngoài hộp món/mặt người/chữ in sẵn "
        f"(mỗi chữ trôi lên {M8_RISE_MAX_PX} px, cách ≥ {AVOID_PAD_PX} px)",
    )


def concurrent_pairs(count: int) -> list[tuple[int, int]]:
    """The pairs of slots (of the `count` phrases) whose words can be on screen together: a word
    lives M8_LIFE_MS and one comes every M8_STEP_MS, so words less than that many places apart in
    the order they come (round the cycle too) meet; with too few phrases to cycle, all of them."""
    near = M8_LIFE_MS // M8_STEP_MS
    pairs = []
    for a in range(count):
        for b in range(a + 1, count):
            gap = b - a
            if count * M8_STEP_MS < M8_LIFE_MS or gap < near or count - gap < near:
                pairs.append((a, b))
    return pairs


def _words_collide(boxes: list[WordBox], count: int) -> bool:
    """True when two words that can be on screen together touch (their envelopes meet)."""
    return any(
        _hit(boxes[a].envelope, boxes[b].envelope) for a, b in concurrent_pairs(count)
        if a < len(boxes) and b < len(boxes)
    )  # fmt: skip


def _centre_of(boxes: list[Rect]) -> tuple[float, float]:
    if not boxes:
        return REF_WIDTH / 2, REF_HEIGHT * 0.47
    return (
        sum((b[0] + b[2]) / 2 for b in boxes) / len(boxes),
        sum((b[1] + b[3]) / 2 for b in boxes) / len(boxes),
    )


def _readable_slots(
    x: float,
    y: float,
    boxes: list[WordBox],
    lights: list[float],
    gains: list[tuple[tuple[float, float], ...]],
    lumas: list[Any],
    th: Thresholds,
) -> list[bool]:
    """For each word, laid with the block's centre at (x, y): can some halo level make it readable
    on EVERY frame (`readable_level`)? A word outside the measured frame counts as readable."""
    result: list[bool] = []
    for word, light, gain in zip(boxes, lights, gains, strict=True):
        box = (x + word.box[0], y + word.box[1], x + word.box[2], y + word.box[3])
        good = True
        for luma in lumas:
            try:
                level = readable_level(luma_p75_in(luma, box), light, gain, th)
            except ValueError:
                break  # outside the measured frame: nothing to say
            if level is None:
                good = False
                break
        result.append(good)
    return result


def _inflate(box: Rect, pad: float) -> Rect:
    return box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad


def instance_windows(count: int, life_ms: int) -> dict[int, list[tuple[float, float]]]:
    """For each slot of `count` phrases the time windows (ms from the start of the overlay) in which
    its word is shown: a word comes every M8_STEP_MS, lives M8_LIFE_MS (cut short by the end of the
    overlay) and only the ones that start early enough to be read are shown."""
    windows: dict[int, list[tuple[float, float]]] = {}
    for j in range(m8_instances(count)):
        start = M8_STEP_MS * j
        if life_ms - start < M8_READ_MS:
            continue
        windows.setdefault(j % count, []).append((start, min(start + M8_LIFE_MS, life_ms)))
    return windows


def _slot_reaches(
    count: int,
    life_ms: int,
    drift_of: Callable[[tuple[float, float]], Drift | None] | None,
    th: Thresholds,
) -> list[float] | str:
    """How far a thing can be from its place on the keyframe while each slot's word shows, or the
    reason (a stable code) why the words cannot stand still over this shot."""
    if drift_of is None:
        return [0.0] * count
    reaches = [0.0] * count
    for slot, windows in instance_windows(count, life_ms).items():
        for window in windows:
            drift = drift_of(window)
            if drift is None:
                return blocked(BLOCK_MOTION_UNKNOWN, "chưa đo được máy quay của cảnh (cut_profile)")
            if drift.window_px > th.still_text_max_drift_px:
                return blocked(BLOCK_CAMERA_MOVES, "máy quay chuyển động trong lúc từ hiện")
            reaches[slot] = max(reaches[slot], drift.reach_px)
    return reaches


def _cost_at(
    x: float, y: float, boxes: list[WordBox], hard: list[list[Rect]], soft: list[Rect],
    main: tuple[float, float],
) -> float | None:  # fmt: skip
    """The cost of the block centred on (x, y): None when a word meets a hard box (the list of its
    slot); else the soft boxes' share plus the distance of the centre from the main thing."""
    cost = 0.2 * (abs(x - main[0]) + abs(y - main[1]))
    for slot, word in enumerate(boxes):
        pad = (
            AVOID_PAD_PX + PLACEMENT_ROUNDING_PX
        )  # so the stored placement still clears by AVOID_PAD_PX
        env = (
            x + word.envelope[0] - pad, y + word.envelope[1] - pad,
            x + word.envelope[2] + pad, y + word.envelope[3] + pad,
        )  # fmt: skip
        if any(_hit(env, b) for b in hard[slot]):
            return None
        area = (word.box[2] - word.box[0]) * (word.box[3] - word.box[1])
        under = (x + word.box[0], y + word.box[1], x + word.box[2], y + word.box[3])
        cost += M8_SOFT_PENALTY * sum(_overlap(under, b) for b in soft) / max(area, 1.0)
    return cost


def readable_level(
    background: float,
    light: float,
    gains: Sequence[tuple[float, float]],
    limits: Thresholds | None = None,
) -> int | None:
    """The mildest halo level (0 to M8_HALO_LEVELS - 1) after which a word of `light` (0-255) is at
    least `min_text_contrast` brighter than what is round it: the picture's luma `background`
    under the word, darkened by the halo (`m8_halo_gains`: background * (1 - g) + edge * g). None
    when even the strongest halo is not enough (a thin, light word on a bright picture): the word
    is dropped. The bar is `thresholds.min_text_contrast` (120, the same as before: no threshold
    was changed for the halo)."""
    th = limits or DEFAULT_THRESHOLDS
    for level, (g, edge) in enumerate(gains[:M8_HALO_LEVELS]):
        if light - (background * (1.0 - g) + edge * g) >= th.min_text_contrast:
            return level
    return None


def word_halo_levels(
    request: LookRequest,
    centre: tuple[float, float],
    frames: Sequence[Path],
    limits: Thresholds | None = None,
) -> tuple[int | None, ...]:
    """The halo level of every word of an m8 `request` laid with the middle of its picture at
    `centre` (frame px): None for a word no halo makes readable. Under each word, on EVERY frame
    given (all the keyframes of the overlay's window): the p75 luma of the frame under the word (its
    box grown by `text_scrim.LUMA_PAD_PX`); the mildest halo after which the word's light
    (`m8_text_luma`, the thin hand font counts lighter than it looks) is `min_text_contrast`
    above what is round it (`readable_level`). Whatever is under the word counts. The worst frame
    decides. Raises OSError or ValueError when a keyframe cannot be read."""
    th = limits or DEFAULT_THRESHOLDS
    industry = request.opts.industry if request.opts else "food"
    phrases = m8_phrases(" ".join(request.lines))
    lumas = frame_lumas(frames)
    levels: list[int | None] = []
    for slot, word in enumerate(word_boxes(request)):
        left, top, right, bottom = word.box
        box = (centre[0] + left, centre[1] + top, centre[0] + right, centre[1] + bottom)
        light = m8_text_luma(slot, industry, th)
        gains = m8_halo_gains(phrases[slot], slot, industry)
        worst = 0
        readable = True
        for luma in lumas:
            level = readable_level(luma_p75_in(luma, box), light, gains, th)
            if level is None:
                readable = False
                break
            worst = max(worst, level)
        levels.append(worst if readable else None)
    return tuple(levels)
