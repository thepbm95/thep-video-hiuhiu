"""B1b rounds 7-8 (the notes 9a, decision 19/12): m8 keeps off the people AND the main thing
on every moment of a word's window, and does not follow them across a cut of the clip.

The detector looks at one keyframe of a scene, so a person who walks through the shot (or a cake
that is not a dish label) was only where that one picture saw them. The track pass
(`regions["people_track"]`, `regions["track_cuts_ms"]`) looks at every keyframe and at the frame
halfway between each two; for each word the planner takes the UNION of the person boxes, heads and
things of the moments that lie in the word's window and the ones just before and after it (in the
same shot), each grown by how far the camera travelled between that moment and the window
(`chu_moi_drift`). A scene not looked at on all its moments: `chu_moi_motion_unknown` (m8 is not
feasible on it); a cut inside a word's window: `chu_moi_motion_cut`; people and things that fill
the room: `chu_moi_no_room`. No threshold moves.
"""

from typing import Any

import pytest

from vian_studio.intelligence.regions import TRACK_VERSION, people_tracked, track_points
from vian_studio.models import Scene
from vian_studio.rendering.chu_moi_drift import drift_over
from vian_studio.rendering.chu_moi_opts import BLOCK_CODES, ChuMoiOpts, block_code
from vian_studio.rendering.chu_moi_place import (
    SceneFacts,
    facts_of,
    feasible_m8,
    m8_people_tracked,
    placement_problem,
    plan_look,
)
from vian_studio.rendering.chu_moi_place_b import track_in_window, word_boxes
from vian_studio.rendering.text_looks import LookRequest
from vian_studio.rendering.text_looks_chu_moi import DEFAULT_SIZE, drawing
from vian_studio.rendering.thresholds import DEFAULT_THRESHOLDS

STILL = {"fps": 10, "camera": [0.0] * 400, "segments": []}
TEXT = "nóng hổi, thơm lừng, đậm vị, ngon cơm"
KEYFRAMES = ("scenes/s/keyframe_01.webp", "scenes/s/keyframe_02.webp", "scenes/s/keyframe_03.webp")
DURATION = 8_000  # keyframes at 0, 4000 and 8000 ms, the frames between them at 2000 and 6000
A, M1, B, M2, C = KEYFRAMES[0], "@2000", KEYFRAMES[1], "@6000", KEYFRAMES[2]
Box = tuple[float, float, float, float]


def box(label: str, b: Box, score: float = 0.6) -> dict[str, Any]:
    return {"label": label, "box": list(b), "score": score}


def frame(key: str, people: tuple[Box, ...] = (), faces: tuple[Box, ...] = (),
          things: tuple[tuple[str, Box], ...] = (),
          hands: tuple[tuple[str, Box], ...] = ()) -> dict[str, Any]:  # fmt: skip
    at = dict(track_points(KEYFRAMES, DURATION))[key]
    return {
        "keyframe": "" if key.startswith("@") else key,
        "at_ms": at,
        "faces": [box("face", b) for b in faces],
        "people": [box("person", b) for b in people] + [box(label, b) for label, b in hands],
        # a small bowl below the safe zone on every moment: food m8 needs a dish in its window
        # (round 10) and this one moves nothing
        "things": [box(label, b) for label, b in things] + [box("bowl", DISH_CORNER)],
    }


def scene(
    *,
    middle: tuple[Box, ...] = (),
    seen: dict[str, dict[str, Any]] | None = None,
    cuts: list[int] | None = None,
    profile: Any = STILL,
    tracked: bool = True,
) -> SceneFacts:
    """A scene of three keyframes; the stored regions are those of the middle one. `seen` gives
    the `frame()` entries of some moments; every other moment was looked at and had nothing."""
    regions: dict[str, Any] = {
        "version": "t",
        "keyframe": B,
        "boxes": [],
        "people": [box("person", b) for b in middle],
    }
    if tracked:
        got = seen or {}
        regions["people_track"] = [
            got.get(k) or frame(k) for k, _ in track_points(KEYFRAMES, DURATION)
        ]
        regions["track_cuts_ms"] = cuts or []
        regions["track_version"] = TRACK_VERSION
    return SceneFacts(
        regions, DURATION, cut_profile=profile, keyframe_ms=4_000, keyframes=KEYFRAMES
    )


def to_frame(b: Box) -> Box:
    return (b[0] * 1080, b[1] * 1920, b[2] * 1080, b[3] * 1920)


def meets(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def covered(boxes: list[Box], b: Box, slack: float = 3.0) -> bool:
    return any(
        x[0] - slack <= b[0] and x[1] - slack <= b[1]
        and x[2] + slack >= b[2] and x[3] + slack >= b[3]
        for x in boxes
    )  # fmt: skip


DISH_CORNER: Box = (0.0, 0.93, 0.12, 0.99)
LEFT: Box = (0.05, 0.3, 0.3, 0.8)
RIGHT: Box = (0.65, 0.3, 0.95, 0.8)
MIDDLE: Box = (0.35, 0.3, 0.6, 0.8)


def window_boxes(facts: SceneFacts, window: tuple[float, float]) -> list[Box]:
    got = track_in_window(facts, window)
    assert isinstance(got, list), got
    return got


def test_the_union_is_over_the_moments_that_bracket_the_window() -> None:
    seen = {A: frame(A, (LEFT,)), M1: frame(M1, (MIDDLE,)), B: frame(B, (RIGHT,))}
    facts = scene(seen=seen)
    early = window_boxes(facts, (500, 1_500))  # between the keyframe at 0 and the frame at 2000
    assert covered(early, to_frame(LEFT)) and covered(early, to_frame(MIDDLE))
    assert not covered(early, to_frame(RIGHT))
    between = window_boxes(facts, (2_200, 3_000))  # between the frame at 2000 and keyframe 2
    assert covered(between, to_frame(MIDDLE)) and covered(between, to_frame(RIGHT))
    assert not covered(between, to_frame(LEFT))
    across = window_boxes(facts, (1_500, 2_500))  # the frame at 2000 is inside the window
    assert all(covered(across, to_frame(b)) for b in (LEFT, MIDDLE, RIGHT))


def test_a_person_who_is_only_on_the_frame_between_two_keyframes_is_still_kept_off() -> None:
    """The case of the keyframes alone: nobody on either, a walker in the middle of them."""
    facts = scene(seen={M1: frame(M1, (MIDDLE,))})
    early = window_boxes(facts, (1_000, 1_800))
    assert covered(early, to_frame(MIDDLE))
    free = plan_look("m8", scene(), TEXT, "food")
    assert not isinstance(free, str)
    x0, y0, x1, y1 = word_frames(free)[0]
    walker = (x0 / 1080, y0 / 1920, x1 / 1080, y1 / 1920)  # where the first word would be...
    facts = scene(seen={M1: frame(M1, (walker,))})  # ...but only on the frame at 2 s
    over = stored_problem(free, facts)
    assert over is not None and block_code(over) == "chu_moi_hits_box"
    moved = plan_look("m8", facts, TEXT, "food")
    assert not isinstance(moved, str) and stored_problem(moved, facts) is None
    assert not meets(word_frames(moved)[0], to_frame(walker))


def test_heads_of_every_moment_count_with_the_people() -> None:
    head = (0.1, 0.35, 0.2, 0.45)
    facts = scene(seen={M1: frame(M1, (), (head,))})
    boxes = window_boxes(facts, (1_500, 2_500))
    th = DEFAULT_THRESHOLDS
    w, h = (head[2] - head[0]) * 1080, (head[3] - head[1]) * 1920
    grown = (
        head[0] * 1080 - th.head_side_ratio * w, head[1] * 1920 - th.head_up_ratio * h,
        head[2] * 1080 + th.head_side_ratio * w, head[3] * 1920,
    )  # fmt: skip
    assert covered(boxes, grown)


def test_the_main_thing_is_kept_off_like_a_person() -> None:
    cake = (0.15, 0.55, 0.7, 0.75)
    facts = scene(seen={M1: frame(M1, things=(("cake", cake),))})
    assert covered(window_boxes(facts, (1_500, 2_500)), to_frame(cake))
    weak = SceneFacts(
        {**(facts.regions or {}), "people_track": [
            frame(k, things=(("cake", cake),)) if k == M1 else frame(k)
            for k, _ in track_points(KEYFRAMES, DURATION)
        ]},
        DURATION, cut_profile=STILL, keyframe_ms=4_000, keyframes=KEYFRAMES,
    )  # fmt: skip
    for entry in weak.regions["people_track"]:  # type: ignore[index]
        for thing in entry["things"]:
            thing["score"] = DEFAULT_THRESHOLDS.avoid_min_score - 0.01  # under the dish bar
    assert not covered(window_boxes(weak, (1_500, 2_500)), to_frame(cake))
    huge = scene(seen={M1: frame(M1, things=(("food", (0.0, 0.0, 1.0, 0.95)),))})
    # the whole picture taken for a thing is thrown away: only the corner bowl is left
    assert all(b[1] > 1700 for b in window_boxes(huge, (1_500, 2_500)))


def test_a_word_is_kept_off_the_thing_on_every_moment_of_its_window() -> None:
    free = plan_look("m8", scene(), TEXT, "food")
    assert not isinstance(free, str)
    x0, y0, x1, y1 = word_frames(free)[0]
    on_word = (x0 / 1080, y0 / 1920, x1 / 1080, y1 / 1920)
    facts = scene(seen={M1: frame(M1, things=(("cake", on_word),))})
    over = stored_problem(free, facts)
    assert over is not None and block_code(over) == "chu_moi_hits_box"
    moved = plan_look("m8", facts, TEXT, "food")
    assert not isinstance(moved, str) and stored_problem(moved, facts) is None


def test_each_moment_is_grown_by_the_camera_path_to_the_window() -> None:
    camera = [0.0] * 5 + [2.0] * 40 + [0.0] * 355  # the camera moves between 0.5 s and 4.5 s
    profile = {"fps": 10, "camera": camera, "segments": []}
    facts = scene(seen={A: frame(A, (LEFT,)), M1: frame(M1, (MIDDLE,))}, profile=profile)
    window = (1_000, 1_800)
    boxes = window_boxes(facts, window)
    for b, at in ((LEFT, 0), (MIDDLE, 2_000)):
        drift = drift_over(profile, (1_000.0, 1_800.0), at, DURATION)
        assert drift is not None and drift.reach_px > 0
        x0, y0, x1, y1 = to_frame(b)
        pad = drift.reach_px
        assert covered(boxes, (x0 - pad, y0 - pad, x1 + pad, y1 + pad), slack=1.0)
    still = window_boxes(scene(seen={A: frame(A, (LEFT,))}), window)
    assert covered(still, to_frame(LEFT))  # a still camera: no growth


def test_a_scene_not_looked_at_on_every_moment_is_not_feasible_for_m8() -> None:
    for facts in (
        scene(tracked=False, middle=(MIDDLE,)),  # never looked at (round 6 and older)
        scene(),  # looked at, then a moment was lost, below
    ):
        if facts.regions and "people_track" in facts.regions:
            kept = [e for e in facts.regions["people_track"] if e["at_ms"] != 2_000]
            facts = SceneFacts(
                {**facts.regions, "people_track": kept},
                DURATION,
                cut_profile=STILL,
                keyframe_ms=4_000,
                keyframes=KEYFRAMES,
            )
        why = track_in_window(facts, (1_000, 2_000))
        assert isinstance(why, str) and block_code(why) == "chu_moi_motion_unknown"
        plan = plan_look("m8", facts, TEXT, "food")
        assert isinstance(plan, str) and block_code(plan) == "chu_moi_motion_unknown"
        assert feasible_m8(facts, TEXT)[0] is False
        assert m8_people_tracked(facts) is False
    no_cuts = scene()
    assert no_cuts.regions is not None
    del no_cuts.regions["track_cuts_ms"]  # the round-7 pass: people only, no cuts
    assert m8_people_tracked(no_cuts) is False


def test_a_tracked_scene_with_nobody_in_it_is_feasible() -> None:
    facts = scene()
    assert m8_people_tracked(facts) is True
    assert feasible_m8(facts, TEXT)[0] is True


def test_people_tracked_reads_the_stored_value_and_nothing_else() -> None:
    facts = scene()
    assert people_tracked(facts.regions, KEYFRAMES, DURATION)
    assert not people_tracked(facts.regions, (), DURATION)  # a scene that lists no keyframes
    assert not people_tracked(None, KEYFRAMES, DURATION)
    assert not people_tracked({"version": "t", "keyframe": B, "boxes": []}, KEYFRAMES, DURATION)


def test_a_camera_that_is_not_known_blocks_before_any_person_matters() -> None:
    why = track_in_window(scene(profile=None), (1_000, 2_000))
    assert isinstance(why, str) and block_code(why) == "chu_moi_motion_unknown"


def test_people_and_things_filling_the_union_leave_no_room() -> None:
    top, bottom = (0.0, 0.05, 1.0, 0.5), (0.0, 0.7, 1.0, 0.98)  # each under 70 % of the frame
    only_bottom = scene(middle=(bottom,))
    assert not isinstance(plan_look("m8", only_bottom, TEXT, "food"), str)
    everywhere = {k: frame(k, (top,)) for k in (A, M1, M2, C)}
    why = plan_look("m8", scene(middle=(bottom,), seen=everywhere), TEXT, "food")
    assert isinstance(why, str) and block_code(why) == "chu_moi_no_room"
    things = {k: frame(k, things=(("cake", top),)) for k in (A, M1, M2, C)}
    why = plan_look("m8", scene(middle=(bottom,), seen=things), TEXT, "food")
    assert isinstance(why, str) and block_code(why) == "chu_moi_no_room"


def word_frames(plan: Any) -> list[Box]:
    request = LookRequest(
        "m8", (plan.text,), max_size=round(DEFAULT_SIZE["m8"] * plan.scale), opts=ChuMoiOpts()
    )
    shape = drawing(request)
    left, top = plan.x * 1080 - shape.width / 2, plan.y * 1920 - shape.height / 2
    return [
        (left + shape.width / 2 + w.envelope[0], top + shape.height / 2 + w.envelope[1],
         left + shape.width / 2 + w.envelope[2], top + shape.height / 2 + w.envelope[3])
        for w in word_boxes(request)
    ]  # fmt: skip


def stored_problem(plan: Any, facts: SceneFacts) -> str | None:
    request = LookRequest(
        "m8", (plan.text,), max_size=round(DEFAULT_SIZE["m8"] * plan.scale), opts=ChuMoiOpts()
    )
    shape = drawing(request)
    left, top = plan.x * 1080 - shape.width / 2, plan.y * 1920 - shape.height / 2
    return placement_problem(request, left, top, facts, plan.window_ms or (0, 5_000))


# ---- cuts of the clip (decision 19/12 (c)) ----------------------------------------------


def test_a_cut_inside_the_window_blocks_with_motion_cut_and_no_cut_blocks_nothing() -> None:
    facts = scene(cuts=[3_000])
    why = track_in_window(facts, (2_500, 3_500))
    assert isinstance(why, str) and block_code(why) == "chu_moi_motion_cut"
    assert "chu_moi_motion_cut" in BLOCK_CODES
    assert isinstance(track_in_window(facts, (3_100, 4_000)), list)  # after the cut: fine
    assert isinstance(track_in_window(facts, (1_000, 2_900)), list)  # before it: fine
    assert isinstance(track_in_window(scene(), (2_500, 3_500)), list)


def test_the_planner_keeps_the_words_on_one_side_of_a_cut() -> None:
    facts = scene(cuts=[1_500])
    plan = plan_look("m8", facts, TEXT, "food")
    assert not isinstance(plan, str)  # the whole window crosses the cut: a later one is taken
    start, end = plan.window_ms or (0, 0)
    assert not start < 1_500 < end and (start, end) != (0, 5_000)
    # an overlay that was stored across the cut is refused with the same code
    whole = plan_look("m8", scene(), TEXT, "food")
    assert not isinstance(whole, str)
    over = stored_problem(whole, facts)
    assert over is not None and block_code(over) == "chu_moi_motion_cut"


def test_a_scene_cut_all_the_time_is_blocked_with_motion_cut() -> None:
    facts = scene(cuts=[1_000 * k for k in range(1, 8)])
    why = plan_look("m8", facts, TEXT, "food")
    assert isinstance(why, str) and block_code(why) == "chu_moi_motion_cut"
    assert feasible_m8(facts, TEXT)[0] is False


def test_moments_on_the_other_side_of_a_cut_are_not_used() -> None:
    seen = {M1: frame(M1, (LEFT,)), B: frame(B, (RIGHT,))}  # the walker on the first shot only
    facts = scene(seen=seen, cuts=[3_000])
    after = window_boxes(facts, (3_200, 3_900))
    assert covered(after, to_frame(RIGHT)) and not covered(after, to_frame(LEFT))
    before = window_boxes(facts, (1_800, 2_800))
    assert covered(before, to_frame(LEFT)) and not covered(before, to_frame(RIGHT))


# ---- hands and gloves (round 9) ----------------------------------------------------------------


def test_a_hand_or_a_glove_is_kept_off_like_a_person() -> None:
    glove, hand = (0.1, 0.4, 0.3, 0.7), (0.6, 0.3, 0.9, 0.6)
    facts = scene(seen={M1: frame(M1, hands=(("glove", glove), ("hand", hand)))})
    boxes = window_boxes(facts, (1_500, 2_500))
    assert covered(boxes, to_frame(glove)) and covered(boxes, to_frame(hand))


def test_a_word_is_kept_off_a_glove_that_is_only_on_the_frame_between_the_keyframes() -> None:
    free = plan_look("m8", scene(), TEXT, "food")
    assert not isinstance(free, str)
    x0, y0, x1, y1 = word_frames(free)[0]
    on_word = (x0 / 1080, y0 / 1920, x1 / 1080, y1 / 1920)
    facts = scene(seen={M1: frame(M1, hands=(("glove", on_word),))})
    over = stored_problem(free, facts)
    assert over is not None and block_code(over) == "chu_moi_hits_box"
    moved = plan_look("m8", facts, TEXT, "food")
    assert not isinstance(moved, str) and stored_problem(moved, facts) is None


# ---- the camera is measured the same way for every industry (round 9) --------------------------


def test_a_clear_pan_blocks_m8_with_the_same_code_for_food_and_general() -> None:
    pan = {"fps": 10, "camera": [3.0] * 400, "segments": []}  # 30 px a tenth of a second
    facts = scene(profile=pan)
    texts = {"food": TEXT, "general": "tin cậy, gần gũi, chân thật, dễ chịu"}
    codes = {}
    for industry, text in texts.items():
        why = plan_look("m8", facts, text, industry)
        assert isinstance(why, str)
        codes[industry] = block_code(why)
    assert codes == {"food": "chu_moi_camera_moves", "general": "chu_moi_camera_moves"}
    # the same dense measure, window by window: neither industry gets a window the other lacks
    from vian_studio.rendering.chu_moi_place import _plan_in_window, _windows

    th = DEFAULT_THRESHOLDS
    for window in _windows("m8", TEXT, facts, th):
        seen = {
            industry: block_code(r)
            if isinstance(r := _plan_in_window("m8", text, facts, industry, th, window), str)
            else "PASS"
            for industry, text in texts.items()
        }
        assert set(seen.values()) == {"chu_moi_camera_moves"}, (window, seen)


# ---- facts, legacy, thresholds -----------------------------------------------------------------


def test_facts_of_a_scene_row_carries_the_keyframes_and_the_track() -> None:
    track = [frame(k, (LEFT,) if k == A else ()) for k, _ in track_points(KEYFRAMES, DURATION)]
    row = Scene(
        source_video_id="v", start_ms=1_000, end_ms=1_000 + DURATION,
        keyframes=list(KEYFRAMES),
        regions={"version": "t", "keyframe": B, "boxes": [], "people_track": track,
                 "track_cuts_ms": [], "track_version": TRACK_VERSION},
        cut_profile=STILL,
    )  # fmt: skip
    facts = facts_of(row)
    assert facts.keyframes == KEYFRAMES and facts.keyframe_ms == 4_000
    assert m8_people_tracked(row) is True
    assert covered(window_boxes(facts, (500, 1_500)), to_frame(LEFT))


def test_nothing_in_the_thresholds_moved() -> None:
    th = DEFAULT_THRESHOLDS
    assert (th.min_text_contrast, th.thin_font_luma_penalty, th.m8_min_words) == (120, 40, 2)
    assert th.still_text_max_drift_px == 250.0 and th.big_box_share == 0.70
    assert th.avoid_min_score == 0.15  # the dish bar approved in round 5


@pytest.mark.parametrize("keyframes", ((), ("only.webp",)))
def test_a_scene_that_does_not_list_its_keyframes_reads_as_before(
    keyframes: tuple[str, ...],
) -> None:
    regions = {
        "version": "t",
        "keyframe": "only.webp",
        "boxes": [],
        "people": [box("person", MIDDLE)],
    }
    facts = SceneFacts(regions, DURATION, cut_profile=STILL, keyframes=())
    boxes = window_boxes(facts, (1_000, 2_000))
    assert covered(boxes, to_frame(MIDDLE))
