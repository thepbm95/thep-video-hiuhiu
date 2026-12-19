"""B1b round 10 (decision 19/12, option B for a272cbbd): in the food industry the window of
an m8 text must hold at least one dish (a served dish, a cooking vessel, cake or other food: the
roles of `regions`) in the track of that window, else `chu_moi_no_dish`; the detector missed the
bowls under the plastic bag of a272cbbd and the words went on the food. General is unchanged."""

import json
from pathlib import Path
from typing import Any

import pytest

from vian_studio.intelligence.regions import track_points
from vian_studio.models import Scene
from vian_studio.rendering.chu_moi_opts import BLOCK_CODES, ChuMoiOpts, block_code
from vian_studio.rendering.chu_moi_place import (
    SceneFacts,
    _plan_in_window,
    _windows,
    facts_of,
    feasible_m8,
    placement_problem,
    plan_look,
)
from vian_studio.rendering.chu_moi_place_b import food_dish_labels, word_boxes
from vian_studio.rendering.text_looks import LookRequest
from vian_studio.rendering.text_looks_chu_moi import DEFAULT_SIZE, drawing
from vian_studio.rendering.thresholds import DEFAULT_THRESHOLDS

FOOD = "nóng hổi, thơm lừng, đậm vị, ngon cơm"
GENERAL = "tin cậy, gần gũi, chân thật, dễ chịu"
TEXT = {"food": FOOD, "general": GENERAL}
A272 = Path(__file__).parent / "fixtures" / "a272cbbd_scene.json"
STILL = {"fps": 10, "camera": [0.0] * 400, "segments": []}
KEYFRAMES = ("scenes/s/keyframe_01.webp", "scenes/s/keyframe_02.webp", "scenes/s/keyframe_03.webp")
DURATION = 8_000  # moments at 0, 2000, 4000, 6000, 8000
Box = tuple[float, float, float, float]
CORNER: Box = (0.0, 0.93, 0.12, 0.99)  # a small bowl below the safe zone: a dish that moves nothing


def a272() -> SceneFacts:
    """The real scene (regions with the track, the cut profile) as stored in the library copy."""
    data = json.loads(A272.read_text(encoding="utf-8"))
    row = Scene(
        source_video_id="v", start_ms=0, end_ms=data["duration_ms"], keyframes=data["keyframes"],
        regions=data["regions"], cut_profile=data["cut_profile"],
    )  # fmt: skip
    return facts_of(row)


def thing(label: str, b: Box, score: float = 0.6) -> dict[str, Any]:
    return {"label": label, "box": list(b), "score": score}


def frame(key: str, things: tuple[dict[str, Any], ...]) -> dict[str, Any]:
    at = dict(track_points(KEYFRAMES, DURATION))[key]
    return {
        "keyframe": "" if key.startswith("@") else key,
        "at_ms": at, "faces": [], "people": [], "things": list(things),
    }  # fmt: skip


def scene(dishes: dict[str, tuple[dict[str, Any], ...]], main_boxes: Any = ()) -> SceneFacts:
    """Three keyframes, nobody in it; `dishes` gives the things of some moments (the others
    have none)."""
    track = [frame(k, dishes.get(k, ())) for k, _ in track_points(KEYFRAMES, DURATION)]
    regions = {
        "version": "t", "keyframe": KEYFRAMES[1], "boxes": list(main_boxes),
        "people_track": track, "track_cuts_ms": [], "track_version": 2,
    }  # fmt: skip
    return SceneFacts(regions, DURATION, cut_profile=STILL, keyframe_ms=4_000, keyframes=KEYFRAMES)


def everywhere(*things: dict[str, Any]) -> dict[str, tuple[dict[str, Any], ...]]:
    return {k: things for k, _ in track_points(KEYFRAMES, DURATION)}


def code_of(plan: object) -> str | None:
    return block_code(plan) if isinstance(plan, str) else None


# ---- the real scene -----------------------------------------------------------------------------


def test_a272cbbd_has_no_dish_in_the_window_after_the_cuts_and_food_is_refused() -> None:
    facts = a272()
    th = DEFAULT_THRESHOLDS
    late = (5_000, 8_000)  # after the last cut: the bowls under the bag are not in the track
    assert code_of(_plan_in_window("m8", FOOD, facts, "food", th, late)) == "chu_moi_no_dish"
    refused = plan_look("m8", facts, FOOD, "food")
    assert isinstance(refused, str)  # no window of this scene can carry food words
    assert feasible_m8(facts, FOOD, "food")[0] is False


def test_general_is_not_asked_for_a_dish_on_the_same_scene() -> None:
    facts = a272()
    th = DEFAULT_THRESHOLDS
    for window in _windows("m8", GENERAL, facts, th):
        assert code_of(_plan_in_window("m8", GENERAL, facts, "general", th, window)) != (
            "chu_moi_no_dish"
        ), window


def test_the_code_is_one_of_the_stable_codes() -> None:
    assert "chu_moi_no_dish" in BLOCK_CODES
    why = plan_look("m8", scene({}), FOOD, "food")
    assert isinstance(why, str) and block_code(why) == "chu_moi_no_dish"
    assert "món" in why  # the message is in Vietnamese like the other codes


# ---- the rule --------------------------------------------------------------------------------


def test_a_bowl_in_the_track_of_the_window_keeps_food_feasible() -> None:
    facts = scene(everywhere(thing("bowl", CORNER)))
    plan = plan_look("m8", facts, FOOD, "food")
    assert not isinstance(plan, str)
    assert feasible_m8(facts, FOOD, "food")[0] is True


@pytest.mark.parametrize("label", ["bowl", "plate", "pot", "wok", "cake", "food", "dish"])
def test_every_dish_role_label_counts(label: str) -> None:
    assert label in food_dish_labels()
    facts = scene(everywhere(thing(label, CORNER)))
    assert not isinstance(plan_look("m8", facts, FOOD, "food"), str)


def test_what_does_not_count_as_a_dish() -> None:
    th = DEFAULT_THRESHOLDS
    window = (0, 5_000)
    weak = thing("bowl", CORNER, th.avoid_min_score - 0.01)  # under the dish bar
    other = thing("cup", CORNER)  # not a dish role
    huge = thing("dish", (0.0, 0.0, 1.0, 0.95))  # the whole picture taken for a dish
    for box in (weak, other, huge):
        got = _plan_in_window("m8", FOOD, scene(everywhere(box)), "food", th, window)
        assert code_of(got) == "chu_moi_no_dish", box


def test_a_dish_of_the_main_pass_on_the_middle_keyframe_counts_for_its_moment() -> None:
    main = [{"label": "bowl", "box": list(CORNER), "score": 0.6}]
    facts = scene({}, main_boxes=main)
    th = DEFAULT_THRESHOLDS
    # the middle keyframe (4000 ms) is in this window, the main pass saw the bowl there
    assert code_of(_plan_in_window("m8", FOOD, facts, "food", th, (3_000, 5_000))) != (
        "chu_moi_no_dish"
    )
    assert code_of(_plan_in_window("m8", FOOD, facts, "food", th, (0, 1_500))) == "chu_moi_no_dish"


def test_only_the_moments_round_the_window_count() -> None:
    th = DEFAULT_THRESHOLDS
    at_start = scene({KEYFRAMES[0]: (thing("bowl", CORNER),)})
    window = (5_000, 5_800)  # between the moments at 4000 and 6000
    assert code_of(_plan_in_window("m8", FOOD, at_start, "food", th, window)) == "chu_moi_no_dish"
    at_six = scene({"@6000": (thing("bowl", CORNER),)})
    assert code_of(_plan_in_window("m8", FOOD, at_six, "food", th, window)) != "chu_moi_no_dish"


def test_the_dish_roles_can_be_given_by_the_project() -> None:
    """JOIN POINT with B0c: the labels the project's words give the dish / vessel role."""
    facts = scene(everywhere(thing("tray", CORNER)))
    assert isinstance(plan_look("m8", facts, FOOD, "food"), str)
    assert not isinstance(plan_look("m8", facts, FOOD, "food", dish_labels={"tray"}), str)


def test_a_scene_that_does_not_list_its_keyframes_is_not_asked_for_a_dish() -> None:
    regions = {"version": "t", "keyframe": "only.webp", "boxes": []}
    facts = SceneFacts(regions, DURATION, cut_profile=STILL)
    assert not isinstance(plan_look("m8", facts, FOOD, "food"), str)  # as before round 10


def test_a_stored_food_overlay_over_a_window_without_a_dish_is_refused() -> None:
    facts = scene({})
    request = LookRequest("m8", (FOOD,), max_size=round(DEFAULT_SIZE["m8"]), opts=ChuMoiOpts())
    shape = drawing(request)
    left, top = 540 - shape.width / 2, 960 - shape.height / 2
    assert word_boxes(request)
    over = placement_problem(request, left, top, facts, (0, 5_000))
    assert over is not None and block_code(over) == "chu_moi_no_dish"
    general = LookRequest(
        "m8", (GENERAL,), max_size=round(DEFAULT_SIZE["m8"]), opts=ChuMoiOpts(industry="general")
    )
    assert placement_problem(general, left, top, facts, (0, 5_000)) != (
        "chu_moi_no_dish"
    ) and "chu_moi_no_dish" not in str(placement_problem(general, left, top, facts, (0, 5_000)))
