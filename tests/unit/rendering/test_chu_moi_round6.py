"""Round 6 of B1b (decision 116): one check of the scene for every way into `look_text`, the real
size of the keyframes for an ORM `Scene`, m7 drops only the round thing it hugs."""

import math
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from vian_studio.config import Settings
from vian_studio.models import Scene
from vian_studio.rendering.chu_moi_opts import BLOCK_CODES, CHU_MOI_LOOKS, block_code
from vian_studio.rendering.chu_moi_place import (
    SceneFacts,
    _avoid_boxes,
    _request,
    camera_problem,
    facts_of,
    ink_box,
    placement_problem,
    plan_look,
    scene_problem,
)
from vian_studio.rendering.text_looks_chu_moi import DEFAULT_SIZE, drawing

STILL = {"fps": 10, "camera": [0.01] * 400, "segments": [[0, 40000, "still"]]}
KEYFRAME = "scenes/a/keyframe_01.webp"
ROUND = {"label": "bowl", "box": [0.20, 0.45, 0.81, 0.45 + 0.61 * 1080 / 1920], "score": 0.7}
TEXTS = {
    "m1": "Bò nướng lá lốt", "m2": "Chả Tôm Cốm nóng hổi", "m6": "ĐẬM ĐÀ vị nhà",
    "m7": "NGON TRÒN VỊ", "m8": "giòn rụm, xèo, nóng hổi", "m9": "Giòn rụm!",
    "m12": "Bò nướng lá lốt",
}  # fmt: skip


def regions(*boxes: dict[str, Any]) -> dict[str, Any]:
    return {"version": "test", "keyframe": KEYFRAME, "boxes": list(boxes)}


def span(x0: int, y0: int, x1: int, y1: int) -> dict[str, Any]:
    return {"text": "x", "box": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "keyframe": KEYFRAME}


def settings_with_keyframe(tmp_path: Path, size: tuple[int, int] = (540, 960)) -> Settings:
    folder = tmp_path / "scenes" / "a"
    folder.mkdir(parents=True)
    Image.new("RGB", size).save(folder / "keyframe_01.webp")
    return Settings(_env_file=None, data_root=tmp_path)  # type: ignore[call-arg]


def real_scene(ocr: list[Any] | None, regions_: Any, cut_profile: Any = STILL) -> Scene:
    """The model itself, with no attribute added to it."""
    return Scene(
        source_video_id="v", start_ms=0, end_ms=6_000, keyframes=[KEYFRAME], ocr=ocr,
        regions=regions_, cut_profile=cut_profile,
    )  # type: ignore[call-arg]  # fmt: skip


# ---- (b) the real keyframe sizes -------------------------------------------------------------
def test_a_scene_row_gives_the_boxes_of_its_burned_in_text(tmp_path: Path) -> None:
    settings = settings_with_keyframe(tmp_path)
    ocr = [span(50, 100, 250, 160), span(20, 700, 400, 760), span(300, 300, 500, 340)]
    scene = real_scene(ocr, regions())
    assert not hasattr(scene, "keyframe_size")
    facts = facts_of(scene, settings)
    assert facts.source_known and len(facts.source_boxes) == 3  # noqa: PLR2004
    assert facts.keyframe_size == (540, 960)
    assert (100, 200, 500, 320) in facts.source_boxes  # keyframe px x 2: the frame
    for look in ("m1", "m2", "m9"):
        plan = plan_look(look, scene, TEXTS[look], "food", settings=settings)
        assert not isinstance(plan, str), (look, plan)
        request = _request(look, TEXTS[look], "food", round(DEFAULT_SIZE[look] * plan.scale),
                           plan.align)  # fmt: skip
        ink, shape = ink_box(request), drawing(request)
        left, top = plan.x * 1080 - shape.width / 2, plan.y * 1920 - shape.height / 2
        block = (left + ink[0], top + ink[1], left + ink[2], top + ink[3])
        for box in facts.source_boxes:  # clear of every burned-in box, as the other boxes are
            assert (
                block[2] <= box[0] or block[0] >= box[2] or block[3] <= box[1] or block[1] >= box[3]
            ), (look, block, box)


def test_text_whose_keyframe_size_cannot_be_had_is_unknown_not_none(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_root=tmp_path)  # type: ignore[call-arg]
    scene = real_scene([span(50, 100, 250, 160)], regions())  # no keyframe file in the folder
    facts = facts_of(scene, settings)
    assert not facts.source_known and facts.source_boxes == ()
    for look in CHU_MOI_LOOKS:
        why = plan_look(look, scene, TEXTS[look], "food", settings=settings)
        assert isinstance(why, str) and block_code(why) == "chu_moi_source_text_unknown", look
    # without settings a row has no size either: the same refusal, never a silent drop
    bare = facts_of(real_scene([span(1, 1, 9, 9)], regions()))
    assert not bare.source_known
    # no text read at all is fine
    assert facts_of(real_scene(None, regions()), settings).source_known
    assert facts_of(real_scene([], regions()), settings).source_known


# ---- the state of the detector: NULL, broken, probed-empty ------------------------------------
@pytest.mark.parametrize("look", CHU_MOI_LOOKS)
def test_null_and_broken_regions_are_unknown_and_only_a_probed_empty_scene_passes(
    look: str,
) -> None:
    facts = SceneFacts(regions(ROUND | {"role": "round"}), 6_000, cut_profile=STILL)
    assert scene_problem(look, facts, TEXTS[look], window=(0, 5_000)) is None
    for broken in (None, {}, {"version": "x"}, {"keyframe": KEYFRAME, "boxes": "no"},
                   {"keyframe": KEYFRAME, "boxes": [{"label": "bowl"}]}):  # fmt: skip
        state = SceneFacts(broken, 6_000, cut_profile=STILL)
        why = scene_problem(look, state, TEXTS[look], window=(0, 5_000))
        assert why is not None and block_code(why) == "chu_moi_regions_unknown", (look, broken)
    empty = SceneFacts(regions(), 6_000, cut_profile=STILL)  # looked at, nothing in it
    why = scene_problem(look, empty, TEXTS[look], window=(0, 5_000))
    assert why is None if look != "m7" else block_code(why or "") == "m7_no_round_object"


@pytest.mark.parametrize("look", CHU_MOI_LOOKS)
def test_the_planner_and_the_builder_run_the_same_scene_check(look: str) -> None:
    broken = SceneFacts({"keyframe": KEYFRAME, "boxes": "no"}, 6_000, cut_profile=STILL)
    planned = plan_look(look, broken, TEXTS[look], "food", round_labels=("bowl",))
    assert isinstance(planned, str) and block_code(planned) == "chu_moi_regions_unknown"


# ---- (c) m7 drops only the thing it hugs ----------------------------------------------------
def test_m7_keeps_the_text_and_the_faces_that_lie_inside_the_round_thing() -> None:
    bowl = ROUND | {"role": "round"}
    scene = SceneFacts(regions(bowl), 6_000, cut_profile=STILL)
    text = TEXTS["m7"]
    plan = plan_look("m7", scene, text, "food")
    assert not isinstance(plan, str), plan
    request = _request("m7", text, "food", round(DEFAULT_SIZE["m7"] * plan.scale))
    ink, shape = ink_box(request), drawing(request)
    left, top = plan.x * 1080 - shape.width / 2, plan.y * 1920 - shape.height / 2
    anchor = (216.0, 864.0, 875.0, 1523.0)
    # burned-in text over the arc, inside the bowl's box
    inside = (
        round(max(left + ink[0], anchor[0])), round(max(top + ink[1], anchor[1])),
        round(min(left + ink[2], anchor[2])), round(min(top + ink[3], anchor[3])),
    )  # fmt: skip
    assert inside[2] > inside[0] and inside[3] > inside[1]
    covered = SceneFacts(regions(bowl), 6_000, cut_profile=STILL, source_boxes=(inside,))
    kept = _avoid_boxes(covered, 0.0, None, anchor=anchor)
    assert any(all(abs(a - b) < 2 for a, b in zip(box, inside, strict=True)) for box in kept)  # noqa: PLR2004
    assert not any(all(abs(a - b) < 2 for a, b in zip(box, anchor, strict=True)) for box in kept)  # noqa: PLR2004
    refused = plan_look("m7", covered, text, "food")
    assert isinstance(refused, str) and block_code(refused) == "m7_arc_hits_box"
    # a dish seen again inside the bowl's box (not the bowl itself) is kept as a hard box too
    plate = {"label": "plate", "box": [0.3, 0.5, 0.45, 0.55], "score": 0.9}
    two = SceneFacts(regions(bowl, plate), 6_000, cut_profile=STILL)
    assert len(_avoid_boxes(two, 0.0, None, anchor=anchor)) == 1


# ---- camera data that is not what it should be ------------------------------------------------
@pytest.mark.parametrize(
    "profile",
    [
        None, {}, {"fps": 10}, {"fps": 10, "camera": None}, {"fps": 10, "camera": []},
        {"fps": 10, "camera": [None, None]}, {"fps": 10, "camera": [0.1]},
        {"fps": 10, "camera": [0.0] * 20}, {"fps": 10, "camera": ["a"] * 100},
        {"fps": 10, "camera": [-1.0] * 100}, {"fps": 10, "camera": [float("nan")] * 100},
        {"fps": 0, "camera": [0.0] * 100}, {"fps": True, "camera": [0.0] * 100},
        {"fps": 10, "camera": [0.0] * 100, "segments": [[0, 1], [0, 1, "camera", 4]]},
        {"fps": 10, "camera": [0.0] * 100, "segments": [["a", 1, "camera"]]},
    ],
)  # fmt: skip
def test_a_camera_that_is_not_sound_is_unknown_with_no_exception(profile: Any) -> None:
    facts = SceneFacts(regions(ROUND | {"role": "round"}), 6_000, cut_profile=profile)
    why = camera_problem(facts)
    assert why is not None and block_code(why) == "m7_camera_unknown", profile
    planned = plan_look("m7", facts, TEXTS["m7"], "food")
    assert isinstance(planned, str) and block_code(planned) == "m7_camera_unknown"


# ---- an overlay that is too short, and the way an overlay already placed is checked -----------
def test_an_overlay_shorter_than_the_look_needs_is_refused_with_a_code() -> None:
    facts = SceneFacts(regions(), 6_000, cut_profile=STILL)
    for look in ("m1", "m2", "m9", "m6"):
        why = scene_problem(look, facts, TEXTS[look], window=(0, 800))
        assert why is not None and block_code(why) == "chu_moi_overlay_short", look
        assert scene_problem(look, facts, TEXTS[look], window=(0, 5_000)) is None
    assert "chu_moi_overlay_short" in BLOCK_CODES and "chu_moi_hits_box" in BLOCK_CODES


def test_a_placed_overlay_over_a_dish_is_refused_like_the_planner_would() -> None:
    dish = {"label": "plate", "box": [0.2, 0.2, 0.8, 0.4], "score": 0.9}
    facts = SceneFacts(regions(dish), 6_000, cut_profile=STILL)
    request = _request("m1", TEXTS["m1"], "food", DEFAULT_SIZE["m1"])
    shape = drawing(request)
    over = placement_problem(request, 540 - shape.width / 2, 576 - shape.height / 2, facts,
                             (0, 5_000))  # fmt: skip
    assert over is not None and block_code(over) == "chu_moi_hits_box"
    plan = plan_look("m1", facts, TEXTS["m1"], "food")
    assert not isinstance(plan, str)
    left, top = plan.x * 1080 - shape.width / 2, plan.y * 1920 - shape.height / 2
    request = _request("m1", TEXTS["m1"], "food", round(DEFAULT_SIZE["m1"] * plan.scale))
    shape = drawing(request)
    left, top = plan.x * 1080 - shape.width / 2, plan.y * 1920 - shape.height / 2
    assert placement_problem(request, left, top, facts, (0, 5_000)) is None
    assert math.isfinite(left)


def test_the_m9_scrim_is_a_still_under_layer_that_neither_flies_nor_blinks() -> None:
    from vian_studio.rendering.chu_moi_opts import ChuMoiOpts
    from vian_studio.rendering.look_motion_chu_moi import chu_moi_piece_chains
    from vian_studio.rendering.text_looks import LookRequest
    from vian_studio.rendering.text_looks_chu_moi import chu_moi_pieces

    request = LookRequest("m9", ("Giòn rụm!",), opts=ChuMoiOpts(scrim=2))
    pieces = chu_moi_pieces(request)
    assert pieces[0].kind == "scrim"
    chains, _ = chu_moi_piece_chains(
        number=0, sources=list(range(len(pieces))), pieces=pieces, look="m9", union=(600, 200),
        centre=(540.0, 400.0), scale=0.5, fps=25, head="base", life_ms=4_000, start_ms=0,
    )  # fmt: skip
    scrim_overlay = next(c for c in chains if c.startswith("[base]"))
    assert "enable=" not in scrim_overlay  # shown all the time, not by the blur windows of a word
    assert "sin(" not in scrim_overlay and "exp(" not in scrim_overlay  # no fly expression
    assert any("enable=" in c for c in chains)  # the words themselves still do


@pytest.mark.parametrize(("look", "floor"), [("m1", 100), ("m2", 72)])
def test_the_search_tries_exactly_the_floor_size(
    look: str, floor: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The steps of 8 from the default size jumped over 100 (m1) and 72 (m2): the floor itself is
    tried last, and nothing under it."""
    from vian_studio.rendering import chu_moi_place

    sizes: list[int] = []
    real = chu_moi_place._request

    def spy(look_: str, text: str, industry: str, size: int, *rest: Any) -> Any:
        sizes.append(size)
        return real(look_, text, industry, size, *rest)

    monkeypatch.setattr(chu_moi_place, "_request", spy)
    column = (
        {"label": "plate", "box": [0.0, 0.0, 1.0, 0.6], "score": 0.9},
        {"label": "bowl", "box": [0.0, 0.55, 1.0, 0.95], "score": 0.9},
    )
    scene = SceneFacts(regions(*column), 6_000, cut_profile=STILL)
    why = plan_look(look, scene, TEXTS[look], "food")
    assert isinstance(why, str) and block_code(why) == f"{look}_min_size"
    tried = [s for s in sizes if s >= floor - 8]
    assert floor in sizes and min(sizes[1:] or sizes) >= floor, (look, sorted(set(tried)))
    # and a floor that is not on the steps (override) is tried too
    sizes.clear()
    plan_look(look, scene, TEXTS[look], "food", thresholds={f"{look}_min_size_px": floor + 3})
    assert floor + 3 in sizes and min(s for s in sizes if s != sizes[0]) >= floor + 3
