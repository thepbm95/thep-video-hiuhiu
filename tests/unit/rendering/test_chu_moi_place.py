"""Where the chu-moi looks go and whether a scene can have them (B1): the free spot keeps 22 px off
the dish and the face boxes, the arc takes its centre from a round object, and every look answers
`feasible` with a reason; no coordinates are written by hand."""

from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from vian_studio.planning.schemas import Placement, TextOverlay
from vian_studio.rendering.chu_moi_opts import (
    AVOID_PAD_PX,
    BLOCK_CODES,
    CHU_MOI_LOOKS,
    M1_MIN_SIZE_PX,
    M2_MIN_SIZE_PX,
    M7_MAX_CAMERA_DRIFT_PX,
    M7_MAX_PAN_MS,
    TEXT_LIMITS,
    ZONE_BOTTOM,
    ZONE_LEFT,
    ZONE_RIGHT,
    ZONE_TOP,
    ChuMoiOpts,
    block_code,
)
from vian_studio.rendering.chu_moi_place import (
    FEASIBLE,
    ChuMoiPlan,
    SceneFacts,
    _request,
    camera_problem,
    facts_of,
    feasible_m1,
    feasible_m2,
    feasible_m9,
    ink_box,
    text_problem,
)
from vian_studio.rendering.chu_moi_place import (
    feasible_m7 as _feasible_m7,
)
from vian_studio.rendering.chu_moi_place import (
    plan_look as _plan_look,
)
from vian_studio.rendering.chu_moi_place import (
    round_objects as _round_objects,
)
from vian_studio.rendering.look_layout import LookText, look_text
from vian_studio.rendering.look_motion_chu_moi import min_overlay_ms
from vian_studio.rendering.text_looks_chu_moi import (
    DEFAULT_SIZE,
    arc_radius,
    drawing,
    ink_top_bottom,
)

# the labels a project's detector words gave the role "round" (given to the planner, never fixed
# in the code: B0c ROUND_KEYS)
ROUND_LABELS = ("bowl", "plate", "pot", "wok")


def feasible_m7(scene: Any, text: str, industry: str = "food", **more: Any) -> tuple[bool, str]:
    more.setdefault("round_labels", ROUND_LABELS)
    return _feasible_m7(scene, text, industry, **more)


def plan_look(look: str, scene: Any, text: str, industry: str = "food", **more: Any) -> Any:
    more.setdefault("round_labels", ROUND_LABELS)
    return _plan_look(look, scene, text, industry, **more)


def feas(look: str, scene: Any, text: str) -> tuple[bool, str]:
    """FEASIBLE[look] for food; m7 is given the project's round labels."""
    if look == "m7":
        return FEASIBLE[look](scene, text, "food", None, ROUND_LABELS)
    return FEASIBLE[look](scene, text, "food")


def round_objects(scene: Any, labels: Any = ROUND_LABELS) -> Any:
    return _round_objects(scene, labels)


TEXTS = {
    "m1": "Bò nướng lá lốt",
    "m2": "Chả Tôm Cốm nóng hổi",
    "m6": "ĐẬM ĐÀ vị nhà",
    "m7": "NGON TRÒN VỊ",
    "m8": "giòn rụm, xèo, nóng hổi, thơm lừng",
    "m9": "Giòn rụm!",
    "m12": "Bò nướng lá lốt",
}


def regions(*boxes: tuple[str, tuple[float, float, float, float], float]) -> dict[str, Any]:
    return {
        "version": "test",
        "keyframe": "k.webp",
        "boxes": [
            {"label": label, "box": list(box), "score": score} for label, box, score in boxes
        ],
    }


# a plate low in the frame, a pot, a bowl in the top right corner (fractions of the frame)
PLATE = ("plate", (0.15, 0.62, 0.85, 0.92), 0.7)
POT = ("pot", (0.2, 0.30, 0.8, 0.62), 0.8)
BOWL_TOP_RIGHT = ("bowl", (0.55, 0.12, 0.97, 0.30), 0.6)
ROUND_BOWL = ("bowl", (0.20, 0.45, 0.81, 0.45 + 0.61 * 1080 / 1920), 0.7)  # 660 px, round


def profile(per_frame: float = 0.01, kind: str = "still", fps: int = 10) -> dict[str, Any]:
    """A cut profile (`scenes.cut_profile`) of 20 s: the camera shifts `per_frame` px of the proxy
    every frame, and the whole scene is one segment of `kind`."""
    return {
        "fps": fps,
        "camera": [per_frame] * (20 * fps),
        "segments": [[0, 20_000, kind]],
    }


STILL = profile()


def facts(
    *boxes: Any,
    seconds: float = 6.0,
    cut: dict[str, Any] | None = STILL,
    source: tuple[tuple[int, int, int, int], ...] = (),
) -> SceneFacts:
    return SceneFacts(
        regions(*boxes) if boxes else None,
        round(seconds * 1000),
        source_boxes=source,
        cut_profile=cut,
    )


def block_of(plan: ChuMoiPlan, industry: str = "food") -> tuple[float, float, float, float]:
    """The ink box (shadow included) of the planned look in the frame."""
    size = round(DEFAULT_SIZE[plan.look] * plan.scale)
    request = _request(plan.look, TEXTS[plan.look], industry, size, plan.align)
    shape = drawing(request)
    left = plan.x * 1080 - shape.width / 2
    top = plan.y * 1920 - shape.height / 2
    ink = ink_box(request)
    return left + ink[0], top + ink[1], left + ink[2], top + ink[3]


def hits(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


@pytest.mark.parametrize("look", ("m1", "m2", "m9"))
def test_a_block_keeps_22_px_off_every_dish_and_face_box_and_stays_in_the_zone(look: str) -> None:
    scene = facts(PLATE, BOWL_TOP_RIGHT)
    plan = plan_look(look, scene, TEXTS[look])
    assert isinstance(plan, ChuMoiPlan), plan
    assert plan.verified and plan.look == look
    ink = block_of(plan)
    assert ZONE_LEFT <= ink[0] and ink[2] <= ZONE_RIGHT
    assert ZONE_TOP <= ink[1] and ink[3] <= ZONE_BOTTOM
    for _label, (x0, y0, x1, y1), _score in (PLATE, BOWL_TOP_RIGHT):
        box = (x0 * 1080, y0 * 1920, x1 * 1080, y1 * 1920)  # as the detector found them
        padded = (
            ink[0] - AVOID_PAD_PX,
            ink[1] - AVOID_PAD_PX,
            ink[2] + AVOID_PAD_PX,
            ink[3] + AVOID_PAD_PX,
        )
        assert not hits(padded, box), (look, box, ink)


def test_m2_takes_the_free_corner_and_flushes_to_it() -> None:
    right_free = plan_look("m2", facts(("plate", (0.0, 0.1, 0.55, 0.6), 0.8)), TEXTS["m2"])
    left_free = plan_look("m2", facts(("plate", (0.45, 0.1, 1.0, 0.6), 0.8)), TEXTS["m2"])
    assert isinstance(right_free, ChuMoiPlan) and isinstance(left_free, ChuMoiPlan)
    assert (left_free.align, right_free.align) == ("left", "right")
    assert left_free.x < 0.5 < right_free.x


def test_a_dish_where_the_block_would_go_moves_it_or_refuses() -> None:
    blocked = facts(
        ("plate", (0.0, 0.0, 1.0, 0.5), 0.9), ("plate", (0.0, 0.5, 1.0, 1.0), 0.9)
    )  # dishes over the whole frame (each is under 70 % of it)
    for look in ("m1", "m2", "m9"):
        plan = plan_look(look, blocked, TEXTS[look])
        assert isinstance(plan, str) and "chỗ trống" in plan
        ok, reason = FEASIBLE[look](blocked, TEXTS[look], "food")
        assert not ok and reason == plan


def test_faces_are_kept_off_like_dishes() -> None:
    scene = SceneFacts(
        {**regions(PLATE), "faces": [{"label": "face", "box": [0.3, 0.1, 0.7, 0.3], "score": 0.5}]},
        6000,
        cut_profile=STILL,
    )
    plan = plan_look("m1", scene, TEXTS["m1"])
    assert isinstance(plan, ChuMoiPlan)
    face = (324.0, 192.0, 756.0, 576.0)
    ink = block_of(plan)
    assert not hits((ink[0] - 22, ink[1] - 22, ink[2] + 22, ink[3] + 22), face)


PROBED_EMPTY = {"version": "test", "keyframe": "k.webp", "boxes": []}


def test_a_scene_nobody_has_probed_gets_none_of_the_new_looks() -> None:
    for scene in (
        SceneFacts(None, 6000, cut_profile=STILL),
        SceneFacts({}, 6000),
    ):  # SQL NULL, or nothing at all
        for look in CHU_MOI_LOOKS:
            ok, reason = FEASIBLE[look](scene, TEXTS[look], "food")
            assert not ok and "chưa dò" in reason, (look, reason)
            plan = plan_look(look, scene, TEXTS[look])
            assert isinstance(plan, str) and "scenes.regions" in plan


def test_a_probed_scene_with_no_box_gets_m1_m2_m9_at_the_default_spot_and_m7_needs_its_object() -> (
    None
):
    scene = SceneFacts(PROBED_EMPTY, 6000, cut_profile=STILL)
    for look in ("m1", "m2", "m9"):
        plan = plan_look(look, scene, TEXTS[look])
        assert isinstance(plan, ChuMoiPlan) and not plan.verified, plan
        assert "đã dò" in plan.note and "mặc định" in plan.note
        ink = block_of(plan)  # the default spot is inside the zone of these looks
        assert ZONE_LEFT - 1 <= ink[0] and ink[2] <= ZONE_RIGHT + 1  # the placement is rounded
        assert ZONE_TOP - 1 <= ink[1] and ink[3] <= ZONE_BOTTOM + 1
        assert FEASIBLE[look](scene, TEXTS[look], "food")[0]
    ok, reason = feasible_m7(scene, TEXTS["m7"])
    assert not ok and "vật tròn" in reason


def test_m7_puts_the_centre_of_the_arc_on_the_round_object_and_clears_it_by_22_px() -> None:
    scene = facts(ROUND_BOWL)
    plan = plan_look("m7", scene, TEXTS["m7"])
    assert isinstance(plan, ChuMoiPlan), plan
    (thing,) = round_objects(scene)
    size = round(DEFAULT_SIZE["m7"] * plan.scale)
    request = _request("m7", TEXTS["m7"], "food", size)
    shape = drawing(request)
    assert shape.arc_centre is not None
    left = plan.x * 1080 - shape.width / 2
    top = plan.y * 1920 - shape.height / 2
    centre = (left + shape.arc_centre[0], top + shape.arc_centre[1])
    assert centre[0] == pytest.approx(thing.centre[0], abs=2)
    assert centre[1] == pytest.approx(thing.centre[1], abs=2)
    # the lowest tail of any letter stays AVOID_PAD_PX (less size rounding) off the object
    tail = ink_top_bottom(TEXTS["m7"], size)[1]
    assert arc_radius(TEXTS["m7"], size) - tail >= thing.radius + AVOID_PAD_PX - 2
    ink = ink_box(request)
    assert ZONE_LEFT <= left + ink[0] and left + ink[2] <= ZONE_RIGHT
    assert ZONE_TOP <= top + ink[1] and top + ink[3] <= ZONE_BOTTOM


def test_m7_needs_a_round_object_with_room_and_a_text_of_8_to_16_letters() -> None:
    text = TEXTS["m7"]
    assert feasible_m7(SceneFacts(PROBED_EMPTY, 6000), text)[0] is False  # probed, no object
    assert "round" in feasible_m7(SceneFacts(PROBED_EMPTY, 6000), text)[1]
    assert "chưa dò" in feasible_m7(facts(), text)[1]  # not probed at all
    long_bar = ("plate", (0.05, 0.60, 0.95, 0.70), 0.9)  # 10 times wider than high: not round
    assert not feasible_m7(facts(long_bar), text)[0]
    weak = ("bowl", ROUND_BOWL[1], 0.20)  # under the 0.35 score floor of the avoid boxes
    assert not feasible_m7(facts(weak), text)[0]
    assert not feasible_m7(facts(ROUND_BOWL), "NGON")[0]  # 4 letters
    assert not feasible_m7(facts(ROUND_BOWL), "NGON TRÒN VỊ NHÀ MÌNH ĐÓ")[0]  # 17 letters
    ok, reason = feasible_m7(facts(ROUND_BOWL), text)
    assert ok, reason
    high = ("pot", (0.3, 0.02, 0.7, 0.02 + 0.40 * 1080 / 1920), 0.9)  # no sky above it
    ok, reason = feasible_m7(facts(high), text)
    assert not ok and ("vùng an toàn" in reason or "chữ cỡ" in reason)


@pytest.mark.parametrize("look", CHU_MOI_LOOKS)
def test_the_scene_must_last_the_entrance_the_hold_and_the_exit(look: str) -> None:
    boxes: tuple[Any, ...] = (ROUND_BOWL,) if look == "m7" else (BOWL_TOP_RIGHT,)
    if look == "m8":  # four phrases need a clear middle band: a small dish only
        boxes = (("plate", (0.35, 0.5, 0.65, 0.6), 0.8),)
    need = 0
    for seconds in (1.0, 2.0, 2.6, 3.0, 3.5, 4.0, 4.5, 5.5):
        ok, reason = feas(look, facts(*boxes, seconds=seconds), TEXTS[look])
        if ok:
            need = seconds
            break
        assert "cảnh dài" in reason and "giữ rõ 1,2 s" in reason
    assert need > 0
    assert need * 1000 >= min_overlay_ms(look, 1)  # at the least the one-unit entrance + 1.5 s
    # the answer matches the arithmetic exactly
    units = {"m1": 4, "m2": 4, "m6": 2, "m7": 10, "m8": 3, "m9": 2, "m12": 1}[look]
    # (words, lines, title + hand line, letters, phrases, flying words, one cloud)
    edge = min_overlay_ms(look, units)
    assert not feas(look, facts(*boxes, seconds=(edge - 50) / 1000), TEXTS[look])[0]
    assert feas(look, facts(*boxes, seconds=(edge + 50) / 1000), TEXTS[look])[0]


def test_there_is_no_table_of_scene_conditions_only_limits_on_the_text() -> None:
    from vian_studio.rendering import chu_moi_opts, thresholds

    assert set(TEXT_LIMITS) == set(CHU_MOI_LOOKS)
    assert not hasattr(chu_moi_opts, "SCENE_CONDITIONS")  # decision 90: no condition of a clip
    assert not any("free_" in name for name in thresholds.Thresholds.__dataclass_fields__)


def test_the_words_and_letters_of_the_text_are_checked() -> None:
    assert text_problem("m1", "một hai ba bốn năm sáu bảy") is not None
    assert text_problem("m9", "xèo xèo giòn rụm") is not None
    assert text_problem("m9", "") is not None
    assert text_problem("m1", TEXTS["m1"]) is None
    ok, reason = feasible_m1(facts(), "")
    assert not ok and block_code(reason) == "chu_moi_text_empty" and "chữ trống" in reason


def test_facts_come_from_a_scene_row_or_facts() -> None:
    class Row:
        regions = regions(PLATE)
        start_ms = 2_000
        end_ms = 8_500

    got = facts_of(Row())
    assert got.duration_ms == 6_500 and got.regions is not None
    assert facts_of(got) is got
    assert feasible_m9(Row(), TEXTS["m9"])[0] in (True, False)  # a row works as the scene
    assert facts_of(object()).duration_ms == 0 and facts_of(object()).regions is None


# ---- the layout of an overlay (the box the renderer and the validator judge by) -----------------
def overlay(look: str, text: str, **fields: Any) -> TextOverlay:
    return TextOverlay(
        text=text, start_ms=0, end_ms=5000, style="hook_primary", look=look, **fields
    )  # type: ignore[arg-type]


@pytest.mark.parametrize("look", CHU_MOI_LOOKS)
def test_an_overlay_in_a_chu_moi_look_gets_a_box_inside_the_zone(look: str, tmp_path: Path) -> None:
    opts = None
    if look == "m12":  # the cloud needs the picture of another dish
        picture = tmp_path / "dish.png"
        Image.new("RGB", (400, 300), (200, 150, 90)).save(picture)
        opts = ChuMoiOpts(inset=str(picture))
    for place in (
        None,
        Placement(x=0.5, y=0.5),
        Placement(x=0.1, y=0.05),
        Placement(x=0.95, y=0.99),
    ):
        drawn = look_text(overlay(look, TEXTS[look], placement=place), None, opts)
        assert isinstance(drawn, LookText), drawn
        box = drawn.layout
        ink = ink_box(drawn.request)  # what is seen stays in the zone; the empty rim may not
        assert box.left + ink[0] >= ZONE_LEFT - 1 and box.left + ink[2] <= ZONE_RIGHT + 1
        assert box.top + ink[1] >= ZONE_TOP - 1 and box.top + ink[3] <= ZONE_BOTTOM + 1
        assert box.left >= 0 and box.left + box.width <= 1080
        assert box.top >= 0 and box.top + box.height <= 1920
        assert drawn.rotation == 0 and drawn.request.look == look
        assert drawn.request.opts is not None and drawn.request.opts.industry == "food"


def test_the_placement_sets_the_centre_the_size_and_the_side_of_m2() -> None:
    near = look_text(overlay("m1", TEXTS["m1"], placement=Placement(x=0.5, y=0.4)), None)
    far = look_text(overlay("m1", TEXTS["m1"], placement=Placement(x=0.5, y=0.4, scale=0.8)), None)
    assert isinstance(near, LookText) and isinstance(far, LookText)
    assert near.centre_x == pytest.approx(540, abs=1) and near.centre_y == pytest.approx(768, abs=1)
    assert far.layout.width < near.layout.width
    left = look_text(overlay("m2", TEXTS["m2"], placement=Placement(x=0.2, y=0.3)), None)
    right = look_text(overlay("m2", TEXTS["m2"], placement=Placement(x=0.8, y=0.3)), None)
    assert isinstance(left, LookText) and isinstance(right, LookText)
    assert left.request.opts is not None and left.request.opts.align == "left"
    assert right.request.opts is not None and right.request.opts.align == "right"


def test_a_text_that_a_look_cannot_hold_is_drawn_as_plain_text_with_a_reason() -> None:
    assert isinstance(look_text(overlay("m7", "ngắn"), None), str)
    assert "8-16" in str(look_text(overlay("m7", "ngắn"), None))
    turned = look_text(
        overlay("m1", TEXTS["m1"], placement=Placement(x=0.5, y=0.5, rotation=10)), None
    )
    assert isinstance(turned, str) and "does not turn" in turned


def test_the_industry_comes_from_the_setting_when_it_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vian_studio.rendering import look_layout

    monkeypatch.setattr(look_layout, "_industry", lambda: "general")
    look_layout._look_text.cache_clear()
    from vian_studio.rendering.chu_moi_place import _layout

    _layout.cache_clear()
    drawn = look_text(overlay("m9", TEXTS["m9"]), None)
    assert isinstance(drawn, LookText) and drawn.request.opts is not None
    assert drawn.request.opts.industry == "general"
    _layout.cache_clear()


# ---- round 2: burned-in text, the camera of m7, the size floor of m2, stable codes ---------------
def test_m2_keeps_off_the_text_that_is_already_burned_into_the_clip() -> None:
    plate = ("plate", (0.0, 0.1, 0.55, 0.6), 0.8)  # the right side is free
    free = plan_look("m2", facts(plate), TEXTS["m2"])
    assert isinstance(free, ChuMoiPlan)
    ink = block_of(free)
    # a subtitle exactly where the block would go
    subtitle = (int(ink[0]) - 10, int(ink[1]) - 10, int(ink[2]) + 10, int(ink[3]) - 20)
    plan = plan_look("m2", facts(plate, source=(subtitle,)), TEXTS["m2"])
    assert isinstance(plan, ChuMoiPlan), plan
    moved = block_of(plan)
    padded = (moved[0] - 22, moved[1] - 22, moved[2] + 22, moved[3] + 22)
    assert not hits(padded, tuple(float(v) for v in subtitle)), (moved, subtitle)
    assert not hits(moved, tuple(float(v) for v in subtitle))


@pytest.mark.parametrize("look", ("m1", "m2", "m9"))
def test_burned_in_text_that_leaves_no_room_refuses_the_look_with_a_code(look: str) -> None:
    covered = ((0, 0, 1080, 1920),)  # text all over the clip
    ok, reason = FEASIBLE[look](facts(PLATE, source=covered), TEXTS[look], "food")
    assert not ok and block_code(reason) in (
        "chu_moi_no_room",
        "m1_min_size",
        "m2_min_size",
    ), reason


def test_a_scene_row_gives_its_burned_in_text_in_frame_pixels() -> None:
    class Row:
        regions = regions(PLATE)
        start_ms = 0
        end_ms = 6_000
        keyframe_size = (270, 480)  # the keyframe of the regions and of the text spans
        ocr = [
            {
                "text": "Da ua màu tím",
                "keyframe": "k.webp",
                "box": [[10, 300], [200, 300], [200, 330], [10, 330]],
            },
            {"text": "no box", "keyframe": "k.webp"},
        ]
        cut_profile = STILL

    got = facts_of(Row())
    assert got.source_boxes == ((40, 1200, 800, 1320),)  # x4: 270 -> 1080
    assert got.cut_profile == STILL

    class Plain:
        regions = None
        start_ms = 0
        end_ms = 1_000

    assert facts_of(Plain()).source_boxes == () and facts_of(Plain()).cut_profile is None


def test_m7_needs_a_camera_that_holds_still() -> None:
    text = TEXTS["m7"]
    ok, reason = feasible_m7(facts(ROUND_BOWL, cut=STILL), text)
    assert ok, reason
    # a slow drift under the limit still works; just over it does not
    per_frame = M7_MAX_CAMERA_DRIFT_PX / 10 / 60  # 60 frames in 6 s, x10 proxy -> frame px
    assert feasible_m7(facts(ROUND_BOWL, cut=profile(per_frame * 0.9)), text)[0]
    ok, reason = feasible_m7(facts(ROUND_BOWL, cut=profile(per_frame * 1.2)), text)
    assert not ok and block_code(reason) == "m7_camera_moves" and "máy quay" in reason
    # a pan (a "camera" segment) refuses it even when the shifts are small
    pan = {**STILL, "segments": [[0, 2_000, "camera"], [2_000, 20_000, "still"]]}
    assert 2_000 > M7_MAX_PAN_MS
    ok, reason = feasible_m7(facts(ROUND_BOWL, cut=pan), text)
    assert not ok and block_code(reason) == "m7_camera_moves"
    short_pan = {
        **STILL,
        "segments": [[0, M7_MAX_PAN_MS, "camera"], [M7_MAX_PAN_MS, 20_000, "still"]],
    }
    assert feasible_m7(facts(ROUND_BOWL, cut=short_pan), text)[0]
    # no profile, or one that cannot be read: nothing is known, so it is refused
    for bad in (None, {}, {"fps": 10}, {"fps": 0, "camera": [0.0]}, {"fps": 10, "camera": []}):
        ok, reason = feasible_m7(facts(ROUND_BOWL, cut=bad), text)
        assert not ok and block_code(reason) == "m7_camera_unknown", (bad, reason)
    # only the first seconds count: the scene lasts 3.5 s, the pan comes after that
    late_pan = {**STILL, "segments": [[0, 4_000, "still"], [4_000, 20_000, "camera"]]}
    assert feasible_m7(facts(ROUND_BOWL, cut=late_pan, seconds=3.5), text)[0]
    assert camera_problem(facts(ROUND_BOWL, cut=STILL)) is None


def test_the_camera_check_comes_after_the_round_object_check() -> None:
    ok, reason = feasible_m7(facts(PLATE, cut=None), TEXTS["m7"])  # round enough? a wide plate
    assert not ok and block_code(reason) in ("m7_no_round_object", "m7_camera_unknown")
    ok, reason = feasible_m7(
        SceneFacts(PROBED_EMPTY, 6000, cut_profile=profile(2.0, "camera")), "NGON TRÒN VỊ"
    )
    assert not ok and block_code(reason) == "m7_no_round_object"


FULL_COLUMN = (("plate", (0.0, 0.0, 1.0, 0.6), 0.9), ("bowl", (0.0, 0.55, 1.0, 0.95), 0.9))


def test_m2_is_refused_below_its_size_floor_and_never_shrunk_to_fit() -> None:
    # two dishes (neither over 70 % of the frame) cover the whole safe zone: m2 at its floor has
    # no room, and the code of round 1 would have shrunk the text to 0.6 x to take it
    scene = facts(*FULL_COLUMN)
    ok, reason = feasible_m2(scene, TEXTS["m2"])
    assert not ok and block_code(reason) == "m2_min_size", reason
    assert str(M2_MIN_SIZE_PX) in reason and "không thu nhỏ" in reason
    # wherever m2 is planned it is at the floor or bigger
    for boxes in ((PLATE, BOWL_TOP_RIGHT), (POT,), (("plate", (0.0, 0.1, 0.55, 0.6), 0.8),)):
        plan = plan_look("m2", facts(*boxes), TEXTS["m2"])
        if isinstance(plan, ChuMoiPlan):
            assert round(DEFAULT_SIZE["m2"] * plan.scale) >= M2_MIN_SIZE_PX, plan
    # the layout of an overlay refuses a placement that would draw it smaller than the floor
    small = look_text(
        overlay("m2", TEXTS["m2"], placement=Placement(x=0.2, y=0.3, scale=0.6)), None
    )
    assert isinstance(small, str) and block_code(small) == "m2_min_size"
    at_floor = M2_MIN_SIZE_PX / DEFAULT_SIZE["m2"]
    fits = look_text(
        overlay("m2", TEXTS["m2"], placement=Placement(x=0.2, y=0.3, scale=at_floor + 0.01)), None
    )
    assert isinstance(fits, LookText), fits


def test_m1_is_refused_below_its_size_floor_and_never_shrunk_to_fit() -> None:
    # two dishes cover the whole safe zone: m1 at its floor has no room
    scene = facts(*FULL_COLUMN)
    ok, reason = feasible_m1(scene, TEXTS["m1"])
    assert not ok and block_code(reason) == "m1_min_size", reason
    assert str(M1_MIN_SIZE_PX) in reason and "không thu nhỏ" in reason
    # wherever m1 is planned it is at the floor or bigger
    for boxes in ((PLATE, BOWL_TOP_RIGHT), (POT,), (BOWL_TOP_RIGHT,)):
        plan = plan_look("m1", facts(*boxes), TEXTS["m1"])
        if isinstance(plan, ChuMoiPlan):
            assert round(DEFAULT_SIZE["m1"] * plan.scale) >= M1_MIN_SIZE_PX, plan
    # the layout of an overlay refuses a placement that would draw it smaller than the floor
    small = look_text(
        overlay("m1", TEXTS["m1"], placement=Placement(x=0.5, y=0.3, scale=0.7)), None
    )
    assert isinstance(small, str) and block_code(small) == "m1_min_size"
    at_floor = M1_MIN_SIZE_PX / DEFAULT_SIZE["m1"]
    fits = look_text(
        overlay("m1", TEXTS["m1"], placement=Placement(x=0.5, y=0.3, scale=at_floor + 0.01)), None
    )
    assert isinstance(fits, LookText), fits


HALVES = (("plate", (0, 0, 1, 0.5), 0.9), ("plate", (0, 0.5, 1, 1), 0.9))  # the frame in two dishes


def test_every_reason_for_refusing_a_look_has_a_stable_code() -> None:
    from vian_studio.rendering.chu_moi_place import _layout

    ground = SceneFacts(PROBED_EMPTY, 6000, cut_profile=STILL)
    reasons: list[str] = [
        plan_look("zz", ground, "chữ"),
        plan_look("m1", ground, ""),
        plan_look("m1", ground, "một hai ba bốn năm sáu bảy"),
        plan_look("m1", ground, "x" * 40),
        plan_look("m7", ground, "NGON"),
        plan_look("m1", SceneFacts(PROBED_EMPTY, 500), TEXTS["m1"]),
        plan_look("m1", SceneFacts(None, 6000), TEXTS["m1"]),
        plan_look("m9", facts(*HALVES), TEXTS["m9"]),
        plan_look("m2", facts(*HALVES), TEXTS["m2"]),
        plan_look("m1", facts(*FULL_COLUMN), TEXTS["m1"]),
        plan_look("m7", ground, TEXTS["m7"]),
        plan_look("m7", facts(ROUND_BOWL, cut=None), TEXTS["m7"]),
        plan_look("m7", facts(ROUND_BOWL, cut=profile(3.0)), TEXTS["m7"]),
        plan_look("m7", facts(("pot", (0.3, 0.02, 0.7, 0.24), 0.9)), TEXTS["m7"]),
        _layout("x", "hook_primary", None, (0.5, 0.5, 1.0, 10.0), "m1", "food", None),
        str(
            look_text(
                overlay("m2", TEXTS["m2"], placement=Placement(x=0.2, y=0.3, scale=0.5)), None
            )
        ),
        str(look_text(overlay("m7", "ngắn"), None)),
    ]
    codes = {block_code(r) for r in reasons if isinstance(r, str) and r}
    assert None not in codes, [r for r in reasons if r and block_code(r) is None]
    assert codes <= set(BLOCK_CODES)
    for expected in (
        "chu_moi_not_a_look", "chu_moi_text_empty", "chu_moi_text_words", "chu_moi_text_chars",
        "m7_text_letters", "chu_moi_scene_short", "chu_moi_regions_unknown", "chu_moi_no_room",
        "m1_min_size", "m2_min_size", "m7_no_round_object", "m7_camera_unknown", "m7_camera_moves",
        "chu_moi_turned",
    ):  # fmt: skip
        assert expected in codes, (expected, codes)
    assert block_code("no code here") is None and block_code("zz_unknown: x") is None
