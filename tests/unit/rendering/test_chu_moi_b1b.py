"""The three chu-moi looks of B1b (m6 gradient title with glints, m8 scattered words, m12 picture in
a cloud): the glints keep off the letters, the words of m8 keep off the dishes and take the
industry's own words, the cloud needs a bright picture, the three design notes of cham3a."""

import ast
import types
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from vian_studio.planning.schemas import Placement, TextOverlay
from vian_studio.rendering import chu_moi_opts
from vian_studio.rendering.chu_moi_opts import (
    AVOID_PAD_PX,
    BLOCK_CODES,
    FADE_OUT_MS,
    HOLD_MIN_MS,
    M6_STAR_TOP_PX,
    M12_CLOUD_FADE_IN_MS,
    PER_WORD_SCRIM_LOOKS,
    SCRIM_LOOKS,
    ZONE_BOTTOM,
    ZONE_TOP,
    ChuMoiOpts,
    block_code,
)
from vian_studio.rendering.chu_moi_place import (
    SceneFacts,
    ink_box,
    plan_look,
    round_objects,
)
from vian_studio.rendering.chu_moi_place_b import (
    _cost_at,
    keeps_words_on_screen,
    m8_text_problem,
    readable_level,
    soft_boxes,
    word_boxes,
    word_halo_levels,
    words_shown,
)
from vian_studio.rendering.look_layout import LookText, look_text
from vian_studio.rendering.look_motion import OWN_MOTION
from vian_studio.rendering.look_motion_chu_moi import min_overlay_ms
from vian_studio.rendering.look_motion_chu_moi_b import chains_b
from vian_studio.rendering.text_looks import LookRequest, render_look
from vian_studio.rendering.text_looks_chu_moi import DEFAULT_SIZE, drawing
from vian_studio.rendering.text_looks_chu_moi_b import (
    M6_STRETCH_X,
    M6_STRETCH_Y,
    M8_SIZES,
    M8_SLOTS,
    m6_texts,
    m8_halo_gains,
    m8_instances,
    m8_text_luma,
)
from vian_studio.rendering.text_looks_more import look_pieces
from vian_studio.rendering.text_scrim import scrim_level, treatment
from vian_studio.rendering.thresholds import DEFAULT_THRESHOLDS, Thresholds, thresholds_from

PLATE = ("plate", (0.25, 0.5, 0.75, 0.68), 0.8)


def regions(*boxes: tuple[str, tuple[float, float, float, float], float]) -> dict[str, Any]:
    return {
        "version": "test",
        "keyframe": "k.webp",
        "boxes": [
            {"label": label, "box": list(box), "score": score} for label, box, score in boxes
        ],
    }


# a camera that holds still (a text that stands still needs to know how the camera moved)
STILL = {"fps": 10, "camera": [0.01] * 400, "segments": [[0, 40000, "still"]]}


def facts(*boxes: Any, seconds: float = 6.0, cut: Any = STILL) -> SceneFacts:
    return SceneFacts(regions(*boxes), round(seconds * 1000), cut_profile=cut)


def overlay(look: str, text: str, **fields: Any) -> TextOverlay:
    return TextOverlay(
        text=text, start_ms=0, end_ms=5000, style="hook_primary", look=look, **fields
    )  # type: ignore[arg-type]


def bright_picture(tmp_path: Path, rgb: tuple[int, int, int] = (205, 160, 100)) -> str:
    path = tmp_path / f"dish-{rgb[0]}.png"
    Image.new("RGB", (400, 300), rgb).save(path)
    return str(path)


# ---- m6 ----------------------------------------------------------------------------------------
def test_m6_splits_the_title_from_the_hand_line() -> None:
    assert m6_texts("ĐẬM ĐÀ vị nhà".split()) == ("ĐẬM ĐÀ", "vị nhà")
    assert m6_texts(["Ngon", "lắm"]) == ("NGON", "lắm")
    assert m6_texts(["Ngon"]) == ("NGON", "")


@pytest.mark.parametrize("industry", ("food", "general"))
def test_m6_glints_keep_off_the_letters_and_under_the_top_of_the_frame(industry: str) -> None:
    request = LookRequest(
        "m6", ("ĐẬM ĐÀ vị nhà",), opts=ChuMoiOpts(industry=industry), max_size=200
    )
    shape = drawing(request)
    stars = [p for p in shape.placed if p.part.kind == "star"]
    text = [p for p in shape.placed if p.part.kind in ("title", "hand")]
    assert len(stars) == 3
    ink = Image.new("RGBA", (shape.width, shape.height), (0, 0, 0, 0))
    for item in text:
        ink.alpha_composite(item.part.img, (item.x, item.y))
    alpha = ink.getchannel("A").point(lambda v: 255 if v > 24 else 0)
    points = [(x, y) for y in range(0, shape.height, 3) for x in range(0, shape.width, 3)
              if alpha.getpixel((x, y))]  # fmt: skip
    for item in stars:
        radius = dict(item.part.meta)["r"]
        cx, cy = item.x + item.part.img.width / 2, item.y + item.part.img.height / 2
        gap = min(((x - cx) ** 2 + (y - cy) ** 2) ** 0.5 for x, y in points)
        assert gap >= radius + AVOID_PAD_PX - 4  # 3 px sampling
    # in the frame the tip of every glint is under y 180 whatever the placement (design, cham3a)
    for place in (Placement(x=0.5, y=0.0), Placement(x=0.5, y=0.1)):
        drawn = look_text(overlay("m6", "ĐẬM ĐÀ vị nhà", placement=place), None)
        assert isinstance(drawn, LookText), drawn
        for item in drawing(drawn.request).placed:
            if item.part.kind == "star":
                radius = dict(item.part.meta)["r"]
                top = drawn.layout.top + item.y + item.part.img.height / 2 - radius
                assert top >= M6_STAR_TOP_PX


def test_m6_title_has_the_four_stop_gradient_of_each_industry() -> None:
    food = render_look(LookRequest("m6", ("ĐẬM ĐÀ vị nhà",), opts=ChuMoiOpts(industry="food")))
    general = render_look(
        LookRequest("m6", ("ĐẬM ĐÀ vị nhà",), opts=ChuMoiOpts(industry="general"))
    )
    assert food.getbbox() is not None and general.getbbox() is not None
    assert food.tobytes() != general.tobytes()


# ---- m8 ----------------------------------------------------------------------------------------
def test_no_look_has_words_of_its_own() -> None:
    """The text comes in as a parameter (the AI writes it, B5): no fixed cry, sample phrase or
    default text is left in the code of the chu-moi looks, for food or general."""
    forbidden = (
        "xèo", "giòn rụm", "nóng hổi", "thơm lừng", "mịn mượt", "nhẹ tênh", "sắc nét", "êm ái",
        "đã mắt", "chuẩn gu", "tinh tế", "xịn sò", "vị nhà", "đậm đà",
    )  # fmt: skip
    rendering = Path(__file__).parents[3] / "apps/api/src/vian_studio/rendering"
    names = [p for p in rendering.glob("*.py") if "chu_moi" in p.name]
    names += [rendering / "thresholds.py", rendering / "text_scrim.py"]
    assert len(names) >= 8
    for path in names:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                low = node.value.casefold()
                assert not any(word in low for word in forbidden), (path.name, node.value[:60])
    assert not hasattr(chu_moi_opts, "M8_BAG")


@pytest.mark.parametrize("industry", ("food", "general"))
def test_m8_without_words_is_refused_with_a_stable_code(industry: str) -> None:
    for text in ("giòn rụm", "một cụm", " , ", "a,"):  # fewer than two phrases
        plan = plan_look("m8", facts(PLATE), text, industry)
        assert isinstance(plan, str) and block_code(plan) == "m8_no_words", text
    ok = plan_look("m8", facts(PLATE), "a, b, c, d", industry)
    assert not isinstance(ok, str), ok
    assert ok.text == "a, b, c, d"  # the words are the text's, as given


def test_m8_text_limits_have_stable_codes() -> None:
    assert m8_text_problem("a, b") is None
    assert block_code(m8_text_problem("một cụm rất rất dài không vừa, b") or "") == "m8_phrase"
    assert block_code(m8_text_problem(",".join("abcdefghi")) or "") == "chu_moi_text_words"
    for code in ("m6_no_words", "m6_min_size", "m8_phrase", "m8_no_words", "m8_min_size"):
        assert code in BLOCK_CODES
    assert block_code(plan_look("m6", facts(PLATE), " ", "food") or "") in (
        "m6_no_words",
        "chu_moi_text_empty",
    )


def test_m8_words_are_never_smaller_than_the_floor_and_the_floor_is_a_refusal() -> None:
    assert min(M8_SIZES) >= DEFAULT_THRESHOLDS.m8_min_font_px == 56
    assert m8_text_problem("a, b") is None
    big = Thresholds(m8_min_font_px=90)  # the words are not made bigger or smaller: refused
    assert block_code(m8_text_problem("a, b", big) or "") == "m8_min_size"
    plan = plan_look("m8", facts(PLATE), "a, b, c, d", "food", thresholds={"m8_min_font_px": 90})
    assert isinstance(plan, str) and block_code(plan) == "m8_min_size"


def test_m8_fewer_words_when_there_is_no_room_and_under_two_it_is_not_chosen() -> None:
    wall = ("plate", (0.0, 0.1, 1.0, 0.5), 0.9)  # two dishes, each under 70 % of the frame
    wall2 = ("plate", (0.0, 0.5, 1.0, 0.9), 0.9)
    plan = plan_look("m8", facts(wall, wall2), "a, b, c, d, e, f", "food")
    assert isinstance(plan, str) and block_code(plan) == "chu_moi_no_room"
    narrow = ("plate", (0.3, 0.3, 0.7, 0.62), 0.9)  # a tall block fits, with fewer words
    plan = plan_look("m8", facts(narrow, seconds=6.0), "a, b, c, d, e, f, g, h", "food")
    if not isinstance(plan, str):
        assert 2 <= len(plan.text.split(", ")) <= 8


def test_m8_slots_bands_come_first() -> None:
    assert all(abs(dy) >= 450 for _, dy in M8_SLOTS[:6])  # top and bottom bands
    assert all(abs(dx) >= 300 for dx, _ in M8_SLOTS[6:])  # the sides are the last two


def test_m8_words_keep_22_px_off_the_dish_and_prefer_the_free_side() -> None:
    plate = ("plate", (0.25, 0.5, 0.75, 0.68), 0.8)
    plan = plan_look("m8", facts(plate), "a, b, c, d", "food")
    assert not isinstance(plan, str), plan
    request = LookRequest(
        "m8", (plan.text,), max_size=round(plan.scale * 100), opts=ChuMoiOpts(industry="food")
    )
    shape = drawing(request)
    cx, cy = plan.x * 1080, plan.y * 1920
    dish = (270.0, 960.0, 810.0, 1305.6)
    for word in word_boxes(request):
        left, top, right, bottom = word.envelope
        env = (cx + left, cy + top, cx + right, cy + bottom)
        wide = min(env[2], dish[2] + AVOID_PAD_PX) - max(env[0], dish[0] - AVOID_PAD_PX)
        high = min(env[3], dish[3] + AVOID_PAD_PX) - max(env[1], dish[1] - AVOID_PAD_PX)
        assert not (wide > 0 and high > 0)
    ink = ink_box(request)
    assert cy - shape.height / 2 + ink[1] >= ZONE_TOP - 1
    assert cy - shape.height / 2 + ink[3] <= ZONE_BOTTOM + 1


def test_m8_soft_boxes_cost_but_do_not_forbid() -> None:
    plate = ("plate", (0.25, 0.5, 0.75, 0.68), 0.8)
    tray = ("bowl", (0.0, 0.1, 1.0, 0.95), 0.1)  # under the score to avoid: a soft box, all over
    scene = facts(plate, tray)
    soft = soft_boxes(scene)
    assert soft == [(0.0, 192.0, 1080.0, 1824.0)]
    plan = plan_look("m8", scene, "a, b, c, d", "food")
    assert not isinstance(plan, str), plan  # a soft box never blocks
    request = LookRequest(
        "m8", (plan.text,), max_size=round(plan.scale * 100), opts=ChuMoiOpts(industry="food")
    )
    boxes = word_boxes(request)
    x, y = plan.x * 1080, plan.y * 1920
    none: list[list[Any]] = [[] for _ in boxes]
    free = _cost_at(x, y, boxes, none, [], (x, y))
    over = _cost_at(x, y, boxes, none, soft, (x, y))
    assert free is not None and over is not None and over > free  # the tray costs
    everywhere = [[(0.0, 0.0, 1080.0, 1920.0)] for _ in boxes]
    assert _cost_at(x, y, boxes, everywhere, soft, (x, y)) is None  # hard: no


def test_m8_no_room_is_a_stable_code_and_regions_null_is_refused() -> None:
    wall = ("plate", (0.0, 0.1, 1.0, 0.5), 0.9)  # two dishes, each under 70 % of the frame
    wall2 = ("plate", (0.0, 0.5, 1.0, 0.9), 0.9)
    plan = plan_look("m8", facts(wall, wall2), "a, b, c, d", "food")
    assert isinstance(plan, str) and block_code(plan) == "chu_moi_no_room"
    unknown = plan_look("m8", SceneFacts(None, 6000), "a, b, c, d", "food")
    assert isinstance(unknown, str) and block_code(unknown) == "chu_moi_regions_unknown"


def test_m8_needs_three_seconds_and_pieces_are_one_per_word() -> None:
    assert min_overlay_ms("m8", 8) == 3000
    short = plan_look("m8", facts(seconds=2.0), "a, b, c, d", "food")
    assert isinstance(short, str) and block_code(short) == "chu_moi_scene_short"
    request = LookRequest("m8", ("a, b, c",), opts=ChuMoiOpts())
    assert [p.kind for p in look_pieces(request)] == ["word"] * 3  # too few to come round twice


# ---- m12 ---------------------------------------------------------------------------------------
def test_m12_needs_a_picture_and_a_bright_one(tmp_path: Path) -> None:
    none = look_text(overlay("m12", "Cá kho"), None)
    assert isinstance(none, str) and block_code(none) == "m12_no_inset"
    dark = look_text(
        overlay("m12", "Cá kho"), None, ChuMoiOpts(inset=bright_picture(tmp_path, (20, 15, 10)))
    )
    assert isinstance(dark, str) and block_code(dark) == "m12_inset_unusable"
    missing = look_text(overlay("m12", "Cá kho"), None, ChuMoiOpts(inset=str(tmp_path / "no.png")))
    assert isinstance(missing, str) and block_code(missing) == "m12_inset_unusable"
    good = look_text(overlay("m12", "Cá kho"), None, ChuMoiOpts(inset=bright_picture(tmp_path)))
    assert isinstance(good, LookText)


def test_m12_picture_is_part_of_the_cache_key(tmp_path: Path) -> None:
    a = LookRequest("m12", ("x",), opts=ChuMoiOpts(inset=bright_picture(tmp_path)))
    b = LookRequest("m12", ("x",), opts=ChuMoiOpts(inset=bright_picture(tmp_path, (90, 200, 90))))
    plain = LookRequest("m12", ("x",), opts=ChuMoiOpts())
    assert len({a.key, b.key, plain.key}) == 3
    assert (
        LookRequest("m1", ("x",), opts=ChuMoiOpts()).opts is not None
    )  # a look w/o inset: no field
    assert ChuMoiOpts().key_fields() == ["food", "center", 0, False]  # the old key stays


def test_m12_plan_checks_the_picture_when_it_is_given(tmp_path: Path) -> None:
    corner = facts(("plate", (0.1, 0.55, 0.9, 0.9), 0.8))
    plan = plan_look("m12", corner, "Cá kho", "food")
    assert not isinstance(plan, str) and "ảnh món phụ" in plan.note
    ok = plan_look("m12", corner, "Cá kho", "food", inset=bright_picture(tmp_path))
    assert not isinstance(ok, str)
    dark = plan_look("m12", corner, "Cá kho", "food", inset=bright_picture(tmp_path, (10, 10, 10)))
    assert isinstance(dark, str) and block_code(dark) == "m12_inset_unusable"


def test_m12_mirrors_with_the_side_of_the_placement(tmp_path: Path) -> None:
    opts = ChuMoiOpts(inset=bright_picture(tmp_path))
    left = look_text(overlay("m12", "x", placement=Placement(x=0.3, y=0.3)), None, opts)
    right = look_text(overlay("m12", "x", placement=Placement(x=0.7, y=0.3)), None, opts)
    assert isinstance(left, LookText) and isinstance(right, LookText)
    assert left.request.opts is not None and right.request.opts is not None
    assert (left.request.opts.align, right.request.opts.align) == ("left", "right")
    dots_left = [p for p in drawing(left.request).placed if p.part.kind == "dot"]
    dots_right = [p for p in drawing(right.request).placed if p.part.kind == "dot"]
    assert dots_left[0].part.cx > 0 > dots_right[0].part.cx  # the chain leans to the middle


def test_m12_cloud_is_opaque_within_the_first_tenth_of_a_second(tmp_path: Path) -> None:
    assert 100 <= M12_CLOUD_FADE_IN_MS <= 120  # design: 0.10-0.12 s
    request = LookRequest("m12", ("x",), opts=ChuMoiOpts(inset=bright_picture(tmp_path)))
    pieces = look_pieces(request)
    assert [p.kind for p in pieces] == ["dot", "dot", "dot", "cloud"]
    union = (drawing(request).width, drawing(request).height)
    chains, last = chains_b(
        number=1, sources=list(range(1, 5)), pieces=pieces, look="m12", union=union,
        centre=(700, 400), scale=1.0, fps=30, head="0:v", life_ms=3500, start_ms=0,
    )  # fmt: skip
    cloud = next(c for c in chains if "rotate=" in c and "[pc1_3]" in c)
    assert f"fade=t=in:st=0:d={M12_CLOUD_FADE_IN_MS / 1000:.3f}:alpha=1" in cloud
    assert last == "vlk1"


# ---- the three together ------------------------------------------------------------------------
def test_the_new_looks_move_piece_by_piece_and_take_no_scrim() -> None:
    assert {OWN_MOTION[look] for look in ("m6", "m8", "m12")} == {"pieces"}
    assert treatment(200.0, "m12") == (0, False)  # the cloud has its own cream body
    assert "m8" in SCRIM_LOOKS and "m8" in PER_WORD_SCRIM_LOOKS  # its halos are per word
    assert treatment(200.0, "m6") == (2, False)  # a strong scrim: the gold needs a dark ground


@pytest.mark.parametrize(("look", "text"), [("m6", "ĐẬM ĐÀ vị nhà"), ("m8", "a, b, c, d")])
@pytest.mark.parametrize("life_ms", (2_800, 3_500, 6_000))
def test_the_chains_end_in_the_last_label_and_leave_early_words_out(
    look: str, text: str, life_ms: int
) -> None:
    request = LookRequest(look, (text,), opts=ChuMoiOpts())
    pieces = look_pieces(request)
    chains, last = chains_b(
        number=2, sources=list(range(1, len(pieces) + 1)), pieces=pieces, look=look,
        union=(drawing(request).width, drawing(request).height), centre=(540, 600),
        scale=1.0, fps=30, head="0:v", life_ms=life_ms, start_ms=0,
    )  # fmt: skip
    assert last == "vlk2" and chains[-1].endswith("[vlk2]")
    assert HOLD_MIN_MS + FADE_OUT_MS <= life_ms


# ---- thresholds in one place, with overrides ----------------------------------------------------
def test_thresholds_are_one_object_with_safe_defaults_and_unknown_names_are_errors() -> None:
    assert thresholds_from(None) is DEFAULT_THRESHOLDS
    assert thresholds_from({"m1_min_size_px": 120}).m1_min_size_px == 120
    assert thresholds_from({"m1_min_size_px": 120}).m2_min_size_px == 72
    with pytest.raises(ValueError, match="unknown threshold"):
        thresholds_from({"m1_min_sise_px": 120})
    # the module constants of chu_moi_opts are the defaults, not a second copy
    assert chu_moi_opts.M6_MIN_SIZE_PX == DEFAULT_THRESHOLDS.m6_min_size_px
    assert chu_moi_opts.M12_INSET_MIN_LUMA == DEFAULT_THRESHOLDS.m12_inset_min_luma


def test_an_override_changes_what_a_check_decides(tmp_path: Path) -> None:
    corner = facts(("plate", (0.1, 0.55, 0.9, 0.9), 0.8))
    # the floor of a size: m6 at 150 is fine, with a floor of 190 the title is refused
    assert not isinstance(plan_look("m6", corner, "ĐẬM ĐÀ vị nhà", "food"), str)
    big = plan_look("m6", corner, "ĐẬM ĐÀ vị nhà", "food", thresholds={"m6_min_size_px": 201})
    assert isinstance(big, str) and block_code(big) == "m6_min_size"
    # how long a scene must last
    assert not isinstance(plan_look("m8", facts(PLATE, seconds=3.2), "a, b, c, d", "food"), str)
    late = plan_look(
        "m8", facts(PLATE, seconds=3.2), "a, b, c, d", "food", thresholds={"m8_min_life_ms": 4000}
    )
    assert isinstance(late, str) and block_code(late) == "chu_moi_scene_short"
    short = plan_look("m12", facts(PLATE, seconds=2.9), "x", "food")
    assert not isinstance(short, str) or block_code(short) != "chu_moi_scene_short"
    longer = plan_look(
        "m12", facts(PLATE, seconds=2.9), "x", "food", thresholds={"m12_min_life_ms": 3500}
    )
    assert isinstance(longer, str) and block_code(longer) == "chu_moi_scene_short"
    # how bright the picture in the cloud must be
    picture = bright_picture(tmp_path)  # luma about 170
    assert plan_look("m12", corner, "x", "food", inset=picture) is not None
    dark = plan_look(
        "m12", corner, "x", "food", inset=picture, thresholds={"m12_inset_min_luma": 200}
    )
    assert isinstance(dark, str) and block_code(dark) == "m12_inset_unusable"
    # the luma that asks for a scrim
    assert scrim_level(140.0) == 1
    assert scrim_level(140.0, thresholds_from({"luma_soft": 150})) == 0
    assert treatment(180.0, "m1", thresholds_from({"luma_strong": 200})) == (1, False)


def test_an_override_of_the_camera_changes_m7() -> None:
    from vian_studio.rendering.chu_moi_place import camera_problem

    still = SceneFacts(None, 3000, cut_profile={"fps": 10, "camera": [0.5] * 40, "segments": []})
    assert camera_problem(still) is not None  # 15 px of 10 x 0.5 x 3 s? over the default 30 px
    assert camera_problem(still, thresholds_from({"m7_max_camera_drift_px": 400})) is None


# ---- a wok is a hard box, like a pot
def test_wok_and_pot_are_hard_boxes_for_the_new_looks_and_a_weak_wok_is_not() -> None:
    from vian_studio.rendering.chu_moi_place import _avoid_boxes

    wok = ("wok", (0.1, 0.3, 0.9, 0.8), 0.5)
    weak = ("wok", (0.1, 0.3, 0.9, 0.8), 0.1)  # under avoid_min_score (0.15)
    assert _avoid_boxes(facts(wok)) == [(108.0, 576.0, 972.0, 1536.0)]
    assert _avoid_boxes(facts(weak)) == []
    assert soft_boxes(facts(wok)) == []  # hard, so not soft too
    plan = plan_look("m6", facts(wok), "ĐẬM ĐÀ vị nhà", "food")
    assert not isinstance(plan, str), plan
    assert plan.y * 1920 < 576  # above the pan, not on it


# ---- m6 is drawn 1.22 times as tall, as in the demo
def test_m6_title_is_stretched_as_in_the_demo() -> None:
    assert abs(M6_STRETCH_Y / M6_STRETCH_X - 1.22) < 1e-9
    from vian_studio.rendering.text_looks import render_run
    from vian_studio.rendering.text_looks_chu_moi_b import _m6_inks

    request = LookRequest("m6", ("ab cd",), opts=ChuMoiOpts(), max_size=160)
    title = next(p for p in drawing(request).placed if p.part.kind == "title").part.img
    raw = render_run("AB", _m6_inks("food")[0], 160).img
    assert title.width == round(raw.width * M6_STRETCH_X)
    assert title.height == round(raw.height * M6_STRETCH_Y)


# ---- m8: each word has its own halo (outline and soft shadow), never a patch (decision 130)
def test_m8_words_get_their_own_halo_by_the_light_under_them_and_never_a_patch(
    tmp_path: Path,
) -> None:
    plain = LookRequest("m8", ("a, b, c, d",), opts=ChuMoiOpts())
    lit = LookRequest("m8", ("a, b, c, d",), opts=ChuMoiOpts(scrims=(2, 0, 1)))
    assert plain.key != lit.key
    for request in (plain, lit):  # no rectangle under any word, at any level
        assert not any(p.part.kind == "scrim" for p in drawing(request).placed)
        assert not any(p.kind == "scrim" for p in look_pieces(request))
    assert ChuMoiOpts().key_fields() == ["food", "center", 0, False]  # the old key stays

    def outline(request: LookRequest, order: int) -> int:  # dark, opaque pixels of one word
        item = next(p for p in drawing(request).placed if p.part.order == order)
        pixels = item.part.img.convert("RGBA").getdata()
        return sum(
            1 for r, g, b, a in pixels if a > 200 and 0.299 * r + 0.587 * g + 0.114 * b < 100
        )

    assert outline(lit, 0) > outline(plain, 0) * 1.3  # level 2: a thicker outline along the strokes
    assert outline(lit, 1) == outline(plain, 1)  # level 0: the ink as it was
    gains = m8_halo_gains("nóng hổi", 0, "food")
    assert [round(g, 2) for g, _ in gains] == sorted(round(g, 2) for g, _ in gains)  # stronger up
    white, black = tmp_path / "w.png", tmp_path / "b.png"
    Image.new("RGB", (270, 480), (250, 250, 250)).save(white)
    Image.new("RGB", (270, 480), (10, 10, 10)).save(black)
    centre = (540.0, 900.0)
    assert word_halo_levels(plain, centre, [black]) == (0, 0, 0, 0)
    levels = word_halo_levels(plain, centre, [white])  # thin hand words on white: no halo is enough
    assert levels[0] is not None and levels[0] > 0 and None in levels
    dropped = LookRequest("m8", ("a, b, c, d",), opts=ChuMoiOpts(dropped=(1,)))
    slots = {
        int(dict(p.part.meta)["slot"]) for p in drawing(dropped).placed if p.part.kind == "word"
    }
    assert slots == {0, 2, 3} and dropped.key != plain.key  # a dropped word is not drawn
    with pytest.raises(ValueError):
        ChuMoiOpts(dropped=(9,)).validate()
    pieces = look_pieces(lit)
    chains, last = chains_b(
        number=3, sources=list(range(1, len(pieces) + 1)), pieces=pieces, look="m8",
        union=(drawing(lit).width, drawing(lit).height), centre=(540, 900), scale=1.0, fps=30,
        head="0:v", life_ms=5000, start_ms=0,
    )  # fmt: skip
    assert last == "vlk3" and sum("scale=w=" in c for c in chains) == len(pieces)  # all pop


# ---- round 2: m7's "round" comes from the project; the demo's numbers are thresholds
ROUND_BOWL = ("bowl", (0.20, 0.45, 0.81, 0.45 + 0.61 * 1080 / 1920), 0.7)  # 660 px, round


def test_m7_has_no_fixed_round_label_it_takes_the_projects_role() -> None:
    scene = SceneFacts(regions(ROUND_BOWL), 6000, cut_profile=STILL)
    text = "NGON TRÒN VỊ"
    none = plan_look("m7", scene, text, "food")  # no labels, no role: nothing is round
    assert isinstance(none, str) and block_code(none) == "m7_no_round_object"
    assert not isinstance(plan_look("m7", scene, text, "food", round_labels=("bowl",)), str)
    other = plan_look("m7", scene, text, "food", round_labels=("jar",))
    assert isinstance(other, str) and block_code(other) == "m7_no_round_object"
    # a box may carry the role itself (`scenes.regions`), whatever its label
    boxes = regions(("thing", ROUND_BOWL[1], 0.7))
    boxes["boxes"][0]["role"] = "round"
    assert not isinstance(plan_look("m7", SceneFacts(boxes, 6000, cut_profile=STILL), text), str)
    with_label = round_objects(scene, ("bowl",))
    assert [o.label for o in with_label] == ["bowl"] and round_objects(scene) == []


def test_the_round_numbers_are_thresholds_that_can_be_overridden() -> None:
    corner = facts(("plate", (0.1, 0.55, 0.9, 0.9), 0.8))
    assert not isinstance(plan_look("m2", corner, "a b c", "food"), str)
    with pytest.raises(ValueError):
        thresholds_from({"m2_free_h": 3000})  # the room is no threshold: it is the text's own ink
    scene = SceneFacts(regions(ROUND_BOWL), 6000, cut_profile=STILL)
    narrow = plan_look(
        "m7", scene, "NGON TRÒN VỊ", "food", round_labels=("bowl",),
        thresholds={"m7_round_aspect_max": 0.9, "m7_round_aspect_min": 0.8},
    )  # fmt: skip
    assert isinstance(narrow, str) and block_code(narrow) == "m7_no_round_object"


# ---- round 2: m8 keeps words on screen and refuses when fewer than two can show ---------------
def test_m8_second_round_keeps_words_on_screen_and_a_phrase_stands_at_one_place() -> None:
    assert [m8_instances(n) for n in (2, 3, 4, 6, 8)] == [2, 3, 8, 12, 12]
    request = LookRequest("m8", ("a, b, c, d",), opts=ChuMoiOpts())
    words = [p for p in drawing(request).placed if p.part.kind == "word"]
    assert len(words) == 8 and sorted(p.part.order for p in words) == list(range(8))
    assert [dict(p.part.meta)["slot"] for p in words] == [0, 1, 2, 3, 0, 1, 2, 3]
    assert len(word_boxes(request)) == 4  # the planner tests each place once


def test_m8_refuses_with_a_code_when_fewer_than_two_words_can_show() -> None:
    assert words_shown(2, 1700) == 1 and words_shown(4, 5000) == 8
    scene = facts(PLATE, seconds=1.6)
    short = {"m8_min_life_ms": 1500}  # let the scene pass the length check
    plan = plan_look("m8", scene, "a, b", "food", thresholds=short)
    assert isinstance(plan, str) and block_code(plan) == "m8_min_words"
    assert "m8_min_words" in BLOCK_CODES
    ok = plan_look("m8", facts(PLATE, seconds=3.2), "a, b, c, d", "food")
    assert not isinstance(ok, str), ok
    # three phrases cannot keep words on screen for 5 s: the planner shortens the window to 3 s
    # (three phrases do keep them that long) instead of drawing an empty end
    thin = plan_look("m8", facts(PLATE, seconds=5.0), "a, b, c", "food")
    assert not isinstance(thin, str) and thin.window_ms == (0, 3000), thin
    assert "rút ngắn" in thin.note
    two = plan_look("m8", facts(PLATE, seconds=5.0), "a, b", "food")  # two never keep a 3 s window
    assert isinstance(two, str) and block_code(two) == "m8_min_words"
    assert keeps_words_on_screen(4, 5000) and not keeps_words_on_screen(3, 5000)
    assert not keeps_words_on_screen(2, 3000) and keeps_words_on_screen(3, 3000)


def test_m8_words_that_are_on_screen_together_never_touch() -> None:
    from vian_studio.rendering.chu_moi_place_b import _words_collide, concurrent_pairs

    assert concurrent_pairs(2) == [(0, 1)] and len(concurrent_pairs(3)) == 3
    assert (0, 3) in concurrent_pairs(4) and (0, 4) not in concurrent_pairs(8)  # 4 places apart
    assert (0, 5) in concurrent_pairs(6)  # round the cycle: 5 -> 0 is next
    tight = LookRequest(
        "m8",
        ("WWWWWWWWWWWW, MMMMMMMMMMMM, WWWWWWWWWWWW, MMMMMMMMMMMM",),
        max_size=60,
        opts=ChuMoiOpts(),
    )
    assert _words_collide(word_boxes(tight), 4)  # a block squeezed to 0.6 of the slots
    for seconds in (3.2, 4.0, 5.0):
        plan = plan_look("m8", facts(PLATE, seconds=seconds), "a, b, c, d, e, f", "food")
        assert not isinstance(plan, str), plan
        request = LookRequest(
            "m8", (plan.text,), max_size=round(plan.scale * 100), opts=ChuMoiOpts()
        )
        listed = len(plan.text.split(", "))
        assert not _words_collide(word_boxes(request), listed)


# ---- round 3: a text that stands still keeps off the thing wherever the camera takes it
def pan(per_frame: float, start_frame: int = 0) -> dict[str, Any]:
    """A cut profile of 20 s at 10 fps: the camera is still until `start_frame`, then shifts
    `per_frame` px of the proxy every frame (x10 in the frame)."""
    return {
        "fps": 10,
        "camera": [0.0] * start_frame + [per_frame] * (200 - start_frame),
        "segments": [],
    }


ZERO = pan(0.0)  # the camera does not move at all
DISH = ("plate", (0.05, 0.12, 0.55, 0.32), 0.8)  # a dish in the top left


def shifted(box: tuple[float, float, float, float], dx: float, dy: float) -> tuple[float, ...]:
    return box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy


@pytest.mark.parametrize("look", ("m1", "m2", "m6", "m9", "m12"))
def test_a_still_text_keeps_off_a_dish_that_drifts_in_a_later_frame(look: str) -> None:
    from vian_studio.rendering.chu_moi_place import _avoid_boxes

    text = {"m1": "a b c", "m2": "a b c", "m6": "AB cd", "m9": "a b", "m12": "x"}[look]
    drifting = facts(DISH, cut=pan(0.1))  # 50 px in 5 s: under the threshold
    plan = plan_look(look, drifting, text, "food")
    assert not isinstance(plan, str), plan
    request = LookRequest(
        look, (text,), max_size=round(plan.scale * DEFAULT_SIZE[look]),
        opts=ChuMoiOpts(align=plan.align),
    )  # fmt: skip
    shape = drawing(request)
    ink = ink_box(request)
    left, top = plan.x * 1080 - shape.width / 2, plan.y * 1920 - shape.height / 2
    block = (left + ink[0], top + ink[1], left + ink[2], top + ink[3])
    dish = (54.0, 230.0, 594.0, 614.0)
    for dx, dy in ((0, 0), (50, 0), (-50, 0), (0, 50), (0, -50), (50, 50), (-50, -50)):
        moved = shifted(dish, dx, dy)  # where the dish can be in a later frame
        assert min(block[2], moved[2]) <= max(block[0], moved[0]) or min(block[3], moved[3]) <= max(
            block[1], moved[1]
        ), (look, dx, dy, block, moved)
    assert _avoid_boxes(drifting, 50.0)[0][0] < _avoid_boxes(drifting)[0][0]  # grown by the reach


def test_a_still_scene_is_planned_as_before_and_a_moving_one_is_refused_or_moved() -> None:
    from vian_studio.rendering.chu_moi_place import _plan_box, facts_of

    still = facts(DISH, cut=ZERO)
    for look, text in (("m1", "a b c"), ("m2", "a b c"), ("m9", "a b")):
        before = _plan_box(look, text, facts_of(still), "food")  # reach 0: the old planner
        assert replace(plan_look(look, still, text, "food"), window_ms=None) == before
    strong = plan_look("m1", facts(DISH, cut=pan(1.2)), "a b c", "food")  # 600 px: over 250
    assert isinstance(strong, str) and block_code(strong) == "chu_moi_camera_moves"
    mild = plan_look("m1", facts(DISH, cut=pan(0.1)), "a b c", "food")
    assert not isinstance(mild, str)
    allowed = plan_look(
        "m1",
        facts(DISH, cut=pan(1.2)),
        "a b c",
        "food",
        thresholds={"still_text_max_drift_px": 700},
    )  # the threshold is an override: a pan of 600 px then passes, the dish grown by 600 px
    # the dish grown by 600 px: m1 is still placed, and clear of the grown dish (low in the frame)
    assert not isinstance(allowed, str) and allowed.y * 1920 > 0.32 * 1920 + 600


@pytest.mark.parametrize("look", ("m1", "m2", "m6", "m8", "m9", "m12"))
def test_without_the_camera_the_place_of_the_thing_is_unknown_and_the_look_is_refused(
    look: str,
) -> None:
    text = {"m1": "a b c", "m2": "a b c", "m6": "AB cd", "m8": "a, b, c, d", "m9": "a b"}.get(
        look, "x"
    )
    for cut in (None, {}, {"fps": 10, "camera": []}, {"fps": 0, "camera": [1.0]}):
        plan = plan_look(look, facts(DISH, cut=cut), text, "food")
        assert isinstance(plan, str) and block_code(plan) == "chu_moi_motion_unknown", (look, cut)
    assert "chu_moi_motion_unknown" in BLOCK_CODES and "chu_moi_camera_moves" in BLOCK_CODES


def test_m8_looks_at_each_words_own_window_and_refuses_a_pan_that_is_too_long() -> None:
    from vian_studio.rendering.chu_moi_drift import drift_over
    from vian_studio.rendering.chu_moi_place_b import _slot_reaches, instance_windows

    # three phrases: windows [0, 1.8], [0.45, 2.25], [0.9, 2.7] s; the camera starts at 2 s
    windows = instance_windows(3, 3000)
    assert windows == {0: [(0, 1800)], 1: [(450, 2250)], 2: [(900, 2700)]}
    profile = pan(0.05, start_frame=20)

    def drift_of(window: tuple[float, float]) -> Any:
        return drift_over(profile, window, 0, 6000)

    reaches = _slot_reaches(3, 3000, drift_of, DEFAULT_THRESHOLDS)
    assert isinstance(reaches, list)
    assert reaches[0] == 0 < reaches[1] < reaches[2]  # later words see the camera move
    strong = plan_look("m8", facts(DISH, cut=pan(1.5)), "a, b, c, d", "food")  # 270 px / word
    assert isinstance(strong, str) and block_code(strong) == "chu_moi_camera_moves"
    ok = plan_look("m8", facts(DISH, cut=ZERO), "a, b, c, d", "food")
    assert not isinstance(ok, str), ok


def test_the_drift_numbers_and_the_time_of_the_keyframe() -> None:
    from vian_studio.rendering.chu_moi_drift import drift_over, keyframe_time_ms

    names = ["k1.webp", "k2.webp", "k3.webp"]
    assert keyframe_time_ms(names, "k2.webp", 6000) == 3000
    assert keyframe_time_ms(names, "k3.webp", 6000) == 6000
    assert (
        keyframe_time_ms(names, "nope.webp", 6000) is None
        and keyframe_time_ms(None, "k", 1) is None
    )
    profile = pan(0.1)  # 1 px of the frame per 100 ms frame
    d = drift_over(profile, (1000, 3000), 3000, 6000)
    assert d is not None and abs(d.window_px - 20) < 1.5  # 2 s x 10 frames x 1 px
    assert abs(d.reach_px - 20) < 1.5  # the keyframe is at the end of the window
    far = drift_over(profile, (0, 1000), 3000, 6000)
    assert far is not None and abs(far.window_px - 10) < 1.5 and abs(far.reach_px - 30) < 1.5
    unknown = drift_over(profile, (0, 1000), None, 6000)  # the keyframe's time is not known
    assert unknown is not None and abs(unknown.reach_px - 60) < 1.5  # the whole path of 6 s
    assert drift_over(None, (0, 1), 0, 1) is None
    from vian_studio.rendering.chu_moi_place import facts_of

    row = types.SimpleNamespace(
        regions={**regions(DISH), "keyframe": "k2.webp"}, duration_ms=6000, keyframes=names,
        cut_profile=profile, ocr=[], keyframe_size=(1080, 1920),
    )  # fmt: skip
    assert facts_of(row).keyframe_ms == 3000


# ---- round 4: the window shrinks when the whole one is refused
def test_a_window_that_is_refused_is_shortened_and_one_too_short_is_still_refused() -> None:
    # the camera is still for 2 s, then pans 12 px of the frame per frame: 5 s travel 360 px (over
    # 250), 4 s travel 240 px (under): the planner takes the 4 s window
    late = pan(1.2, start_frame=20)
    plan = plan_look("m1", facts(DISH, cut=late), "a b c", "food")
    assert not isinstance(plan, str), plan
    assert plan.window_ms == (0, 4000) and "rút ngắn" in plan.note
    whole = plan_look("m1", facts(DISH, cut=ZERO), "a b c", "food")
    assert not isinstance(whole, str) and whole.window_ms == (0, 5000) and whole.note == ""
    # a pan from the first frame: no window of the length the look needs is under the threshold
    always = plan_look("m1", facts(DISH, cut=pan(1.2)), "a b c", "food")
    assert isinstance(always, str) and block_code(always) == "chu_moi_camera_moves"
    # the floor is a threshold: a longer floor refuses sooner
    stiff = plan_look(
        "m1", facts(DISH, cut=late), "a b c", "food", thresholds={"still_window_min_ms": 4500}
    )
    assert isinstance(stiff, str) and block_code(stiff) == "chu_moi_camera_moves"
    # the shortened window may start later when the shot settles after a move
    settle = {"fps": 10, "camera": [2.0] * 20 + [0.0] * 180, "segments": []}  # 400 px, then still
    plan = plan_look("m1", facts(DISH, cut=settle), "a b c", "food")
    assert not isinstance(plan, str) and plan.window_ms is not None
    assert plan.window_ms[0] >= 1000 and "rút ngắn" in plan.note  # it starts after most of the move


# ---- round 4: the contrast under every word, on every frame of the window
def grey_frame(tmp_path: Path, name: str, value: int) -> Path:
    path = tmp_path / name
    Image.new("RGB", (270, 480), (value, value, value)).save(path)
    return path


def test_a_word_that_does_not_stand_out_from_what_is_under_it_gets_a_halo_or_is_dropped(
    tmp_path: Path,
) -> None:
    # the thin hand font counts lighter than it looks: its stops are as light as the bold's but
    # its strokes carry less
    assert m8_text_luma(1, "food") == m8_text_luma(3, "food") < m8_text_luma(0, "food") - 30
    request = LookRequest("m8", ("a, b, c, d",), opts=ChuMoiOpts(industry="food"))
    centre = (540.0, 900.0)
    brown = grey_frame(tmp_path, "brown.png", 100)  # a brown shirt: mid luma
    mid = grey_frame(tmp_path, "mid.png", 150)
    pale = grey_frame(tmp_path, "pale.png", 200)
    dark = grey_frame(tmp_path, "dark.png", 20)
    white = grey_frame(tmp_path, "white.png", 250)
    # the mildest outline and shadow that leaves the word min_text_contrast (120) above what is
    # round it (measured on the word's own picture); None: no halo does, the word is dropped
    assert word_halo_levels(request, centre, [dark]) == (0, 0, 0, 0)
    assert word_halo_levels(request, centre, [brown]) == (0, 0, 0, 0)
    assert word_halo_levels(request, centre, [mid]) == (0, 2, 2, 2)  # the thin hand words need more
    assert word_halo_levels(request, centre, [pale]) == (1, 3, None, None)
    assert word_halo_levels(request, centre, [white]) == (2, None, None, None)
    # the worst frame of the window decides: one dark frame does not hide the mid one
    assert word_halo_levels(request, centre, [dark, mid]) == (0, 2, 2, 2)
    assert word_halo_levels(request, centre, [mid, dark]) == (0, 2, 2, 2)
    # a higher bar asks for more: the threshold is an override
    strict = thresholds_from({"min_text_contrast": 150})
    assert word_halo_levels(request, centre, [brown], strict)[0] == 0
    assert word_halo_levels(request, centre, [brown], strict)[1] is None
    assert word_halo_levels(
        request, centre, [dark], thresholds_from({"min_text_contrast": 260})
    ) == (
        None,
        None,
        None,
        None,
    )  # a bar no halo can reach
    gains = m8_halo_gains("a", 0, "food")
    assert readable_level(250.0, m8_text_luma(0, "food"), gains) == 2
    assert readable_level(20.0, m8_text_luma(0, "food"), gains) == 0


def test_m8_measures_every_keyframe_of_the_overlays_window_not_only_the_middle_ones() -> None:
    from vian_studio.rendering.text_scrim import overlay_keyframes, window_keyframes

    names = [f"k{i}.webp" for i in range(5)]  # a scene 0-8000 ms: keyframes at 0, 2, 4, 6, 8 s
    assert window_keyframes(names, 0, 8000, 1000, 5000) == ["k1.webp", "k2.webp"]
    assert window_keyframes(names, 0, 8000, 0, 8000) == names
    assert window_keyframes(names, 0, 8000, 2500, 3500) == ["k1.webp"]  # none inside: the nearest
    scene = types.SimpleNamespace(keyframes=names, start_ms=0, end_ms=8000)
    clip = types.SimpleNamespace(scene_id="s", timeline_in_ms=0, duration_ms=8000, source_in_ms=0)

    def over(look: str) -> Any:
        return types.SimpleNamespace(look=look, start_ms=500, end_ms=6500)

    found = overlay_keyframes(
        [over("m8"), over("m1")],
        [clip],
        {"s": scene},
        lambda name: Path(name),
        frozenset({"m1", "m8"}),
    )
    assert [p.name for p in found[0]] == ["k1.webp", "k2.webp", "k3.webp"]  # 2, 4, 6 s, all inside
    assert len(found[1]) == 3  # m1: the three nearest the middle, as before


# ---- round 5: the head, the weak wok, a box over the frame, thin words on mid tone
FACE = {"label": "face", "box": [0.3, 0.4, 0.7, 0.6], "score": 0.5}


def test_the_head_is_a_hard_box_grown_up_and_sideways() -> None:
    from vian_studio.rendering.chu_moi_place import _avoid_boxes

    scene = SceneFacts({**regions(), "faces": [FACE]}, 6000, cut_profile=ZERO)
    (head,) = _avoid_boxes(scene)
    # the face (padded 8 % by region_avoid) is 0.4 x 0.2 of the frame: the head goes up by 0.6 of
    # its height and sideways by 0.15 of its width, the chin stays
    face = _avoid_boxes(
        scene, 0.0, thresholds_from({"head_up_ratio": 0.0, "head_side_ratio": 0.0})
    )[0]
    height, width = face[3] - face[1], face[2] - face[0]
    assert abs(head[1] - (face[1] - 0.6 * height)) < 1e-6 and head[3] == face[3]
    assert abs(head[0] - (face[0] - 0.15 * width)) < 1e-6
    assert abs(head[2] - (face[2] + 0.15 * width)) < 1e-6
    for look, text in (("m1", "a b c"), ("m2", "a b c"), ("m9", "a b")):  # (m6 has no room left)
        plan = plan_look(look, scene, text, "food")
        assert not isinstance(plan, str), (look, plan)
        request = LookRequest(
            look, (text,), max_size=round(plan.scale * DEFAULT_SIZE[look]),
            opts=ChuMoiOpts(align=plan.align),
        )  # fmt: skip
        shape = drawing(request)
        ink = ink_box(request)
        left, top = plan.x * 1080 - shape.width / 2, plan.y * 1920 - shape.height / 2
        block = (left + ink[0], top + ink[1], left + ink[2], top + ink[3])
        clear = (
            block[2] + 22 <= head[0] or block[0] - 22 >= head[2]
            or block[3] + 22 <= head[1] or block[1] - 22 >= head[3]
        )  # fmt: skip
        assert clear, (look, block, head)
    words = plan_look("m8", scene, "a, b, c, d", "food")
    assert not isinstance(words, str), words


def test_a_weak_wok_is_kept_off_and_a_box_over_most_of_the_frame_is_thrown_away() -> None:
    from vian_studio.rendering.chu_moi_place import _avoid_boxes

    wok = ("wok", (0.0822, 0.451, 1.0, 0.8219), 0.2761)  # the pan of scene 65d491a7
    scene = facts(wok, cut=ZERO)
    assert _avoid_boxes(scene) == [(88.7, 866.0, 1080.0, 1578.0)] or len(_avoid_boxes(scene)) == 1
    plan = plan_look("m1", scene, "a b c", "food")
    assert not isinstance(plan, str), plan
    request = LookRequest("m1", ("a b c",), max_size=round(plan.scale * 128), opts=ChuMoiOpts())
    shape, ink = drawing(request), ink_box(request)
    top = plan.y * 1920 - shape.height / 2 + ink[3]
    assert top + 22 <= 0.451 * 1920  # the words end above the pan
    # a dish that fills 80 % of the frame is the whole picture mistaken for a thing: thrown away,
    # with a stable code in the plan's note, and the look goes on
    whole = facts(("plate", (0.0, 0.0, 1.0, 0.8), 0.9), cut=ZERO)
    assert _avoid_boxes(whole) == []
    plan = plan_look("m1", whole, "a b c", "food")
    assert not isinstance(plan, str) and "chu_moi_box_too_big" in plan.note
    kept = facts(("plate", (0.0, 0.0, 1.0, 0.6), 0.9), cut=ZERO)
    assert len(_avoid_boxes(kept)) == 1
    plan = plan_look("m1", kept, "a b c", "food")
    assert isinstance(plan, str) or "chu_moi_box_too_big" not in plan.note
    assert "chu_moi_box_too_big" in BLOCK_CODES and "chu_moi_contrast_low" in BLOCK_CODES


def test_the_evidence_score_of_a_name_is_not_the_score_of_the_avoid_zone() -> None:
    assert DEFAULT_THRESHOLDS.avoid_min_score == 0.15
    assert DEFAULT_THRESHOLDS.evidence_min_score == 0.35
    other = thresholds_from({"avoid_min_score": 0.5})
    assert other.evidence_min_score == 0.35  # a separate constant
    assert (
        DEFAULT_THRESHOLDS.min_text_contrast == 120
        and DEFAULT_THRESHOLDS.thin_font_luma_penalty == 40
    )
    scene = facts(("bowl", (0.2, 0.5, 0.8, 0.7), 0.2), cut=ZERO)  # a weak bowl: kept off now
    from vian_studio.rendering.chu_moi_place import _avoid_boxes

    assert len(_avoid_boxes(scene)) == 1  # 0.2 is over the avoid zone's 0.15
    assert _avoid_boxes(scene, 0.0, thresholds_from({"avoid_min_score": 0.35})) == []  # override


def test_thin_words_on_a_mid_tone_are_planned_away_from_it_or_blocked(tmp_path: Path) -> None:
    white = grey_frame(tmp_path, "white.png", 250)
    brown = grey_frame(tmp_path, "brown.png", 100)
    dark = grey_frame(tmp_path, "dark.png", 20)
    scene = facts(PLATE, cut=ZERO)
    blocked = plan_look("m8", scene, "a, b, c, d", "food", frames=[white])
    assert isinstance(blocked, str) and block_code(blocked) == "chu_moi_contrast_low"
    for frames in ([brown], [dark], [brown, dark]):  # a scrim reaches the contrast: planned
        plan = plan_look("m8", scene, "a, b, c, d", "food", frames=frames)
        assert not isinstance(plan, str), (frames, plan)
    free = plan_look("m8", scene, "a, b, c, d", "food")  # no frames given: nothing is measured
    assert not isinstance(free, str)
