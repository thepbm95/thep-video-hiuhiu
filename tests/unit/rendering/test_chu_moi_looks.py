"""The four chu-moi looks drawn (B1): m1 mixed fonts, m2 word stack, m7 arc, m9 fly-in. The
pictures keep inside the zone of these looks, never cut a Vietnamese mark, take the industry's
fonts, and their pieces put together make the resting picture."""

import hashlib
import json
import math
import struct

import numpy as np
import pytest
from PIL import Image

from vian_studio.rendering.chu_moi_opts import (
    ARC_MAX_DEG,
    CHU_MOI_LOOKS,
    M7,
    M9_BLUR_K,
    ZONE_BOTTOM,
    ZONE_LEFT,
    ZONE_RIGHT,
    ZONE_TOP,
    ChuMoiOpts,
)
from vian_studio.rendering.font_packs import FONT_PACKS, font_file, load_face
from vian_studio.rendering.subtitles import SAFE_ZONE
from vian_studio.rendering.text_looks import (
    DRAWN_LOOKS,
    LOOKS_VERSION,
    LookRequest,
    look_png,
    render_look,
)
from vian_studio.rendering.text_looks_chu_moi import (
    arc_geometry,
    arc_inks,
    arc_span_degrees,
    blur_horizontal,
    chu_moi_pieces,
    drawing,
    is_dotted_capital,
    style_for,
)
from vian_studio.rendering.text_looks_more import look_pieces

TEXTS = {
    "m1": "Bò nướng lá lốt",
    "m2": "Chả Tôm Cốm nóng hổi",
    "m6": "ĐẬM ĐÀ vị nhà",
    "m7": "NGON TRÒN VỊ",
    "m8": "giòn rụm, xèo, nóng hổi",
    "m9": "Giòn rụm!",
    "m12": "Bò nướng lá lốt",
}
# stacked marks, the hardest case for a font (as test_font_packs)
MARKS = {
    "m1": "Ẩn Ễ Ộ Ừ Ữ Ỡ Ặ riềng",
    "m2": "Ẩn Ễ Ộ Ừ Ữ Ặ ẩ ễ ộ ừ",
    "m6": "ẨN Ễ Ộ vị nhà ừ ữ",
    "m8": "ẩn, ễ ộ, ừ ữ ặ",
    "m7": "ỘỪỮỠẶ ẨỄ ỊỆ ẬẮ",
    "m9": "ẨỄ ộừữỡặ",
    "m12": "ẨỄ ộừữỡặ",
}
INDUSTRIES = ("food", "general")
DANCING_SHA256 = "21808625578fe8d8cd10cb684be546dca077b27cd03a53a2f1ec11dc743c924c"
OFL_SHA256 = "6f090277c00af96651ce6dbcc38ff1591047a3bffef486e80b6a32e8276a8201"


def request_for(look: str, text: str, industry: str = "food", **opts: object) -> LookRequest:
    return LookRequest(look, (text,), opts=ChuMoiOpts(industry=industry, **opts))  # type: ignore[arg-type]


def test_the_four_looks_are_drawn_looks_with_ids_that_cannot_clash() -> None:
    assert CHU_MOI_LOOKS == ("m1", "m2", "m6", "m7", "m8", "m9", "m12")
    assert set(CHU_MOI_LOOKS) <= set(DRAWN_LOOKS)
    assert len(set(DRAWN_LOOKS)) == len(DRAWN_LOOKS)


@pytest.mark.parametrize("industry", INDUSTRIES)
@pytest.mark.parametrize("look", CHU_MOI_LOOKS)
def test_a_picture_fits_the_zone_and_is_not_empty(look: str, industry: str) -> None:
    image = render_look(request_for(look, TEXTS[look], industry))
    assert image.mode == "RGBA"
    assert image.width <= ZONE_RIGHT - ZONE_LEFT and image.height <= ZONE_BOTTOM - ZONE_TOP
    assert image.getchannel("A").getbbox() is not None


@pytest.mark.parametrize("industry", INDUSTRIES)
@pytest.mark.parametrize("look", CHU_MOI_LOOKS)
def test_no_picture_touches_its_own_edge_so_no_vietnamese_mark_is_cut(
    look: str, industry: str
) -> None:
    for text in (TEXTS[look], MARKS[look]):
        shape = drawing(request_for(look, text, industry))
        for item in shape.placed:
            alpha = np.asarray(item.part.img.getchannel("A"))
            edge = np.concatenate([alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]])
            assert edge.max() <= 2, (look, industry, text, item.part.kind)
        picture = np.asarray(shape.image.getchannel("A"))
        assert picture[0].max() <= 2 and picture[-1].max() <= 2


@pytest.mark.parametrize("look", CHU_MOI_LOOKS)
def test_the_pieces_put_together_make_the_resting_picture(look: str) -> None:
    request = request_for(look, TEXTS[look])
    shape = drawing(request)
    canvas = Image.new("RGBA", (shape.width, shape.height), (0, 0, 0, 0))
    for item in shape.placed:
        if item.part.inside:
            canvas.alpha_composite(item.part.img, (item.x, item.y))
    assert canvas.tobytes() == render_look(request).tobytes()
    pieces = look_pieces(request)  # text_looks_more hands the four looks to this module
    assert pieces == chu_moi_pieces(request)
    assert len(pieces) == len(shape.placed) and all(piece.png for piece in pieces)


def test_the_arc_spans_ninety_degrees_and_never_more_than_the_limit() -> None:
    for text in ("NGON TRÒN VỊ", "ĐẬM ĐÀ VỊ NHÀ", "MÓN NGON QUÁ", "XIN CHÀO BẠN"):
        for size in (64, 90, 124):
            degrees = arc_span_degrees(text, size)
            assert degrees <= ARC_MAX_DEG
            assert degrees == pytest.approx(90.0, abs=0.5)
    shape = drawing(request_for(M7, "NGON TRÒN VỊ"))
    letters = [item.part for item in shape.placed if item.part.kind == "char"]
    assert len(letters) == 10  # the spaces take room, not a picture
    angles = [dict(part.meta)["theta"] for part in letters]
    assert angles == sorted(angles) and math.degrees(angles[-1] - angles[0]) < ARC_MAX_DEG


def test_each_letter_of_an_arc_is_turned_to_the_tangent() -> None:
    shape = drawing(LookRequest(M7, ("NGON TRÒN VỊ",), max_size=110, opts=ChuMoiOpts()))
    centre = shape.arc_centre
    assert centre is not None
    for item in shape.placed:
        theta = dict(item.part.meta)["theta"]
        radius = dict(item.part.meta)["radius"]
        cx = item.x + item.part.img.width / 2
        cy = item.y + item.part.img.height / 2
        # the letter's centre is on the side of the circle its angle says (outside the baseline)
        assert math.atan2(cx - centre[0], centre[1] - cy) == pytest.approx(theta, abs=0.12)
        assert math.hypot(cx - centre[0], cy - centre[1]) > radius


@pytest.mark.parametrize("look", ("m1", "m2", "m9"))
def test_general_has_no_hand_font_food_has(look: str) -> None:
    general, food = style_for("general"), style_for("food")
    assert general.main_font.file == "BeVietnamPro-Bold.ttf"
    assert general.key_font.file == "BeVietnamPro-SemiBold.ttf"
    assert dict(general.key_font.axes) == {} and general.key_tilt == 0.0  # no fake slant
    assert food.key_font.file == "DancingScript-VF.ttf"
    assert dict(food.key_font.axes) == {"weight": 700}
    assert food.main_font == FONT_PACKS["vi_an"].headline
    mixed = render_look(request_for(look, TEXTS[look], "food"))
    plain = render_look(request_for(look, TEXTS[look], "general"))
    assert mixed.tobytes() != plain.tobytes()


def test_dancing_script_is_the_unmodified_variable_font_of_googlefonts() -> None:
    data = font_file("DancingScript-VF.ttf").read_bytes()
    assert hashlib.sha256(data).hexdigest() == DANCING_SHA256
    assert hashlib.sha256(font_file("OFL-dancingscript.txt").read_bytes()).hexdigest() == OFL_SHA256
    # the name table still says what upstream says: version, reserved name, no renaming
    assert "Version 2.001".encode("utf-16-be") in data
    assert 'Reserved Font Name "Dancing Script"'.encode("utf-16-be") in data
    tables = {
        data[12 + 16 * i : 16 + 16 * i].decode(): i
        for i in range(struct.unpack(">H", data[4:6])[0])
    }
    assert {"fvar", "gvar", "avar"} <= set(tables)  # still variable: nothing cut out of it
    bold, regular = (
        load_face(font_file("DancingScript-VF.ttf"), 80, {"weight": 700}),
        load_face(font_file("DancingScript-VF.ttf"), 80, {"weight": 400}),
    )
    assert bold.getlength("nóng hổi") > regular.getlength("nóng hổi")


def test_dancing_script_has_every_vietnamese_letter_the_looks_use() -> None:
    face = load_face(font_file("DancingScript-VF.ttf"), 80, {"weight": 700})
    missing = [
        ch
        for ch in "ăâêôơưđàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ"
        if face.getmask(ch).getbbox() is None
    ]
    assert not missing


def test_old_looks_keep_their_cache_key_and_new_ones_have_their_own() -> None:
    old = LookRequest("1", ("Cá kho",))
    fields = [LOOKS_VERSION, "1", ["Cá kho"], "vi_an", "beige", [], None]
    expected = hashlib.sha256(
        json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    assert old.key == expected
    food = request_for("m1", "Cá kho", "food")
    keys = {
        food.key,
        request_for("m1", "Cá kho", "general").key,
        request_for("m1", "Cá kho", "food", scrim=1).key,
        request_for("m1", "Cá kho", "food", dark=True).key,
        request_for("m2", "Cá kho", "food", align="right").key,
    }
    assert len(keys) == 5 and old.key not in keys


def test_options_only_go_with_a_chu_moi_look_and_say_what_they_are() -> None:
    with pytest.raises(ValueError, match="takes no chu-moi options"):
        LookRequest("1", ("Cá kho",), opts=ChuMoiOpts()).validate()
    for bad in (ChuMoiOpts(industry="tech"), ChuMoiOpts(align="top"), ChuMoiOpts(scrim=3)):
        with pytest.raises(ValueError):
            LookRequest("m1", ("Cá kho",), opts=bad).validate()


def test_the_same_request_gives_the_same_bytes() -> None:
    request = request_for("m9", "Giòn rụm!")
    first = look_png(request).png
    drawing.cache_clear()
    look_png.cache_clear()
    assert look_png(request).png == first


def test_m9_has_a_sharp_picture_and_four_more_blurred_ones_for_each_word() -> None:
    shape = drawing(request_for("m9", "Giòn rụm!"))
    flies = [item.part for item in shape.placed if item.part.kind == "fly"]
    assert len(flies) == 2 * (1 + len(M9_BLUR_K))
    sharp = [p for p in flies if dict(p.meta)["k"] == 0]
    assert len(sharp) == 2 and {dict(p.meta)["sign"] for p in sharp} == {1.0, -1.0}
    for blurred in (p for p in flies if dict(p.meta)["k"]):
        reference = next(p for p in sharp if p.order == blurred.order)
        assert blurred.img.width == reference.img.width + 2 * dict(blurred.meta)["k"]
        assert not blurred.inside  # the resting picture is the sharp one


def test_a_horizontal_blur_of_a_picture_with_clear_pixels_leaves_no_dark_rim() -> None:
    sprite = Image.new("RGBA", (40, 20), (0, 0, 0, 0))  # clear pixels hold black ...
    sprite.paste((255, 255, 255, 255), (15, 5, 25, 15))  # ... the text is white
    blurred = np.asarray(blur_horizontal(sprite, 6))
    visible = blurred[..., 3] > 10
    assert visible.sum() > 100
    assert blurred[..., :3][visible].min() >= 250  # premultiplied: no grey from the black
    assert blurred.shape[1] == 40 + 12
    smeared = blurred[10, :, 3]
    assert smeared[10] < 255 and smeared[26] > 0  # it did spread sideways


def test_scrim_and_dark_ink_change_the_pieces() -> None:
    plain = drawing(request_for("m1", "Bò nướng lá lốt"))
    scrimmed = drawing(request_for("m1", "Bò nướng lá lốt", scrim=1))
    first = scrimmed.placed[0].part
    assert first.kind == "scrim" and not first.inside
    assert first.img.width == pytest.approx(plain.width * 1.4, abs=2)
    assert first.img.getchannel("A").getextrema()[1] == pytest.approx(0.385 * 255, abs=3)
    assert scrimmed.image.tobytes() == plain.image.tobytes()  # the resting picture is the text
    dark = np.asarray(drawing(request_for("m1", "Bò nướng lá lốt", dark=True)).image)
    solid = dark[dark[..., 3] > 250][:, :3].astype(float)
    assert (0.299 * solid[:, 0] + 0.587 * solid[:, 1] + 0.114 * solid[:, 2]).mean() < 110


def test_the_chu_moi_zone_is_its_own_and_the_studio_zone_is_untouched() -> None:
    assert (ZONE_LEFT, ZONE_RIGHT, ZONE_TOP, ZONE_BOTTOM) == (60, 1020, 200, 1500)
    assert (SAFE_ZONE.left, SAFE_ZONE.right, SAFE_ZONE.top, SAFE_ZONE.bottom) == (60, 120, 200, 480)


def test_m7_food_is_cream_with_a_gold_last_word_and_general_is_the_neon_palette() -> None:
    food = arc_inks("NGON TRÒN VỊ", style_for("food"), 100)
    assert all(ink.grad == ((255, 254, 250), (250, 242, 228)) for ink in food[:9])  # cream
    assert all(ink.grad == ((255, 236, 160), (255, 198, 92)) for ink in food[10:])  # gold: VỊ
    assert all(ink.stroke_col == (73, 39, 24) for ink in food)  # brown edge, as the demo
    general = arc_inks("NGON TRÒN VỊ", style_for("general"), 100)
    assert {ink.font.file for ink in general} == {"BeVietnamPro-Bold.ttf"}
    assert general[0].grad == style_for("general").main_grad
    assert (
        general[0].stroke_col == (28, 34, 48) and general[11].grad == style_for("general").key_grad
    )


def test_a_dotted_capital_on_a_leaning_arc_wears_be_vietnam_pro_and_in_the_middle_it_does_not() -> (
    None
):
    food = style_for("food")
    leaning = arc_inks("NGON TRÒN VỊ", food, 100)  # the I with a dot is the last letter: far round
    assert leaning[11].font.file == "BeVietnamPro-Bold.ttf" and leaning[0].font.family == "baloo2"
    letters, _ = arc_geometry("NGON VỊ NGON", arc_inks("NGON VỊ NGON", food, 100), 100)
    middle = arc_inks("NGON VỊ NGON", food, 100)
    at = [i for i, c in enumerate("NGON VỊ NGON") if c == "Ị"][0]
    assert abs(math.degrees(letters[at][2])) < 20 and middle[at].font.family == "baloo2"
    for tall in ("Ạ", "Ặ", "Ộ", "Ụ"):  # every capital with a dot under it
        assert is_dotted_capital(tall)
    assert (
        not is_dotted_capital("Ọ".lower())
        and not is_dotted_capital("A")
        and not is_dotted_capital("Ả")
    )
    pictured = drawing(LookRequest(M7, ("NGON TRÒN VỊ",), opts=ChuMoiOpts()))
    assert len([p for p in pictured.placed if p.part.kind == "char"]) == 10
