"""Manual reveal, including the area swept by each trailing copy."""

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import pytest
from tests.helpers.planning import make_bounds
from tests.helpers.timelines import make_effect_draft

from vian_studio.config import Settings
from vian_studio.planning.formats import FORMATS
from vian_studio.planning.overlay_edit import animation_label
from vian_studio.planning.schemas import Placement, TextOverlay, TimelineDraft, json_schema_for
from vian_studio.rendering.filtergraph import (
    ClipAsset,
    FfmpegPlan,
    FilterGraphBuilder,
    RenderAssets,
    RenderQuality,
)
from vian_studio.rendering.font_packs import font_file, load_face
from vian_studio.rendering.region_avoid import FrameRegions
from vian_studio.rendering.stack_ghost import FONT, MIN_WORD_PX, Stack, StackWord, stack_for
from vian_studio.rendering.subtitles import SAFE_ZONE, ApproxMeasure, TextLayouter
from vian_studio.rendering.text_collide import dish_box


def build(
    text: str,
    duration: int = 3500,
    *,
    regions: FrameRegions | None = None,
    point: tuple[float, float] | None = None,
    quality: RenderQuality = RenderQuality.REVIEW,
    phrase: str | None = None,
    placement: dict[str, Any] | None = None,
    start: int = 0,
) -> FfmpegPlan:
    bounds = make_bounds(20)

    def edit(raw: dict[str, Any]) -> None:
        tracks = raw["timeline"]["tracks"]
        tracks["text"] = tracks["text"][:1]
        tracks["text"][0].update(animation="stack_ghost", start_ms=start, end_ms=start + duration)
        if placement:
            tracks["text"][0]["placement"] = placement
        if phrase:
            tracks["text"][0]["highlight_text"] = phrase

    draft = make_effect_draft(bounds, edit, hook=text, video_format="story", manual_effects=True)
    scene = draft.timeline.tracks.video[0].scene_id
    assets = RenderAssets(
        clips={s: ClipAsset(Path("source.mp4"), True) for s in bounds},
        font=Path("font.ttf"),
        region_avoid={scene: regions or FrameRegions()},
        dish_focus={scene: point} if point else {},
    )
    builder = FilterGraphBuilder(
        Settings(_env_file=None, render_text_looks=True), TextLayouter(ApproxMeasure())
    )
    return builder.build(draft, assets, quality=quality, ffmpeg="ffmpeg", output=Path("out.mp4"))


def overlay(text: str, phrase: str | None = None) -> TextOverlay:
    return TextOverlay(
        text=text,
        start_ms=0,
        end_ms=6000,
        style="cta",
        animation="stack_ghost",
        highlight_text=phrase,
    )


def rows_of(stack: Stack) -> list[list[StackWord]]:
    rows: dict[int, list[StackWord]] = {}
    for word in stack.words:
        rows.setdefault(word.baseline, []).append(word)
    return [rows[key] for key in sorted(rows)]


def test_manual_only() -> None:
    assert animation_label("stack_ghost") == "Xếp từng từ + bóng mờ"
    assert "stack_ghost" in FORMATS["story"].editor_animations
    assert "stack_ghost" not in FORMATS["story"].allowed_animations
    assert all("stack_ghost" not in fmt.text_animations for fmt in FORMATS.values())
    assert "stack_ghost" not in json.dumps(json_schema_for(TimelineDraft))


@pytest.mark.parametrize("quality", list(RenderQuality))
def test_words_enter_in_order_with_three_fading_copies_and_hold(quality: RenderQuality) -> None:
    text = "Mực rang cháy cạnh"
    plan = build(
        unicodedata.normalize("NFD", text),
        quality=quality,
        phrase=unicodedata.normalize("NFD", "cháy cạnh"),
    )
    words = [f for f in plan.staged if f.text is not None]
    assert [f.text for f in words] == text.split()
    assert [len(line.split()) for line in plan.layouts[0].lines] == [2, 2]
    sizes = set()
    starts = []
    for word in words:
        layers = [p for p in plan.filter_graph.split("drawtext=") if f"textfile={word.name}:" in p]
        assert len(layers) == 4
        far, middle, near, main = layers
        assert "alpha='0.3*" in far and "alpha='0.45*" in middle and "alpha='0.65*" in near
        # the copies are soft fill only (no outline stack that smears); the word itself fades in
        assert all("bordercolor" not in p and "shadowcolor" not in p for p in layers[:3])
        assert "bordercolor" in main and "alpha='clip((t-" in main
        assert all("expansion=none" in p and "clip(" in p for p in layers)
        assert len({p.split(":y=")[1].split(":")[0] for p in layers}) == 4
        sizes.add(main.split("fontsize=")[1].split(":")[0])
        windows = [re.search(r"between\(t,([\d.]+),([\d.]+)\)", p) for p in layers]
        assert all(windows)
        spans = [(float(m[1]), float(m[2])) for m in windows if m]
        start, end = spans[-1]
        assert all(a == start and a < b <= a + 0.2501 for a, b in spans[:3])
        assert end == 3.5
        starts.append(start)
    assert len(sizes) > 1
    assert all(b - a >= 0.2999 for a, b in zip(starts, starts[1:], strict=False))
    assert starts[-1] + 0.25 + 1.0 <= end


def test_the_copies_trail_far_behind_the_word_at_the_start() -> None:
    plan = build("Cơm nhà mình")
    first = [p for p in plan.filter_graph.split("drawtext=") if "textfile=stack_00_00.txt:" in p]
    gaps = []
    for layer in first[:3]:
        expr = layer.split(":y='")[1].split("':")[0]
        gaps.append(int(re.findall(r"\+(\d+)\*\(1-clip", expr)[1]))  # the second term: the lag
    assert gaps == sorted(gaps, reverse=True)
    assert gaps[0] >= 80 and gaps[-1] >= 25


@pytest.mark.parametrize(
    "text",
    ["Mực rang me", "Bắp tẩm hành nóng", "Cơm nhà mình ngon", "Mời cả nhà cùng ăn cơm nhé"],
)
def test_without_a_phrase_nothing_is_emphasised_and_the_block_is_wide(text: str) -> None:
    stack = stack_for(overlay(text))
    assert stack is not None
    assert not any(w.accent for w in stack.words)
    assert len({w.size for w in stack.words}) == 1  # every word the same size
    assert 0.66 * 1080 <= stack.layout.width <= 0.80 * 1080
    assert len(stack.layout.lines) >= 2
    rows = rows_of(stack)
    assert len(rows) == len(stack.layout.lines)
    left = [min(w.x for w in row) for row in rows]
    assert all(abs(a - b) >= 60 for a, b in zip(left, left[1:], strict=False))
    assert left[0] < left[1]  # even rows lean left, odd rows lean right


def test_the_phrase_of_the_script_makes_its_words_big_and_nothing_else_does() -> None:
    stack = stack_for(overlay("Mời cả nhà cùng ăn cơm nhé", "ăn cơm"))
    assert stack is not None
    assert 0.66 * 1080 <= stack.layout.width <= 0.80 * 1080
    big = [w for w in stack.words if w.accent]
    rest = [w for w in stack.words if not w.accent]
    assert [w.text for w in big] == ["ăn", "cơm"]
    assert len({w.size for w in rest}) == 1
    normal = rest[0].size
    assert all(1.6 * normal <= w.size <= normal / 0.6 for w in big)
    one = stack_for(overlay("Mực rang me", "rang"))
    assert one is not None
    assert [w.text for w in one.words if w.accent] == ["rang"]
    for stale in ("cá", "me rang", "Mực rang me", "tôm"):  # not whole words in order, or all
        other = stack_for(overlay("Mực rang me", stale))
        assert other is not None
        assert not any(w.accent for w in other.words), stale


@pytest.mark.parametrize("phrase", [None, "ăn cơm"])
def test_the_words_never_go_below_the_floor_and_the_ratio(phrase: str | None) -> None:
    for text in ("Cơm nhà", "Mực rang me", "Mời cả nhà cùng ăn cơm nhé", "Mời cả nhà ăn cơm"):
        stack = stack_for(overlay(text, phrase if phrase and phrase in text else None))
        assert stack is not None
        sizes = sorted({w.size for w in stack.words})
        assert sizes[0] >= MIN_WORD_PX
        assert sizes[0] >= 0.6 * sizes[-1]


def test_the_schema_lets_a_stack_carry_a_phrase_but_nothing_else_does() -> None:
    assert overlay("Mực rang me", "rang").highlight_text == "rang"
    with pytest.raises(ValueError, match="highlight_text"):
        TextOverlay(
            text="Mực rang me",
            start_ms=0,
            end_ms=3000,
            style="cta",
            animation="fade",
            highlight_text="rang",
        )


@pytest.mark.parametrize("text", ["Bắp tẩm hành", "Mời cả nhà cùng ăn cơm nhé"])
def test_safe_block_clear_of_dish_point_and_face(text: str) -> None:
    plan = build(text, regions=FrameRegions(faces=((0, 200, 1080, 380),)), point=(0.5, 0.82))
    layout = plan.layouts[0]
    left, top, right, bottom = layout.bounds
    assert SAFE_ZONE.left <= left < right <= 1080 - SAFE_ZONE.right
    assert 380 < top < bottom < 1274
    assert " ".join(layout.lines) == text


def test_a_block_with_too_little_room_shrinks_instead_of_being_dropped() -> None:
    plan = build(
        "Mực rang me", regions=FrameRegions(faces=((0, 200, 1080, 800),)), point=(0.5, 0.82)
    )
    assert any("stack_ghost_shrunk" in w for w in plan.warnings)
    assert not any("skipped" in w for w in plan.warnings)
    _, top, _, bottom = plan.layouts[0].bounds
    assert 800 < top < bottom < 1274
    assert "drawtext=" in plan.filter_graph


def test_below_the_size_floor_the_style_is_dropped_with_the_reason() -> None:
    plan = build(
        "Mời cả nhà cùng ăn cơm nhé",
        regions=FrameRegions(faces=((0, 200, 1080, 950),)),
        point=(0.5, 0.82),
    )
    (warning,) = [w for w in plan.warnings if "stack_ghost" in w]
    assert "stack_ghost_skipped" in warning and "64" in warning
    assert "drawtext=" not in plan.filter_graph


def test_no_clear_area_is_reported_instead_of_painting_over_the_food() -> None:
    plan = build("Cơm nhà", regions=FrameRegions(dish=((0, 0, 1080, 1920),)))
    assert any("stack_ghost" in w for w in plan.warnings)
    assert "drawtext=" not in plan.filter_graph


def test_short_slot_falls_back_instead_of_rushing_the_words() -> None:
    plan = build("Mời cả nhà cùng ăn cơm", 1500)
    assert any("stack_ghost" in w and "fade" in w for w in plan.warnings)
    assert plan.filter_graph.count("drawtext=") == 1


# ------------------------------------------------ review of K1 (19/12): C2, C3, S1, S2, N1

SENTENCE = "Mời cả nhà cùng ăn cơm nhé"


def long_overlay(text: str = SENTENCE, phrase: str | None = None) -> TextOverlay:
    return overlay(text, phrase)


def test_c2_the_shrink_follows_the_real_size_down_to_the_floor() -> None:
    sizes = []
    for factor in (1.0, 0.85, 0.72, 0.6, 0.5, 0.42, 0.0):
        stack = stack_for(long_overlay(), shrink=factor)
        assert stack is not None
        sizes.append(stack.layout.font_size)
    assert sizes[0] > 100  # the full size (132 px in the review)
    assert sizes == sorted(sizes, reverse=True)  # never bigger as it shrinks
    assert len(set(sizes)) == len(sizes) or sizes[-2:] == [MIN_WORD_PX, MIN_WORD_PX]
    assert sizes[1] <= round(sizes[0] * 0.85) + 4 and sizes[3] <= round(sizes[0] * 0.6) + 4
    assert sizes[-1] == MIN_WORD_PX  # the last step is exactly the floor


def test_c2_a_sentence_beside_a_face_and_the_dish_is_drawn_smaller_not_dropped() -> None:
    plan = build(SENTENCE, regions=FrameRegions(faces=((0, 200, 1080, 800),)), point=(0.5, 0.82))
    assert not any("skipped" in w for w in plan.warnings), plan.warnings
    assert "drawtext=" in plan.filter_graph
    (note,) = [w for w in plan.warnings if "stack_ghost_shrunk" in w]
    full = stack_for(long_overlay())
    assert full is not None
    drawn = plan.layouts[0]
    ratio = drawn.font_size / full.layout.font_size
    stated = float(re.search(r"at ([0-9.]+) of its size", note).group(1))  # type: ignore[union-attr]
    assert abs(stated - ratio) <= 0.02  # the warning says the real ratio
    assert drawn.font_size >= MIN_WORD_PX
    assert drawn.bounds[1] > 800 and drawn.bounds[3] < dish_box(0.5, 0.82)[1]


@pytest.mark.parametrize("point", [(0.5, 0.23), (0.5, 0.30)])
def test_c3_a_short_slot_is_drawn_as_fade_in_a_clear_place_not_dropped(
    point: tuple[float, float],
) -> None:
    plan = build("Mời cả nhà cùng ăn cơm", 1500, point=point)
    assert not any("skipped" in w for w in plan.warnings), plan.warnings
    assert any("stack_ghost" in w and "fade" in w for w in plan.warnings)
    assert plan.filter_graph.count("drawtext=") == 1
    left, top, right, bottom = plan.layouts[0].bounds
    dish = dish_box(*point)
    assert not (left < dish[2] and dish[0] < right and top < dish[3] and dish[1] < bottom)


def test_c3_a_sentence_over_the_word_limit_or_turned_text_also_falls_back_clear() -> None:
    nine = "Mời cả nhà cùng ăn cơm nhé hôm nay nhé"
    plan = build(nine, 6000, point=(0.5, 0.5))
    assert not any("skipped" in w for w in plan.warnings), plan.warnings
    assert plan.filter_graph.count("drawtext=") == 1
    turned = build(
        "Cơm nhà mình", 3000, point=(0.5, 0.5), placement={"x": 0.5, "y": 0.5, "rotation": 8}
    )
    assert not any("skipped" in w for w in turned.warnings), turned.warnings


def ink_box(stack: Stack, scale: float) -> tuple[float, float, float, float]:
    """The outer edge of the ink (outline included) of a stack drawn at `scale`, in 1080x1920
    pixels, measured on the real glyphs like the render draws them (outline max(4, size/26))."""
    left = top = 1e9
    right = bottom = -1e9
    for word in stack.words:
        size = round(word.size * scale)
        border = max(4, round(size / 26))
        face = load_face(font_file(FONT), size)
        x0, y0, x1, y1 = face.getbbox(word.text, anchor="ls", stroke_width=border)
        x = round((stack.layout.center_x + word.x) * scale)
        base = round((stack.layout.top + word.baseline) * scale)
        left, top = min(left, (x + x0) / scale), min(top, (base + y0) / scale)
        right, bottom = max(right, (x + x1) / scale), max(bottom, (base + y1) / scale)
    return left, top, right, bottom


@pytest.mark.parametrize(
    ("text", "phrase"), [("Ăn đi", "Ăn"), ("Ớt à", "Ớt"), ("Ốc", None), ("Ớt cay", "cay")]
)
@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_s1_the_outline_stays_inside_the_safe_zone_at_the_top_edge(
    text: str, phrase: str | None, scale: float
) -> None:
    ov = overlay(text, phrase).model_copy(
        update={"placement": Placement(x=0.5, y=0.0, scale=1.0)}  # asks for the very top
    )
    stack = stack_for(ov)
    assert stack is not None
    left, top, right, bottom = ink_box(stack, scale)
    assert top >= SAFE_ZONE.top
    assert left >= SAFE_ZONE.left and right <= 1080 - SAFE_ZONE.right
    low = overlay(text, phrase).model_copy(update={"placement": Placement(x=0.5, y=1.0)})
    stack = stack_for(low)
    assert stack is not None
    assert ink_box(stack, scale)[3] <= 1920 - SAFE_ZONE.bottom


def test_s2_a_text_that_has_room_beside_the_obstacle_slides_instead_of_being_dropped() -> None:
    face = (480, 200, 600, 1440)
    plan = build("Ớt", regions=FrameRegions(faces=(face,)))
    assert not any("skipped" in w for w in plan.warnings), plan.warnings
    assert not any("shrunk" in w for w in plan.warnings), plan.warnings  # full size, only moved
    assert plan.filter_graph.count("drawtext=") == 4
    left, top, right, bottom = plan.layouts[0].bounds
    assert right <= face[0] and left >= SAFE_ZONE.left


def test_n1_a_one_word_sentence_whose_phrase_is_the_whole_sentence_has_no_emphasis() -> None:
    stack = stack_for(overlay("Cơm", "Cơm"))
    assert stack is not None
    assert not any(w.accent for w in stack.words)
    two = stack_for(overlay("Cơm nhà", "Cơm nhà"))
    assert two is not None and not any(w.accent for w in two.words)


def test_s3_measuring_is_cached_by_size_and_a_new_position_measures_nothing() -> None:
    from vian_studio.rendering import stack_ghost

    sentence = overlay("Mực rang cháy cạnh cho cả nhà", "cháy cạnh")
    stack_ghost._ink.cache_clear()
    stack_ghost._shape.cache_clear()
    for factor in stack_ghost.SHRINK_STEPS:  # the six levels of the placer: 1057 measures before
        assert stack_for(sentence, shrink=factor) is not None
    assert stack_ghost._ink.cache_info().misses < 150
    before = stack_ghost._shape.cache_info().misses
    for step in range(60):  # the same block at 60 other places: no new measuring at all
        spot = Placement(x=0.2 + step % 10 * 0.06, y=0.2 + step // 10 * 0.1)
        assert stack_for(sentence.model_copy(update={"placement": spot})) is not None
    assert stack_ghost._shape.cache_info().misses == before


def _sticker_plan(cta_at: int, regions: FrameRegions) -> FfmpegPlan:
    """A story whose CTA is a stack from `cta_at`; clip 3 (6000-11000 ms) carries a sticker."""
    bounds = make_bounds(20)

    def edit(raw: dict[str, Any]) -> None:
        tracks = raw["timeline"]["tracks"]
        tracks["video"][2]["sticker"] = "yum"
        tracks["text"][1].update(animation="stack_ghost", start_ms=cta_at, end_ms=cta_at + 5000)

    draft = make_effect_draft(bounds, edit, video_format="story", manual_effects=True)
    assets = RenderAssets(
        clips={s: ClipAsset(Path("source.mp4"), True) for s in bounds},
        font=Path("font.ttf"),
        region_avoid={"scene-3": regions, "scene-6": regions},
    )
    builder = FilterGraphBuilder(
        Settings(_env_file=None, render_text_looks=True, render_fps=30),
        TextLayouter(ApproxMeasure()),
    )
    return builder.build(
        draft, assets, quality=RenderQuality.REVIEW, ffmpeg="ffmpeg", output=Path("out.mp4")
    )


def test_s4_a_stack_that_is_left_out_does_not_move_the_stickers_it_never_hides() -> None:
    wall = FrameRegions(
        dish=((0, 0, 1080, 1920),)
    )  # no clear place anywhere: the stack is left out
    left_out = _sticker_plan(6000, wall)
    assert any("stack_ghost_skipped" in w for w in left_out.warnings), left_out.warnings
    elsewhere = _sticker_plan(20000, wall)  # the same stack, in a clip that has no sticker
    stickers = [c for c in left_out.filter_graph.split(";") if re.search(r"\[stk\d+\]overlay=", c)]
    others = [c for c in elsewhere.filter_graph.split(";") if re.search(r"\[stk\d+\]overlay=", c)]
    assert stickers and stickers == others


def test_s4_an_arrow_from_a_text_that_is_left_out_is_left_out_with_the_text_numbers_kept() -> None:
    from vian_studio.rendering.annotations import place_annotations

    bounds = make_bounds(20)

    def edit(raw: dict[str, Any]) -> None:
        tracks = raw["timeline"]["tracks"]
        tracks["text"][0]["animation"] = "none"
        tracks["video"][0]["annotations"] = [
            {
                "kind": "arrow",
                "placement": {"x": 0.5, "y": 0.5},
                "text_ref": 0,
                "target": {"x": 0.5, "y": 0.62},
                "start_ms": 0,
                "end_ms": 2000,
            }
        ]

    draft = make_effect_draft(bounds, edit, video_format="story", manual_effects=True)
    layouter = TextLayouter(ApproxMeasure())
    drawn, problems = place_annotations(draft.timeline, layouter, None, 28000)
    assert [p.index for p in drawn] == [0], [p.message for p in problems]
    drawn, problems = place_annotations(draft.timeline, layouter, None, 28000, None, {0})
    assert not drawn and "not drawn" in problems[0].message
