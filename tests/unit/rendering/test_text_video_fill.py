"""Style 3, video in text (rendering/text_video_fill.py): the mask, the timing of the opening,
whether a scene may carry it, and what it does to the filter graph (nothing, for a clip that does
not ask)."""

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from tests.helpers.drawexpr import evaluate
from tests.helpers.planning import make_bounds
from tests.helpers.timelines import make_effect_draft

from vian_studio.config import Settings
from vian_studio.planning.schemas import TimelineDraft
from vian_studio.rendering import text_video_fill as T
from vian_studio.rendering.filtergraph import (
    ClipAsset,
    FfmpegPlan,
    FilterGraphBuilder,
    RenderAssets,
    RenderQuality,
)
from vian_studio.rendering.subtitles import ApproxMeasure, TextLayouter

FPS = 30
BOUNDS = make_bounds(20)
SOURCE = Path("C:/data/source.mp4")
FONT = Path("C:/Windows/Fonts/arial.ttf")
LAYOUTER = TextLayouter(ApproxMeasure())
SIZE = (1080, 1920)


# ---------------------------------------------------------------- the word
def test_a_dot_below_is_taken_off_the_letter_and_kept_as_a_place() -> None:
    assert T.split_dots("MỊ AN") == ("MI AN", (1,))
    assert T.split_dots("ỊẠ") == ("IA", (0, 1))
    assert T.split_dots("PHỞ BÒ") == ("PHỞ BÒ", ())  # hook and grave stay on their letters


def test_a_dot_below_under_another_mark_leaves_that_mark() -> None:
    # Ặ = A + breve + dot below; Ợ = O + horn + dot below
    assert T.split_dots("Ặ") == ("Ă", (0,))
    assert T.split_dots("Ợ") == ("Ơ", (0,))


def test_the_word_is_drawn_in_upper_case_with_single_spaces() -> None:
    assert T.normalise_text("  mị   an ") == "MỊ AN"


@pytest.mark.parametrize(
    ("text", "code"),
    [
        (None, "no_text"),
        ("   ", "no_text"),
        ("MỘT HAI BA", "text_too_long"),
        ("CHẢ TÔM CỐM", "text_too_long"),
        ("ABCDEFGHIJK", "text_too_long"),
    ],
)
def test_a_word_that_is_too_long_or_missing_is_refused(text: str | None, code: str) -> None:
    problem = T.text_problem(text)
    assert problem is not None and problem.startswith(code)


@pytest.mark.parametrize("text", ["MỊ AN", "PHỞ", "BÚN CHẢ", "NGON"])
def test_a_short_word_is_accepted(text: str) -> None:
    assert T.text_problem(text) is None


# ---------------------------------------------------------------- the mask
def test_the_mask_is_two_times_the_frame_and_the_word_stays_in_the_safe_zone() -> None:
    mask = T.build_mask("MỊ AN")
    assert mask.image.size == (SIZE[0] * T.MASK_SCALE, SIZE[1] * T.MASK_SCALE)
    left, top, right, bottom = mask.box
    # at the end of the hold the word is BREATH bigger about the middle of the frame
    grow = 1 + T.BREATH
    assert (left - 540) * grow + 540 >= T.SAFE_X[0]
    assert (right - 540) * grow + 540 <= T.SAFE_X[1]
    assert top >= T.SAFE_Y[0] and bottom <= T.SAFE_Y[1]
    assert (right - left) / SIZE[0] >= 0.8  # a big word, as in the demo (it was 89 %)


@pytest.mark.parametrize("centre", [0.2, 0.55, 0.95])
def test_a_word_asked_to_sit_too_high_or_too_low_is_kept_inside_the_safe_zone(
    centre: float,
) -> None:
    _, top, _, bottom = T.build_mask("MỊ AN", centre).box
    assert top >= T.SAFE_Y[0] and bottom <= T.SAFE_Y[1]


def test_the_pivot_is_inside_a_stroke_near_the_middle_of_the_frame() -> None:
    for text in ("MỊ AN", "PHỞ BÒ", "NGON", "ÉP"):
        mask = T.build_mask(text)
        x, y = mask.pivot
        array = np.asarray(mask.image)
        assert array[round(y * T.MASK_SCALE), round(x * T.MASK_SCALE)] > 250, text
        assert mask.radius >= T.MIN_SOLID_RADIUS, text
        assert abs(x - 540) <= 360, text
        # the whole round hole of that radius is white (a little less: an eroded hole is an octagon)
        r = int(mask.radius * 0.9) * T.MASK_SCALE
        cx, cy = round(x * T.MASK_SCALE), round(y * T.MASK_SCALE)
        yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
        disc = array[cy - r : cy + r + 1, cx - r : cx + r + 1][(xx**2 + yy**2) <= r * r]
        assert disc.min() > 128, text


def test_the_heavy_tone_dot_is_a_round_dot_apart_from_the_letter_never_an_exclamation_mark() -> (
    None
):
    mask = T.build_mask("MỊ AN")
    assert len(mask.dots) == 1
    cx, cy, r = mask.dots[0]
    array = np.asarray(mask.image) > 128
    s = T.MASK_SCALE
    x, y, radius = round(cx * s), round(cy * s), round(r * s)
    assert array[y, x]  # white at the middle of the dot
    # round: as wide as it is high (a dot stretched like the letters would read as "!")
    run = array[y, x - radius - 6 : x + radius + 7]
    column = array[y - radius - 3 : y + radius + 7, x]  # from just above the dot to under it
    assert abs(int(run.sum()) - 2 * radius) <= 2 * s
    assert abs(int(column.sum()) - 2 * radius) <= 2 * s
    # apart from the letter: dark rows between the foot of the I and the dot
    assert not array[y - radius - 3 : y - radius - 1, x - 2 : x + 3].any()
    assert array[y - 4 * radius : y - 2 * radius, x].any()  # ... and the I's stem above them


def test_a_word_with_no_dot_has_none() -> None:
    assert T.build_mask("PHỞ BÒ").dots == ()


def test_a_word_that_cannot_be_drawn_raises() -> None:
    with pytest.raises(ValueError, match="text_too_long"):
        T.build_mask("CHẢ TÔM CỐM")


def test_the_mask_picture_is_a_png_of_the_frame_it_is_drawn_for() -> None:
    mask = T.build_mask("NGON")
    for size in (SIZE, (540, 960)):
        image = Image.open(__import__("io").BytesIO(T.mask_png(mask, size)))
        assert image.size == (size[0] * T.MASK_SCALE, size[1] * T.MASK_SCALE)
        assert image.mode == "L"


def test_the_background_follows_the_industry() -> None:
    def middle(industry: str | None) -> tuple[int, ...]:
        image = Image.open(__import__("io").BytesIO(T.background_png((108, 192), industry)))
        return image.convert("RGB").getpixel((54, 100))  # type: ignore[return-value]

    food, general = middle("food"), middle("general")
    assert abs(food[0] - 0x3A) <= 4 and abs(food[2] - 0x1B) <= 4  # house brown
    assert general[2] > general[0] + 10  # a cool ink: more blue than red
    assert middle(None) == food and middle("unknown") == food


# ---------------------------------------------------------------- the opening
def make_plan(text: str = "MỊ AN", length_ms: int = 5000) -> T.FillPlan:
    plan, why = T.plan_fill(3, text, length_ms, SIZE)
    assert plan is not None, why
    return plan


def test_the_word_breathes_in_the_hold_and_opens_in_the_opening() -> None:
    plan = make_plan()
    assert plan.zoom(0.0) == pytest.approx(1.0)
    assert plan.zoom(T.HOLD_S - 1e-6) == pytest.approx(1 + T.BREATH, abs=1e-3)
    assert plan.zoom(T.HOLD_S + T.OPEN_S) == pytest.approx(plan.zoom_end)
    assert plan.zoom(T.HOLD_S + T.OPEN_S + 2) == pytest.approx(plan.zoom_end)
    times = [i / FPS for i in range(int(5 * FPS))]
    zooms = [plan.zoom(t) for t in times]
    assert zooms == sorted(zooms)  # never backwards
    assert plan.zoom_end >= T.MIN_TOTAL_ZOOM


def test_the_opening_covers_the_corners_with_the_stroke_it_zooms_into() -> None:
    plan = make_plan()
    mask = T.build_mask("MỊ AN")
    half_diagonal = math.hypot(*SIZE) / 2
    covered = plan.zoom_end * mask.radius
    assert covered >= half_diagonal or plan.zoom_end == T.MAX_TOTAL_ZOOM


@pytest.mark.parametrize("text", ["MỊ AN", "NGON", "PHỞ BÒ"])
def test_the_expressions_say_what_the_plan_says(text: str) -> None:
    plan = make_plan(text)
    zoom, cx, cy = (
        T.zoom_expression(plan, FPS),
        T.centre_expression(plan, FPS, 0),
        T.centre_expression(plan, FPS, 1),
    )
    for frame in range(0, 150, 7):
        t = frame / FPS
        assert evaluate(zoom, on=frame) == pytest.approx(plan.zoom(t), rel=1e-4)
        x, y = plan.centre(t)
        assert evaluate(cx, on=frame) == pytest.approx(x, abs=1e-3)
        assert evaluate(cy, on=frame) == pytest.approx(y, abs=1e-3)


def test_the_window_has_reached_the_pivot_before_the_second_zoom_starts() -> None:
    """Zoom 1 stops at 10x; the second zoom is about the middle of the frame, so the pivot must
    be there already when the total passes 10x."""
    for text in ("MỊ AN", "NGON", "PHỞ BÒ", "ÉP"):
        plan = make_plan(text)
        t = T.HOLD_S
        while plan.zoom(t) < T.MAX_STAGE_ZOOM and t < T.HOLD_S + T.OPEN_S:
            t += 0.001
        x, y = plan.centre(t)
        assert (x, y) == pytest.approx(plan.pivot, abs=0.5), text


def test_the_opening_ends_in_plain_white_for_the_rest_of_the_clip() -> None:
    plan = make_plan()
    chains = ";".join(T.fill_chains(plan, video="a", mask_input=1, bg_input=2, out="b", fps=FPS))
    assert f"fade=t=in:st={T.HOLD_S + T.OPEN_S - T.FADE_S:g}:d={T.FADE_S:g}" in chains
    assert T.HOLD_S + T.OPEN_S - T.FADE_S > T.HOLD_S  # the white starts inside the opening


def test_the_chains_use_no_if_and_stay_inside_the_zoompan_limit() -> None:
    plan = make_plan()
    chains = T.fill_chains(plan, video="a", mask_input=1, bg_input=2, out="b", fps=FPS)
    text = ";".join(chains)
    assert "if(" not in text
    assert text.count("zoompan=") == 2
    assert chains[-1].endswith("[b]")
    assert "[1:v:0]" in text and "[2:v:0]" in text and "[a]" in text


def test_a_clip_too_short_to_open_gets_no_plan() -> None:
    plan, why = T.plan_fill(0, "MỊ AN", T.MIN_RENDER_MS - 1, SIZE)
    assert plan is None and why is not None and why.startswith("clip_too_short")
    assert T.plan_fill(0, "MỊ AN", T.MIN_RENDER_MS, SIZE)[0] is not None


def test_the_word_sits_at_the_height_of_the_dish_within_limits() -> None:
    low, _ = T.plan_fill(0, "MỊ AN", 5000, SIZE, dish_center=(0.5, 0.9))
    high, _ = T.plan_fill(0, "MỊ AN", 5000, SIZE, dish_center=(0.5, 0.1))
    assert low is not None and high is not None
    assert T.build_mask("MỊ AN", 0.65).box[1] > T.build_mask("MỊ AN", 0.4).box[1]
    assert low.pivot[1] > high.pivot[1]


# ---------------------------------------------------------------- may a scene carry it
def profile(**changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "analysed_ms": 8000,
        "luma_in": 150.0,
        "luma_out": 140.0,
        "segments": [[0, 1500, "still"], [1500, 6000, "action"], [6000, 8000, "still"]],
        "inner_cuts_ms": [],
    }
    base.update(changes)
    return base


def test_a_bright_moving_single_shot_may_carry_it() -> None:
    assert T.video_in_text_feasible("MỊ AN", profile()) == (True, "ok")


@pytest.mark.parametrize(
    ("text", "cut", "code"),
    [
        ("MỊ AN", None, "no_cut_profile"),
        ("MỊ AN", {}, "no_cut_profile"),
        ("CHẢ TÔM CỐM", profile(), "text_too_long"),
        ("MỘT HAI BA", profile(), "text_too_long"),
        (None, profile(), "no_text"),
        ("MỊ AN", profile(analysed_ms=4900), "shot_too_short"),
        ("MỊ AN", profile(inner_cuts_ms=[3200]), "inner_cut"),
        ("MỊ AN", profile(luma_in=40.0), "too_dark"),
        ("MỊ AN", profile(luma_out=60.0), "too_dark"),
        ("MỊ AN", profile(luma_in=None), "no_luma"),
        ("MỊ AN", profile(segments=[[0, 8000, "still"]]), "no_motion"),
        ("MỊ AN", profile(segments=[[0, 7000, "still"], [7000, 8000, "action"]]), "no_motion"),
    ],
)
def test_a_scene_that_cannot_carry_it_says_why(
    text: str | None, cut: dict[str, Any] | None, code: str
) -> None:
    ok, why = T.video_in_text_feasible(text, cut)
    assert not ok and why.startswith(code), why


def test_a_cut_after_the_shot_or_a_pan_does_not_stop_it() -> None:
    assert T.video_in_text_feasible("MỊ AN", profile(inner_cuts_ms=[5000]))[0]  # at the end
    pan = profile(segments=[[0, 8000, "camera"]])
    assert T.video_in_text_feasible("MỊ AN", pan)[0]  # a pan moves the picture through the letters


def test_the_shot_may_start_later_in_the_scene() -> None:
    cut = profile(analysed_ms=9000, inner_cuts_ms=[1000], segments=[[0, 9000, "action"]])
    assert not T.video_in_text_feasible("MỊ AN", cut, start_ms=0)[0]
    assert T.video_in_text_feasible("MỊ AN", cut, start_ms=1500)[0]
    assert not T.video_in_text_feasible("MỊ AN", cut, start_ms=4500)[
        0
    ]  # runs past the measured part


# ---------------------------------------------------------------- the filter graph
def clip_of(raw: dict[str, Any], index: int) -> dict[str, Any]:
    result: dict[str, Any] = raw["timeline"]["tracks"]["video"][index]
    return result


def draft_with(index: int = 3, **clip_fields: Any) -> TimelineDraft:
    def edit(raw: dict[str, Any]) -> None:
        clip_of(raw, index).update(**clip_fields)

    return make_effect_draft(BOUNDS, edit, video_format="story")


def build(draft: TimelineDraft, quality: RenderQuality = RenderQuality.REVIEW) -> FfmpegPlan:
    builder = FilterGraphBuilder(Settings(_env_file=None, render_fps=FPS), LAYOUTER)
    assets = RenderAssets(clips={s: ClipAsset(SOURCE, True) for s in BOUNDS}, font=FONT)
    return builder.build(draft, assets, quality=quality, ffmpeg="ffmpeg", output=Path("out.mp4"))


def test_a_clip_with_video_in_text_is_drawn_by_the_style() -> None:
    plan = build(draft_with(video_in_text="MỊ AN"))  # story clip 3: 5 s
    graph = plan.filter_graph
    assert "[vt3_v]" in graph and "[v3]" in graph
    assert graph.count("[vt3_v]") == 2  # made by the clip's chain, read by the mask merge
    assert graph.count("alphamerge") == 1 and graph.count("zoompan=") == 2
    names = [s.name for s in plan.staged]
    assert "fill_mask_03.png" in names and "fill_bg_03.png" in names
    staged = {s.name: s for s in plan.staged}
    assert staged["fill_mask_03.png"].data and staged["fill_bg_03.png"].data
    assert not [w for w in plan.warnings if "video_in_text" in w]
    # both pictures are inputs, after the clips', read as PNG
    argv = list(plan.argv)
    assert "fill_mask_03.png" in argv and "fill_bg_03.png" in argv
    for number in re.findall(r"\[(\d+):v:0\]loop=loop=\d+:size=1:start=0,trim=end_frame=", graph):
        assert int(number) >= 5  # past the clips' inputs


def test_the_pictures_are_the_size_of_the_render() -> None:
    plan = build(draft_with(video_in_text="MỊ AN"), RenderQuality.PREVIEW)
    staged = {s.name: s for s in plan.staged}
    mask = Image.open(__import__("io").BytesIO(staged["fill_mask_03.png"].data or b""))
    background = Image.open(__import__("io").BytesIO(staged["fill_bg_03.png"].data or b""))
    width, height = background.size
    assert (width, height) != SIZE  # the preview is smaller than the reference frame
    assert mask.size == (width * T.MASK_SCALE, height * T.MASK_SCALE)
    assert "zoompan=" in plan.filter_graph and f"s={width}x{height}" in plan.filter_graph


def test_a_timeline_without_the_field_keeps_its_graph() -> None:
    plain = build(draft_with())
    explicit = build(draft_with(video_in_text=None))
    assert plain.filter_graph == explicit.filter_graph
    assert plain.argv == explicit.argv
    for forbidden in ("fill", "alphamerge", "zoompan", "vt3_v"):
        assert forbidden not in plain.filter_graph
    assert not [s for s in plain.staged if s.name.startswith("fill_")]
    assert not [w for w in plain.warnings if "video_in_text" in w]


def test_the_other_clips_of_the_timeline_keep_their_chains() -> None:
    with_style = build(draft_with(video_in_text="MỊ AN"))
    without = build(draft_with())

    def chain_of(plan: FfmpegPlan, clip: int) -> list[str]:
        return [c for c in plan.filter_graph.split(";") if re.search(rf"\[v{clip}\]$", c)]

    for other in (0, 1, 2, 4):
        assert chain_of(with_style, other) == chain_of(without, other)


def test_a_clip_too_short_for_the_opening_is_drawn_as_before_with_a_warning() -> None:
    short = draft_with(index=0, video_in_text="MỊ AN")  # story clip 0 lasts 2 s
    plan = build(short)
    plain = build(draft_with())
    assert plan.filter_graph == plain.filter_graph
    assert [w for w in plan.warnings if w.startswith("video_in_text_skipped: clip 0")]
    assert not [s for s in plan.staged if s.name.startswith("fill_")]


def test_a_word_that_is_too_long_is_drawn_as_before_with_a_warning() -> None:
    plan = build(draft_with(video_in_text="MỘT HAI BA"))
    assert plan.filter_graph == build(draft_with()).filter_graph
    assert [
        w for w in plan.warnings if "video_in_text_skipped: clip 3" in w and "text_too_long" in w
    ]


def test_the_field_is_hidden_from_the_planner_and_absent_when_unset() -> None:
    import json

    from vian_studio.planning.schemas import json_schema_for

    assert "video_in_text" not in json.dumps(json_schema_for(TimelineDraft))
    unset = draft_with().timeline.tracks.video[3].model_dump(mode="json")
    assert "video_in_text" not in unset
    assert (
        draft_with(video_in_text="MỊ AN")
        .timeline.tracks.video[3]
        .model_dump(mode="json")["video_in_text"]
        == "MỊ AN"
    )
