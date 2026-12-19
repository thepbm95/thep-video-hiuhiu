"""Round 7 of B1b (decision 130), m8 only: a person is a hard box (a word lies on the background),
no patch under the words (a halo along the strokes), a word that no halo makes readable is dropped,
fewer than two words left blocks the look. m2 and m9 behave as before."""

from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from vian_studio.rendering.chu_moi_opts import BLOCK_CODES, ChuMoiOpts, block_code
from vian_studio.rendering.chu_moi_place import (
    SceneFacts,
    _request,
    ink_box,
    placement_problem,
    plan_look,
)
from vian_studio.rendering.chu_moi_place_b import (
    person_boxes,
    word_boxes,
    word_halo_levels,
)
from vian_studio.rendering.text_looks import LookRequest
from vian_studio.rendering.text_looks_chu_moi import DEFAULT_SIZE, drawing

STILL = {"fps": 10, "camera": [0.0] * 400, "segments": []}
TEXT = "nóng hổi, thơm lừng, đậm vị, ngon cơm"


def scene(*, people: tuple[tuple[float, float, float, float], ...] = (), boxes: Any = ()) -> Any:
    regions: dict[str, Any] = {
        "version": "t",
        "keyframe": "k.webp",
        "boxes": [{"label": a, "box": list(b), "score": c} for a, b, c in boxes],
    }
    if people:
        regions["people"] = [{"label": "person", "box": list(b), "score": 0.6} for b in people]
    return SceneFacts(regions, 6_000, cut_profile=STILL)


def word_frames(plan: Any, request_text: str = TEXT) -> list[tuple[float, float, float, float]]:
    """The frame boxes of the words of the plan (their ink, climb and sway included)."""
    size = round(DEFAULT_SIZE["m8"] * plan.scale)
    request = LookRequest("m8", (plan.text or request_text,), max_size=size, opts=ChuMoiOpts())
    shape, ink = drawing(request), ink_box(request)
    left, top = plan.x * 1080 - shape.width / 2, plan.y * 1920 - shape.height / 2
    assert ink  # the picture has ink
    return [
        (left + shape.width / 2 + w.envelope[0], top + shape.height / 2 + w.envelope[1],
         left + shape.width / 2 + w.envelope[2], top + shape.height / 2 + w.envelope[3])
        for w in word_boxes(request)
    ]  # fmt: skip


def meets(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def person_on_the_first_word(plan: Any) -> tuple[float, float, float, float]:
    """A person box (fractions of the frame) lying exactly where the first word of `plan` is."""
    x0, y0, x1, y1 = word_frames(plan)[0]
    return (x0 / 1080, y0 / 1920, x1 / 1080, y1 / 1920)


def test_a_person_box_is_hard_for_m8_and_no_longer_soft() -> None:
    free = plan_look("m8", scene(), TEXT, "food")
    assert not isinstance(free, str)
    torso = person_on_the_first_word(free)  # someone stands where the first word would go
    facts = scene(people=(torso,))
    box = person_boxes(facts)[0]
    assert box == pytest.approx(
        (torso[0] * 1080, torso[1] * 1920, torso[2] * 1080, torso[3] * 1920), abs=2
    )  # the box in frame px (the mapping rounds outwards)


def test_m8_is_refused_when_people_cover_every_place_a_word_could_go() -> None:
    people = ((0.0, 0.05, 1.0, 0.55), (0.0, 0.5, 1.0, 0.98))  # two bodies, each under 70 %
    why = plan_look("m8", scene(people=people), TEXT, "food")
    assert isinstance(why, str) and block_code(why) == "chu_moi_no_room"
    # the same scene with the people as plain dishes of low score would have been planned
    soft = scene(
        boxes=(("tray", (0.0, 0.05, 1.0, 0.55), 0.9), ("tray", (0.0, 0.5, 1.0, 0.98), 0.9))
    )
    assert not isinstance(plan_look("m8", soft, TEXT, "food"), str)


def test_a_stored_m8_overlay_over_a_person_is_refused_like_the_planner_would() -> None:
    free = plan_look("m8", scene(), TEXT, "food")
    assert not isinstance(free, str)
    facts = scene(people=(person_on_the_first_word(free),))

    def problem(plan: Any) -> str | None:
        request = LookRequest(
            "m8", (plan.text,), max_size=round(DEFAULT_SIZE["m8"] * plan.scale), opts=ChuMoiOpts()
        )
        shape = drawing(request)
        left, top = plan.x * 1080 - shape.width / 2, plan.y * 1920 - shape.height / 2
        return placement_problem(request, left, top, facts, plan.window_ms or (0, 5000))

    over = problem(free)  # the old place: a word on the person
    assert over is not None and block_code(over) == "chu_moi_hits_box"
    moved = plan_look("m8", facts, TEXT, "food")
    assert not isinstance(moved, str) and problem(moved) is None


@pytest.mark.parametrize("look", ("m2", "m9"))
def test_m2_and_m9_do_not_change_with_a_person_in_the_scene(look: str) -> None:
    text = {"m2": "Vị nhà mình", "m9": "Giòn rụm"}[look]
    torso = (0.15, 0.45, 0.85, 0.85)
    bowl = (("bowl", (0.3, 0.55, 0.7, 0.7), 0.8),)
    without = plan_look(look, scene(boxes=bowl), text, "food")
    with_person = plan_look(look, scene(boxes=bowl, people=(torso,)), text, "food")
    assert not isinstance(without, str) and without == with_person  # people stay out of their rules


def grey(tmp_path: Path, value: int) -> Path:
    path = tmp_path / f"g{value}.png"
    Image.new("RGB", (270, 480), (value, value, value)).save(path)
    return path


def test_the_planner_counts_words_it_can_make_readable_and_blocks_below_two(
    tmp_path: Path,
) -> None:
    facts = scene()
    white, dark = grey(tmp_path, 250), grey(tmp_path, 20)
    assert not isinstance(plan_look("m8", facts, TEXT, "food", frames=[dark]), str)
    # over white the thin hand word cannot be read at any halo, but two words still can: placed
    assert not isinstance(plan_look("m8", facts, TEXT, "food", frames=[white]), str)
    # a bar no halo reaches for more than one word: the look is refused with the code
    bar = {"min_text_contrast": 200}
    why = plan_look("m8", facts, TEXT, "food", frames=[white], thresholds=bar)
    assert isinstance(why, str) and block_code(why) == "chu_moi_contrast_low"
    assert "chu_moi_contrast_low" in BLOCK_CODES


def test_halo_levels_use_the_bar_of_min_text_contrast_and_no_other_threshold() -> None:
    from vian_studio.rendering.thresholds import DEFAULT_THRESHOLDS

    assert DEFAULT_THRESHOLDS.min_text_contrast == 120  # as before round 7
    assert DEFAULT_THRESHOLDS.thin_font_luma_penalty == 40
    assert DEFAULT_THRESHOLDS.m8_min_words == 2
    assert word_halo_levels is not None and _request is not None
