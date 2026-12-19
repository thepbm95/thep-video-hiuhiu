"""Late faults of the long dissolve (review of 8e4c2fe): the text timing counts the footage a
scene really has, and a text moved out of a scene change is never put back into it."""

from typing import Any

from tests.unit.planning.test_text_timing import FOUR_WORDS, clip, text, times

from vian_studio.planning.formats import FORMATS
from vian_studio.planning.text_timing import (
    TEXT_AFTER_MARGIN_MS,
    retime_texts,
    scene_joins,
)

DISSOLVE = 300
LONG = 1000
FOUR = [clip(f"s{i}", 3000, "dissolve") for i in range(3)] + [clip("s3", 3000)]


def run(texts: list[Any], **kwargs: Any) -> tuple[list[Any], list[str]]:
    return retime_texts(
        FOUR, texts, FORMATS["story"], dissolve_ms=DISSOLVE, long_dissolve_ms=LONG, **kwargs
    )


# ------------------------------------------------------------------ 2: the footage that is known
def test_a_join_without_footage_news_is_the_planned_one() -> None:
    joins = scene_joins(FOUR, DISSOLVE, 30, LONG)
    assert [(j.at, j.hi, j.overlap) for j in joins[:1]] == [(3000, 4000, 1000)]


def test_a_scene_with_little_footage_left_makes_a_short_join() -> None:
    # s0 has 200 ms after its source_out: the render draws the dissolve 200 ms, not 1000
    joins = scene_joins(FOUR, DISSOLVE, 30, LONG, footage={"s0": 3200})
    assert [(j.at, j.hi, j.overlap) for j in joins[:1]] == [(3000, 3200, 200)]


def test_no_footage_after_the_clip_is_a_cut_with_no_change_to_wait_for() -> None:
    joins = scene_joins(FOUR, DISSOLVE, 30, LONG, footage={"s0": 3050})
    assert [(j.at, j.hi, j.overlap) for j in joins[:1]] == [(3000, 3000, 0)]


def test_a_text_waits_only_for_the_change_that_is_drawn() -> None:
    texts = [text(FOUR_WORDS, 3000, 6000)]
    planned, _ = run(texts)
    assert times(planned) == [(4000 + TEXT_AFTER_MARGIN_MS, 6000)]
    short, fixes = run(texts, footage={"s0": 3200})
    assert times(short) == [(3200 + TEXT_AFTER_MARGIN_MS, 6000)]
    assert fixes == ["text_after_transition:overlay_0"]
    cut, fixes = run(texts, footage={"s0": 3050})  # drawn as a hard cut: nothing to wait for
    assert times(cut) == [(3000, 6000)] and fixes == []


# ------------------------------------------------------------------ 3: separating two texts
def test_a_text_moved_to_clear_another_does_not_land_inside_the_change() -> None:
    # the dissolve into clip 1 runs 3000-4000; the first text (a person's) ends at 2950, the second
    # starts at 2990 and cannot stay: after the first it would start at 3050, inside the change
    texts = [
        text(FOUR_WORDS, 1000, 2950, origin="user"),
        text(FOUR_WORDS, 2990, 6000),
    ]
    moved, fixes = run(texts)
    assert times(moved) == [(1000, 2950), (4000 + TEXT_AFTER_MARGIN_MS, 6000)]
    assert "text_overlap_moved:overlay_1" in fixes
