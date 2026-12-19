"""Late faults of the long dissolve (review of 8e4c2fe), in the render: an older draft whose
text was timed for the short dissolve does not show it inside the long one; the footage a dissolve
reads past its clip counts for the warnings about a source's dark edge."""

import re
from pathlib import Path
from typing import Any

from tests.unit.rendering.test_long_dissolve import (
    BOUNDS,
    FONT,
    FPS,
    LONG,
    SOURCE,
    build,
    draft_with,
)

from vian_studio.config import Settings
from vian_studio.planning.schemas import TextOverlay, TimelineDraft
from vian_studio.rendering.filtergraph import ClipAsset, FilterGraphBuilder, RenderAssets
from vian_studio.rendering.subtitles import ApproxMeasure, TextLayouter


def with_texts(draft: TimelineDraft, texts: list[TextOverlay]) -> TimelineDraft:
    changed = draft.model_copy(deep=True)
    changed.timeline.tracks.text[:] = texts
    return changed


def start_of(draft: TimelineDraft, index: int) -> int:
    return sum(c.duration_ms for c in draft.timeline.tracks.video[:index])


def window(start: int, end: int) -> str:
    return f"between(t,{start / 1000:.3f},{end / 1000:.3f})"


def plan_with(text: TextOverlay, long: int = LONG) -> tuple[Any, int]:
    base = draft_with({2: "dissolve"})
    at = start_of(base, 3)  # the dissolve out of clip 2 into clip 3 starts here
    moved = text.model_copy(update={"start_ms": at + 400, "end_ms": at + 3400})
    return build(long, with_texts(base, [moved])), at


# ------------------------------------------------------------------ 1: an older draft
def test_a_text_timed_for_the_short_dissolve_waits_for_the_long_one() -> None:
    mark = TextOverlay(text="Gắp chả ăn liền", start_ms=0, end_ms=1000, style="body")
    plan, at = plan_with(mark)
    # the dissolve runs at..at+1000: the text comes up 100 ms after it, its end stays
    assert window(at + 1100, at + 3400) in plan.filter_graph
    assert window(at + 400, at + 3400) not in plan.filter_graph
    # at the short dissolve the text was already after it: nothing moves
    plan, at = plan_with(mark, long=300)
    assert window(at + 400, at + 3400) in plan.filter_graph


def test_a_text_of_a_person_is_not_moved_and_the_render_says_so() -> None:
    mark = TextOverlay(text="Gắp chả ăn liền", start_ms=0, end_ms=1000, style="body", origin="user")
    plan, at = plan_with(mark)
    assert window(at + 400, at + 3400) in plan.filter_graph
    assert any(w.startswith("text_in_transition: text 0") for w in plan.warnings)


FIVE = "Thêm chanh thêm đồ chấm"  # 5 words: 1500 ms to read


def short_after_change(*, others: list[TextOverlay] = [], shorten_to: int | None = None) -> Any:  # noqa: B006
    base = draft_with({2: "dissolve"})
    if shorten_to is not None:  # clip 3 is a short scene
        clip = base.timeline.tracks.video[3]
        base.timeline.tracks.video[3] = clip.model_copy(
            update={"source_out_ms": clip.source_in_ms + shorten_to}
        )
    at = start_of(base, 3)
    text = TextOverlay(text=FIVE, start_ms=at + 400, end_ms=at + 1400, style="body")
    return build(LONG, with_texts(base, [text, *others])), at


def test_a_text_left_too_short_after_the_change_is_drawn_longer_inside_its_scene() -> None:
    # from the end of the dissolve (+100) it has 300 ms of the 1500 it needs: its end is pulled out
    plan, at = short_after_change()
    assert window(at + 1100, at + 2600) in plan.filter_graph
    assert not any("after_dissolve" in w or "kept_in_transition" in w for w in plan.warnings)


def test_the_longer_end_stops_before_the_next_text() -> None:
    at = start_of(draft_with({2: "dissolve"}), 3)
    nxt = TextOverlay(text="Rắc hành", start_ms=at + 2000, end_ms=at + 3000, style="body")
    plan, _ = short_after_change(others=[nxt])
    assert window(at + 1100, at + 1900) in plan.filter_graph  # 100 ms before the next text
    [warning] = [w for w in plan.warnings if w.startswith("text_too_short_after_dissolve")]
    assert "text 0" in warning and "1500" in warning


def test_the_longer_end_never_runs_over_the_join_after_its_scene() -> None:
    # a scene of 1800 ms: its dissolve is a third of it (600), the next join starts at +1800
    plan, at = short_after_change(shorten_to=1800)
    assert window(at + 700, at + 1800) in plan.filter_graph
    assert any(w.startswith("text_too_short_after_dissolve: text 0") for w in plan.warnings)


def test_a_text_is_never_put_back_into_the_dissolve_even_with_no_room_before_the_next_text() -> (
    None
):
    at = start_of(draft_with({2: "dissolve"}), 3)
    nxt = TextOverlay(text="Rắc hành", start_ms=at + 1000, end_ms=at + 2000, style="body")
    plan, _ = short_after_change(others=[nxt])  # the next text starts before this one may
    assert window(at + 400, at + 1400) not in plan.filter_graph
    assert window(at + 1100, at + 2600) in plan.filter_graph  # reads in full, inside its scene
    assert not any(w.startswith("text_kept_in_transition") for w in plan.warnings)
    # no room in time: the two are shown together and nothing here parts them: said so
    [warning] = [w for w in plan.warnings if w.startswith("text_collision_after_dissolve")]
    assert "text 0" in warning and "text 1" in warning


def test_a_hook_that_starts_at_zero_is_not_moved() -> None:
    base = draft_with({0: "dissolve", 2: "dissolve"})
    hook = TextOverlay(text="Mực rang cháy cạnh", start_ms=0, end_ms=2000, style="hook_primary")
    plan = build(LONG, with_texts(base, [hook]))
    assert window(0, 2000) in plan.filter_graph
    assert not any(w.startswith("text_") and "transition" in w for w in plan.warnings)


def test_two_dissolves_in_a_row_each_move_their_own_text_and_keep_clear_of_the_second() -> None:
    base = draft_with({2: "dissolve", 3: "dissolve"})
    first = start_of(base, 3)  # the dissolve into clip 3
    second = start_of(base, 4)  # the one into clip 4: the end of clip 3's scene
    a = TextOverlay(text="Gắp chả ăn liền", start_ms=first + 200, end_ms=second - 100, style="body")
    b = TextOverlay(
        text="Thêm chanh thêm đồ chấm", start_ms=second + 200, end_ms=second + 2500, style="body"
    )
    plan = build(LONG, with_texts(base, [a, b]))
    assert window(first + 1100, second - 100) in plan.filter_graph
    assert window(second + 1100, second + 2600) in plan.filter_graph  # its end made up to 1500 ms
    assert not any(w.startswith("text_kept_in_transition") for w in plan.warnings)


def test_a_text_at_the_cut_into_a_dissolve_waits_even_when_the_scene_speaks_from_its_start() -> (
    None
):
    # the render knows nothing of what a clip says: the text waits for the dissolve all the same
    # (a text far from its words is a matter for the script: noted in the design notes)
    base = draft_with({2: "dissolve"})
    at = start_of(base, 3)
    text = TextOverlay(text="Gắp chả ăn liền", start_ms=at, end_ms=at + 3000, style="body")
    plan = build(LONG, with_texts(base, [text]))
    assert window(at + 1100, at + 3000) in plan.filter_graph


def test_a_text_before_the_change_is_untouched() -> None:
    base = draft_with({2: "dissolve"})
    at = start_of(base, 3)
    early = TextOverlay(text="Gắp chả", start_ms=at - 2000, end_ms=at - 200, style="body")
    plan = build(LONG, with_texts(base, [early]))
    assert window(at - 2000, at - 200) in plan.filter_graph
    assert not any(w.startswith("text_") and "transition" in w for w in plan.warnings)


# ------------------------------------------------------------ the moved text meets the next one
def build_looks(draft: TimelineDraft) -> Any:
    """The same render with the text looks on: texts shown together are parted on the screen."""
    settings = Settings(
        _env_file=None, render_fps=FPS, render_long_dissolve_ms=LONG, render_text_looks=True
    )
    builder = FilterGraphBuilder(settings, TextLayouter(ApproxMeasure()))
    render = RenderAssets(
        clips={s: ClipAsset(SOURCE, True, 16_000) for s in BOUNDS},
        voiceover=None,
        music=None,
        font=FONT,
    )
    return builder.build(draft, render, ffmpeg="ffmpeg", output=Path("out.mp4"))


def meeting(at: int, *, mine: str | None = None) -> list[TextOverlay]:
    """The review's case: a text of the AI timed inside the dissolve (needs 1500 ms; it did not
    meet the other before it waited) and a text of a person that starts right after the dissolve."""
    ai = TextOverlay(text=FIVE, start_ms=at + 400, end_ms=at + 900, style="body", origin=mine)
    person = TextOverlay(
        text="Rắc hành", start_ms=at + 1100, end_ms=at + 2200, style="body", origin="user"
    )
    return [ai, person]


def drawtexts(plan: Any) -> list[str]:
    return [part for part in plan.filter_graph.split("drawtext=")[1:]]


def test_a_moved_text_that_meets_a_text_of_a_person_says_so_when_nothing_parts_them() -> None:
    base = draft_with({2: "dissolve"})
    at = start_of(base, 3)
    plan = build(LONG, with_texts(base, meeting(at)))
    assert window(at + 1100, at + 2200) in plan.filter_graph  # the person's text is as written
    assert window(at + 1100, at + 2600) in plan.filter_graph  # the other waited and reads in full
    [warning] = [w for w in plan.warnings if w.startswith("text_collision_after_dissolve")]
    assert "text 0" in warning and "text 1" in warning


def test_with_the_looks_on_the_moved_text_is_parted_from_the_text_of_a_person() -> None:
    base = draft_with({2: "dissolve"})
    at = start_of(base, 3)
    plan = build_looks(with_texts(base, meeting(at)))
    assert window(at + 1100, at + 2200) in plan.filter_graph
    assert window(at + 1100, at + 2600) in plan.filter_graph
    assert not any(
        w.startswith(("text_collision_after_dissolve", "text_overlap")) for w in plan.warnings
    )
    ys = [re.search(r"y=([^:]*):", part) for part in drawtexts(plan)]
    first, second = (m.group(1) for m in ys[:2] if m is not None)
    assert first != second  # not drawn on top of each other


def test_the_tail_of_a_moved_text_is_cut_at_the_next_text_when_there_is_room() -> None:
    base = draft_with({2: "dissolve"})
    at = start_of(base, 3)
    long_one = TextOverlay(text="Gắp chả", start_ms=at + 400, end_ms=at + 4000, style="body")
    nxt = TextOverlay(
        text="Rắc hành", start_ms=at + 2500, end_ms=at + 3500, style="body", origin="user"
    )
    plan = build(LONG, with_texts(base, [long_one, nxt]))
    assert window(at + 1100, at + 2400) in plan.filter_graph  # 100 ms before the next text
    assert window(at + 1100, at + 4000) not in plan.filter_graph
    assert not any(w.startswith("text_collision_after_dissolve") for w in plan.warnings)
