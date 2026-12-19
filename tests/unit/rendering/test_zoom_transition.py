"""The `zoom` transition is never drawn with FFmpeg's `zoomin`.

`zoomin` zooms the outgoing picture without limit: its last frames are one pixel of the centre of
the picture stretched over the whole frame (a flat, pixelated brown over a plate of food, about
0.2 s, seen in the TONG demo at 19.9 s). The studio draws it with its own bounded zoom instead
(`cgi_transitions.zoom_blend`: perspective + a per-frame crossfade mask, over the same frames as
the xfade it replaces). Every place that would use `zoomin` (the `zoom` transition and the
fallback of the CGI `zoom_through` / `lens_warp`) goes through it. The pictures themselves are
tested with real FFmpeg in tests/integration/rendering/test_zoom_transition_render.py."""

from dataclasses import replace

import pytest
from tests.unit.rendering.test_custom_transitions import builder, left_after, with_kind
from tests.unit.rendering.test_filtergraph import build, draft_and_assets

from vian_studio.planning.schemas import Focus
from vian_studio.rendering import cgi_transitions
from vian_studio.rendering.cgi_transitions import CGI_TRANSITIONS
from vian_studio.rendering.filtergraph import (
    XFADE_TRANSITIONS,
    ZOOM_BLEND,
    FfmpegPlan,
    effective_overlaps,
)

OVERLAP_MS = 300
FRAMES = 9  # 300 ms at 30 fps


def zoom_chain(plan: FfmpegPlan) -> list[str]:
    return [chain for chain in plan.filter_graph.split(";") if "[zm" in chain]


def assert_drawn_by_the_studio_zoom(plan: FfmpegPlan) -> None:
    graph = plan.filter_graph
    assert "zoomin" not in graph  # FFmpeg's own is never emitted
    assert zoom_chain(plan)
    assert "perspective=" in graph and "maskedmerge" in graph
    assert f"acrossfade=d={OVERLAP_MS / 1000:.3f}" in graph  # the sound still crossfades


def test_the_zoom_transition_is_drawn_by_the_studio_chain_over_the_overlap_frames() -> None:
    draft, assets = draft_and_assets()
    plan = build(builder(), with_kind(draft, "zoom", 2), assets)
    assert_drawn_by_the_studio_zoom(plan)
    graph = plan.filter_graph
    assert "xfade" not in graph
    assert graph.count("[zm3_fx]") >= 1 and f"trim=end_frame={FRAMES},setpts" in graph
    assert plan.expected_duration_ms == 28_000
    assert plan.warnings == ()


def test_zoom_blend_is_not_a_cgi_kind() -> None:
    assert "zoom" not in CGI_TRANSITIONS
    assert (ZOOM_BLEND.lead_ms, ZOOM_BLEND.settle_ms) == (0, 0)


@pytest.mark.parametrize("kind", ["zoom_through", "lens_warp"])
def test_the_cgi_fallback_to_zoomin_is_the_studio_zoom(kind: str) -> None:
    """A clip with 300 ms of footage left is under the kinds' 420 ms minimum: the boundary is
    drawn as the kind's fallback (`zoomin`) over the ordinary 300 ms, with a warning."""
    assert CGI_TRANSITIONS[kind].fallback_xfade == "zoomin"
    draft, assets = draft_and_assets()
    changed = with_kind(draft, kind, 2)
    plan = build(builder(), changed, left_after(changed, assets, 2, OVERLAP_MS))
    (warning,) = plan.warnings
    assert warning.startswith("transition_simplified: clip 2 ") and kind in warning
    assert "zoomin" in warning  # says what it was drawn as
    assert_drawn_by_the_studio_zoom(plan)
    assert "xfade" not in plan.filter_graph
    assert plan.expected_duration_ms == 28_000
    clip_lengths = [plan.argv[i + 1] for i, part in enumerate(plan.argv) if part == "-t"][:-1]
    assert clip_lengths[2] == "5.300"  # its 5 s + the overlap, as the xfade read it


@pytest.mark.parametrize("kind", ["zoom", "zoom_strong"])
def test_a_zoom_overlap_under_one_frame_is_a_hard_cut(kind: str) -> None:
    """A 10 ms overlap is 0 frames at 30 fps: nothing to draw. It used to become `xfade=fade` with
    a duration of 0 ticks, which makes real FFmpeg lose the incoming clip (see the render test).
    It is a hard cut decided in `transition_joins`, before the clip lengths and the sound are
    worked out from it: no xfade, no crossfade, no extra footage read."""
    draft, assets = draft_and_assets()
    changed = with_kind(draft, kind, 2)
    plan = build(builder(render_dissolve_ms=10), changed, assets)
    graph = plan.filter_graph
    assert "zoomin" not in graph and not zoom_chain(plan)
    assert "xfade=transition=fade:duration=0.010" not in graph
    assert graph.count("xfade") == 0 and "acrossfade=d=0.010" not in graph
    clips = changed.timeline.tracks.video
    assert effective_overlaps(clips, 10, assets.clips, 30)[2] == 0
    lengths = [plan.argv[i + 1] for i, part in enumerate(plan.argv) if part == "-t"][:-1]
    assert lengths[2] == "5.000"  # its own 5 s, not 5.010
    assert plan.expected_duration_ms == 28_000


def test_a_hard_cut_from_a_tiny_overlap_is_the_same_as_a_cut() -> None:
    draft, assets = draft_and_assets()
    tiny = build(builder(render_dissolve_ms=10), with_kind(draft, "zoom", 2), assets)
    cut = build(builder(render_dissolve_ms=10), with_kind(draft, "cut", 2), assets)
    assert tiny.filter_graph == cut.filter_graph


# ------------------------------------------------------------------ strength and aim
def zoom_graph(plan: FfmpegPlan) -> str:
    return ";".join(zoom_chain(plan))


def test_zoom_is_the_gentle_zoom() -> None:
    """A job saved with only `zoom` (before `zoom_strong` existed) is drawn as the gentle one."""
    draft, assets = draft_and_assets()
    plan = build(builder(), with_kind(draft, "zoom", 2), assets)
    assert "1+0.5*" in zoom_graph(plan) and "1+0.25*" in zoom_graph(plan)
    assert "1+1.5*" not in zoom_graph(plan) and "1+0.4*" not in zoom_graph(plan)
    assert_drawn_by_the_studio_zoom(plan)


def test_zoom_strong_is_the_strong_zoom_with_other_numbers_in_the_graph() -> None:
    draft, assets = draft_and_assets()
    gentle = build(builder(), with_kind(draft, "zoom", 2), assets)
    strong = build(builder(), with_kind(draft, "zoom_strong", 2), assets)
    assert "1+1.5*" in zoom_graph(strong) and "1+0.4*" in zoom_graph(strong)
    assert "1+0.5*" not in zoom_graph(strong) and "1+0.25*" not in zoom_graph(strong)
    assert zoom_graph(strong) != zoom_graph(gentle)
    assert strong.expected_duration_ms == gentle.expected_duration_ms == 28_000
    assert f"acrossfade=d={OVERLAP_MS / 1000:.3f}" in strong.filter_graph
    assert "zoomin" not in strong.filter_graph and "xfade" not in strong.filter_graph
    assert_drawn_by_the_studio_zoom(strong)


def test_there_is_no_global_strength_choice_any_more() -> None:
    """The user (19/12) keeps both: the scene's own transition code picks, not a constant."""
    assert not hasattr(cgi_transitions, "ZOOM_STRENGTH")
    assert "zoom_strong" in XFADE_TRANSITIONS and "zoom_strong" not in CGI_TRANSITIONS
    assert set(cgi_transitions.ZOOM_LEVELS) == {"nhe", "manh"}


@pytest.mark.parametrize(
    ("level", "out", "into", "mix_from", "mix_to"),
    [("nhe", 0.5, 0.25, 0.2, 0.8), ("manh", 1.5, 0.4, 0.45, 0.95)],
)
def test_each_level_has_its_own_four_numbers(
    level: str, out: float, into: float, mix_from: float, mix_to: float
) -> None:
    """Pinned one by one, written out here (the render tests do not read the table back): how far
    the outgoing picture grows, how far the incoming one starts zoomed, and the progress window of
    the crossfade. Changing the strong level's window to the gentle one's must fail here."""
    from tests.helpers.zoom_reference import REFERENCE_LEVELS

    got = cgi_transitions.ZOOM_LEVELS[level]
    assert (got.out, got.into, got.mix_from, got.mix_to) == (out, into, mix_from, mix_to)
    assert tuple(REFERENCE_LEVELS[level]) == (out, into, mix_from, mix_to)


def test_the_two_levels_do_not_share_a_crossfade_window() -> None:
    gentle, strong = cgi_transitions.ZOOM_LEVELS["nhe"], cgi_transitions.ZOOM_LEVELS["manh"]
    assert (gentle.mix_from, gentle.mix_to) != (strong.mix_from, strong.mix_to)
    assert strong.mix_from > gentle.mix_from and strong.mix_to > gentle.mix_to


def test_zoom_strong_aims_like_zoom() -> None:
    draft, assets = draft_and_assets()
    changed = with_kind(draft, "zoom_strong", 2)
    clips = changed.timeline.tracks.video
    aimed = replace(
        assets, dish_focus={clips[2].scene_id: (0.7, 0.4), clips[3].scene_id: (0.2, 0.6)}
    )
    graph = zoom_graph(build(builder(render_region_focus=True), changed, aimed))
    assert "756.00" in graph and "1152.00" in graph and "1+1.5*" in graph


def test_without_a_dish_point_the_zoom_is_centred() -> None:
    draft, assets = draft_and_assets()
    graph = zoom_graph(build(builder(), with_kind(draft, "zoom", 2), assets))
    assert "540.0+0+(" in graph  # the window's centre is the frame's: no shift
    assert "756.00" not in graph


def test_the_zoom_aims_at_the_dish_of_both_scenes_when_region_focus_is_on() -> None:
    draft, assets = draft_and_assets()
    changed = with_kind(draft, "zoom", 2)
    clips = changed.timeline.tracks.video
    dishes = {clips[2].scene_id: (0.7, 0.4), clips[3].scene_id: (0.2, 0.6)}
    aimed = replace(assets, dish_focus=dishes)
    on = build(builder(render_region_focus=True), changed, aimed)
    graph = zoom_graph(on)
    assert "756.00" in graph and "216.00" in graph  # 0.7 and 0.2 of 1080
    assert "768.00" in graph and "1152.00" in graph  # 0.4 and 0.6 of 1920
    off = build(builder(render_region_focus=False), changed, aimed)
    assert "756.00" not in zoom_graph(off)  # the switch is the settings'


def test_the_clips_own_focus_comes_before_the_scenes_dish() -> None:
    draft, assets = draft_and_assets()
    changed = with_kind(draft, "zoom", 2)
    clips = changed.timeline.tracks.video
    clips[2] = clips[2].model_copy(update={"focus": Focus(x=0.25, y=0.75)})
    aimed = replace(assets, dish_focus={clips[2].scene_id: (0.7, 0.4)})
    graph = zoom_graph(build(builder(render_region_focus=True), changed, aimed))
    assert "270.00" in graph and "1440.00" in graph  # the clip's focus
    assert "756.00" not in graph  # not the dish
