"""Real FFmpeg draws the four chu-moi looks (B1): each is accepted by ffmpeg, keeps the planned five
seconds, shows its picture where the box says by the time it has come in, and goes away softly (the
picture is gone from the frame after the overlay)."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from tests.helpers.planning import make_bounds
from tests.helpers.timelines import make_draft
from tests.integration.rendering.test_text_look_ffmpeg import difference, settings_for
from tests.integration.rendering.test_transitions_render import FRAME_MS, gray_frame, render

from vian_studio.media.ffmpeg import resolve_tools
from vian_studio.media.probe import MediaProbe
from vian_studio.planning.schemas import Placement, TimelineDraft
from vian_studio.rendering.chu_moi_opts import CHU_MOI_LOOKS
from vian_studio.rendering.chu_moi_place import SceneFacts, TextScene
from vian_studio.rendering.filtergraph import ClipAsset, RenderAssets
from vian_studio.rendering.subtitles import find_font

BOUNDS = make_bounds(12, start_ms=1_000, length_ms=6_000)
LIFE_MS = 5_000
TEXTS = {
    "m1": "Bò nướng lá lốt",
    "m2": "Chả Tôm Cốm nóng hổi",
    "m6": "ĐẬM ĐÀ vị nhà",
    "m7": "NGON TRÒN VỊ",
    "m8": "giòn rụm, xèo, nóng hổi",
    "m9": "Giòn rụm!",
    "m12": "Bò nướng lá lốt",
}


def five_seconds(text: dict[str, Any]) -> TimelineDraft:
    """The first clip only, cut to 5 s, with one text over it (the hook's fields changed)."""
    draft = make_draft(BOUNDS).model_copy(deep=True)
    first = draft.timeline.tracks.video[0]
    clip = first.model_copy(update={"source_out_ms": first.source_in_ms + LIFE_MS})
    hook = draft.timeline.tracks.text[0]
    draft.timeline.tracks.video[:] = [clip]
    draft.timeline.tracks.text[:] = [hook.model_copy(update=text)] if text else []
    return draft


# what the service hands the builder for the one text overlay (B1b round 6): a scene the detector
# looked at, with one round bowl low in the frame (role "round"), and a camera that holds still
STILL = {"fps": 10, "camera": [0.01] * 400, "segments": [[0, 40000, "still"]]}
BOWL = {"label": "bowl", "box": [0.3, 0.72, 0.7, 0.72 + 0.4 * 1080 / 1920], "score": 0.8,
        "role": "round"}  # fmt: skip


def text_scene(window: tuple[int, int] = (0, LIFE_MS), boxes: bool = True) -> TextScene:
    regions = {"version": "test", "keyframe": "k.webp", "boxes": [BOWL] if boxes else []}
    return TextScene(SceneFacts(regions, 6_000, cut_profile=STILL), window)


def assets_for(
    settings: Any, media: list[Path], window: tuple[int, int] = (0, LIFE_MS), boxes: bool = True
) -> RenderAssets:
    return RenderAssets(
        clips={s: ClipAsset(media[0], True) for s in BOUNDS},
        font=find_font(settings),
        text_scenes={0: text_scene(window, boxes)},
    )


@pytest.mark.parametrize("look", CHU_MOI_LOOKS)
def test_a_chu_moi_look_renders_five_seconds_and_shows_its_picture(
    look: str, tmp_path: Path, media_sources: list[Path]
) -> None:
    settings = settings_for(tmp_path, True)
    update: dict[str, Any] = {
        "look": look, "text": TEXTS[look], "start_ms": 0, "end_ms": LIFE_MS,
        "placement": Placement(x=0.5, y=0.33),
    }  # fmt: skip
    output = tmp_path / f"look_{look}.mp4"
    # m8's words are spread over the whole zone: a scene it looked at with nothing in it
    assets = assets_for(settings, media_sources, boxes=look != "m8")
    if look == "m12":  # the cloud needs the picture of another dish
        picture = tmp_path / "dish.png"
        Image.new("RGB", (400, 300), (205, 150, 90)).save(picture)
        assets = replace(assets, text_insets={0: picture})
    plan = render(settings, five_seconds(update), assets, tmp_path / "w", output)
    assert not [w for w in plan.warnings if w.startswith(("text_look_skipped", "text_animation"))]
    assert plan.expected_duration_ms == LIFE_MS
    assert "[vlk0]" in plan.filter_graph
    assert (
        abs(MediaProbe(resolve_tools(settings)).probe(output).duration_ms - LIFE_MS) <= FRAME_MS + 1
    )

    bare = tmp_path / "bare.mp4"
    render(
        settings_for(tmp_path, False),
        five_seconds({}),
        assets_for(settings, media_sources),
        tmp_path / "w2",
        bare,
    )
    box = plan.layouts[0]
    top, bottom = box.top / 1920, (box.top + box.height) / 1920
    held = (gray_frame(output, 3_000), gray_frame(bare, 3_000))  # in, and before the soft exit
    elsewhere = difference(*held, 0.93, 1.0)
    # m8's box is the whole zone, its words are small: the margin over the bare corner is smaller
    assert difference(*held, top, bottom) > elsewhere + (0.2 if look == "m8" else 1.5)
    gone = (gray_frame(output, 4_900), gray_frame(bare, 4_900))  # the exit is over by the end
    if look != "m8":  # m8's last word leaves at 4.95 s, on its own clock
        assert difference(*gone, top, bottom) < difference(*held, top, bottom)


def test_a_look_over_a_short_overlay_still_ends_before_the_overlay_does(
    tmp_path: Path, media_sources: list[Path]
) -> None:
    """The entrance shrinks to leave the hold and the exit: nothing is still moving at the end."""
    settings = settings_for(tmp_path, True)
    update: dict[str, Any] = {"look": "m1", "text": TEXTS["m1"], "start_ms": 500, "end_ms": 2_800}
    plan = render(
        settings, five_seconds(update), assets_for(settings, media_sources, (500, 2_800)),
        tmp_path / "w", tmp_path / "short.mp4",
    )  # fmt: skip
    assert not [w for w in plan.warnings if "skipped" in w]


def with_frames(assets: RenderAssets, frames: dict[int, tuple[Path, ...]]) -> RenderAssets:
    return replace(assets, text_frames=frames)


def keyframe(path: Path, value: int) -> Path:
    Image.new("RGB", (270, 480), (value, value, value)).save(path)
    return path


def look_files(plan: Any) -> set[str]:
    return {s.name for s in plan.staged if s.name.startswith("look_")}


def test_a_bright_keyframe_gives_the_scrim_or_dark_ink_and_a_dark_one_gives_neither(
    tmp_path: Path, media_sources: list[Path]
) -> None:
    settings = settings_for(tmp_path, True)
    white, black = keyframe(tmp_path / "w.png", 240), keyframe(tmp_path / "b.png", 20)
    mid = keyframe(tmp_path / "m.png", 150)
    plans: dict[tuple[str, str], Any] = {}
    for look in ("m1", "m7"):
        update: dict[str, Any] = {
            "look": look, "text": TEXTS[look], "start_ms": 0, "end_ms": LIFE_MS,
            "placement": Placement(x=0.5, y=0.33),
        }  # fmt: skip
        for name, frame in (("white", white), ("black", black), ("mid", mid)):
            assets = with_frames(assets_for(settings, media_sources), {0: (frame,)})
            plans[(look, name)] = render(
                settings, five_seconds(update), assets, tmp_path / f"w_{look}_{name}",
                tmp_path / f"{look}_{name}.mp4",
            )  # fmt: skip
    for key, plan in plans.items():
        assert not [w for w in plan.warnings if "scrim_luma_unknown" in w], key
    # dark picture: the look as drawn without any measure (pieces only, no scrim piece)
    bare = render(
        settings, five_seconds({"look": "m7", "text": TEXTS["m7"], "start_ms": 0, "end_ms": LIFE_MS,
                                "placement": Placement(x=0.5, y=0.33)}),
        assets_for(settings, media_sources), tmp_path / "w_bare", tmp_path / "bare_m7.mp4",
    )  # fmt: skip
    assert look_files(plans[("m7", "black")]) == look_files(bare)
    assert len(look_files(plans[("m7", "white")])) == len(look_files(bare)) + 1  # + the scrim
    assert len(look_files(plans[("m7", "mid")])) == len(look_files(bare)) + 1  # soft scrim
    assert look_files(plans[("m7", "white")]) != look_files(plans[("m7", "mid")])  # strong vs soft
    # m1 over white: dark ink (no scrim piece, other pictures); over mid: the soft scrim
    assert look_files(plans[("m1", "white")]).isdisjoint(look_files(plans[("m1", "black")]))
    assert len(look_files(plans[("m1", "white")])) == len(look_files(plans[("m1", "black")]))
    assert len(look_files(plans[("m1", "mid")])) == len(look_files(plans[("m1", "black")])) + 1


def test_a_keyframe_that_cannot_be_read_or_is_missing_draws_no_scrim_and_says_so(
    tmp_path: Path, media_sources: list[Path]
) -> None:
    settings = settings_for(tmp_path, True)
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not a picture")
    update: dict[str, Any] = {
        "look": "m7", "text": TEXTS["m7"], "start_ms": 0, "end_ms": LIFE_MS,
        "placement": Placement(x=0.5, y=0.33),
    }  # fmt: skip
    base = assets_for(settings, media_sources)
    bare = render(settings, five_seconds(update), base, tmp_path / "w0", tmp_path / "bare.mp4")
    for name, frames in (("unreadable", {0: (bad,)}), ("none", {})):
        plan = render(
            settings, five_seconds(update), with_frames(base, frames), tmp_path / f"w_{name}",
            tmp_path / f"{name}.mp4",
        )  # fmt: skip
        assert any(w.startswith("scrim_luma_unknown: overlay 0") for w in plan.warnings), name
        assert look_files(plan) == look_files(bare)
    assert not [w for w in bare.warnings if w.startswith("text_look_skipped")]


# ---- round 6: the same scene check on every way in (decision 116) ---------------------------
def _service_scenes(
    settings: Any, draft: TimelineDraft, regions: Any, ocr: Any = None
) -> dict[int, TextScene]:
    """What `RenderService._text_scenes` hands the builder for this draft, with the real `Scene`
    model for the first clip's scene (the other scenes of the draft are not under a text)."""
    import types

    from vian_studio.models import Scene
    from vian_studio.rendering.service import RenderService

    first = draft.timeline.tracks.video[0]
    scene = Scene(
        source_video_id="v", start_ms=BOUNDS[first.scene_id].start_ms,
        end_ms=BOUNDS[first.scene_id].end_ms, keyframes=["scenes/a/keyframe_01.webp"], ocr=ocr,
        regions=regions, cut_profile=STILL,
    )  # type: ignore[call-arg]  # fmt: skip
    rows = {first.scene_id: types.SimpleNamespace(scene=scene)}
    fake = types.SimpleNamespace(settings=settings)
    return RenderService._text_scenes(fake, draft.timeline, rows)  # type: ignore[arg-type]


def _update(look: str) -> dict[str, Any]:
    return {
        "look": look, "text": TEXTS[look], "start_ms": 0, "end_ms": LIFE_MS,
        "placement": Placement(x=0.5, y=0.33),
    }  # fmt: skip


def _drawn(plan: Any, code: str | None) -> bool:
    """True when the overlay was drawn as its look; False with the stable `code` in the warning."""
    skipped = [w for w in plan.warnings if w.startswith("text_look_skipped")]
    if code is None:
        return not skipped and "[vlk0]" in plan.filter_graph
    return bool(skipped) and code in skipped[0] and "[vlk0]" not in plan.filter_graph


@pytest.mark.parametrize("look", CHU_MOI_LOOKS)
def test_the_service_state_reaches_the_builder_for_every_chu_moi_look(
    look: str, tmp_path: Path, media_sources: list[Path]
) -> None:
    from vian_studio.config import Settings  # noqa: F401  (the service reads its own settings)

    settings = settings_for(tmp_path, True)
    draft = five_seconds(_update(look))
    base = assets_for(settings, media_sources)
    base = replace(base, round_labels=("bowl",))
    if look == "m12":
        picture = tmp_path / "dish.png"
        Image.new("RGB", (400, 300), (205, 150, 90)).save(picture)
        base = replace(base, text_insets={0: picture})
    bowl = {"label": "bowl", "box": BOWL["box"], "score": 0.8}
    ok = {"version": "t", "keyframe": "scenes/a/keyframe_01.webp",
          "boxes": [bowl] if look != "m8" else []}  # fmt: skip
    if look == "m8":  # m8 needs the track pass to have looked at every moment of the scene
        ok["people_track"] = [{
            "keyframe": "scenes/a/keyframe_01.webp", "at_ms": 0, "faces": [], "people": [],
            "things": [{"label": "bowl", "box": [0.0, 0.93, 0.12, 0.99], "score": 0.6}],
        }]  # a dish in the track: food m8 needs one (round 10)  # fmt: skip
        ok["track_cuts_ms"] = []
        ok["track_version"] = 2  # regions.TRACK_VERSION: hands and gloves were asked as well
    cases: list[tuple[str, Any, str | None]] = [
        ("probed", ok, None),  # looked at: drawn
        ("null", None, "chu_moi_regions_unknown"),  # never looked at
        ("broken", {"keyframe": "k", "boxes": "no"}, "chu_moi_regions_unknown"),
    ]
    for name, regions, expect in cases:
        scenes = _service_scenes(settings, draft, regions)
        assert set(scenes) == {0}, name
        plan = render(
            settings, draft, replace(base, text_scenes=scenes), tmp_path / f"w_{name}",
            tmp_path / f"{name}.mp4",
        )  # fmt: skip
        assert _drawn(plan, expect), (look, name, plan.warnings)
    # the state is not handed over at all: refused the same way, no shortcut to look_text
    none = render(
        settings, draft, replace(base, text_scenes={}), tmp_path / "w_none", tmp_path / "none.mp4"
    )
    assert _drawn(none, "chu_moi_regions_unknown"), look
    # text burned into the clip whose keyframe cannot be read: its place is unknown
    ocr = [{"text": "x", "box": [[1, 1], [9, 1], [9, 9], [1, 9]],
            "keyframe": "scenes/a/keyframe_01.webp"}]  # fmt: skip
    scenes = _service_scenes(settings, draft, ok, ocr)
    gone = render(
        settings, draft, replace(base, text_scenes=scenes), tmp_path / "w_ocr", tmp_path / "o.mp4"
    )
    assert _drawn(gone, "chu_moi_source_text_unknown"), (look, gone.warnings)


def test_an_overlay_saved_over_a_dish_is_refused_by_the_builder(
    tmp_path: Path, media_sources: list[Path]
) -> None:
    """A stored overlay (the placement a person or the API set) goes through the same check as the
    planner's: m1 put over a dish is drawn as plain text, with the code."""
    settings = settings_for(tmp_path, True)
    draft = five_seconds(_update("m1"))  # at (0.5, 0.33)
    dish = {"label": "plate", "box": [0.2, 0.2, 0.8, 0.45], "score": 0.9}
    regions = {"version": "t", "keyframe": "k", "boxes": [dish]}
    scenes = _service_scenes(settings, draft, regions)
    plan = render(
        settings, draft, replace(assets_for(settings, media_sources), text_scenes=scenes),
        tmp_path / "w", tmp_path / "o.mp4",
    )  # fmt: skip
    assert _drawn(plan, "chu_moi_hits_box"), plan.warnings


def test_a_short_overlay_is_refused_with_a_code(tmp_path: Path, media_sources: list[Path]) -> None:
    settings = settings_for(tmp_path, True)
    update = _update("m1") | {"start_ms": 0, "end_ms": 900}
    plan = render(
        settings, five_seconds(update), assets_for(settings, media_sources, (0, 900)),
        tmp_path / "w", tmp_path / "o.mp4",
    )  # fmt: skip
    assert _drawn(plan, "chu_moi_overlay_short"), plan.warnings


@pytest.mark.parametrize(
    ("look", "animation"),
    [("m1", "fade"), ("m1", "pop"), ("m1", "slide_in"), ("m2", "fade"), ("m7", "pop"),
     ("m9", "slide_in")],
)  # fmt: skip
def test_the_generic_animations_keep_the_scrim_under_the_picture(
    look: str, animation: str, tmp_path: Path, media_sources: list[Path]
) -> None:
    import io

    settings = settings_for(tmp_path, True)
    draft = five_seconds(_update(look) | {"animation": animation})
    mid, black = keyframe(tmp_path / "m.png", 150), keyframe(tmp_path / "b.png", 20)
    staged: dict[str, Image.Image] = {}
    for name, frame in (("mid", mid), ("black", black)):
        assets = with_frames(assets_for(settings, media_sources), {0: (frame,)})
        plan = render(settings, draft, assets, tmp_path / f"w_{name}", tmp_path / f"{name}.mp4")
        files = [s for s in plan.staged if s.name.startswith("look_") and s.data]
        assert len(files) == 1, (look, animation, name)  # one picture moves, as asked
        staged[name] = Image.open(io.BytesIO(files[0].data or b"")).convert("RGBA")
    dark, soft = staged["black"], staged["mid"]
    assert soft.width > dark.width and soft.height > dark.height  # the patch is in the picture
    # the same ink, the same place on the grown canvas: pixels of the patch are not empty and the
    # ink box (its alpha) is unchanged
    patch = [a for a in soft.getchannel("A").getdata() if 0 < a < 255]
    assert len(patch) > 1000, (look, animation)  # noqa: PLR2004
    assert dark.getchannel("A").getbbox() is not None
    ink = soft.getchannel("A").point(lambda a: 255 if a > 200 else 0).getbbox()  # noqa: PLR2004
    ink_dark = dark.getchannel("A").point(lambda a: 255 if a > 200 else 0).getbbox()
    assert ink is not None and ink_dark is not None
    assert abs((ink[2] - ink[0]) - (ink_dark[2] - ink_dark[0])) <= 2  # noqa: PLR2004
    assert abs((ink[3] - ink[1]) - (ink_dark[3] - ink_dark[1])) <= 2  # noqa: PLR2004


def test_one_keyframe_is_measured_with_a_warning_and_two_are_not(
    tmp_path: Path, media_sources: list[Path]
) -> None:
    settings = settings_for(tmp_path, True)
    white, other = keyframe(tmp_path / "w.png", 240), keyframe(tmp_path / "o.png", 235)
    draft = five_seconds(_update("m1"))
    base = assets_for(settings, media_sources)
    one = render(
        settings, draft, with_frames(base, {0: (white,)}), tmp_path / "w1", tmp_path / "1.mp4"
    )
    two = render(
        settings, draft, with_frames(base, {0: (white, other)}), tmp_path / "w2", tmp_path / "2.mp4"
    )
    assert any(w.startswith("scrim_luma_one_frame: overlay 0") for w in one.warnings)
    assert not any("scrim_luma_one_frame" in w for w in two.warnings)
    assert not any("scrim_luma_unknown" in w for w in (*one.warnings, *two.warnings))


# ---- round 7: m8 has a halo along the strokes, never a patch (decision 130) -----------------
def test_m8_over_a_pale_picture_gets_halos_and_drops_a_word_no_halo_helps(
    tmp_path: Path, media_sources: list[Path]
) -> None:
    import io

    settings = settings_for(tmp_path, True)
    draft = five_seconds(_update("m8") | {"text": "nóng hổi, thơm lừng, đậm vị, ngon cơm"})
    base = assets_for(settings, media_sources, boxes=False)
    results: dict[str, Any] = {}
    for name, value in (("dark", 20), ("pale", 200), ("white", 250)):
        frame = keyframe(tmp_path / f"{name}.png", value)
        results[name] = render(
            settings, draft, with_frames(base, {0: (frame,)}), tmp_path / f"w_{name}",
            tmp_path / f"{name}.mp4",
        )  # fmt: skip
    for name, plan in results.items():
        assert "[vlk0]" in plan.filter_graph, (name, plan.warnings)
        for item in plan.staged:  # no rectangle patch among the pictures of the look
            if item.name.startswith("look_") and item.data:
                image = Image.open(io.BytesIO(item.data)).convert("RGBA")
                assert image.width < 700 and image.height < 400  # one word, not a block or a patch
    assert not any("m8_words_dropped" in w for w in results["dark"].warnings)
    assert not any("m8_words_dropped" in w for w in results["pale"].warnings)
    assert any("m8_words_dropped: overlay 0: 2 word" in w for w in results["white"].warnings)
    # a brighter picture asks for stronger outlines: the staged words differ with the picture
    names = {
        n: {s.name for s in p.staged if s.name.startswith("look_")} for n, p in results.items()
    }
    assert names["dark"] != names["pale"] and names["pale"] != names["white"]


def test_m8_with_fewer_than_two_readable_words_is_refused_with_a_code(
    tmp_path: Path, media_sources: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from vian_studio.rendering import chu_moi_place_b

    monkeypatch.setattr(
        chu_moi_place_b,
        "DEFAULT_THRESHOLDS",
        replace(chu_moi_place_b.DEFAULT_THRESHOLDS, min_text_contrast=200),
    )  # a bar that few words reach, as an override of the one threshold the halo is read against
    settings = settings_for(tmp_path, True)
    draft = five_seconds(_update("m8") | {"text": "nóng hổi, thơm lừng, đậm vị, ngon cơm"})
    frame = keyframe(tmp_path / "w.png", 250)
    assets = with_frames(assets_for(settings, media_sources, boxes=False), {0: (frame,)})
    plan = render(settings, draft, assets, tmp_path / "w", tmp_path / "o.mp4")
    assert _drawn(plan, "chu_moi_contrast_low"), plan.warnings


# the filter graphs of the other looks were hashed before round 7 (only m8 changed)
# Re-pinned in this package for its own sample words (the hash covers the drawn text).
PINNED = {
    "m1": ("34a5df02c9035fa4", "6efa2c7c091eec14"),
    "m2": ("3562c0ee3ffb242f", "fcce1f7bd3801b44"),
    "m6": ("15d32b3cff88a132", "5fd2b6ebd64dd254"),
    "m7": ("3b10651574c20a2d", "abd201dea397f47e"),
    "m9": ("2399563fcfc063d3", "c2ff75b65fca5db5"),
    "m12": ("1feeece0f7f8dbd4", "1feeece0f7f8dbd4"),
    "m8": ("56c49d542ea8ec50", None),  # m8 over no keyframe: the ink as it was; over one: halos
}


@pytest.mark.parametrize("look", list(PINNED))
def test_round_7_leaves_the_filter_graph_of_the_other_looks_as_it_was(
    look: str, tmp_path: Path, media_sources: list[Path]
) -> None:
    import hashlib

    from tests.integration.rendering.test_transitions_render import ffmpeg_binary

    from vian_studio.rendering.filtergraph import FilterGraphBuilder, RenderQuality

    settings = settings_for(tmp_path, True)
    picture = tmp_path / "dish.png"
    Image.new("RGB", (400, 300), (205, 150, 90)).save(picture)
    frame = keyframe(tmp_path / "k.png", 150)
    got = []
    for with_frame in (False, True):
        assets = assets_for(settings, [tmp_path / "a.mp4"], boxes=look != "m8")
        if look == "m12":
            assets = replace(assets, text_insets={0: picture})
        if with_frame:
            assets = with_frames(assets, {0: (frame,)})
        plan = FilterGraphBuilder(settings).build(
            five_seconds(_update(look)), assets, quality=RenderQuality.PREVIEW,
            ffmpeg=ffmpeg_binary(), output=tmp_path / "o.mp4",
        )  # fmt: skip
        text = plan.filter_graph + "|" + "|".join(sorted(s.name for s in plan.staged if s.name))
        text += "|" + "|".join(plan.warnings)
        got.append(hashlib.sha256(text.encode()).hexdigest()[:16])
    for value, pinned in zip(got, PINNED[look], strict=True):
        if pinned is not None:
            assert value == pinned, (look, got)
