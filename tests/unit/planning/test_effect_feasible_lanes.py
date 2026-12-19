"""The glue calls the renderer lanes' OWN feasibility checks and hands back the lane's own reason
code (B5 round 10, decision 19/12 A). Each of the ten looks has a scene that is feasible
and a scene that is blocked for the reason the lane gives. These tests need the lanes (chu-moi
B1b, B2, B3) in the install; without them they are skipped and the glue itself is pinned in
test_effect_feasible.py.

The reasons are asserted two ways: by the code the lane's constant names, and equal to what the
lane's function returns when it is called directly with the same scene and the same probe text."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("vian_studio.rendering.chu_moi_place")
pytest.importorskip("vian_studio.rendering.text_video_fill")
pytest.importorskip("vian_studio.rendering.seg_looks")

from vian_studio.config import Settings  # noqa: E402
from vian_studio.planning import effect_feasible  # noqa: E402
from vian_studio.planning.effect_feasible import (
    feasible_looks,
    probe_text,
    probe_texts,  # noqa: E402
    scene_blocks,
    seg_available,
)
from vian_studio.planning.look_spec import REGISTERED_LOOKS, default_registry  # noqa: E402
from vian_studio.rendering import chu_moi_place, seg_looks, segmentation, text_video_fill  # noqa: E402
from vian_studio.rendering.chu_moi_opts import (  # noqa: E402
    BLOCK_CAMERA_MOVES,
    BLOCK_M7_NO_ROUND,
    BLOCK_REGIONS_UNKNOWN,
    BLOCK_SCENE_SHORT,
)

if not hasattr(Settings, "model_fields") or "seg_enabled" not in Settings.model_fields:
    pytest.skip("this install has no cut-out looks (seg_enabled)", allow_module_level=True)

REG = default_registry()
ROUND = ("bowl", "plate", "pot", "wok")
PLATE = ("plate", (0.15, 0.62, 0.85, 0.92), 0.7)
STILL: dict[str, Any] = {"fps": 10, "camera": [0.01] * 200, "segments": [[0, 20_000, "still"]]}
SHAKY: dict[str, Any] = {"fps": 10, "camera": [10.0] * 200, "segments": [[0, 20_000, "camera"]]}
ONE_SHOT: dict[str, Any] = {
    **STILL,
    "analysed_ms": 20_000,
    "inner_cuts_ms": [],
    "luma_in": 120.0,
    "luma_out": 120.0,
    "segments": [[0, 20_000, "action"]],
}


def regions(*boxes: Any) -> dict[str, Any]:
    return {
        "version": "test",
        "keyframe": "k.webp",
        "boxes": [{"label": n, "box": list(b), "score": s} for n, b, s in boxes],
    }


def scene(
    reg: dict[str, Any] | None = None, profile: dict[str, Any] | None = STILL, ms: int = 6000
) -> Any:
    return SimpleNamespace(
        regions=reg, cut_profile=profile, ocr=None, keyframes=(), start_ms=0, end_ms=ms
    )


GOOD = scene(regions(PLATE))
UNPROBED = scene(None)
SHORT = scene(regions(PLATE), ms=2000)
SHAKY_SCENE = scene(regions(PLATE), SHAKY)
EMPTY_BOXES = scene({"version": "t", "keyframe": "k.webp", "boxes": []})


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setattr(segmentation, "extra_missing", lambda: None)  # the extra is installed
    return Settings(_env_file=None, data_root=tmp_path, seg_enabled=True)  # type: ignore[call-arg]


def blocks(scn: Any, settings: Settings, looks: tuple[str, ...], labels: Any = ROUND) -> Any:
    return scene_blocks(scn, [REG.specs[look] for look in looks], settings, labels)


def direct(look: str, scn: Any, settings: Settings, labels: Any = ROUND) -> str | None:
    """What the lane itself says for the same scene and the same probe text."""
    text = probe_text(REG.specs[look], settings)[0]
    facts = chu_moi_place.facts_of(scn, settings)
    extra = {"round_labels": labels} if look == "m7" else {}
    ok, why = chu_moi_place.FEASIBLE[look](facts, text, settings.industry, None, **extra)
    return None if ok else why


CHU_MOI = ("m1", "m2", "m6", "m7", "m9", "m12")


@pytest.mark.parametrize("look", CHU_MOI)
def test_a_chu_moi_look_is_feasible_on_a_probed_still_scene(look: str, settings: Settings) -> None:
    assert blocks(GOOD, settings, (look,))[look] is None
    assert direct(look, GOOD, settings) is None


@pytest.mark.parametrize(
    ("look", "scn", "code"),
    [
        ("m1", UNPROBED, BLOCK_REGIONS_UNKNOWN),
        ("m2", SHORT, BLOCK_SCENE_SHORT),
        ("m6", UNPROBED, BLOCK_REGIONS_UNKNOWN),
        ("m9", SHAKY_SCENE, BLOCK_CAMERA_MOVES),
        ("m12", UNPROBED, BLOCK_REGIONS_UNKNOWN),
        ("m8", SHORT, BLOCK_SCENE_SHORT),
    ],
)
def test_a_chu_moi_look_is_blocked_with_the_code_the_lane_gives(
    look: str, scn: Any, code: str, settings: Settings
) -> None:
    got = blocks(scn, settings, (look,))[look]
    assert got is not None and got.startswith(code + ":"), got
    assert got == direct(look, scn, settings)  # the lane's own words, untouched


def test_m7_needs_a_round_object_of_the_projects_words(settings: Settings) -> None:
    assert blocks(GOOD, settings, ("m7",))["m7"] is None  # the plate has the role "round"
    got = blocks(GOOD, settings, ("m7",), labels=None)["m7"]
    assert got is not None and got.startswith(BLOCK_M7_NO_ROUND + ":")
    assert got == direct("m7", GOOD, settings, labels=None)


def test_m8_is_tried_with_every_count_of_phrases_the_look_takes(settings: Settings) -> None:
    """Two phrases show too few words for m8: the lane refuses; more phrases fit. The probe tries
    the counts the look's limits allow and the scene is feasible when any of them is."""
    assert direct("m8", GOOD, settings) is not None  # the fewest phrases alone are refused
    assert blocks(GOOD, settings, ("m8",))["m8"] is None


def test_video_in_text_is_feasible_on_one_bright_moving_shot(settings: Settings) -> None:
    ok = scene(regions(PLATE), ONE_SHOT)
    cut = scene(regions(PLATE), {**ONE_SHOT, "inner_cuts_ms": [3000]})
    assert blocks(ok, settings, ("video_in_text",))["video_in_text"] is None
    got = blocks(cut, settings, ("video_in_text",))["video_in_text"]
    assert got is not None and got.startswith("inner_cut:")
    expected = text_video_fill.video_in_text_feasible("a", cut.cut_profile)[1]
    assert got == expected
    unmeasured = blocks(GOOD, settings, ("video_in_text",))["video_in_text"]
    assert unmeasured is not None and unmeasured.startswith("shot_too_short:")


def test_the_cut_out_looks_follow_the_lane_checks(settings: Settings) -> None:
    for look in ("sticker", "behind"):
        assert blocks(GOOD, settings, (look,))[look] is None
        unprobed = blocks(UNPROBED, settings, (look,))[look]
        assert unprobed is not None and unprobed.startswith("no_regions:")
        empty = blocks(EMPTY_BOXES, settings, (look,))[look]
        assert empty is not None and empty.startswith("no_main_box:")
    short = blocks(SHORT, settings, ("sticker",))["sticker"]
    assert short is not None and short.startswith("clip_too_short:")
    assert (
        short
        == seg_looks.seg_feasible(
            "sticker",
            "a",
            None,
            settings=settings,
            clip_ms=2000,
            main_boxes=[(162, 1190, 918, 1766)],
        )[1]
    )


def test_seg_off_or_the_extra_missing_blocks_the_cut_out_looks_with_the_lane_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    off = Settings(_env_file=None, data_root=tmp_path, seg_enabled=False)  # type: ignore[call-arg]
    for look in ("sticker", "behind"):
        got = blocks(GOOD, off, (look,))[look]
        assert got is not None and got.startswith("seg_disabled:")
    assert not seg_available(off)
    on = Settings(_env_file=None, data_root=tmp_path, seg_enabled=True)  # type: ignore[call-arg]
    monkeypatch.setattr(segmentation.importlib.util, "find_spec", lambda name: None)
    for look in ("sticker", "behind"):
        got = blocks(GOOD, on, (look,))[look]
        assert got is not None and got.startswith("seg_extra_missing:")
    assert not seg_available(on)


def test_all_ten_looks_have_a_check_and_a_scene_that_passes(settings: Settings) -> None:
    both = scene(regions(PLATE), ONE_SHOT)
    got = scene_blocks(
        both, [REG.specs[look] for look in sorted(REGISTERED_LOOKS)], settings, ROUND
    )
    assert set(got) == REGISTERED_LOOKS
    assert set(feasible_looks(got)) == REGISTERED_LOOKS, got
    assert effect_feasible.CHECKER is effect_feasible.lane_checker


# ------------------------------------------------- d1: ONE source of truth with the renderer


TEXTS = {
    "m1": "Bò nướng lá lốt",
    "m2": "Chả Tôm Cốm nóng hổi",
    "m6": "ĐẬM ĐÀ vị nhà",
    "m7": "NGON TRÒN VỊ",
    "m8": "giòn rụm, xèo, nóng hổi",
    "m9": "Giòn rụm!",
    "m12": "Bò nướng lá lốt",
}


def family(reason: str) -> str:
    """The code of a reason; "too short" is one reason whether the scene or the overlay window
    is the short one (the planner measures the scene, the renderer the overlay's own window)."""
    code = reason.split(":")[0]
    return "chu_moi_short" if code in ("chu_moi_scene_short", "chu_moi_overlay_short") else code


def renderer_gate(look: str, scn: Any, settings: Settings, labels: Any = ROUND) -> str | None:
    """The check the renderer makes of an overlay at build time (`FilterGraphBuilder._scene_gate`),
    for an overlay of the whole scene with these words: the same scene facts
    (`rendering/service.py _text_scenes`: `facts_of(scene, settings)`), thresholds None."""
    from vian_studio.planning.schemas import TextOverlay
    from vian_studio.rendering.chu_moi_place import TextScene
    from vian_studio.rendering.filtergraph import FilterGraphBuilder, RenderAssets

    ms = scn.end_ms - scn.start_ms
    overlay = TextOverlay(text=TEXTS[look], start_ms=0, end_ms=ms, style="body", look=look)
    state = TextScene(chu_moi_place.facts_of(scn, settings), (0, ms))
    assets = RenderAssets(clips=(), text_scenes={0: state}, round_labels=tuple(labels or ()))
    return FilterGraphBuilder._scene_gate(0, overlay, assets)


def offer_with_real_words(look: str, scn: Any, settings: Settings, labels: Any = ROUND) -> Any:
    from vian_studio.planning.schemas import SceneEffect

    spec = REG.specs[look]
    words = TEXTS[look].split(", ") if look == "m8" else None
    fields = {"words": words} if words else {"text": TEXTS[look]}
    effect = SceneEffect.model_validate({"scene_id": "s", "look_id": look, **fields})
    return effect_feasible.effect_block(scn, spec, effect, settings, labels)


@pytest.mark.parametrize("look", [*CHU_MOI, "m8"])
@pytest.mark.parametrize(
    "scn",
    [GOOD, UNPROBED, SHORT, SHAKY_SCENE, EMPTY_BOXES],
    ids=["good", "unprobed", "short", "shaky", "empty"],
)
def test_the_offer_and_the_renderer_say_the_same_for_the_same_scene_and_project(
    look: str, scn: Any, settings: Settings
) -> None:
    """Every scene the renderer's gate refuses is refused by the offer with the SAME code; the offer
    also runs the lane's placement and planning (`plan_look`: room, words shown), which the
    renderer does a step later, so it may refuse more, never less."""
    mine = offer_with_real_words(look, scn, settings)
    theirs = renderer_gate(look, scn, settings)
    if theirs is not None:
        assert mine is not None and family(mine) == family(theirs), (mine, theirs)
    if mine is None:
        assert theirs is None, (look, theirs)
    # and it IS the lane's planner check, word for word
    text = TEXTS[look]
    facts = chu_moi_place.facts_of(scn, settings)
    extra = {"round_labels": ROUND} if look == "m7" else {}
    ok, why = chu_moi_place.FEASIBLE[look](facts, text, settings.industry, None, **extra)
    assert mine == (None if ok else why)


def test_changing_the_thresholds_the_renderer_reads_changes_the_offer_with_it(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The renderer asks `scene_problem(..., None)`: the defaults of `rendering.thresholds`. The
    offer asks the same function the same way, so one change of the defaults moves both."""
    from dataclasses import replace

    from vian_studio.rendering import thresholds as lane_thresholds

    assert offer_with_real_words("m12", GOOD, settings) is None
    assert renderer_gate("m12", GOOD, settings) is None
    longer = replace(lane_thresholds.DEFAULT_THRESHOLDS, m12_min_life_ms=9000)  # a 6 s scene
    monkeypatch.setattr(lane_thresholds, "DEFAULT_THRESHOLDS", longer)
    monkeypatch.setattr(chu_moi_place, "DEFAULT_THRESHOLDS", longer)
    mine, theirs = (
        offer_with_real_words("m12", GOOD, settings),
        renderer_gate("m12", GOOD, settings),
    )
    assert mine is not None and theirs is not None
    assert family(mine) == family(theirs) == "chu_moi_short"


def test_the_cut_out_offer_reads_the_same_thresholds_as_the_renderer(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`seg_feasible` and the renderer's `_prepare_sticker` both take their limits from
    `seg_looks.for_settings(settings)` (the project's overrides, B8's seam): change it and the offer
    and the renderer's timing check refuse the same clip, with the same words."""
    from dataclasses import replace

    from vian_studio.rendering import seg_sticker

    limits = seg_looks.for_settings(settings)
    assert blocks(GOOD, settings, ("sticker",))["sticker"] is None
    assert seg_sticker.timing(6000, None, None, limits) is not None
    longer = replace(limits, sticker_min_clip_ms=9000)
    monkeypatch.setattr(seg_looks, "for_settings", lambda _settings: longer)
    mine = blocks(GOOD, settings, ("sticker",))["sticker"]
    theirs = seg_sticker.timing(6000, None, None, seg_looks.for_settings(settings))
    assert mine is not None and isinstance(theirs, str)
    assert mine.split(":")[0] == theirs.split(":")[0] == "clip_too_short"
    assert mine == theirs


# ----------------------------------- d2: the save asks the renderer again with the real words


def test_a_saved_script_keeps_the_look_where_the_renderer_can_draw_it_and_drops_it_elsewhere(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json

    from tests.helpers.effect_ready import make_ready

    from vian_studio.planning.effect_guard import SceneInfo, review_stored
    from vian_studio.planning.look_spec import NEED_PEOPLE_TRACK
    from vian_studio.planning.schemas import SceneEffect

    book = make_ready(monkeypatch, tmp_path, {"m1", "m8"})
    monkeypatch.setattr(effect_feasible, "CHECKER", effect_feasible.lane_checker)  # the real one
    handbook = tmp_path / "hieu_ung.json"
    handbook.write_text(
        json.dumps([{"id": "m1", "san_sang": True}, {"id": "m8", "san_sang": True}]),
        encoding="utf-8",
    )
    cfg = Settings(  # type: ignore[call-arg]
        _env_file=None,
        effect_handbook=handbook,
        effect_rules=book,
        data_root=tmp_path,
        seg_enabled=True,
    )
    rows = [GOOD, UNPROBED, SHORT]
    clips = [{"scene_id": f"s{i}", "source_in_ms": 0, "source_out_ms": 3000} for i in range(3)]
    effects = [
        SceneEffect(scene_id="s0", look_id="m1", text="Xin chào"),  # a scene that can carry it
        SceneEffect(scene_id="s1", look_id="m1", text="Chào bạn"),  # never scanned
        SceneEffect(
            scene_id="s2", look_id="m8", words=["một", "hai", "ba"], basis="x"
        ),  # too short
    ]
    data = {
        "tracks": {"video": clips},
        "scene_effects": [e.model_dump(mode="json") for e in effects],
    }
    infos = {
        f"s{i}": SceneInfo(("x",), {"dong": [[0, 1000]]}, frozenset({NEED_PEOPLE_TRACK}), row)
        for i, row in enumerate(rows)
    }
    done = review_stored(data, settings=cfg, terms={}, scenes=infos, round_labels=ROUND)
    assert [e.scene_id for e in done.effects] == ["s0"]
    assert done.warnings == [
        "effect_scene_not_ready:chu_moi_regions_unknown:clip_1",
        "effect_scene_not_ready:chu_moi_scene_short:clip_2",
    ]


# ------------------------------------- m7's round words come from the PROJECT's industry rule


def test_a_food_project_round_words_are_the_industry_profiles_not_the_general_default() -> None:
    """Found on the 414-scene copy (STATUS "Đo khả thi 414 cảnh"): the labels were read from the
    detector words' default set (bottle, jar, cup, ...), never the dishes of a food project, so m7
    was feasible on 0 of 414 scenes. The rule is `industry.round_keys_for`."""
    from vian_studio import industry

    food = Settings(_env_file=None, industry="food")  # type: ignore[call-arg]
    labels = effect_feasible.round_labels_of(None, food)
    assert labels == tuple(industry.round_keys_for("food")) == ("pot", "wok", "bowl", "plate")


def test_a_general_project_round_words_are_the_terms_with_the_role_round(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace as NS

    from vian_studio.intelligence import detector_terms

    terms = detector_terms.TermSet(
        terms=(
            detector_terms.DetectorTerm("mug", "round"),
            detector_terms.DetectorTerm("table", "main"),
        )
    )
    monkeypatch.setattr(detector_terms, "effective_term_set", lambda factory: terms)
    general = Settings(_env_file=None, industry="general")  # type: ignore[call-arg]
    assert effect_feasible.round_labels_of(NS(), general) == ("mug",)


def test_m7_is_feasible_on_a_dish_scene_with_the_food_projects_own_round_words(
    settings: Settings,
) -> None:
    labels = effect_feasible.round_labels_of(None, settings)  # food
    assert blocks(GOOD, settings, ("m7",), labels=labels)["m7"] is None


# ------------------------- B1b round 10: food m8 needs a dish in the track of its window


A272 = Path(__file__).parents[1] / "rendering" / "fixtures" / "a272cbbd_scene.json"


def a272_row() -> Any:
    import json

    from vian_studio.models import Scene

    data = json.loads(A272.read_text(encoding="utf-8"))
    return Scene(
        source_video_id="v",
        start_ms=0,
        end_ms=data["duration_ms"],
        keyframes=data["keyframes"],
        regions=data["regions"],
        cut_profile=data["cut_profile"],
    )


def test_food_m8_is_not_offered_on_a272cbbd_it_has_no_dish_in_the_track_of_its_window(
    settings: Settings, tmp_path: Path
) -> None:
    """Real scene of the library copy (the detector missed the bowls under a plastic bag): in a
    food project the lane refuses m8 with `chu_moi_no_dish`, and the offer says the same."""
    row = a272_row()
    spec = REG.specs["m8"]
    food = Settings(_env_file=None, data_root=tmp_path, industry="food")  # type: ignore[call-arg]
    got = scene_blocks(row, [spec], food, None)["m8"]
    # it is refused, and by the lane's own code: the cuts at 3.9 s and 4.8 s come first
    # (chu_moi_motion_cut); the windows after them have no dish (chu_moi_no_dish)
    assert got is not None and got.split(":")[0] in ("chu_moi_motion_cut", "chu_moi_no_dish"), got
    ok, why = chu_moi_place.feasible_m8(
        chu_moi_place.facts_of(row, food), probe_texts(spec)[-1][0], "food"
    )
    assert not ok


def test_a_food_scene_with_no_dish_in_its_track_gets_chu_moi_no_dish_and_a_general_one_does_not(
    tmp_path: Path,
) -> None:
    """A tracked scene whose track shows no dish at all: food refuses m8 with `chu_moi_no_dish`
    (B1b round 10), a general project does not (the rule is food's)."""
    from tests.helpers.effect_ready import tracked_regions

    names = ("scenes/s/keyframe_01.webp", "scenes/s/keyframe_02.webp", "scenes/s/keyframe_03.webp")
    row = SimpleNamespace(
        regions=tracked_regions(names, 8000, version=-1),
        cut_profile=STILL,
        ocr=None,
        keyframes=names,
        start_ms=0,
        end_ms=8000,
    )
    spec = REG.specs["m8"]
    food = Settings(_env_file=None, data_root=tmp_path, industry="food")  # type: ignore[call-arg]
    got = scene_blocks(row, [spec], food, None)["m8"]
    assert got is not None and got.startswith("chu_moi_no_dish:"), got
    general = Settings(_env_file=None, data_root=tmp_path, industry="general")  # type: ignore[call-arg]
    other = scene_blocks(row, [spec], general, None)["m8"]
    assert other is None or not other.startswith("chu_moi_no_dish")
