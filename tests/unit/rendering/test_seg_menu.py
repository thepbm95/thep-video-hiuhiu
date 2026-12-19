"""The menu effect (K3, "menu card"): the layout of the column, the words, the time line, the
codes that say why it is not drawn, the mask cache, the pictures of the animation. The model and
FFmpeg are never run here (the chain runs against real FFmpeg in tests/integration)."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from tests.helpers.planning import dish_claims, make_bounds
from tests.helpers.timelines import make_effect_draft

from vian_studio.config import Settings
from vian_studio.planning.schemas import TimelineDraft, json_schema_for
from vian_studio.rendering import seg_menu, seg_menu_plate, segmentation
from vian_studio.rendering.filtergraph import (
    ClipAsset,
    FfmpegPlan,
    FilterGraphBuilder,
    RenderAssets,
    RenderQuality,
)
from vian_studio.rendering.seg_menu import MenuClip, plan_layout, plan_menu
from vian_studio.rendering.seg_text import REF_H, REF_W
from vian_studio.rendering.segmentation import SegRequest, SegRuntime
from vian_studio.rendering.subtitles import ApproxMeasure, TextLayouter

FPS = 30
NAMES = ("Nem rán", "Sườn xào chua ngọt", "Đậu nhồi thịt sốt cà chua")
# height / width of the three cut-outs of the approved demo (its boxes 326, 444, 452 px at 434 px)
DEMO_ASPECTS = (0.687, 0.958, 0.977)


def settings(tmp_path: Path, **fields: Any) -> Settings:
    return Settings(_env_file=None, data_root=tmp_path / "data", render_fps=FPS, **fields)


@pytest.fixture
def extra_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(segmentation, "extra_missing", lambda: None)


# ---------------------------------------------------------------- the column
@pytest.mark.parametrize("count", [1, 2, 3])
def test_the_column_has_even_gaps_of_42_px_and_pictures_about_40_percent_wide(count: int) -> None:
    layout = plan_layout(DEMO_ASPECTS[:count])
    assert layout is not None
    assert layout.gap == 42 == seg_menu.GAP_PX
    for (_, bottom), (top, _) in zip(layout.boxes, layout.boxes[1:], strict=False):
        assert top - bottom == pytest.approx(42)  # the gap between the BOXES, not the cards
    assert layout.share <= 0.40 and layout.share >= 0.39
    zone_top, zone_bottom = 0.10 * REF_H, 0.78 * REF_H
    assert layout.boxes[0][0] >= zone_top - 1e-6 and layout.boxes[-1][1] <= zone_bottom + 1e-6
    for box, height in zip(layout.boxes, layout.heights, strict=True):
        assert box[1] - box[0] == pytest.approx(height)
        assert height >= seg_menu.SLAB_H


def test_three_tall_dishes_make_the_pictures_narrower_until_they_fit() -> None:
    layout = plan_layout((1.2, 1.2, 1.2))
    assert layout is not None and layout.image_px < round(0.40 * REF_W)
    total = sum(layout.heights) + 2 * seg_menu.GAP_PX
    assert total <= 0.68 * REF_H + 1e-6
    # the demo: three dishes of those shapes needed 434 px of 490; here 40 % (432 px) already fits
    demo = plan_layout(DEMO_ASPECTS)
    assert demo is not None and demo.image_px == 432


def test_a_column_that_cannot_fit_is_refused() -> None:
    assert plan_layout((6.0, 6.0, 6.0)) is None
    assert plan_layout(()) is None
    assert plan_layout((1.0,) * 4) is None  # at most three dishes


# ---------------------------------------------------------------- the words
def test_the_names_of_the_demo_break_as_it_did() -> None:
    room = seg_menu.text_width(432)
    got = seg_menu.label_lines(NAMES, room)
    assert not isinstance(got, str)
    size, lines = got
    assert size == 60
    assert lines == [("Nem rán",), ("Sườn xào", "chua ngọt"), ("Đậu nhồi thịt", "sốt cà chua")]


def test_a_name_that_cannot_fit_blocks_with_its_code() -> None:
    got = seg_menu.label_lines(["Nem rán", "x" * 80], seg_menu.text_width(432))
    assert isinstance(got, str) and got.startswith("k3_label_too_wide")


def test_the_text_picture_is_premultiplied_and_as_wide_as_the_room() -> None:
    room = seg_menu.text_width(432)
    array, height = seg_menu.text_layer(("Sườn xào", "chua ngọt"), 60, room)
    assert array.shape == (height, room, 4) and height > 2 * 60
    assert array[..., 3].max() > 0.9
    assert (array[..., :3] <= array[..., 3:4] + 1e-6).all()  # colour never above its alpha


# ---------------------------------------------------------------- the time line
def test_the_stop_is_chosen_or_refused_with_a_code() -> None:
    assert seg_menu.menu_timing(3600, None, last=False) == 2160  # 60 % of the clip
    last = seg_menu.menu_timing(3700, None, last=True)
    assert isinstance(last, int) and 3700 - last >= seg_menu.MIN_TAIL_MS
    assert seg_menu.menu_timing(3700, 800, last=True) == 800
    for args, code in (
        ((900, None), "k3_clip_too_short"),
        ((4000, 300), "k3_freeze_too_early"),
        ((4000, 3900), "k3_freeze_too_late"),
    ):
        got = seg_menu.menu_timing(args[0], args[1], last=False)
        assert isinstance(got, str) and got.startswith(code), got
    late = seg_menu.menu_timing(4000, 2500, last=True)  # the column needs MIN_TAIL_MS after
    assert isinstance(late, str) and late.startswith("k3_freeze_too_late")


def test_a_cut_out_that_is_nothing_or_everything_is_refused() -> None:
    nothing = np.zeros((REF_H, REF_W), np.uint8)
    everything = np.full((REF_H, REF_W), 255, np.uint8)
    assert (seg_menu.object_problem(nothing) or "").startswith("k3_object_too_small")
    assert (seg_menu.object_problem(everything) or "").startswith("k3_object_too_big")
    some = nothing.copy()
    some[500:1200, 100:900] = 255
    assert seg_menu.object_problem(some) is None


def test_codex_c3_the_dish_itself_may_fill_two_thirds_of_the_picture_and_no_more() -> None:
    assert seg_menu.MAX_OBJECT_SHARE == pytest.approx(2 / 3)
    rows = {"exactly": 1280, "just_over": 1281, "eighty_percent": 1536}  # of 1920 rows
    for name, count in rows.items():
        mask = np.zeros((REF_H, REF_W), np.uint8)
        mask[:count] = 255
        share = float((mask > 127).mean())
        problem = seg_menu.object_problem(mask, dish_share=share)
        if name == "exactly":
            assert problem is None, problem  # 2/3 exactly is allowed
        else:
            assert (problem or "").startswith("k3_object_too_big"), name


@pytest.mark.usefixtures("extra_installed")
def test_codex_c3_a_dish_over_two_thirds_is_refused_before_any_plate_is_looked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = settings(tmp_path, seg_enabled=True)
    runtime = _Fake(config, tmp_path / "w")
    runtime.food = np.zeros((REF_H, REF_W), np.uint8)
    runtime.food[:1536] = 255  # the model's mask: 80 % of the picture

    def never(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the plate was looked for on a dish that is too big already")

    monkeypatch.setattr(seg_menu_plate, "menu_mask", never)
    plan, warnings = plan_menu(clips(), runtime, settings=config, fps=FPS)
    assert plan is None
    assert any("k3_object_too_big" in w and "clip 0" in w for w in warnings), warnings


# ---------------------------------------------------------------- the picture of the stop
def _plate_picture() -> tuple[np.ndarray, np.ndarray]:
    import cv2

    rgb = np.full((REF_H, REF_W, 3), 28, np.uint8)
    cv2.circle(rgb, (540, 900), 330, (238, 238, 232), -1)
    food = np.zeros((REF_H, REF_W), np.uint8)
    cv2.ellipse(food, (540, 900), (190, 170), 0, 0, 360, 255, -1)
    rgb[food > 0] = (150, 90, 40)
    return rgb, food


class _Fake(SegRuntime):
    """The runtime without FFmpeg or a model: a fixed picture and a fixed food mask; counts the
    times the 'model' is asked."""

    def __init__(self, config: Settings, work: Path) -> None:
        super().__init__(config, work, lambda image: np.zeros(1))
        self.model_calls = 0
        self.batches: list[int] = []
        self.rgb, self.food = _plate_picture()

    def read_frames(
        self, req: SegRequest, wanted: Any, size: tuple[int, int]
    ) -> dict[int, Image.Image]:
        return {n: Image.fromarray(self.rgb) for n in wanted}

    def _model_masks(self, images: Any, *, largest_only: bool = False) -> list[np.ndarray]:
        self.batches.append(len(images))
        self.model_calls += len(images)
        return [self.food.copy() for _ in images]


def request(
    scene: str = "s1",
    length_ms: int = 3600,
    head_ms: int = 0,
    read_ms: int | None = None,
    chain: str = "[0:v:0]null[o]",
) -> SegRequest:
    return SegRequest(
        clip=0, scene_id=scene, source_in_ms=0, head_ms=head_ms, length_ms=length_ms, fps=FPS,
        input_args=(), chain_for=lambda w, h: chain, source_key="key-" + scene,
        read_ms=read_ms,
    )  # fmt: skip


def clips(names: tuple[str | None, ...] = NAMES, **fields: Any) -> list[MenuClip]:
    out = []
    for number, name in enumerate(names):
        out.append(
            MenuClip(
                index=number,
                scene_id=f"s{number}",
                name=name,
                start_ms=number * 3600,
                length_ms=3600,
                at_ms=1500 if number < 2 else 1000,
                request=request(f"s{number}"),
                **fields,
            )  # fmt: skip
        )
    return out


@pytest.mark.usefixtures("extra_installed")
def test_three_dishes_make_a_plan_with_their_names_and_the_window_between_the_stops_and_the_end(
    tmp_path: Path,
) -> None:
    config = settings(tmp_path, seg_enabled=True)
    runtime = _Fake(config, tmp_path / "w")
    plan, warnings = plan_menu(clips(), runtime, settings=config, fps=FPS)
    assert plan is not None
    assert [c.name for c in plan.scene.cards] == list(NAMES)
    assert plan.clips == (0, 1, 2)
    assert plan.first_frame == 45 and plan.last_frame == round((2 * 3600 + 3600) * FPS / 1000)
    assert plan.stops == (0, 108, 201)  # frames from the first stop: 1.5 s, 5.1 s, 8.2 s
    assert [card.side for card in plan.scene.cards] == ["L", "R", "L"]
    assert plan.layout.gap == 42
    assert [w for w in warnings if "k3_plate_fit_failed" in w] == []  # the round plate was found
    assert plan.fits == ("ellipse", "ellipse", "ellipse")


@pytest.mark.usefixtures("extra_installed")
def test_the_mask_is_cached_by_the_stop_and_the_model_is_not_asked_twice(tmp_path: Path) -> None:
    config = settings(tmp_path, seg_enabled=True)
    runtime = _Fake(config, tmp_path / "w")
    first, _ = plan_menu(clips(), runtime, settings=config, fps=FPS)
    assert first is not None and runtime.model_calls == 3
    assert runtime.batches == [3]  # one call for the three dishes: the child loads the model once
    again = _Fake(config, tmp_path / "w2")
    second, _ = plan_menu(clips(), again, settings=config, fps=FPS)
    assert second is not None and again.model_calls == 0  # all three read back from the disk
    assert again.clock.masks_cached == 3
    assert second.fits == first.fits  # the way the plate was fitted is kept with the mask
    # another stop of the same scene is another mask
    moved = clips()
    moved[0] = MenuClip(**{**moved[0].__dict__, "at_ms": 1700})
    third, _ = plan_menu(moved, _Fake(config, tmp_path / "w3"), settings=config, fps=FPS)
    assert third is not None
    cache = segmentation.MaskCache(segmentation.cache_root(config))
    kinds = [p.name for p in cache.root.rglob("*.png") if "-menu-" in p.name]
    assert len(kinds) == 4  # three stops, and a fourth for the moved one


def test_the_cache_key_carries_the_fit_version_and_the_model_version() -> None:
    assert f"p{seg_menu_plate.PLATE_FIT_VERSION}" in seg_menu.CACHE_VARIANT
    assert f"f{seg_menu_plate.FINISH_VERSION}" in seg_menu.CACHE_VARIANT
    path = segmentation.MaskCache(Path("x")).path(
        "s1", 1500, (REF_W, REF_H), seg_menu.CACHE_VARIANT, "key"
    )
    assert segmentation.MODEL_VERSION.split("-c")[0] in str(path.parent.parent.parent)
    assert path.name.startswith("000001500_1080x1920-menu-")


@pytest.mark.usefixtures("extra_installed")
def test_a_plate_that_cannot_be_fitted_is_warned_and_the_dish_keeps_its_own_mask(
    tmp_path: Path,
) -> None:
    config = settings(tmp_path, seg_enabled=True)
    runtime = _Fake(config, tmp_path / "w")
    runtime.rgb = np.full((REF_H, REF_W, 3), 28, np.uint8)  # no plate in the picture
    runtime.rgb[runtime.food > 0] = (150, 90, 40)
    plan, warnings = plan_menu(clips(), runtime, settings=config, fps=FPS)
    assert plan is not None and plan.fits == ("none", "none", "none")
    failed = [w for w in warnings if w.startswith("k3_plate_fit_failed")]
    assert len(failed) == 3 and "clip 0" in failed[0]


# ---------------------------------------------------------------- the stop whose plate is whole
def _moving_picture(frame: int, centre_x: float) -> np.ndarray:
    """A brown box (not round, no plate round it): when the picture cuts it, nothing can make it
    whole but another frame."""
    import cv2

    rgb = np.full((REF_H, REF_W, 3), 28, np.uint8)
    cv2.rectangle(
        rgb, (round(centre_x) - 330, 640), (round(centre_x) + 330, 1160), (150, 90, 40), -1
    )
    return rgb


class _Moving(_Fake):
    """A bowl that glides to the right (4 px a frame) in clips s0 and s1, sits too far left in s2,
    and stands in the middle of s3: only what the picture shows decides, as with the model."""

    def __init__(self, config: Settings, work: Path) -> None:
        super().__init__(config, work)
        self.asked_frames: list[tuple[str, int]] = []
        self.calls: list[tuple[str, tuple[int, ...]]] = []  # (scene, the frames of one read)

    @staticmethod
    def centre(scene: str, frame: int) -> float:
        return {"s0": 340 + (frame - 45) * 4, "s1": 340 + (frame - 45) * 4, "s2": 250}.get(
            scene, 540
        )

    def read_frames(
        self, req: SegRequest, wanted: Any, size: tuple[int, int]
    ) -> dict[int, Image.Image]:
        self.asked_frames += [(req.scene_id, n) for n in wanted]
        self.calls.append((req.scene_id, tuple(wanted)))
        return {
            n: Image.fromarray(_moving_picture(n, self.centre(req.scene_id, n))) for n in wanted
        }

    def _model_masks(self, images: Any, *, largest_only: bool = False) -> list[np.ndarray]:
        self.batches.append(len(images))
        self.model_calls += len(images)
        masks = []
        for image in images:
            rgb = np.asarray(image)
            masks.append(
                ((np.abs(rgb.astype(int) - (150, 90, 40)).sum(axis=2) < 30) * 255).astype(np.uint8)
            )
        return masks


def _cards(count: int = 3) -> list[MenuClip]:
    return clips(NAMES[:count])


@pytest.mark.usefixtures("extra_installed")
def test_a_stop_whose_plate_is_whole_in_the_picture_stays_where_it_is(tmp_path: Path) -> None:
    config = settings(tmp_path, seg_enabled=True)
    runtime = _Moving(config, tmp_path / "w")
    only_clean = [
        MenuClip(**{**c.__dict__, "request": request("s3", 3600), "scene_id": "s3"})
        for c in clips()
    ]
    plan, warnings = plan_menu(only_clean, runtime, settings=config, fps=FPS)
    assert plan is not None
    assert not [w for w in warnings if w.startswith(("k3_stop_moved", "k3_plate_clipped"))]
    assert len(runtime.asked_frames) == 3  # no other frame was read, none was cut out
    assert runtime.batches == [3]


@pytest.mark.usefixtures("extra_installed")
def test_a_plate_cut_by_the_picture_moves_the_stop_to_the_nearest_frame_where_it_is_whole(
    tmp_path: Path,
) -> None:
    config = settings(tmp_path, seg_enabled=True)
    runtime = _Moving(config, tmp_path / "w")
    cards = clips()
    cards[2] = MenuClip(**{**cards[2].__dict__, "request": request("s3", 3600)})
    plan, warnings = plan_menu(cards, runtime, settings=config, fps=FPS)
    assert plan is not None
    moved = [w for w in warnings if w.startswith("k3_stop_moved")]
    assert len(moved) == 2 and "clip 0" in moved[0] and "clip 1" in moved[1]
    assert not [w for w in warnings if w.startswith("k3_plate_clipped")]
    # clip 0 stopped at 1500 ms with the bowl cut by the left edge; 1800 ms is the nearest whole one
    assert plan.first_frame == round((0 + 1800) * FPS / 1000)
    margin = seg_menu.clip_margin(np.rint(plan.scene.cards[0].cutout.alpha * 255).astype(np.uint8))
    assert margin >= seg_menu.CLIP_MARGIN_SHARE


@pytest.mark.usefixtures("extra_installed")
def test_when_no_frame_shows_the_plate_whole_the_least_cut_one_stays_with_a_warning(
    tmp_path: Path,
) -> None:
    config = settings(tmp_path, seg_enabled=True)
    runtime = _Moving(config, tmp_path / "w")
    cards = clips()
    cards[0] = MenuClip(**{**cards[0].__dict__, "request": request("s3", 3600)})
    cards[1] = MenuClip(**{**cards[1].__dict__, "request": request("s3", 3600)})
    plan, warnings = plan_menu(
        cards, runtime, settings=config, fps=FPS
    )  # clip 2: bowl too far left
    assert plan is not None
    clipped = [w for w in warnings if w.startswith("k3_plate_clipped")]
    assert len(clipped) == 1 and "clip 2" in clipped[0]
    assert not [w for w in warnings if w.startswith("k3_stop_moved")]  # nothing was better


def test_the_flat_cut_at_the_edge_is_counted_in_pixels() -> None:
    mask = np.zeros((REF_H, REF_W), np.uint8)
    mask[400:1500, 300:900] = 255
    assert seg_menu.border_contact(mask) == 0
    mask[1200:1300, 0:300] = 255  # a bowl cut flat along the left edge: 100 rows
    assert seg_menu.border_contact(mask) == 100


def test_the_margin_of_a_cut_out_is_its_nearest_distance_to_a_side_of_the_picture() -> None:
    mask = np.zeros((REF_H, REF_W), np.uint8)
    mask[400:1500, 54:900] = 255
    assert seg_menu.clip_margin(mask) == pytest.approx(54 / REF_W)
    mask[:, :] = 0
    mask[40:1500, 300:900] = 255
    assert seg_menu.clip_margin(mask) == pytest.approx(40 / REF_H)


# ---------------------------------------------------------------- review K3 S1: rank before
# trimming
def _bowl_picture(centre_x: float) -> np.ndarray:
    """A round brown bowl (radius 300) on a dark table: the picture's edge cuts it flat when its
    centre is under 300 px from the left."""
    import cv2

    rgb = np.full((REF_H, REF_W, 3), 28, np.uint8)
    cv2.circle(rgb, (round(centre_x), 900), 300, (150, 90, 40), -1)
    return rgb


class _Bowl(_Moving):
    """The bowl glides right 4 px a frame in s0 (cut at the asked stop, whole from 1.8 s), is
    cut flat in every frame of s2, and stands whole in s3."""

    @staticmethod
    def centre(scene: str, frame: int) -> float:
        return {"s0": 280 + (frame - 45) * 4, "s2": 250}.get(scene, 540)

    def read_frames(
        self, req: SegRequest, wanted: Any, size: tuple[int, int]
    ) -> dict[int, Image.Image]:
        self.asked_frames += [(req.scene_id, n) for n in wanted]
        self.calls.append((req.scene_id, tuple(wanted)))
        return {n: Image.fromarray(_bowl_picture(self.centre(req.scene_id, n))) for n in wanted}


def _bowls() -> list[MenuClip]:
    cards = clips()
    for number in (1,):  # clip 1 stands whole
        cards[number] = MenuClip(
            **{**cards[number].__dict__, "scene_id": "s3", "request": request("s3", 3600)}
        )
    return cards


@pytest.mark.usefixtures("extra_installed")
def test_codex_s1_a_plate_trimmed_whole_does_not_count_as_whole_for_the_choice_of_frame(
    tmp_path: Path,
) -> None:
    """The cut bowl at the asked stop is trimmed to a whole ellipse, but it was cut at the source:
    another frame where it is whole beats it (before: the trimmed one passed as whole)."""
    config = settings(tmp_path, seg_enabled=True)
    runtime = _Bowl(config, tmp_path / "w")
    plan, warnings = plan_menu(_bowls(), runtime, settings=config, fps=FPS)
    assert plan is not None
    moved = [w for w in warnings if w.startswith("k3_stop_moved")]
    assert any("clip 0" in w for w in moved), warnings
    assert (
        plan.first_frame > 45
    )  # clip 0 stopped later than the asked 1.5 s, where the bowl is whole
    assert any(f > 45 for scene, f in runtime.asked_frames if scene == "s0")


@pytest.mark.usefixtures("extra_installed")
def test_codex_s1_a_bowl_cut_on_every_frame_is_trimmed_after_the_choice_and_warned(
    tmp_path: Path,
) -> None:
    config = settings(tmp_path, seg_enabled=True)
    runtime = _Bowl(config, tmp_path / "w")
    cards = _bowls()
    cards[2] = MenuClip(**{**cards[2].__dict__, "scene_id": "s2", "request": request("s2", 3600)})
    plan, warnings = plan_menu(cards, runtime, settings=config, fps=FPS)
    assert plan is not None
    clipped = [w for w in warnings if w.startswith("k3_plate_clipped")]
    assert len(clipped) == 1 and "clip 2" in clipped[0], warnings
    alpha = np.rint(plan.scene.cards[2].cutout.alpha * 255).astype(np.uint8)
    assert seg_menu.clip_margin(alpha) >= seg_menu.CLIP_MARGIN_SHARE  # trimmed whole in the end


@pytest.mark.usefixtures("extra_installed")
def test_codex_s1_the_cut_it_had_at_the_source_is_kept_with_the_mask(tmp_path: Path) -> None:
    config = settings(tmp_path, seg_enabled=True)
    runtime = _Bowl(config, tmp_path / "w")
    cards = _bowls()
    cards[2] = MenuClip(**{**cards[2].__dict__, "scene_id": "s2", "request": request("s2", 3600)})
    plan_menu(cards, runtime, settings=config, fps=FPS)
    cache = segmentation.MaskCache(segmentation.cache_root(config))
    sidecars = [
        json.loads(p.read_text(encoding="utf-8")) for p in cache.root.rglob("*-menu-*.json")
    ]
    cut = [s for s in sidecars if s.get("raw_contact", 0) > 0]  # cut flat by the picture's edge
    assert cut and all(s["trimmed"] is True and s["raw_margin"] == 0.0 for s in cut)
    assert all(
        {"raw_margin", "raw_contact", "raw_share", "trimmed", "dish_share"} <= s.keys()
        for s in sidecars
    )
    assert f"s{seg_menu.STOP_VERSION}" in seg_menu.CACHE_VARIANT and seg_menu.STOP_VERSION >= 3


class _SlidingBowl(_Bowl):
    """Clip s2: a bowl cut by the left edge in EVERY frame, and the less cut the earlier the frame
    (the chord of the cut is shorter), so that the least cut frame is one particular frame."""

    @staticmethod
    def centre(scene: str, frame: int) -> float:
        return {"s2": 250 + (30 - frame) * 2}.get(scene, 540)


@pytest.mark.usefixtures("extra_installed")
def test_codex_n2_the_least_cut_frame_is_the_one_that_is_kept_and_the_stop_moves_to_it(
    tmp_path: Path,
) -> None:
    """Each frame is cut by a different amount: the old test cut them all alike, so it could not
    tell the least cut frame from any other."""
    config = settings(tmp_path, seg_enabled=True)
    runtime = _SlidingBowl(config, tmp_path / "w")
    cards = _bowls()
    cards[0] = MenuClip(**{**cards[0].__dict__, "scene_id": "s3", "request": request("s3", 3600)})
    cards[2] = MenuClip(**{**cards[2].__dict__, "scene_id": "s2", "request": request("s2", 3600)})
    plan, warnings = plan_menu(cards, runtime, settings=config, fps=FPS)
    assert plan is not None
    # clip 2 asked for 1000 ms (frame 30): of -300, +300, +600, +900 the earliest is the least cut
    moved = [w for w in warnings if w.startswith("k3_stop_moved") and "clip 2" in w]
    assert moved and "dừng ở 700 ms thay vì 1000 ms" in moved[0], warnings
    clipped = [w for w in warnings if w.startswith("k3_plate_clipped")]
    assert len(clipped) == 1 and "clip 2" in clipped[0]
    # the last stop, counted from the first one, is 700 ms after the start of the last clip
    assert plan.stops[2] == round((2 * 3600 + 700) * FPS / 1000) - plan.first_frame


def _plated_picture(centre_x: float, plated: bool) -> np.ndarray:
    import cv2

    rgb = np.full((REF_H, REF_W, 3), 28, np.uint8)
    if plated:  # a pale round plate (radius 330) under the food: the picture's edge cuts it flat
        cv2.circle(rgb, (round(centre_x), 900), 330, (238, 238, 232), -1)
    cv2.ellipse(rgb, (round(centre_x), 900), (190, 170), 0, 0, 360, (150, 90, 40), -1)
    return rgb


class _LosesPlate(_Moving):
    """s0: at the asked frame (45) the food lies on a plate that the left edge cuts flat; on every
    other frame the food stands a hair (1.6 %) from the left edge with no plate under it at all."""

    def read_frames(
        self, req: SegRequest, wanted: Any, size: tuple[int, int]
    ) -> dict[int, Image.Image]:
        self.asked_frames += [(req.scene_id, n) for n in wanted]
        self.calls.append((req.scene_id, tuple(wanted)))
        out = {}
        for n in wanted:
            if req.scene_id == "s0":
                picture = _plated_picture(300, True) if n == 45 else _plated_picture(207, False)
            else:
                picture = _plated_picture(540, True)
            out[n] = Image.fromarray(picture)
        return out


@pytest.mark.usefixtures("extra_installed")
def test_a_stop_is_not_moved_to_a_frame_that_loses_the_plate_the_asked_one_has(
    tmp_path: Path,
) -> None:
    """The user approved the look with the plate (a dish with no plate is k3_plate_fit_failed):
    a move repairs a cut, it does not trade the plate for a smaller cut (the demo's nem)."""
    config = settings(tmp_path, seg_enabled=True)
    runtime = _LosesPlate(config, tmp_path / "w")
    cards = _bowls()
    plan, warnings = plan_menu(cards, runtime, settings=config, fps=FPS)
    assert plan is not None
    assert plan.fits[0] == "ellipse"  # the plate of the asked frame is kept
    assert not [w for w in warnings if w.startswith("k3_stop_moved") and "clip 0" in w], warnings
    assert any(w.startswith("k3_plate_clipped") and "clip 0" in w for w in warnings), warnings
    assert plan.first_frame == 45


# ---------------------------------------------------------------- review K3 S2: the order of frames
def _candidate(
    margin: float, contact: int, share: float, kind: str = "none", dish: float = 0.2
) -> seg_menu._Stop:
    return seg_menu._Stop(
        MenuClip(0, "s0", "x", 0, 3600, 1500, None),
        Image.new("RGB", (4, 4)),
        np.zeros((4, 4, 3), np.uint8),
        0,
        alpha=np.zeros((4, 4), np.uint8),
        kind=kind,
        dish_share=dish,
        raw_margin=margin,
        raw_contact=contact,
        raw_share=share,
    )


def test_codex_s2_an_empty_or_too_small_or_too_big_frame_never_beats_a_real_one() -> None:
    rank = seg_menu.stop_rank
    real_cut = _candidate(0.0, 300, 0.20)  # cut flat along 300 px of the edge
    empty = _candidate(0.0, 0, 0.0)  # border_contact 0: the old order took it for the least cut
    tiny = _candidate(0.0, 0, 0.01)
    huge_dish = _candidate(0.3, 0, 0.7, dish=0.7)  # over 2/3
    huge_plate = _candidate(0.3, 0, 0.9)
    for bad in (empty, tiny, huge_dish, huge_plate):
        assert rank(real_cut, 600) > rank(bad, 0), bad
    whole = _candidate(0.05, 0, 0.2)
    assert rank(whole, 900) > rank(real_cut, 0)


def test_codex_s2_among_frames_that_are_all_cut_the_real_cut_comes_before_the_plate_fit() -> None:
    rank = seg_menu.stop_rank
    heavy_with_plate = _candidate(0.0, 700, 0.25, kind="ellipse")
    light_without = _candidate(0.0, 120, 0.25, kind="none")
    assert rank(light_without, 900) > rank(heavy_with_plate, 0)
    # equally cut: the plate that was found, then the nearer frame
    same_a = _candidate(0.0, 120, 0.25, kind="quad")
    same_b = _candidate(0.0, 120, 0.25, kind="none")
    assert rank(same_a, 900) > rank(same_b, 300)
    assert rank(same_b, 300) > rank(same_b, 900)
    # a slimmer margin that is not yet touching the edge is less cut than a flat cut
    assert rank(_candidate(0.01, 0, 0.2), 900) > rank(real := _candidate(0.0, 50, 0.2), 0), real


# ------------------------------------------------------------ review K3 S3: real motion after stop
def test_codex_s3_the_stop_needs_real_picture_after_it_not_a_held_one() -> None:
    # the source gives 1300 ms of a 3600 ms clip: a stop at 1000 ms has 300 ms of motion left
    late = seg_menu.menu_timing(3600, 1000, last=False, head_ms=0, read_ms=1300)
    assert isinstance(late, str) and late.startswith("k3_freeze_too_late")
    assert seg_menu.menu_timing(3600, 800, last=False, head_ms=0, read_ms=1300) == 800  # 500 left
    # the first 500 ms hold the first frame: 600 ms of live picture must come before the stop
    early = seg_menu.menu_timing(3600, 1000, last=False, head_ms=500, read_ms=3000)
    assert isinstance(early, str) and early.startswith("k3_freeze_too_early")
    assert seg_menu.menu_timing(3600, 1100, last=False, head_ms=500, read_ms=3000) == 1100
    # the last clip needs MIN_TAIL_MS of real picture after the stop
    tail = seg_menu.menu_timing(4000, 1200, last=True, head_ms=0, read_ms=3000)
    assert isinstance(tail, str) and tail.startswith("k3_freeze_too_late")
    short = seg_menu.menu_timing(3600, None, last=False, head_ms=0, read_ms=900)
    assert isinstance(short, str) and short.startswith("k3_clip_too_short")
    # no stop asked: the default is a share of the live picture, inside it
    default = seg_menu.menu_timing(3600, None, last=False, head_ms=0, read_ms=2000)
    assert default == 1200  # 60 % of 2000
    assert seg_menu.menu_timing(3600, None, last=False) == 2160  # nothing is held: as before


@pytest.mark.usefixtures("extra_installed")
def test_codex_s3_a_clip_whose_source_ends_early_is_refused_at_the_main_stop(
    tmp_path: Path,
) -> None:
    config = settings(tmp_path, seg_enabled=True)
    runtime = _Fake(config, tmp_path / "w")
    cards = clips()
    cards[0] = MenuClip(**{**cards[0].__dict__, "request": request("s0", 3600, read_ms=1800)})
    plan, warnings = plan_menu(cards, runtime, settings=config, fps=FPS)  # stop 1500 ms
    assert plan is None and "clip 0: k3_freeze_too_late" in warnings[0]
    assert runtime.model_calls == 0


@pytest.mark.usefixtures("extra_installed")
def test_codex_s3_other_frames_are_only_tried_where_the_source_still_moves(
    tmp_path: Path,
) -> None:
    config = settings(tmp_path, seg_enabled=True)
    runtime = _Bowl(config, tmp_path / "w")
    cards = _bowls()
    # the source of clip 0 gives 2000 ms: a stop may be at most 1600 ms (400 ms of motion after
    # it), so the whole frames of 1.9 s and later are out of reach
    cards[0] = MenuClip(**{**cards[0].__dict__, "request": request("s0", 3600, read_ms=2000)})
    plan, warnings = plan_menu(cards, runtime, settings=config, fps=FPS)
    assert plan is not None
    asked = sorted(n for scene, n in runtime.asked_frames if scene == "s0")
    assert asked and max(asked) <= round(1600 * FPS / 1000), asked
    assert any(w.startswith("k3_plate_clipped") and "clip 0" in w for w in warnings), warnings


class _BowlBack(_Bowl):
    """The bowl is cut at the asked stop and whole EARLIER (600 ms before and sooner)."""

    @staticmethod
    def centre(scene: str, frame: int) -> float:
        return {"s0": 280 + (45 - frame) * 4}.get(scene, 540)


@pytest.mark.usefixtures("extra_installed")
def test_codex_s3_a_frame_that_stretches_the_menu_past_its_limit_is_not_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = settings(tmp_path, seg_enabled=True)
    monkeypatch.setattr(seg_menu, "MAX_SPAN_MS", 9300)  # exactly the span of the asked stops
    plan, warnings = plan_menu(
        _bowls(), _BowlBack(config, tmp_path / "w"), settings=config, fps=FPS
    )
    assert plan is not None, warnings
    assert (plan.last_frame - plan.first_frame) * 1000 / FPS <= 9300 + 1000 / FPS
    assert not any("k3_span_too_long" in w for w in warnings)
    assert any(w.startswith("k3_plate_clipped") and "clip 0" in w for w in warnings), warnings


@pytest.mark.usefixtures("extra_installed")
def test_codex_s3_the_span_is_checked_again_after_the_stops_have_moved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = settings(tmp_path, seg_enabled=True)
    monkeypatch.setattr(seg_menu, "MAX_SPAN_MS", 9300)

    def stretch(runtime: Any, settings_: Any, chosen: Any, stops_ms: list[int], *args: Any) -> None:
        stops_ms[0] -= 600  # a first stop moved earlier by some path that did not look at the span

    monkeypatch.setattr(seg_menu, "_whole_stops", stretch)
    plan, warnings = plan_menu(clips(), _Fake(config, tmp_path / "w"), settings=config, fps=FPS)
    assert plan is None and any("k3_span_too_long" in w for w in warnings), warnings


# ------------------------------------------------------------ review K3 S4: few reads, the budget
def _two_cut_bowls() -> list[MenuClip]:
    cards = _bowls()
    cards[2] = MenuClip(**{**cards[2].__dict__, "scene_id": "s2", "request": request("s2", 3600)})
    return cards


@pytest.mark.usefixtures("extra_installed")
def test_codex_s4_the_other_frames_of_a_clip_are_read_in_one_pass_and_cut_in_one_call(
    tmp_path: Path,
) -> None:
    config = settings(tmp_path, seg_enabled=True)
    runtime = _Bowl(config, tmp_path / "w")
    plan, _ = plan_menu(_two_cut_bowls(), runtime, settings=config, fps=FPS)
    assert plan is not None
    first_pass = runtime.calls[:3]
    assert all(len(frames) == 1 for _, frames in first_pass)  # the three asked stops
    others = runtime.calls[3:]
    assert sorted(scene for scene, _ in others) == ["s0", "s2"]  # ONE read for each cut clip
    assert all(len(frames) >= 2 for _, frames in others), others
    assert runtime.batches == [3, sum(len(frames) for _, frames in others)]  # two model calls


@pytest.mark.usefixtures("extra_installed")
def test_codex_s4_the_budget_is_counted_again_before_the_other_frames_are_cut(
    tmp_path: Path,
) -> None:
    config = settings(tmp_path, seg_enabled=True)
    # a mask takes 150 s here: 3 masks fit the ceiling of the menu (51 s per second of video),
    # 3 + 8 do not
    segmentation.record_timing(config, "menu", masks_computed=1, mask_s=150.0, compose_s_per_s=None)
    runtime = _Bowl(config, tmp_path / "w")
    plan, warnings = plan_menu(_two_cut_bowls(), runtime, settings=config, fps=FPS)
    assert plan is not None  # the menu is still drawn, from the asked stops
    assert len(runtime.calls) == 3 and runtime.batches == [3]  # no other frame was read or cut
    skipped = [w for w in warnings if w.startswith("k3_stop_search_skipped")]
    assert len(skipped) == 1 and "seg_too_slow" in skipped[0]
    assert any(w.startswith("k3_plate_clipped") and "clip 0" in w for w in warnings)


# ------------------------------------------------------------ review K3 S5: pictures once
@pytest.mark.usefixtures("extra_installed")
def test_codex_s5_the_pictures_of_a_dish_are_made_once_for_the_whole_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[int] = []
    original = seg_menu.Cutout.pictures

    def counted(self: seg_menu.Cutout) -> Any:
        made.append(id(self))
        return original(self)

    monkeypatch.setattr(seg_menu.Cutout, "pictures", counted)
    config = settings(tmp_path, seg_enabled=True)
    plan = build(draft_with(), config, _Fake(config, tmp_path / "w"))
    assert "vmenu" in plan.filter_graph
    assert len(made) == 3, len(made)  # one for each dish, not five times as many


def test_codex_s5_the_names_come_from_the_index_and_make_no_picture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene, _ = _animation()
    expected = [name for name, _ in scene.pictures()]

    def never(self: Any) -> Any:
        raise AssertionError("a picture was made only to ask for a name")

    monkeypatch.setattr(seg_menu.MenuScene, "pictures", never)
    assert scene.names() == expected


@pytest.mark.usefixtures("extra_installed")
@pytest.mark.parametrize("where", ["Cutout", "pictures", "png_bytes"])
def test_codex_s5_a_failure_in_the_preparation_gives_the_plain_video_and_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise MemoryError("cannot allocate the picture")

    if where == "pictures":
        monkeypatch.setattr(seg_menu.Cutout, "pictures", boom)
    else:
        monkeypatch.setattr(seg_menu, where, boom)
    config = settings(tmp_path, seg_enabled=True)
    plan = build(draft_with(), config, _Fake(config, tmp_path / "w"))
    assert "vmenu" not in plan.filter_graph and not [
        s for s in plan.staged if s.name.startswith("seg_menu")
    ]
    assert any(
        w.startswith("seg_skipped: menu") and "seg_failed: MemoryError" in w for w in plan.warnings
    )


# ---------------------------------------------------------------- review K3 S6: the cache key
def _with_chain(chain: str) -> list[MenuClip]:
    return [
        MenuClip(**{**c.__dict__, "request": request(c.scene_id, 3600, chain=chain)})
        for c in clips()
    ]


@pytest.mark.usefixtures("extra_installed")
def test_codex_s6_another_picture_chain_is_another_mask(tmp_path: Path) -> None:
    """The same scene at the same moment, read through another look or grade, is another picture:
    the plate was fitted on the light parts of THAT picture."""
    config = settings(tmp_path, seg_enabled=True)
    plain = _Fake(config, tmp_path / "w1")
    plan_menu(_with_chain("[0:v:0]null[o]"), plain, settings=config, fps=FPS)
    assert plain.model_calls == 3
    same = _Fake(config, tmp_path / "w2")
    plan_menu(_with_chain("[0:v:0]null[o]"), same, settings=config, fps=FPS)
    assert same.model_calls == 0  # the same chain: all three read back
    graded = _Fake(config, tmp_path / "w3")
    plan_menu(_with_chain("[0:v:0]eq=saturation=1.4,null[o]"), graded, settings=config, fps=FPS)
    assert graded.model_calls == 3 and graded.clock.masks_cached == 0


@pytest.mark.usefixtures("extra_installed")
def test_codex_s6_a_mask_without_its_numbers_is_no_cache_hit(tmp_path: Path) -> None:
    config = settings(tmp_path, seg_enabled=True)
    plan_menu(clips(), _Fake(config, tmp_path / "w1"), settings=config, fps=FPS)
    cache = segmentation.MaskCache(segmentation.cache_root(config))
    sidecars = sorted(cache.root.rglob("*-menu-*.json"))
    assert len(sidecars) == 3
    sidecars[0].unlink()  # the PNG stays: the plate kind and the turn are lost with it
    saved = json.loads(sidecars[1].read_text(encoding="utf-8"))
    del saved["raw_margin"]  # an older sidecar without what the choice of frame needs
    sidecars[1].write_text(json.dumps(saved), encoding="utf-8")
    sidecars[2].write_text("{not json", encoding="utf-8")
    again = _Fake(config, tmp_path / "w2")
    plan, _ = plan_menu(clips(), again, settings=config, fps=FPS)
    assert plan is not None
    assert again.model_calls == 3 and again.clock.masks_cached == 0  # all three made again
    third = _Fake(config, tmp_path / "w3")
    plan_menu(clips(), third, settings=config, fps=FPS)
    assert third.model_calls == 0  # and kept whole this time


# ---------------------------------------------------------------- review K3 N2: the model fails
# here
@pytest.mark.usefixtures("extra_installed")
@pytest.mark.parametrize(
    "failure",
    [
        "seg_worker_died: mã thoát 3221225477: ",
        "seg_worker_timeout: bộ tách nền chạy quá 600 giây, đã dừng",
        "seg_worker_incomplete: thiếu mặt nạ 2/3",
    ],
)
def test_codex_n2_a_dead_or_stuck_model_gives_the_plain_video_and_the_code(
    tmp_path: Path, failure: str
) -> None:
    class _Dies(_Fake):
        def _model_masks(self, images: Any, *, largest_only: bool = False) -> list[np.ndarray]:
            raise segmentation.SegWorkerError(failure)

    config = settings(tmp_path, seg_enabled=True)
    plan = build(draft_with(), config, _Dies(config, tmp_path / "w"))
    assert "vmenu" not in plan.filter_graph
    code = failure.split(":", 1)[0]
    assert any(
        w.startswith("seg_skipped: menu") and f"seg_failed: SegWorkerError: {code}" in w
        for w in plan.warnings
    )


@pytest.mark.usefixtures("extra_installed")
def test_codex_n2_too_little_memory_skips_the_menu_before_any_picture_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(segmentation, "available_ram_gb", lambda: 1.0)
    config = settings(tmp_path, seg_enabled=True, seg_min_available_gb=7.0)
    runtime = _Fake(config, tmp_path / "w")
    plan = build(draft_with(), config, runtime)
    assert "vmenu" not in plan.filter_graph
    assert any(w.startswith("seg_skipped: menu") and "seg_low_memory" in w for w in plan.warnings)
    assert runtime.model_calls == 0


# ---------------------------------------------------------------- when it is not drawn
def test_with_the_looks_off_the_menu_is_not_feasible_with_the_seg_code(tmp_path: Path) -> None:
    config = settings(tmp_path)  # VIAN_SEG_ENABLED false
    runtime = _Fake(config, tmp_path / "w")
    plan, warnings = plan_menu(clips(), runtime, settings=config, fps=FPS)
    assert plan is None and len(warnings) == 1
    assert warnings[0].startswith("seg_skipped: menu (clip 0,1,2) is drawn as before: seg_disabled")
    assert runtime.model_calls == 0


def test_without_the_extra_the_menu_is_not_feasible_either(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        segmentation.importlib.util, "find_spec", lambda name: None if name == "rembg" else object()
    )
    config = settings(tmp_path, seg_enabled=True)
    plan, warnings = plan_menu(clips(), _Fake(config, tmp_path / "w"), settings=config, fps=FPS)
    assert plan is None and "seg_extra_missing" in warnings[0]


@pytest.mark.usefixtures("extra_installed")
def test_a_dish_with_no_verified_name_gets_no_name_and_blocks_the_menu(tmp_path: Path) -> None:
    config = settings(tmp_path, seg_enabled=True)
    runtime = _Fake(config, tmp_path / "w")
    for names in ((NAMES[0], None, NAMES[2]), (NAMES[0], "  ", NAMES[2])):
        plan, warnings = plan_menu(clips(names), runtime, settings=config, fps=FPS)
        assert plan is None and "k3_no_dish_name: clip 1" in warnings[0]
    assert runtime.model_calls == 0  # refused before any picture was cut


@pytest.mark.usefixtures("extra_installed")
def test_a_clip_that_cannot_wear_a_card_or_is_too_short_says_why(tmp_path: Path) -> None:
    config = settings(tmp_path, seg_enabled=True)
    runtime = _Fake(config, tmp_path / "w")
    skipped = clips()
    skipped[1] = MenuClip(**{**skipped[1].__dict__, "skip": "motion: clip có chuyển động zoom_in"})
    plan, warnings = plan_menu(skipped, runtime, settings=config, fps=FPS)
    assert plan is None and "motion: clip" in warnings[0]
    short = clips()
    short[2] = MenuClip(**{**short[2].__dict__, "length_ms": 1800, "at_ms": None})
    plan, warnings = plan_menu(short, runtime, settings=config, fps=FPS)
    assert plan is None and "clip 2: k3_clip_too_short" in warnings[0]
    assert runtime.model_calls == 0


@pytest.mark.usefixtures("extra_installed")
def test_more_than_three_clips_keep_the_first_three_and_warn(tmp_path: Path) -> None:
    config = settings(tmp_path, seg_enabled=True)
    four = clips((*NAMES, "Chả tôm cốm"))
    plan, warnings = plan_menu(four, _Fake(config, tmp_path / "w"), settings=config, fps=FPS)
    assert plan is not None and plan.clips == (0, 1, 2)
    assert warnings and warnings[0].startswith("k3_too_many: clip 3")


@pytest.mark.usefixtures("extra_installed")
def test_a_machine_too_slow_for_three_masks_skips_the_menu(tmp_path: Path) -> None:
    config = settings(tmp_path, seg_enabled=True)
    segmentation.record_timing(config, "menu", masks_computed=1, mask_s=900.0, compose_s_per_s=None)
    plan, warnings = plan_menu(clips(), _Fake(config, tmp_path / "w"), settings=config, fps=FPS)
    assert plan is None and "seg_too_slow" in warnings[0]


# ---------------------------------------------------------------- the pictures
def _animation(count: int = 3) -> tuple[seg_menu.MenuScene, seg_menu.MenuLayout]:
    rgb, food = _plate_picture()
    alpha, _ = seg_menu_plate.menu_mask(rgb, food)
    cutouts = [seg_menu.Cutout(rgb, alpha) for _ in range(count)]
    layout = plan_layout([c.aspect for c in cutouts])
    assert layout is not None
    room = seg_menu.text_width(layout.image_px)
    size, lines = seg_menu.label_lines(list(NAMES[:count]), room)  # type: ignore[misc]
    cards = []
    for number, (cut, name_lines) in enumerate(zip(cutouts, lines, strict=True)):
        text, height = seg_menu.text_layer(name_lines, size, room)
        phase = seg_menu.PHASE_TOP + number * (seg_menu.SLAB_H + seg_menu.PHASE_GAP_PX) + 140
        cards.append(
            seg_menu.CardArt(
                number, NAMES[number], name_lines, seg_menu.SIDES[number], cut,
                cut.scale_for(layout.image_px), text, height, layout.centres[number], float(phase),
            )
        )  # fmt: skip
    stops = [0, 60, 120][:count]
    return seg_menu.MenuScene(cards, layout, stops), layout


def test_the_scene_makes_its_pictures_once_and_the_clock_is_the_demo_s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene, layout = _animation()
    made: list[int] = []
    original = seg_menu.MenuScene.pictures

    def counted(self: seg_menu.MenuScene) -> Any:
        made.append(1)
        return original(self)

    monkeypatch.setattr(seg_menu.MenuScene, "pictures", counted)
    plan = seg_menu.MenuPlan(
        100, 460, FPS, (0, 108, 216), scene, (0, 1, 2), layout, ("quad", "quad", "quad")
    )
    plan.inputs()
    plan.chains(
        video="vjoin", first_input=7, out="vmenu", fps=FPS, size=(1080, 1920), total_frames=600
    )
    plan.files()
    plan.files()
    assert len(made) == 1, len(made)  # the inputs and the chains need names only; the files once
    monkeypatch.undo()
    names = scene.names()
    assert len(names) == 3 * 5 + 1 and len(set(names)) == len(names)
    pictures = dict(scene.pictures())
    for number in range(3):  # the dish and its border share one canvas, centred on the dish
        assert (
            pictures[f"seg_menu_dish{number}.png"].size
            == pictures[f"seg_menu_ring{number}.png"].size
        )
        assert pictures[f"seg_menu_slab{number}d.png"].size == (
            seg_menu.SLAB_W + 2 * seg_menu.SHADOW_MARGIN,
            seg_menu.SLAB_H + 2 * seg_menu.SHADOW_MARGIN,
        )
    assert scene.ramp_at(0) == 0.0 and scene.ramp_at(scene.slide_from) == 0.0
    assert scene.ramp_at(scene.slide_from + seg_menu.FLIGHT_FRAMES) == 1.0
    assert 0 < scene.ramp_at(scene.slide_from + 5) < 1
    # the last card is in its place from the start; the others slide to theirs with the wash
    last = len(scene.cards) - 1
    assert scene.card_cy(last, 0.0) == layout.centres[last] == scene.card_cy(last, 1.0)
    assert scene.card_cy(0, 0.0) == scene.cards[0].phase_cy
    assert scene.card_cy(0, 1.0) == pytest.approx(layout.centres[0])


def test_the_picture_is_forty_percent_of_the_width_in_the_final_card() -> None:
    scene, layout = _animation(1)
    card = scene.cards[0]
    assert round(card.cutout.bw * card.scale) == layout.image_px
    assert layout.share == pytest.approx(0.40, abs=0.005)


def test_the_wash_goes_from_vi_an_brown_to_earth_brown() -> None:
    wash = np.asarray(seg_menu.wash_picture())
    assert tuple(wash[0, 0]) == seg_menu.BROWN == (110, 69, 59)
    assert (
        wash[-1, 0, 0] > wash[0, 0, 0] and wash[-1, 0, 1] > wash[0, 0, 1]
    )  # towards (150, 98, 62)


def test_a_rectangular_plate_is_levelled_and_a_round_one_is_not() -> None:
    import cv2

    rect = np.zeros((REF_H, REF_W), np.uint8)
    cv2.fillPoly(
        rect, [cv2.boxPoints(((540.0, 960.0), (700.0, 440.0), 15.0)).astype(np.int32)], 255
    )
    assert abs(abs(seg_menu.plate_tilt(rect)) - 15) < 2
    disc = np.zeros((REF_H, REF_W), np.uint8)
    cv2.circle(disc, (540, 960), 300, 255, -1)
    assert seg_menu.plate_tilt(disc) == 0.0


# ---------------------------------------------------------------- the filter chain (text only)
def test_the_chain_holds_each_stop_and_passes_what_is_outside_the_window_through() -> None:
    animation, layout = _animation()
    plan = seg_menu.MenuPlan(
        100, 460, FPS, (0, 108, 216), animation, (0, 1, 2), layout, ("quad", "quad", "quad")
    )
    wash = 7 + len(animation.names())
    chains = plan.chains(
        video="vjoin", first_input=7, out="vmenu", fps=FPS, size=(1080, 1920), total_frames=600
    )
    graph = ";".join(chains)
    assert "split=3[mnp][mnw][mnq]" in graph and "[mnP][mnW][mnQ]concat=n=3" in graph
    assert graph.count("loop=loop=5:size=1") == 3  # one held frame per stop
    assert "concat=n=7:v=1" in graph  # live, held, live, held, live, held, live
    assert "[7:v:0]" in graph and f"[{wash}:v:0]" in graph  # the pictures .. the wash
    assert len(plan.inputs()) == wash - 7 + 1 == len(plan.files())
    # a window that ends where the video ends has nothing after it
    ending = seg_menu.MenuPlan(
        100, 600, FPS, (0, 108, 216), animation, (0, 1, 2), layout, ("quad", "quad", "quad")
    )
    tail = ";".join(
        ending.chains(
            video="vjoin", first_input=7, out="vmenu", fps=FPS, size=(1080, 1920), total_frames=600
        )
    )
    assert "[mnq]" not in tail and "[mnP][mnW]concat=n=2" in tail


# ---------------------------------------------------------------- in the filter graph
BOUNDS = make_bounds(20)
SOURCE = Path("C:/data/source.mp4")
FONT = Path("C:/Windows/Fonts/arial.ttf")
LAYOUTER = TextLayouter(ApproxMeasure())
CARDS = {1: "scene-2", 3: "scene-4", 5: "scene-6"}  # clip index -> its scene (story format)
CLAIMS = dish_claims(list(zip(CARDS.values(), NAMES, strict=True)))


def draft_with(
    cards: dict[int, dict[str, Any]] | None = None, claims: Any = CLAIMS
) -> TimelineDraft:
    def edit(raw: dict[str, Any]) -> None:
        for index, fields in (cards if cards is not None else {1: {}, 3: {}, 5: {}}).items():
            raw["timeline"]["tracks"]["video"][index]["menu_card"] = fields

    return make_effect_draft(BOUNDS, edit, video_format="story", claims=list(claims))


def build(
    draft: TimelineDraft,
    config: Settings,
    runtime: SegRuntime | None = None,
    scene_check: Any = None,
) -> FfmpegPlan:
    builder = FilterGraphBuilder(config, LAYOUTER)
    assets = RenderAssets(
        clips={s: ClipAsset(SOURCE, True) for s in BOUNDS},
        font=FONT,
        seg=runtime,
        dish_scene_check=scene_check,
    )
    return builder.build(
        draft, assets, quality=RenderQuality.REVIEW, ffmpeg="ffmpeg", output=Path("o.mp4")
    )


def test_a_timeline_without_a_menu_card_keeps_its_graph_and_reads_nothing(tmp_path: Path) -> None:
    config = settings(tmp_path)
    plain = build(draft_with({}), config)
    runtime = _Fake(config, tmp_path / "w")
    again = build(draft_with({}), config, runtime)
    assert plain.filter_graph == again.filter_graph and plain.argv == again.argv
    assert "mnp" not in plain.filter_graph and "vmenu" not in plain.filter_graph
    assert not [s for s in plain.staged if s.name.startswith("seg_menu")]
    assert runtime.model_calls == 0


def test_the_menu_card_is_code_only_and_a_clip_without_it_dumps_as_before() -> None:
    assert "menu_card" not in json.dumps(json_schema_for(TimelineDraft))
    plain = draft_with({})
    assert "menu_card" not in plain.timeline.tracks.video[1].model_dump(mode="json")
    marked = draft_with({1: {"at_ms": 1200}})
    assert marked.timeline.tracks.video[1].model_dump(mode="json")["menu_card"] == {"at_ms": 1200}


def test_with_the_looks_off_the_marked_clips_are_drawn_as_before_with_the_seg_code(
    tmp_path: Path,
) -> None:
    config = settings(tmp_path)  # VIAN_SEG_ENABLED false
    runtime = _Fake(config, tmp_path / "w")
    plan = build(draft_with(), config, runtime)
    assert "vmenu" not in plan.filter_graph
    assert any(
        w.startswith("seg_skipped: menu (clip 1,3,5)") and "seg_disabled" in w
        for w in plan.warnings
    )
    assert runtime.model_calls == 0


@pytest.mark.usefixtures("extra_installed")
def test_three_marked_clips_put_the_menu_on_the_joined_picture_below_the_text(
    tmp_path: Path,
) -> None:
    config = settings(tmp_path, seg_enabled=True)
    runtime = _Fake(config, tmp_path / "w")
    plan = build(draft_with(), config, runtime)
    graph = plan.filter_graph
    assert "[vjoin]split=3[mnp][mnw][mnq]" in graph and "[vmenu]" in graph
    # the order of the chains: the clips are joined, the menu works on the joined picture, and the
    # text is drawn on the menu's picture (the old check had an `or` that was always true)
    joined = graph.index("a=1[vjoin]")
    menu_in = graph.index("[vjoin]split=3[mnp][mnw][mnq]")
    menu_out = graph.index("setsar=1[vmenu]")
    text_on_it = graph.index("[vmenu]drawtext")
    assert joined < menu_in < menu_out < text_on_it
    assert graph.count("[vjoin]") == 2 and graph.count("[vmenu]") == 2  # made once, read once
    assert [w for w in plan.warnings if "seg_skipped" in w] == []
    assert any(s.name == "seg_menu_wash.png" for s in plan.staged)
    names = {s.name for s in plan.staged}
    assert {"seg_menu_dish0.png", "seg_menu_slab2c.png", "seg_menu_mask.png"} <= names
    assert "menu_layer.mkv" not in " ".join(plan.argv)  # nothing is drawn frame by frame
    assert runtime.model_calls == 3


@pytest.mark.usefixtures("extra_installed")
def test_a_dish_with_no_verified_name_leaves_the_video_as_before(tmp_path: Path) -> None:
    config = settings(tmp_path, seg_enabled=True)
    runtime = _Fake(config, tmp_path / "w")
    plan = build(draft_with(claims=CLAIMS[:2]), config, runtime)  # scene-6 has no verified name
    assert "vmenu" not in plan.filter_graph
    assert any("k3_no_dish_name: clip 5" in w for w in plan.warnings)
    assert runtime.model_calls == 0


@pytest.mark.usefixtures("extra_installed")
def test_a_clip_with_motion_cannot_wear_a_card(tmp_path: Path) -> None:
    config = settings(tmp_path, seg_enabled=True)

    def edit(raw: dict[str, Any]) -> None:
        for index in CARDS:
            raw["timeline"]["tracks"]["video"][index]["menu_card"] = {}
        raw["timeline"]["tracks"]["video"][3]["motion"] = "zoom_in"

    draft = make_effect_draft(BOUNDS, edit, video_format="story", claims=list(CLAIMS))
    runtime = _Fake(config, tmp_path / "w")
    plan = build(draft, config, runtime)
    assert "vmenu" not in plan.filter_graph and any("motion: clip" in w for w in plan.warnings)


# ------------------------------------------------ review K3 C2: a name per (scene, dish) pair
def _shared_claims(first: str = "scene-2", second: str = "scene-4") -> list[dict[str, Any]]:
    """ONE dish_name claim citing two scenes (a claim may cite several), and the third dish's."""
    shared = dish_claims([(first, NAMES[0])])[0]
    shared["evidence"] = [
        {"kind": "scene_text", "ref": first},
        {"kind": "scene_text", "ref": second},
    ]
    return [shared, *dish_claims([("scene-6", NAMES[2])])]


@pytest.mark.usefixtures("extra_installed")
def test_codex_c2_a_claim_shared_by_two_scenes_names_only_the_one_that_is_verified(
    tmp_path: Path,
) -> None:
    config = settings(tmp_path, seg_enabled=True)
    asked: list[tuple[str, str]] = []

    def only_scene_2(scene_id: str, name: str) -> bool:
        asked.append((scene_id, name))
        return scene_id != "scene-4"  # scene-4 has no evidence of its own

    runtime = _Fake(config, tmp_path / "w")
    plan = build(draft_with(claims=_shared_claims()), config, runtime, only_scene_2)
    assert "vmenu" not in plan.filter_graph
    assert any("k3_no_dish_name: clip 3" in w for w in plan.warnings)
    assert not any("k3_no_dish_name: clip 1" in w for w in plan.warnings)
    assert ("scene-4", NAMES[0]) in asked and ("scene-2", NAMES[0]) in asked
    assert runtime.model_calls == 0


@pytest.mark.usefixtures("extra_installed")
def test_codex_c2_a_shared_claim_is_a_name_when_each_scene_is_verified(tmp_path: Path) -> None:
    config = settings(tmp_path, seg_enabled=True)
    runtime = _Fake(config, tmp_path / "w")
    plan = build(draft_with(claims=_shared_claims()), config, runtime, lambda _scene, _name: True)
    assert "vmenu" in plan.filter_graph
    assert not [w for w in plan.warnings if "k3_no_dish_name" in w]


@pytest.mark.usefixtures("extra_installed")
def test_codex_c2_without_a_scene_check_a_shared_claim_names_nothing(tmp_path: Path) -> None:
    """No pair check at hand: only a claim that cites the one clip's scene alone is a name."""
    config = settings(tmp_path, seg_enabled=True)
    runtime = _Fake(config, tmp_path / "w")
    plan = build(draft_with(claims=_shared_claims()), config, runtime)
    assert "vmenu" not in plan.filter_graph
    assert any("k3_no_dish_name: clip 1" in w for w in plan.warnings)
    own = build(draft_with(), config, _Fake(config, tmp_path / "w2"))  # one scene per claim
    assert "vmenu" in own.filter_graph
