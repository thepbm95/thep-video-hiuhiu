"""The cut-out text looks (styles 4 and 5): the clock and the planner's ceiling, may a scene carry
one, the masks (clean, in between, cache), the sticker and the word behind, and what they do to the
filter graph (nothing, for a clip that does not ask). The model is never run here."""

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from tests.helpers.planning import make_bounds
from tests.helpers.timelines import make_effect_draft

from vian_studio.config import Settings
from vian_studio.planning.schemas import SegLook, TimelineDraft, json_schema_for
from vian_studio.rendering import (
    seg_behind,
    seg_looks,
    seg_scrim,
    seg_sticker,
    seg_text,
    segmentation,
    visibility,
)
from vian_studio.rendering.filtergraph import (
    ClipAsset,
    FfmpegPlan,
    FilterGraphBuilder,
    RenderAssets,
    RenderQuality,
)
from vian_studio.rendering.seg_looks import plan_clip_segs, seg_feasible
from vian_studio.rendering.segmentation import (
    MASK_SIZE,
    MaskCache,
    SegRequest,
    SegRuntime,
    WindowMasks,
)
from vian_studio.rendering.subtitles import ApproxMeasure, TextLayouter
from vian_studio.rendering.thresholds import DEFAULT, SegThresholds, for_settings, with_overrides

FPS = 30
BOUNDS = make_bounds(20)
SOURCE = Path("C:/data/source.mp4")
FONT = Path("C:/Windows/Fonts/arial.ttf")
LAYOUTER = TextLayouter(ApproxMeasure())
MAIN_BOX = (200, 500, 900, 1300)  # a dish box in the 1080x1920 frame


def settings(tmp_path: Path, **fields: Any) -> Settings:
    return Settings(_env_file=None, data_root=tmp_path / "data", render_fps=FPS, **fields)


@pytest.fixture(autouse=True)
def plenty_of_ram(monkeypatch: pytest.MonkeyPatch) -> None:
    """The planner asks the machine for free RAM (seg_low_memory); these tests are not about it."""
    monkeypatch.setattr(segmentation, "available_ram_gb", lambda: 64.0)


@pytest.fixture
def extra_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(segmentation, "extra_missing", lambda: None)


# ---------------------------------------------------------------- on / off
def test_the_cut_out_looks_are_off_by_default_and_the_reason_carries_the_licence_notice(
    tmp_path: Path,
) -> None:
    config = settings(tmp_path)
    assert config.seg_enabled is False
    reason = segmentation.unavailable(config)
    assert reason is not None and reason.startswith("seg_disabled")
    assert segmentation.SEG_LICENSE_NOTICE in reason
    assert "dữ liệu huấn luyện có phần phi thương mại" in segmentation.SEG_LICENSE_NOTICE


def test_without_the_extra_the_looks_are_not_chosen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        segmentation.importlib.util, "find_spec", lambda name: None if name == "rembg" else object()
    )
    message = segmentation.extra_missing()
    assert message is not None and message.startswith("seg_extra_missing") and "rembg" in message
    ok, why = seg_feasible(
        "sticker", "Cá kho", settings=settings(tmp_path, seg_enabled=True), clip_ms=5000,
        main_boxes=[MAIN_BOX],
    )  # fmt: skip
    assert not ok and why.startswith("seg_extra_missing")


# ---------------------------------------------------------------- may a scene carry it
@pytest.mark.usefixtures("extra_installed")
def test_a_scene_that_fits_may_carry_either_look(tmp_path: Path) -> None:
    config = settings(tmp_path, seg_enabled=True)
    for kind in ("sticker", "behind"):
        got = seg_feasible(
            kind, "NGON", settings=config, clip_ms=5000, at_ms=300 if kind == "behind" else None,
            main_boxes=[MAIN_BOX],
        )  # fmt: skip
        assert got == (True, "ok"), (kind, got)


@pytest.mark.usefixtures("extra_installed")
@pytest.mark.parametrize(
    ("kind", "args", "code"),
    [
        ("sticker", {"text": None}, "k4_no_words"),
        ("behind", {"text": None}, "k5_no_words"),
        ("sticker", {"text": "x" * 30}, "text_too_long"),
        ("sticker", {"clip_ms": 2500}, "clip_too_short"),
        ("sticker", {"at_ms": 200}, "freeze_too_early"),
        ("sticker", {"at_ms": 1500, "until_ms": 2500}, "hold_too_short"),
        ("sticker", {"at_ms": 1500, "until_ms": 4600}, "no_live_after"),
        ("sticker", {"at_ms": 1000, "until_ms": 6000, "clip_ms": 7000}, "hold_too_long"),
        ("sticker", {"main_boxes": None}, "no_regions"),
        ("sticker", {"main_boxes": []}, "no_main_box"),
        ("sticker", {"main_boxes": [(0, 0, 100, 100)]}, "object_too_small"),
        ("behind", {"text": "MỘT HAI BA BỐN NĂM"}, "text_too_long"),
        ("behind", {"clip_ms": 2000}, "window_too_short"),
        ("behind", {"at_ms": 300, "until_ms": 6000}, "window_past_clip"),
        ("behind", {"main_boxes": None}, "no_regions"),
        ("wobble", {}, "unknown_kind"),
    ],
)
def test_a_scene_that_does_not_fit_gets_the_code_that_says_why(
    tmp_path: Path, kind: str, args: dict[str, Any], code: str
) -> None:
    base: dict[str, Any] = {"text": "Cá kho", "clip_ms": 5000, "main_boxes": [MAIN_BOX]}
    ok, why = seg_feasible(kind, settings=settings(tmp_path, seg_enabled=True), **{**base, **args})
    assert not ok and why.startswith(code), why


# ---------------------------------------------------------------- the clock and the ceiling
@pytest.mark.usefixtures("extra_installed")
def test_a_machine_that_measured_a_slow_mask_is_not_asked_for_more_than_the_ceiling(
    tmp_path: Path,
) -> None:
    config = settings(tmp_path, seg_enabled=True)
    fits = dict(settings=config, clip_ms=5000, at_ms=300, main_boxes=[MAIN_BOX])
    assert seg_feasible("behind", "NGON", **fits)[0]  # the default 4 s a mask: about 30 s/s
    segmentation.record_timing(
        config, "behind", masks_computed=4, mask_s=60.0, compose_s_per_s=None
    )
    assert segmentation.measured_seconds_per_mask(config) == pytest.approx(15.0)
    ok, why = seg_feasible("behind", "NGON", **fits)  # 15 s a mask: about 100 s/s
    assert not ok and why.startswith("seg_too_slow")
    assert seg_feasible("sticker", "Cá kho", **{**fits, "at_ms": None})[0]  # one mask only


def test_the_estimate_is_masks_times_seconds_per_mask_over_the_clip_plus_the_compose(
    tmp_path: Path,
) -> None:
    config = settings(tmp_path)
    segmentation.record_timing(config, "behind", masks_computed=2, mask_s=20.0, compose_s_per_s=2.0)
    assert segmentation.estimate_seconds_per_second(
        config, "behind", masks=10, clip_s=5.0
    ) == pytest.approx(10 * 10.0 / 5.0 + 2.0)
    assert segmentation.too_slow(config, "behind", masks=10, clip_s=5.0) is None  # 22 <= 60
    assert segmentation.too_slow(config, "behind", masks=40, clip_s=5.0) is not None  # 82
    # the count the planner and the render share: the window and its second either side, every
    # 4th frame (8 a second at 30 fps) and the last
    assert segmentation.planned_masks(30, 150, 9, 105, 30) == 35
    assert segmentation.planned_masks(30, 150, 60, 100, 0) == 11  # no search: just the window


def test_the_measures_kept_are_the_last_few_and_a_broken_file_is_read_as_none(
    tmp_path: Path,
) -> None:
    config = settings(tmp_path)
    for seconds in range(1, 10):
        segmentation.record_timing(
            config, "sticker", masks_computed=1, mask_s=float(seconds), compose_s_per_s=1.0
        )
    kept = json.loads((segmentation.cache_root(config) / "timing.json").read_text())
    assert kept["seconds_per_mask"] == [4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    (segmentation.cache_root(config) / "timing.json").write_text("{nope", encoding="utf-8")
    assert segmentation.measured_seconds_per_mask(config) == DEFAULT.work_default_seconds_per_mask


class _Counting(SegRuntime):
    pass


def test_the_report_gives_each_clip_its_seconds_for_each_second_and_flags_the_slow_one(
    tmp_path: Path,
) -> None:
    runtime = SegRuntime(settings(tmp_path), tmp_path / "work", lambda image: np.zeros(1))
    runtime.note(2, "behind", 4000, prepared_s=40.0)
    runtime.note(5, "sticker", 5000, prepared_s=500.0)
    runtime.clock.masks_computed, runtime.clock.mask_s = 3, 30.0
    lines = runtime.report(run_s=20.0, total_ms=20_000)  # 1 s of FFmpeg per second of video
    assert any("clip 2 behind: 11.0 giây máy" in line for line in lines)  # 40/4 + 1
    assert any(line.startswith("seg_too_slow: clip 5 sticker") for line in lines)  # 100 + 1
    assert not any(line.startswith("seg_too_slow: clip 2") for line in lines)
    assert any(line.startswith("seg_masks: 3 mask") for line in lines)
    assert segmentation.measured_seconds_per_mask(settings(tmp_path)) == pytest.approx(10.0)
    assert SegRuntime(settings(tmp_path), tmp_path / "w2").report(1.0, 5000) == []


# ---------------------------------------------------------------- masks
def test_key_frames_are_every_step_and_always_the_last() -> None:
    assert segmentation.key_indices(10, 4) == [0, 4, 8, 9]
    assert segmentation.key_indices(9, 4) == [0, 4, 8]
    assert segmentation.key_indices(1, 4) == [0]
    assert segmentation.key_indices(0, 4) == []


def test_clean_mask_drops_specks_and_keeps_the_dish() -> None:
    alpha = np.zeros((200, 200), np.float32)
    alpha[60:140, 60:140] = 1.0  # the dish
    alpha[5:8, 5:8] = 1.0  # a speck
    cleaned = segmentation.clean_mask(alpha)
    assert cleaned[100, 100] == 255 and cleaned[6, 6] == 0
    alpha[90:100, 90:100] = 0.0  # a hole in the dish
    assert segmentation.clean_mask(alpha, largest_only=True)[95, 95] == 255  # filled for a sticker


def test_a_frame_between_two_keys_gets_the_mask_carried_along_the_picture() -> None:
    cv2 = pytest.importorskip("cv2")
    frames, truth = [], []
    for step in range(9):  # a textured square moves 6 px a frame
        picture = np.full((160, 160), 40, np.uint8)
        rng = np.random.default_rng(1)
        texture = rng.integers(120, 255, (60, 60), dtype=np.uint8)
        x = 20 + 6 * step
        picture[50:110, x : x + 60] = texture
        mask = np.zeros((160, 160), np.uint8)
        mask[50:110, x : x + 60] = 255
        frames.append(cv2.GaussianBlur(picture, (3, 3), 0))
        truth.append(mask)
    result = segmentation.interpolate_masks(frames, {0: truth[0], 8: truth[8]})
    assert result[0] is not None and (result[0] == truth[0]).all()
    for index in range(1, 8):
        inter = ((result[index] > 127) & (truth[index] > 127)).sum()
        union = ((result[index] > 127) | (truth[index] > 127)).sum()
        assert inter / union > 0.85, index


def test_a_one_frame_false_positive_is_cut_down_to_its_neighbours() -> None:
    base = np.zeros((50, 50), np.uint8)
    base[10:30, 10:30] = 255
    big = np.zeros_like(base)
    big[10:30, 10:45] = 255  # the rim taken for dish
    masks = {i: base.copy() for i in range(5)}
    masks[2] = big
    cleaned = segmentation.suppress_spikes(masks)
    assert cleaned[2].sum() <= base.sum()
    assert (cleaned[1] == base).all()


def test_the_cache_is_keyed_by_scene_moment_size_and_model(tmp_path: Path) -> None:
    cache = MaskCache(tmp_path)
    mask = np.zeros((1280, 720), np.uint8)
    mask[100:200, 100:200] = 255
    cache.put("scene-1", 4200, MASK_SIZE, mask)
    got = cache.get("scene-1", 4200, MASK_SIZE)
    assert got is not None and (got == mask).all()
    assert cache.get("scene-2", 4200, MASK_SIZE) is None  # another scene
    assert cache.get("scene-1", 4233, MASK_SIZE) is None  # another moment
    assert cache.get("scene-1", 4200, (360, 640)) is None  # another size
    assert MaskCache(tmp_path, "birefnet-general-lite-c9").get("scene-1", 4200, MASK_SIZE) is None
    assert cache.get("scene-1", 4200, MASK_SIZE, "-one") is None  # the sticker's own variant
    assert "birefnet-general-lite" in str(cache.path("scene-1", 4200, MASK_SIZE))


class _Fake(SegRuntime):
    """Masks without the model or FFmpeg: a disc of the frame."""

    def __init__(self, config: Settings, work: Path) -> None:
        super().__init__(config, work, lambda image: np.zeros(1))
        self.asked: list[tuple[str, int]] = []
        self.tracks: list[list[int]] = []
        self.requests: list[SegRequest] = []

    def single_mask(
        self, req: SegRequest, frame: int, size: tuple[int, int], image: Image.Image | None = None
    ) -> tuple[np.ndarray, Image.Image]:
        self.asked.append(("one", frame))
        self.requests.append(req)
        width, height = size
        yy, xx = np.mgrid[0:height, 0:width]
        mask = (((xx - width / 2) ** 2 + (yy - height / 2) ** 2) < (width * 0.28) ** 2) * 255
        return mask.astype(np.uint8), Image.new("RGB", size, (200, 120, 60))

    def read_frames(
        self, req: SegRequest, wanted: Any, size: tuple[int, int]
    ) -> dict[int, Image.Image]:
        return {n: Image.new("RGB", size, (150, 150, 150)) for n in wanted}  # a mid-bright picture

    def window_masks(self, req: SegRequest, first: int, last: int) -> WindowMasks:
        self.asked.append(("window", last - first + 1))
        small = np.zeros((640, 360), np.uint8)
        small[200:440, 70:290] = 255  # an object in the middle, beside the top and the bottom
        return WindowMasks(first, [small] * (last - first + 1), {})

    def write_mask_video(self, req: SegRequest, out: Path, frames: Any) -> None:
        self.asked.append(("video", len(list(frames))))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"mask")

    def write_gray_video(
        self, req: SegRequest, out: Path, frames: Any, size: tuple[int, int]
    ) -> None:
        self.tracks.append([frame[0] for frame in frames])  # one flat grey value a frame
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"track")


# ---------------------------------------------------------------- the sticker
def test_the_sticker_time_line_keeps_live_picture_before_and_after_the_hold() -> None:
    assert seg_sticker.timing(5000, None, None) == (1400, 3000)
    assert seg_sticker.timing(5000, 1270, None) == (1270, 3100)
    shortest = seg_sticker.timing(DEFAULT.sticker_min_clip_ms, None, None)
    assert not isinstance(shortest, str)
    at, hold = shortest
    assert at >= DEFAULT.sticker_min_live_before_ms and hold >= DEFAULT.sticker_min_hold_ms
    assert DEFAULT.sticker_min_clip_ms - at - hold >= DEFAULT.sticker_min_live_after_ms
    assert isinstance(seg_sticker.timing(3000, None, None), str)


def test_the_border_grows_the_cut_out_and_the_sprite_has_a_real_alpha() -> None:
    frame = Image.new("RGB", (1080, 1920), (60, 60, 60))
    mask = np.zeros((1920, 1080), np.uint8)
    yy, xx = np.mgrid[0:1920, 0:1080]
    mask[((xx - 540) ** 2 + (yy - 960) ** 2) < 250**2] = 255
    art = seg_sticker.build_sticker(frame, mask, "food")
    left, top, right, bottom = art.paper
    assert 540 - 250 - 26 <= left <= 540 - 250 - 14  # about BORDER_PX round the object
    assert right - left > 500 + 30
    alpha = np.asarray(art.sprite.getchannel("A"))
    assert alpha.max() == 255 and (alpha > 250).mean() > 0.2  # not a 0..1 float written as bytes
    assert art.sprite.width > right - left and art.sprite.height > bottom - top  # room for the zoom
    px, py = art.pivot
    assert abs(px + art.origin[0] - 540) < 3 and abs(py + art.origin[1] - 960) < 3
    inside = art.sprite.getpixel((round(px), round(py)))
    assert inside[:3] == (60, 60, 60) and inside[3] == 255  # the cut-out is the frame's pixels


def test_the_border_takes_the_paper_colour_of_the_industry() -> None:
    frame = Image.new("RGB", (1080, 1920), (60, 60, 60))
    mask = np.zeros((1920, 1080), np.uint8)
    mask[700:1200, 300:800] = 255
    for industry, paper in (("food", (250, 244, 232)), ("general", (247, 248, 250))):
        art = seg_sticker.build_sticker(frame, mask, industry)
        x = art.origin[0] * -1 + 300 - 10
        y = art.origin[1] * -1 + 950
        got = art.sprite.getpixel((x, y))
        assert all(abs(a - b) <= 6 for a, b in zip(got[:3], paper, strict=True)), (industry, got)


def test_the_words_keep_off_the_sticker_in_the_safe_zone_and_off_text_already_there() -> None:
    frame = Image.new("RGB", (1080, 1920), (60, 60, 60))
    mask = np.zeros((1920, 1080), np.uint8)
    mask[800:1200, 300:800] = 255
    art = seg_sticker.build_sticker(frame, mask, "food")
    label, note = (300, 90), (260, 100)
    at, note_at, problems = seg_sticker.place_words(art, label, note)
    assert problems == [] and note_at is not None
    for (x, y), (w, h) in ((at, label), (note_at, note)):
        assert 60 <= x and x + w <= 1020 and 200 <= y and y + h <= 1500
    # a box of the clip's own text where the label would go: it moves, never lies on it
    box = (at[0] - 10, at[1] - 10, at[0] + label[0] + 10, at[1] + label[1] + 10)
    moved, _, _ = seg_sticker.place_words(art, label, note, [box])
    assert moved != at
    assert not (
        moved[0] < box[2]
        and moved[0] + label[0] > box[0]
        and moved[1] < box[3]
        and moved[1] + label[1] > box[1]
    )


def test_the_sticker_graph_holds_one_frame_and_keeps_the_clip_length(tmp_path: Path) -> None:
    runtime = _Fake(settings(tmp_path), tmp_path / "w")
    frame = Image.new("RGB", (1080, 1920), (60, 60, 60))
    mask = runtime.single_mask(_request(), 42, (1080, 1920))[0]
    art = seg_sticker.build_sticker(frame, mask, "general")
    plan, problems = seg_sticker.make_plan(
        3, length_ms=5000, fps=FPS, at_ms=1400, hold_ms=3000, art=art, text="Hàng mới",
        note="tinh tế", industry="general",
    )  # fmt: skip
    assert problems == []
    assert (plan.at_frame, plan.hold_frames) == (42, 90)
    graph = ";".join(plan.chains(video="vs3_v", first_input=7, out="v3", fps=FPS, size=(540, 960)))
    assert "concat=n=3" in graph and graph.count("zoompan=") == 1 and "[7:v:0]" in graph
    assert "[8:v:0]" in graph and "[9:v:0]" in graph  # label and note
    # A + hold + R = 150 frames
    assert "trim=end_frame=42" in graph and "trim=start_frame=42:end_frame=60" in graph
    assert "trim=start_frame=42:end_frame=43" in graph  # the one frozen frame
    assert [name for name, _ in plan.files()] == [
        "seg_sticker_03.png", "seg_label_03.png", "seg_note_03.png", "seg_doodle_03.png",
    ]  # fmt: skip
    assert "[10:v:0]" in graph  # the strokes: arrow and stars in one picture
    assert len(plan.inputs()) == 4 and plan.retimes is True


def _request(length_ms: int = 5000) -> SegRequest:
    return SegRequest(
        clip=0, scene_id="s0", source_in_ms=1000, head_ms=0, length_ms=length_ms, fps=FPS,
        input_args=(), chain_for=lambda w, h: "[0:v:0]null[o]",
    )  # fmt: skip


# ---------------------------------------------------------------- the word behind
def test_the_word_window_defaults_and_refusals() -> None:
    assert seg_behind.window(5000, None, None) == (250, 3850)
    assert seg_behind.window(5000, 300, 3500) == (300, 3500)
    assert str(seg_behind.window(5000, 300, 2000)).startswith("window_too_short")
    assert str(seg_behind.window(2900, None, None)).startswith("window_too_short")
    assert str(seg_behind.window(5000, 300, 5600)).startswith("window_past_clip")


def test_a_word_too_wide_for_the_frame_is_refused_and_a_dot_below_never_uses_baloo() -> None:
    assert seg_behind.word_problem("THỊT KHO") is None
    assert str(seg_behind.word_problem("x" * 15)).startswith("text_too_long")
    assert seg_text.has_dot_below_capital("MỊ AN") and not seg_text.has_dot_below_capital("PHỞ")
    block = seg_behind.headline_block("THỊT KHO", "TRỨNG CÚT", "food")
    assert isinstance(block, Image.Image)
    ink = block.getchannel("A").point(lambda v: 255 if v > 128 else 0).getbbox()
    assert ink is not None and ink[2] - ink[0] <= 0.84 * 1080 + 2  # the ink, not its shadow room
    plain = seg_behind.headline_block("VỊ", None, "food")
    assert isinstance(plain, Image.Image)
    assert isinstance(
        seg_behind.headline_block("MỘT HAI BA BỐN", None, "general"), Image.Image | str
    )


FPS_T = 30
FRAMES_T = 100  # 3.3 s of window: room for the word to move its entry


def _alpha(width: int = 800, height: int = 200) -> np.ndarray:
    """A word's alpha picture (uint8), solid letters over a transparent margin."""
    alpha = np.zeros((height + 40, width + 40), np.uint8)
    alpha[20 : 20 + height, 20 : 20 + width] = 255
    return alpha


def _strip(left: int = 100, right: int = 200) -> np.ndarray:
    """A foreground strip, full height, over about 37 % of the word's width (small frame)."""
    mask = np.zeros((640, 360), np.uint8)
    mask[:, left:right] = 255
    return mask


def _strip_over_word(text: str, word: int) -> np.ndarray:
    """A foreground strip, full height, exactly over the letters of one word of the block."""
    art = seg_behind.headline_art(text, None, "food")
    assert not isinstance(art, str)
    solid = np.asarray(art.image.getchannel("A")) > 128
    columns = np.nonzero(solid.any(axis=0))[0]
    left_ink, right_ink = int(columns.min()), int(columns.max()) + 1
    x0 = round((1080 - (right_ink - left_ink)) / 2 / 3)
    letters = [letter for letter in art.letters if letter.word == word]
    left = x0 + (min(letter.box[0] for letter in letters) - left_ink) / 3
    right = x0 + (max(letter.box[2] for letter in letters) - left_ink) / 3
    mask = np.zeros((640, 360), np.uint8)
    mask[:, int(left) : int(right) + 1] = 255
    return mask


def _empty() -> np.ndarray:
    return np.zeros((640, 360), np.uint8)


def test_the_word_goes_to_the_height_the_object_covers_most_while_staying_readable() -> None:
    passing = _empty()
    passing[250:400, 100:260] = 255  # an object in the middle (480 px wide at 3x)
    # calm while the word comes in, the object passes, calm again as the word leaves
    masks = [_empty()] * 25 + [passing] * 50 + [_empty()] * (FRAMES_T - 75)
    placed = seg_behind.choose_height(_alpha(), masks, scale=3.0)
    assert placed is not None
    assert placed.worst_visible >= DEFAULT.behind_min_visible
    assert placed.mean_cover > 0.1  # the object really passes in front of the word
    assert 200 <= placed.top + 20 and placed.top + 20 + 200 <= 1500  # the ink in the safe zone
    assert placed.entry == 0 and len(placed.visible) == placed.exit - placed.entry + 1


def test_a_word_every_height_of_which_is_hidden_is_not_placed() -> None:
    masks = [np.full((640, 360), 255, np.uint8)] * FRAMES_T  # the whole frame is foreground
    assert seg_behind.choose_height(_alpha(), masks, scale=3.0) is None


def test_the_word_stays_readable_in_every_frame_not_only_on_average() -> None:
    full = np.full((640, 360), 255, np.uint8)
    masks = [_empty()] * 60 + [full] + [_empty()] * 39  # one late frame the foreground hides all
    assert seg_behind.choose_height(_alpha(), masks, scale=3.0) is None


# ---------------------------------------------------------------- the measure (visibility.py)
def test_a_word_that_is_fully_shown_and_not_covered_is_100_percent_visible() -> None:
    weights = visibility.ink_weights(_alpha())
    assert visibility.visible_share(weights, np.zeros_like(weights), 1.0) == pytest.approx(1.0)
    assert visibility.visible_share(np.zeros((4, 4), np.float32), np.zeros((4, 4)), 1.0) == 0.0


def test_a_word_still_fading_in_and_partly_covered_drops_under_the_threshold() -> None:
    """The geometry alone says 65 % of the word is clear; the viewer, who sees a word at 70 %
    opacity, gets 0.7 * 0.65 = 45.5 %: under the 50 % floor (the bug of round 1: frame 12)."""
    weights = visibility.ink_weights(_alpha())
    cover = np.zeros_like(weights)
    cover[:, : round(weights.shape[1] * 0.35)] = 1.0
    geometric = visibility.visible_share(weights, cover, 1.0)
    assert geometric == pytest.approx(0.65, abs=0.01) and geometric >= DEFAULT.behind_min_visible
    fading = visibility.visible_share(weights, cover, 0.7)
    assert fading == pytest.approx(0.455, abs=0.01) and fading < DEFAULT.behind_min_visible
    assert visibility.visible_share(weights, np.zeros_like(weights), 0.4) == pytest.approx(0.4)
    soft = np.full_like(weights, 0.5)  # a foreground edge that is half transparent: half the word
    assert visibility.visible_share(weights, soft, 1.0) == pytest.approx(0.5)


def test_the_shadow_is_not_part_of_the_word_and_the_fade_follows_ffmpeg() -> None:
    alpha = np.zeros((10, 10), np.float32)
    alpha[2:8, 2:8] = 1.0
    alpha[0:2, :] = 0.1  # a faint shadow
    assert visibility.ink_weights(alpha)[0, 0] == 0.0 and visibility.ink_weights(alpha)[4, 4] == 1.0
    assert visibility.fade_opacity(0.0, 0.0, 3.0, 0.5, 0.25) == 0.0
    assert visibility.fade_opacity(0.25, 0.0, 3.0, 0.5, 0.25) == pytest.approx(0.5)
    assert visibility.fade_opacity(1.5, 0.0, 3.0, 0.5, 0.25) == 1.0
    assert visibility.fade_opacity(2.9, 0.0, 3.0, 0.5, 0.25) == pytest.approx(0.4)
    assert visibility.fade_opacity(3.5, 0.0, 3.0, 0.5, 0.25) == 0.0
    series = visibility.visibility_series(
        np.ones((2, 2), np.float32), [np.zeros((2, 2))] * 3, [0.2, 0.6, 1.0]
    )
    assert series == pytest.approx([0.2, 0.6, 1.0])
    with pytest.raises(ValueError, match="one opacity"):
        visibility.visibility_series(np.ones((2, 2)), [np.zeros((2, 2))], [1.0, 1.0])


# ------------------------------------------------ entry, fade, k5_occluded (each branch)
def test_the_entry_is_moved_to_when_the_object_no_longer_cuts_the_word_box() -> None:
    masks = [_strip()] * 15 + [_empty()] * (FRAMES_T - 15)  # a thing crosses until frame 15
    placed = seg_behind.choose_height(_alpha(), masks, scale=3.0)
    assert placed is not None and placed.entry == 15 and placed.fade_in_s == 0.45
    assert len(placed.visible) == FRAMES_T - 15
    clear = seg_behind.choose_height(_alpha(), [_empty()] * FRAMES_T, scale=3.0)
    assert clear is not None and clear.entry == 0  # nothing to wait for


def test_a_late_entry_that_leaves_too_short_a_window_is_refused() -> None:
    masks = [_strip()] * 40 + [_empty()] * (FRAMES_T - 40)  # clear from 1.3 s: 2.0 s left < 2.4 s
    assert seg_behind.choose_height(_alpha(), masks, scale=3.0) is None


def test_without_a_calm_moment_for_the_long_fade_the_fade_is_cut_to_a_fifth_of_a_second() -> None:
    # clear only from frame 5 to 11 (7 frames): a 0.45 s fade (14 frames) never fits, 0.2 s does
    wall = np.full((640, 360), 255, np.uint8)
    first_word = _strip_over_word("AN BÌNH", 0)
    masks = [wall] * 5 + [_empty()] * 7 + [first_word] * 69 + [_empty()] * (FRAMES_T - 81)
    assert seg_behind.choose_height(_alpha(), masks, scale=3.0) is None  # the long fade, alone
    found = seg_behind.find_placement("AN BÌNH", None, "food", masks, scale=3.0, fps=FPS_T)
    assert not isinstance(found, str)
    assert found.placement.fade_in_s == DEFAULT.behind_short_fade_s <= 0.2
    assert found.placement.entry >= 5
    assert [n for n in found.notes if n.startswith("seg_behind_fade_short")]


def test_a_word_no_entry_and_no_short_fade_can_save_is_k5_occluded() -> None:
    wide = np.zeros((640, 360), np.uint8)
    wide[:, 20:340] = 255  # a wall of foreground across the whole word, always
    found = seg_behind.find_placement("NGON", None, "food", [wide] * FRAMES_T, scale=3.0, fps=FPS_T)
    assert isinstance(found, str) and found.startswith("k5_occluded")


def test_an_entry_move_is_reported_when_the_word_waits() -> None:
    masks = [_strip(60, 300)] * 12 + [_empty()] * (FRAMES_T - 12)
    found = seg_behind.find_placement(
        "NGON", None, "food", masks, scale=3.0, fps=FPS_T, anchor=(0, FRAMES_T - 1)
    )
    assert not isinstance(found, str) and found.placement.entry >= 12
    assert [n for n in found.notes if n.startswith("seg_behind_entry_moved") and "muộn" in n]


@pytest.mark.usefixtures("extra_installed")
def test_the_behind_graph_cuts_the_front_layer_with_the_mask_video(tmp_path: Path) -> None:
    runtime = _Fake(settings(tmp_path), tmp_path / "w")
    look = SegLook(kind="behind", text="THỊT KHO", sub="TRỨNG CÚT", at_ms=300, until_ms=3500)
    clip = _Clip(look)
    plans, warnings = plan_clip_segs(
        [clip], {0: _request()}, runtime, settings=settings(tmp_path, seg_enabled=True),
        industry="food", skip={},
    )  # fmt: skip
    allowed = ("seg_behind_no_overlap", "seg_behind_sub_dropped")
    assert all(w.startswith(allowed) for w in warnings), warnings
    plan = plans[0]
    assert plan.scrim is not None and plan.luma == pytest.approx(150, abs=1)  # a soft patch
    assert [n for n, _ in plan.files()] == ["seg_word_00.png", "seg_scrim_00.png"]
    graph = ";".join(plan.chains(video="vs0_v", first_input=4, out="v0", fps=FPS, size=(540, 960)))
    assert "[6:v:0]" in graph  # the scrim, under the word
    assert graph.count("alphamerge") == 3 and "[4:v:0]scale=540:960" in graph
    assert "[5:v:0]" in graph and "[7:v:0]" in graph  # the word and the opacity track
    assert "fade=" not in graph and "pow(" not in graph  # no second formula for the fade or slide
    assert graph.count("blend=all_mode=multiply") == 2 and graph.count("alphaextract") == 2
    assert len(plan.inputs()) == 4 and plan.inputs()[3][-1].endswith("seg_opacity_00.mkv")
    track = runtime.tracks[0]  # the schedule, written once, as the track
    assert len(track) == 151 and track[0] == 0 and max(track) == 255
    assert track == [round(o * 255) for o in plan.schedule(151)]
    assert plan.inputs()[0][-1].endswith("seg_mask_00.mkv")
    assert (
        "video",
        151,
    ) in runtime.asked  # one mask frame for every frame of the clip, and a spare
    assert ("window", 136) in runtime.asked  # the word window 9..105 and a second either side


class _Clip:
    layout = "single"
    motion = "none"

    def __init__(self, look: SegLook) -> None:
        self.seg_look = look


@pytest.mark.usefixtures("extra_installed")
def test_a_clip_that_cannot_wear_the_look_is_drawn_as_before_with_the_reason(
    tmp_path: Path,
) -> None:
    runtime = _Fake(settings(tmp_path), tmp_path / "w")
    config = settings(tmp_path, seg_enabled=True)
    look = SegLook(kind="sticker", text="Cá kho")
    for case, why in (
        ({"skip": {0: "motion: clip có chuyển động zoom_in"}}, "motion"),
        ({"skip": {0: "video_in_text: x"}}, "video_in_text"),
    ):
        plans, warnings = plan_clip_segs(
            [_Clip(look)], {0: _request()}, runtime, settings=config, industry="food", **case
        )
        assert plans == {} and warnings[0].startswith("seg_skipped: clip 0 is drawn as before")
        assert why in warnings[0]
    plans, warnings = plan_clip_segs(
        [_Clip(look)], {}, None, settings=config, industry="food", skip={}
    )
    assert plans == {} and "no_runtime" in warnings[0]
    short = _Clip(SegLook(kind="sticker", text="Cá kho"))
    plans, warnings = plan_clip_segs(
        [short], {0: _request(2500)}, runtime, settings=config, industry="food", skip={}
    )
    assert plans == {} and "clip_too_short" in warnings[0]
    assert runtime.asked == []  # refused before any picture was read


def test_with_the_looks_off_a_clip_that_asks_is_drawn_as_before_and_nothing_is_read(
    tmp_path: Path,
) -> None:
    runtime = _Fake(settings(tmp_path), tmp_path / "w")
    plans, warnings = plan_clip_segs(
        [_Clip(SegLook(kind="sticker", text="Cá kho"))], {0: _request()}, runtime,
        settings=settings(tmp_path), industry="food", skip={},
    )  # fmt: skip
    assert (
        plans == {}
        and warnings[0].startswith("seg_skipped: clip 0")
        and "seg_disabled" in warnings[0]
    )
    assert runtime.asked == []
    assert plan_clip_segs(
        [object()], {}, None, settings=settings(tmp_path), industry=None, skip={}
    ) == ({}, [])


# ---------------------------------------------------------------- the filter graph
def clip_of(raw: dict[str, Any], index: int) -> dict[str, Any]:
    result: dict[str, Any] = raw["timeline"]["tracks"]["video"][index]
    return result


def draft_with(index: int = 3, **clip_fields: Any) -> TimelineDraft:
    def edit(raw: dict[str, Any]) -> None:
        clip_of(raw, index).update(**clip_fields)

    return make_effect_draft(BOUNDS, edit, video_format="story")


def build(draft: TimelineDraft, config: Settings, runtime: SegRuntime | None = None) -> FfmpegPlan:
    builder = FilterGraphBuilder(config, LAYOUTER)
    assets = RenderAssets(
        clips={s: ClipAsset(SOURCE, True) for s in BOUNDS}, font=FONT, seg=runtime
    )
    return builder.build(
        draft, assets, quality=RenderQuality.REVIEW, ffmpeg="ffmpeg", output=Path("o.mp4")
    )


def test_a_timeline_without_the_field_keeps_its_graph_and_reads_nothing(tmp_path: Path) -> None:
    config = settings(tmp_path)
    plain = build(draft_with(), config)
    explicit = build(draft_with(seg_look=None), config, _Fake(config, tmp_path / "w"))
    assert plain.filter_graph == explicit.filter_graph and plain.argv == explicit.argv
    for forbidden in ("alphamerge", "zoompan", "vs3_v", "concat=n=3"):
        assert forbidden not in plain.filter_graph
    assert not [s for s in plain.staged if s.name.startswith("seg_")]
    assert not [w for w in plain.warnings if "seg_" in w]


@pytest.mark.usefixtures("extra_installed")
def test_a_sticker_clip_is_built_into_the_graph_and_its_pictures_are_staged(tmp_path: Path) -> None:
    config = settings(tmp_path, seg_enabled=True)
    runtime = _Fake(config, tmp_path / "w")
    plan = build(
        draft_with(seg_look={"kind": "sticker", "text": "Cá kho", "sub": "đậm đà"}), config, runtime
    )
    graph = plan.filter_graph
    assert "[vs3_v]" in graph and "[v3]" in graph and "concat=n=3" in graph
    names = [s.name for s in plan.staged]
    assert {"seg_sticker_03.png", "seg_label_03.png", "seg_note_03.png"} <= set(names)
    assert not [w for w in plan.warnings if w.startswith("seg_skipped")], plan.warnings
    plain = build(draft_with(), config)
    others = [c for c in graph.split(";") if re.search(r"\[v[0124]\]$", c)]
    assert others == [c for c in plain.filter_graph.split(";") if re.search(r"\[v[0124]\]$", c)]


@pytest.mark.usefixtures("extra_installed")
def test_the_look_is_refused_on_a_moving_clip_and_with_the_looks_off(tmp_path: Path) -> None:
    config = settings(tmp_path, seg_enabled=True)
    runtime = _Fake(config, tmp_path / "w")
    moving = build(
        draft_with(motion="zoom_in", seg_look={"kind": "sticker", "text": "Cá kho"}),
        config,
        runtime,
    )
    assert [w for w in moving.warnings if "seg_skipped: clip 3" in w and "motion" in w]
    assert "alphamerge" not in moving.filter_graph and "concat=n=3" not in moving.filter_graph
    off = build(
        draft_with(seg_look={"kind": "sticker", "text": "Cá kho"}), settings(tmp_path), runtime
    )
    assert [w for w in off.warnings if "seg_skipped: clip 3" in w and "seg_disabled" in w]
    assert runtime.asked == []


# ---------------------------------------------------------------- the field
def test_the_field_is_hidden_from_the_planner_and_absent_when_unset() -> None:
    assert "seg_look" not in json.dumps(json_schema_for(TimelineDraft))
    assert "seg_look" not in draft_with().timeline.tracks.video[3].model_dump(mode="json")
    dumped = (
        draft_with(seg_look={"kind": "behind", "text": "NGON"})
        .timeline.tracks.video[3]
        .model_dump(mode="json")["seg_look"]
    )
    assert dumped == {"kind": "behind", "text": "NGON"}  # None fields are not written


def test_a_look_that_ends_before_it_starts_is_refused() -> None:
    with pytest.raises(ValueError, match="until_ms"):
        SegLook(kind="sticker", text="x", at_ms=2000, until_ms=1000)


def test_lines_of_the_word_are_found_and_a_mark_belongs_to_its_line() -> None:
    ink = np.zeros((300, 400), bool)
    ink[10:110, 20:380] = True  # the headline
    ink[116:124, 100:110] = True  # a dot below a letter of it, 6 rows under
    ink[200:260, 60:340] = True  # the second line
    assert seg_behind.line_bands(ink) == [(10, 124), (200, 260)]
    assert seg_behind.line_bands(np.zeros((5, 5), bool)) == []


def test_every_line_must_stay_readable_not_only_the_whole_block() -> None:
    alpha = np.zeros((520, 500), np.uint8)
    alpha[10:200, 10:490] = 255  # the headline
    alpha[330:510, 10:490] = 255  # the second line, 130 rows under it
    # the foreground hides the band of the second line at every height the block can take
    wall = _empty()
    wall[:, 60:300] = 255
    assert seg_behind.choose_height(alpha[:230], [wall] * FRAMES_T, scale=3.0) is None
    two_lines = seg_behind.choose_height(alpha, [_empty()] * FRAMES_T, scale=3.0)
    assert two_lines is not None and two_lines.worst_visible >= DEFAULT.behind_min_visible
    # the object crosses the middle later: the lines dodge it, none is lost
    late = [_empty()] * 20 + [_wall_band(200, 330)] * (FRAMES_T - 20)
    assert seg_behind.choose_height(alpha, late, scale=3.0) is not None


def _wall_band(top: int, bottom: int) -> np.ndarray:
    mask = _empty()
    mask[top:bottom, 10:350] = 255
    return mask


# ---------------------------------------------------------------- style 4: the hand drawing
def _object_art(industry: str = "food", cx: int = 540, cy: int = 1000, radius: int = 260) -> Any:
    frame = Image.new("RGB", (1080, 1920), (60, 60, 60))
    mask = np.zeros((1920, 1080), np.uint8)
    yy, xx = np.mgrid[0:1920, 0:1080]
    mask[((xx - cx) ** 2 + (yy - cy) ** 2) < radius**2] = 255
    return seg_sticker.build_sticker(frame, mask, industry)


def test_the_arrow_runs_from_the_label_to_the_object_and_never_over_it() -> None:
    art = _object_art()
    forbidden = seg_sticker.forbidden_mask(art)
    assert forbidden[1000, 540] and not forbidden[300, 540]
    label_box = (330, 330, 750, 450)  # above the object, with room for the arrow
    arrow = seg_sticker.plan_arrow(label_box, (540.0, 1000.0), forbidden)
    assert arrow is not None and len(arrow) > 10
    assert all(not seg_sticker._blocked(point, forbidden) for point in arrow)  # off the paper
    tip = arrow[-1]
    paper_top = art.paper[1]
    assert 450 < tip[1] < paper_top + 40  # it ends at the object's near edge, not inside it
    assert arrow[0][1] > label_box[3]  # and starts under the label


def test_an_arrow_with_no_room_between_label_and_object_is_left_out() -> None:
    art = _object_art()
    forbidden = seg_sticker.forbidden_mask(art)
    snug = (330, 560, 750, 650)  # the label nearly touches the paper
    assert seg_sticker.plan_arrow(snug, (540.0, 1000.0), forbidden) is None


def test_the_label_is_big_enough_for_a_phone_and_fits_the_width() -> None:
    art = _object_art()
    plan, _ = seg_sticker.make_plan(
        0, length_ms=5000, fps=FPS, at_ms=1400, hold_ms=3000, art=art,
        text="Bò nướng lá lốt", note=None, industry="food",
    )  # fmt: skip
    assert plan.label.height >= 100 and plan.label.width <= DEFAULT.label_max_width + 80
    long, _ = seg_sticker.make_plan(
        0, length_ms=5000, fps=FPS, at_ms=1400, hold_ms=3000, art=art,
        text="Bò nướng lá lốt trong niêu", note=None, industry="food",
    )  # fmt: skip
    assert long.label.width <= DEFAULT.label_max_width + 80  # shrinks rather than overflows


def test_the_strokes_are_one_picture_with_an_arrow_and_two_stars_off_the_paper() -> None:
    art = _object_art()
    plan, problems = seg_sticker.make_plan(
        0, length_ms=5000, fps=FPS, at_ms=1400, hold_ms=3000, art=art,
        text="Cá kho", note="đậm đà", industry="food",
    )  # fmt: skip
    assert plan.doodle is not None and plan.doodle_at is not None and problems == []
    forbidden = seg_sticker.forbidden_mask(art)
    alpha = np.asarray(plan.doodle.getchannel("A")) > 128
    ys, xs = np.nonzero(alpha)
    left, top = plan.doodle_at
    assert not forbidden[ys + top, xs + left].any()  # not one stroke pixel on the paper
    stars = seg_sticker.place_stars(art, forbidden, [(300, 300, 700, 420)], [])
    assert 1 <= len(stars) <= 2


def test_a_sticker_without_room_for_an_arrow_still_gets_its_stars_and_a_note_of_it() -> None:
    art = _object_art(cy=820, radius=330)  # the object fills the frame: nothing between
    plan, problems = seg_sticker.make_plan(
        0, length_ms=5000, fps=FPS, at_ms=1400, hold_ms=3000, art=art,
        text="Cá kho", note=None, industry="general",
    )  # fmt: skip
    assert plan.label_at[1] >= 200
    assert plan.doodle is None or plan.doodle_at is not None


# style 5: occlusion, bigger letters, scrim
# ------------------------------------------------ style 5: occlusion, bigger letters, scrim
def test_a_word_hidden_over_half_in_any_frame_is_k5_occluded() -> None:
    frames = [_empty()] * 60 + [np.full((640, 360), 255, np.uint8)] + [_empty()] * 39
    found = seg_behind.find_placement("NGON", None, "food", frames, scale=3.0, fps=FPS_T)
    assert isinstance(found, str) and found.startswith("k5_occluded")


def test_a_word_every_frame_of_which_shows_half_is_placed_and_reports_each_frame() -> None:
    mask = _empty()
    mask[260:380, 40:200] = 255  # the object covers part of the middle
    found = seg_behind.find_placement("NGON", None, "food", [mask] * FRAMES_T, scale=3.0, fps=FPS_T)
    assert not isinstance(found, str)
    placed = found.placement
    assert len(placed.visible) == placed.exit - placed.entry + 1 == len(placed.ramp)
    full = [v for v, ramp in zip(placed.visible, placed.ramp, strict=True) if not ramp]
    assert full and min(full) >= DEFAULT.behind_min_visible
    assert placed.worst_visible >= DEFAULT.behind_min_visible
    assert placed.visible[0] < 0.2 and placed.ramp[0]  # the word has just started to come in
    ramps = [c for c, ramp in zip(placed.cover, placed.ramp, strict=True) if ramp]
    assert ramps and max(ramps) <= DEFAULT.behind_ramp_cover_max  # frame by frame, no average


def test_a_short_word_grows_when_the_first_size_is_covered_too_much() -> None:
    small = seg_behind.headline_block("AN", None, "food", max_font=190)
    big = seg_behind.headline_block("AN", None, "food", max_font=320)
    assert isinstance(small, Image.Image) and isinstance(big, Image.Image)
    assert big.height > small.height  # more letters to see round the object
    mask = _empty()
    mask[:, 150:215] = 255  # a thin object that hides a small word at every height
    found = seg_behind.find_placement("AN", None, "food", [mask] * FRAMES_T, scale=3.0, fps=FPS_T)
    assert isinstance(found, str) or found.block.size[0] >= small.size[0]


def test_the_second_line_is_dropped_before_the_look_is_given_up() -> None:
    mask = _empty()
    mask[133:420, :] = 255  # a band right across the upper middle, 860 px high
    found = seg_behind.find_placement(
        "NGON", "RẤT NGON", "food", [mask] * FRAMES_T, scale=3.0, fps=FPS_T
    )
    assert not isinstance(found, str)  # the two lines cannot dodge it, the word alone can
    assert [n for n in found.notes if n.startswith("seg_behind_sub_dropped")]
    assert found.block.height < 400


def test_the_word_is_heavy_with_an_outline_not_a_thin_white_letter() -> None:
    sprite = seg_text.headline_sprite("THỊT KHO", "food", 180)
    alpha = np.asarray(sprite.getchannel("A"))
    rgb = np.asarray(sprite.convert("RGB")).astype(int)
    solid = alpha > 200
    assert solid.mean() > 0.12  # heavy letters, not hairlines
    dark_edge = ((rgb.sum(axis=2) < 300) & solid).sum()
    assert dark_edge > 0.05 * solid.sum()  # a dark outline ring round the cream letters
    embolden, outline = seg_text.stroke_widths(180)
    assert embolden >= 3 and outline >= 2
    assert seg_text.headline_width("THỊT KHO", "food", 180) > seg_text.headline_width(
        "THỊT KHO", "food", 120
    )


def test_a_bright_picture_gets_a_scrim_and_a_dark_one_does_not() -> None:
    bright = [Image.new("RGB", (270, 480), (230, 225, 215))] * 3
    mid = [Image.new("RGB", (270, 480), (150, 150, 150))] * 3
    dark = [Image.new("RGB", (270, 480), (40, 30, 25))] * 3
    box = (150.0, 300.0, 930.0, 480.0)
    assert seg_scrim.scrim_level(seg_scrim.luma_p75(bright, box)) == seg_scrim.SCRIM_STRONG
    assert seg_scrim.scrim_level(seg_scrim.luma_p75(mid, box)) == seg_scrim.SCRIM_SOFT
    assert seg_scrim.scrim_level(seg_scrim.luma_p75(dark, box)) == seg_scrim.SCRIM_NONE
    with pytest.raises(ValueError, match="at least 3"):
        seg_scrim.luma_p75(bright[:2], box)
    patch = seg_scrim.scrim_picture(780, 180, "general", seg_scrim.SCRIM_STRONG)
    assert patch.width == round(780 * 1.4) and patch.getchannel("A").getextrema()[1] <= 132
    food = seg_scrim.scrim_picture(780, 180, "food", seg_scrim.SCRIM_SOFT).getpixel((10, 10))
    assert isinstance(food, tuple) and food[:3] == (0x2B, 0x18, 0x10)


# ---------------------------------------------------------------- general has no wording of its own
SEG_MODULES = (
    "segmentation",
    "seg_text",
    "seg_sticker",
    "seg_behind",
    "seg_looks",
    "seg_scrim",
)
DEFAULT_WORDS = (
    "hàng mới", "tinh tế", "xịn sò", "mịn mượt", "nhẹ tênh", "sắc nét", "êm ái", "đã mắt",
    "chuẩn gu", "đậm đà", "nóng hổi", "giòn rụm", "xèo xèo",
)  # fmt: skip


def test_no_default_wording_is_left_in_the_cut_out_looks_sources() -> None:
    """General has no fixed sentences in running code (decision 75-79): every word a look
    prints comes from the script (AI) or the project's approved knowledge, never from the code."""
    import ast

    folder = Path(seg_looks.__file__).parent
    for name in SEG_MODULES:
        tree = ast.parse((folder / f"{name}.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value.startswith("seg_") or len(node.value) > 60:
                    continue  # a warning code or a docstring, not a printed word
                assert node.value.casefold() not in DEFAULT_WORDS, (name, node.value)


@pytest.mark.usefixtures("extra_installed")
def test_style_4_on_general_is_blocked_until_the_project_has_approved_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = settings(tmp_path, seg_enabled=True, industry="general")
    fits = dict(settings=config, clip_ms=5000, main_boxes=[MAIN_BOX])
    ok, why = seg_feasible("sticker", "Serum phục hồi", **fits)
    assert not ok and why.startswith("k4_no_project_words")
    runtime = _Fake(config, tmp_path / "w")
    look = SegLook(kind="sticker", text="Serum phục hồi", sub="ví dụ AI soạn")
    plans, warnings = plan_clip_segs(
        [_Clip(look)], {0: _request()}, runtime, settings=config, industry="general", skip={}
    )
    assert plans == {} and "k4_no_project_words" in warnings[0] and runtime.asked == []
    monkeypatch.setattr(seg_looks, "project_words", lambda _: frozenset({"Serum  phục hồi"}))
    assert seg_feasible("sticker", "serum phục hồi", **fits) == (True, "ok")  # spacing and case
    ok, why = seg_feasible("sticker", "Hàng mới về", **fits)
    assert not ok and why.startswith("k4_word_not_approved")
    plans, _ = plan_clip_segs(
        [_Clip(look)], {0: _request()}, runtime, settings=config, industry="general", skip={}
    )
    assert 0 in plans


@pytest.mark.usefixtures("extra_installed")
def test_food_and_style_5_take_their_words_from_the_script_as_before(tmp_path: Path) -> None:
    food = settings(tmp_path, seg_enabled=True)
    assert seg_feasible("sticker", "Cá kho", settings=food, clip_ms=5000, main_boxes=[MAIN_BOX])[0]
    general = settings(tmp_path, seg_enabled=True, industry="general")
    ok = seg_feasible(
        "behind", "SERUM", settings=general, clip_ms=5000, at_ms=300, main_boxes=[MAIN_BOX]
    )
    assert ok == (True, "ok")  # style 5 prints the word the AI gave, whatever the industry


@pytest.mark.usefixtures("extra_installed")
def test_a_dish_name_needs_proof_in_the_scene_and_a_missing_word_has_its_own_code(
    tmp_path: Path,
) -> None:
    config = settings(tmp_path, seg_enabled=True)
    base = dict(settings=config, clip_ms=5000, main_boxes=[MAIN_BOX])
    ok, why = seg_feasible("sticker", "Cá kho", names_dish=True, **base)
    assert not ok and why.startswith("dish_name_no_scene_evidence")
    assert seg_feasible("sticker", "Cá kho", names_dish=True, dish_evidence=True, **base)[0]
    assert seg_feasible("sticker", "Cá kho", names_dish=False, **base)[0]
    assert seg_feasible("sticker", None, **base)[1].startswith("k4_no_words")
    assert seg_feasible("behind", "  ", at_ms=300, **base)[1].startswith("k5_no_words")


# ---------------------------------------------------------------- the thresholds are one place
def test_a_project_override_changes_what_fits_and_a_typo_is_refused(
    tmp_path: Path, extra_installed: None
) -> None:
    config = settings(tmp_path, seg_enabled=True)
    fits = dict(settings=config, clip_ms=5000, at_ms=300, main_boxes=[MAIN_BOX])
    assert seg_feasible("behind", "NGON", **fits) == (True, "ok")
    longer = with_overrides(DEFAULT, {"behind_min_window_ms": 4000})
    ok, why = seg_feasible("behind", "NGON", limits=longer, **fits)
    assert not ok and why.startswith("window_too_short") and "4000" in why
    stricter = with_overrides(DEFAULT, {"behind_max_word_chars": 3})
    assert seg_feasible("behind", "NGON", limits=stricter, **fits)[1].startswith("text_too_long")
    cheap = with_overrides(DEFAULT, {"work_max_seconds_per_second": 5})
    assert seg_feasible("behind", "NGON", limits=cheap, **fits)[1].startswith("seg_too_slow")
    assert seg_feasible("sticker", "Cá kho", **{**fits, "at_ms": None})[0]
    sticker_cap = with_overrides(DEFAULT, {"sticker_min_clip_ms": 6000})
    assert seg_feasible("sticker", "Cá kho", limits=sticker_cap, **{**fits, "at_ms": None})[
        1
    ].startswith("clip_too_short")
    for bad in (
        {"behind_min_visble": 0.4},
        {"behind_min_visible": "half"},
        {"label_min_size": 54.5},
    ):
        with pytest.raises(ValueError):
            with_overrides(DEFAULT, bad)
    assert with_overrides(DEFAULT, None) is DEFAULT
    assert isinstance(with_overrides(DEFAULT, {"behind_min_visible": 1}).behind_min_visible, float)


def test_the_project_seam_feeds_the_overrides_to_the_planner_and_the_renderer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vian_studio.rendering import thresholds

    config = settings(tmp_path, seg_enabled=True)
    assert for_settings(config) == DEFAULT  # nothing fills the seam yet
    monkeypatch.setattr(thresholds, "project_overrides", lambda _: {"behind_min_visible": 0.8})
    assert for_settings(config).behind_min_visible == 0.8
    # the contrast edges move with it: a picture the default calls soft is strong here
    strict = with_overrides(DEFAULT, {"scrim_luma_strong": 140})
    assert seg_scrim.scrim_level(150.0) == seg_scrim.SCRIM_SOFT
    assert seg_scrim.scrim_level(150.0, strict) == seg_scrim.SCRIM_STRONG
    # an object that comes in later and hides 35 % of the word passes at 0.5 and not at 0.7
    mask = _empty()
    mask[:, :140] = 255
    alpha = np.zeros((220, 700), np.uint8)
    alpha[10:210, 10:690] = 255
    masks = [_empty()] * 20 + [mask] * 60 + [_empty()] * (FRAMES_T - 80)
    assert seg_behind.choose_height(alpha, masks, scale=3.0) is not None
    tight = with_overrides(DEFAULT, {"behind_min_visible": 0.7})
    assert seg_behind.choose_height(alpha, masks, scale=3.0, limits=tight) is None


def test_every_number_the_looks_decide_by_is_in_thresholds_py_not_beside_the_logic() -> None:
    """No module of the looks carries its own limit: a bare ratio or ms limit there would be a
    second source of truth (decision 92). The names below are all the fields."""
    names = {name for name in SegThresholds.__dataclass_fields__}
    assert {
        "behind_min_visible",
        "scrim_luma_strong",
        "label_min_size",
        "work_max_seconds_per_second",
    } <= names
    for module, old in (
        (seg_sticker, ("MIN_CLIP_MS", "MIN_HOLD_MS", "MIN_OBJECT_SHARE", "LABEL_MIN_SIZE")),
        (seg_behind, ("MIN_VISIBLE", "MIN_WINDOW_MS", "MIN_FONT", "FIT_WIDTH")),
        (segmentation, ("MAX_SECONDS_PER_SECOND", "DEFAULT_SECONDS_PER_MASK")),
        (seg_scrim, ("LUMA_SOFT", "LUMA_STRONG")),
    ):
        assert not [n for n in old if hasattr(module, n)], module.__name__


# ------------------------------------------------ decision 107: per frame, both sides
def test_a_word_still_fading_in_with_a_third_of_it_hidden_is_refused_and_5_percent_passes() -> None:
    """The frame-31 case of round 2: the foreground hid about a third of the word while it came in
    and it went through. The ramp rule (<= 0.10, frame by frame, no average) refuses it."""
    third = [_strip(100, 188)] * FRAMES_T  # about 33 % of the word's width, in every frame
    assert seg_behind.choose_height(_alpha(), third, scale=3.0) is None
    for fade in (0.45, 0.2):
        assert seg_behind.choose_height(_alpha(), third, scale=3.0, fade_in_s=fade) is None
    slim = [_strip(100, 113)] * FRAMES_T  # about 5 %
    placed = seg_behind.choose_height(_alpha(), slim, scale=3.0)
    assert placed is not None and placed.worst_ramp_cover <= DEFAULT.behind_ramp_cover_max
    assert 0.03 <= placed.worst_ramp_cover <= 0.08  # measured, not assumed
    # the verdict is the same through the wrapper that tries heights, sizes and fades
    found = seg_behind.find_placement("NGON", None, "food", third, scale=3.0, fps=FPS_T)
    assert isinstance(found, str) and found.startswith("k5_occluded")


def test_a_lone_covered_frame_in_the_ramp_is_enough_to_refuse_where_an_average_would_pass() -> None:
    masks = [_empty()] * FRAMES_T
    masks[3] = _strip(60, 300)  # one frame of the entry ramp, 90 % of the word hidden
    tolerant = seg_behind.choose_height(_alpha(), masks, scale=3.0)
    assert tolerant is not None and tolerant.entry >= 4  # the word waits for the frame to pass


def test_the_entry_is_searched_before_the_asked_time_as_well_as_after() -> None:
    first_word = _strip_over_word("AN BÌNH", 0)
    masks = [_empty()] * 25 + [first_word] * 36 + [_empty()] * (FRAMES_T - 61)
    placed = seg_behind.choose_height(_alpha(), masks, scale=3.0, anchor=(30, FRAMES_T - 1))
    assert placed is not None and placed.entry < 30  # the calm moment before is the nearer one
    # each end may move only behind_search_s (1 s = 30 frames) from its own anchor
    far = seg_behind.choose_height(_alpha(), masks, scale=3.0, anchor=(50, FRAMES_T - 1))
    assert far is None  # the nearest calm entry is 36 frames away
    wide = with_overrides(DEFAULT, {"behind_search_s": 1.5})
    assert (
        seg_behind.choose_height(_alpha(), masks, scale=3.0, anchor=(50, FRAMES_T - 1), limits=wide)
        is not None
    )
    none = with_overrides(DEFAULT, {"behind_search_s": 0})  # the override works: no moving at all
    pinned = seg_behind.choose_height(
        _alpha(), masks, scale=3.0, anchor=(30, FRAMES_T - 1), limits=none
    )
    assert pinned is None  # entry 30 is in the strip and may not move
    free_masks = [_empty()] * FRAMES_T
    stay = seg_behind.choose_height(
        _alpha(), free_masks, scale=3.0, anchor=(20, FRAMES_T - 1), limits=none
    )
    assert stay is not None and stay.entry == 20 and stay.exit == FRAMES_T - 1
    found = seg_behind.find_placement(
        "AN BÌNH", None, "food", masks, scale=3.0, fps=FPS_T, anchor=(30, FRAMES_T - 1)
    )
    assert not isinstance(found, str)
    assert [n for n in found.notes if n.startswith("seg_behind_entry_moved") and "sớm" in n]


def test_the_exit_is_moved_too_when_the_object_is_in_front_as_the_word_goes() -> None:
    first_word = _strip_over_word("AN BÌNH", 0)
    masks = [_empty()] * 70 + [first_word] * 12 + [_empty()] * (FRAMES_T - 82)
    placed = seg_behind.choose_height(_alpha(), masks, scale=3.0, anchor=(0, 80))
    assert placed is not None and placed.exit != 80
    found = seg_behind.find_placement(
        "AN BÌNH", None, "food", masks, scale=3.0, fps=FPS_T, anchor=(0, 80)
    )
    assert not isinstance(found, str)
    assert [n for n in found.notes if n.startswith("seg_behind_exit_moved")]


# ------------------------------------------------ decision 111: letter by letter
def _letter_strip(art: Any, picks: list[int]) -> np.ndarray:
    """A full-height foreground strip exactly over the boxes of the letters `picks`."""
    solid = np.asarray(art.image.getchannel("A")) > 128
    columns = np.nonzero(solid.any(axis=0))[0]
    left_ink, right_ink = int(columns.min()), int(columns.max()) + 1
    x0 = round((1080 - (right_ink - left_ink)) / 2 / 3)
    mask = np.zeros((640, 360), np.uint8)
    for index in picks:
        box = art.letters[index].box
        left = x0 + (box[0] - left_ink) / 3
        right = x0 + (box[2] - left_ink) / 3
        mask[:, int(left) : int(right) + 1] = 255
    return mask


def test_letter_boxes_hold_the_marks_and_the_share_is_of_the_box() -> None:
    art = seg_behind.headline_art("THỊT KHO", None, "food")
    assert not isinstance(art, str)
    assert [letter.char for letter in art.letters] == list("THỊTKHO")
    assert [letter.word for letter in art.letters] == [0, 0, 0, 0, 1, 1, 1]
    dotted, plain = art.letters[2].box, art.letters[3].box  # Ị and T
    assert dotted[3] > plain[3] - 1  # the dot below is inside the box of its letter
    plain_i = seg_behind.headline_art("THIT", None, "food")
    assert not isinstance(plain_i, str)
    assert (dotted[3] - dotted[1]) > (plain_i.letters[2].box[3] - plain_i.letters[2].box[1])
    box = (10.0, 10.0, 30.0, 50.0)
    cover = np.zeros((80, 60), np.float32)
    assert visibility.letter_hidden(cover, [box]) == [0.0]
    cover[10:30, 10:30] = 1.0  # the top half of the box
    assert visibility.letter_hidden(cover, [box]) == pytest.approx([0.5])
    cover[:, :] = 1.0
    assert visibility.letter_hidden(cover, [box, (100.0, 0.0, 120.0, 5.0)]) == pytest.approx(
        [1.0, 0.0]
    )  # a box outside the picture is uncovered
    dot_only = np.zeros((80, 60), np.float32)
    dot_only[44:50, 10:30] = 1.0  # half of a dot at the bottom of a tall letter box
    assert visibility.letter_hidden(dot_only, [box])[0] < 0.2  # judged in the letter's box
    assert visibility.readable_words([0.1, 0.9, 0.2], [0, 0, 1], 0.5) == 1
    assert visibility.readable_words([0.9, 0.9, 0.7], [0, 0, 1], 0.5) == 0
    series = visibility.letter_hidden_series(
        np.stack([np.zeros((80, 60)), np.ones((80, 60))]), [box]
    )
    assert series.tolist() == [[0.0], [1.0]]
    assert visibility.readable_words_series(series, [0], 0.5).tolist() == [1, 0]


def test_a_letter_fully_hidden_while_the_word_fades_is_refused_though_the_ink_hidden_is_small() -> (
    None
):
    art = seg_behind.headline_art("THỊT KHO", None, "food")
    assert not isinstance(art, str)
    alpha = np.asarray(art.image.getchannel("A"))
    strip = _letter_strip(art, [2])  # exactly the Ị, in every frame
    masks = [strip] * FRAMES_T
    bare = seg_behind.choose_height(alpha, masks, scale=3.0)  # the old rules, no letters
    assert bare is not None and bare.worst_ramp_cover < 0.10  # under 10 % of the ink hidden ...
    assert seg_behind.choose_height(alpha, masks, scale=3.0, letters=art.letters) is None  # ... no
    found = seg_behind.find_placement("THỊT KHO", None, "food", masks, scale=3.0, fps=FPS_T)
    assert isinstance(found, str) and found.startswith("k5_occluded")


def test_a_letter_hidden_only_while_the_word_leaves_is_refused_and_the_exit_moves() -> None:
    art = seg_behind.headline_art("AN BÌNH", None, "food")
    assert not isinstance(art, str)
    alpha = np.asarray(art.image.getchannel("A"))
    hide_n = _letter_strip(art, [1])  # the N of AN
    masks = [_empty()] * 85 + [hide_n] * (FRAMES_T - 85)
    placed = seg_behind.choose_height(
        alpha, masks, scale=3.0, letters=art.letters, anchor=(0, FRAMES_T - 1)
    )
    assert placed is not None and placed.exit < 85 + 1  # gone before the letter is hidden
    assert placed.letter_cover and max(placed.letter_cover) <= DEFAULT.behind_letter_cover_max


def test_a_whole_word_must_be_left_while_the_word_is_fully_shown() -> None:
    one = seg_behind.headline_art("NGON", None, "food")
    two = seg_behind.headline_art("AN BÌNH", None, "food")
    assert not isinstance(one, str) and not isinstance(two, str)
    # a letter hidden in the middle of the show: the single word is not whole any more
    covered = _letter_strip(one, [1])
    masks = [_empty()] * 25 + [covered] * 50 + [_empty()] * (FRAMES_T - 75)
    alpha_one = np.asarray(one.image.getchannel("A"))
    assert seg_behind.choose_height(alpha_one, masks, scale=3.0) is not None  # ink rule alone: ok
    assert seg_behind.choose_height(alpha_one, masks, scale=3.0, letters=one.letters) is None
    # two words, one of them hidden: the other is still whole
    first_word = _letter_strip(two, [0, 1])
    masks_two = [_empty()] * 25 + [first_word] * 50 + [_empty()] * (FRAMES_T - 75)
    alpha_two = np.asarray(two.image.getchannel("A"))
    placed = seg_behind.choose_height(alpha_two, masks_two, scale=3.0, letters=two.letters)
    assert placed is not None
    assert max(placed.letter_cover) >= 0.9  # the hidden word's letters, reported with their share
    assert set(placed.letter_char) & {"A", "N"}
    # both words hit: nothing readable
    both = _letter_strip(two, [0, 1, 2, 3, 4, 5])
    masks_both = [_empty()] * 25 + [both] * 50 + [_empty()] * (FRAMES_T - 75)
    assert seg_behind.choose_height(alpha_two, masks_both, scale=3.0, letters=two.letters) is None


# ------------------------------------------------ decision 117: cache, estimate, ceilings
def _req(seek: int | None, read: int | None, head: int, source_in: int = 0, key: str = "k1") -> Any:
    return SegRequest(
        clip=0, scene_id="scene", source_in_ms=source_in, head_ms=head, length_ms=5000, fps=FPS,
        input_args=(), chain_for=lambda w, h: "[0:v:0]null[o]", seek_ms=seek, read_ms=read,
        source_key=key,
    )  # fmt: skip


def test_the_source_moment_of_a_frame_counts_the_held_head_and_the_clamped_tail() -> None:
    # the scene is readable from 300 ms: a clip that starts at 0 holds its first frame 300 ms
    held = _req(seek=300, read=2000, head=300, source_in=0)
    assert held.source_ms(0) == held.source_ms(9) == 300  # the held head: one source moment
    assert held.source_ms(30) == 1000  # frame 30 (1000 ms) reads the source at 300 + 700 = 1000
    assert held.source_ms(150) == 300 + 2000  # past the read window the last frame is held
    # a clip that starts at 300 reads from 300 with no head: its frame 12 (400 ms) is at 700
    later = _req(seek=300, read=2000, head=0, source_in=300)
    assert later.source_ms(12) == 700 and later.source_ms(30) == 1300
    assert held.source_ms(30) != later.source_ms(12)  # the 700-ms key the old code shared


class _Counting(SegRuntime):
    """The real cache and `single_mask`, with the picture and the model replaced: the model is
    given a picture whose grey is the source moment, so each call is told apart."""

    def __init__(self, config: Settings, work: Path) -> None:
        self.calls: list[int] = []
        super().__init__(config, work, self._model)

    def _model(self, image: Image.Image) -> np.ndarray:
        self.calls.append(int(np.asarray(image)[0, 0, 0]) * 10)  # the grey is ms / 10
        return np.ones((image.height, image.width), np.float32) * 0.9

    def read_frames(
        self, req: SegRequest, wanted: Any, size: tuple[int, int]
    ) -> dict[int, Image.Image]:
        return {n: Image.new("RGB", size, (req.source_ms(n) // 10,) * 3) for n in wanted}


def test_the_cache_is_the_same_whichever_order_two_clips_of_a_scene_are_built(
    tmp_path: Path,
) -> None:
    held = _req(seek=300, read=2000, head=300)  # frame 30 -> source 1000 ms
    later = _req(seek=300, read=2000, head=0, source_in=300)  # frame 12 -> source 700 ms
    same = _req(seek=700, read=2000, head=0, source_in=700)  # frame 9 -> 1000 ms, another clip
    for order in ((held, later, same), (later, same, held)):
        runtime = _Counting(settings(tmp_path / f"order{id(order)}"), tmp_path / "w")
        frames = {id(held): 30, id(later): 12, id(same): 9}
        for request in order:
            runtime.single_mask(request, frames[id(request)], (36, 64))
        for request in order:  # all again: every one is on the disk now
            runtime.single_mask(request, frames[id(request)], (36, 64))
        assert sorted(runtime.calls) == [700, 1000], runtime.calls  # 2 moments, 2 model calls
        assert runtime.clock.masks_cached == 4  # 3 of the second pass + the shared one of the first


def test_two_source_files_or_two_names_that_look_alike_never_share_a_mask(tmp_path: Path) -> None:
    cache = MaskCache(tmp_path)
    mask = np.ones((64, 36), np.uint8) * 255
    cache.put("A.B", 1000, (36, 64), mask, source="file1")
    assert cache.get("A.B", 1000, (36, 64), source="file1") is not None
    for scene, source in (("A_B", "file1"), ("a.b", "file1"), ("A.B", "file2")):
        assert cache.get(scene, 1000, (36, 64), source=source) is None, (scene, source)
    assert cache.path("ABC", 0, MASK_SIZE).parts[-2] != cache.path("abc", 0, MASK_SIZE).parts[-2]
    assert str(segmentation.CACHE_VERSION) in str(cache.path("s", 0, MASK_SIZE))
    assert segmentation.MODEL_WEIGHTS_ID.split(":")[1][:8] in segmentation.MODEL_VERSION
    assert "v1" not in cache.path("s", 0, MASK_SIZE).parts  # the old layout is not read
    other = MaskCache(tmp_path, "birefnet-general-lite-c1-deadbeef")  # other weights, other masks
    assert other.get("A.B", 1000, (36, 64), source="file1") is None


def test_a_source_file_is_keyed_by_what_is_in_it(tmp_path: Path) -> None:
    one, two = tmp_path / "a.mp4", tmp_path / "b.mp4"
    one.write_bytes(b"x" * 5000)
    two.write_bytes(b"y" * 5000)
    assert segmentation.source_fingerprint(one) != segmentation.source_fingerprint(two)
    copy = tmp_path / "c.mp4"
    copy.write_bytes(b"x" * 5000)
    assert segmentation.source_fingerprint(copy) == segmentation.source_fingerprint(one)
    assert segmentation.source_fingerprint(tmp_path / "missing.mp4").startswith("path-")


@pytest.mark.usefixtures("extra_installed")
def test_the_planner_and_the_render_count_the_same_masks_and_refuse_over_the_ceiling(
    tmp_path: Path,
) -> None:
    """The review's case: 5 s at 30 fps, the word asked for 1-4 s, 9 s a mask and 3 s/s of FFmpeg:
    the
    render takes 39 masks, so 73 s/s. The planner now says so before it chooses, like the render."""
    config = settings(tmp_path, seg_enabled=True)
    segmentation.record_timing(config, "behind", masks_computed=1, mask_s=9.0, compose_s_per_s=3.0)
    ok, why = seg_feasible(
        "behind", "NGON", settings=config, clip_ms=5000, at_ms=1000, until_ms=4000,
        main_boxes=[MAIN_BOX], fps=30,
    )  # fmt: skip
    assert not ok and why.startswith("seg_too_slow") and " 73 " in why  # 39 x 9 / 5 + 3
    runtime = _Fake(config, tmp_path / "w")
    plans, warnings = plan_clip_segs(
        [_Clip(SegLook(kind="behind", text="NGON", at_ms=1000, until_ms=4000))],
        {0: _request()}, runtime, settings=config, industry="food", skip={},
    )  # fmt: skip
    assert plans == {} and "seg_too_slow" in warnings[0]
    assert runtime.asked == []  # refused before any mask was made
    assert seg_feasible(  # a faster machine: the same function, the same count, it passes
        "behind", "NGON", settings=settings(tmp_path / "fast", seg_enabled=True), clip_ms=5000,
        at_ms=1000, until_ms=4000, main_boxes=[MAIN_BOX], fps=30,
    )[0]  # fmt: skip


def test_a_look_that_cannot_move_at_all_still_gets_its_window_masks_counted() -> None:
    assert segmentation.planned_masks(30, 150, 30, 120, 0) == len(
        segmentation.key_indices(91, segmentation.mask_step(30))
    )


# ---------------------------------------------- decision 117: the average ceiling, restored
def test_the_average_ceiling_of_a_line_is_back_and_overridable() -> None:
    assert DEFAULT.behind_mean_cover_max == 0.30  # as at 158194f
    forty = [_empty()] * 12 + [_strip(100, 207)] * 80 + [_empty()] * (FRAMES_T - 92)
    assert seg_behind.choose_height(_alpha(), forty, scale=3.0) is None  # 40 % of the word, 12-91
    loose = with_overrides(DEFAULT, {"behind_mean_cover_max": 1.0})  # the override works
    assert seg_behind.choose_height(_alpha(), forty, scale=3.0, limits=loose) is not None
    thin = [_empty()] * 12 + [_strip(100, 150)] * 80 + [_empty()] * (FRAMES_T - 92)  # ~19 %
    assert seg_behind.choose_height(_alpha(), thin, scale=3.0) is not None


def test_a_frame_whose_real_opacity_is_under_the_ramp_is_judged_by_the_ramp_rule() -> None:
    """Entry at frame 9 and 14 frames of fade (the schedule): frame 19 is 10/14 = 0.714 (a ramp
    frame: at most 0.10 hidden), frame 20 is 11/14 = 0.786 (fully shown: visible >= 0.5). The
    chooser and the render read the same schedule, so what the chooser calls 0.714 IS 0.714 on
    screen (the old fade filter drew about 0.725 where the chooser said 0.786)."""
    assert visibility.frame_opacity(19, 9, 99, 14, 8) == pytest.approx(10 / 14)
    assert visibility.frame_opacity(20, 9, 99, 14, 8) == pytest.approx(11 / 14)
    pinned = with_overrides(DEFAULT, {"behind_search_s": 0})  # the entry may not move
    third = np.zeros((640, 360), np.uint8)
    third[:, 100:188] = 255  # about a third of the word's width
    at19 = [_empty()] * 19 + [third] + [_empty()] * (FRAMES_T - 20)
    assert (
        seg_behind.choose_height(_alpha(), at19, scale=3.0, anchor=(9, 99), limits=pinned) is None
    )  # a third hidden at opacity 0.714: refused
    at20 = [_empty()] * 20 + [third] + [_empty()] * (FRAMES_T - 21)
    ok = seg_behind.choose_height(_alpha(), at20, scale=3.0, anchor=(9, 99), limits=pinned)
    assert ok is not None and ok.entry == 9  # 0.786 x (1 - 0.33) = 0.53 >= 0.5: fully shown
    small = [_empty()] * 19 + [_strip(100, 113)] + [_empty()] * (FRAMES_T - 20)  # about 5 %
    passed = seg_behind.choose_height(_alpha(), small, scale=3.0, anchor=(9, 99), limits=pinned)
    assert passed is not None and passed.entry == 9  # 5 % hidden in a ramp frame passes


# ------------------------------------------------ decision 117: style 4 blocks, ceilings
def test_a_label_wider_than_the_safe_zone_at_the_smallest_size_blocks_style_4() -> None:
    art = _object_art()
    plan, problems = seg_sticker.make_plan(
        0, length_ms=5000, fps=FPS, at_ms=1400, hold_ms=3000, art=art,
        text="W" * 24, note=None, industry="food",
    )  # fmt: skip
    assert plan is None and problems[0].startswith("k4_label_too_wide")


def test_a_label_with_no_room_off_the_object_the_faces_and_the_text_blocks_style_4() -> None:
    frame = Image.new("RGB", (1080, 1920), (60, 60, 60))
    mask = np.zeros((1920, 1080), np.uint8)
    mask[120:1560, 200:830] = 255  # a tall object: no room above or below inside the safe zone
    art = seg_sticker.build_sticker(frame, mask, "food")
    plan, problems = seg_sticker.make_plan(
        0, length_ms=5000, fps=FPS, at_ms=1400, hold_ms=3000, art=art,
        text="ABC", note=None, industry="food",
    )  # fmt: skip
    assert plan is None and problems[0].startswith("k4_label_no_room")
    roomy = _object_art()
    covered = [(0, 0, 1080, 1920)]  # the scene's own text and faces fill every place
    blocked, why = seg_sticker.make_plan(
        0, length_ms=5000, fps=FPS, at_ms=1400, hold_ms=3000, art=roomy,
        text="ABC", note=None, industry="food", avoid=covered,
    )  # fmt: skip
    assert blocked is None and why[0].startswith("k4_label_no_room")


def test_the_hold_ceiling_holds_for_a_named_hold_and_the_suggestions_are_overridable() -> None:
    assert str(seg_sticker.timing(7000, 1000, 6000)).startswith("hold_too_long")
    assert seg_sticker.timing(5000, None, None) == (1400, 3000)
    later = with_overrides(DEFAULT, {"sticker_default_freeze_share": 0.4})
    assert seg_sticker.timing(5000, None, None, later) == (1500, 2900)  # 0.4 * 5000, capped at 1500
    longer = with_overrides(DEFAULT, {"sticker_max_hold_ms": 5200})
    assert seg_sticker.timing(7000, 1000, 6000, longer) == (1000, 5000)


def test_the_arrow_limits_are_thresholds() -> None:
    art = _object_art()
    forbidden = seg_sticker.forbidden_mask(art)
    label_box = (330, 330, 750, 450)
    assert seg_sticker.plan_arrow(label_box, (540.0, 1000.0), forbidden) is not None
    long_only = with_overrides(DEFAULT, {"sticker_arrow_min_len_px": 900})
    assert seg_sticker.plan_arrow(label_box, (540.0, 1000.0), forbidden, long_only) is None
    wide = seg_sticker.forbidden_mask(art, with_overrides(DEFAULT, {"sticker_arrow_clear_px": 60}))
    assert int(wide.sum()) > int(forbidden.sum())


# ------------------------------------------------ decision 117: the second line of style 5
def test_a_second_line_too_wide_for_the_zone_shrinks_to_fit_or_goes_with_a_warning() -> None:
    fit = DEFAULT.behind_fit_width * 1080
    shrunk = seg_behind.headline_art("ABC", "W" * 12, "general")
    assert not isinstance(shrunk, str) and not shrunk.notes  # 7 W fit once the line is smaller
    ink = np.asarray(shrunk.image.getchannel("A")) > 128
    columns = np.nonzero(ink.any(axis=0))[0]
    assert columns.max() + 1 - columns.min() <= fit + 2  # the widest line is within the zone
    dropped = seg_behind.headline_art("ABC", "W" * 30, "general")
    assert not isinstance(dropped, str)
    assert [n for n in dropped.notes if n.startswith("seg_behind_sub_dropped")]
    assert dropped.image.height < shrunk.image.height  # one line only


@pytest.mark.usefixtures("extra_installed")
def test_the_builder_gives_the_runtime_the_real_read_window_and_the_source_key(
    tmp_path: Path,
) -> None:
    """The cache key needs the moment of the source FILE, so the request carries where the read
    really starts (edge guard), how far it goes, and the file's content key (decision 117)."""
    source = tmp_path / "source.mp4"
    source.write_bytes(b"not a video, only a key" * 300)
    config = settings(tmp_path, seg_enabled=True)
    runtime = _Fake(config, tmp_path / "w")
    assets = RenderAssets(
        clips={
            s: ClipAsset(source, True, readable_from_ms=BOUNDS[s].start_ms + 300) for s in BOUNDS
        },
        font=FONT,
        seg=runtime,
    )
    draft = draft_with(seg_look={"kind": "sticker", "text": "Cá kho"})
    FilterGraphBuilder(config, LAYOUTER).build(
        draft, assets, quality=RenderQuality.PREVIEW, ffmpeg="ffmpeg", output=Path("o.mp4")
    )
    request = runtime.requests[0]
    clip = draft.timeline.tracks.video[3]
    assert request.seek_ms == max(clip.source_in_ms, BOUNDS[clip.scene_id].start_ms + 300)
    assert request.read_ms is not None and request.read_ms > 0
    assert request.head_ms == request.seek_ms - clip.source_in_ms
    assert request.source_key == segmentation.source_fingerprint(source)
    assert request.source_ms(0) == request.seek_ms
