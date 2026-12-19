"""The cut-out text looks as the filter graph builder sees them: which clips carry one
(VideoClip.seg_look), whether each can be drawn, and the plans (pictures, inputs, chains) of those
that can. A clip that cannot is drawn as it always was, with a "seg_skipped" warning that says why.

The planner (B5) asks `seg_feasible` with the words, the scene's regions and what the cut profile
says; the renderer asks the same things again with what it has (code seg_*, as for style 3).
"""

import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np
from PIL import Image

from vian_studio.config import Settings
from vian_studio.rendering import seg_behind, seg_scrim, seg_sticker
from vian_studio.rendering.seg_text import REF_H, REF_W
from vian_studio.rendering.segmentation import (
    MASK_SIZE,
    SegRequest,
    SegRuntime,
    planned_masks,
    too_slow,
    unavailable,
)
from vian_studio.rendering.thresholds import SegThresholds, for_settings

logger = logging.getLogger(__name__)

Kind = Literal["sticker", "behind"]
TRACK_SIZE = (16, 16)  # the opacity track: one flat grey frame for each frame of the clip
BoxPx = tuple[int, int, int, int]


def project_words(settings: Settings) -> frozenset[str] | None:
    """The label words of the project's APPROVED knowledge (B8 "Kiến thức dự án"/the catalogue) that
    style 4 may print on a general install, or None while there are none. THE SEAM: B8 fills it.
    A general install has no wording of its own in the code (decision 75-79)."""
    return None


NO_PROJECT_WORDS = (
    "k4_no_project_words: bản chung chưa có từ nhãn đã duyệt của dự án (Kiến thức dự án/danh mục), "
    "kiểu 4 không tự đặt chữ"
)
WORD_NOT_APPROVED = "k4_word_not_approved: nhãn không nằm trong từ đã duyệt của dự án"


def sticker_word_problem(settings: Settings, text: str | None) -> str | None:
    """None for food (the label is the dish the script names) and for a general install whose label
    is one of the approved project words; else the stable code that blocks style 4."""
    if settings.industry != "general":
        return None
    words = project_words(settings)
    if not words:
        return NO_PROJECT_WORDS
    wanted = " ".join((text or "").split()).casefold()
    if wanted not in {" ".join(word.split()).casefold() for word in words}:
        return WORD_NOT_APPROVED
    return None


class SegPlan(Protocol):
    @property
    def clip(self) -> int: ...
    @property
    def kind(self) -> str: ...
    @property
    def retimes(self) -> bool: ...

    def files(self) -> tuple[tuple[str, bytes], ...]: ...
    def inputs(self) -> tuple[tuple[str, ...], ...]: ...
    def chains(
        self, *, video: str, first_input: int, out: str, fps: int, size: tuple[int, int]
    ) -> list[str]: ...


def _box_share(box: BoxPx) -> float:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1]) / (REF_W * REF_H)


def seg_feasible(
    kind: str,
    text: str | None,
    sub: str | None = None,
    *,
    settings: Settings,
    clip_ms: int,
    at_ms: int | None = None,
    until_ms: int | None = None,
    main_boxes: Sequence[BoxPx] | None = None,
    names_dish: bool = False,
    dish_evidence: bool | None = None,
    fps: int = 30,
    limits: SegThresholds | None = None,
) -> tuple[bool, str]:
    """(True, "ok") or (False, "<code>: <why>"): may a scene carry this cut-out look?

    Needs, in this order: the look is on and its extra installed (seg_disabled, seg_extra_missing);
    words that fit; a clip long enough for its time line; the scene's regions known with a main box
    (no_regions when the scene was never scanned, no_main_box when it was and found none); and
    work the machine can do in time (seg_too_slow, from what it measured). The thresholds are
    named constants, not yet calibrated on a blind check."""
    limits = limits if limits is not None else for_settings(settings)
    problem = unavailable(settings)
    if problem is not None:
        return False, problem
    if names_dish and not dish_evidence:  # decision 58: no dish name without proof
        return False, "dish_name_no_scene_evidence: tên món không có bằng chứng ở cảnh này"
    if kind == "sticker":
        problem = sticker_word_problem(settings, text) or seg_sticker.text_problem(
            text, sub, limits
        )
        timed = seg_sticker.timing(clip_ms, at_ms, until_ms, limits)
        masks, span_ms = 1, clip_ms
    elif kind == "behind":
        problem = seg_behind.word_problem(text, sub, limits)
        timed = seg_behind.window(clip_ms, at_ms, until_ms, limits)
        masks = 0
        span_ms = clip_ms
        if not isinstance(timed, str):  # the same count the render makes (planned_masks)
            frames = math.ceil(clip_ms * fps / 1000 - 1e-6)
            first = math.ceil(timed[0] * fps / 1000)
            last = min(math.floor(timed[1] * fps / 1000), frames - 1)
            masks = planned_masks(fps, frames, first, last, round(limits.behind_search_s * fps))
    else:
        return False, f"unknown_kind: kiểu {kind!r}"
    if problem is not None:
        return False, problem
    if isinstance(timed, str):
        return False, timed
    if main_boxes is None:
        return False, "no_regions: cảnh chưa dò vùng (regions)"
    if not main_boxes:
        return False, "no_main_box: cảnh không có hộp vật chính"
    if (
        kind == "sticker"
        and max(_box_share(box) for box in main_boxes) < limits.sticker_min_box_share
    ):
        return False, "object_too_small: vật chính quá nhỏ để làm sticker"
    slow = too_slow(settings, kind, masks=masks, clip_s=span_ms / 1000, limits=limits)
    if slow is not None:
        return False, slow
    return True, "ok"


@dataclass(frozen=True)
class _Prepared:
    plan: SegPlan | None
    why: str | None
    notes: tuple[str, ...] = ()


def _prepare_sticker(
    index: int,
    look: Any,
    req: SegRequest,
    runtime: SegRuntime,
    industry: str | None,
    avoid: Sequence[BoxPx],
) -> _Prepared:
    blocked = sticker_word_problem(runtime.settings, look.text)
    if blocked is not None:
        return _Prepared(None, blocked)
    limits = for_settings(runtime.settings)
    timed = seg_sticker.timing(req.length_ms, look.at_ms, look.until_ms, limits)
    problem = seg_sticker.text_problem(look.text, look.sub, limits)
    if problem is not None:
        return _Prepared(None, problem)
    if isinstance(timed, str):
        return _Prepared(None, timed)
    at_ms, hold_ms = timed
    frame_no = round(at_ms * req.fps / 1000)
    mask, image = runtime.single_mask(req, frame_no, (REF_W, REF_H))
    problem = seg_sticker.object_problem(mask, limits)
    if problem is not None:
        return _Prepared(None, problem)
    art = seg_sticker.build_sticker(image, mask, industry)
    plan, notes = seg_sticker.make_plan(
        index,
        length_ms=req.length_ms,
        fps=req.fps,
        at_ms=at_ms,
        hold_ms=hold_ms,
        art=art,
        text=look.text,
        note=look.sub,
        industry=industry,
        avoid=avoid,
        limits=limits,
    )
    if plan is None:  # the label does not fit or has no room: the look is blocked, with its code
        return _Prepared(None, notes[0])
    return _Prepared(plan, None, tuple(notes))


def _scrim_for(
    req: SegRequest,
    runtime: SegRuntime,
    industry: str | None,
    box: tuple[float, float, float, float],
    first: int,
    last: int,
) -> tuple[Image.Image | None, tuple[int, int] | None, float | None]:
    """The scrim under the word (decision 6): the luma (75th percentile) of the area the
    word covers on three frames of the window, and the patch it asks for. A picture that cannot be
    read is measured as dark: no scrim."""
    spread = [first + round((last - first) * share) for share in (0.15, 0.5, 0.85)]
    try:
        frames = runtime.read_frames(req, spread, (270, 480))
        p75 = seg_scrim.luma_p75([frames[n] for n in spread], box)
    except (OSError, ValueError):
        return None, None, None
    level = seg_scrim.scrim_level(p75, for_settings(runtime.settings))
    if level == seg_scrim.SCRIM_NONE:
        return None, None, p75
    width, height = round(box[2] - box[0]), round(box[3] - box[1])
    picture = seg_scrim.scrim_picture(width, height, industry or "food", level).copy()
    centre = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    return (
        picture,
        (round(centre[0] - picture.width / 2), round(centre[1] - picture.height / 2)),
        p75,
    )


def _prepare_behind(
    index: int, look: Any, req: SegRequest, runtime: SegRuntime, industry: str | None
) -> _Prepared:
    limits = for_settings(runtime.settings)
    problem = seg_behind.word_problem(look.text, look.sub, limits)
    if problem is not None:
        return _Prepared(None, problem)
    timed = seg_behind.window(req.length_ms, look.at_ms, look.until_ms, limits)
    if isinstance(timed, str):
        return _Prepared(None, timed)
    on_ms, off_ms = timed
    first_check = seg_behind.headline_block(look.text, None, industry, limits=limits)
    if isinstance(
        first_check, str
    ):  # a word that cannot be drawn is refused before any mask is made
        return _Prepared(None, first_check)
    first = math.ceil(on_ms * req.fps / 1000)
    last = min(math.floor(off_ms * req.fps / 1000), req.frames - 1)
    if last <= first:
        return _Prepared(None, "window_too_short: không có khung nào trong cửa sổ chữ")
    reach = round(limits.behind_search_s * req.fps)  # the word may move this far either way
    start, end = max(0, first - reach), min(req.frames - 1, last + reach)
    slow = too_slow(
        runtime.settings,
        "behind",
        masks=planned_masks(req.fps, req.frames, first, last, reach),
        clip_s=req.length_ms / 1000,
        limits=limits,
    )
    if slow is not None:  # before any mask is made: the same estimate the planner uses
        return _Prepared(None, slow)
    masks = runtime.window_masks(req, start, end)
    found = seg_behind.find_placement(
        look.text,
        look.sub,
        industry,
        masks.small,
        scale=REF_W / masks.small[0].shape[1],
        fps=req.fps,
        anchor=(first - start, last - start),
        limits=limits,
    )
    if isinstance(found, str):
        return _Prepared(None, found)
    block, placed = found.block, found.placement
    notes: list[str] = list(found.notes)
    if placed.mean_cover < limits.behind_min_overlap:
        notes.append("seg_behind_no_overlap: vật gần như không che chữ, chữ nằm trên ảnh trống")
    ink = np.asarray(block.getchannel("A")) > 128
    ink_x = np.nonzero(ink.any(axis=0))[0]
    ink_y = np.nonzero(ink.any(axis=1))[0]
    left_ink, right_ink = int(ink_x.min()), int(ink_x.max()) + 1
    x = round((REF_W - (right_ink - left_ink)) / 2) - left_ink
    box = (
        float(x + left_ink),
        float(placed.top + ink_y.min()),
        float(x + right_ink),
        float(placed.top + ink_y.max() + 1),
    )
    word_first, word_last = start + placed.entry, start + placed.exit
    scrim, scrim_at, luma = _scrim_for(req, runtime, industry, box, word_first, word_last)
    zero = bytes(MASK_SIZE[0] * MASK_SIZE[1])

    def frames() -> Sequence[bytes]:
        total = req.frames + 1
        return [
            masks.full(i - start).tobytes() if start <= i <= end else zero for i in range(total)
        ]

    path = runtime.work / f"seg_mask_{index:02d}.mkv"
    runtime.write_mask_video(req, path, frames())
    track = runtime.work / f"seg_opacity_{index:02d}.mkv"
    plan = seg_behind.BehindPlan(
        index,
        req.length_ms,
        round(word_first * 1000 / req.fps),  # moved to a calm moment (visibility.py)
        round(word_last * 1000 / req.fps),
        block,
        (x, placed.top),
        path,
        placed,
        first_frame=word_first,
        scrim=scrim,
        scrim_at=scrim_at,
        luma=luma,
        window_start=start,
        track_path=track,
    )
    # the schedule, once: the track FFmpeg multiplies the word by is written from the very
    # opacity the chooser measured on (visibility.frame_opacity)
    flat = [
        bytes([round(opacity * 255)]) * (TRACK_SIZE[0] * TRACK_SIZE[1])
        for opacity in plan.schedule(req.frames + 1)
    ]
    runtime.write_gray_video(req, track, flat, TRACK_SIZE)
    return _Prepared(plan, None, tuple(notes))


def plan_clip_segs(
    clips: Sequence[Any],
    requests: Mapping[int, SegRequest],
    runtime: SegRuntime | None,
    *,
    settings: Settings,
    industry: str | None,
    skip: Mapping[int, str],
    avoid_for: Callable[[int], Sequence[BoxPx]] = lambda _: (),
) -> tuple[dict[int, SegPlan], list[str]]:
    """(the plans by clip index, the warnings) for the clips that carry `seg_look`. A clip the look
    cannot be drawn on is drawn as it always was, with a seg_skipped warning. A timeline without
    the field gives ({}, []) and nothing is read, imported or run."""
    plans: dict[int, SegPlan] = {}
    warnings: list[str] = []
    for index, clip in enumerate(clips):
        look = getattr(clip, "seg_look", None)
        if look is None:
            continue
        why: str | None = skip.get(index) or unavailable(settings)
        if why is None and clip.layout != "single":
            why = "layout: chỉ dùng cho clip một khung"
        if why is None and (runtime is None or index not in requests):
            why = "no_runtime: không có bộ tách nền cho lần dựng này"
        prepared = _Prepared(None, why)
        if why is None and runtime is not None:
            started = time.perf_counter()
            try:
                if look.kind == "sticker":
                    prepared = _prepare_sticker(
                        index, look, requests[index], runtime, industry, avoid_for(index)
                    )
                else:
                    prepared = _prepare_behind(index, look, requests[index], runtime, industry)
            except Exception as exc:  # the model, its download, FFmpeg: the clip is drawn as before
                logger.warning("seg: clip %d: %s", index, exc)
                prepared = _Prepared(None, f"seg_failed: {type(exc).__name__}: {str(exc)[:160]}")
            if prepared.plan is not None:
                runtime.note(
                    index, look.kind, requests[index].length_ms, time.perf_counter() - started
                )
        for note in prepared.notes:
            warnings.append(
                f"{note.split(':', 1)[0]}: clip {index}: {note.split(':', 1)[-1].strip()}"
            )
        if prepared.plan is not None:
            plans[index] = prepared.plan
        elif prepared.why is not None:
            warnings.append(f"seg_skipped: clip {index} is drawn as before: {prepared.why}")
    for message in warnings:
        logger.warning(message)
    return plans, warnings
