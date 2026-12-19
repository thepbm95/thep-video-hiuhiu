"""The numeric thresholds of the chu-moi looks, in ONE place (decision 90-94).

Every number here is a SAFE DEFAULT, a guess that B6 measures again, not a fact about any clip: the
sizes under which a text is refused (never shrunk to fit), the scene lengths a look needs, the luma
that asks for a scrim, how still the camera must be for an arc that hugs a thing. The checks that
use them are geometric measures taken on the clip when the video is built (room, safe zone,
contrast, camera); no table says which scene suits which look (the AI decides that, B5).

Each check takes an optional `thresholds` argument: a `Thresholds`, or a dict of overrides by field
name (the project knowledge the person approved, B8, will fill it); none gives the defaults. An
unknown name is an error, so a typo cannot silently do nothing.
"""

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import Any

from vian_studio.config import Settings


@dataclass(frozen=True)
class Thresholds:
    # sizes under which a look is refused (px on the 1080 wide frame; the text is never shrunk)
    m1_min_size_px: int = 100  # m1 headline
    m2_min_size_px: int = 72  # m2 word stack
    m6_min_size_px: int = 150  # m6 title (of 200 at the demo's size)
    m8_min_font_px: int = 56  # the smallest word of m8 (design, round 1)
    m12_min_scale_px: int = 75  # m12 cloud, hundredths of the demo's size
    # m8: words and block
    m8_min_words: int = 2  # fewer words: m8 is not chosen
    m8_min_scale: float = 0.6  # the ring of slots shrinks to this and no more (words stay as big)
    # how long the scene must last (ms)
    m8_min_life_ms: int = 3000
    m8_max_life_ms: int = 5000  # the longest overlay m8 is planned for (design: 3-6 s)
    m12_min_life_ms: int = 2800
    # luma (0-255) of the 75th percentile under the text: soft scrim from, strong scrim over
    luma_soft: float = 130.0
    luma_strong: float = 175.0
    # m12: the picture in the cloud must be this bright (luma p75)
    m12_inset_min_luma: float = 80.0
    # m7: the arc hugs a round thing (the "round" role of the detector words): the box's width /
    # height, and the letter size (px) the arc may take to clear it
    m7_round_aspect_min: float = 0.6
    m7_round_aspect_max: float = 1.6
    m7_size_min_px: int = 56
    m7_size_max_px: int = 124
    # a text that stands still (every look but m7): the camera may travel this far (frame px) while
    # it is shown, and it is planned for an overlay at most this long. 250 px: the maintainers
    # raised it from
    # 80 after the 414-scene measure of round 3 (decision 113): a safe default, B8 measures again
    # per library
    still_text_max_drift_px: float = 250.0
    still_window_max_ms: int = 5000
    # when the whole window is refused (the camera moves too far, or no room), the planner tries a
    # shorter one, down to this long (and never under what the look itself needs), sliding it along
    # the scene by `still_window_slide_ms`; it shortens by `still_window_step_ms` each try
    still_window_min_ms: int = 1500
    still_window_step_ms: int = 500
    still_window_slide_ms: int = 1000
    # m8 (and every text that stands still): contrast with what is under a word. The scrim is asked
    # when the word's light minus the light under it (luma p75, 0-255) is under this, and the thin
    # hand font counts as that much darker than it is (its strokes are thin: round 4)
    # (the maintainers approved both, round 5: "safe default, B8 measures again per library")
    min_text_contrast: float = 120.0
    thin_font_luma_penalty: float = 40.0
    # the head of a person is a hard box: the face box grown up by this share of its height (hair,
    # forehead) and sideways by this share of its width on each side (round 5)
    head_up_ratio: float = 0.6
    head_side_ratio: float = 0.15
    # the lowest score of a dish, pot or wok box that a text keeps off (the avoid zone ONLY; round
    # 5: 0.35 -> 0.15, the maintainers approved: a wok scored 0.28 and the words fell on the pan),
    # and the
    # share of the frame that a box may fill before it is thrown away as a detector mistake (a box
    # over most of the frame is "the whole picture", not a thing)
    avoid_min_score: float = 0.15
    big_box_share: float = 0.70
    # the lowest score of a box that proves a dish or a product NAME may be printed on a scene
    # (decision 58, used by B5): a SEPARATE constant, never shared with the avoid zone above
    evidence_min_score: float = 0.35
    # m7: how still the camera must be (frame px the picture may travel, ms of pan)
    m7_max_camera_drift_px: float = 30.0
    m7_max_pan_ms: int = 300


DEFAULT_THRESHOLDS = Thresholds()
_NAMES = {f.name: f.type for f in fields(Thresholds)}


def thresholds_from(overrides: "Mapping[str, float] | Thresholds | None") -> Thresholds:
    """The thresholds to use: the defaults, with `overrides` (a dict by field name) on top."""
    if overrides is None:
        return DEFAULT_THRESHOLDS
    if isinstance(overrides, Thresholds):
        return overrides
    unknown = sorted(set(overrides) - set(_NAMES))
    if unknown:
        raise ValueError(f"unknown threshold(s) {unknown} (known: {sorted(_NAMES)})")
    cast = {
        name: (int if _NAMES[name] in ("int", int) else float)(value)
        for name, value in overrides.items()
    }
    return replace(DEFAULT_THRESHOLDS, **cast)  # type: ignore[arg-type]


# ---- the cut-out looks (styles 4 and 5, lane B3) -----------------------------------------------
# `SegThresholds` is B3's table (names start with sticker_, behind_, scrim_, work_ and so on), kept
# in this one file next to `Thresholds` of the chu-moi looks (lane B1b) when the two lanes merged.
# Same rules: safe defaults, a project may override any of them (`project_overrides`, B8's seam),
# an unknown key or a value of the wrong type is refused. `for_settings` is what seg_looks and the
# renderer read; `thresholds_from` (above) is what the chu-moi looks read.


@dataclass(frozen=True)
class SegThresholds:
    # --- style 4, the time line of the clip (ms from its start)
    sticker_min_clip_ms: int = (
        3400  # with the defaults below, the shortest clip that keeps them all
    )
    sticker_min_live_before_ms: int = 600
    sticker_min_live_after_ms: int = 500
    sticker_min_hold_ms: int = 1800  # a frozen frame a label can be read on
    sticker_max_hold_ms: int = (
        3100  # a CEILING: a hold asked for past it is refused (hold_too_long)
    )
    # suggestions, used only when the caller names no time (never a limit):
    sticker_default_freeze_share: float = 0.28  # the freeze, as a share of the clip ...
    sticker_default_freeze_max_ms: int = 1500  # ... but not later than this
    sticker_default_live_after_ms: int = 600  # live picture left at the end
    # --- style 4, the hand-drawn arrow (a CEILING/floor that is kept: never over the paper)
    sticker_arrow_min_len_px: int = 80  # an arrow shorter than this is left out
    sticker_arrow_clear_px: int = 16  # an arrow ends this far off the paper (grown by the zoom)
    # --- style 4, the object (share of the frame it fills)
    sticker_min_object_share: float = 0.04
    sticker_max_object_share: float = 0.80
    sticker_min_box_share: float = 0.03  # the scene's main box, before any picture is read
    # --- style 4, the words
    sticker_max_label_chars: int = 24
    sticker_max_note_chars: int = 24
    label_min_size: int = 54  # px of the label's font at the 1080-wide frame: below it, refuse
    label_max_width: int = 900  # px: the label shrinks to fit, down to label_min_size
    # --- style 5, the word behind the dish
    behind_max_word_chars: int = 14
    behind_max_sub_chars: int = 18
    behind_min_font: int = 72  # px: a headline smaller than this is refused
    behind_fit_width: float = 0.84  # share of the frame the headline may fill
    behind_min_window_ms: int = 2400  # the word is on screen at least this long
    behind_min_visible: float = 0.5  # every frame shows at least this share of the word's ink
    behind_min_overlap: float = 0.02  # a mean cover under this: the dish never passes in front
    behind_judged_from_opacity: float = 0.75  # under this opacity a frame is in a ramp (in / out)
    behind_mean_cover_max: float = 0.30  # on average no line has more than this hidden while shown
    behind_letter_cover_max: float = 0.5  # no letter, marks included, has more of its box covered
    behind_min_readable_words: int = 1  # whole words (every letter within that) left, fully shown
    behind_fade_in_s: float = 0.45  # the word comes in over this long ...
    behind_short_fade_s: float = 0.2  # ... or over this when no calm moment is found (<= 0.2 s)
    behind_ramp_cover_max: float = 0.10  # while fading in or out (opacity under the next one):
    # the most of the word, at its full state, the foreground may hide, frame by frame, no average
    behind_search_s: float = 1.0  # how far either side of the asked-for times the word may move
    # --- contrast: the 75th percentile of the luma where the word goes (0-255)
    scrim_luma_soft: float = 130.0  # from here a soft dark patch under the word
    scrim_luma_strong: float = 175.0  # over this a strong one
    # --- work (seconds of machine for each second of the clip)
    work_max_seconds_per_second: float = 60.0
    work_default_seconds_per_mask: float = 4.0  # until a render measures this machine
    work_default_compose_s_per_s: float = 3.0  # the FFmpeg part, until a render measures it


DEFAULT = SegThresholds()
_KINDS = {f.name: type(getattr(DEFAULT, f.name)) for f in fields(SegThresholds)}


def with_overrides(base: SegThresholds, overrides: Mapping[str, Any] | None) -> SegThresholds:
    """`base` with the project's own numbers. ValueError for a name that is not a threshold or a
    value of the wrong type (an int may stand for a float; a bool is no number)."""
    if not overrides:
        return base
    changes: dict[str, Any] = {}
    for name, value in overrides.items():
        kind = _KINDS.get(name)
        if kind is None:
            raise ValueError(f"unknown threshold {name!r}")
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"threshold {name!r} must be a number, got {value!r}")
        if kind is int and not float(value).is_integer():
            raise ValueError(f"threshold {name!r} must be a whole number, got {value!r}")
        changes[name] = kind(value)
    return replace(base, **changes)


def project_overrides(settings: Settings) -> Mapping[str, Any] | None:
    """THE SEAM: the thresholds the project's approved knowledge changes (B8 "Kiến thức dự án"),
    or None. Nothing fills it yet: the defaults above stand."""
    return None


def for_settings(settings: Settings) -> SegThresholds:
    """The thresholds of this install: the defaults and the project's overrides on top."""
    return with_overrides(DEFAULT, project_overrides(settings))
