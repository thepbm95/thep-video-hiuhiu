"""Style 5 of the new text looks: the word sits BEHIND the dish. The word is drawn under the
picture's foreground: the clip is cut into a front layer (the dish, the chopsticks, the hand) by a
per-frame mask and laid over the word, so that the food passes in front of the letters (the
approved demo script, made general).

The mask costs: it is only made for the frames the word is on screen (rendering/segmentation.py:
every few frames through the model, the rest carried along the picture's optical flow) and kept on
the disk by scene and moment. Where the word sits is chosen by measuring: for each height in the
safe zone, how much of the word the foreground hides over the window; the height that hides the
most while every frame still shows at least behind_min_visible of it (thresholds.py) wins
(decision 52b). If no height keeps the word readable the look is not drawn (k5_occluded).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from vian_studio.media.ffmpeg import IMAGE_INPUT_ARGS, SAFE_INPUT_ARGS
from vian_studio.rendering import seg_text
from vian_studio.rendering.seg_text import REF_W, SAFE_Y
from vian_studio.rendering.thresholds import DEFAULT, SegThresholds
from vian_studio.rendering.visibility import (
    frame_opacity,
    ink_weights,
    letter_hidden_series,
    opacity_schedule,
    readable_words_series,
)

STYLE_ID = "behind"

MAX_FONTS = (
    190,
    250,
    320,
)  # a short word may grow to these when the first size is covered too much
SUB_MIN_FONT = 40  # px: the second line shrinks to fit the width down to this, then goes
SUB_RATIO = 0.52  # the second line is this share of the headline's size
LINE_GAP = 0.10  # of the headline's size

FADE_IN_S = DEFAULT.behind_fade_in_s  # the default; a plan carries the one it was judged with
FADE_OUT_S = 0.25
SLIDE_PX = 44
STEP_PX = 24  # heights tried, in reference pixels
DEFAULT_ON_MS = 250
DEFAULT_MAX_WINDOW_MS = 3600
TAIL_GUARD_MS = 300


def word_problem(
    text: str | None, sub: str | None = None, limits: SegThresholds = DEFAULT
) -> str | None:
    if text is None or not text.strip():
        return "k5_no_words: thiếu chữ để đặt sau vật (planner/AI phải đưa vào, code không tự đặt)"
    clean = seg_text.normalise(text)
    if len(clean) > limits.behind_max_word_chars:
        return f"text_too_long: chữ quá {limits.behind_max_word_chars} ký tự"
    if sub is not None and len(seg_text.normalise(sub)) > limits.behind_max_sub_chars:
        return f"text_too_long: dòng phụ quá {limits.behind_max_sub_chars} ký tự"
    return None


def window(
    length_ms: int, at_ms: int | None, until_ms: int | None, limits: SegThresholds = DEFAULT
) -> tuple[int, int] | str:
    """(on, off) ms of the word, or why not (code first)."""
    on = DEFAULT_ON_MS if at_ms is None else at_ms
    off = (
        until_ms
        if until_ms is not None
        else min(on + DEFAULT_MAX_WINDOW_MS, length_ms - TAIL_GUARD_MS)
    )
    if off > length_ms:
        return f"window_past_clip: chữ hết lúc {off} ms, clip chỉ dài {length_ms} ms"
    if off - on < limits.behind_min_window_ms:
        return (
            f"window_too_short: chữ hiện {off - on} ms, "
            f"cần ít nhất {limits.behind_min_window_ms} ms"
        )
    return on, off


@dataclass(frozen=True)
class Letter:
    char: str
    box: tuple[float, float, float, float]  # in the pixels of the block's picture, marks included
    word: int  # the word of the block it belongs to (both lines, counted in reading order)


@dataclass(frozen=True)
class BlockArt:
    image: Image.Image
    letters: tuple[Letter, ...]
    notes: tuple[str, ...] = ()  # e.g. the second line was dropped because it did not fit


def headline_art(
    text: str,
    sub: str | None,
    industry: str | None,
    *,
    max_font: int = MAX_FONTS[0],
    limits: SegThresholds = DEFAULT,
) -> BlockArt | str:
    """The word (and its second line) as one picture with the box of each of its letters, or why
    not. Upper case; the size is as big as the width allows, up to `max_font`."""
    word = seg_text.normalise(text).upper()
    fit = limits.behind_fit_width * REF_W
    size = seg_text.fit_headline_size(word, industry, round(fit), max_font, limits.behind_min_font)
    if seg_text.headline_width(word, industry, size) > fit + 2:
        return f"text_too_long: chữ không vừa bề rộng ở cỡ tối thiểu {limits.behind_min_font}"
    lines = [(word, size, seg_text.headline_sprite(word, industry, size))]
    notes: list[str] = []
    if sub:
        sub_word = seg_text.normalise(sub).upper()
        wanted = max(SUB_MIN_FONT, round(size * SUB_RATIO))
        sub_size = seg_text.fit_headline_size(sub_word, industry, round(fit), wanted, SUB_MIN_FONT)
        if seg_text.headline_width(sub_word, industry, sub_size) > fit + 2:
            notes.append(  # at the smallest size the second line is still wider than the zone
                "seg_behind_sub_dropped: dòng phụ không vừa bề rộng vùng an toàn ở cỡ tối thiểu"
            )
        else:
            lines.append(
                (sub_word, sub_size, seg_text.headline_sprite(sub_word, industry, sub_size))
            )
    gap = round(size * LINE_GAP)
    width = max(sprite.width for _, _, sprite in lines)
    height = sum(sprite.height for _, _, sprite in lines) + gap * (len(lines) - 1)
    block = lines[0][2] if len(lines) == 1 else Image.new("RGBA", (width, height))
    letters: list[Letter] = []
    top, word_number = 0, 0
    for line, line_size, sprite in lines:
        left = (width - sprite.width) // 2
        if len(lines) > 1:
            block.alpha_composite(sprite, dest=(left, top))
        numbers: list[int] = []
        for char in line:
            if char == " ":
                word_number += 1
            else:
                numbers.append(word_number)
        word_number += 1
        boxes = seg_text.headline_letter_boxes(line, industry, line_size)
        for (char, (x0, y0, x1, y1)), number in zip(boxes, numbers, strict=True):
            letters.append(Letter(char, (x0 + left, y0 + top, x1 + left, y1 + top), number))
        top += sprite.height + gap
    return BlockArt(block, tuple(letters), tuple(notes))


def headline_block(
    text: str,
    sub: str | None,
    industry: str | None,
    *,
    max_font: int = MAX_FONTS[0],
    limits: SegThresholds = DEFAULT,
) -> Image.Image | str:
    """The picture of `headline_art`, or why not."""
    art = headline_art(text, sub, industry, max_font=max_font, limits=limits)
    return art if isinstance(art, str) else art.image


@dataclass(frozen=True)
class Placement:
    top: int  # reference px
    mean_cover: float  # mean share of the word hidden over the frames where it is fully shown
    worst_visible: float  # least visible_share of any frame at or above the ramp opacity
    worst_ramp_cover: float  # most of the word hidden in any frame of a ramp (the in / out fade)
    visible: tuple[float, ...]  # visible_share of every frame from entry to exit (visibility.py)
    cover: tuple[float, ...]  # share of the word's ink the foreground hides at each of them
    ramp: tuple[bool, ...]  # the frame is in a ramp: opacity under behind_judged_from_opacity
    entry: int  # the frame (of the masks given) the word starts to come in at
    exit: int  # the frame it is gone at
    fade_in_s: float = FADE_IN_S
    fade_in_frames: int = 0  # the ramps in frames: what the schedule and the measure both use
    fade_out_frames: int = 0
    letter_cover: tuple[float, ...] = ()  # the most covered letter's share of its box, per frame
    letter_char: tuple[str, ...] = ()  # ... and which letter it is
    words_whole: tuple[
        int, ...
    ] = ()  # how many words are whole (no letter over the cap), per frame


COVER_TARGET = 0.2  # among the heights that pass, the foreground should cover about this much
MARK_SHARE = 0.25  # a band of ink shorter than this share of the tallest is a mark, not a line
BAND_GAP_PX = 6
TOLERANCE = 1e-4  # float noise: a word at exactly the floor passes


def line_bands(ink: np.ndarray) -> list[tuple[int, int]]:
    """The lines of the word as (first row, end row) of the ink: runs of rows with ink, split
    where a gap of BAND_GAP_PX rows or more has none. A run much shorter than the tallest (a dot
    below, a mark above) is joined to the nearest line, so a hidden mark counts against its line."""
    rows = np.flatnonzero(ink.any(axis=1))
    if len(rows) == 0:
        return []
    runs: list[list[int]] = [[int(rows[0]), int(rows[0]) + 1]]
    for row in rows[1:]:
        if int(row) - runs[-1][1] >= BAND_GAP_PX:
            runs.append([int(row), int(row) + 1])
        else:
            runs[-1][1] = int(row) + 1
    tallest = max(end - start for start, end in runs)
    lines = [run for run in runs if run[1] - run[0] >= MARK_SHARE * tallest]
    for run in runs:
        if run in lines:
            continue
        nearest = min(lines, key=lambda line: min(abs(run[0] - line[1]), abs(run[1] - line[0])))
        nearest[0], nearest[1] = min(nearest[0], run[0]), max(nearest[1], run[1])
    return [(start, end) for start, end in sorted(lines)]


def _by_distance(frames: range, anchor: int) -> list[int]:
    return sorted(frames, key=lambda frame: (abs(frame - anchor), frame))


def choose_height(
    sprite_alpha: np.ndarray,
    masks: Sequence[np.ndarray],
    *,
    scale: float,
    fps: int = 30,
    fade_in_s: float = FADE_IN_S,
    fade_out_s: float = FADE_OUT_S,
    anchor: tuple[int, int] | None = None,
    letters: Sequence[Letter] | None = None,
    limits: SegThresholds = DEFAULT,
) -> Placement | None:
    """Where, and from which frame to which, the word (its alpha picture drawn at 1x) sits best over
    the foreground `masks` (uint8, each `scale` times smaller than the reference frame, one for
    every frame of the search window), or None when no height with an entry and an exit keeps it
    readable. `anchor` is the (entry, exit) frame the caller asked for: the entry and the exit are
    searched on BOTH sides of it, nearest first (decision 107).

    Judged frame by frame, never on an average, with the real alpha of the frame:
    - the ramps (opacity under behind_judged_from_opacity, in and out): the share of the word, at
      its full state, that the foreground hides is at most behind_ramp_cover_max;
    - the rest: visibility.visible_share (opacity x what the foreground leaves) is at least
      behind_min_visible, for the word as a whole and for each of its lines, and at least
      behind_min_readable_words word is whole (no letter of it has more than behind_letter_cover_max
      of its box covered);
    - in the ramps too, no letter (its marks included) has more than behind_letter_cover_max of its
      box covered (decision 111; needs `letters`, the boxes of the block's letters);
    - the word stays on behind_min_window_ms at least.
    Among the heights that pass, the foreground covers about COVER_TARGET on average."""
    if not masks:
        return None
    import cv2

    small_h, small_w = masks[0].shape
    solid = np.asarray(sprite_alpha > 128)
    ys, xs = np.nonzero(solid)
    if len(ys) == 0:
        return None
    top_ink, bottom_ink = int(ys.min()), int(ys.max()) + 1
    left_ink, right_ink = int(xs.min()), int(xs.max()) + 1
    block_h = bottom_ink - top_ink
    crop = (slice(top_ink, bottom_ink), slice(left_ink, right_ink))
    size = (max(1, round((right_ink - left_ink) / scale)), max(1, round(block_h / scale)))
    weights = ink_weights(
        cv2.resize(np.asarray(sprite_alpha, np.float32)[crop], size, interpolation=cv2.INTER_AREA)
    )
    bands = [
        (max(0, round(a / scale)), min(size[1], max(round(b / scale), round(a / scale) + 1)))
        for a, b in line_bands(solid[crop])
    ]
    if not bands or min(float(weights[a:b].sum()) for a, b in bands) <= 0:
        return None
    x0 = round((REF_W - (right_ink - left_ink)) / 2 / scale)
    boxes = [
        (
            (letter.box[0] - left_ink) / scale,
            (letter.box[1] - top_ink) / scale,
            (letter.box[2] - left_ink) / scale,
            (letter.box[3] - top_ink) / scale,
        )
        for letter in letters or ()
    ]
    word_of = [letter.word for letter in letters or ()]
    count = len(masks)
    stack = np.stack([np.asarray(mask, np.uint8) for mask in masks])
    first_anchor, last_anchor = anchor if anchor is not None else (0, count - 1)
    fade_in_frames = max(1, round(fade_in_s * fps))
    fade_out_frames = max(1, round(fade_out_s * fps))
    min_frames = math.ceil(limits.behind_min_window_ms * fps / 1000)
    ramp_at = limits.behind_judged_from_opacity
    floor = limits.behind_min_visible
    reach = round(limits.behind_search_s * fps)  # each end may move this far from its own anchor
    entries = [
        e
        for e in _by_distance(range(0, max(0, count - min_frames)), first_anchor)
        if abs(e - first_anchor) <= reach
    ]

    def search_pairs(
        cut: np.ndarray,
        worst_share: np.ndarray,
        words_ok: np.ndarray,
        line_cuts: np.ndarray,
    ) -> tuple[int, int] | None:
        """The nearest (entry, exit) the ramps and the rest allow at one height, or None."""
        # a frame the word is fully shown in must keep the floor: cut at most 1 - floor
        # (and a whole word must be left in it)
        bad = np.concatenate([[0], np.cumsum((cut > 1.0 - floor + TOLERANCE) | ~words_ok)])
        line_sum = np.concatenate([np.zeros((1, line_cuts.shape[1])), np.cumsum(line_cuts, axis=0)])

        def phase_ok(opacity: float, frame: int) -> bool:
            hidden = float(cut[frame])
            if opacity < ramp_at - TOLERANCE:
                return (
                    hidden <= limits.behind_ramp_cover_max + TOLERANCE
                    and float(worst_share[frame]) <= limits.behind_letter_cover_max + TOLERANCE
                )
            return opacity * (1.0 - hidden) >= floor - TOLERANCE and bool(words_ok[frame])

        entry_ok = {
            e: all(
                phase_ok(frame_opacity(frame, e, far, fade_in_frames, fade_out_frames), frame)
                for frame in range(e, min(count, e + fade_in_frames))
            )
            for e in entries
        }
        exit_ok = {
            x: all(
                phase_ok(frame_opacity(frame, -far, x, fade_in_frames, fade_out_frames), frame)
                for frame in range(x - fade_out_frames, x + 1)
            )
            for x in range(min_frames, count)
        }
        for entry in entries:
            if not entry_ok[entry]:
                continue
            for exit_ in exits_nearest:
                if exit_ < entry + min_frames or not exit_ok[exit_]:
                    continue
                if exit_ - fade_out_frames <= entry + fade_in_frames:
                    continue
                plateau_from, plateau_to = entry + fade_in_frames, exit_ - fade_out_frames
                if bad[plateau_to + 1] - bad[plateau_from] > 0:
                    continue
                # the secondary ceiling: on average no line has more than behind_mean_cover_max
                # of it hidden over the frames the word is fully shown (as at 158194f)
                shown_from, shown_to = entry + ramp_in_frames, exit_ - ramp_out_frames
                if shown_to >= shown_from:
                    mean_hidden = (line_sum[shown_to + 1] - line_sum[shown_from]) / (
                        shown_to - shown_from + 1
                    )
                    if float(mean_hidden.max()) > limits.behind_mean_cover_max + TOLERANCE:
                        continue
                return entry, exit_
        return None

    exits_nearest = [
        x
        for x in _by_distance(range(min_frames, count), last_anchor)
        if abs(x - last_anchor) <= reach
    ]
    ramp_in_frames = math.ceil(
        ramp_at * fade_in_frames - TOLERANCE
    )  # frames under the ramp opacity
    ramp_out_frames = math.ceil(ramp_at * fade_out_frames - TOLERANCE)
    far = 10**9  # an entry (or an exit) judged alone: the other end is far away
    best: Placement | None = None
    best_key = (-1.0, 0.0)
    for top in range(SAFE_Y[0], SAFE_Y[1] - block_h + 1, STEP_PX):
        y0 = round(top / scale)
        y1 = y0 + size[1]
        if y1 > small_h or x0 < 0 or x0 + size[0] > small_w:
            continue
        # per frame: the share of the word (whole, and its worst line) the foreground hides, and,
        # letter by letter, how much of each letter's box is covered (all frames in one pass)
        cover_all = stack[:, y0:y1, x0 : x0 + size[0]].astype(np.float32) / 255.0
        shown = (weights[None] * (1.0 - cover_all)).sum(axis=(1, 2)) / float(weights.sum())
        cut = 1.0 - shown
        line_cuts = np.zeros((count, len(bands)), np.float32)
        for number, (a_, b_) in enumerate(bands):
            line_total = float(weights[a_:b_].sum())
            line_shown = (weights[None, a_:b_] * (1.0 - cover_all[:, a_:b_])).sum(axis=(1, 2))
            line_cuts[:, number] = 1.0 - line_shown / line_total
            cut = np.maximum(cut, line_cuts[:, number])
        cut = cut.astype(np.float32)
        # The letters cost the most to measure: look for a way through without them first, and
        # measure them only for a height that has one (the search is then repeated with them).
        neutral_share = np.zeros(count, np.float32)
        neutral_words = np.ones(count, bool)
        found = search_pairs(cut, neutral_share, neutral_words, line_cuts)
        worst_share, worst_char, words_ok = neutral_share, [""] * count, neutral_words
        words_whole = np.zeros(count, np.int64)
        if found is not None and boxes and letters:
            shares = letter_hidden_series(cover_all, boxes)
            worst_share = shares.max(axis=1)
            worst_char = [letters[int(i)].char for i in shares.argmax(axis=1)]
            words_whole = readable_words_series(shares, word_of, limits.behind_letter_cover_max)
            words_ok = words_whole >= limits.behind_min_readable_words
            found = search_pairs(cut, worst_share, words_ok, line_cuts)
        if found is None:
            continue
        entry, exit_ = found
        opacity = [
            frame_opacity(f, entry, exit_, fade_in_frames, fade_out_frames)
            for f in range(entry, exit_ + 1)
        ]
        hidden = [float(cut[f]) for f in range(entry, exit_ + 1)]
        ramps = tuple(o < ramp_at - TOLERANCE for o in opacity)
        shown = [o * (1.0 - h) for o, h in zip(opacity, hidden, strict=True)]
        full = [i for i, ramp in enumerate(ramps) if not ramp]
        plateau = [i for i, o in enumerate(opacity) if o >= 1.0 - TOLERANCE]
        mean_cover = float(np.mean([hidden[i] for i in plateau])) if plateau else 0.0
        key = (min(mean_cover, COVER_TARGET), -mean_cover)
        if key > best_key:
            best_key = key
            best = Placement(
                top - top_ink,
                mean_cover,
                min(shown[i] for i in full) if full else 0.0,
                max((h for h, r in zip(hidden, ramps, strict=True) if r), default=0.0),
                tuple(shown),
                tuple(hidden),
                ramps,
                entry,
                exit_,
                fade_in_s,
                fade_in_frames,
                fade_out_frames,
                tuple(float(worst_share[f]) for f in range(entry, exit_ + 1)),
                tuple(worst_char[f] for f in range(entry, exit_ + 1)),
                tuple(int(words_whole[f]) for f in range(entry, exit_ + 1)),
            )
    return best


OCCLUDED = (
    "k5_occluded: chữ còn thấy dưới ngưỡng ở ít nhất một khung ở mọi độ cao, cỡ, mốc hiện và "
    "độ dài fade thử, không đặt chữ sau vật"
)


@dataclass(frozen=True)
class Found:
    block: Image.Image
    placement: Placement
    notes: tuple[str, ...]


def find_placement(
    text: str,
    sub: str | None,
    industry: str | None,
    masks: Sequence[np.ndarray],
    *,
    scale: float,
    fps: int = 30,
    anchor: tuple[int, int] | None = None,
    limits: SegThresholds = DEFAULT,
) -> Found | str:
    """The block (word and its second line), its height, entry, exit and fade, notes, or why not
    (k5_occluded or the block's own problem). decision 107: the entry (and exit) is moved,
    on both sides of the asked-for one (`anchor`), to a moment the foreground does not cut the word
    while it fades; if none, the fade is cut to behind_short_fade_s and the search repeated; if
    still none, the look is not chosen. Inside each fade the heights, bigger letters (a short word
    may grow) and the word without its second line are tried."""
    blocked: str | None = None
    fades = (limits.behind_fade_in_s, min(limits.behind_short_fade_s, limits.behind_fade_in_s))
    for fade_in in dict.fromkeys(fades):
        for second in (sub, None) if sub else (None,):
            sizes: list[tuple[int, int]] = []
            for max_font in MAX_FONTS:
                art = headline_art(text, second, industry, max_font=max_font, limits=limits)
                if isinstance(art, str):
                    blocked = blocked or art
                    continue
                block = art.image
                if block.size in sizes:
                    continue
                sizes.append(block.size)
                placed = choose_height(
                    np.asarray(block.getchannel("A")),
                    masks,
                    scale=scale,
                    fps=fps,
                    fade_in_s=fade_in,
                    anchor=anchor,
                    letters=art.letters,
                    limits=limits,
                )
                if placed is not None:
                    notes: list[str] = list(art.notes)
                    if sub and second is None:
                        notes.append(
                            "seg_behind_sub_dropped: vật che dòng phụ ở mọi độ cao, "
                            "chỉ giữ chữ chính"
                        )
                    if fade_in < limits.behind_fade_in_s:
                        notes.append(
                            f"seg_behind_fade_short: fade rút còn {fade_in:g} s để chữ kịp hiện"
                        )
                    if anchor is not None and placed.entry != anchor[0]:
                        moved = (placed.entry - anchor[0]) * 1000 // fps
                        notes.append(
                            f"seg_behind_entry_moved: chữ hiện {'muộn' if moved > 0 else 'sớm'} "
                            f"{abs(moved)} ms để vật không cắt chữ lúc hiện"
                        )
                    if anchor is not None and placed.exit != anchor[1]:
                        moved = (placed.exit - anchor[1]) * 1000 // fps
                        notes.append(
                            f"seg_behind_exit_moved: chữ tắt {'muộn' if moved > 0 else 'sớm'} "
                            f"{abs(moved)} ms để vật không cắt chữ lúc mờ đi"
                        )
                    return Found(block, placed, tuple(notes))
    return blocked or OCCLUDED


def _n(value: float) -> str:
    return f"{value:.6g}"


def _even(value: float) -> int:
    return max(2, int(value / 2) * 2)


@dataclass(frozen=True)
class BehindPlan:
    clip: int
    length_ms: int
    on_ms: int
    off_ms: int
    sprite: Image.Image
    top_left: tuple[int, int]  # reference px; fixed for the whole show (no slide: see below)
    mask_path: Path  # the mask video (FFV1, grey, MASK_SIZE, one frame for every frame of the clip)
    placement: Placement
    first_frame: int = 0  # the clip's frame that placement.visible[0] belongs to
    scrim: Image.Image | None = None  # a dark patch under the word on a bright picture
    scrim_at: tuple[int, int] | None = None
    luma: float | None = None  # the 75th percentile that chose the scrim
    window_start: int = 0  # the clip's frame the placement's frame numbers count from
    track_path: Path | None = None  # the opacity of the word at every frame: schedule(), as video
    kind: str = STYLE_ID
    retimes: bool = False

    def schedule(self, frames: int) -> list[float]:
        """THE schedule: the opacity of the word at each of the clip's `frames`. The chooser
        measured on it (choose_height reads the same `frame_opacity`), the track video is written
        from it and FFmpeg multiplies the word's alpha by that track: no fade is computed by two
        formulas. The word does not slide or change size while it comes in: position and size are
        constant, so the position the chooser measured at is the position drawn
        (decision 117)."""
        placed = self.placement
        return opacity_schedule(
            frames,
            self.window_start,
            placed.entry,
            placed.exit,
            placed.fade_in_frames,
            placed.fade_out_frames,
        )

    def files(self) -> tuple[tuple[str, bytes], ...]:
        named = [(f"seg_word_{self.clip:02d}.png", self.sprite)]
        if self.scrim is not None:
            named.append((f"seg_scrim_{self.clip:02d}.png", self.scrim))
        return tuple((name, seg_text.png_bytes(image)) for name, image in named)

    def inputs(self) -> tuple[tuple[str, ...], ...]:
        pictures = [(*IMAGE_INPUT_ARGS, "-i", f"seg_word_{self.clip:02d}.png")]
        if self.scrim is not None:
            pictures.append((*IMAGE_INPUT_ARGS, "-i", f"seg_scrim_{self.clip:02d}.png"))
        track = [] if self.track_path is None else [(*SAFE_INPUT_ARGS, "-i", str(self.track_path))]
        return ((*SAFE_INPUT_ARGS, "-i", str(self.mask_path)), *pictures, *track)

    def chains(
        self, *, video: str, first_input: int, out: str, fps: int, size: tuple[int, int]
    ) -> list[str]:
        width, height = size
        k = width / REF_W
        tag = f"sb{self.clip}"
        frames = math.ceil(self.length_ms * fps / 1000 - 1e-6) + 1
        track_input = first_input + (3 if self.scrim is not None else 2)

        def layer(source: int, image: Image.Image, label: str) -> str:
            """A picture of the look, its alpha multiplied by the schedule's opacity track."""
            w, h = _even(image.width * k), _even(image.height * k)
            return (
                f"[{source}:v:0]format=rgba,scale={w}:{h}:flags=lanczos,"
                f"loop=loop={frames}:size=1:start=0,trim=end_frame={frames},"
                f"setpts=N/({fps}*TB),fps={fps},split=2[{label}c][{label}b];"
                f"[{label}b]alphaextract[{label}a];"
                f"[{track_input}:v:0]scale={w}:{h}:flags=neighbor,format=gray,fps={fps}[{label}k];"
                f"[{label}a][{label}k]blend=all_mode=multiply:shortest=1,format=gray[{label}m];"
                f"[{label}c][{label}m]alphamerge[{label}]"
            )

        chains = [
            f"[{video}]split=2[{tag}a][{tag}b]",
            f"[{tag}b]format=rgba[{tag}c]",
            f"[{first_input}:v:0]scale={width}:{height}:flags=bilinear,format=gray,fps={fps}[{tag}m]",
            f"[{tag}c][{tag}m]alphamerge[{tag}f]",
            layer(first_input + 1, self.sprite, f"{tag}t"),
        ]
        head = f"{tag}a"
        if self.scrim is not None and self.scrim_at is not None:  # under the word, under the dish
            chains.append(layer(first_input + 2, self.scrim, f"{tag}s"))
            chains.append(
                f"[{head}][{tag}s]overlay=x={_n(self.scrim_at[0] * k)}:y={_n(self.scrim_at[1] * k)}"
                f":format=auto:shortest=1[{tag}u]"
            )
            head = f"{tag}u"
        chains += [
            f"[{head}][{tag}t]overlay=x={_n(self.top_left[0] * k)}"
            f":y={_n(self.top_left[1] * k)}:format=auto:shortest=1[{tag}w]",
            f"[{tag}w][{tag}f]overlay=0:0:format=auto:shortest=1,format=yuv420p,setsar=1[{out}]",
        ]
        return chains


__all__ = [
    "BehindPlan",
    "choose_height",
    "find_placement",
    "headline_block",
    "word_problem",
    "window",
]
