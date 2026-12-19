"""How much of a word a viewer really sees when something in front of it hides part of it.

One measure for every look that puts text behind a foreground (style 5 now, style 13 and any later
one), decision 102:

    visible = sum(text_alpha * opacity * (1 - cover_alpha)) / sum(text_alpha)

- `text_alpha` is the word's own alpha picture (0-1) when it is fully shown (soft edges, outline
  and fill count by their alpha; the faint shadow does not: SHADOW_ALPHA);
- `opacity` is how much of the word is shown at THIS frame (a word that is still fading in is 0.3
  there, however free of the foreground it is);
- `cover_alpha` is the foreground's own alpha at this frame (0-1), not a thresholded shape.

So a word that is half faded in and half covered shows 0.5 * 0.5 = 25 % of itself, and a word that
is fully shown and not covered at all shows 100 %. The measure is taken on the real alpha of the
frame, never on bare geometry.
"""

from collections.abc import Sequence

import numpy as np

SHADOW_ALPHA = 0.15  # an alpha under this is the word's soft shadow, not letters


def ink_weights(alpha: np.ndarray) -> np.ndarray:
    """The word's alpha picture (uint8 0-255 or float 0-1) as weights 0-1, the shadow cut off."""
    values = np.asarray(alpha, dtype=np.float32)
    if values.size and float(values.max()) > 1.0:
        values = values / 255.0
    return np.asarray(np.where(values >= SHADOW_ALPHA, values, 0.0), dtype=np.float32)


def fade_opacity(t: float, on: float, off: float, fade_in: float, fade_out: float) -> float:
    """The opacity (0-1) of a word that fades in from `on` over `fade_in` seconds and out so that
    it is gone at `off` (linear ramps, as FFmpeg's fade). Zero outside [on, off]."""
    if t < on or t > off:
        return 0.0
    rising = 1.0 if fade_in <= 0 else min(1.0, (t - on) / fade_in)
    falling = 1.0 if fade_out <= 0 else min(1.0, (off - t) / fade_out)
    return max(0.0, min(rising, falling))


def visible_share(weights: np.ndarray, cover: np.ndarray, opacity: float = 1.0) -> float:
    """The share (0-1) of the word that shows at one frame. `weights` is ink_weights of the word,
    `cover` the foreground's alpha (0-1, or uint8 0-255) over the same area, `opacity` the
    word's own opacity now. 0 for a word with no ink."""
    total = float(weights.sum())
    if total <= 0.0:
        return 0.0
    front = np.asarray(cover, dtype=np.float32)
    if front.size and float(front.max()) > 1.0:
        front = front / 255.0
    shown = float((weights * (1.0 - np.clip(front, 0.0, 1.0))).sum())
    return max(0.0, min(1.0, opacity * shown / total))


def visibility_series(
    weights: np.ndarray, covers: Sequence[np.ndarray], opacities: Sequence[float]
) -> list[float]:
    """`visible_share` for each frame: `covers[i]` (the foreground's alpha over the word's area)
    and `opacities[i]` (the word's opacity at that frame)."""
    if len(covers) != len(opacities):
        raise ValueError("one opacity for each cover")
    return [visible_share(weights, c, o) for c, o in zip(covers, opacities, strict=True)]


# ---------------------------------------------------------------------- letter by letter
Box = tuple[float, float, float, float]  # left, top, right, bottom, in the pixels of the cover


def letter_hidden(cover: np.ndarray, boxes: Sequence[Box]) -> list[float]:
    """For each letter's BOX, the share (0-1) of the box's area the foreground covers (the mean of
    the cover's alpha inside it; a box part outside the picture counts as uncovered). A letter's
    box includes its marks (the tone mark, the circumflex, the dot below): a hidden mark hides
    part of ITS letter, never of the word at large. decision 111."""
    front = np.asarray(cover, dtype=np.float32)
    if front.size and float(front.max()) > 1.0:
        front = front / 255.0
    height, width = front.shape
    table = np.zeros((height + 1, width + 1), np.float64)
    table[1:, 1:] = front.cumsum(axis=0).cumsum(axis=1)
    shares: list[float] = []
    for left, top, right, bottom in boxes:
        x0, x1 = max(0, round(left)), min(width, round(right))
        y0, y1 = max(0, round(top)), min(height, round(bottom))
        if x1 <= x0 or y1 <= y0:
            shares.append(0.0)
            continue
        covered = table[y1, x1] - table[y0, x1] - table[y1, x0] + table[y0, x0]
        shares.append(float(min(1.0, covered / ((x1 - x0) * (y1 - y0)))))
    return shares


def readable_words(hidden: Sequence[float], words: Sequence[int], limit: float) -> int:
    """How many words are whole: every letter of the word has at most `limit` of its box covered.
    `words[i]` is the word the i-th letter belongs to."""
    if len(hidden) != len(words):
        raise ValueError("one word number for each letter")
    worst: dict[int, float] = {}
    for share, word in zip(hidden, words, strict=True):
        worst[word] = max(worst.get(word, 0.0), share)
    return sum(1 for share in worst.values() if share <= limit)


def letter_hidden_series(covers: np.ndarray, boxes: Sequence[Box]) -> np.ndarray:
    """`letter_hidden` for a whole run of frames at once: `covers` is (frames, height, width), the
    result (frames, letters). The same numbers frame by frame, taken in one pass."""
    front = np.asarray(covers, dtype=np.float32)
    if front.size and float(front.max()) > 1.0:
        front = front / 255.0
    frames, height, width = front.shape
    table = np.zeros((frames, height + 1, width + 1), np.float64)
    table[:, 1:, 1:] = front.cumsum(axis=1).cumsum(axis=2)
    out = np.zeros((frames, len(boxes)), np.float32)
    for index, (left, top, right, bottom) in enumerate(boxes):
        x0, x1 = max(0, round(left)), min(width, round(right))
        y0, y1 = max(0, round(top)), min(height, round(bottom))
        if x1 <= x0 or y1 <= y0:
            continue
        covered = table[:, y1, x1] - table[:, y0, x1] - table[:, y1, x0] + table[:, y0, x0]
        out[:, index] = np.minimum(1.0, covered / ((x1 - x0) * (y1 - y0)))
    return out


def readable_words_series(hidden: np.ndarray, words: Sequence[int], limit: float) -> np.ndarray:
    """`readable_words` for each frame of a (frames, letters) matrix: the whole words per frame."""
    if hidden.shape[1] != len(words):
        raise ValueError("one word number for each letter")
    count = np.zeros(hidden.shape[0], np.int64)
    for word in sorted(set(words)):
        columns = [i for i, w in enumerate(words) if w == word]
        count += (hidden[:, columns].max(axis=1) <= limit).astype(np.int64)
    return count


# ---------------------------------------------------------------------- the one schedule
def frame_opacity(
    frame: int, entry: int, exit_: int, fade_in_frames: int, fade_out_frames: int
) -> float:
    """The opacity (0-1) of a word at frame `frame` when it comes in from frame `entry` over
    `fade_in_frames` frames and is gone at frame `exit_`, going out over `fade_out_frames`
    frames (linear ramps). Zero outside [entry, exit_]. THIS is the schedule: the chooser measures
    on it and the renderer draws it (opacity_schedule), nobody computes the fade twice
    (decision 117)."""
    if frame < entry or frame > exit_:
        return 0.0
    rising = (frame - entry) / max(1, fade_in_frames)
    falling = (exit_ - frame) / max(1, fade_out_frames)
    return float(max(0.0, min(rising, falling, 1.0)))


def opacity_schedule(
    frames: int,
    window_start: int,
    entry: int,
    exit_: int,
    fade_in_frames: int,
    fade_out_frames: int,
) -> list[float]:
    """The opacity of the word at every frame (0..frames-1) of a clip: `entry` and `exit_` count
    from `window_start`, the clip's frame the measured window began at."""
    return [
        frame_opacity(frame - window_start, entry, exit_, fade_in_frames, fade_out_frames)
        for frame in range(frames)
    ]
