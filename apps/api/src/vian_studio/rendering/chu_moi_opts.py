"""Constants of the "chu moi" text looks (B1 and B1b of the chu-moi-studio round): m1 mixed fonts,
m2 word stack with a hand-drawn stroke, m6 gradient title with glints, m7 arc, m8 scattered words,
m9 fly-in with motion blur, m12 picture in a cloud.

This module holds only data (no Pillow, no ffmpeg), so the schema, the renderer and the planner can
all import it without a cycle:

- the look ids and the options that change a picture (`ChuMoiOpts`: industry, alignment, scrim,
  dark ink), which `text_looks.LookRequest` carries and puts in its cache key;
- the safe zone of these looks only (the studio-wide `SAFE_ZONE` is not touched);
- the timing rules (hold at least HOLD_MIN_MS, soft exit of FADE_OUT_MS) and the limits on the
  text (`TEXT_LIMITS`: words and letters). There is no table of conditions on the scene: whether a
  scene can have a look is measured on the clip (room for the real ink outside the hard boxes,
  `chu_moi_place.scene_problem` / `placement_problem`), with the numbers in `thresholds.py`.
"""

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from vian_studio.rendering.thresholds import DEFAULT_THRESHOLDS

# The ids are letters + the demo's number ("kieu 7" = "m7"): they cannot clash with the studio's
# 1-31 and 16b/16c, and `formats.LookId` lists them.
M1, M2, M6, M7, M8, M9, M12 = "m1", "m2", "m6", "m7", "m8", "m9", "m12"
CHU_MOI_LOOKS: tuple[str, ...] = (M1, M2, M6, M7, M8, M9, M12)
# m12 (a cloud with its own cream body) takes no scrim. m8's words are spread over the frame, so a
# scrim measured under the whole block would darken it all: each word has its own patch, level
# measured on that word's picture (`ChuMoiOpts.scrims`: a halo, never a patch).
NO_SCRIM_LOOKS: frozenset[str] = frozenset({M12})
PER_WORD_SCRIM_LOOKS: frozenset[str] = frozenset({M8})
SCRIM_LOOKS: frozenset[str] = frozenset(CHU_MOI_LOOKS) - NO_SCRIM_LOOKS
# a cooking vessel is a hard box for the new looks (round 1 of B1b: text sat on a wok)
HARD_EXTRA_LABELS: tuple[str, ...] = ("wok",)

INDUSTRY_FOOD = "food"
INDUSTRY_GENERAL = "general"
INDUSTRIES: tuple[str, ...] = (INDUSTRY_FOOD, INDUSTRY_GENERAL)
DEFAULT_INDUSTRY = INDUSTRY_FOOD

# ---- the safe zone of the new looks (the 1080x1920 frame) --------------------------------------
ZONE_LEFT, ZONE_RIGHT, ZONE_TOP, ZONE_BOTTOM = 60, 1020, 200, 1500
AVOID_PAD_PX = 22  # room between the ink of a text (marks included) and a box it keeps off

# ---- timing (milliseconds) ---------------------------------------------------------------------
HOLD_MIN_MS = 1200  # the text stands still and readable at least this long after it came in
FADE_OUT_MS = 300  # the soft exit: 0.25-0.35 s (the design d2)
EXIT_DRIFT_PX = 12  # it also sinks this far while it fades (design: 10-16 px)

# ---- the arc of m7 -----------------------------------------------------------------------------
ARC_MIN_CHARS, ARC_MAX_CHARS = 8, 16  # letters, spaces not counted
ARC_MAX_DEG = 105.0  # the text spans at most this angle of its circle
ARC_SPAN_DEG = 90.0  # the angle the drawing aims at; the planner picks the size that gives it
# Which box is a round thing is NOT decided here: the detector words of the project carry a role
# ("round", B0c ROUND_KEYS, written by the AI for the project); `round_objects` takes the labels
# that have that role as a parameter or reads `role` on the box. No label is fixed in the code.

# ---- what m7 asks of the camera (B1 round 2, decision 47) --------------------------------
# The arc hugs a round object found on ONE keyframe, so it only keeps hugging it while the shot
# stays put. GUESSES (phỏng đoán, B6 đo lại trên >= 10 cảnh): measured on the 821 scenes of the
# library copy that have a round object, the sum of `cut_profile.camera` over the first 3 s is
# under 30 frame px in about a third of them, the median is 64 px.
CAMERA_PROXY_TO_FRAME = 10.0  # cut_profile.camera is in px of the 108 px wide proxy; 1080 / 108
M7_MAX_CAMERA_DRIFT_PX = DEFAULT_THRESHOLDS.m7_max_camera_drift_px  # frame px it may travel
M7_MAX_PAN_MS = DEFAULT_THRESHOLDS.m7_max_pan_ms  # a "camera" segment (a pan) may cover this much

# ---- m1 size floor (decision 60) ----------------------------------------------------------
# Same share of the demo size as m2's floor (72 / 92 = 0.78): the demo of kieu 1 is 128 px, and the
# round 2 picture of m1 at 88 px (0.69x) was a headline that reads as a caption. Below this the look
# is refused (`m1_min_size`), the text is never shrunk to fit. A guess, B6 measures it again.
M1_MIN_SIZE_PX = DEFAULT_THRESHOLDS.m1_min_size_px

# ---- m2 size floor (decision 48) ---------------------------------------------------------
# A stack that only fits a corner at 0.65x (60 px) was read as small and hidden by the subtitle
# (round 1, KHÔNG ĐẠT): below this the look is refused, the text is never shrunk to fit.
M2_MIN_SIZE_PX = (
    DEFAULT_THRESHOLDS.m2_min_size_px
)  # about 0.78 of the demo size (92 px); a guess, B6 measures it again

# ---- stable codes of what blocks a look (decision 49) ------------------------------------
# Every reason that a planner (`plan_look`, `feasible_*`) or the layout (`look_text`) gives for not
# using a chu-moi look starts with one of these, then ": " and the words (Vietnamese). The code is
# what a warning, a test or the web matches on; the words may change. The renderer prints the
# reason of the layout in its `text_look_skipped: overlay N is drawn as plain text: <code>: ...`.
BLOCK_NOT_A_LOOK = "chu_moi_not_a_look"
BLOCK_TEXT_EMPTY = "chu_moi_text_empty"
BLOCK_TEXT_WORDS = "chu_moi_text_words"
BLOCK_TEXT_CHARS = "chu_moi_text_chars"
BLOCK_M7_LETTERS = "m7_text_letters"
BLOCK_SCENE_SHORT = "chu_moi_scene_short"
BLOCK_REGIONS_UNKNOWN = "chu_moi_regions_unknown"
BLOCK_NO_ROOM = "chu_moi_no_room"
BLOCK_M1_MIN_SIZE = "m1_min_size"
BLOCK_M2_MIN_SIZE = "m2_min_size"
BLOCK_M7_NO_ROUND = "m7_no_round_object"
BLOCK_M7_SIZE = "m7_size_range"
BLOCK_M7_SPAN = "m7_arc_span"
BLOCK_M7_ZONE = "m7_arc_zone"
BLOCK_M7_HITS = "m7_arc_hits_box"
BLOCK_M7_CAMERA = "m7_camera_moves"
BLOCK_M7_CAMERA_UNKNOWN = "m7_camera_unknown"
BLOCK_TURNED = "chu_moi_turned"
BLOCK_TOO_BIG = "chu_moi_too_big"
BLOCK_M6_MIN_SIZE = "m6_min_size"
BLOCK_M8_PHRASE = "m8_phrase"
BLOCK_M12_NO_INSET = "m12_no_inset"
BLOCK_M12_INSET = "m12_inset_unusable"
BLOCK_M12_MIN_SIZE = "m12_min_size"
BLOCK_M6_NO_WORDS = "m6_no_words"
BLOCK_M8_NO_WORDS = "m8_no_words"
BLOCK_M8_MIN_SIZE = "m8_min_size"
BLOCK_M8_MIN_WORDS = "m8_min_words"
BLOCK_CAMERA_MOVES = "chu_moi_camera_moves"
BLOCK_MOTION_UNKNOWN = "chu_moi_motion_unknown"
BLOCK_NO_DISH = "chu_moi_no_dish"  # food industry: no dish in the track of the window (m8)
BLOCK_MOTION_CUT = "chu_moi_motion_cut"  # a cut of the clip inside the words' window (m8, round 8)
BLOCK_BOX_TOO_BIG = "chu_moi_box_too_big"  # a warning: the box is thrown away, the look goes on
BLOCK_CONTRAST_LOW = "chu_moi_contrast_low"
BLOCK_OVERLAY_SHORT = "chu_moi_overlay_short"
BLOCK_SOURCE_TEXT_UNKNOWN = "chu_moi_source_text_unknown"
BLOCK_HITS_BOX = "chu_moi_hits_box"
BLOCK_CODES: tuple[str, ...] = (
    BLOCK_NOT_A_LOOK, BLOCK_TEXT_EMPTY, BLOCK_TEXT_WORDS, BLOCK_TEXT_CHARS, BLOCK_M7_LETTERS,
    BLOCK_SCENE_SHORT, BLOCK_REGIONS_UNKNOWN, BLOCK_NO_ROOM, BLOCK_M1_MIN_SIZE,
    BLOCK_M2_MIN_SIZE, BLOCK_M7_NO_ROUND, BLOCK_M7_SIZE, BLOCK_M7_SPAN, BLOCK_M7_ZONE,
    BLOCK_M7_HITS, BLOCK_M7_CAMERA,
    BLOCK_M7_CAMERA_UNKNOWN, BLOCK_TURNED, BLOCK_TOO_BIG, BLOCK_M6_MIN_SIZE, BLOCK_M8_PHRASE,
    BLOCK_M12_NO_INSET, BLOCK_M12_INSET, BLOCK_M12_MIN_SIZE, BLOCK_M6_NO_WORDS,
    BLOCK_M8_NO_WORDS, BLOCK_M8_MIN_SIZE, BLOCK_M8_MIN_WORDS, BLOCK_CAMERA_MOVES,
    BLOCK_MOTION_UNKNOWN, BLOCK_MOTION_CUT, BLOCK_NO_DISH, BLOCK_BOX_TOO_BIG, BLOCK_CONTRAST_LOW,
    BLOCK_OVERLAY_SHORT, BLOCK_SOURCE_TEXT_UNKNOWN, BLOCK_HITS_BOX,
)  # fmt: skip


def blocked(code: str, reason: str) -> str:
    """A reason with its stable code in front: `code: reason`."""
    if code not in BLOCK_CODES:
        raise ValueError(f"unknown block code {code!r}")
    return f"{code}: {reason}"


def block_code(reason: str) -> str | None:
    """The code a reason starts with (None: it has none)."""
    code, sep, _ = reason.partition(": ")
    return code if sep and code in BLOCK_CODES else None


# ---- m6 (gradient title with glints, B1b) ---------------------------------------------------
# The floor is the same share of the demo size as m1/m2 (150 / 200 = 0.75): a title that only fits
# smaller is refused (`m6_min_size`), never shrunk. A guess, B6 measures it again.
M6_MIN_SIZE_PX = DEFAULT_THRESHOLDS.m6_min_size_px
M6_STAR_TOP_PX = 180  # a glint's top tip stays under this line of the frame (design, cham3a)
M6_GLOSS_AT_MS, M6_GLOSS_MS = 1200, 800  # the diagonal sheen over the title (the demo: 1.2-2.0 s)

# ---- m8 (words scattered round the main thing, B1b) ----------------------------------------------
M8_STEP_MS = 450  # a new word comes this often
M8_MAX_INSTANCES = 12  # at most this many words are drawn over a scene (a phrase may come twice)
M8_LIFE_MS = 1800  # a word lives this long (pop in, rise, fade)
M8_MAX_WORDS, M8_MIN_WORDS = 8, DEFAULT_THRESHOLDS.m8_min_words
M8_MIN_FONT_PX = DEFAULT_THRESHOLDS.m8_min_font_px
M8_HAND_FACTOR = 1.15  # Dancing Script reads small: its size is this much bigger than the bold's
M8_MIN_LIFE_MS = DEFAULT_THRESHOLDS.m8_min_life_ms  # design: 3-6 s
M8_MIN_SCALE = DEFAULT_THRESHOLDS.m8_min_scale
M8_PHRASE_MAX_CHARS = 14
M8_PHRASE_MAX_WORDS = 3
M8_RISE_MAX_PX = 55  # the most a word climbs while it lives: its envelope grows by this at the top
PLACEMENT_ROUNDING_PX = (
    1.5  # a placement is stored as fractions (4 decimals) and the layout floors it
)
M8_DROPPED_WORD_COST = 400.0  # what a word that no halo can make readable costs the planner
M8_SOFT_PENALTY = 1000.0  # what a word's whole area over a soft box costs the planner (px of cost)
# There is NO built-in set of cries, in any industry: the words are a parameter (a comma list in the
# overlay's text) that the planner / the AI fills in (B5); the code only checks them (count, length,
# size floor).

# ---- m12 (a picture of another thing in a thought cloud, B1b) ------------------------------------
M12_MIN_SCALE_PX = DEFAULT_THRESHOLDS.m12_min_scale_px
M12_MIN_LIFE_MS = DEFAULT_THRESHOLDS.m12_min_life_ms
M12_INSET_MIN_LUMA = DEFAULT_THRESHOLDS.m12_inset_min_luma
M12_CLOUD_FADE_IN_MS = 110  # the cloud is opaque after this (design: 0.10-0.12 s)

# ---- the blur of m9 ----------------------------------------------------------------------------
M9_BLUR_K = (
    3,
    8,
    18,
    40,
    90,
)  # half widths (px) of the horizontally blurred copies, mild to strong


@dataclass(frozen=True)
class ChuMoiOpts:
    """What besides the text changes the picture of a chu-moi look (part of its cache key).

    - industry: "food" (the house fonts and colours of the demos) or "general" (Be Vietnam Pro Bold
      and SemiBold, the silver palette of the design);
    - align: "left" or "right" (m2 flushes its words to the free corner), "center" for the rest;
    - scrim: 0 none, 1 soft, 2 strong: a soft dark patch under the text (`text_scrim`);
    - dark: dark ink (#1C2230) for a bright picture, where a scrim would look dirty (m1, m2, m9);
    - scrims: m8 only, the halo level (0 to 3: the outline and the soft shadow that follow the
      strokes, no patch) of each word by its slot, measured on the word's own picture over the
      frames it shows on (`text_looks_chu_moi_b.m8_halo_gains`);
    - dropped: m8 only, the slots of the words that no halo level makes readable: not drawn;
    - inset: the file of the picture m12 shows in its cloud (a keyframe of another dish); its bytes
      are part of the cache key. Empty for every other look.
    """

    industry: str = DEFAULT_INDUSTRY
    align: str = "center"
    scrim: int = 0
    dark: bool = False
    inset: str = ""
    scrims: tuple[int, ...] = ()
    dropped: tuple[int, ...] = ()

    def validate(self) -> None:
        if self.industry not in INDUSTRIES:
            raise ValueError(f"unknown industry {self.industry!r} (industries: {INDUSTRIES})")
        if self.align not in ("left", "right", "center"):
            raise ValueError(f"unknown alignment {self.align!r}")
        if self.scrim not in (0, 1, 2):
            raise ValueError("scrim is 0 (none), 1 (soft) or 2 (strong)")
        if len(self.scrims) > M8_MAX_WORDS or any(v not in (0, 1, 2, 3) for v in self.scrims):
            raise ValueError("scrims: at most one level (0 to 3) per word of m8")
        if len(self.dropped) > M8_MAX_WORDS or any(not 0 <= v < M8_MAX_WORDS for v in self.dropped):
            raise ValueError("dropped: slots of m8 (0 to the number of words - 1)")

    def key_fields(self) -> list[object]:
        fields: list[object] = [self.industry, self.align, self.scrim, self.dark]
        if self.inset:  # a new field: the key of a request without it stays as it was
            fields.append(inset_digest(self.inset))
        if any(self.scrims):
            fields.append(list(self.scrims))
        if self.dropped:
            fields.append(["dropped", *sorted(self.dropped)])
        return fields


@lru_cache(maxsize=64)
def _digest(path: str, mtime_ns: int, size: int) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inset_digest(path: str) -> str:
    """The sha256 of the file of an inset picture (read again when the file changes)."""
    stat = Path(path).stat()
    return _digest(path, stat.st_mtime_ns, stat.st_size)


# How much text each look takes (words, letters): a limit on the text, not a condition on the scene.
# (max_words, max_chars); m8 counts phrases of a comma list (`chu_moi_place_b.m8_text_problem`) and
# m12 does not draw its text. No table says which scene suits which look: the AI decides (B5).
TEXT_LIMITS: dict[str, tuple[int, int]] = {
    M1: (6, 30),
    M2: (5, 26),
    M6: (5, 24),
    M7: (4, ARC_MAX_CHARS + 3),
    M8: (M8_MAX_WORDS * M8_PHRASE_MAX_WORDS, 120),
    M9: (3, 18),
    M12: (20, 120),
}
