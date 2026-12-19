"""Dish, pot, fire and lid regions of a scene (stage B, R1 + R1b + R1c).

What it writes: `scenes.regions` (JSON, see `SceneRegions.to_json`): labelled boxes in fractions of
the frame (x0, y0, x1, y1 with 0,0 top-left) with a confidence, plus the values the 3D effects
need: `dish_center`, the fire (`fire_center`, `fire_strength`, `fire_span_ms`) and the lid
(`lid_open_ms`, `lid_dir`), each with its source. A field with no value is left out of the JSON,
and a scene nobody has analysed keeps SQL NULL.

How (hybrid, R1b):
- an open-vocabulary detector (OWLv2, zero-shot) looks for bowl, plate, pot and wok on the middle
  keyframe. The model is the optional `ml` extra and is only built when
  `Settings.import_regions` is on. It is NOT asked for flame or lid: on real keyframes those boxes
  were wrong almost every time;
- fire comes from colour + flicker on the analysis proxy (scene_motion.detect_fire), no model and
  no box needed: where, how strong and when (first and last flickering frame, ms from scene start);
- the lid comes from the luminance of the pot's mouth, the band along the top of the best pot (or
  wok) box, jumping and staying changed for 3 frames (scene_motion.detect_lid_change).
Whatever cannot be found is left out (None); nothing is guessed.

R1c (after the visual check R2, neon-R2.md):
- boxes under a per-label score floor are dropped (pot 0.30, bowl 0.35, plate 0.35, see
  LABEL_MIN_SCORES for the numbers behind them), up to PER_LABEL boxes per label;
- `dish_center` is the box with the biggest score x sqrt(area), no hard preference for bowls;
- `avoid_boxes` (also `SceneRegions.avoid`): where text must not go = the boxes scoring 0.35 or
  more, without a plate lying on a better bowl or pot;
- steam rule (LID RULE): steam may be suggested on a pot or wok only when its lid was seen coming
  off with enough confidence (`lid_confidence`); otherwise the box is marked `steam_ok: false`. A
  bowl or plate has no lid: `steam_ok: true`. Re-measure when the library has scenes with a lid
  coming off: R1b found none the detector caught, so today almost every pot is `false`.

R1d (people, same pass, the same keyframe):
- two more prompts, "a photo of a face" and "a photo of a person" (PEOPLE_LABELS), kept out of
  `boxes`: faces go to `faces`, persons to `people`, each with its own score floor
  (PEOPLE_MIN_SCORES), and neither can become the `dish_center`;
- `avoid_boxes` (also `SceneRegions.avoid`) now returns the dishes and then the faces;
  `faces_covered_by` says whether a text box covers a face. A person box alone is not avoided: it is
  often an arm or a torso, so nothing says where the head is;

B1b rounds 7-8 (people and the main thing, every moment of a word): the detector above looks at the
MIDDLE keyframe only, so a person who walks through the shot (or a cake that is not a dish label)
was only where that one picture saw them. `people_track` (a list of
`{keyframe, at_ms, faces, people, things}`) holds the faces, persons and things (cake, food, dish,
plate, bowl, pot) of EVERY keyframe and of the frame halfway between each two keyframes (a frame
taken from the clip: `keyframe` is empty, `at_ms` says when), and `track_cuts_ms` the cuts in the
scene (ffmpeg's scene score), both found by `RegionsStage.run_people_track` (the command
`regions_backfill --people-track`; the import pass runs it for a new scene only when the middle
keyframe has a person). An entry with empty lists means "looked at, nothing there". A scene is
tracked when `people_tracked(regions, keyframes, duration_ms)` says so; one that is not was not
looked at, and m8 is NOT feasible on it. m8 reads it (`chu_moi_place_b.track_in_window`); nothing
else does.

R3 (readers, behind `render_region_focus` / `render_text_looks`; see `rendering/region_avoid.py`):
the renderer keeps text off the dishes and faces (padded 8%), uses the dish as the default
`focus` of a zoom and `steam_anchor` as the place steam rises; the overlay editor warns "Có thể che
mặt người" when a text covers a face.

The stage runs after `source_index` inside the same job (indexing.make_source_index_handler), only
when the flag is on, and never fails that job. Scenes are skipped once they hold regions of the
current `regions_version`, so a rerun is cheap. Accuracy is measured on real keyframes
(STATUS-R1b.md) before anyone turns the flag on; nothing here is evidence of it.
"""

import logging
import math
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from importlib import import_module
from pathlib import Path
from typing import Any, NamedTuple, Protocol

from PIL import Image
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, sessionmaker

from vian_studio.config import Settings, resolve_under_data_root
from vian_studio.industry import (
    GENERAL_DEFAULT_MIN_SCORE,
    GENERAL_VERSION_SUFFIX,
    PEOPLE_REGION_KEYS,
    REGION_PROFILES,
    region_label,
)
from vian_studio.intelligence.detector_terms import (
    THRESHOLD_SOURCE_APPROVED,
    THRESHOLD_SOURCE_DEFAULT,
    TermSet,
    approved_thresholds,
    count_pending,
    effective_term_set,
    regions_version_for,
    update_main_warning,
)
from vian_studio.intelligence.eligibility import eligible_scene_clause
from vian_studio.intelligence.protocols import require_package
from vian_studio.intelligence.scene_motion import (
    SOURCE_FIRE,
    SOURCE_LID,
    LidChange,
    MotionAnalysis,
    analyse,
    decode_window,
    mouth_strip,
)
from vian_studio.models import Scene, SourceVideo

logger = logging.getLogger(__name__)

Box = tuple[float, float, float, float]
Point = tuple[float, float]


@dataclass(frozen=True)
class LabelSpec:
    key: str  # stored in the JSON
    vi: str  # shown to people
    prompt: str  # what the model is asked to find


LABELS: tuple[LabelSpec, ...] = (
    LabelSpec("pot", "nồi", "a photo of a pot"),
    LabelSpec("wok", "chảo", "a photo of a wok"),
    LabelSpec("bowl", "bát", "a photo of a bowl"),
    LabelSpec("plate", "đĩa", "a photo of a plate"),
)
# R1d: people, asked in the same pass but kept apart from the dish labels. A face box is where text
# must not cover a person; a person box only says someone is in the frame (no dish comes from it).
PEOPLE_LABELS: tuple[LabelSpec, ...] = (
    LabelSpec("face", "mặt người", "a photo of a face"),
    LabelSpec("person", "người", "a photo of a person"),
)
# B1b round 8: the main thing of a shot is a dish, but also a cake or other food on show; these
# are asked only by the track pass (`RegionsStage.run_people_track`), never by the main pass
THING_LABELS: tuple[LabelSpec, ...] = (
    LabelSpec("cake", "bánh", "a photo of a cake"),
    LabelSpec("food", "đồ ăn", "a photo of food"),
    LabelSpec("dish", "món", "a photo of a dish"),
)
# B1b round 9: a hand or a glove is part of a person, but the person box often leaves it out (a
# gloved hand wrapping food scored no person at all): asked by the track pass only, stored with the
# people, kept off like them
HAND_LABELS: tuple[LabelSpec, ...] = (
    LabelSpec("hand", "bàn tay", "a photo of a hand"),
    LabelSpec("glove", "găng tay", "a photo of a glove"),
)
LABEL_VI = {spec.key: spec.vi for spec in LABELS + PEOPLE_LABELS + THING_LABELS + HAND_LABELS}
PEOPLE_PROMPTS = tuple(spec.prompt for spec in PEOPLE_LABELS)
# what the track pass asks for on each frame: people first, then the things that m8 keeps off
TRACK_THING_KEYS = ("cake", "food", "dish", "plate", "bowl", "pot")
TRACK_PROMPTS = (
    PEOPLE_PROMPTS
    + tuple(spec.prompt for spec in HAND_LABELS)
    + tuple(spec.prompt for spec in THING_LABELS + LABELS if spec.key in TRACK_THING_KEYS)
)
# Floors of a stored hand / glove, read by eye on the 3 keyframes of 509deeef (black gloves) and
# 45 scene keyframes (STATUS round 9): a glove from 0.27 was a glove 15 of 15 times and 0.13-0.19
# still gloves (fragments); a hand from 0.30 was a hand 13 of 15 times (a small red box on a plant
# and on a camera stand were the misses), 0.20-0.30 about 8 of 14, under 0.20 mostly slivers.
HAND_MIN_SCORES: dict[str, float] = {"hand": 0.30, "glove": 0.20}
# the track format: 2 = hands and gloves asked as well. A scene tracked with an older format is
# not tracked (the people of its hands were never looked for)
TRACK_VERSION = 2
# Floors of what is STORED for a thing: the dishes keep the floors measured for them
# (`LABEL_MIN_SCORES`); the new labels (cake, food, dish) have no measured floor, so they take the
# person floor. m8 reads them from `Thresholds.avoid_min_score`, like any dish. A floor of 0.15 for
# all of them was tried (round 8) and put a box on every plate of every far table: 5feb37af, the
# one scene whose words keep off a walker, was refused for want of room. Not adopted.
THING_MIN_SCORES: dict[str, float] = {
    "pot": 0.30, "bowl": 0.35, "plate": 0.35, "cake": 0.25, "food": 0.25, "dish": 0.25,
}  # fmt: skip
TRACK_CUT_SCORE = 0.2  # ffmpeg scene score from which a frame is a cut (2c6f52d4: 0.28 and 0.22)
# a cut that is spread over two frames: two consecutive frames (0.12 s at most apart) whose scores
# add up to this (2c6f52d4 at 4.08 s: 0.200 and 0.129, a cut that the single bar missed by 0.001)
TRACK_CUT_PAIR_SCORE = 0.3
TRACK_CUT_SCORE_FLOOR = 0.1  # frames under this are not even looked at as half of a pair
TRACK_CUT_MERGE_S = 0.3  # cuts closer than this are one cut
# a "cut" this close to the start or the end of the scene is the scene's own boundary (ffmpeg
# scores the first frame of the next shot): not a cut inside the scene
TRACK_CUT_EDGE_S = 0.2
# A general project's person-role words besides face and person (detector_terms.PERSON_TERMS). They
# are laid over the labels above (B0c's wording wins for "hand": "tay", not B1b's "bàn tay").
LABEL_VI.update(
    {
        "hand": "tay",
        "human hand": "tay",
        "head": "đầu",
        "human head": "đầu người",
        "fingers": "ngón tay",
        "wrist": "cổ tay",
    }
)
PROMPT_KEYS = {
    spec.prompt: spec.key for spec in LABELS + PEOPLE_LABELS + THING_LABELS + HAND_LABELS
}
DETECT_PROMPTS = tuple(spec.prompt for spec in LABELS + PEOPLE_LABELS)
# Where the food is: a served dish first, then the vessel it is being cooked in.
_FOOD_PROFILE = REGION_PROFILES["food"]
SERVED_LABELS = _FOOD_PROFILE.served_labels
COOKING_LABELS = _FOOD_PROFILE.cooking_labels

# People floors, measured on 222 keyframes (39-scene set + 183 random, crops by eye, STATUS-R1d.md):
# faces from 0.12 were right 46 of 49 times (34 of 34 from 0.15), 0.10-0.12 only 7 of 12, under 0.10
# 2 of 5; the wrong ones are slivers of a hat, a plant or a crowd. Faces score lower than dishes,
# so they have their own floor under the global one. Persons from 0.25 were real people (arms,
# torsos and far-away guests included, nearly always with no face in the frame) about 9 of 10.
FACE_MIN_SCORE = 0.12
PERSON_MIN_SCORE = 0.25
PEOPLE_MIN_SCORES: dict[str, float] = {"face": FACE_MIN_SCORE, "person": PERSON_MIN_SCORE}
FACE_COVER_SHARE = 0.15  # a text box over this share of a face box "may cover a face"

PER_LABEL = 6  # boxes kept per label (2 lost side dishes on crowded tables, R2)
OVERLAP_IOU = 0.5  # same label above this overlap = the same object
# Score floors per label, on top of Settings.regions_min_score (the higher one wins). A label that
# is not listed only has the global floor.
# Measured on the 40-frame set (anh/R1c, crops by eye): pot >= 0.30 was right 19 of 20 times and
# bowl >= 0.35 nearly always; plate >= 0.35 was right 22 of 34 times (65%), 0.15-0.35 only 22 of 56
# (39%), so plate gets 0.35 as well. Wok has 3 boxes, all under 0.30, 2 of them right and none to
# prove a higher floor: it keeps the global floor (a pot box already covers a wok in most scenes).
LABEL_MIN_SCORES: dict[str, float] = dict(_FOOD_PROFILE.label_min_scores)
AVOID_MIN_SCORE = 0.35  # a box needs this score to keep text off it
# wok boxes were mostly wrong (R2) and flame / lid are not boxes any more
AVOID_LABELS = _FOOD_PROFILE.avoid_labels
PLATE_ON_BETTER_BOX = 0.5  # share of a plate box lying inside a better bowl/pot box = a false plate
# lid_confidence (scene_motion) from which steam on a pot is suggested. Measured on the 1256-scene
# library (STATUS-R1c.md): 13 lid changes found on 294 scenes with a pot or wok box, all 13 wrong by
# eye (hands, trays, people walking through the mouth strip, a camera cut), 8 of them at 0.6 or more
# and only 1 at 0.9 or more; the one real lid lifting known (a382202f) is missed. The confidence
# is therefore not yet evidence: the floor is high on purpose. Re-measure when the library has
# more scenes where a lid comes off.
STEAM_LID_CONFIDENCE = 0.9
LID_LABELS = _FOOD_PROFILE.lid_labels  # vessels that can have a lid on


@dataclass(frozen=True)
class RegionBox:
    label: str
    box: Box
    score: float
    # May steam be suggested on this box (3D effect)? None = nobody decided (older documents).
    steam_ok: bool | None = None

    @property
    def label_vi(self) -> str:
        """The name people read, in the wording of the install's industry (settings)."""
        return self.label_for(None)

    def label_for(self, industry: str | None) -> str:
        """The same name for a given industry (None: read the settings), so a caller that already
        knows the industry does not depend on the settings."""
        return region_label(self.label, LABEL_VI.get(self.label, self.label), industry)

    def to_json(self, industry: str | None = None) -> dict[str, Any]:
        data: dict[str, Any] = {
            "label": self.label,
            "label_vi": self.label_for(industry),
            "box": [round(v, 4) for v in self.box],
            "score": round(self.score, 4),
        }
        if self.steam_ok is not None:
            data["steam_ok"] = self.steam_ok
        return data


@dataclass(frozen=True)
class TrackFrame:
    """What the track pass found on ONE frame of a scene (`SceneRegions.people_track`): a keyframe
    (`keyframe` is its file) or a frame taken from the clip between two keyframes (`keyframe` is
    empty). `at_ms`: when, from the start of the scene."""

    keyframe: str = ""
    at_ms: int | None = None
    faces: tuple[RegionBox, ...] = ()
    people: tuple[RegionBox, ...] = ()
    things: tuple[RegionBox, ...] = ()

    @property
    def key(self) -> str:
        """The name of the point of the scene this frame is (`track_points`)."""
        return self.keyframe or f"@{self.at_ms}"

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {"keyframe": self.keyframe}
        if self.at_ms is not None:
            data["at_ms"] = self.at_ms
        data["faces"] = [box.to_json() for box in self.faces]
        data["people"] = [box.to_json() for box in self.people]
        data["things"] = [box.to_json() for box in self.things]
        return data


@dataclass(frozen=True)
class SceneRegions:
    version: str
    keyframe: str
    boxes: tuple[RegionBox, ...] = ()
    dish_center: Point | None = None
    fire_center: Point | None = None
    fire_strength: float | None = None
    fire_span_ms: tuple[int, int] | None = None
    fire_source: str | None = None
    lid_open_ms: int | None = None
    lid_dir: str | None = None
    lid_source: str | None = None
    lid_confidence: float | None = None  # 0..1 (scene_motion.LidChange.confidence)
    # R1d: faces (where text must not go) and persons (someone is in the frame; where the head is
    # is NOT known, a person box is often only an arm or a torso), both kept out of `boxes`.
    faces: tuple[RegionBox, ...] = ()
    people: tuple[RegionBox, ...] = ()
    # B1b rounds 7-8: what the track pass found on every keyframe and every frame between two of
    # them (empty: not looked at), and where the clip cuts (None: not looked for)
    people_track: tuple[TrackFrame, ...] = ()
    track_cuts_ms: tuple[int, ...] | None = None
    track_version: int | None = None

    @property
    def avoid_dish(self) -> list[Box]:
        """Dish boxes text must stay off (see `avoid_boxes`)."""
        labels = None if GENERAL_VERSION_SUFFIX in self.version else AVOID_LABELS
        return _dish_avoid(self.boxes, avoid_labels=labels)

    @property
    def avoid_faces(self) -> list[Box]:
        """Face boxes text must stay off."""
        return _face_avoid(self.faces)

    @property
    def avoid(self) -> list[Box]:
        """Everything text must stay off: the dishes, then the faces."""
        return self.avoid_dish + self.avoid_faces

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "version": self.version,
            "keyframe": self.keyframe,
            "boxes": [box.to_json() for box in self.boxes],
        }
        if self.dish_center is not None:
            data["dish_center"] = [round(v, 4) for v in self.dish_center]
        if self.fire_center is not None:
            data["fire_center"] = [round(v, 4) for v in self.fire_center]
            data["fire_strength"] = self.fire_strength
            data["fire_span_ms"] = list(self.fire_span_ms) if self.fire_span_ms else None
            data["fire_source"] = self.fire_source
        if self.lid_open_ms is not None:
            data["lid_open_ms"] = self.lid_open_ms
            data["lid_dir"] = self.lid_dir
            data["lid_source"] = self.lid_source
            if self.lid_confidence is not None:
                data["lid_confidence"] = self.lid_confidence
        if self.faces:
            data["faces"] = [box.to_json() for box in self.faces]
        if self.people:
            data["people"] = [box.to_json() for box in self.people]
        if self.people_track:
            data["people_track"] = [entry.to_json() for entry in self.people_track]
        if self.track_cuts_ms is not None:
            data["track_cuts_ms"] = list(self.track_cuts_ms)
        if self.track_version is not None:
            data["track_version"] = self.track_version
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "SceneRegions":
        def point(key: str) -> Point | None:
            value = data.get(key)
            return None if value is None else (float(value[0]), float(value[1]))

        def region_boxes(key: str) -> tuple[RegionBox, ...]:
            return region_boxes_of(data, key)

        def region_boxes_of(source: Mapping[str, Any], key: str) -> tuple[RegionBox, ...]:
            return tuple(
                RegionBox(
                    label=str(item["label"]),
                    box=(
                        float(item["box"][0]),
                        float(item["box"][1]),
                        float(item["box"][2]),
                        float(item["box"][3]),
                    ),
                    score=float(item["score"]),
                    steam_ok=item.get("steam_ok"),
                )
                for item in source.get(key, [])
            )

        def track() -> tuple[TrackFrame, ...]:
            return tuple(
                TrackFrame(
                    keyframe=str(entry.get("keyframe", "")),
                    at_ms=None if entry.get("at_ms") is None else int(entry["at_ms"]),
                    faces=region_boxes_of(entry, "faces"),
                    people=region_boxes_of(entry, "people"),
                    things=region_boxes_of(entry, "things"),
                )
                for entry in data.get("people_track", [])
            )

        cuts = data.get("track_cuts_ms")
        version = data.get("track_version")

        boxes = region_boxes("boxes")
        open_ms = data.get("lid_open_ms")
        span = data.get("fire_span_ms")
        strength = data.get("fire_strength")
        confidence = data.get("lid_confidence")
        return cls(
            version=str(data["version"]),
            keyframe=str(data["keyframe"]),
            boxes=boxes,
            dish_center=point("dish_center"),
            fire_center=point("fire_center"),
            fire_strength=None if strength is None else float(strength),
            fire_span_ms=None if span is None else (int(span[0]), int(span[1])),
            fire_source=data.get("fire_source"),
            lid_open_ms=None if open_ms is None else int(open_ms),
            lid_dir=data.get("lid_dir"),
            lid_source=data.get("lid_source"),
            lid_confidence=None if confidence is None else float(confidence),
            faces=region_boxes("faces"),
            people=region_boxes("people"),
            people_track=track(),
            track_cuts_ms=None if cuts is None else tuple(int(v) for v in cuts),
            track_version=None if version is None else int(version),
        )


# ---------------------------------------------------------------------- pure helpers


def track_points(keyframes: Sequence[str], duration_ms: int) -> list[tuple[str, int]]:
    """The moments of a scene the track pass looks at, in time order, as (key, ms from the start
    of the scene): every keyframe (key = its file; the keyframes are spread evenly from the start
    to the end of the scene, `text_scrim.nearest_keyframes`) and the frame halfway between each two
    of them (key `@<ms>`)."""
    last = len(keyframes) - 1
    times = [
        (name, round(duration_ms * (i / last if last else 0.0))) for i, name in enumerate(keyframes)
    ]
    points: list[tuple[str, int]] = []
    for i, (name, at) in enumerate(times):
        points.append((name, at))
        if i < last:
            middle = (at + times[i + 1][1]) // 2
            points.append((f"@{middle}", middle))
    return points


def people_tracked(regions: object, keyframes: Sequence[str], duration_ms: int) -> bool:
    """True when the track pass has looked at a scene: its `regions` hold a `people_track` entry
    for every point of `track_points(keyframes, duration_ms)` and `track_cuts_ms`. A scene that is
    not tracked was not looked at on all its moments and m8 is not feasible on it (B1b round 8:
    B5 reads this before it offers m8). `regions` is `Scene.regions`; anything else is False."""
    if not isinstance(regions, Mapping) or not keyframes:
        return False
    track = regions.get("people_track")
    if not isinstance(regions.get("track_cuts_ms"), list) or not isinstance(track, list):
        return False
    if regions.get("track_version") != TRACK_VERSION:
        return False
    have = {
        str(item.get("keyframe") or f"@{item.get('at_ms')}")
        for item in track
        if isinstance(item, dict)
    }
    return all(key in have for key, _ in track_points(keyframes, duration_ms))


def box_center(box: Box) -> Point:
    return (round((box[0] + box[2]) / 2, 4), round((box[1] + box[3]) / 2, 4))


def iou(a: Box, b: Box) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _clamped(box: Box) -> Box | None:
    x0, y0, x1, y1 = (min(1.0, max(0.0, v)) for v in box)
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def suppress_overlaps(
    boxes: Sequence[RegionBox],
    *,
    min_score: float,
    per_label: int = PER_LABEL,
    iou_threshold: float = OVERLAP_IOU,
    label_min_scores: Mapping[str, float] | None = None,
) -> list[RegionBox]:
    """Clamp boxes to the frame, drop weak or empty ones, and keep per label the best boxes that
    do not overlap an already kept box of the same label. Best score first. A box must reach
    `min_score` and the floor of its label in `label_min_scores`, if it has one."""
    floors = label_min_scores or {}
    kept: list[RegionBox] = []
    for candidate in sorted(boxes, key=lambda b: b.score, reverse=True):
        if candidate.score < max(min_score, floors.get(candidate.label, 0.0)):
            continue
        box = _clamped(candidate.box)
        if box is None:
            continue
        same = [k for k in kept if k.label == candidate.label]
        if len(same) >= per_label or any(iou(k.box, box) >= iou_threshold for k in same):
            continue
        kept.append(RegionBox(candidate.label, box, candidate.score))
    return kept


def _area(box: Box) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def _inside_share(inner: Box, outer: Box) -> float:
    """The share of `inner`'s area that lies inside `outer`."""
    width = min(inner[2], outer[2]) - max(inner[0], outer[0])
    height = min(inner[3], outer[3]) - max(inner[1], outer[1])
    area = _area(inner)
    return 0.0 if width <= 0 or height <= 0 or area <= 0 else width * height / area


def _dish_avoid(
    boxes: Sequence[RegionBox],
    *,
    min_score: float = AVOID_MIN_SCORE,
    avoid_labels: Sequence[str] | None = AVOID_LABELS,
) -> list[Box]:
    """The dish/main boxes scoring `min_score` or more, except a plate box whose area
    lies mostly inside a bowl or pot box with a higher score (OWLv2 draws plates over the body of
    bowls and clay pots)."""
    if avoid_labels is None:
        return [b.box for b in boxes if b.label not in PEOPLE_REGION_KEYS and b.score >= min_score]
    strong = [b for b in boxes if b.label in avoid_labels and b.score >= min_score]
    kept: list[Box] = []
    for candidate in strong:
        if candidate.label == "plate" and any(
            other.label in ("bowl", "pot")
            and other.score > candidate.score
            and _inside_share(candidate.box, other.box) >= PLATE_ON_BETTER_BOX
            for other in strong
        ):
            continue
        kept.append(candidate.box)
    return kept


def _face_avoid(faces: Sequence[RegionBox], *, min_score: float = FACE_MIN_SCORE) -> list[Box]:
    return [f.box for f in faces if f.label == "face" and f.score >= min_score]


def avoid_boxes(
    source: "Sequence[RegionBox] | SceneRegions | Mapping[str, Any] | None",
    *,
    min_score: float = AVOID_MIN_SCORE,
) -> list[Box]:
    """Where text must stay off: first the dish boxes (bowl, pot and plate scoring `min_score` or
    more, see `_dish_avoid`), then the face boxes (from `FACE_MIN_SCORE`). The union of the
    returned boxes is the region. `source` is a `SceneRegions`, the JSON a scene row holds
    (`Scene.regions`), a list of boxes (faces among them are taken too) or None (nothing known: no
    region). Persons are not avoided: a person box says nothing about where the head is.

    R3: `rendering/region_avoid.frame_regions` maps these boxes (padded) into the frame for the
    text placement of the renderer."""
    if source is None:
        return []
    if isinstance(source, SceneRegions):
        labels = None if GENERAL_VERSION_SUFFIX in source.version else AVOID_LABELS
        return (
            _dish_avoid(source.boxes, min_score=min_score, avoid_labels=labels) + source.avoid_faces
        )
    if isinstance(source, Mapping):
        return (
            avoid_boxes(SceneRegions.from_json(dict(source)), min_score=min_score) if source else []
        )
    return _dish_avoid(source, min_score=min_score) + _face_avoid(source)


def faces_covered_by(box: Box, source: "SceneRegions | Mapping[str, Any] | None") -> list[Box]:
    """The face boxes of a scene that the text box `box` covers by `FACE_COVER_SHARE` of their area
    or more. For the warning "Có thể che mặt người" next to a text on screen.

    R3: the overlay editor measures the same thing in frame pixels (`rendering/region_avoid.
    faces_under`, so the keyframe's crop is honoured) with the same `FACE_COVER_SHARE`."""
    if source is None:
        return []
    regions = (
        source
        if isinstance(source, SceneRegions)
        else (SceneRegions.from_json(dict(source)) if source else None)
    )
    if regions is None:
        return []
    return [face for face in regions.avoid_faces if _inside_share(face, box) >= FACE_COVER_SHARE]


def steam_anchor(source: "SceneRegions | Mapping[str, Any] | None") -> Point | None:
    """Where steam rises in a scene (R3): the middle of the pot's mouth strip when the main dish is
    a pot or wok, else the `dish_center`; None when the scene has no dish (or no usable regions)."""
    if source is None:
        return None
    try:
        regions = (
            source
            if isinstance(source, SceneRegions)
            else (SceneRegions.from_json(dict(source)) if isinstance(source, Mapping) else None)
        )
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    if regions is None or regions.dish_center is None:
        return None
    dish = _dish(regions.boxes)
    vessel = _vessel(regions.boxes)
    if dish is not None and vessel is not None and dish is vessel:
        x0, y0, x1, y1 = mouth_strip(vessel.box)
        return (x0 + x1) / 2, (y0 + y1) / 2
    return regions.dish_center


def _best(boxes: Sequence[RegionBox], labels: Sequence[str]) -> RegionBox | None:
    found = [b for b in boxes if b.label in labels]
    return max(found, key=lambda b: b.score) if found else None


def _vessel(boxes: Sequence[RegionBox]) -> RegionBox | None:
    """The cooking vessel whose mouth is measured for the lid: the best pot, else the best wok."""
    return _best(boxes, ("pot",)) or _best(boxes, ("wok",))


def mouth_of(boxes: Sequence[RegionBox]) -> Box | None:
    """The band along the top of the best pot (or, failing that, wok): where the lid is seen."""
    vessel = _vessel(boxes)
    return None if vessel is None else mouth_strip(vessel.box)


def _dish_weight(box: RegionBox) -> float:
    return box.score * math.sqrt(_area(box.box))


def _dish(
    boxes: Sequence[RegionBox], *, main_keys: Sequence[str] | frozenset[str] | None = None
) -> RegionBox | None:
    """The main dish/object: the box with the biggest score x sqrt(area). No label is preferred."""
    allowed = SERVED_LABELS + COOKING_LABELS if main_keys is None else main_keys
    found = [b for b in boxes if b.label in allowed]
    return max(found, key=_dish_weight) if found else None


def _with_steam(
    boxes: Sequence[RegionBox],
    lid: LidChange | None,
    *,
    served_keys: Sequence[str] | frozenset[str] = SERVED_LABELS,
    lid_keys: Sequence[str] | frozenset[str] = LID_LABELS,
) -> tuple[RegionBox, ...]:
    """Mark every box with `steam_ok` (LID RULE). A bowl or plate has no lid: true. A pot or wok:
    true only for the vessel whose mouth was measured and only when its lid was seen coming off
    with confidence STEAM_LID_CONFIDENCE; false otherwise (not sure = no steam). Other labels are
    left undecided."""
    vessel = _vessel(boxes) if lid_keys else None
    sure = lid is not None and lid.confidence is not None and lid.confidence >= STEAM_LID_CONFIDENCE
    marked: list[RegionBox] = []
    for box in boxes:
        if box.label in served_keys:
            marked.append(replace(box, steam_ok=True))
        elif box.label in lid_keys:
            marked.append(replace(box, steam_ok=bool(sure and box is vessel)))
        else:
            marked.append(box)
    return tuple(marked)


def needs_lid_time(regions: object) -> bool:
    """Must a person say when the lid comes off before steam is drawn in this scene (R1e)? True
    for a stored `Scene.regions` with a pot or wok box marked `steam_ok: false` (the LID RULE did
    not see the lid come off with enough confidence) and no pot or wok box marked true. False for
    a bowl or plate only, for regions made before the rule (`steam_ok` missing) and for scenes
    with no regions at all: those keep the old behaviour."""
    if not isinstance(regions, dict):
        return False
    boxes: Any = regions.get("boxes")
    if not isinstance(boxes, list | tuple):
        return False
    verdicts = [
        item.get("steam_ok")
        for item in boxes
        if isinstance(item, dict) and item.get("label") in LID_LABELS
    ]
    return False in verdicts and True not in verdicts


def derive_regions(
    boxes: Sequence[RegionBox],
    *,
    version: str,
    keyframe: str,
    motion: MotionAnalysis | None,
    faces: Sequence[RegionBox] = (),
    people: Sequence[RegionBox] = (),
    main_keys: Sequence[str] | frozenset[str] | None = None,
    served_keys: Sequence[str] | frozenset[str] = SERVED_LABELS,
    lid_keys: Sequence[str] | frozenset[str] = LID_LABELS,
) -> SceneRegions:
    """The stored value: the boxes plus dish_center, the fire, the lid and (R1d) the faces and
    persons, which never count for the dish.

    `motion` is None when the motion pass did not run (no proxy, or it failed); fire and lid are
    then left empty. The fire needs no box (colour + flicker decide it); the lid was measured on
    the mouth strip of the pot box, so without a pot or wok there is no lid either.
    """
    dish = _dish(boxes, main_keys=main_keys)
    fire = None if motion is None else motion.fire
    lid = None if motion is None or not lid_keys or mouth_of(boxes) is None else motion.lid
    return SceneRegions(
        version=version,
        keyframe=keyframe,
        boxes=_with_steam(boxes, lid, served_keys=served_keys, lid_keys=lid_keys),
        dish_center=None if dish is None else box_center(dish.box),
        fire_center=None if fire is None else fire.center,
        fire_strength=None if fire is None else fire.strength,
        fire_span_ms=None if fire is None else (fire.start_ms, fire.end_ms),
        fire_source=None if fire is None else SOURCE_FIRE,
        lid_open_ms=None if lid is None else lid.ms,
        lid_dir=None if lid is None else lid.direction,
        lid_source=None if lid is None else SOURCE_LID,
        lid_confidence=None if lid is None else lid.confidence,
        faces=tuple(faces),
        people=tuple(people),
    )


# ---------------------------------------------------------------------- detector


class RegionDetector(Protocol):
    model_id: str
    version: str

    def detect(self, image: Path, prompts: Sequence[str]) -> list[RegionBox]:
        """Boxes (fractions of the frame, any score above a low floor) for each prompt."""
        ...


def _key_from_prompt(prompt: str) -> str:
    for prefix in ("a photo of an ", "a photo of a ", "a photo of "):
        if prompt.startswith(prefix):
            return prompt[len(prefix) :].strip()
    return prompt.strip()


class Owlv2Detector:
    """OWLv2 (zero-shot, open vocabulary) through `transformers`; CPU or GPU."""

    def __init__(
        self, *, model: str, version: str, device: str = "auto", raw_threshold: float = 0.05
    ) -> None:
        transformers: Any = require_package("transformers", "transformers", import_module)
        torch: Any = require_package("torch", "torch", import_module)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._torch = torch
        self._device = device
        self._raw_threshold = raw_threshold
        self.model_id = model
        self.version = version
        self._processor = transformers.Owlv2Processor.from_pretrained(model)
        self._model = transformers.Owlv2ForObjectDetection.from_pretrained(model)
        self._model.to(device).eval()

    def detect(self, image: Path, prompts: Sequence[str]) -> list[RegionBox]:
        with Image.open(image) as opened:
            rgb = opened.convert("RGB")
        width, height = rgb.size
        side = max(width, height)  # OWLv2 pads to a square at the bottom/right
        inputs = self._processor(text=[list(prompts)], images=rgb, return_tensors="pt")
        inputs = inputs.to(self._device)
        with self._torch.no_grad():
            outputs = self._model(**inputs)
        result = self._processor.image_processor.post_process_object_detection(
            outputs=outputs,
            threshold=self._raw_threshold,
            target_sizes=self._torch.tensor([[side, side]]),
        )[0]
        found: list[RegionBox] = []
        for score, index, box in zip(
            result["scores"].tolist(),
            result["labels"].tolist(),
            result["boxes"].tolist(),
            strict=True,
        ):
            prompt_text = prompts[int(index)]
            key = PROMPT_KEYS.get(prompt_text) or _key_from_prompt(prompt_text)
            if not key:
                continue
            x0, y0, x1, y1 = box
            found.append(
                RegionBox(key, (x0 / width, y0 / height, x1 / width, y1 / height), float(score))
            )
        return found


_DETECTORS: dict[tuple[str, str, str], RegionDetector] = {}
_DETECTOR_LOCK = threading.Lock()


def build_detector(settings: Settings) -> RegionDetector:
    """The configured detector, built once per process (the model is heavy to load)."""
    key = (settings.regions_model, settings.regions_version, settings.regions_device)
    with _DETECTOR_LOCK:
        cached = _DETECTORS.get(key)
        if cached is None:
            cached = Owlv2Detector(
                model=settings.regions_model,
                version=settings.regions_version,
                device=settings.regions_device,
            )
            _DETECTORS[key] = cached
        return cached


# ---------------------------------------------------------------------- motion


MotionFn = Callable[[Path, float, float, float, Box | None], MotionAnalysis | None]


def make_motion_fn(settings: Settings) -> MotionFn:
    """Decode a window of the analysis proxy and look for fire and the lid (scene_motion)."""

    def run(
        video: Path, start_s: float, duration_s: float, fps: float, mouth: Box | None
    ) -> MotionAnalysis | None:
        from vian_studio.media.ffmpeg import resolve_tools, run_tool

        ffmpeg = resolve_tools(settings).ffmpeg
        frames = decode_window(run_tool, ffmpeg, video, start_s, duration_s, fps)
        return analyse(frames, fps, mouth)

    return run


# ---------------------------------------------------------------------- stage


@dataclass(frozen=True)
class RegionProfile:
    """What one detection pass asks and keeps: the prompts, the floors, which labels are people,
    which count as the main object, and the version the scenes are stored with. Food: the fixed
    tables of this module, nothing different from before. General: the project's own detector
    list (detector_terms.py), where there is no pot to look into and no steam to suggest."""

    industry: str
    version: str
    prompts: tuple[str, ...]
    label_min_scores: Mapping[str, float]
    people_keys: frozenset[str]
    people_min_scores: Mapping[str, float]
    main_keys: frozenset[str] | None  # None: the food tables
    served_keys: Sequence[str] | frozenset[str]
    lid_keys: Sequence[str] | frozenset[str]


def region_profile(
    settings: Settings, factory: sessionmaker[Session], base_version: str
) -> RegionProfile:
    """The profile in force for `settings.industry`; `base_version` is the detector's own."""
    if settings.industry != "general":
        return RegionProfile(
            industry="food",
            version=base_version,
            prompts=DETECT_PROMPTS,
            label_min_scores=LABEL_MIN_SCORES,
            people_keys=frozenset(spec.key for spec in PEOPLE_LABELS),
            people_min_scores=PEOPLE_MIN_SCORES,
            main_keys=None,
            served_keys=SERVED_LABELS,
            lid_keys=LID_LABELS,
        )
    terms = effective_term_set(factory)
    people = terms.person_keys
    floors = term_floors(settings, factory, terms)
    return RegionProfile(
        industry="general",
        version=regions_version_for(base_version, "general", terms),
        prompts=tuple(term.prompt for term in terms.terms),
        label_min_scores={t.term: floors[t.term].score for t in terms.terms if t.role != "person"},
        people_keys=people,
        people_min_scores={key: floors[key].score for key in sorted(people)},
        main_keys=terms.object_keys,
        served_keys=frozenset(),
        lid_keys=frozenset(),
    )


@dataclass(frozen=True)
class TermFloor:
    """The score a box of this term needs to be kept, as the stage applies it."""

    term: str
    role: str
    score: float
    source: str  # THRESHOLD_SOURCE_DEFAULT ("mặc định an toàn") or THRESHOLD_SOURCE_APPROVED


def term_floors(
    settings: Settings, factory: sessionmaker[Session], terms: TermSet
) -> dict[str, TermFloor]:
    """Effective score floor of every term of a general list, one place for the stage and the API.

    - an object term: GENERAL_DEFAULT_MIN_SCORE, and never under the global
      `settings.regions_min_score` (the stage takes the higher of the two);
    - a person term: its measured floor (face 0,12, person 0,25), any other 0,25: they do not
      go through the global floor;
    - a floor the user approved (`approved_thresholds`, project knowledge) replaces the default of
      its term; the global floor still holds for objects.
    All defaults are "mặc định an toàn": not measured on product clips (Thiếu ở nguồn)."""
    approved = approved_thresholds(factory)
    floors: dict[str, TermFloor] = {}
    for term in terms.terms:
        is_person = term.role == "person"
        if term.term in approved:
            score, source = approved[term.term], THRESHOLD_SOURCE_APPROVED
        else:
            default = PEOPLE_MIN_SCORES.get(term.term) if is_person else None
            score = default if default is not None else GENERAL_DEFAULT_MIN_SCORE
            source = THRESHOLD_SOURCE_DEFAULT
        if not is_person:
            score = max(score, settings.regions_min_score)
        floors[term.term] = TermFloor(term.term, term.role, score, source)
    return floors


def regions_version(settings: Settings, factory: sessionmaker[Session]) -> str:
    """The regions version scenes must carry to count as done (the backfill and the rescan select
    the others): `settings.regions_version`, and for general the hash of the project's list."""
    return region_profile(settings, factory, settings.regions_version).version


@dataclass(frozen=True)
class RegionsResult:
    scenes: int
    detected: int
    skipped: int
    motion_failed: int

    def to_payload(self) -> dict[str, int]:
        return {
            "scenes": self.scenes,
            "detected": self.detected,
            "skipped": self.skipped,
            "motion_failed": self.motion_failed,
        }


class RegionTarget(NamedTuple):
    """A scene to detect: its middle keyframe (relative to the data root) and its source."""

    scene_id: uuid.UUID
    source_id: uuid.UUID
    start_ms: int
    end_ms: int
    keyframe: str
    # B1b round 8: all the keyframes of the scene and the clip file (relative to the data root):
    # what the track pass needs for a new scene that has a person
    keyframes: tuple[str, ...] = ()
    source_file: str | None = None


def select_targets(
    factory: sessionmaker[Session],
    version: str,
    *,
    source_id: uuid.UUID | None = None,
    only_missing: bool = True,
    limit: int | None = None,
) -> list[RegionTarget]:
    """The eligible scenes with a keyframe that need detection with `version`, by source and then
    by start. `only_missing` (the default): no regions yet, or regions of another version; off:
    every eligible scene, the current version too (a rerun after a tuning)."""
    conditions = [eligible_scene_clause(), func.json_array_length(Scene.keyframes) > 0]
    if source_id is not None:
        conditions.append(Scene.source_video_id == source_id)
    if only_missing:
        conditions.append(
            or_(
                Scene.regions.is_(None),
                func.json_extract(Scene.regions, "$.version") != version,
            )
        )
    stmt = (
        select(
            Scene.id,
            Scene.source_video_id,
            Scene.start_ms,
            Scene.end_ms,
            Scene.keyframes,
            SourceVideo.file_path,
        )
        .join(SourceVideo, Scene.source_video_id == SourceVideo.id)
        .where(*conditions)
        .order_by(Scene.source_video_id, Scene.start_ms)
    )
    if limit is not None:
        stmt = stmt.limit(limit)
    with factory() as session:
        return [
            RegionTarget(
                scene_id,
                source,
                start_ms,
                end_ms,
                keyframes[len(keyframes) // 2],
                tuple(keyframes),
                file_path,
            )
            for scene_id, source, start_ms, end_ms, keyframes, file_path in session.execute(stmt)
        ]


class TrackTarget(NamedTuple):
    """A scene the track pass is still to look at: all its keyframes and the clip file (relative
    to the data root), and where in the source it lies."""

    scene_id: uuid.UUID
    keyframes: tuple[str, ...]
    start_ms: int
    end_ms: int
    source_file: str


@dataclass(frozen=True)
class TrackResult:
    scenes: int
    tracked: int
    skipped: int  # a picture or the clip could not be read: nothing was written for the scene
    left: int = 0  # scenes not looked at because the run was told to stop (they stay selected)


FrameFn = Callable[[Path, float, tuple[int, int], Path], None]
CutsFn = Callable[[Path, float, float], list[float]]


def make_frame_fn(settings: Settings) -> FrameFn:
    """Take one frame of a clip at `at_s`, scaled to `size`, into `dest` (a PNG)."""

    def run(video: Path, at_s: float, size: tuple[int, int], dest: Path) -> None:
        from vian_studio.media.ffmpeg import SAFE_INPUT_ARGS, resolve_tools, run_tool

        args = [
            resolve_tools(settings).ffmpeg, "-v", "error", "-y", *SAFE_INPUT_ARGS,
            "-ss", f"{max(0.0, at_s):.4f}", "-i", str(video), "-frames:v", "1",
            "-vf", f"scale={size[0]}:{size[1]}", str(dest),
        ]  # fmt: skip
        run_tool(args, timeout=60.0, paths=(video, dest))
        if not dest.is_file():
            raise RuntimeError("ffmpeg wrote no frame")

    return run


def cuts_from_scores(scored: Sequence[tuple[float, float]], duration_s: float) -> list[float]:
    """The cuts among frames `(seconds, scene score)` (the ones scoring from
    `TRACK_CUT_SCORE_FLOOR`): a frame scoring `TRACK_CUT_SCORE`, or two frames at most 0.12 s apart
    whose scores add up to `TRACK_CUT_PAIR_SCORE`; cuts closer than `TRACK_CUT_MERGE_S` are one,
    and those within `TRACK_CUT_EDGE_S` of either end of the scene are its own boundary."""
    found: list[float] = []
    for i, (seconds, score) in enumerate(scored):
        pair = (
            i + 1 < len(scored)
            and scored[i + 1][0] - seconds <= 0.12
            and score + scored[i + 1][1] >= TRACK_CUT_PAIR_SCORE
        )
        if score < TRACK_CUT_SCORE and not pair:
            continue
        inside = TRACK_CUT_EDGE_S < seconds < duration_s - TRACK_CUT_EDGE_S
        if inside and (not found or seconds - found[-1] >= TRACK_CUT_MERGE_S):
            found.append(seconds)
    return found


def make_cuts_fn(settings: Settings) -> CutsFn:
    """The cuts inside a window of a clip: seconds from `start_s` where the scene score of ffmpeg
    reaches `TRACK_CUT_SCORE`; cuts closer than `TRACK_CUT_MERGE_S` are one, and those within
    `TRACK_CUT_EDGE_S` of either end of the window are the scene's own boundary, not a cut."""

    def run(video: Path, start_s: float, duration_s: float) -> list[float]:
        import re

        from vian_studio.media.ffmpeg import SAFE_INPUT_ARGS, resolve_tools, run_tool

        args = [
            resolve_tools(settings).ffmpeg, "-v", "info", *SAFE_INPUT_ARGS,
            "-ss", f"{max(0.0, start_s):.4f}", "-i", str(video), "-t", f"{duration_s:.4f}",
            "-vf",
            f"scale=-2:144,select='gte(scene,{TRACK_CUT_SCORE_FLOOR})',"
            "metadata=print:key=lavfi.scene_score",
            "-f", "null", "-",
        ]  # fmt: skip
        text = run_tool(args, timeout=120.0, paths=(video,), capture_stderr=True).decode(
            "utf-8", "replace"
        )
        scored = [
            (float(t), float(v))
            for t, v in re.findall(r"pts_time:([0-9.]+).*?lavfi\.scene_score=([0-9.]+)", text, re.S)
        ]
        return cuts_from_scores(scored, duration_s)

    return run


def select_track_targets(
    factory: sessionmaker[Session],
    version: str,
    *,
    source_id: uuid.UUID | None = None,
    limit: int | None = None,
    needs_subject: bool = False,
) -> list[TrackTarget]:
    """The eligible scenes with regions of `version` that the track pass has not finished
    (no `track_cuts_ms`, or a `track_version` older than `TRACK_VERSION`: that mark is how a
    stopped run is resumed, a finished scene is never selected again), by source and then by
    start. `needs_subject`: only the scenes whose main pass found a person or a dish
    (the background pass after an import; the backfill command takes them all)."""
    conditions = [
        eligible_scene_clause(),
        func.json_array_length(Scene.keyframes) > 0,
        SourceVideo.file_path.is_not(None),
        func.json_extract(Scene.regions, "$.version") == version,
        or_(
            func.json_extract(Scene.regions, "$.track_cuts_ms").is_(None),
            func.json_extract(Scene.regions, "$.track_version").is_(None),
            func.json_extract(Scene.regions, "$.track_version") != TRACK_VERSION,
        ),
    ]
    if source_id is not None:
        conditions.append(Scene.source_video_id == source_id)
    stmt = (
        select(
            Scene.id,
            Scene.keyframes,
            Scene.start_ms,
            Scene.end_ms,
            SourceVideo.file_path,
            Scene.regions,
        )
        .join(SourceVideo, Scene.source_video_id == SourceVideo.id)
        .where(*conditions)
        .order_by(Scene.source_video_id, Scene.start_ms)
    )
    with factory() as session:
        found = [
            TrackTarget(scene_id, tuple(keyframes), start_ms, end_ms, file_path)
            for scene_id, keyframes, start_ms, end_ms, file_path, regions in session.execute(stmt)
            if file_path and (not needs_subject or _has_subject(regions))
        ]
    return found if limit is None else found[:limit]


def _has_subject(regions: object) -> bool:
    """True when the main pass found a person or a dish in the scene (`Scene.regions`)."""
    return isinstance(regions, Mapping) and bool(regions.get("people") or regions.get("boxes"))


_TRACK_LOCK = (
    threading.Lock()
)  # one background track pass at a time, whatever the number of imports


def lower_thread_priority() -> None:
    """Run the calling thread below normal priority where the platform allows it (Windows): the
    background pass must not slow down the studio. Elsewhere the pause between scenes is all."""
    try:
        import ctypes

        kernel = ctypes.windll.kernel32  # type: ignore[attr-defined,unused-ignore]
        kernel.SetThreadPriority(kernel.GetCurrentThread(), -1)  # THREAD_PRIORITY_BELOW_NORMAL
    except (AttributeError, OSError):
        return


def _start_thread(work: Callable[[], None]) -> None:
    threading.Thread(target=work, name="vian-people-track", daemon=True).start()


def start_background_track(
    settings: Settings,
    factory: sessionmaker[Session],
    source_id: uuid.UUID,
    stage_factory: "Callable[[Settings, sessionmaker[Session]], RegionsStage]",
    *,
    pause_s: float = 2.0,
    start: Callable[[Callable[[], None]], None] | None = None,
) -> int:
    """Queue the track pass for the scenes of a freshly imported source that have a person or a
    dish, to run in the background (a daemon thread at low priority, one at a time, resting
    `pause_s` between scenes), AFTER the import: it returns at once with the number of scenes
    queued, holds up neither the import nor a render, and never raises. Until a scene is done m8
    is not feasible on it (`people_tracked`). `start` runs the body (tests run it in place)."""
    targets = select_track_targets(
        factory, settings.regions_version, source_id=source_id, needs_subject=True
    )
    if not targets:
        return 0

    def work() -> None:
        lower_thread_priority()
        with _TRACK_LOCK:
            try:
                stage_factory(settings, factory).run_people_track(targets, pause_s=pause_s)
            except Exception:  # never into the studio: the scenes stay selected for the backfill
                logger.exception("regions: background track pass for source %s failed", source_id)

    (start or _start_thread)(work)
    return len(targets)


class RegionsStage:
    def __init__(
        self,
        settings: Settings,
        factory: sessionmaker[Session],
        detector: RegionDetector,
        *,
        motion: MotionFn | None = None,
        frame: FrameFn | None = None,
        cuts: CutsFn | None = None,
    ) -> None:
        self.settings = settings
        self.factory = factory
        self.detector = detector
        self.motion = motion or make_motion_fn(settings)
        self.frame = frame or make_frame_fn(settings)
        self.cuts = cuts or make_cuts_fn(settings)

    def run_source(self, source_id: uuid.UUID) -> RegionsResult:
        """Detect regions for every eligible scene of the source that has none of the current
        version. One commit per scene, so an interrupted run keeps what it finished."""
        version = region_profile(self.settings, self.factory, self.detector.version).version
        return self.run_targets(select_targets(self.factory, version, source_id=source_id))

    def run_targets(
        self,
        targets: Sequence[RegionTarget],
        *,
        on_scene: Callable[[int, int], None] | None = None,
    ) -> RegionsResult:
        """Detect regions for the given scenes, one commit per scene. `on_scene(done, total)` is
        called after each one (the backfill command prints its progress with it)."""
        detected = skipped = motion_failed = 0
        profile = region_profile(self.settings, self.factory, self.detector.version)
        for done, target in enumerate(targets, start=1):
            image = resolve_under_data_root(target.keyframe, settings=self.settings)
            if not image.is_file():
                logger.warning("regions: keyframe of scene %s is missing; skipped", target.scene_id)
                skipped += 1
            else:
                motion_failed += self._detect_scene(target, image, profile)
                detected += 1
            if on_scene is not None:
                on_scene(done, len(targets))
        if profile.industry == "general" and not count_pending(self.factory, profile.version):
            # the whole library is done: count again, even if this pass found nothing to detect
            # (a pass that removed the last target, or had none, must not leave an old flag)
            update_main_warning(self.factory, profile.version)
        return RegionsResult(len(targets), detected, skipped, motion_failed)

    def _detect_scene(self, target: RegionTarget, image: Path, profile: RegionProfile) -> int:
        """Boxes, motion and the derived regions of one scene; saved. Returns 1 if the motion pass
        failed."""
        raw = self.detector.detect(image, profile.prompts)
        people_keys = profile.people_keys
        boxes = suppress_overlaps(
            [b for b in raw if b.label not in people_keys],
            min_score=self.settings.regions_min_score,
            label_min_scores=profile.label_min_scores,
        )
        # faces score lower than dishes: their own floors, not the global one
        people = suppress_overlaps(
            [b for b in raw if b.label in people_keys],
            min_score=0.0,
            label_min_scores=profile.people_min_scores,
        )
        proxy = resolve_under_data_root(
            f"proxies/{target.source_id}/analysis.mp4", settings=self.settings
        )
        motion, failed = self._motion(proxy, target.start_ms, target.end_ms, boxes)
        regions = derive_regions(
            boxes,
            version=profile.version,
            keyframe=target.keyframe,
            motion=motion,
            faces=[b for b in people if b.label == "face"],
            people=[b for b in people if b.label != "face"],
            main_keys=profile.main_keys,
            served_keys=profile.served_keys,
            lid_keys=profile.lid_keys,
        )
        self._save(target.scene_id, regions)
        return failed

    def run_people_track(
        self,
        targets: Sequence[TrackTarget],
        *,
        on_scene: Callable[[int, int], None] | None = None,
        pause_s: float = 0.0,
        should_stop: Callable[[], bool] | None = None,
    ) -> TrackResult:
        """The track pass: look for faces, persons and things on every keyframe of each scene and
        on the frame halfway between each two of them (taken from the clip), find the cuts of the
        clip inside the scene, and store both in `regions` (`people_track`, `track_cuts_ms`), one
        commit per scene. A scene whose picture or clip cannot be read is skipped whole (a partial
        track would claim a moment was looked at when it was not). `pause_s` rests between two
        scenes (the background pass leaves the machine to the studio); `should_stop()` is asked
        before each scene: True ends the run, the scenes not looked at stay selected for the next
        run (`TrackResult.left`)."""
        tracked = skipped = 0
        for done, target in enumerate(targets, start=1):
            if should_stop is not None and should_stop():
                return TrackResult(len(targets), tracked, skipped, len(targets) - done + 1)
            if pause_s and done > 1:
                time.sleep(pause_s)
            try:
                ok = self._track_scene(target)
            except Exception as exc:
                logger.warning("regions: track pass failed for %s: %s", target.scene_id, exc)
                ok = False
            if ok:
                tracked += 1
            else:
                skipped += 1
            if on_scene is not None:
                on_scene(done, len(targets))
        return TrackResult(len(targets), tracked, skipped)

    def _track_frame(self, image: Path, keyframe: str, at_ms: int) -> TrackFrame:
        people_keys = {spec.key for spec in PEOPLE_LABELS + HAND_LABELS}
        raw = self.detector.detect(image, TRACK_PROMPTS)
        people = suppress_overlaps(
            [b for b in raw if b.label in people_keys],
            min_score=0.0,
            label_min_scores={**PEOPLE_MIN_SCORES, **HAND_MIN_SCORES},
        )
        things = suppress_overlaps(
            [b for b in raw if b.label in TRACK_THING_KEYS],
            min_score=0.0,
            label_min_scores=THING_MIN_SCORES,
        )
        return TrackFrame(
            keyframe,
            at_ms,
            faces=tuple(b for b in people if b.label == "face"),
            people=tuple(b for b in people if b.label != "face"),  # person, hand, glove
            things=tuple(things),
        )

    def _track_scene(self, target: TrackTarget) -> bool:
        import tempfile

        if not target.keyframes:
            return False
        duration = target.end_ms - target.start_ms
        points = track_points(target.keyframes, duration)
        images = {
            name: resolve_under_data_root(name, settings=self.settings) for name in target.keyframes
        }
        video = resolve_under_data_root(target.source_file, settings=self.settings)
        if not video.is_file() or not all(path.is_file() for path in images.values()):
            logger.warning("regions: a picture of scene %s is missing; no track", target.scene_id)
            return False
        with Image.open(next(iter(images.values()))) as first:
            size = first.size
        entries: list[TrackFrame] = []
        with tempfile.TemporaryDirectory(prefix="vian-track-") as tmp:
            for key, at in points:
                if key in images:
                    entries.append(self._track_frame(images[key], key, at))
                    continue
                frame = Path(tmp) / f"sweep_{at}.png"
                self.frame(video, (target.start_ms + at) / 1000, size, frame)
                entries.append(self._track_frame(frame, "", at))
        cuts = [
            round(seconds * 1000)
            for seconds in self.cuts(video, target.start_ms / 1000, duration / 1000)
        ]
        from vian_studio.repositories import SceneRepository

        with self.factory() as session:
            scene = session.get(Scene, target.scene_id)
            if scene is None or not isinstance(scene.regions, dict):
                return False
            data = dict(scene.regions)
            data["people_track"] = [entry.to_json() for entry in entries]
            data["track_cuts_ms"] = cuts
            data["track_version"] = TRACK_VERSION
            SceneRepository(session).set_regions(target.scene_id, data)
            session.commit()
        return True

    def _motion(
        self, proxy: Path, start_ms: int, end_ms: int, boxes: Sequence[RegionBox]
    ) -> tuple[MotionAnalysis | None, int]:
        """(analysis or None when it did not run, 1 when it failed)."""
        if not proxy.is_file():
            return None, 0
        duration = min((end_ms - start_ms) / 1000, self.settings.regions_motion_max_s)
        try:
            summary = self.motion(
                proxy,
                start_ms / 1000,
                duration,
                self.settings.regions_motion_fps,
                mouth_of(boxes),
            )
        except Exception as exc:  # a failed motion pass must not lose the boxes
            logger.warning("regions: motion pass failed for %s: %s", proxy.parent.name, exc)
            return None, 1
        return summary, 0

    def _save(self, scene_id: uuid.UUID, regions: SceneRegions) -> None:
        from vian_studio.repositories import SceneRepository

        with self.factory() as session:
            repo = SceneRepository(session)
            scene = repo.set_regions(scene_id, regions.to_json())
            # a cut profile measured on the regions of another version (the dish box it used may
            # be gone or elsewhere now) is dropped: the next cut-profile pass measures it again.
            # Only a profile that records its regions version (general) can say so; a food profile
            # carries none and is never touched.
            measured_on = (scene.cut_profile or {}).get("regions_version")
            if measured_on is not None and measured_on != regions.version:
                repo.set_cut_profile(scene_id, None)
            session.commit()


RegionsFactory = Callable[[Settings, sessionmaker[Session]], RegionsStage]


def build_regions_stage(settings: Settings, factory: sessionmaker[Session]) -> RegionsStage:
    """The stage with the configured detector; raises `IntelligenceDependencyError` when the
    `ml` extra is missing."""
    return RegionsStage(settings, factory, build_detector(settings))
