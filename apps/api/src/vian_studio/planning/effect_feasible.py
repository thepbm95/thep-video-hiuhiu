"""Which looks a scene can REALLY carry, asked of the renderer lanes' own checks (B5 round 10;
decision 19/12 A).

The planner is offered only the looks that are feasible on at least one scene of the video, and each
scene's facts (`dk_hieu_ung.kha_thi`) list the looks that scene can carry. "Feasible" is NEVER
decided here: this module only calls the check each renderer lane wrote for the planner, with the
scene's stored data, and hands back the reason code the renderer gives:

- m1 m2 m6 m7 m8 m9 m12: `rendering.chu_moi_place.FEASIBLE[look]` (`feasible_m*`);
- video_in_text: `rendering.text_video_fill.video_in_text_feasible`;
- sticker, behind: `rendering.seg_looks.seg_feasible`, after `segmentation.unavailable`
  (`seg_disabled`, `seg_extra_missing`).

No threshold is written twice: sizes, camera drift, lengths, brightness, the extra `seg` are the
lanes' own. What the planner has not written yet is the words: each check gets the SHORTEST text the
look accepts (`probe_text`, built from the look's own limits, letters only: it is a measuring stick,
never shown), so "feasible" means "some legal text could go here"; the renderer still checks
the real words later. A scene whose data is missing is not feasible: the renderer's code says so
(`chu_moi_regions_unknown`, `no_cut_profile`, `no_regions`...). A lane that is not in this
install (not merged yet) gives `renderer_missing`: nothing is offered that cannot be drawn.

`CHECKER` is the one seam (tests swap it); `lane_checker` is the real one.
"""

import importlib
import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any

from sqlalchemy.exc import SQLAlchemyError

from vian_studio.config import Settings
from vian_studio.planning.look_spec import LookSpec

logger = logging.getLogger(__name__)

RENDERER_MISSING = "renderer_missing"
FACTS_UNREADABLE = "facts_unreadable"
SEG_KINDS = ("sticker", "behind")
VIDEO_IN_TEXT = "video_in_text"
REF_W, REF_H = 1080, 1920  # the frame the renderer measures on (rendering/seg_text.py)

# scene -> {look id: None when feasible, else "<code>: <why>" as the renderer gives it}
# The optional last argument is the REAL words by look (`effect_texts`) when the script is reviewed;
# without it the shortest legal text stands in (`probe_texts`).
Checker = Callable[..., Mapping[str, str | None]]


def probe_text(spec: LookSpec, settings: Settings | None = None) -> tuple[str, str | None]:
    """(text, sub) of the shortest words the look accepts, from its own limits: one letter-only
    token as long as its smallest legal size (the letters of m7's arc), or the fewest phrases for a
    look that takes a list. A general install's sticker label must be one of the approved project
    words, so the probe is the first of them (none: the renderer says so)."""
    text = ""
    for param in spec.params:
        if param.field == "text":
            text = "a" * max(param.min_letters or 1, 1)
        elif param.field == "words":
            text = ", ".join(["a"] * max(param.min_items or 1, 1))
    if spec.look_id == "sticker" and settings is not None and settings.industry == "general":
        words = _lane("seg_looks")
        approved = words.project_words(settings) if words is not None else None
        if approved:
            text = sorted(approved)[0]
    return text, None


def probe_texts(spec: LookSpec, settings: Settings | None = None) -> list[tuple[str, str | None]]:
    """The probes to try, shortest first. One for most looks. A look that takes a LIST of phrases
    (m8) is tried with every count its limits allow, from the fewest: the renderer wants enough
    words on screen (`m8_min_words`) and each added phrase shrinks the words (`m8_min_size`), so
    the scene is feasible when ANY legal count fits."""
    first = probe_text(spec, settings)
    for param in spec.params:
        if param.field == "words" and param.min_items and param.max_items:
            return [
                (", ".join(["a"] * count), None)
                for count in range(param.min_items, param.max_items + 1)
            ]
    return [first]


def _lane(name: str) -> Any | None:
    try:
        return importlib.import_module(f"vian_studio.rendering.{name}")
    except ImportError:
        return None


def seg_available(settings: Settings) -> bool:
    """May the cut-out looks be planned at all: the renderer's own answer
    (`segmentation.unavailable`: `seg_disabled`, `seg_extra_missing`). No lane: no."""
    lane = _lane("segmentation")
    return lane is not None and lane.unavailable(settings) is None


def _main_boxes(regions: object) -> list[tuple[int, int, int, int]] | None:
    """The scene's main (dish) boxes on the renderer's frame, from the stored regions; None when
    the scene was never scanned. Normalised boxes times the frame, as `seg_feasible` wants them."""
    if not isinstance(regions, Mapping):
        return None
    from vian_studio.intelligence.regions import SceneRegions

    try:
        boxes = SceneRegions.from_json(dict(regions)).avoid_dish
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    return [(round(x0 * REF_W), round(y0 * REF_H), round(x1 * REF_W), round(y1 * REF_H))
            for x0, y0, x1, y1 in boxes]  # fmt: skip


def lane_checker(
    scene: Any,
    specs: Sequence[LookSpec],
    settings: Settings,
    round_labels: Collection[str] | None = None,
    texts: Mapping[str, tuple[str, str | None]] | None = None,
) -> dict[str, str | None]:
    """Ask each lane's check about `scene` (a `Scene` row or anything with `regions`,
    `cut_profile`, `ocr`, `keyframes` and `start_ms` / `end_ms`) for every look of `specs`.
    `texts`: the real words by look (the review of a script); else the probe of each look."""
    out: dict[str, str | None] = {}
    place = _lane("chu_moi_place")
    video_fill = _lane("text_video_fill")
    seg = _lane("seg_looks")
    facts: Any = None
    facts_error: str | None = None
    if place is not None:
        try:
            facts = place.facts_of(scene, settings)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            facts_error = f"{FACTS_UNREADABLE}: {error!r}"
    for spec in specs:
        look = spec.look_id
        problem: str | None = None
        tries = (
            [texts[look]] if texts is not None and look in texts else probe_texts(spec, settings)
        )
        for text, sub in tries:
            if look in SEG_KINDS:
                problem = _seg_check(seg, scene, look, text, sub, settings)
            elif look == VIDEO_IN_TEXT:
                problem = _fill_check(video_fill, scene, text)
            elif place is None or look not in place.FEASIBLE:
                problem = (
                    f"{RENDERER_MISSING}: kiểu {look} chưa có bộ kiểm khả thi trong bản cài này"
                )
            elif facts_error is not None:
                problem = facts_error
            else:
                # thresholds None: what the renderer passes when it builds (filtergraph.py
                # `_scene_gate` / `_placement_gate`); the project's own thresholds are not wired
                # into either yet (B8's seam). The day they are, both read the same function.
                extra = {"round_labels": round_labels} if look == "m7" else {}
                ok, why = place.FEASIBLE[look](facts, text, settings.industry, None, **extra)
                problem = None if ok else why
            if problem is None:
                break
        out[look] = problem
    return out


def _duration_ms(scene: Any) -> int:
    value = getattr(scene, "duration_ms", None)
    if value is None:
        value = int(getattr(scene, "end_ms", 0)) - int(getattr(scene, "start_ms", 0))
    return int(value)


def _fill_check(lane: Any | None, scene: Any, text: str) -> str | None:
    if lane is None:
        return f"{RENDERER_MISSING}: kiểu video_in_text chưa có bộ kiểm khả thi trong bản cài này"
    profile = getattr(scene, "cut_profile", None)
    ok, why = lane.video_in_text_feasible(text, profile if isinstance(profile, Mapping) else None)
    return None if ok else why


def _seg_check(
    lane: Any | None, scene: Any, kind: str, text: str, sub: str | None, settings: Settings
) -> str | None:
    if lane is None:
        return f"{RENDERER_MISSING}: kiểu {kind} chưa có bộ kiểm khả thi trong bản cài này"
    ok, why = lane.seg_feasible(
        kind,
        text,
        sub,
        settings=settings,
        clip_ms=_duration_ms(scene),
        main_boxes=_main_boxes(getattr(scene, "regions", None)),
    )
    return None if ok else why


CHECKER: Checker = lane_checker


def scene_blocks(
    scene: Any,
    specs: Sequence[LookSpec],
    settings: Settings,
    round_labels: Collection[str] | None = None,
    texts: Mapping[str, tuple[str, str | None]] | None = None,
) -> dict[str, str | None]:
    """The check of every look in `specs` on `scene`: None = feasible, else the renderer's
    `<code>: <why>`. A check that raises is a block (`facts_unreadable`), never a crash."""
    try:
        if texts is None:
            return dict(CHECKER(scene, specs, settings, round_labels))
        return dict(CHECKER(scene, specs, settings, round_labels, texts))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ImportError) as error:
        logger.warning("effect feasibility of a scene failed: %r", error)
        return {s.look_id: f"{FACTS_UNREADABLE}: {error!r}" for s in specs}


def feasible_looks(blocks: Mapping[str, str | None]) -> list[str]:
    return [look for look, why in blocks.items() if why is None]


def effect_texts(spec: LookSpec, effect: Any) -> tuple[str, str | None]:
    """(text, sub) the renderer is given for a look from the words the planner wrote: `text`, the
    phrases of a list look joined by commas (what m8 reads), and `sub`."""
    text = ""
    for param in spec.params:
        if param.field == "text":
            text = effect.text or ""
        elif param.field == "words":
            text = ", ".join(effect.words)
    return text, effect.sub


def effect_block(
    scene: Any,
    spec: LookSpec,
    effect: Any,
    settings: Settings,
    round_labels: Collection[str] | None = None,
) -> str | None:
    """The renderer lane's own check of `scene` for `spec` with the REAL words of `effect`: None
    when it can carry the look, else the lane's `<code>: <why>`."""
    blocks = scene_blocks(
        scene, [spec], settings, round_labels, {spec.look_id: effect_texts(spec, effect)}
    )
    return blocks.get(spec.look_id)


def round_labels_of(factory: Any, settings: Settings | None = None) -> tuple[str, ...] | None:
    """The labels that count as "round" for m7 in THIS project, by the industry's own rule
    (`industry.round_keys_for`): a food project's are its dish labels (pot, wok, bowl, plate); a
    general project's are the detector words (read through `factory`) with the role "round". None
    when the rule or the words are not in this install or cannot be read. (Reading the detector
    words' default set for a food project gave bottle, jar, cup...: m7 was feasible on no scene.)"""
    try:
        rule = importlib.import_module("vian_studio.industry").round_keys_for
    except (ImportError, AttributeError):
        return None
    name = settings.industry if settings is not None else None
    if name != "general":
        return tuple(rule(name))
    try:
        terms = importlib.import_module("vian_studio.intelligence.detector_terms")
        return tuple(rule(name, terms.effective_term_set(factory).terms))
    except (ImportError, SQLAlchemyError, ValueError, AttributeError):
        return None
