"""The code's review of the effects the planner chose for a video (B5; decision 4, 58, 65-68).

The planner (the AI) picks, per scene, an effect look and writes its words (`schemas.SceneEffect`).
This module decides what stands. A scene that fails ANY check falls back to plain text, never to
other words, and the reason is a stable warning `<code>:clip_<i>` for the storyboard:

1. the look is in the handbook (`effect_look_unknown`) and its scene is in the video
   (`effect_scene_unknown`), once per scene (`effect_scene_duplicate`);
2. the project knowledge gate (`knowledge_gate`): a general install with no approved knowledge may
   only use the safe looks (`project_knowledge_missing`, plus the bare code once for the board);
3. the look's needs: the extra `seg` (`effect_seg_off`), an action the scene facts list
   (`effect_action_fact_missing`), a verified picture for m12 (`m12_no_inset`);
3b. the scene allows the look (`effect_scene_not_ready`): m8 needs the scene's `people_track`;
4. the words (`effect_text_check`): limits, names in the approved book with evidence in the scene;
5. what the renderer's own measures refused (room, size, covered, contrast, camera: the lanes'
   `feasible_*` reasons `<code>: <words>`), carried over by `block_warning`;
6. the video's budget, in scene order, the earlier scene wins: the same look twice, the standout
   looks by length, the scenes that may wear a new look at all, two looks that may not stand side by
   side, the gap between two standout looks.

Nothing here measures a picture: the geometry is the renderer's (`rendering/chu_moi_place`,
`seg_looks`). The thresholds are `planning/thresholds.py`, the table of looks is
`planning/look_spec.py`.
"""

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field

from vian_studio.config import Settings, get_settings
from vian_studio.planning.effect_ready import registry_from_settings
from vian_studio.planning.effect_text_check import (
    NameBook,
    NameEvidence,
    check_effect_text,
    fold,
)
from vian_studio.planning.knowledge_gate import KNOWLEDGE_MISSING, approved_knowledge, gate_is_open
from vian_studio.planning.look_spec import M12, LookRegistry, LookSpec, default_registry
from vian_studio.planning.schemas import SceneEffect, Timeline
from vian_studio.planning.thresholds import (
    PlanThresholds,
    for_settings,
    gap_scenes,
    prominent_cap,
)

LOOK_UNKNOWN = "effect_look_unknown"
SCENE_UNKNOWN = "effect_scene_unknown"
SCENE_DUPLICATE = "effect_scene_duplicate"
NOT_READY = "effect_not_ready"
SCENE_NOT_READY = (
    "effect_scene_not_ready"  # the scene lacks what the look needs (LookSpec.scene_needs)
)
SEG_OFF = "effect_seg_off"
ACTION_FACT_MISSING = "effect_action_fact_missing"
IMAGE_UNVERIFIED = "effect_image_unverified"
M12_NO_INSET = "m12_no_inset"  # the code of lane B1b, kept for m12
LOOK_MAX_PER_VIDEO = "effect_look_max_per_video"
PROMINENT_REPEAT = "effect_prominent_repeat"
PROMINENT_CAP = "effect_prominent_cap"
TOTAL_CAP = "effect_total_cap"
ADJACENT_PAIR = "effect_adjacent_pair"
PROMINENT_GAP = "effect_prominent_gap"
RENDER_BLOCKED = "effect_blocked"  # a renderer reason that has no code of its own
_CODE = re.compile(r"[a-z][a-z0-9_]*")


def block_warning(reason: str, clip_index: int) -> str:
    """The storyboard warning of a renderer reason `<code>: <words>` (the `blocked()` strings of
    the look lanes): `<code>:clip_<i>`. A reason with no code gets `effect_blocked`."""
    code, sep, _ = reason.partition(": ")
    return f"{code if sep and _CODE.fullmatch(code) else RENDER_BLOCKED}:clip_{clip_index}"


def _code_of(reason: str) -> str:
    code, sep, _ = reason.partition(": ")
    return code if sep and _CODE.fullmatch(code) else RENDER_BLOCKED


@dataclass(frozen=True)
class SceneFacts:
    """What the review knows of one scene of the video (the measured facts, not a kind of scene)."""

    clip_index: int
    scene_id: str
    actions: tuple[
        str, ...
    ] = ()  # actions the scene data lists (`nhip`, tags): what m8-like looks hang on
    evidence: NameEvidence = field(default_factory=NameEvidence)
    # look id -> the reason `<code>: <words>` the renderer's feasibility check gave for this scene
    render_blocks: Mapping[str, str] = field(default_factory=dict)
    # What the scene was measured for (`effect_ready.scene_measures`): m8 needs `people_track`. A
    # scene not measured is not feasible for the looks that need it, never "unknown, so allowed".
    measured: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ReviewContext:
    scenes: Sequence[SceneFacts]  # in timeline order
    registry: LookRegistry
    thresholds: PlanThresholds
    book: NameBook = field(default_factory=NameBook)
    duration_ms: int | None = None
    knowledge_open: bool = True
    seg_enabled: bool = False
    verified_images: Collection[str] = ()  # ids of the pictures m12 may show


@dataclass(frozen=True)
class EffectDecision:
    scene_id: str
    clip_index: int | None
    requested: str
    accepted: SceneEffect | None  # None: the scene is plain text
    code: str | None  # why it is not accepted
    warning: str | None


@dataclass(frozen=True)
class ReviewResult:
    decisions: tuple[EffectDecision, ...]
    warnings: tuple[str, ...]

    @property
    def accepted(self) -> list[SceneEffect]:
        return [d.accepted for d in self.decisions if d.accepted is not None]


def settings_context(settings: Settings | None = None) -> dict[str, object]:
    """The parts of a `ReviewContext` that come from the install (registry, thresholds, gate, extra
    `seg`, approved names). The caller adds the scenes, the catalogue terms and the length."""
    settings = settings or get_settings()
    knowledge = approved_knowledge(settings)
    return {
        "registry": registry_from_settings(settings) or default_registry(),
        "thresholds": for_settings(settings),
        "knowledge_open": gate_is_open(settings),
        "seg_enabled": bool(getattr(settings, "seg_enabled", False)),
        "knowledge_names": tuple(knowledge.names) if knowledge else (),
    }


def scenes_of(
    timeline: Timeline, facts: Mapping[str, SceneFacts | Mapping[str, object]] | None = None
) -> list[SceneFacts]:
    """The scenes of `timeline` in order, each with its facts from `facts` (by scene id; a mapping
    of SceneFacts fields without the index and the id is accepted too)."""
    out: list[SceneFacts] = []
    for index, clip in enumerate(timeline.tracks.video):
        given = (facts or {}).get(clip.scene_id)
        if isinstance(given, SceneFacts):
            out.append(
                SceneFacts(
                    index,
                    clip.scene_id,
                    given.actions,
                    given.evidence,
                    given.render_blocks,
                    given.measured,
                )
            )
        elif isinstance(given, Mapping):
            out.append(SceneFacts(index, clip.scene_id, **given))  # type: ignore[arg-type]
        else:
            out.append(SceneFacts(index, clip.scene_id))
    return out


def _single_problem(
    effect: SceneEffect, spec: LookSpec, scene: SceneFacts, ctx: ReviewContext
) -> str | None:
    """The first reason this effect cannot stand on its own (before the budget of the video)."""
    if spec.needs_seg and not ctx.seg_enabled:
        return SEG_OFF
    if spec.needs_action_fact:
        basis = fold(effect.basis or "")
        if not basis or basis not in {fold(a) for a in scene.actions}:
            return ACTION_FACT_MISSING
    if spec.needs_scene_ref_image and (
        effect.image_ref is None or effect.image_ref not in set(ctx.verified_images)
    ):
        return M12_NO_INSET if spec.look_id == M12 else IMAGE_UNVERIFIED
    problems = check_effect_text(spec, effect, names=ctx.book, evidence=scene.evidence)
    if problems:
        return problems[0].code
    blocked = scene.render_blocks.get(spec.look_id)
    if blocked:  # the renderer lane's own refusal of this scene, its code kept (effect_feasible)
        return f"{SCENE_NOT_READY}:{_code_of(blocked)}"
    return None


def review_scene_effects(effects: Sequence[SceneEffect], ctx: ReviewContext) -> ReviewResult:
    """Decide which of the planner's `effects` stand. See the module text for the order."""
    index_of = {scene.scene_id: scene for scene in ctx.scenes}
    decisions: dict[int, EffectDecision] = {}
    survivors: list[tuple[int, SceneFacts, SceneEffect, LookSpec]] = []
    seen_scene: set[str] = set()

    def refuse(position: int, effect: SceneEffect, scene: SceneFacts | None, code: str) -> None:
        warning = (
            f"{code}:clip_{scene.clip_index}"
            if scene is not None
            else f"{code}:scene_{effect.scene_id}"
        )
        decision = EffectDecision(
            effect.scene_id,
            scene.clip_index if scene else None,
            effect.look_id,
            None,
            code,
            warning,
        )
        decisions[position] = decision

    for position, effect in enumerate(effects):
        scene = index_of.get(effect.scene_id)
        if scene is None:
            refuse(position, effect, None, SCENE_UNKNOWN)
            continue
        if effect.scene_id in seen_scene:
            refuse(position, effect, scene, SCENE_DUPLICATE)
            continue
        seen_scene.add(effect.scene_id)
        spec = ctx.registry.get(effect.look_id)
        if spec is None:
            refuse(position, effect, scene, LOOK_UNKNOWN)
        elif not spec.ready:  # listed by the handbook but nothing draws it (or it says not ready)
            refuse(position, effect, scene, NOT_READY)
        elif not ctx.knowledge_open and not spec.safe_without_knowledge:
            refuse(position, effect, scene, KNOWLEDGE_MISSING)
        elif spec.scene_needs - scene.measured:  # the scene was not measured for what it needs
            refuse(position, effect, scene, SCENE_NOT_READY)
        elif (problem := _single_problem(effect, spec, scene, ctx)) is not None:
            refuse(position, effect, scene, problem)
        else:
            survivors.append((position, scene, effect, spec))

    # the video's budget, in scene order: the earlier scene wins
    survivors.sort(key=lambda item: item[1].clip_index)
    prominent_limit = prominent_cap(ctx.duration_ms, ctx.thresholds)
    gap = gap_scenes(ctx.duration_ms, ctx.thresholds)
    kept: dict[int, SceneEffect] = {}  # clip index -> effect
    spec_at: dict[int, LookSpec] = {}
    used: dict[str, int] = {}
    prominent_used = 0
    last_prominent: int | None = None
    for position, scene, effect, spec in survivors:
        i = scene.clip_index
        code: str | None = None
        previous = spec_at.get(i - 1)
        if spec.max_per_video is not None and used.get(spec.look_id, 0) >= spec.max_per_video:
            code = LOOK_MAX_PER_VIDEO
        elif spec.prominent and used.get(spec.look_id, 0) >= ctx.thresholds.prominent_max_same:
            code = PROMINENT_REPEAT
        elif len(kept) >= ctx.thresholds.max_new_scenes:
            code = TOTAL_CAP
        elif spec.prominent and prominent_used >= prominent_limit:
            code = PROMINENT_CAP
        elif previous is not None and ctx.registry.forbidden_pair(previous.look_id, spec.look_id):
            code = ADJACENT_PAIR
        elif (
            spec.prominent
            and gap > 0
            and last_prominent is not None
            and sum(1 for k in range(last_prominent + 1, i) if k not in kept) < gap
        ):
            code = PROMINENT_GAP
        if code is not None:
            refuse(position, effect, scene, code)
            continue
        kept[i] = effect
        spec_at[i] = spec
        used[spec.look_id] = used.get(spec.look_id, 0) + 1
        if spec.prominent:
            prominent_used += 1
            last_prominent = i
        decisions[position] = EffectDecision(effect.scene_id, i, effect.look_id, effect, None, None)

    ordered = tuple(decisions[p] for p in sorted(decisions))
    # a closed gate is said once for the board, whatever the planner chose (it may well have
    # followed the safe list), and per scene when a look is dropped for it
    warnings: list[str] = [] if ctx.knowledge_open else [KNOWLEDGE_MISSING]
    warnings += [d.warning for d in ordered if d.warning]
    return ReviewResult(ordered, tuple(dict.fromkeys(warnings)))
