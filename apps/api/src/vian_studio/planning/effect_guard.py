"""Every road that stores a timeline goes through the review of its `scene_effects` (B5, round 1,
decision 120): the script step, a rewrite, the editor, every API that writes
`Timeline.data`.

Only what the code accepted is stored; whatever it refused or cannot judge is dropped and said in a
stable code that joins the warnings of the video:

- the effect step is OFF (no handbook file, or the effect block did not fit the prompt): the
  field the planner may have added anyway is removed (`effect_step_off`);
- the step is ON: the effects are judged by `effect_review.review_scene_effects` with the context of
  the project (catalogue and approved-knowledge names, the gate, the extra `seg`, the facts of each
  scene) and only `accepted` is kept; a closed gate says `project_knowledge_missing` once.

The work is done on the stored JSON (`review_stored`), so a draft that is not a validated
`Timeline` (the editor writes dicts) is judged the same way. `install()` hooks it into the session
flush for every `Timeline` row whose data carries `scene_effects`, so no writer can forget it.
"""

import logging
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError
from sqlalchemy import event, inspect, select
from sqlalchemy.orm import Session, selectinload, sessionmaker

from vian_studio.config import Settings, get_settings
from vian_studio.intelligence.corrections import SceneCorrection, corrected_tags, load_corrections
from vian_studio.planning.claims import menu_terms
from vian_studio.planning.effect_feasible import effect_block, round_labels_of
from vian_studio.planning.effect_ready import registry_from_settings, scene_measures
from vian_studio.planning.effect_review import (
    ReviewContext,
    SceneFacts,
    review_scene_effects,
    settings_context,
)
from vian_studio.planning.effect_text_check import NameBook, NameEvidence
from vian_studio.planning.look_spec import LookRegistry
from vian_studio.planning.schemas import SceneEffect

logger = logging.getLogger(__name__)

STEP_OFF = "effect_step_off"
EFFECT_INVALID = "effect_invalid"
SCENE_EFFECTS_KEY = "scene_effects"


@dataclass(frozen=True)
class SceneInfo:
    """What the review needs of a scene besides the timeline: its tags and its pace."""

    tags: tuple[str, ...] = ()
    nhip: Mapping[str, Any] | None = None
    # what the scene was measured for (`effect_ready.scene_measures` of its regions)
    measured: frozenset[str] = frozenset()
    # the scene row itself, so the renderer lane's check can be asked about it with the real words
    # (`effect_feasible.effect_block`); None: not judged by the renderer
    row: Any = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class StoredReview:
    effects: list[SceneEffect]
    warnings: list[str] = field(default_factory=list)
    changed: bool = False


def handbook_registry(settings: Settings) -> LookRegistry | None:
    """The table of looks of this install (handbook, live looks and effect book applied, see
    `effect_ready`), or None when the effect step is off: no handbook file configured, missing, or
    broken (logged)."""
    return registry_from_settings(settings)


def scene_actions(info: SceneInfo | None) -> tuple[str, ...]:
    """The actions the scene data lists: its tags, when the scene has a stretch in action."""
    if info is None or not info.nhip or not info.nhip.get("dong"):
        return ()
    return info.tags


def scene_effect_facts(
    tags: Sequence[str],
    nhip: Mapping[str, Any] | None,
    *,
    measured: Collection[str] = frozenset(),
    registry: LookRegistry | None = None,
    feasible: Collection[str] | None = None,
) -> dict[str, Any] | None:
    """What the prompt tells the planner of a scene for the effect step (`dk_hieu_ung`): the
    actions it may tie a look to (`hanh_dong`, for `basis`) and, for the looks that need the scene
    to have been measured (m8: `people_track`), `kha_thi`: the ones THIS scene allows. A scene not
    measured is never invited to such a look, and carries nothing for it. Nothing when it has
    neither.

    `feasible`: the looks the renderer lanes' own checks found feasible on this scene
    (`effect_feasible`); `kha_thi` then lists every ready look in it (that needs of the scene only
    what the scene was measured for). None (not checked): only the looks that need the scene
    measured."""
    actions = scene_actions(SceneInfo(tuple(tags), nhip))
    facts: dict[str, Any] = {"hanh_dong": list(actions)} if actions else {}
    have = frozenset(measured)
    checked = None if feasible is None else frozenset(feasible)
    listed = [
        look_id
        for look_id, spec in (registry.specs if registry else {}).items()
        if spec.ready
        and spec.scene_needs <= have
        and (spec.scene_needs if checked is None else look_id in checked)
    ]
    if listed:
        facts["kha_thi"] = listed
    return facts or None


def _scene_names(data: Mapping[str, Any]) -> dict[str, set[str]]:
    """Scene id -> the dish names a claim that is not flagged for review verified for it."""
    names: dict[str, set[str]] = {}
    for claim in data.get("claims") or []:
        if not isinstance(claim, Mapping) or claim.get("kind") != "dish_name":
            continue
        name = " ".join(str(claim.get("dish_name") or "").split())
        if not name or claim.get("human_review"):
            continue
        for item in claim.get("evidence") or []:
            if isinstance(item, Mapping) and item.get("kind") == "scene_text":
                names.setdefault(str(item.get("ref")), set()).add(name)
    return names


def _duration_ms(data: Mapping[str, Any]) -> int | None:
    clips = (data.get("tracks") or {}).get("video") or []
    try:
        return sum(int(c["source_out_ms"]) - int(c["source_in_ms"]) for c in clips) or None
    except (KeyError, TypeError, ValueError):
        return None


def _render_blocks(
    effects: Sequence[SceneEffect],
    registry: LookRegistry,
    scenes: Mapping[str, SceneInfo],
    settings: Settings,
    round_labels: Collection[str] | None,
) -> dict[str, dict[str, str]]:
    """Scene id -> look id -> the renderer lane's refusal, for the effects whose scene row is known:
    the lane's own check asked with the words the planner wrote (`effect_feasible`). A scene with
    no row is not judged here; a scene with no effect is not asked."""
    out: dict[str, dict[str, str]] = {}
    for effect in effects:
        info, spec = scenes.get(effect.scene_id), registry.get(effect.look_id)
        if info is None or info.row is None or spec is None or not spec.ready:
            continue
        why = effect_block(info.row, spec, effect, settings, round_labels)
        if why:
            out.setdefault(effect.scene_id, {})[effect.look_id] = why
    return out


def review_stored(
    data: Mapping[str, Any],
    *,
    settings: Settings,
    terms: Mapping[str, str],
    scenes: Mapping[str, SceneInfo],
    offered: bool | None = None,
    always: bool = False,
    round_labels: Collection[str] | None = None,
) -> StoredReview:
    """Judge the `scene_effects` of stored timeline `data`. `offered`: was the effect step in the
    prompt (None: it is when the handbook is configured). `always`: review even an empty list, so
    the board still says a closed gate (the script step does; a later edit does not)."""
    raw = data.get(SCENE_EFFECTS_KEY) or []
    registry = handbook_registry(settings)
    if registry is None or offered is False:
        return StoredReview([], [STEP_OFF] if raw else [], changed=bool(raw))
    if not raw and not always:
        return StoredReview([], [], changed=False)
    effects: list[SceneEffect] = []
    warnings: list[str] = []
    for item in raw:
        try:
            effects.append(SceneEffect.model_validate(item))
        except ValidationError:
            warnings.append(EFFECT_INVALID)
    clips = (data.get("tracks") or {}).get("video") or []
    named = _scene_names(data)
    blocks = _render_blocks(effects, registry, scenes, settings, round_labels)
    facts = [
        SceneFacts(
            index,
            str(clip.get("scene_id")),
            actions=scene_actions(scenes.get(str(clip.get("scene_id")))),
            evidence=NameEvidence(scene_names=frozenset(named.get(str(clip.get("scene_id")), ()))),
            render_blocks=blocks.get(str(clip.get("scene_id")), {}),
            measured=(scenes.get(str(clip.get("scene_id"))) or SceneInfo()).measured,
        )
        for index, clip in enumerate(clips)
    ]
    part = settings_context(settings)
    knowledge_names = part.pop("knowledge_names")
    ctx = ReviewContext(
        scenes=facts,
        book=NameBook(menu_terms=dict(terms), knowledge_names=tuple(knowledge_names)),  # type: ignore[arg-type]
        duration_ms=_duration_ms(data),
        **part,  # type: ignore[arg-type]
    )
    result = review_scene_effects(effects, ctx)
    kept = result.accepted
    warnings += list(result.warnings)
    changed = len(kept) != len(raw) or bool(warnings)
    return StoredReview(kept, list(dict.fromkeys(warnings)), changed=changed)


# ------------------------------------------------------------------------------ database parts


def approved_menu_terms(session: Session) -> dict[str, str]:
    """Undeclared-name terms from every item of the approved catalogue snapshot."""
    from vian_studio.repositories import BrandSnapshotRepository

    items = BrandSnapshotRepository(session).approved_menu_items()
    return menu_terms(
        (item.canonical_name, [a for a in item.aliases if isinstance(a, str)]) for item in items
    )


def scene_tags(scene: Any, correction: SceneCorrection | None) -> tuple[str, ...]:
    """The tags of a scene as the planner reads them: what the user corrected wins (a dish word the
    user took out of a tag is out of it). The ONE function every road uses: the shortlist the
    planner is shown, the review of the draft and the review at every later save (decision
    136)."""
    return corrected_tags(tuple(sorted({tag.tag for tag in scene.tags})), correction)


def scene_effect_info(scene: Any, correction: SceneCorrection | None) -> SceneInfo:
    """What the effect step knows of a scene: its corrected tags and its pace."""
    from vian_studio.intelligence.cut_profile import prompt_pace

    return SceneInfo(
        scene_tags(scene, correction),
        prompt_pace(scene.cut_profile),
        scene_measures(scene),
        scene,
    )


def scene_infos(session: Session, scene_ids: Collection[str]) -> dict[str, SceneInfo]:
    """The corrected tags and the pace of the given scenes (ids that are not scenes are skipped);
    the user's corrections come from the same lessons the shortlist reads."""
    from vian_studio.models import Scene

    ids: list[uuid.UUID] = []
    for raw in scene_ids:
        try:
            ids.append(uuid.UUID(str(raw)))
        except ValueError:
            continue
    if not ids:
        return {}
    rows = list(
        session.scalars(select(Scene).where(Scene.id.in_(ids)).options(selectinload(Scene.tags)))
    )
    corrections = load_corrections(session, [scene.id for scene in rows])
    return {str(s.id): scene_effect_info(s, corrections.get(s.id)) for s in rows}


def review_in_session(
    session: Session,
    data: Mapping[str, Any],
    *,
    settings: Settings | None = None,
    offered: bool | None = None,
    always: bool = False,
) -> StoredReview:
    """`review_stored` with the catalogue and the scenes read from `session`."""
    settings = settings or get_settings()
    raw = data.get(SCENE_EFFECTS_KEY) or []
    if handbook_registry(settings) is None or offered is False or (not raw and not always):
        return review_stored(
            data, settings=settings, terms={}, scenes={}, offered=offered, always=always
        )
    clips = (data.get("tracks") or {}).get("video") or []
    # m7's check needs the project's "round" words: read only when m7 is among the effects, through
    # a short session of its own on the same connection pool
    wants_round = any(isinstance(e, Mapping) and e.get("look_id") == "m7" for e in raw)
    labels = (
        round_labels_of(sessionmaker(bind=session.get_bind()), settings) if wants_round else None
    )
    return review_stored(
        data,
        settings=settings,
        terms=approved_menu_terms(session),
        scenes=scene_infos(session, [str(c.get("scene_id")) for c in clips]),
        offered=offered,
        always=always,
        round_labels=labels,
    )


def apply_to_data(data: dict[str, Any], review: StoredReview) -> dict[str, Any]:
    """`data` with only the accepted effects (the key is left out when none stands)."""
    out = {k: v for k, v in data.items() if k != SCENE_EFFECTS_KEY}
    if review.effects:
        out[SCENE_EFFECTS_KEY] = [e.model_dump(mode="json") for e in review.effects]
    return out


def _add_warnings(report: Mapping[str, Any] | None, codes: Sequence[str]) -> dict[str, Any]:
    out = dict(report or {})
    warnings = list(out.get("warnings") or [])
    out["warnings"] = warnings + [c for c in codes if c not in warnings]
    return out


def guard_row(session: Session, row: Any, settings: Settings | None = None) -> bool:
    """Review the effects of one stored `Timeline` row in place. True when it changed."""
    data = row.data
    if not isinstance(data, dict) or not data.get(SCENE_EFFECTS_KEY):
        return False
    review = review_in_session(session, data, settings=settings)
    if not review.changed:
        return False
    row.data = apply_to_data(data, review)
    row.validation_report = _add_warnings(row.validation_report, review.warnings)
    return True


_installed: list[Callable[..., None]] = []


def _before_flush(session: Session, flush_context: Any, instances: Any) -> None:
    from vian_studio.models import Timeline

    for row in [*session.new, *session.dirty]:
        if not isinstance(row, Timeline):
            continue
        if row in session.dirty and not inspect(row).attrs.data.history.has_changes():
            continue
        guard_row(session, row)


def install() -> None:
    """Hook the review into the flush of every session (once)."""
    if not _installed:
        event.listen(Session, "before_flush", _before_flush)
        _installed.append(_before_flush)
