"""Which looks are READY (B5 round 6; decision 19/12, point 3).

A look is offered to the planner and accepted by the review only when ALL of these hold; one missing
and it is not in the prompt (and a planner's choice of it is turned into plain text):

1. it is in the registry: the handbook (`hieu_ung.json`) lists it and says `san_sang: true`, a
   renderer is registered for it, and every `kieu` of its row could be read (`look_spec`);
2. it is LIVE in the studio: its renderer is in the live base (`LIVE_BASE`, `LIVE_LOOKS`);
3. the effect book (`Settings.effect_rules`) has a use and an avoid rule for it. The
   rules are read as DATA, yes or no: their words are never copied into the prompt (the user
   forbids fixed effect text, decision 132);
4. the SCENE allows it (`LookSpec.scene_needs`): m8 needs the scene to have been through the
   `people_track` backfill of lane B1b (`regions["people_track"]` present). A scene that was not is
   not feasible for m8 (not "unknown, so offer it"). Condition 4 is per scene and lives in
   `effect_prompt` (the offer), `effect_review` (the check) and `effect_guard.scene_effect_facts`.

Conditions 1-3 are decided here, once, for the whole install: `registry_from_settings` is the ONE
function every road (the script prompt, the review of a draft, every later save) takes its table
from (a test keeps it so).
"""

import importlib
import logging
import re
import unicodedata
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from vian_studio.config import Settings
from vian_studio.planning.look_spec import (
    NEED_PEOPLE_TRACK,
    LookRegistry,
    LookSpecError,
    load_registry,
)

logger = logging.getLogger(__name__)

# The commit of the studio that is LIVE (the merge-base the effect lanes are judged against).
LIVE_BASE = "59927f9"
# The looks whose renderer is in `LIVE_BASE`. None today: the text looks m1-m12, style 3 (video in
# text) and styles 4-5 (sticker, behind) are all on lane branches that are not merged, so none is
# live. A look is added HERE when its lane is merged and live, in the same commit that moves
# `LIVE_BASE`; `tests/unit/planning/test_effect_ready_gate.py` checks the set against the tree of
# `LIVE_BASE` (git), so it cannot drift.
LIVE_LOOKS: frozenset[str] = frozenset()

WHY_NOT_LIVE = "not_live"
WHY_NO_RULES = "no_use_avoid_rules"
WHY_NOT_LISTED = "not_in_handbook"

# What a scene was measured for (the keys are LookSpec.scene_needs values) -> the function of the
# renderer lane (`rendering.chu_moi_place`) that says so
MEASURE_CHECKS: Mapping[str, str] = {NEED_PEOPLE_TRACK: "m8_people_tracked"}


# ------------------------------------------------------------------------------ the effect book


RULE_LINE_MAX = 160  # one line of use / avoid per look (decision, A)
_USE, _AVOID = "dùng: ", "; tránh: "
_ELLIPSIS = "…"


@dataclass(frozen=True)
class RulesBook:
    """For each effect the effect book gives a use AND an avoid rule: the one line that says both
    (`compose_rule`). A look that is not here has no rules."""

    lines: Mapping[str, str] = field(default_factory=dict)
    source: str = ""

    @property
    def ids(self) -> frozenset[str]:
        return frozenset(self.lines)

    def has(self, look_id: str) -> bool:
        return look_id in self.lines

    def line(self, look_id: str) -> str:
        return self.lines.get(look_id, "")


def _cut(text: str, cap: int) -> str:
    """`text` in at most `cap` characters: cut at a word and marked with an ellipsis."""
    if len(text) <= cap:
        return text
    body = text.rstrip(_ELLIPSIS)[: max(cap - 1, 0)]
    space = body.rfind(" ")
    if space >= cap // 2:
        body = body[:space]
    return body.rstrip(" ,;:") + _ELLIPSIS


def compose_rule(use: str, avoid: str, limit: int = RULE_LINE_MAX) -> str:
    """ "dùng: <use>; tránh: <avoid>" in at most `limit` characters. When it is too long each half
    keeps its share: a short half stays whole and the other takes what is left, two long halves
    take half each."""
    use, avoid = " ".join(use.split()), " ".join(avoid.split())
    room = max(limit - len(_USE) - len(_AVOID), 2)
    if len(use) + len(avoid) > room:
        half = room // 2
        if len(use) <= half:
            avoid = _cut(avoid, room - len(use))
        elif len(avoid) <= half:
            use = _cut(use, room - len(avoid))
        else:
            use, avoid = _cut(use, room - half), _cut(avoid, half)
    return f"{_USE}{use}{_AVOID}{avoid}"


def fit_rule(line: str, limit: int) -> str:
    """A rule line made by `compose_rule`, shortened again to at most `limit` characters (both
    halves stay)."""
    if len(line) <= limit:
        return line
    use, sep, avoid = line.removeprefix(_USE).partition(_AVOID)
    return compose_rule(use, avoid, limit) if sep else _cut(line, limit)


_CELL_EMPTY = re.compile(r"^[\s\-–—.]*$")
_ID = re.compile(r"[a-z][a-z0-9_]*")


def _fold(text: str) -> str:
    plain = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(c for c in plain if not unicodedata.combining(c))


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _meaningful(cell: str) -> bool:
    return not _CELL_EMPTY.match(cell) and "thieu o nguon" not in _fold(cell)


def parse_rules(text: str) -> RulesBook:
    """The looks of the effect book that have both a "Nên dùng khi" and a "Tránh khi" cell that says
    something (empty, a dash and "Thiếu ở nguồn" say nothing), each with its rule line. A table is
    read by its header; the id of a row is its first cell exactly (`m8`, `video_in_text`): the
    numbers of the old text looks (1-31) are not ids of the new looks."""
    found: dict[str, str] = {}
    use_at = avoid_at = None
    for line in text.splitlines():
        if not line.lstrip().startswith("|"):
            use_at = avoid_at = None
            continue
        cells = _cells(line)
        folded = [_fold(c) for c in cells]
        if "nen dung khi" in folded and "tranh khi" in folded:
            use_at, avoid_at = folded.index("nen dung khi"), folded.index("tranh khi")
            continue
        if use_at is None or avoid_at is None or max(use_at, avoid_at) >= len(cells):
            continue
        code = cells[0].strip("`* ").lower()
        if _ID.fullmatch(code) and _meaningful(cells[use_at]) and _meaningful(cells[avoid_at]):
            found[code] = compose_rule(cells[use_at], cells[avoid_at])
    return RulesBook(found)


def load_rules(path: Path | None) -> RulesBook:
    """The rules of the effect book at `path`. No path, a missing or an unreadable file: no rules
    (and a look without rules is not ready)."""
    if path is None:
        return RulesBook()
    try:
        return replace(parse_rules(Path(path).read_text(encoding="utf-8")), source=str(path))
    except (OSError, ValueError) as error:
        logger.warning("effect book not read, no look has rules: %s", error)
        return RulesBook()


# --------------------------------------------------------------------------------- the registry


def apply_readiness(
    registry: LookRegistry, *, live: Collection[str], rules: RulesBook
) -> LookRegistry:
    """`registry` with conditions 2 and 3 (and "the handbook lists it") laid over the ready flag
    the handbook and the renderers gave each look; `LookSpec.not_ready` names every reason."""
    judged_by_handbook = registry.source != "default"
    specs: dict[str, Any] = {}
    for look_id, spec in registry.specs.items():
        why = list(spec.not_ready)
        if judged_by_handbook and look_id not in registry.listed:
            why.append(WHY_NOT_LISTED)
        if look_id not in live:
            why.append(WHY_NOT_LIVE)
        if not rules.has(look_id):
            why.append(WHY_NO_RULES)
        specs[look_id] = replace(
            spec,
            ready=spec.ready and not why,
            not_ready=tuple(why),
            rule_line=rules.line(look_id),
        )
    return replace(registry, specs=specs)


def readiness_report(registry: LookRegistry) -> dict[str, tuple[str, ...]]:
    """Every look that is not ready, with the reasons."""
    return {i: s.not_ready for i, s in registry.specs.items() if not s.ready}


_logged: set[tuple[str, ...]] = set()


def _log_once(registry: LookRegistry) -> None:
    report = readiness_report(registry)
    key = (
        registry.source,
        *registry.warnings,
        *(f"{look}={','.join(why)}" for look, why in sorted(report.items())),
    )
    if key in _logged:
        return
    _logged.add(key)
    for warning in registry.warnings:
        logger.warning("effect handbook %s: %s", registry.source, warning)
    logger.info(
        "effect looks ready: %s; not ready: %s",
        sorted(i for i, s in registry.specs.items() if s.ready),
        {look: list(why) for look, why in sorted(report.items())},
    )


def registry_from_settings(settings: Settings) -> LookRegistry | None:
    """THE table of looks of this install, or None when the effect step is off: no handbook file
    configured, missing or broken (logged). Every road takes its table from here: the handbook
    through `load_registry`, then `apply_readiness` with the live looks and the effect book."""
    path = settings.effect_handbook
    if path is None or not Path(path).is_file():
        return None
    try:
        registry = load_registry(Path(path))
    except LookSpecError as error:
        logger.warning("effect handbook not used: %s", error)
        return None
    registry = apply_readiness(registry, live=LIVE_LOOKS, rules=load_rules(settings.effect_rules))
    _log_once(registry)
    return registry


# ------------------------------------------------------------------------------------ the scene


def scene_measures(scene: object, settings: Settings | None = None) -> frozenset[str]:
    """What a scene was measured for. `people_track` when the renderer lane says the track pass has
    looked at every moment of the scene: `chu_moi_place.m8_people_tracked`, which is
    `intelligence.regions.people_tracked` (`track_version` == `TRACK_VERSION`, an entry for every
    moment, `track_cuts_ms`). ONE source: this module does not read the regions itself, so a change
    of the track format moves the offer, the review and the renderer together. A scene tracked in an
    older format, with no keyframes, no regions, or a lane that is not in the install, was not."""
    place = importlib.import_module("vian_studio.rendering.chu_moi_place") if _has_lane() else None
    if place is None:
        return frozenset()
    return frozenset(
        need for need, check in MEASURE_CHECKS.items() if getattr(place, check)(scene, settings)
    )


def _has_lane() -> bool:
    from vian_studio.planning import effect_feasible

    return effect_feasible._lane("chu_moi_place") is not None
