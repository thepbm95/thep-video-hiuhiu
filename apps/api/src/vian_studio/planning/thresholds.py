"""The numbers the planner's check of the chosen effects uses (B5), in ONE place.

Every number is a SAFE DEFAULT, not a fact about any footage (decision 4, 92): how many
standout looks a video may have by its length, how many scenes may wear a new look at all, the gap
between two standout looks. The planner (the AI) decides which scene suits which look; the code only
holds the line here and downgrades a scene to plain text with a stable warning code.

A function that takes `limits` reads these; a project may override any of them with a dict (the
project's approved knowledge, filled by B8: `project_overrides`). Unknown keys and values of the
wrong type are refused, so a typo cannot pass silently.

NOTE (merge): lane B1b has `rendering/thresholds.py` (class `Thresholds`,
`thresholds_from`) and lane B3 has `rendering/thresholds.py` (class `SegThresholds`,
`with_overrides`,
`project_overrides`, `for_settings`). This file keeps the same function names (`thresholds_from`,
`with_overrides`, `project_overrides`, `for_settings`) and owns only the names starting with
`prominent_`, `max_new_` and `gap_`, so the three can join in one module (or stay apart) without
a clash.
"""

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import Any

from vian_studio.config import Settings


@dataclass(frozen=True)
class PlanThresholds:
    # standout looks a video may have, by its length (decision 4: <= 19 s: 1; 20-30 s: 2;
    # 31-40 s: 3). A video longer than 40 s keeps the last number.
    prominent_cap_short: int = 1
    prominent_cap_mid: int = 2
    prominent_cap_long: int = 3
    prominent_cap_default: int = 2  # when the length is not known
    prominent_mid_from_ms: int = 20_000
    prominent_long_from_ms: int = 31_000
    # scenes that may wear any new look (standout or accent): decision 4 says "4-5", the design's
    # upper number is taken so a good plan is not cut; every other scene stays plain text.
    max_new_scenes: int = 5
    # the same standout look may not come twice in a video (design): 1 = once
    prominent_max_same: int = 1
    # scenes of plain text between two standout looks in a long video (design: >= 1 for 31-40 s)
    gap_scenes_long: int = 1


DEFAULT_THRESHOLDS = PlanThresholds()
_KINDS = {f.name: type(getattr(DEFAULT_THRESHOLDS, f.name)) for f in fields(PlanThresholds)}


def prominent_cap(duration_ms: int | None, limits: PlanThresholds | None = None) -> int:
    """The most standout looks a video of `duration_ms` may have."""
    th = limits or DEFAULT_THRESHOLDS
    if duration_ms is None:
        return th.prominent_cap_default
    if duration_ms >= th.prominent_long_from_ms:
        return th.prominent_cap_long
    if duration_ms >= th.prominent_mid_from_ms:
        return th.prominent_cap_mid
    return th.prominent_cap_short


def gap_scenes(duration_ms: int | None, limits: PlanThresholds | None = None) -> int:
    """Plain scenes required between two standout looks (only in a long video)."""
    th = limits or DEFAULT_THRESHOLDS
    if duration_ms is not None and duration_ms >= th.prominent_long_from_ms:
        return th.gap_scenes_long
    return 0


def with_overrides(base: PlanThresholds, overrides: Mapping[str, Any] | None) -> PlanThresholds:
    """`base` with the project's own numbers. ValueError for a name that is not a threshold or a
    value of the wrong type (a bool is no number; a float with a fraction is no whole number)."""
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


def thresholds_from(overrides: "Mapping[str, Any] | PlanThresholds | None") -> PlanThresholds:
    """The thresholds to use: the defaults, with `overrides` (a dict by field name) on top."""
    if isinstance(overrides, PlanThresholds):
        return overrides
    return with_overrides(DEFAULT_THRESHOLDS, overrides)


def project_overrides(settings: Settings) -> Mapping[str, Any] | None:
    """THE SEAM: the thresholds the project's approved knowledge changes (B8), or None. It reads the
    approved knowledge through `planning.knowledge_gate`; nothing there fills it yet."""
    from vian_studio.planning.knowledge_gate import approved_knowledge

    knowledge = approved_knowledge(settings)
    if knowledge is None:
        return None
    mine = {k: v for k, v in knowledge.thresholds.items() if k in _KINDS}
    return mine or None


def for_settings(settings: Settings) -> PlanThresholds:
    """The thresholds of this install: the defaults and the project's overrides on top."""
    return with_overrides(DEFAULT_THRESHOLDS, project_overrides(settings))
