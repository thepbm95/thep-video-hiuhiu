"""`scene_measures` has ONE source for "m8's scene was looked at": the lane's own
`chu_moi_place.m8_people_tracked` (`track_version` == `TRACK_VERSION`, an entry for every moment of
the scene, `track_cuts_ms`). A scene tracked in the old format counts as not measured, and then m8 is
not feasible with the code the lane gives (merge of B1b round 9)."""  # noqa: E501

from types import SimpleNamespace
from typing import Any

import pytest
from tests.helpers.effect_ready import tracked_regions

from vian_studio.config import Settings
from vian_studio.planning import effect_feasible
from vian_studio.planning.effect_feasible import scene_blocks
from vian_studio.planning.effect_guard import scene_effect_facts
from vian_studio.planning.effect_ready import scene_measures
from vian_studio.planning.look_spec import NEED_PEOPLE_TRACK, default_registry
from vian_studio.rendering.chu_moi_place import m8_people_tracked

KEYFRAMES = tuple(f"scenes/s/keyframe_0{n}.webp" for n in (1, 2, 3))
PLATE = {"label": "plate", "box": [0.15, 0.62, 0.85, 0.92], "score": 0.7}
STILL = {"fps": 10, "camera": [0.01] * 200, "segments": [[0, 20_000, "still"]]}
REG = default_registry()
SETTINGS = Settings(_env_file=None)  # type: ignore[call-arg]


def scene(regions: Any, keyframes: tuple[str, ...] = KEYFRAMES) -> Any:
    return SimpleNamespace(
        regions=regions,
        cut_profile=STILL,
        ocr=None,
        keyframes=keyframes,
        start_ms=0,
        end_ms=6000,
    )


TRACKED = scene(tracked_regions(KEYFRAMES, 6000, version=-1, boxes=[PLATE]))
OLD_FORMAT = scene(tracked_regions(KEYFRAMES, 6000, version=None, boxes=[PLATE]))
OLDER_FORMAT = scene(tracked_regions(KEYFRAMES, 6000, version=1, boxes=[PLATE]))
NO_KEYFRAMES = scene(tracked_regions((), 6000, version=-1), keyframes=())


def test_a_scene_tracked_in_the_current_format_is_measured() -> None:
    assert scene_measures(TRACKED, SETTINGS) == frozenset({NEED_PEOPLE_TRACK})
    assert m8_people_tracked(TRACKED, SETTINGS)  # the lane's own answer, the same


@pytest.mark.parametrize("old", [OLD_FORMAT, OLDER_FORMAT, NO_KEYFRAMES, scene(None), scene({})])
def test_a_scene_tracked_in_the_old_format_or_not_at_all_is_not_measured(old: Any) -> None:
    assert scene_measures(old, SETTINGS) == frozenset()
    assert not m8_people_tracked(old, SETTINGS)  # one source: the lane says the same


def test_the_old_format_blocks_m8_with_the_code_the_lane_gives() -> None:
    blocks = scene_blocks(OLD_FORMAT, [REG.specs["m8"]], SETTINGS, None)
    assert blocks["m8"] is not None and blocks["m8"].startswith("chu_moi_motion_unknown:")
    facts = scene_effect_facts(
        [], None, measured=scene_measures(OLD_FORMAT, SETTINGS), registry=REG, feasible=["m8", "m1"]
    )
    assert facts == {"kha_thi": ["m1"]}  # m8 is not listed for a scene tracked the old way


def test_without_the_lane_nothing_is_measured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(effect_feasible, "_lane", lambda name: None)
    assert scene_measures(TRACKED, SETTINGS) == frozenset()
