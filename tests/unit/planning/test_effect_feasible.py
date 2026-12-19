"""A look is offered only when the renderer lanes' OWN check says a scene of this video can carry
it (B5 round 10, decision 19/12 A). These tests need no lane: they pin the glue. The checks
of the real lanes are in test_effect_feasible_lanes.py (they run when the lanes are in the
install)."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from tests.unit.planning.test_prompt_budget import fixed_request

from vian_studio.config import Settings
from vian_studio.planning import effect_feasible
from vian_studio.planning.effect_feasible import (
    FACTS_UNREADABLE,
    RENDERER_MISSING,
    feasible_looks,
    probe_text,
    scene_blocks,
    seg_available,
)
from vian_studio.planning.effect_guard import scene_effect_facts
from vian_studio.planning.effect_prompt import (
    STYLE_DROPPED,
    allowed_looks,
    effect_prompt_input,
    kept_look_ids,
    plan_effect_block,
)
from vian_studio.planning.look_spec import NEED_PEOPLE_TRACK, REGISTERED_LOOKS, default_registry
from vian_studio.planning.prompts import render_timeline

REG = default_registry()
SPECS = [REG.specs[look] for look in sorted(REGISTERED_LOOKS)]
SETTINGS = Settings(_env_file=None)  # type: ignore[call-arg]
SCENE = SimpleNamespace(
    regions=None, cut_profile=None, ocr=None, keyframes=(), start_ms=0, end_ms=6000
)


def test_the_probe_is_the_shortest_text_the_look_accepts_built_from_its_own_limits() -> None:
    probes = {s.look_id: probe_text(s, SETTINGS) for s in SPECS}
    assert probes["m1"] == ("a", None) and probes["video_in_text"] == ("a", None)
    assert probes["m7"] == ("a" * 8, None)  # the 8 letters of m7's arc (min_letters)
    assert probes["m8"] == ("a, a", None)  # the fewest phrases (min_items)
    assert all(text and set(text) <= {"a", ",", " "} for text, _ in probes.values())  # not words


def test_without_the_lanes_nothing_is_feasible_and_the_code_says_why(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(effect_feasible, "_lane", lambda name: None)
    blocks = scene_blocks(SCENE, SPECS, SETTINGS)
    assert set(blocks) == REGISTERED_LOOKS
    assert all(
        why is not None and why.startswith(RENDERER_MISSING + ":") for why in blocks.values()
    )
    assert feasible_looks(blocks) == []
    assert not seg_available(SETTINGS)


def test_a_check_that_fails_is_a_block_not_a_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: object) -> dict[str, str | None]:
        raise ValueError("boom")

    monkeypatch.setattr(effect_feasible, "CHECKER", broken)
    blocks = scene_blocks(SCENE, SPECS, SETTINGS)
    assert all(why is not None and why.startswith(FACTS_UNREADABLE) for why in blocks.values())


def test_the_checker_seam_hands_back_the_reason_the_lane_gave(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gave = {"m1": None, "m2": "chu_moi_no_room: hết chỗ"}
    monkeypatch.setattr(effect_feasible, "CHECKER", lambda *args: gave)
    assert scene_blocks(SCENE, SPECS[:2], SETTINGS) == gave
    assert feasible_looks(gave) == ["m1"]


# --------------------------------------------------------------- what the planner is offered


def test_only_the_looks_feasible_on_some_scene_are_offered() -> None:
    offered = allowed_looks(
        REG,
        knowledge_open=True,
        seg_enabled=True,
        scene_feasible={"m8"},
        feasible_looks={"m1", "m6", "m8"},
    )
    assert set(offered) == {"m1", "m6", "m8"}
    # a look that is feasible but needs the scene measured stays out until a scene allows it
    assert "m8" not in allowed_looks(
        REG, knowledge_open=True, seg_enabled=True, feasible_looks={"m1", "m8"}
    )
    # nothing feasible anywhere: nothing offered; "not checked" (None) offers every ready look
    assert allowed_looks(REG, knowledge_open=True, seg_enabled=True, feasible_looks=set()) == ()
    assert "m1" in allowed_looks(REG, knowledge_open=True, seg_enabled=True)


def test_a_scene_lists_the_looks_the_lanes_found_feasible_that_it_may_carry() -> None:
    facts = scene_effect_facts(
        [], None, measured=frozenset(), registry=REG, feasible=["m1", "m6", "m8"]
    )
    assert facts == {"kha_thi": ["m1", "m6"]}  # m8 needs the people track, the scene has none
    tracked = scene_effect_facts(
        [], None, measured=frozenset({NEED_PEOPLE_TRACK}), registry=REG, feasible=["m8", "m1"]
    )
    assert tracked == {"kha_thi": ["m1", "m8"]}
    assert scene_effect_facts([], None, registry=REG, feasible=[]) is None


def test_the_scene_facts_in_the_prompt_list_only_the_looks_that_are_in_the_prompt() -> None:
    request = fixed_request()
    scenes = tuple(
        replace(s, effect_facts={"kha_thi": sorted(REGISTERED_LOOKS)}) for s in request.shortlist
    )
    inp = effect_prompt_input(
        REG,
        knowledge_open=True,
        seg_enabled=True,
        scene_feasible={"m8"},
        look_scenes={look: 60 for look in REGISTERED_LOOKS},
    )
    kept = kept_look_ids(inp)
    assert 1 <= len(kept) <= 6
    rendered = render_timeline(replace(request, shortlist=scenes, effect_prompt=inp))
    assert rendered.effects_on
    assert any(w.startswith(STYLE_DROPPED + ":") for w in rendered.warnings)
    listed = {
        look
        for scene in request.shortlist[:1]
        for look in replace(scene, effect_facts={"kha_thi": sorted(REGISTERED_LOOKS)}).to_prompt(
            facts=True, looks=kept
        )["dk_hieu_ung"]["kha_thi"]
    }
    assert listed == set(kept)
    assert plan_effect_block(inp).blocks  # the block names the same looks
