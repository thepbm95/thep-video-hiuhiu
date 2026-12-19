"""The effect step is wired in but off: no handbook file, no change (B5)."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from tests.helpers.effect_ready import make_ready
from tests.unit.planning.test_prompt_budget import fixed_request

from vian_studio.config import Settings
from vian_studio.planning.derive import timeline_answer_schema
from vian_studio.planning.effect_prompt import EffectPromptInput
from vian_studio.planning.schemas import TimelineDraft, json_schema_for
from vian_studio.planning.service import ClaudePlanner, PlanningService


def service(**settings: object) -> PlanningService:
    built = PlanningService.__new__(PlanningService)
    built.settings = Settings(_env_file=None, **settings)  # type: ignore[call-arg, arg-type]
    return built


def test_a_handbook_with_no_live_look_offers_nothing(tmp_path: Path) -> None:
    """Nothing is live today and the effect book has no rule for the new looks: the step has no look
    to offer, so the prompt is the old one."""
    path = tmp_path / "hieu_ung.json"
    path.write_text(json.dumps([{"id": "m1", "san_sang": True}]), encoding="utf-8")
    inp = service(effect_handbook=path)._effect_prompt_input()
    assert inp is not None and inp.allowed == ()


def test_no_handbook_no_effect_step(tmp_path: Path) -> None:
    assert service()._effect_prompt_input() is None
    assert service(effect_handbook=tmp_path / "missing.json")._effect_prompt_input() is None


def test_a_broken_handbook_is_logged_and_left_out(tmp_path: Path) -> None:
    path = tmp_path / "hieu_ung.json"
    path.write_text("{", encoding="utf-8")
    assert service(effect_handbook=path)._effect_prompt_input() is None


def test_a_handbook_turns_the_step_on(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "hieu_ung.json"
    rows: list[dict[str, object]] = [
        {"id": look, "san_sang": True} for look in ("m1", "m2", "m6", "m9", "video_in_text")
    ]
    rows[0]["ban_rut_gon"] = "tiêu đề hai font"
    path.write_text(json.dumps(rows), encoding="utf-8")
    book = make_ready(monkeypatch, tmp_path)  # every look is live and has its rules
    food = service(effect_handbook=path, effect_rules=book)._effect_prompt_input()
    assert food is not None and "m6" in food.allowed  # food: the gate is open
    general = service(
        effect_handbook=path, effect_rules=book, industry="general"
    )._effect_prompt_input()
    assert general is not None
    assert set(general.allowed) == {"m1", "m2", "m9", "video_in_text"}  # no approved knowledge
    assert general.registry.specs["m1"].short == "tiêu đề hai font"


def test_the_answer_schema_is_the_old_one_unless_the_step_is_on() -> None:
    assert ClaudePlanner._timeline_schema(False, compact=False) is None
    assert ClaudePlanner._timeline_schema(False, compact=True) == timeline_answer_schema()
    full = ClaudePlanner._timeline_schema(True, compact=False)
    assert full == json_schema_for(TimelineDraft, with_effects=True)
    compact = ClaudePlanner._timeline_schema(True, compact=True)
    assert compact is not None and compact == timeline_answer_schema(with_effects=True)
    assert "scene_effects" in json.dumps(compact)
    assert "scene_effects" not in json.dumps(timeline_answer_schema())


def _planner_capturing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[ClaudePlanner, dict]:  # type: ignore[type-arg]
    seen: dict = {}  # type: ignore[type-arg]
    planner = ClaudePlanner(None, Settings(_env_file=None, data_root=tmp_path))  # type: ignore[arg-type, call-arg]
    monkeypatch.setattr(planner, "timeline_context", lambda request: None)
    monkeypatch.setattr(planner, "_structured", lambda *args, **kwargs: seen.update(kwargs))
    return planner, seen


@pytest.mark.parametrize("compact", [False, True])
def test_prompt_schema_and_version_share_one_decision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, compact: bool
) -> None:
    """The step is in all three (prompt, schema, version) or in none. With a handbook it is in
    even on the 60-scene, 24-image request; only the wide guard can take it out, and it says so."""
    monkeypatch.setattr(ClaudePlanner, "_compact", lambda self: compact)
    inp = _any_input()
    request = fixed_request()

    planner, seen = _planner_capturing(monkeypatch, tmp_path)
    planner.build_timeline(replace(request, effect_prompt=inp))
    assert planner.effect_step_active
    # the only thing it may say is which looks the budget left out (10 looks do not all go in)
    assert all(w.startswith("effect_style_dropped_budget:") for w in planner.effect_warnings)
    assert seen["prompt_version"].startswith("timeline-v22") and "+fx" in seen["prompt_version"]
    assert "scene_effects" in seen["prompt"] and "scene_effects" in json.dumps(seen["schema"])

    planner, seen = _planner_capturing(monkeypatch, tmp_path)
    guarded = replace(inp, max_prompt_chars=5_000)  # over the guard: nothing of the step is left
    planner.build_timeline(replace(request, effect_prompt=guarded))
    assert not planner.effect_step_active
    assert planner.effect_warnings == ["effect_block_dropped"]
    assert seen["prompt_version"].startswith("timeline-v21") and "+fx" not in seen["prompt_version"]
    assert "scene_effects" not in seen["prompt"]
    assert seen["schema"] == (timeline_answer_schema() if compact else None)

    planner, seen = _planner_capturing(monkeypatch, tmp_path)
    planner.build_timeline(replace(request, effect_prompt=None))
    assert not planner.effect_step_active and planner.effect_warnings == []
    assert "+fx" not in seen["prompt_version"] and seen["prompt_version"].startswith("timeline-v21")


def _any_input() -> EffectPromptInput:
    from vian_studio.planning.effect_prompt import effect_prompt_input
    from vian_studio.planning.look_spec import default_registry

    return effect_prompt_input(default_registry(), knowledge_open=True, seg_enabled=False)
