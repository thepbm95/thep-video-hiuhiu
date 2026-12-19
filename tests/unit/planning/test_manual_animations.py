"""K1 review C1: stack_ghost is for the editor and the API only. The AI never sees it, in the
schema or in a repair prompt, and an AI answer that uses it is rejected."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from tests.fakes.claude import FakeClaudeClient, block
from tests.helpers.planning import build_draft, concept, make_bounds
from tests.helpers.scenes import make_settings
from tests.helpers.timelines import NEUTRAL_MENU_TERMS, verified_checker

from vian_studio.planning.formats import FORMATS
from vian_studio.planning.prompts import ShortlistScene, TimelineRequest, render_repair_prompt
from vian_studio.planning.schemas import (
    ConceptDraft,
    PlanningContext,
    TimelineDraft,
    validate_output,
)
from vian_studio.planning.service import ClaudePlanner, _format_errors

SCENES = make_bounds(24, length_ms=6000)


def raw_draft(key: str = "story") -> dict[str, Any]:
    return build_draft(FORMATS[key].pillars[0], SCENES, video_format=key)


def context(key: str = "story", *, manual: bool = False) -> PlanningContext:
    return PlanningContext(
        pillar=FORMATS[key].pillars[0],
        concept_id="concept-1",
        scenes=SCENES,
        evidence_refs=frozenset(f"scene_text:{scene_id}" for scene_id in SCENES),
        dish_checker=verified_checker,
        menu_terms=NEUTRAL_MENU_TERMS,
        video_format=key,
        manual_effects=manual,
    )


def story_request() -> TimelineRequest:
    shortlist = tuple(
        ShortlistScene(
            scene_id=scene_id,
            source_video_id=bounds.source_video_id,
            start_ms=bounds.start_ms,
            end_ms=bounds.end_ms,
            score=0.5,
            transcript="Canh chua cá lóc nóng hổi",
        )
        for scene_id, bounds in SCENES.items()
    )
    return TimelineRequest(
        concept_id="concept-1",
        concept=ConceptDraft.model_validate(concept("food_craving")),
        shortlist=shortlist,
        voiceover_allowed=False,
        video_format="story",
        menu_terms=dict(NEUTRAL_MENU_TERMS),
        dish_checker=verified_checker,
    )


def errors_of(data: dict[str, Any], key: str = "story") -> list[str]:
    with pytest.raises(ValidationError) as excinfo:
        validate_output(TimelineDraft, data, context(key))
    return _format_errors(excinfo.value)


def test_an_answer_with_stack_ghost_is_rejected_for_the_ai() -> None:
    data = raw_draft()
    data["timeline"]["tracks"]["text"][0].update(animation="stack_ghost")
    found = errors_of(data)
    assert any("stack_ghost" in message and "not used in story" in message for message in found)
    # ... but the rejection does not teach it: the list it offers has no stack_ghost
    assert all(
        "use one of" not in m or "stack_ghost'" not in m.split("use one of")[1] for m in found
    )


def test_the_editor_and_a_stored_timeline_still_accept_stack_ghost() -> None:
    data = raw_draft()
    data["timeline"]["tracks"]["text"][0].update(animation="stack_ghost")
    kept = validate_output(TimelineDraft, data, context(manual=True))
    assert kept.timeline.tracks.text[0].animation == "stack_ghost"


@pytest.mark.parametrize("key", sorted(FORMATS))
def test_the_error_for_a_wrong_animation_never_names_stack_ghost(key: str) -> None:
    unknown = raw_draft(key)
    unknown["timeline"]["tracks"]["text"][0]["animation"] = "does_not_exist"
    outside = raw_draft(key)
    every = {"fade", "pop", "wave", "slam", "bounce", "typewriter", "karaoke"}
    wrong = sorted(every - FORMATS[key].text_animations)[0]
    outside["timeline"]["tracks"]["text"][0]["animation"] = wrong
    for data in (unknown, outside):
        found = errors_of(data, key)
        assert found
        assert not any("stack_ghost" in message for message in found)


def test_the_real_repair_prompt_has_no_stack_ghost(tmp_path: Path) -> None:
    bad = raw_draft()
    bad["timeline"]["tracks"]["text"][0]["animation"] = "does_not_exist"
    bad["timeline"]["tracks"]["text"][1]["animation"] = "typewriter"  # not a story animation
    fixed = raw_draft()
    client = FakeClaudeClient(bad, fixed)
    ClaudePlanner(client, make_settings(tmp_path)).build_timeline(story_request())
    assert len(client.requests) == 2
    shown = " | ".join(block(client.requests[1], "errors"))
    assert "does_not_exist" in shown
    assert "stack_ghost" not in client.requests[1].prompt
    assert "stack_ghost" not in json.dumps(client.requests[1].schema)


def test_render_repair_prompt_passes_the_errors_through() -> None:
    prompt = render_repair_prompt("original", "{}", ["timeline.tracks.text.0.animation: bad"])
    assert "stack_ghost" not in prompt
