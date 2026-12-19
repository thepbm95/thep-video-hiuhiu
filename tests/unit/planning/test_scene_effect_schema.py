"""`scene_effects` on the timeline (B5): old scripts still read, a timeline without effects dumps as
it always did, and the planner's schema shows the field only when the effect handbook is on."""

import copy
import json

import pytest
from pydantic import ValidationError
from tests.unit.planning.test_house_rules import FIRST_MOVES, story, tune

from vian_studio.config import get_settings
from vian_studio.planning.schemas import (
    SceneEffect,
    Timeline,
    TimelineDraft,
    json_schema_for,
)


def timeline_schema_props(schema: dict[str, object]) -> dict[str, object]:
    props = schema["properties"]
    assert isinstance(props, dict)
    inner = props["timeline"]
    assert isinstance(inner, dict)
    out = inner["properties"]
    assert isinstance(out, dict)
    return out


def test_an_old_timeline_reads_and_dumps_without_the_new_field() -> None:
    draft = story(tune(FIRST_MOVES))
    dumped = draft.timeline.model_dump(mode="json")
    assert "scene_effects" not in dumped
    assert draft.timeline.scene_effects == []


def test_a_timeline_with_effects_round_trips() -> None:
    draft = story(tune(FIRST_MOVES))
    effect = SceneEffect(scene_id="s1", look_id="m8", words=["a", "b"], basis="x")
    timeline = draft.timeline.model_copy(update={"scene_effects": [effect]})
    dumped = timeline.model_dump(mode="json")
    assert dumped["scene_effects"] == [
        {"scene_id": "s1", "look_id": "m8", "words": ["a", "b"], "basis": "x"}
    ]  # a field at its default is left out
    assert json.loads(json.dumps(dumped))["scene_effects"][0]["look_id"] == "m8"


def test_the_planner_schema_hides_the_field_unless_asked() -> None:
    plain = json_schema_for(TimelineDraft)
    with_fx = json_schema_for(TimelineDraft, with_effects=True)
    assert "scene_effects" not in timeline_schema_props(plain)
    shown = timeline_schema_props(with_fx)
    assert "scene_effects" in shown
    assert "effect_handbook" not in json.dumps(with_fx) and "effect_handbook" not in json.dumps(
        plain
    )
    # nothing else changed: the plain schema is the schema with the field taken out
    rest = copy.deepcopy(with_fx)
    del timeline_schema_props(rest)["scene_effects"]
    assert rest == plain


def test_the_effect_schema_names_its_fields() -> None:
    items = timeline_schema_props(json_schema_for(TimelineDraft, with_effects=True))[
        "scene_effects"
    ]
    assert isinstance(items, dict)
    fields = set(items["items"]["properties"])
    assert fields == {"scene_id", "look_id", "text", "sub", "words", "names", "image_ref", "basis"}


def test_the_effect_is_strict_about_its_shape() -> None:
    with pytest.raises(ValidationError):
        SceneEffect.model_validate({"scene_id": "s", "look_id": "m1", "colour": "red"})
    with pytest.raises(ValidationError):
        SceneEffect(scene_id="s", look_id="m8", words=["ok", " "])
    with pytest.raises(ValidationError):
        SceneEffect(scene_id="s", look_id="m8", words=["x"] * 9)
    assert SceneEffect(scene_id="s", look_id="m8", words=["  a   b "]).words == ["a b"]


def test_the_field_is_not_part_of_the_stored_defaults() -> None:
    assert Timeline.model_fields["scene_effects"].default_factory is not None


def test_the_suggestion_kind_flow_is_not_offered_to_general(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def kinds(schema: object) -> list[list[str]]:
        found: list[list[str]] = []

        def walk(node: object) -> None:
            if isinstance(node, dict):
                enum = node.get("enum")
                if isinstance(enum, list) and "threejs" in enum:
                    found.append(enum)
                for value in node.values():
                    walk(value)
            elif isinstance(node, list):
                for value in node:
                    walk(value)

        walk(schema)
        return found

    from vian_studio.planning.schemas import StoryboardDraft

    get_settings.cache_clear()
    food = kinds(json_schema_for(StoryboardDraft))
    assert food and all("flow" in e for e in food)
    monkeypatch.setenv("VIAN_INDUSTRY", "general")
    get_settings.cache_clear()
    try:
        general = kinds(json_schema_for(StoryboardDraft))
        assert general and all("flow" not in e and "threejs" in e for e in general)
        assert kinds(json_schema_for(StoryboardDraft, industry="food")) == food
    finally:
        get_settings.cache_clear()
