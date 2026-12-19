"""Every road that stores a timeline reviews its scene_effects (B5, round 1): the script step, and
a later write of the stored data (editor, API). General without approved knowledge never keeps a
look the gate closes; with the handbook off nothing the planner added stays."""

import json
import re
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from tests.fakes.claude import FakeClaudeClient
from tests.fakes.intelligence import FakeEmbedder
from tests.helpers.effect_ready import make_ready
from tests.helpers.scenes import make_factory, make_settings
from tests.integration.planning.test_planning_flow import World, concepts_for, timeline_for

from vian_studio.config import Settings, get_settings
from vian_studio.domain.enums import ContentPillar
from vian_studio.models import Scene, Timeline
from vian_studio.planning.claude_client import ClaudeRequest
from vian_studio.planning.knowledge_gate import set_provider


def handbook(tmp_path: Path) -> Path:
    path = tmp_path / "hieu_ung.json"
    rows = [{"id": look, "san_sang": True} for look in LOOKS]
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


# the looks these tests use: in the handbook, live and with rules (see `effect_ready`)
LOOKS = ("m1", "m6", "m8")


def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, general: bool, on: bool) -> None:
    """The hook reads the install's settings (the environment), like the API does."""
    monkeypatch.delenv("VIAN_INDUSTRY", raising=False)
    monkeypatch.delenv("VIAN_EFFECT_HANDBOOK", raising=False)
    monkeypatch.delenv("VIAN_EFFECT_RULES", raising=False)
    if general:
        monkeypatch.setenv("VIAN_INDUSTRY", "general")
    if on:
        monkeypatch.setenv("VIAN_EFFECT_HANDBOOK", str(handbook(tmp_path)))
        monkeypatch.setenv("VIAN_EFFECT_RULES", str(make_ready(monkeypatch, tmp_path, LOOKS)))
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def _clean() -> Iterator[None]:
    set_provider(None)
    yield
    set_provider(None)
    get_settings.cache_clear()


WORLDS: dict[tuple[bool, bool], World] = {}  # indexing 40 scenes is slow: one world per setup


def world_for(
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
    *,
    general: bool,
    on: bool,
) -> World:
    folder = (
        tmp_path_factory.mktemp("effect-guard", numbered=True)
        if (general, on) not in WORLDS
        else None
    )
    root = folder if folder is not None else Path(WORLDS[(general, on)].settings.data_root).parent
    env(monkeypatch, root, general=general, on=on)
    if (general, on) not in WORLDS:
        extra: dict[str, Any] = {}
        if general:
            extra["industry"] = "general"
        if on:
            extra["effect_handbook"] = handbook(root)
            extra["effect_rules"] = root / "so-hieu-ung.md"
        settings: Settings = make_settings(root, planning_seed=7, claude_max_images=12, **extra)
        world = World(settings, make_factory(settings), FakeEmbedder())
        world.scenes(40)
        _set_tracked(world)  # every scene went through the people_track pass (current format)
        WORLDS[(general, on)] = world
    return WORLDS[(general, on)]


def answer_with(effects: list[dict[str, Any]]):  # type: ignore[no-untyped-def]
    def answer(request: ClaudeRequest) -> dict[str, Any]:
        draft = timeline_for(request)
        timeline = draft["timeline"]
        clips = timeline["tracks"]["video"]
        timeline["scene_effects"] = [
            {
                **{k: v for k, v in e.items() if k != "clip"},
                "scene_id": clips[e["clip"]]["scene_id"],
            }
            for e in effects
        ]
        return draft

    return answer


M8 = {"clip": 0, "look_id": "m8", "words": ["một hai", "ba bốn"]}
M1 = {"clip": 0, "look_id": "m1", "text": "Xin chào"}


def stored(row: Timeline) -> list[dict[str, Any]]:
    return list(row.data.get("scene_effects") or [])


def warnings(row: Timeline) -> list[str]:
    return list((row.validation_report or {}).get("warnings") or [])


def test_general_without_knowledge_stores_no_m8_and_says_why(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = world_for(tmp_path_factory, monkeypatch, general=True, on=True)
    client = FakeClaudeClient(concepts_for, answer_with([M8]))
    row = world.service(client).create_draft(ContentPillar.FOOD_CRAVING)
    assert stored(row) == []  # the DB has no m8
    seen = warnings(row)
    assert "project_knowledge_missing" in seen
    assert "project_knowledge_missing:clip_0" in seen
    with world.factory() as session:  # and the stored row says the same
        again = session.get(Timeline, row.id)
        assert again is not None and "scene_effects" not in again.data


def test_general_without_knowledge_says_the_closed_gate_even_for_a_safe_choice(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = world_for(tmp_path_factory, monkeypatch, general=True, on=True)
    row = world.service(FakeClaudeClient(concepts_for, answer_with([M1]))).create_draft(
        ContentPillar.FOOD_CRAVING
    )
    assert [e["look_id"] for e in stored(row)] == ["m1"]
    assert "project_knowledge_missing" in warnings(row)
    assert not any(w.startswith("project_knowledge_missing:clip") for w in warnings(row))


def test_food_keeps_a_good_choice_and_has_no_gate_warning(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = world_for(tmp_path_factory, monkeypatch, general=False, on=True)
    row = world.service(FakeClaudeClient(concepts_for, answer_with([M1]))).create_draft(
        ContentPillar.FOOD_CRAVING
    )
    assert [e["text"] for e in stored(row)] == ["Xin chào"]
    assert not any("project_knowledge" in w or w.startswith("effect_") for w in warnings(row))


def test_with_the_handbook_off_what_the_planner_added_is_removed_and_said(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = world_for(tmp_path_factory, monkeypatch, general=False, on=False)
    row = world.service(FakeClaudeClient(concepts_for, answer_with([M1]))).create_draft(
        ContentPillar.FOOD_CRAVING
    )
    assert stored(row) == []
    assert "effect_step_off" in warnings(row)


def test_a_plain_draft_with_the_handbook_off_gets_no_new_warning(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = world_for(tmp_path_factory, monkeypatch, general=False, on=False)
    row = world.service(FakeClaudeClient(concepts_for, timeline_for)).create_draft(
        ContentPillar.FOOD_CRAVING
    )
    assert "scene_effects" not in row.data
    assert not any(w.startswith("effect_") or "project_knowledge" in w for w in warnings(row))


@pytest.mark.parametrize("on", [True, False])
def test_a_later_write_of_the_stored_data_goes_through_the_same_review(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch, on: bool
) -> None:
    """The editor and the API write `Timeline.data` themselves: the flush hook reviews it."""
    world = world_for(tmp_path_factory, monkeypatch, general=True, on=on)
    row = world.service(FakeClaudeClient(concepts_for, timeline_for)).create_draft(
        ContentPillar.FOOD_CRAVING
    )
    scene_id = row.data["tracks"]["video"][0]["scene_id"]
    forged = {"scene_id": scene_id, "look_id": "m8", "words": ["a b", "c d"], "basis": "x"}
    with world.factory() as session:
        session.get(Timeline, row.id).data = {**row.data, "scene_effects": [forged]}  # type: ignore[union-attr]
        session.commit()
    with world.factory() as session:
        again = session.get(Timeline, row.id)
        assert again is not None
        assert "scene_effects" not in again.data
        expected = "project_knowledge_missing:clip_0" if on else "effect_step_off"
        assert expected in (again.validation_report or {}).get("warnings", [])


def test_a_later_write_keeps_what_the_review_accepts(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = world_for(tmp_path_factory, monkeypatch, general=False, on=True)
    row = world.service(FakeClaudeClient(concepts_for, timeline_for)).create_draft(
        ContentPillar.FOOD_CRAVING
    )
    good = {"scene_id": row.data["tracks"]["video"][0]["scene_id"], "look_id": "m1", "text": "Xin"}
    with world.factory() as session:
        session.get(Timeline, row.id).data = {**row.data, "scene_effects": [good]}  # type: ignore[union-attr]
        session.commit()
    with world.factory() as session:
        again = session.get(Timeline, row.id)
        assert again is not None and again.data["scene_effects"] == [good]


def test_the_hook_ignores_a_row_without_effects(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = world_for(tmp_path_factory, monkeypatch, general=True, on=True)
    row = world.service(FakeClaudeClient(concepts_for, timeline_for)).create_draft(
        ContentPillar.FOOD_CRAVING
    )
    before = dict(row.validation_report or {})
    with world.factory() as session:
        again = session.get(Timeline, row.id)
        assert again is not None
        again.validation_report = {**before, "touched": uuid.uuid4().hex}
        session.commit()
    with world.factory() as session:
        final = session.get(Timeline, row.id)
        assert final is not None and final.validation_report["warnings"] == before["warnings"]  # type: ignore[index]


def test_with_the_handbook_on_the_compact_block_is_in_the_prompt_the_client_gets(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real draft (many scenes, pictures): the step is in the prompt, the version and the answer
    schema, whatever the length."""
    world = world_for(tmp_path_factory, monkeypatch, general=False, on=True)
    client = FakeClaudeClient(concepts_for, answer_with([M1]))
    row = world.service(client).create_draft(ContentPillar.FOOD_CRAVING)
    asked = client.requests[1]  # concepts, then the script
    assert "scene_effects" in asked.prompt and re.search(r"^- m8[ :]", asked.prompt, re.MULTILINE)
    assert asked.prompt_version.startswith("timeline-v22") and "+fx" in asked.prompt_version
    assert "scene_effects" in json.dumps(asked.schema)
    assert not any(w.startswith("effect_block") for w in warnings(row))


def _set_regions(world: World, regions: dict[str, Any] | None) -> None:
    with world.factory() as session:
        for scene in session.query(Scene):
            scene.regions = regions
        session.commit()


def _set_tracked(world: World) -> None:
    """Every scene has keyframes and a track in the CURRENT format (what the lane's
    `m8_people_tracked` asks for; a scene with the old track is not measured)."""
    from tests.helpers.effect_ready import tracked_regions

    with world.factory() as session:
        for scene in session.query(Scene):
            names = tuple(f"scenes/{scene.id}/keyframe_0{n}.webp" for n in (1, 2, 3))
            scene.keyframes = list(names)
            scene.regions = tracked_regions(names, scene.end_ms - scene.start_ms, version=-1)
        session.commit()


def test_scenes_that_were_not_backfilled_are_not_invited_to_m8_and_m8_is_refused_on_them(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """decision: a scene with no `people_track` is NOT FEASIBLE for m8 (not "unknown, so
    offer it"): the line of m8 is not in the prompt while no scene of the shortlist allows it, and a
    stored m8 on such a scene is dropped with a stable code."""
    world = world_for(tmp_path_factory, monkeypatch, general=False, on=True)
    _set_regions(world, None)
    try:
        client = FakeClaudeClient(concepts_for, answer_with([M1]))
        row = world.service(client).create_draft(ContentPillar.FOOD_CRAVING)
        asked = client.requests[1]
        assert re.search(r"^- m1[ :]", asked.prompt, re.MULTILINE)
        assert not re.search(r"^- m8[ :]", asked.prompt, re.MULTILINE)
        # the scenes list the looks they can carry, and none lists m8 (no people track)
        assert not re.search(r'"kha_thi": \[[^\]]*"m8"', asked.prompt)
        assert re.search(r'"kha_thi": \[[^\]]*"m1"', asked.prompt)
        scene_id = row.data["tracks"]["video"][0]["scene_id"]
        forged = {"scene_id": scene_id, "look_id": "m8", "words": ["a b", "c d"], "basis": "x"}
        with world.factory() as session:
            session.get(Timeline, row.id).data = {**row.data, "scene_effects": [forged]}  # type: ignore[union-attr]
            session.commit()
        with world.factory() as session:
            again = session.get(Timeline, row.id)
            assert again is not None and "scene_effects" not in again.data
            assert "effect_scene_not_ready:clip_0" in again.validation_report["warnings"]  # type: ignore[index]
    finally:
        _set_tracked(world)


def test_a_backfilled_scene_is_invited_to_m8_by_its_facts(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = world_for(tmp_path_factory, monkeypatch, general=False, on=True)
    client = FakeClaudeClient(concepts_for, answer_with([M1]))
    world.service(client).create_draft(ContentPillar.FOOD_CRAVING)
    asked = client.requests[1]
    assert re.search(r"^- m8[ :]", asked.prompt, re.MULTILINE)
    assert re.search(r'"kha_thi": \[[^\]]*"m8"', asked.prompt)


def test_a_later_save_asks_the_renderer_again_with_the_real_words_and_never_refuses_to_save(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """decision d2: the scene the renderer lane cannot draw the look on loses it (plain
    text, `effect_scene_not_ready:<the lane's code>:clip_<i>`); the scene that can keeps it; the
    row is saved either way."""
    from vian_studio.planning import effect_feasible

    world = world_for(tmp_path_factory, monkeypatch, general=False, on=True)
    row = world.service(FakeClaudeClient(concepts_for, timeline_for)).create_draft(
        ContentPillar.FOOD_CRAVING
    )
    clips = row.data["tracks"]["video"]
    refused = clips[0]["scene_id"]
    asked: list[Any] = []

    def check(scene: Any, specs: Any, settings: Any, labels: Any, texts: Any = None) -> Any:
        asked.append((str(scene.id), texts))
        no = str(scene.id) == refused
        return {s.look_id: ("chu_moi_no_room: hết chỗ đặt chữ" if no else None) for s in specs}

    monkeypatch.setattr(effect_feasible, "CHECKER", check)
    forged = [
        {"scene_id": clips[0]["scene_id"], "look_id": "m1", "text": "Xin chào"},
        {"scene_id": clips[1]["scene_id"], "look_id": "m1", "text": "Chào bạn"},
    ]
    with world.factory() as session:
        session.get(Timeline, row.id).data = {**row.data, "scene_effects": forged}  # type: ignore[union-attr]
        session.commit()  # the save goes through
    with world.factory() as session:
        again = session.get(Timeline, row.id)
        assert again is not None
        assert [e["scene_id"] for e in again.data["scene_effects"]] == [clips[1]["scene_id"]]
        assert (
            "effect_scene_not_ready:chu_moi_no_room:clip_0"
            in (
                again.validation_report["warnings"]  # type: ignore[index]
            )
        )
    assert (refused, {"m1": ("Xin chào", None)}) in asked  # the real words went to the check


def test_over_the_runtime_guard_the_block_goes_and_the_board_says_so(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = world_for(tmp_path_factory, monkeypatch, general=False, on=True)
    monkeypatch.setattr(world.settings, "runtime_prompt_max_chars", 5_000)
    client = FakeClaudeClient(concepts_for, answer_with([M1]))
    row = world.service(client).create_draft(ContentPillar.FOOD_CRAVING)
    asked = client.requests[1]
    assert "scene_effects" not in asked.prompt and "+fx" not in asked.prompt_version
    assert "scene_effects" not in json.dumps(asked.schema)
    assert "effect_block_dropped" in warnings(row)  # never silent
    assert stored(row) == []  # the step was not offered: what the planner added is removed
    assert "effect_step_off" in warnings(row)


def test_a_tag_the_owner_corrected_is_the_same_for_the_draft_and_every_later_save(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """decision 136: the planner is shown the tag with the user's correction, writes its `basis`
    from it, and a later save (editor, API) must read the scene the same way: the corrected tag
    wins, the effect is not downgraded to plain text."""
    from sqlalchemy import update
    from tests.helpers.feedback import add_feedback

    from vian_studio.domain.enums import FeedbackEffect
    from vian_studio.models import Scene, SceneTag
    from vian_studio.planning.effect_guard import scene_infos

    world = world_for(tmp_path_factory, monkeypatch, general=False, on=True)
    row = world.service(FakeClaudeClient(concepts_for, timeline_for)).create_draft(
        ContentPillar.FOOD_CRAVING
    )
    scene_id = uuid.UUID(row.data["tracks"]["video"][0]["scene_id"])
    profile = {"segments": [[0, 2000, "action"]]}
    with world.factory() as session:
        session.add(
            SceneTag(
                scene_id=scene_id,
                tag="xào Cá kho tộ",
                confidence=0.9,
                source_model="catalog",
                analysis_version="catalog-v1",
            )
        )
        session.execute(update(Scene).where(Scene.id == scene_id).values(cut_profile=profile))
        session.commit()
    add_feedback(world.factory, [(scene_id, "Cá kho tộ", "Thịt kho tàu", FeedbackEffect.RELABEL)])
    with world.factory() as session:
        info = scene_infos(session, [str(scene_id)])[str(scene_id)]
    assert info.tags == ("xào",)  # the corrected tag, not "xào cá kho tộ"
    forged = {
        "scene_id": str(scene_id),
        "look_id": "m8",
        "words": ["a b", "c d"],
        "basis": "xào",  # what the planner read in the shortlist
    }
    with world.factory() as session:
        session.get(Timeline, row.id).data = {**row.data, "scene_effects": [forged]}  # type: ignore[union-attr]
        session.commit()
    with world.factory() as session:
        again = session.get(Timeline, row.id)
        assert again is not None
        assert again.data["scene_effects"] == [forged]
        assert not any(w.startswith("effect_") for w in again.validation_report["warnings"])  # type: ignore[index]
