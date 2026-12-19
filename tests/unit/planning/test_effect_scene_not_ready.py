"""What the review says when the renderer lane refuses a scene for a look (B5 round 11, d2):
`effect_scene_not_ready:<the lane's code>:clip_<i>`, the look drops to plain text, the scene that
can carry it keeps it."""

from typing import Any

from vian_studio.planning.effect_review import (
    SCENE_NOT_READY,
    ReviewContext,
    SceneFacts,
    review_scene_effects,
)
from vian_studio.planning.look_spec import default_registry
from vian_studio.planning.schemas import SceneEffect
from vian_studio.planning.thresholds import DEFAULT_THRESHOLDS

REG = default_registry()


def effect(look: str, scene: str = "s0", **fields: Any) -> SceneEffect:
    return SceneEffect.model_validate({"scene_id": scene, "look_id": look, **fields})


def ctx(blocks: dict[int, dict[str, str]]) -> ReviewContext:
    return ReviewContext(
        scenes=[SceneFacts(i, f"s{i}", render_blocks=blocks.get(i, {})) for i in range(3)],
        registry=REG,
        thresholds=DEFAULT_THRESHOLDS,
        duration_ms=20_000,
    )


def test_a_scene_the_renderer_refuses_drops_the_look_with_the_renderers_code() -> None:
    blocks = {1: {"m1": "chu_moi_no_room: hết chỗ đặt chữ"}}
    result = review_scene_effects(
        [effect("m1", "s0", text="a"), effect("m1", "s1", text="b")], ctx(blocks)
    )
    assert [e.scene_id for e in result.accepted] == ["s0"]  # the feasible scene keeps its look
    assert result.warnings == (f"{SCENE_NOT_READY}:chu_moi_no_room:clip_1",)
    assert SCENE_NOT_READY == "effect_scene_not_ready"


def test_a_reason_without_a_code_still_says_it_is_not_feasible() -> None:
    result = review_scene_effects(
        [effect("m1", "s0", text="a")], ctx({0: {"m1": "không có mã ở đây"}})
    )
    assert result.accepted == [] and result.warnings == (
        f"{SCENE_NOT_READY}:effect_blocked:clip_0",
    )
