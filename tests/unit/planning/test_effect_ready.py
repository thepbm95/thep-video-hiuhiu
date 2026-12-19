"""Only a look that is READY is offered and accepted: a renderer is registered for it AND the
handbook says `san_sang: true` (B5 round 4, decision 136; round 5, decision 9b: a handbook
row that says nothing about `san_sang` is NOT ready, the safe default). A look the handbook lists
for a lane that is not merged (styles 10, 11, 13) is never ready, whatever it says."""

import json
from pathlib import Path

import pytest

from vian_studio.planning.effect_prompt import allowed_looks, effect_prompt_input, plan_effect_block
from vian_studio.planning.effect_review import (
    NOT_READY,
    ReviewContext,
    SceneFacts,
    review_scene_effects,
)
from vian_studio.planning.look_spec import (
    REGISTERED_LOOKS,
    LookSpecError,
    default_registry,
    load_registry,
)
from vian_studio.planning.schemas import SceneEffect
from vian_studio.planning.thresholds import DEFAULT_THRESHOLDS


def write_json(tmp_path: Path, data: object) -> Path:
    path = tmp_path / "hieu_ung.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


# the handbook as a helper writes it (decision 121, 122): styles 10, 11, 13 listed, not ready
HANDBOOK = [
    {"id": "k10", "muc_dich": "xoay vòng quanh vật", "san_sang": False},
    {"id": "k11", "muc_dich": "bám theo vật", "san_sang": False},
    {"id": "k13", "muc_dich": "vật đi xuyên chữ", "san_sang": False},
    {"id": "m1", "san_sang": True},
]


def ctx_for(registry, count: int = 4) -> ReviewContext:  # type: ignore[no-untyped-def]
    return ReviewContext(
        scenes=[SceneFacts(i, f"s{i}") for i in range(count)],
        registry=registry,
        thresholds=DEFAULT_THRESHOLDS,
        duration_ms=35_000,
        seg_enabled=True,
    )


def test_the_default_table_is_all_ready() -> None:
    reg = default_registry()
    assert all(spec.ready for spec in reg.specs.values())
    assert set(reg.ids) == REGISTERED_LOOKS


def test_a_look_with_no_renderer_is_not_offered_even_when_the_handbook_says_ready(
    tmp_path: Path,
) -> None:
    reg = load_registry(
        write_json(tmp_path, [{"id": "k10", "san_sang": True}, {"id": "m1", "san_sang": True}])
    )
    assert not reg.specs["k10"].ready  # both conditions are needed
    inp = effect_prompt_input(reg, knowledge_open=True, seg_enabled=True)
    assert "k10" not in inp.allowed and "m1" in inp.allowed


def test_the_ca_sonnet_k10_k11_k13_are_not_in_the_block(tmp_path: Path) -> None:
    reg = load_registry(write_json(tmp_path, HANDBOOK))
    assert {"k10", "k11", "k13"} <= set(reg.ids)  # known to the table, for the pairs
    inp = effect_prompt_input(reg, knowledge_open=True, seg_enabled=True)
    assert not {"k10", "k11", "k13"} & set(inp.allowed)
    block = "\n".join(plan_effect_block(inp).blocks)
    for look in ("k10", "k11", "k13"):
        assert f"- {look}" not in block
    assert "- m1" in block
    assert allowed_looks(reg, knowledge_open=True, seg_enabled=True) == inp.allowed


@pytest.mark.parametrize("look", ["k10", "k11", "k13"])
def test_the_planner_that_returns_one_anyway_is_downgraded_with_a_code(
    tmp_path: Path, look: str
) -> None:
    reg = load_registry(write_json(tmp_path, HANDBOOK))
    effect = SceneEffect(scene_id="s1", look_id=look, text="một hai")
    result = review_scene_effects([effect], ctx_for(reg))
    assert result.accepted == []
    assert result.warnings == (f"{NOT_READY}:clip_1",)
    assert NOT_READY == "effect_not_ready"


def test_a_registered_look_the_handbook_says_is_not_ready_is_left_out(tmp_path: Path) -> None:
    reg = load_registry(write_json(tmp_path, [{"id": "m6", "san_sang": False}]))
    assert not reg.specs["m6"].ready and reg.specs["m1"].ready
    assert "m6" not in allowed_looks(reg, knowledge_open=True, seg_enabled=True)
    assert "m6" not in reg.safe_ids()
    result = review_scene_effects(
        [SceneEffect(scene_id="s0", look_id="m6", text="a")], ctx_for(reg)
    )
    assert result.warnings == (f"{NOT_READY}:clip_0",)


def test_a_handbook_row_that_does_not_say_san_sang_is_not_ready(tmp_path: Path) -> None:
    rows = [{"id": "m1"}, {"id": 8}, {"id": "m6", "san_sang": None}]
    reg = load_registry(write_json(tmp_path, rows))
    assert not reg.specs["m1"].ready
    assert not reg.specs["m8"].ready
    assert not reg.specs["m6"].ready
    allowed = allowed_looks(reg, knowledge_open=True, seg_enabled=True)
    assert not {"m1", "m6", "m8"} & set(allowed)
    result = review_scene_effects(
        [SceneEffect(scene_id="s0", look_id="m1", text="a")], ctx_for(reg)
    )
    assert result.accepted == [] and result.warnings == (f"{NOT_READY}:clip_0",)


def test_a_look_the_handbook_does_not_list_keeps_the_default_table_row(tmp_path: Path) -> None:
    # only a LISTED row is judged by the handbook; the rest is the code's own table
    reg = load_registry(write_json(tmp_path, [{"id": "m1", "san_sang": True}]))
    assert reg.specs["m1"].ready and reg.specs["m9"].ready


@pytest.mark.parametrize("raw", [10, "kieu-11", "m13", "k13"])
def test_whatever_way_a_not_built_style_is_named_it_is_not_ready(
    tmp_path: Path, raw: object
) -> None:
    reg = load_registry(write_json(tmp_path, [{"id": raw, "san_sang": True}]))
    extra = set(reg.ids) - REGISTERED_LOOKS
    assert len(extra) == 1 and not reg.specs[extra.pop()].ready


def test_san_sang_must_be_true_or_false(tmp_path: Path) -> None:
    with pytest.raises(LookSpecError, match="san_sang"):
        load_registry(write_json(tmp_path, [{"id": "m1", "san_sang": "yes"}]))
