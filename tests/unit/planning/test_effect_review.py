"""The review of the effects the planner chose for a video (B5): the knowledge gate, the budget
by length, the neighbours, the gap, and the stable warning codes."""

from collections.abc import Mapping

import pytest

from vian_studio.planning.effect_review import (
    ADJACENT_PAIR,
    LOOK_UNKNOWN,
    M12_NO_INSET,
    PROMINENT_CAP,
    PROMINENT_GAP,
    PROMINENT_REPEAT,
    SCENE_DUPLICATE,
    SCENE_UNKNOWN,
    SEG_OFF,
    TOTAL_CAP,
    ReviewContext,
    SceneFacts,
    block_warning,
    review_scene_effects,
    scenes_of,
)
from vian_studio.planning.effect_text_check import NameBook, NameEvidence
from vian_studio.planning.knowledge_gate import KNOWLEDGE_MISSING
from vian_studio.planning.look_spec import NEED_PEOPLE_TRACK, default_registry
from vian_studio.planning.schemas import SceneEffect
from vian_studio.planning.thresholds import DEFAULT_THRESHOLDS, with_overrides

REG = default_registry()
TRACKED = frozenset({NEED_PEOPLE_TRACK})  # the scenes here were through the people_track backfill


def scenes(count: int, **extra: Mapping[str, object]) -> list[SceneFacts]:
    return [
        SceneFacts(i, f"s{i}", **{"measured": TRACKED, **extra.get(f"s{i}", {})})  # type: ignore[arg-type]
        for i in range(count)
    ]


def fx(index: int, look: str, **fields: object) -> SceneEffect:
    return SceneEffect.model_validate({"scene_id": f"s{index}", "look_id": look, **fields})


def ctx(count: int = 8, **kwargs: object) -> ReviewContext:
    base: dict[str, object] = {
        "scenes": scenes(count),
        "registry": REG,
        "thresholds": DEFAULT_THRESHOLDS,
        "duration_ms": 35_000,
        "seg_enabled": True,
    }
    return ReviewContext(**{**base, **kwargs})  # type: ignore[arg-type]


def test_a_good_choice_stands_untouched() -> None:
    effects = [fx(1, "m1", text="Xin chào"), fx(4, "m9", text="Đến rồi")]
    result = review_scene_effects(effects, ctx())
    assert result.accepted == effects and result.warnings == ()


def test_the_words_are_never_replaced() -> None:
    result = review_scene_effects([fx(1, "m1", text="x" * 31)], ctx())
    assert result.accepted == []
    assert result.warnings == ("effect_text_chars:clip_1",)
    assert result.decisions[0].accepted is None  # plain text, no other words


def test_an_unknown_look_or_scene_is_refused() -> None:
    effects = [fx(1, "zzz", text="a"), SceneEffect(scene_id="nope", look_id="m1", text="a")]
    result = review_scene_effects(effects, ctx())
    assert result.warnings == (f"{LOOK_UNKNOWN}:clip_1", f"{SCENE_UNKNOWN}:scene_nope")


def test_one_look_per_scene() -> None:
    effects = [fx(1, "m1", text="a"), fx(1, "m2", text="b")]
    result = review_scene_effects(effects, ctx())
    assert [d.code for d in result.decisions] == [None, SCENE_DUPLICATE]


# ------------------------------------------------------------------------------ the gate


def test_general_without_knowledge_may_only_use_the_safe_looks() -> None:
    effects = [
        fx(0, "m1", text="a"),
        fx(2, "m2", text="b"),
        fx(4, "m9", text="c"),
        fx(5, "video_in_text", text="ab"),
        fx(6, "m6", text="d"),
        fx(7, "m8", words=["a", "b"], basis="x"),
    ]
    c = ctx(knowledge_open=False)
    result = review_scene_effects(effects, c)
    assert [e.look_id for e in result.accepted] == ["m1", "m2", "m9", "video_in_text"]
    assert result.warnings[0] == KNOWLEDGE_MISSING  # the bare code first, for the board
    assert "project_knowledge_missing:clip_6" in result.warnings
    assert "project_knowledge_missing:clip_7" in result.warnings


def test_with_approved_knowledge_the_gate_opens() -> None:
    result = review_scene_effects([fx(1, "m6", text="Tiêu đề")], ctx(knowledge_open=True))
    assert [e.look_id for e in result.accepted] == ["m6"]
    assert KNOWLEDGE_MISSING not in result.warnings


# ------------------------------------------------------------------------------ needs


def test_the_extra_seg_is_needed_for_styles_4_and_5() -> None:
    result = review_scene_effects([fx(1, "behind", text="ab")], ctx(seg_enabled=False))
    assert result.warnings == (f"{SEG_OFF}:clip_1",)


def test_m8_needs_an_action_the_scene_facts_list() -> None:
    facts = [
        SceneFacts(i, f"s{i}", actions=("khuấy",) if i == 1 else (), measured=TRACKED)
        for i in range(4)
    ]
    c = ctx(scenes=facts)
    ok = fx(1, "m8", words=["a", "b"], basis="Khuấy")
    no_basis = fx(2, "m8", words=["a", "b"])
    wrong = fx(3, "m8", words=["a", "b"], basis="khác")
    result = review_scene_effects([ok, no_basis, wrong], c)
    assert result.accepted == [ok]
    assert result.warnings == (
        "effect_action_fact_missing:clip_2",
        "effect_action_fact_missing:clip_3",
    )


def test_m12_needs_a_verified_picture() -> None:
    effect = fx(1, "m12", text="một ý nghĩ", image_ref="img-1")
    assert review_scene_effects([effect], ctx()).warnings == (f"{M12_NO_INSET}:clip_1",)
    c = ctx(verified_images={"img-1"})
    assert review_scene_effects([effect], c).accepted == [effect]


def test_a_name_without_evidence_is_dropped_with_the_stable_code() -> None:
    book = NameBook(menu_terms={"alpha one": "Alpha One"})
    facts = [
        SceneFacts(0, "s0"),
        SceneFacts(1, "s1", evidence=NameEvidence(frozenset({"Alpha One"}))),
    ]
    c = ctx(scenes=facts, book=book)
    result = review_scene_effects([fx(0, "m1", text="Alpha One"), fx(1, "m2", text="Alpha One")], c)
    assert result.warnings == ("dish_name_no_scene_evidence:clip_0",)
    assert [e.scene_id for e in result.accepted] == ["s1"]


def test_a_renderer_reason_becomes_a_storyboard_warning() -> None:
    facts = [SceneFacts(0, "s0", render_blocks={"m1": "m1_min_size: không đủ chỗ ở cỡ nhỏ nhất"})]
    result = review_scene_effects([fx(0, "m1", text="a")], ctx(scenes=facts))
    assert result.warnings == ("effect_scene_not_ready:m1_min_size:clip_0",)
    assert block_warning("m7_no_round_object: x", 3) == "m7_no_round_object:clip_3"
    assert block_warning("no code here", 3) == "effect_blocked:clip_3"
    assert block_warning("Bad Code: x", 3) == "effect_blocked:clip_3"


# ------------------------------------------------------------------------------ budget


@pytest.mark.parametrize(
    ("duration_ms", "kept"),
    [(15_000, 1), (19_999, 1), (20_000, 2), (30_000, 2), (31_000, 3), (55_000, 3)],
)
def test_the_standout_cap_follows_the_length(duration_ms: int, kept: int) -> None:
    standout = ["m6", "m12", "video_in_text", "sticker", "behind"]
    effects = []
    for n, look in enumerate(standout):
        # a plain scene between any two keeps the gap rule out of the way
        effects.append(
            fx(
                n * 2,
                look,
                text="ab",
                **({"image_ref": "i"} if look == "m12" else {}),
            )
        )
    c = ctx(12, duration_ms=duration_ms, verified_images={"i"}, knowledge_open=True)
    prominent = [e for e in review_scene_effects(effects, c).accepted]
    assert len(prominent) == kept


def test_the_cap_warning_names_the_cap() -> None:
    effects = [fx(0, "m6", text="a"), fx(2, "m12", text="b", image_ref="i")]
    c = ctx(duration_ms=15_000, verified_images={"i"})
    assert review_scene_effects(effects, c).warnings == (f"{PROMINENT_CAP}:clip_2",)


def test_a_standout_look_is_not_repeated() -> None:
    effects = [fx(0, "m6", text="a"), fx(3, "m6", text="b")]
    c = ctx(duration_ms=35_000)
    assert review_scene_effects(effects, c).warnings == (f"{PROMINENT_REPEAT}:clip_3",)


def test_the_total_of_new_scenes_is_capped() -> None:
    effects = [
        fx(i, look, text="ab") for i, look in enumerate(["m1", "m2", "m9", "m1", "m2", "m9"])
    ]
    c = ctx(
        duration_ms=35_000, thresholds=with_overrides(DEFAULT_THRESHOLDS, {"max_new_scenes": 5})
    )
    result = review_scene_effects(effects, c)
    assert len(result.accepted) == 5
    codes = [d.code for d in result.decisions]
    assert codes.count(TOTAL_CAP) == 1 and codes[-1] == TOTAL_CAP


def test_neighbours_that_may_not_stand_together() -> None:
    effects = [fx(1, "m6", text="a"), fx(2, "m8", words=["a", "b"], basis="x")]
    facts = [SceneFacts(i, f"s{i}", actions=("x",), measured=TRACKED) for i in range(5)]
    c = ctx(scenes=facts, knowledge_open=True)
    assert review_scene_effects(effects, c).warnings == (f"{ADJACENT_PAIR}:clip_2",)
    spaced = [fx(1, "m6", text="a"), fx(3, "m8", words=["a", "b"], basis="x")]
    assert review_scene_effects(spaced, c).warnings == ()


def test_two_standout_looks_in_a_long_video_need_a_plain_scene_between() -> None:
    effects = [fx(1, "m6", text="a"), fx(2, "video_in_text", text="ab")]
    c = ctx(duration_ms=35_000)
    assert review_scene_effects(effects, c).warnings == (f"{PROMINENT_GAP}:clip_2",)
    spread = [fx(1, "m6", text="a"), fx(3, "video_in_text", text="ab")]
    assert review_scene_effects(spread, c).warnings == ()
    short = ctx(duration_ms=25_000)  # the gap rule is the design's for 31-40 s only
    assert review_scene_effects(effects, short).warnings == ()


def test_the_earlier_scene_wins_whatever_the_order_of_the_answer() -> None:
    effects = [fx(5, "m6", text="late"), fx(1, "m12", text="early", image_ref="i")]
    c = ctx(duration_ms=15_000, verified_images={"i"})
    result = review_scene_effects(effects, c)
    assert [e.scene_id for e in result.accepted] == ["s1"]
    assert result.warnings == (f"{PROMINENT_CAP}:clip_5",)


def test_the_thresholds_can_be_overridden_by_the_project() -> None:
    c = ctx(
        duration_ms=15_000,
        thresholds=with_overrides(DEFAULT_THRESHOLDS, {"prominent_cap_short": 2}),
    )
    effects = [fx(0, "m6", text="a"), fx(3, "m12", text="b", image_ref="i")]
    c = ReviewContext(**{**c.__dict__, "verified_images": {"i"}})
    assert len(review_scene_effects(effects, c).accepted) == 2


def test_scenes_of_a_timeline_follow_the_clips() -> None:
    from tests.unit.planning.test_house_rules import FIRST_MOVES, story, tune

    timeline = story(tune(FIRST_MOVES)).timeline
    ids = [clip.scene_id for clip in timeline.tracks.video]
    found = scenes_of(timeline, {ids[1]: {"actions": ("x",)}})
    assert [s.scene_id for s in found] == ids and found[1].actions == ("x",)
    assert [s.clip_index for s in found] == list(range(len(ids)))


# ------------------------------------------------------------------------------ round 1 (review)


def test_a_closed_gate_is_said_once_even_when_the_planner_kept_to_the_safe_list() -> None:
    closed = ctx(knowledge_open=False)
    assert review_scene_effects([fx(1, "m1", text="a")], closed).warnings == (KNOWLEDGE_MISSING,)
    assert review_scene_effects([], closed).warnings == (KNOWLEDGE_MISSING,)
    assert review_scene_effects([], ctx(knowledge_open=True)).warnings == ()


def test_the_bare_code_comes_once_and_the_per_scene_codes_stay() -> None:
    effects = [fx(1, "m1", text="a"), fx(2, "m6", text="b"), fx(4, "m7", text="abcd efgh")]
    result = review_scene_effects(effects, ctx(knowledge_open=False))
    assert result.warnings == (
        KNOWLEDGE_MISSING,
        f"{KNOWLEDGE_MISSING}:clip_2",
        f"{KNOWLEDGE_MISSING}:clip_4",
    )


NOVA = NameBook(knowledge_names=("Nova Max",))


def nova_ctx() -> ReviewContext:
    return ctx(4, book=NOVA, knowledge_open=True)


def test_an_approved_knowledge_name_is_found_in_the_words_not_taken_from_the_planner() -> None:
    """The planner declared no names: the code finds "Nova Max" itself, in the text, the sub and
    each phrase, and asks for the scene's evidence (decision 120b)."""
    m1 = review_scene_effects([fx(0, "m1", text="Nova Max")], nova_ctx())
    assert m1.accepted == [] and m1.warnings == ("dish_name_no_scene_evidence:clip_0",)
    facts = [SceneFacts(i, f"s{i}", actions=("x",), measured=TRACKED) for i in range(4)]
    m8 = review_scene_effects(
        [fx(0, "m8", words=["Nova Max", "bb"], basis="x")], ctx(scenes=facts, book=NOVA)
    )
    assert m8.warnings == ("effect_name_not_allowed:clip_0",)
    sub = review_scene_effects([fx(0, "behind", text="ab", sub="Nova Max")], nova_ctx())
    assert sub.warnings == ("dish_name_no_scene_evidence:clip_0",)


def test_the_same_name_with_evidence_stands() -> None:
    facts = [SceneFacts(0, "s0", evidence=NameEvidence(frozenset({"Nova Max"})))]
    result = review_scene_effects([fx(0, "m1", text="Nova Max")], ctx(scenes=facts, book=NOVA))
    assert len(result.accepted) == 1 and result.warnings == ()
